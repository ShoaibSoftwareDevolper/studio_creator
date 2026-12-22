"""Owned, validated, quota-bounded regenerable artifacts on a local POSIX filesystem.

An entry is published as one directory rename, with data and its manifest together.
Advisory flock serializes claims, reads and quota eviction across local processes.
This foundation is not a render DAG, shared filesystem cache, or active-use pinning
system. A returned path is a snapshot and may be evicted by a later cache operation.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from personalstudio.core.atomic import directory_fd
from personalstudio.core.errors import SerializationError, StorageError, WorkspacePathError
from personalstudio.core.hashing import cache_key
from personalstudio.core.paths import WorkspacePaths
from personalstudio.core.serialization import canonical_json_bytes, loads_json

OWNER = "personalstudio-cache-v1"
MANIFEST_LIMIT = 1024 * 1024
KEY_PATTERN = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class CacheEntry:
    key: str
    path: Path
    sha256: str
    size_bytes: int
    stored_bytes: int
    created_at_ns: int
    metadata: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "stored_bytes": self.stored_bytes,
            "created_at_ns": self.created_at_ns,
            "metadata": self.metadata,
        }


def _regular_fd(directory: int, name: str, flags: int = os.O_RDONLY) -> int:
    descriptor = os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=directory)
    info = os.fstat(descriptor)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        os.close(descriptor)
        raise WorkspacePathError(
            "Cache files must be regular files without hard links.", operation="cache.path"
        )
    return descriptor


def _read_bounded(directory: int, name: str, limit: int) -> bytes:
    with os.fdopen(_regular_fd(directory, name), "rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise StorageError("Cache manifest exceeds its size limit.", operation="cache.validate")
    return data


def _write_new(directory: int, name: str, data: bytes) -> None:
    with os.fdopen(
        _regular_fd(directory, name, os.O_WRONLY | os.O_CREAT | os.O_EXCL), "wb"
    ) as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


class CacheStore:
    def __init__(
        self, paths: WorkspacePaths, *, quota_bytes: int, lock_timeout_seconds: float = 5
    ) -> None:
        if os.name != "posix":
            raise StorageError(
                "This cache locking adapter currently supports POSIX only.",
                operation="cache.configure",
                next_step="Implement and qualify a native Windows lock adapter.",
            )
        if type(quota_bytes) is not int or quota_bytes <= 0:
            raise StorageError(
                "Cache quota must be a positive integer byte count.", operation="cache.configure"
            )
        if type(lock_timeout_seconds) not in (int, float) or not 0 < lock_timeout_seconds <= 60:
            raise StorageError(
                "Cache lock timeout must be between 0 and 60 seconds.", operation="cache.configure"
            )
        self.paths, self.quota_bytes = paths, quota_bytes
        self.lock_timeout_seconds = lock_timeout_seconds
        self.root = paths.cache_path("artifacts")
        paths.ensure_directory(self.root)
        with self._locked(allow_initialize=True):
            pass

    @contextmanager
    def _locked(self, *, allow_initialize: bool = False) -> Iterator[int]:
        import fcntl

        self.paths.cache_path("artifacts")
        try:
            with directory_fd(self.root) as root_fd:
                lock_fd = _regular_fd(root_fd, ".lock", os.O_RDWR | os.O_CREAT)
                try:
                    deadline = time.monotonic() + self.lock_timeout_seconds
                    while True:
                        try:
                            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            break
                        except BlockingIOError:
                            if time.monotonic() >= deadline:
                                raise StorageError(
                                    "Cache is busy.", operation="cache.lock", retryable=True
                                ) from None
                            time.sleep(0.01)
                    names = set(os.listdir(root_fd))
                    if ".owner.json" not in names:
                        if not allow_initialize or names != {".lock"}:
                            raise StorageError(
                                "Refusing to adopt cache storage without ownership evidence.",
                                operation="cache.ownership",
                            )
                        _write_new(
                            root_fd,
                            ".owner.json",
                            canonical_json_bytes(
                                {
                                    "owner": OWNER,
                                    "classification": "regenerable",
                                    "schema_version": 1,
                                }
                            ),
                        )
                        os.fsync(root_fd)
                    marker = loads_json(_read_bounded(root_fd, ".owner.json", MANIFEST_LIMIT))
                    if marker != {
                        "owner": OWNER,
                        "classification": "regenerable",
                        "schema_version": 1,
                    }:
                        raise StorageError(
                            "Cache ownership marker is invalid.", operation="cache.ownership"
                        )
                    try:
                        yield root_fd
                    except OSError as error:
                        raise StorageError(
                            "Cache artifact operation failed safely.",
                            operation="cache.access",
                            details={"errno": error.errno},
                        ) from error
                finally:
                    # Closing the descriptor releases the lock after all exceptions too.
                    os.close(lock_fd)
        except (OSError, ValueError, SerializationError) as error:
            raise StorageError(
                "Cache filesystem operation failed safely.",
                operation="cache.access",
                details={"exception_type": type(error).__name__},
            ) from error

    @staticmethod
    def _key(key: str) -> str:
        if not isinstance(key, str) or KEY_PATTERN.fullmatch(key) is None:
            raise StorageError(
                "Cache key must be a lowercase SHA-256 identifier.", operation="cache.key"
            )
        return key

    def _read_entry(self, root_fd: int, key: str, *, verify: bool = True) -> CacheEntry:
        self._key(key)
        entry_fd = os.open(key, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root_fd)
        try:
            if set(os.listdir(entry_fd)) != {"artifact", "manifest.json"}:
                raise StorageError(
                    "Cache entry contains unexpected files.", operation="cache.validate"
                )
            raw = _read_bounded(entry_fd, "manifest.json", MANIFEST_LIMIT)
            manifest = loads_json(raw)
            if (
                not isinstance(manifest, dict)
                or manifest.get("owner") != OWNER
                or manifest.get("classification") != "regenerable"
                or manifest.get("schema_version") != 1
                or manifest.get("key") != key
                or not isinstance(manifest.get("identity"), dict)
                or cache_key(manifest["identity"]) != key
                or type(manifest.get("size_bytes")) is not int
                or manifest["size_bytes"] < 0
                or type(manifest.get("created_at_ns")) is not int
                or manifest["created_at_ns"] <= 0
                or not isinstance(manifest.get("metadata"), dict)
                or not isinstance(manifest.get("sha256"), str)
                or KEY_PATTERN.fullmatch(manifest["sha256"]) is None
            ):
                raise StorageError("Cache manifest failed validation.", operation="cache.validate")
            # Revalidate canonical-compatible metadata, including NaN/Infinity rejection.
            canonical_json_bytes(manifest)
            with os.fdopen(_regular_fd(entry_fd, "artifact"), "rb") as stream:
                size = os.fstat(stream.fileno()).st_size
                if verify:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                    if size != manifest["size_bytes"] or digest != manifest["sha256"]:
                        raise StorageError(
                            "Cache artifact does not match its manifest.",
                            operation="cache.validate",
                        )
            return CacheEntry(
                key,
                self.root / key / "artifact",
                manifest["sha256"],
                size,
                size + len(raw),
                manifest["created_at_ns"],
                manifest["metadata"],
            )
        finally:
            os.close(entry_fd)

    def get(self, key: str) -> CacheEntry | None:
        self._key(key)
        with self._locked() as root_fd:
            try:
                return self._read_entry(root_fd, key)
            except (FileNotFoundError, StorageError, SerializationError, ValueError):
                return None  # Incomplete/corrupt bytes are never accepted as cache hits.

    def _entries(self, root_fd: int) -> list[CacheEntry]:
        entries = []
        for name in os.listdir(root_fd):
            if name in (".lock", ".owner.json"):
                continue
            if KEY_PATTERN.fullmatch(name) is None:
                raise StorageError(
                    "Unrecognized cache content requires manual inspection.",
                    operation="cache.quota",
                    next_step="Inspect orphan staging files; never delete owner media.",
                )
            entries.append(self._read_entry(root_fd, name, verify=False))
        return sorted(entries, key=lambda entry: (entry.created_at_ns, entry.key))

    def usage_bytes(self) -> int:
        with self._locked() as root_fd:
            return sum(entry.stored_bytes for entry in self._entries(root_fd))

    def _remove(self, root_fd: int, key: str) -> None:
        # Validate ownership and the exact two-file shape before any unlink.
        self._read_entry(root_fd, key, verify=False)
        entry_fd = os.open(key, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root_fd)
        try:
            os.unlink("artifact", dir_fd=entry_fd)
            os.unlink("manifest.json", dir_fd=entry_fd)
            os.fsync(entry_fd)
        finally:
            os.close(entry_fd)
        os.rmdir(key, dir_fd=root_fd)
        os.fsync(root_fd)

    def remove(self, key: str) -> bool:
        self._key(key)
        with self._locked() as root_fd:
            try:
                self._remove(root_fd, key)
                return True
            except FileNotFoundError:
                return False

    def enforce_quota(self) -> list[str]:
        """FIFO eviction of owned regenerable entries; root marker/lock overhead excluded."""
        with self._locked() as root_fd:
            entries = self._entries(root_fd)
            used = sum(entry.stored_bytes for entry in entries)
            removed = []
            for entry in entries:
                if used <= self.quota_bytes:
                    break
                self._remove(root_fd, entry.key)
                used -= entry.stored_bytes
                removed.append(entry.key)
            return removed

    def put(
        self,
        source: str | Path,
        identity: dict[str, Any],
        *,
        metadata: dict[str, Any] | None = None,
        expected_sha256: str | None = None,
    ) -> CacheEntry:
        """Copy, hash, validate then promote; identity must include all producing inputs.

        The caller's identity is canonically hashed with the shared cache-key
        algorithm. Byte hash is separate. A changed result for an existing identity
        is rejected rather than silently overwriting supposedly deterministic data.
        Transient staging can require up to quota extra scratch; resource admission
        must account for it. Failure cleans only this operation's own two files.
        """
        if not isinstance(identity, dict) or (
            metadata is not None and not isinstance(metadata, dict)
        ):
            raise StorageError(
                "Cache identity and metadata must be objects.", operation="cache.put"
            )
        # Freeze the supplied recipe before hashing or waiting for another writer.
        identity = loads_json(canonical_json_bytes(identity))
        metadata = loads_json(canonical_json_bytes(metadata or {}))
        source_path = self.paths.read_path(source)
        key = self._key(cache_key(identity))
        if expected_sha256 is not None:
            self._key(expected_sha256)
        temporary = ".pending-" + uuid.uuid4().hex
        with self._locked() as root_fd:
            entries = self._entries(root_fd)
            os.mkdir(temporary, 0o700, dir_fd=root_fd)
            temp_fd = os.open(
                temporary, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root_fd
            )
            promoted = False
            try:
                with directory_fd(source_path.parent) as parent_fd:
                    source_fd = _regular_fd(parent_fd, source_path.name)
                digest, size = hashlib.sha256(), 0
                with (
                    os.fdopen(source_fd, "rb") as input_file,
                    os.fdopen(
                        _regular_fd(temp_fd, "artifact", os.O_WRONLY | os.O_CREAT | os.O_EXCL), "wb"
                    ) as output_file,
                ):
                    if os.fstat(input_file.fileno()).st_size > self.quota_bytes:
                        raise StorageError(
                            "Artifact exceeds the cache quota.", operation="cache.put"
                        )
                    while chunk := input_file.read(1024 * 1024):
                        size += len(chunk)
                        if size > self.quota_bytes:
                            raise StorageError(
                                "Artifact grew beyond the cache quota.", operation="cache.put"
                            )
                        digest.update(chunk)
                        output_file.write(chunk)
                    output_file.flush()
                    os.fsync(output_file.fileno())
                checksum = digest.hexdigest()
                if expected_sha256 is not None and checksum != expected_sha256:
                    raise StorageError(
                        "Artifact checksum validation failed.", operation="cache.put"
                    )
                manifest = {
                    "schema_version": 1,
                    "owner": OWNER,
                    "classification": "regenerable",
                    "key": key,
                    "identity": identity,
                    "sha256": checksum,
                    "size_bytes": size,
                    "created_at_ns": time.time_ns(),
                    "metadata": metadata or {},
                }
                encoded = canonical_json_bytes(manifest)
                if len(encoded) > MANIFEST_LIMIT or size + len(encoded) > self.quota_bytes:
                    raise StorageError(
                        "Artifact plus metadata exceeds the cache quota.", operation="cache.put"
                    )
                _write_new(temp_fd, "manifest.json", encoded)
                os.fsync(temp_fd)
                # Read the actual staged bytes before promotion, not just the input stream.
                with os.fdopen(_regular_fd(temp_fd, "artifact"), "rb") as verification:
                    actual_size = os.fstat(verification.fileno()).st_size
                    actual_hash = hashlib.file_digest(verification, "sha256").hexdigest()
                if actual_size != size or actual_hash != checksum:
                    raise StorageError("Staged artifact validation failed.", operation="cache.put")
                existing = next((entry for entry in entries if entry.key == key), None)
                if existing is not None:
                    validated = self._read_entry(root_fd, key)
                    if validated.sha256 != checksum:
                        raise StorageError(
                            "Cache identity produced different artifact bytes.",
                            operation="cache.put",
                        )
                    return validated
                used = sum(entry.stored_bytes for entry in entries)
                for entry in entries:
                    if used + size + len(encoded) <= self.quota_bytes:
                        break
                    self._remove(root_fd, entry.key)
                    used -= entry.stored_bytes
                os.rename(temporary, key, src_dir_fd=root_fd, dst_dir_fd=root_fd)
                promoted = True
                os.fsync(root_fd)
                return self._read_entry(root_fd, key)
            finally:
                if not promoted:
                    for filename in ("artifact", "manifest.json"):
                        try:
                            os.unlink(filename, dir_fd=temp_fd)
                        except FileNotFoundError:
                            pass
                os.close(temp_fd)
                if not promoted:
                    os.rmdir(temporary, dir_fd=root_fd)
