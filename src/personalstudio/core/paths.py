"""Central workspace policy; originals/deliveries are read-only to foundation writers."""

from __future__ import annotations

import os
import re
import shutil
import stat
import uuid
from pathlib import Path

from personalstudio.core.atomic import atomic_write_bytes, atomic_write_json, directory_fd
from personalstudio.core.errors import WorkspacePathError

_PROTECTED_COMPONENTS = {
    "raw",
    "delivery",
    "revisions",
    "references",
    "brand",
    "assets",
    "music",
    "brief",
    "feedback",
}
_RESERVED_NAMES = {
    "con",
    "prn",
    "aux",
    "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}


def validate_name(name: str) -> str:
    if not isinstance(name, str) or not name or len(name.encode("utf-8")) > 180:
        raise WorkspacePathError("Name must contain 1–180 UTF-8 bytes")
    if name != name.strip() or name.endswith(".") or name in {".", ".."}:
        raise WorkspacePathError("Name has ambiguous leading/trailing characters")
    if (
        any(ord(c) < 32 or c in '/\\<>:"|?*' for c in name)
        or name.split(".")[0].casefold() in _RESERVED_NAMES
    ):
        raise WorkspacePathError("Name contains reserved characters or a reserved filename")
    return name


def _lexical(path: str | Path) -> Path:
    raw = os.fspath(path)
    if (
        not isinstance(raw, str)
        or not raw
        or "\x00" in raw
        or "\\" in raw
        or re.match(r"^[A-Za-z]:", raw)
    ):
        raise WorkspacePathError("Path is empty or uses an unsupported/ambiguous syntax")
    if ".." in Path(raw).parts or raw.startswith("~"):
        raise WorkspacePathError("Parent traversal and implicit home expansion are not permitted")
    return Path(raw)


def _inspect_chain(path: Path) -> None:
    current = Path(path.anchor)
    for part in path.parts[1:]:
        try:
            # Case-fold collisions are errors, even on case-sensitive Linux.
            alternatives = [
                entry.name
                for entry in current.iterdir()
                if entry.name.casefold() == part.casefold()
            ]
            if alternatives and alternatives != [part]:
                raise WorkspacePathError("Path component has ambiguous or incorrect casing")
            current = current / part
            info = current.lstat()
        except FileNotFoundError:
            return
        except OSError as exc:
            raise WorkspacePathError(
                "Cannot inspect path safely", details={"errno": exc.errno}
            ) from exc
        if stat.S_ISLNK(info.st_mode):
            raise WorkspacePathError("Symbolic links are not permitted in managed paths")


class WorkspacePaths:
    def __init__(self, root: str | Path, external_read_roots=()):
        self.root = _lexical(root).absolute()
        _inspect_chain(self.root)
        if not self.root.is_dir():
            raise WorkspacePathError("Workspace root must be an existing directory")
        requested_roots = tuple(_lexical(p) for p in external_read_roots)
        if any(not path.is_absolute() for path in requested_roots):
            raise WorkspacePathError("External read roots must be explicit absolute paths")
        self.external_read_roots = requested_roots
        for path in self.external_read_roots:
            _inspect_chain(path)
            if not path.is_absolute() or path == Path(path.anchor) or not path.exists():
                raise WorkspacePathError(
                    "External read roots must identify existing specific files or folders"
                )

    def _workspace(self, path: str | Path) -> Path:
        value = _lexical(path)
        candidate = value if value.is_absolute() else self.root / value
        if not candidate.is_relative_to(self.root):
            raise WorkspacePathError("Writes must remain inside the approved workspace")
        _inspect_chain(candidate)
        return candidate

    def read_path(self, path: str | Path) -> Path:
        value = _lexical(path)
        candidate = value if value.is_absolute() else self.root / value
        permitted = candidate.is_relative_to(self.root) or any(
            candidate == root or (root.is_dir() and candidate.is_relative_to(root))
            for root in self.external_read_roots
        )
        if not permitted:
            raise WorkspacePathError("External input has no explicit read-only root authorization")
        _inspect_chain(candidate)
        return candidate

    def is_protected(self, path: str | Path) -> bool:
        candidate = self._workspace(path)
        parts = candidate.relative_to(self.root).parts
        return any(part.casefold() in _PROTECTED_COMPONENTS for part in parts)

    def write_path(self, path: str | Path, *, exclusive: bool = False) -> Path:
        candidate = self._workspace(path)
        if candidate == self.root or self.is_protected(candidate):
            raise WorkspacePathError(
                "Original media, owner assets, revisions and deliveries are protected"
            )
        try:
            info = candidate.lstat()
        except FileNotFoundError:
            return candidate
        if not stat.S_ISREG(info.st_mode) and not stat.S_ISDIR(info.st_mode):
            raise WorkspacePathError("Only regular managed files/directories may be written")
        if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
            raise WorkspacePathError("Hard-linked files cannot be modified")
        if exclusive:
            raise WorkspacePathError("Exclusive output destination already exists")
        return candidate

    def ensure_directory(self, path: str | Path) -> Path:
        candidate = self.write_path(path)
        with directory_fd(candidate, create=True):
            pass
        return candidate

    def cache_path(self, relative: str | Path) -> Path:
        value = _lexical(relative)
        if value.is_absolute():
            raise WorkspacePathError("Cache names must be relative")
        return self.write_path(Path(".cache") / value)

    def unique_output_path(
        self, directory: str | Path, *, stem: str = "output", suffix: str = ".bin"
    ) -> Path:
        validate_name(stem)
        if not re.fullmatch(r"\.[A-Za-z0-9]{1,12}", suffix):
            raise WorkspacePathError("Output suffix must be a simple file extension")
        directory = self.ensure_directory(directory)
        return self.write_path(directory / f"{stem}-{uuid.uuid4().hex}{suffix}", exclusive=True)

    def write_bytes(self, path: str | Path, data: bytes, *, overwrite: bool = False) -> Path:
        return atomic_write_bytes(
            self.write_path(path, exclusive=not overwrite), data, overwrite=overwrite
        )

    def write_json(self, path: str | Path, data, *, overwrite: bool = False) -> Path:
        return atomic_write_json(
            self.write_path(path, exclusive=not overwrite), data, overwrite=overwrite
        )

    def delete_regenerable(self, path: str | Path) -> None:
        candidate = self._workspace(path)
        relative = candidate.relative_to(self.root)
        allowed = (relative.parts[:1] == (".cache",) and len(relative.parts) > 1) or (
            relative.parts[:2] == (".state", "tmp") and len(relative.parts) > 2
        )
        if not allowed or self.is_protected(candidate):
            raise WorkspacePathError(
                "Deletion is limited to named regenerable cache/scratch children"
            )
        with directory_fd(candidate.parent) as parent:
            try:
                info = os.stat(candidate.name, dir_fd=parent, follow_symlinks=False)
            except FileNotFoundError:
                return
            if stat.S_ISLNK(info.st_mode) or info.st_nlink > 1 and stat.S_ISREG(info.st_mode):
                raise WorkspacePathError("Refusing cleanup of a linked artifact")
            if stat.S_ISDIR(info.st_mode):
                if not shutil.rmtree.avoids_symlink_attacks:
                    raise WorkspacePathError("Symlink-resistant directory cleanup is unavailable")
                shutil.rmtree(candidate.name, dir_fd=parent)
            elif stat.S_ISREG(info.st_mode):
                os.unlink(candidate.name, dir_fd=parent)
            else:
                raise WorkspacePathError("Refusing cleanup of a special file")
            os.fsync(parent)
