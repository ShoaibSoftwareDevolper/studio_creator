"""Sanitized JSON logging with bounded, descriptor-relative local rotation."""

from __future__ import annotations

import fcntl
import json
import logging
import math
import os
import re
import stat
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

_SENSITIVE = re.compile(
    r"(?i)(authorization|password|passwd|secret|token|api[_-]?key|credential|cookie)"
)
_URL = re.compile(r"https?://[^\s<>\"']+")
# Quoted values may contain spaces. Header credentials/cookies consume the rest of
# their line intentionally: retaining less diagnostic text is safer than guessing.
_HEADER = re.compile(
    r"(?im)(\b(?:authorization|proxy-authorization|cookie|set-cookie)\s*[\"']?\s*[:=]\s*)[^\r\n]+"
)
_SECRET_TEXT = re.compile(
    r"""(?ix)(["']?\b[\w-]*(?:token|password|passwd|secret|credential|api[_-]?key)[\w-]*["']?\s*[:=]\s*)
    (?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s,;\}\]]+)"""
)
_BEARER = re.compile(r"(?i)(\bbearer\s+)[^\s,;\"']+")
_QUOTED_PATH = re.compile(
    r"""["'](?:/(?:home|Users|tmp|mnt|media|run|var)/|[A-Za-z]:\\)[^\r\n]*?["']"""
)
_PRIVATE_PATH = re.compile(r"(?<![\w:/])/(?:home|Users|tmp|mnt|media|run|var)/[^\r\n\"'<>]+")
_WINDOWS_PATH = re.compile(r"(?i)\b[A-Z]:\\[^\r\n\"'<>]+")


def redact(text: str) -> str:
    """Conservative common-secret filtering; callers must avoid logging raw secrets."""

    def safe_url(match: re.Match[str]) -> str:
        try:
            url = urlsplit(match.group(0))
            return f"{url.scheme}://{url.hostname or '[host]'}/[REDACTED]"
        except ValueError:
            return "[REDACTED_URL]"

    text = _URL.sub(safe_url, str(text))
    text = _HEADER.sub(r"\1[REDACTED]", text)
    text = _SECRET_TEXT.sub(r"\1[REDACTED]", text)
    text = _BEARER.sub(r"\1[REDACTED]", text)
    text = _QUOTED_PATH.sub("[LOCAL_PATH]", text)
    text = _PRIVATE_PATH.sub("[LOCAL_PATH]", text)
    return _WINDOWS_PATH.sub("[LOCAL_PATH]", text)


def sanitize(value: Any) -> Any:
    """Recursively sanitize logging/error data, never arbitrary application data."""
    if isinstance(value, dict):
        return {
            str(k): "[REDACTED]" if _SENSITIVE.search(str(k)) else sanitize(v)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [sanitize(v) for v in value]
    if isinstance(value, Path):
        return "[LOCAL_PATH]"
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, float) and not math.isfinite(value):
        return "[NONFINITE]"
    if value is None or isinstance(value, (int, float, bool)):
        return value
    return f"[{type(value).__name__}]"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "schema_version": 1,
            "level": record.levelname,
            "event": redact(record.getMessage()),
            "operation_id": getattr(record, "operation_id", None),
            "job_id": getattr(record, "job_id", None),
            "details": sanitize(getattr(record, "details", {})),
        }
        return json.dumps(sanitize(payload), ensure_ascii=False, sort_keys=True, allow_nan=False)


class SafeRotatingHandler(logging.Handler):
    """Linux local logs: pinned parent, nofollow opens, flock-coordinated rotation."""

    def __init__(self, directory: Path, max_bytes: int, backup_count: int):
        from personalstudio.core.atomic import directory_fd

        super().__init__()
        self.max_bytes = max_bytes
        self.backup_count = backup_count
        self._directory_context = directory_fd(directory)
        self._parent = self._directory_context.__enter__()
        self._lock_fd = None
        try:
            self._lock_fd = self._open(".studio.lock")
            fd = self._open("studio.jsonl")
            os.close(fd)
        except BaseException:
            self.close()
            raise

    def _open(self, name: str) -> int:
        fd = os.open(
            name,
            os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
            0o600,
            dir_fd=self._parent,
        )
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            os.close(fd)
            raise OSError("Refusing a linked or non-regular log")
        return fd

    def emit(self, record: logging.LogRecord) -> None:
        data = (self.format(record) + "\n").encode("utf-8")
        if len(data) > self.max_bytes:
            data = (
                json.dumps(
                    {
                        "schema_version": 1,
                        "level": record.levelname,
                        "event": "Oversized log event omitted",
                        "truncated": True,
                    }
                )
                + "\n"
            ).encode()
        fcntl.flock(self._lock_fd, fcntl.LOCK_EX)
        try:
            fd = self._open("studio.jsonl")
            try:
                rotate = os.fstat(fd).st_size + len(data) > self.max_bytes
            finally:
                os.close(fd)
            if rotate:
                # rename/unlink act on directory entries; a raced symlink is never followed.
                for n in range(self.backup_count, 0, -1):
                    source = "studio.jsonl" if n == 1 else f"studio.jsonl.{n - 1}"
                    try:
                        os.replace(
                            source,
                            f"studio.jsonl.{n}",
                            src_dir_fd=self._parent,
                            dst_dir_fd=self._parent,
                        )
                    except FileNotFoundError:
                        pass
            fd = self._open("studio.jsonl")
            try:
                view = memoryview(data)
                while view:
                    view = view[os.write(fd, view) :]
            finally:
                os.close(fd)
        finally:
            fcntl.flock(self._lock_fd, fcntl.LOCK_UN)

    def close(self) -> None:
        if getattr(self, "_lock_fd", None) is not None:
            os.close(self._lock_fd)
            self._lock_fd = None
        if getattr(self, "_parent", None) is not None:
            self._directory_context.__exit__(None, None, None)
            self._parent = None
        super().close()


def configure_logging(paths, *, max_bytes: int = 1_048_576, backup_count: int = 3):
    """Create one local logger; never reconfigure root/global logging."""
    if (
        type(max_bytes) is not int
        or type(backup_count) is not int
        or max_bytes < 1024
        or backup_count < 1
    ):
        raise ValueError("Log rotation needs at least 1024 bytes and one backup")
    directory = paths.ensure_directory(".state/logs")
    paths.write_path(directory / "studio.jsonl")
    paths.write_path(directory / ".studio.lock")
    for n in range(1, backup_count + 1):
        paths.write_path(directory / f"studio.jsonl.{n}")
    logger = logging.getLogger(f"personalstudio.{hash(paths.root)}")
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)
    handler = SafeRotatingHandler(directory, max_bytes, backup_count)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger
