"""Descriptor-relative atomic writes. Caller supplies an authorized destination."""

from __future__ import annotations

import os
import stat
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from personalstudio.core.errors import StorageError, WorkspacePathError
from personalstudio.core.serialization import canonical_json_bytes


@contextmanager
def directory_fd(directory: str | Path, *, create: bool = False):
    """Walk absolute directories with O_NOFOLLOW; never resolve through a symlink."""
    if os.name != "posix" or not hasattr(os, "O_NOFOLLOW"):
        raise WorkspacePathError(
            "Secure descriptor-relative writes require the qualified POSIX adapter"
        )
    path = Path(directory).absolute()
    if ".." in path.parts:
        raise WorkspacePathError("Parent traversal is not permitted")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    fd = os.open(path.anchor, flags)
    try:
        for part in path.parts[1:]:
            if create:
                try:
                    os.mkdir(part, mode=0o700, dir_fd=fd)
                except FileExistsError:
                    pass
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
    except OSError as exc:
        os.close(fd)
        raise WorkspacePathError(
            "Directory is unavailable or contains an unsafe link",
            operation="open_directory",
            details={"errno": exc.errno},
        ) from exc
    try:
        yield fd
    finally:
        os.close(fd)


def atomic_write_bytes(path: str | Path, data: bytes, *, overwrite: bool = True) -> Path:
    destination = Path(path).absolute()
    if not isinstance(data, bytes):
        raise TypeError("atomic_write_bytes requires bytes")
    temporary = f".{destination.name}.{uuid.uuid4().hex}.partial"
    with directory_fd(destination.parent, create=True) as parent:
        try:
            try:
                entry = os.stat(destination.name, dir_fd=parent, follow_symlinks=False)
                if not stat.S_ISREG(entry.st_mode) or entry.st_nlink > 1:
                    raise WorkspacePathError(
                        "Refusing to replace a linked or non-regular destination"
                    )
                if not overwrite:
                    raise FileExistsError(destination.name)
            except FileNotFoundError:
                pass
            fd = os.open(
                temporary,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=parent,
            )
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            if overwrite:
                os.replace(temporary, destination.name, src_dir_fd=parent, dst_dir_fd=parent)
            else:
                os.link(
                    temporary,
                    destination.name,
                    src_dir_fd=parent,
                    dst_dir_fd=parent,
                    follow_symlinks=False,
                )
                os.unlink(temporary, dir_fd=parent)
            os.fsync(parent)
        except WorkspacePathError:
            raise
        except OSError as exc:
            raise StorageError(
                "Atomic output publication failed",
                operation="atomic_write",
                details={"errno": exc.errno},
                next_step="Check destination ownership, existence and free space.",
            ) from exc
        finally:
            try:
                os.unlink(temporary, dir_fd=parent)
            except FileNotFoundError:
                pass
    return destination


def atomic_write_json(path: str | Path, data: Any, *, overwrite: bool = True) -> Path:
    return atomic_write_bytes(path, canonical_json_bytes(data) + b"\n", overwrite=overwrite)
