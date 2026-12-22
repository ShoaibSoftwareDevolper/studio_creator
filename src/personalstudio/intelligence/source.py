"""Pin authorized self-contained media; never reopen arbitrary input paths in CV."""

import hashlib
import os
import stat
from contextlib import contextmanager

from personalstudio.core.atomic import directory_fd

from .models import AnalysisError


@contextmanager
def pinned(paths, source, expected=None, *, max_bytes=None):
    path = paths.read_path(source)
    with directory_fd(path.parent) as parent:
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or not before.st_size:
            raise AnalysisError(
                "SOURCE_IDENTITY_MISMATCH", "Expected a nonempty regular single-link source"
            )
        if max_bytes is not None and before.st_size > max_bytes:
            raise AnalysisError(
                "ANALYSIS_LIMIT_EXCEEDED", "Evidence file exceeds its bounded reader limit"
            )
        with os.fdopen(os.dup(fd), "rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        os.lseek(fd, 0, os.SEEK_SET)
        if expected and digest != expected:
            raise AnalysisError("SOURCE_IDENTITY_MISMATCH", "Source content changed")
        yield fd, digest
        after = os.fstat(fd)
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        ):
            raise AnalysisError("SOURCE_IDENTITY_MISMATCH", "Source changed while decoding")
    finally:
        os.close(fd)


def input_args(fd, container):
    args = [
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        "mov,matroska,webm,wav,mp3,flac,ogg,aac",
    ]
    if "mov" in (container or "").split(","):
        args += ["-enable_drefs", "0", "-use_absolute_path", "0"]
    return [*args, "-i", f"/proc/self/fd/{fd}"]
