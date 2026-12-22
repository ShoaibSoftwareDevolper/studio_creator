"""Bounded local ffprobe adapter. Original bytes are read, never rewritten."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from personalstudio.core.atomic import directory_fd
from personalstudio.core.errors import DependencyUnavailableError, MediaProbeError, StudioError
from personalstudio.core.paths import WorkspacePaths
from personalstudio.core.timebase import NonNegativeRational, PositiveRational, Rational
from personalstudio.media.contracts import ColorMetadata, MediaRecord, StreamRecord
from personalstudio.system.processes import ProcessRunner

# Deliberately limited to self-contained formats qualified in infrastructure. MOV external
# data references are explicitly disabled. Playlists, image sequences and scripts
# need separate adapters with per-reference authorization before being supported.
_ALLOWED_FORMATS = "mov,matroska,webm,wav,mp3,flac,ogg,aac"

_UNKNOWN = {"", "N/A", "unknown", "unspecified", "reserved"}
_FIELDS = (
    "format=format_name,duration:program_version=version:"
    "stream=index,codec_type,codec_name,time_base,start_pts,start_time,duration_ts,duration,"
    "width,height,pix_fmt,avg_frame_rate,r_frame_rate,nb_frames,sample_rate,channels,"
    "channel_layout,color_primaries,color_transfer,color_space,color_range:"
    "stream_tags=rotate:stream_side_data=rotation"
)


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) and value not in _UNKNOWN else None


def _int(value: Any, *, minimum: int | None = None) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return None
    try:
        result = int(value)
    except (ValueError, OverflowError):
        return None
    if isinstance(value, str) and str(result) != value:
        return None
    return result if minimum is None or result >= minimum else None


def _decimal(value: Any, *, nonnegative: bool = False) -> Rational | None:
    if isinstance(value, bool) or not isinstance(value, (str, int, Decimal)):
        return None
    cls = NonNegativeRational if nonnegative else Rational
    try:
        return cls.from_decimal(str(value))
    except (ValueError, ValidationError, OverflowError):
        return None


def _rate(value: Any) -> PositiveRational | None:
    if not isinstance(value, str) or len(value) > 128 or not re.fullmatch(r"[0-9]+/[0-9]+", value):
        return None
    try:
        fraction = Fraction(value)
        return PositiveRational.from_fraction(fraction)
    except (ValueError, ZeroDivisionError, ValidationError):
        return None


def _stream(raw: dict[str, Any]) -> StreamRecord:
    try:
        return _normalize_stream(raw)
    except (ValidationError, ValueError, TypeError, OverflowError, RecursionError):
        raise MediaProbeError(
            "Probe stream metadata violates the contract", operation="media.probe.parse"
        ) from None


def _normalize_stream(raw: dict[str, Any]) -> StreamRecord:
    warnings: list[str] = []
    index = _int(raw.get("index"), minimum=0)
    if index is None:
        raise MediaProbeError("Probe stream lacks a valid index", operation="media.probe.parse")
    kind = raw.get("codec_type")
    if not isinstance(kind, str) or kind not in {
        "video",
        "audio",
        "subtitle",
        "data",
        "attachment",
    }:
        kind = "unknown"
    time_base = _rate(raw.get("time_base"))
    duration_pts = _int(raw.get("duration_ts"), minimum=0)
    if duration_pts is not None and time_base is not None:
        duration = NonNegativeRational.from_fraction(duration_pts * time_base.fraction)
        duration_source = "duration_pts"
    else:
        duration = _decimal(raw.get("duration"), nonnegative=True)
        duration_source = "stream_decimal" if duration is not None else None
    if time_base is None:
        warnings.append("source_time_base_unknown")
    if duration is None:
        warnings.append("stream_duration_unknown")
    rotation = None
    side_data = raw.get("side_data_list", [])
    if isinstance(side_data, list):
        for item in side_data:
            if isinstance(item, dict) and "rotation" in item:
                rotation = _decimal(item["rotation"])
                break
    if rotation is None and isinstance(raw.get("tags"), dict):
        rotation = _decimal(raw["tags"].get("rotate"))
    color_range = {"tv": "limited", "pc": "full"}.get(_text(raw.get("color_range")))
    color = ColorMetadata(
        primaries=_text(raw.get("color_primaries")),
        transfer=_text(raw.get("color_transfer")),
        matrix=_text(raw.get("color_space")),
        range=color_range,
        pixel_format=_text(raw.get("pix_fmt")),
        alpha=None,
    )
    try:
        return StreamRecord(
            index=index,
            kind=kind,
            codec=_text(raw.get("codec_name")),
            time_base=time_base,
            start_pts=_int(raw.get("start_pts")),
            start_time=_decimal(raw.get("start_time")),
            duration_pts=duration_pts,
            duration=duration,
            duration_source=duration_source,
            width=_int(raw.get("width"), minimum=1),
            height=_int(raw.get("height"), minimum=1),
            average_frame_rate=_rate(raw.get("avg_frame_rate")),
            nominal_frame_rate=_rate(raw.get("r_frame_rate")),
            frame_rate_mode="unknown",
            frame_count=_int(raw.get("nb_frames"), minimum=0),
            sample_rate=_int(raw.get("sample_rate"), minimum=1),
            channels=_int(raw.get("channels"), minimum=1),
            channel_layout=_text(raw.get("channel_layout")),
            rotation_degrees=rotation,
            color=color,
            warnings=tuple(warnings),
        )
    except ValidationError:
        raise MediaProbeError(
            "Probe stream metadata violates the contract", operation="media.probe.parse"
        ) from None


def parse_probe_payload(
    payload: Any,
    *,
    source_path: str,
    content_sha256: str,
    size_bytes: int,
    source_location: str = "workspace",
    probe_version: str | None = None,
) -> MediaRecord:
    """Parse selected evidence without retaining filename, arbitrary tags or stderr."""
    if not isinstance(payload, dict) or not isinstance(payload.get("streams"), list):
        raise MediaProbeError("Probe response has no stream list", operation="media.probe.parse")
    raw_streams = payload["streams"]
    if not raw_streams or not all(isinstance(item, dict) for item in raw_streams):
        raise MediaProbeError("Probe response has no usable streams", operation="media.probe.parse")
    streams = tuple(_stream(raw) for raw in raw_streams)
    if len({s.index for s in streams}) != len(streams):
        raise MediaProbeError(
            "Probe returned duplicate stream indices", operation="media.probe.parse"
        )
    format_info = payload.get("format")
    if not isinstance(format_info, dict):
        format_info = {}
    duration = _decimal(format_info.get("duration"), nonnegative=True)
    version_info = payload.get("program_version")
    if probe_version is None and isinstance(version_info, dict):
        probe_version = _text(version_info.get("version"))
    try:
        return MediaRecord(
            media_id=f"media:{content_sha256}",
            source_path=source_path,
            source_location=source_location,
            content_sha256=content_sha256,
            size_bytes=size_bytes,
            container=_text(format_info.get("format_name")),
            duration=duration,
            duration_source="format_decimal" if duration is not None else None,
            streams=streams,
            probe_version=probe_version,
            warnings=("container_duration_unknown",) if duration is None else (),
        )
    except ValidationError:
        raise MediaProbeError(
            "Probe metadata violates the media contract", operation="media.probe.parse"
        ) from None


def _invalid_json_constant(value: str) -> None:
    raise ValueError("non-finite values are not JSON")


def probe_media(
    path: str | Path,
    *,
    workspace: WorkspacePaths,
    runner: ProcessRunner | None = None,
    ffprobe: str = "ffprobe",
    timeout: float = 30.0,
    capture_limit_bytes: int = 1_048_576,
) -> MediaRecord:
    """Probe one pinned local file with a narrow, non-playlist demuxer allowlist."""
    try:
        resolved = workspace.read_path(path)
        # Pin the checked inode. Neither hash nor child process reopens the user
        # pathname, so replacing it with a symlink cannot redirect this operation.
        with directory_fd(resolved.parent) as parent_fd:
            source_fd = os.open(
                resolved.name,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK,
                dir_fd=parent_fd,
            )
        try:
            before = os.fstat(source_fd)
            if not stat.S_ISREG(before.st_mode):
                raise MediaProbeError("Media input is not a regular file", operation="media.probe")
            if before.st_size == 0:
                raise MediaProbeError("Media input is empty", operation="media.probe")
            with os.fdopen(os.dup(source_fd), "rb") as source:
                content_hash = hashlib.file_digest(source, "sha256").hexdigest()
            os.lseek(source_fd, 0, os.SEEK_SET)
            result = (runner or ProcessRunner()).run(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "file",
                    "-format_whitelist",
                    _ALLOWED_FORMATS,
                    "-enable_drefs",
                    "0",
                    "-use_absolute_path",
                    "0",
                    "-show_streams",
                    "-show_format",
                    "-show_program_version",
                    "-show_entries",
                    _FIELDS,
                    "-of",
                    "json",
                    "-i",
                    f"/proc/self/fd/{source_fd}",
                ],
                cwd=workspace.root,
                timeout=timeout,
                capture_limit_bytes=capture_limit_bytes,
                pass_fds=(source_fd,),
            )
            if result.stdout_truncated:
                raise MediaProbeError(
                    "Probe response exceeded its capture limit",
                    operation="media.probe",
                    next_step="Increase the explicit probe capture limit for this input",
                )
            after = os.fstat(source_fd)
            if (
                before.st_dev,
                before.st_ino,
                before.st_size,
                before.st_mtime_ns,
                before.st_ctime_ns,
            ) != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                raise MediaProbeError(
                    "Media changed while being probed", operation="media.probe", retryable=True
                )
        finally:
            os.close(source_fd)
        try:
            payload = json.loads(
                result.stdout, parse_float=Decimal, parse_constant=_invalid_json_constant
            )
        except (ValueError, TypeError):
            raise MediaProbeError(
                "Probe did not return valid JSON", operation="media.probe.parse"
            ) from None
        try:
            relative = resolved.relative_to(workspace.root).as_posix()
            location = "workspace"
        except ValueError:
            relative = f"external/{content_hash}"
            location = "registered_external"
        return parse_probe_payload(
            payload,
            source_path=relative,
            source_location=location,
            content_sha256=content_hash,
            size_bytes=before.st_size,
        )
    except (DependencyUnavailableError, MediaProbeError):
        raise
    except (StudioError, OSError) as exc:
        raise MediaProbeError(
            "Media could not be probed",
            operation="media.probe",
            details={"cause": type(exc).__name__},
            next_step="Check the registered file and supported MOV/MP4, Matroska/WebM or WAV container",
        ) from None
