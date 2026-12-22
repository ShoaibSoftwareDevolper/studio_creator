"""Signature dispatch and ProcessRunner boundaries."""

import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path

from personalstudio.core.hashing import content_hash
from personalstudio.intelligence.source import input_args

from .models import AssetError, Extraction, Preview

RECIPE = dict(
    schema=2,
    edge=320,
    orientation="exif/display",
    background="straight RGBA, neutral gray measurements",
    decoder="ffprobe + PyAV first frame",
)
SIGNATURES = (
    (b"\x89PNG\r\n\x1a\n", "image", "PNG"),
    (b"\xff\xd8\xff", "image", "JPEG"),
    (b"\x00\x01\x00\x00", "font", "TTF"),
    (b"OTTO", "font", "OTF"),
    (b"ttcf", "resource", "TTC"),
    (b"8BPS", "resource", "PSD"),
    (b"\x1aE\xdf\xa3", "media", "matroska"),
    (b"fLaC", "media", "flac"),
    (b"OggS", "media", "ogg"),
    (b"ID3", "media", "mp3"),
)
FIELDS = (
    "format=format_name,duration,bit_rate:program_version=version:"
    "stream=index,codec_type,codec_name,bit_rate,width,height,avg_frame_rate,sample_rate,channels,"
    "color_primaries,color_transfer,color_space,color_range:stream_side_data=rotation:"
    "stream_disposition=attached_pic:format_tags=title,artist,album,genre,bpm,mood,tbpm:"
    "stream_tags=rotate,title,artist,album,genre,bpm,mood,tbpm"
)


def recipe():
    try:
        return content_hash(
            dict(
                RECIPE,
                packages={
                    name: importlib.metadata.version(name)
                    for name in (
                        "av",
                        "numpy",
                        "opencv-python-headless",
                        "pillow",
                        "fonttools",
                        "scenedetect",
                    )
                },
            )
        )
    except importlib.metadata.PackageNotFoundError:
        raise AssetError(
            "RESOURCE_BLOCKED", "Sync the locked analysis group before scanning"
        ) from None


def detect(fd, path):
    b = os.pread(fd, 64, 0)
    for signature, kind, fmt in SIGNATURES:
        if b.startswith(signature):
            return kind, fmt
    if b.startswith(b"RIFF"):
        if b[8:12] == b"WEBP":
            return "image", "WEBP"
        if b[8:12] == b"WAVE":
            return "media", "wav"
    if b[4:8] in (b"ftyp", b"moov", b"mdat", b"wide"):
        return "media", "mov"
    if b[:1] == b"\xff" and len(b) > 1 and b[1] & 0xE0 == 0xE0:
        return "media", "aac" if b[1] & 0xF6 == 0xF0 else "mp3"
    return "resource", "CUBE" if Path(path).suffix.lower() == ".cube" else "unknown"


def worker(stage, request, fds=()):
    (stage.path / "input.json").write_text(json.dumps(request))
    stage.run(
        [sys.executable, "-m", "personalstudio.assets.worker"],
        label="asset-worker",
        pass_fds=fds,
        timeout=60,
    )


def decode(lib, stage, items, stats):
    if not items:
        return
    batch = []
    for fd, r in items:
        kind, fmt = detect(fd, r.path)
        probe = None
        if kind == "media":
            p = stage.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-threads",
                    "1",
                    "-probesize",
                    "4000000",
                    "-analyzeduration",
                    "3000000",
                    "-show_entries",
                    FIELDS,
                    "-of",
                    "json",
                    *input_args(fd, fmt),
                ],
                pass_fds=(fd,),
                label="asset-probe",
                timeout=20,
                check=False,
                capture_limit_bytes=65536,
            )
            if not (p.returncode or p.stdout_truncated):
                probe = json.loads(p.stdout)
        batch.append((fd, kind, fmt, probe))
    worker(stage, {"items": batch}, tuple(fd for fd, _ in items))
    for i, ((fd, r), (value, seconds)) in enumerate(
        zip(items, lib.read_json(stage.path / "result.json"), strict=True)
    ):
        x = r.extraction = Extraction.model_validate(value)
        if x.validation == "qualified":
            stats["qualified"] += 1
            if x.category in ("image", "video"):
                start = time.monotonic()
                entry = lib.cache.put(
                    stage.path / f"{i}.png",
                    dict(source=r.sha256, recipe=r.recipe, stream=x.metadata.get("timestamp")),
                )
                x.preview = Preview(key=entry.key, sha256=entry.sha256)
                stats["decoded"] += 1
                stats["preview_pipeline_seconds"] += seconds + time.monotonic() - start
                marker = Path(".state/asset-derivatives") / entry.sha256
                if not lib.paths.read_path(marker).exists():
                    lib.paths.ensure_directory(marker.parent)
                    lib.paths.write_json(marker, {"type": "thumbnail"})
        else:
            stats[x.validation] += 1


def snapshot(lib, r):
    ref = r.extraction.preview
    if not ref:
        raise AssetError("PREVIEW_UNAVAILABLE", "No qualified preview")
    from personalstudio.intelligence.source import pinned

    entry = lib.cache.get(ref.key)
    if not entry or entry.sha256 != ref.sha256:
        raise AssetError("PREVIEW_UNAVAILABLE", "Preview evicted. Refresh this location")
    with pinned(lib.paths, entry.path, ref.sha256, max_bytes=524288) as (fd, _):
        return os.pread(fd, 524288, 0)
