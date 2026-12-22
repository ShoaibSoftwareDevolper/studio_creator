"""Explicit primary clip under a selected graphics instance. No implied track mixing."""

import json
import os
from fractions import Fraction
from pathlib import Path

from personalstudio.intelligence.source import pinned
from personalstudio.media.contracts import ArtifactRef
from personalstudio.timeline.sources import map_frame

from .compiler import check


def placement(store, t, p, video):
    check(
        p.backend == "skia" and p.mode == "movie" and not t.transitions,
        "Source requires Skia movie without transitions",
    )
    clips = [c for c in t.clips if c.scene == p.scene]
    v = next((c for c in t.clips if c.id == video and c.source), None)
    tracks = {x.id: x for x in t.tracks}
    check(
        len(clips) == 1 and v and tracks[v.track].role == "primary",
        "Need one instance and a primary clip",
    )
    g = clips[0]
    check(
        all(
            c.enabled and not c.transform and tracks[c.track].visible and tracks[c.track].enabled
            for c in (v, g)
        ),
        "Hidden or transformed clip",
    )
    b = next(b for b in t.sources if b.id == v.source)
    color = b.color
    check(
        b.kind == "video"
        and b.role == "Raw"
        and b.path.lower().endswith(".mp4")
        and color.transfer == color.primaries == color.matrix == "bt709"
        and color.range == "limited"
        and color.pixel_format == "yuv420p",
        "Require limited Rec.709 original MP4",
    )
    with pinned(store.paths, b.path, b.sha256, max_bytes=32 * 1024**2) as (fd, _):
        ref = ArtifactRef(
            path=b.path,
            content_sha256=b.sha256,
            size_bytes=os.fstat(fd).st_size,
            media_type="video/mp4",
            producer="original",
        )
    start = g.span.start + p.span.start - int(g.source_in.fraction * p.fps.fraction)
    end = start + len(p.frames)
    check(
        max(v.span.start, g.span.start) <= start < end <= min(v.span.end, g.span.end)
        and end - start <= 32,
        "Instance range",
    )
    check(
        not any(
            c not in (v, g)
            and c.enabled
            and not c.audio
            and c.span.start < end
            and c.span.end > start
            for c in t.clips
        ),
        "Additional overlapping clips",
    )
    path = Path(b.manifest).parent / "timing-index.jsonl"
    with pinned(store.paths, path, b.index_hash, max_bytes=1024**2):
        check(len(store.media.read_index(path)) <= 480, "Source too long")
    samples = []
    for f in range(start, end):
        row = map_frame(store.media, t, v.id, f)
        a = row["presentation"]
        samples.append(dict(master=f, index=a.source_frame_index, pts=str(a.pts)))
    check(
        all(s["index"] == samples[0]["index"] + i for i, s in enumerate(samples)),
        "Require contiguous source selection",
    )
    return ref, dict(
        samples=samples,
        stream=b.stream,
        time_base=str(b.time_base.fraction),
        clip=video,
        instance=g.id,
    )


def prepare_video(stage, ref, placement, p):
    with pinned(stage.service.paths, ref.path, ref.content_sha256, max_bytes=32 * 1024**2) as (
        fd,
        _,
    ):
        stage.service.paths.write_bytes(stage.path / "source.mp4", os.pread(fd, ref.size_bytes, 0))
    args = [
        "-protocol_whitelist",
        "file",
        "-enable_drefs",
        "0",
        "-use_absolute_path",
        "0",
        "-f",
        "mov",
        "-threads",
        "2",
        "-i",
        "source.mp4",
    ]
    data = json.loads(
        stage.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                str(placement["stream"]),
                "-show_streams",
                "-show_frames",
                "-show_entries",
                "frame=pts,width,height",
                "-of",
                "json",
                *args,
            ],
            label="source check",
        ).stdout
    )
    s = data["streams"][0]
    w, h = s["width"], s["height"]
    rows = data["frames"]
    check(
        s["codec_name"] == "h264"
        and s["sample_aspect_ratio"] == "1:1"
        and not s.get("side_data_list")
        and w * p.canvas.height == h * p.canvas.width
        and max(w, h) <= 1920,
        "Source geometry or codec",
    )
    tb = Fraction(s["time_base"])
    check(
        str(tb) == placement["time_base"]
        and len(rows) <= 480
        and all(
            (r["width"], r["height"]) == (w, h)
            and (r["pts"] - rows[0]["pts"]) * tb == i / p.fps.fraction
            for i, r in enumerate(rows)
        ),
        "Require constant geometry and matching CFR",
    )
    samples = placement["samples"]
    check(
        samples[-1]["index"] < len(rows)
        and all(str(rows[r["index"]]["pts"]) == r["pts"] for r in samples),
        "Original timing drift",
    )
    graph = f"trim=start_frame={samples[0]['index']}:end_frame={samples[-1]['index'] + 1},setpts=PTS-STARTPTS,zscale=matrixin=709:rangein=limited:primariesin=709:transferin=709:matrix=gbr:transfer=iec61966-2-1:primaries=709:range=full,format=gbrp,format=rgb24"
    stage.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-n",
            "-filter_threads",
            "2",
            *args,
            "-map",
            "0:" + str(s["index"]),
            "-an",
            "-vf",
            graph,
            "-fps_mode",
            "passthrough",
            "-start_number",
            "0",
            "-threads",
            "2",
            "under%d.png",
        ],
        label="trim",
    )
