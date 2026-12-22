"""External immutable evidence, never source bytes or full indexes in snapshots."""

import re
from bisect import bisect_right
from fractions import Fraction
from pathlib import Path

from personalstudio.assets.lineage import verify_lineage
from personalstudio.core.errors import StudioError
from personalstudio.core.hashing import content_hash
from personalstudio.core.timebase import (
    Rational,
    RoundingMode,
    SourceTimestamp,
    TimeBase,
    frame_to_time,
    time_to_sample,
)
from personalstudio.intelligence.clock import validate_clock
from personalstudio.intelligence.models import fraction
from personalstudio.intelligence.source import pinned

from .models import Binding, TimelineError, require


def q(value):
    return Rational.from_fraction(Fraction(value))


def video_bounds(rows):
    clock = validate_clock(rows)
    require(
        not clock["gaps"]
        and all(
            r["index"] == rows[0]["index"] + i and r["time_base"] == rows[0]["time_base"]
            for i, r in enumerate(rows)
        ),
        "SOURCE_TIMING_UNQUALIFIED",
        "discontinuous video",
    )
    return (
        fraction(clock["first"]),
        fraction(clock["end"] or rows[-1]["time"]),
        clock["end"] is not None,
    )


def active_frame(rows, when):
    if not isinstance(when, Fraction):
        raise TypeError("Exact normalized seconds required")
    first, end, _ = video_bounds(rows)
    require(first <= when < end, "SOURCE_RANGE_INVALID", "presentation")
    row = rows[bisect_right(rows, when, key=lambda r: fraction(r["time"])) - 1]
    return SourceTimestamp(
        pts=int(row["pts"]),
        time_base=TimeBase.model_validate(row["time_base"]),
        source_frame_index=row["index"],
    )


def audio_bounds(data, rate):
    origin = fraction(data["source_origin"])
    blocks = data["source_blocks"]
    require(blocks and not data["gaps"] and rate, "SOURCE_TIMING_UNQUALIFIED", "audio continuity")
    end = None
    for b in blocks:
        require(
            type(rate) is int
            and rate > 0
            and type(b["rate"]) is int
            and fraction(b["time_base"]) > 0
            and isinstance(b["pts"], str)
            and re.fullmatch(r"0|-?[1-9][0-9]{0,127}", b["pts"])
            and isinstance(b["samples"], str)
            and re.fullmatch(r"[1-9][0-9]{0,127}", b["samples"]),
            "SOURCE_TIMING_UNQUALIFIED",
            "audio clock",
        )
        start = int(b["pts"]) * fraction(b["time_base"]) - origin
        require(
            start >= 0
            and b["rate"] == rate
            and int(b["samples"]) > 0
            and (end is None or start == end),
            "SOURCE_TIMING_UNQUALIFIED",
            "audio block",
        )
        if end is None:
            first = start
        end = start + Fraction(int(b["samples"]), rate)
    return first, end, origin


def bind(s, p, id, manifest, kind):
    try:
        path = s.paths.read_path(manifest)
        with pinned(s.paths, path, max_bytes=32 * 1024**2) as (_, digest):
            m = s.verify_manifest(path)
        require("measured" in m and kind in m["measured"], "SOURCE_BINDING_MISMATCH", id)
        _, i = s.resolve(m["ingestion_id"], p.client_id, p.id)
        require(re.fullmatch(r"[0-9a-f]{32}", m["job_id"]), "SOURCE_BINDING_MISMATCH", id)
        job = s.jobs.get(m["job_id"])
        require(
            job.kind == "analysis"
            and job.state == "SUCCEEDED"
            and job.input_identity == m["analysis_id"]
            and job.artifacts == [{"path": str(path.relative_to(s.paths.root))}],
            "SOURCE_BINDING_MISMATCH",
            id,
        )
        expected = s.base(p) / i.ingestion_id / m["analysis_id"] / m["job_id"] / "manifest.json"
        require(
            path == expected
            and m["source"] == i.source.model_dump(mode="json")
            and m["source_role"] == i.source_role
            and m["media_id"] == i.media_id
            and m["source_sha256"] == i.source.content_sha256,
            "SOURCE_BINDING_MISMATCH",
            id,
        )
        records = [a for a in s.media(p.client_id, p.id) if a["acquisition_id"] == i.acquisition_id]
        require(
            len(records) == 1
            and records[0].get("parent_sha256") is None
            and all(
                records[0].get(k) == v
                for k, v in dict(
                    media_id=i.media_id,
                    project_id=p.id,
                    client_id=p.client_id,
                    path=i.source.source_path,
                    role=i.source_role,
                    sha256=i.source.content_sha256,
                ).items()
            ),
            "SOURCE_BINDING_MISMATCH",
            id,
        )
        with pinned(s.paths, i.source.source_path, i.source.content_sha256):
            pass
        data = m["measured"][kind]
        stream = next(
            (
                st
                for st in i.source.streams
                if st.kind == kind and st.index == data.get("stream_index")
            ),
            None,
        )
        require(stream and stream.time_base, "SOURCE_TIMING_UNQUALIFIED", id)
        name = "timing-index.jsonl" if kind == "video" else "audio.json"
        sha = next(a["sha256"] for a in m["artifacts"] if a["name"] == name)
        with pinned(s.paths, s.artifact(m, name), sha):
            if kind == "video":
                rows = s.read_index(s.artifact(m, name))
                first, end, known = video_bounds(rows)
                origin = fraction(rows[0]["origin"])
                require(
                    origin == fraction(data["origin"])
                    and fraction(rows[0]["time_base"]) == stream.time_base.fraction
                    and data["clock"] == validate_clock(rows),
                    "SOURCE_TIMING_UNQUALIFIED",
                    id,
                )
            else:
                require(data == s.read_json(s.artifact(m, name)), "SOURCE_BINDING_MISMATCH", id)
                first, end, origin = audio_bounds(data, stream.sample_rate)
                known = True
        return Binding(
            id=id,
            media_id=i.media_id,
            acquisition_id=i.acquisition_id,
            ingestion_id=i.ingestion_id,
            project_id=p.id,
            role=i.source_role,
            path=i.source.source_path,
            sha256=i.source.content_sha256,
            manifest=path.relative_to(s.paths.root).as_posix(),
            manifest_hash=digest,
            index_hash=sha,
            stream=stream.index,
            kind=kind,
            origin=q(origin),
            time_base=stream.time_base,
            first=q(first),
            limit=q(end),
            terminal_known=known,
            sample_rate=stream.sample_rate,
            layout=stream.channel_layout,
            color=stream.color,
        )
    except TimelineError:
        raise
    except FileNotFoundError as e:
        raise TimelineError(
            "TIMELINE_SOURCE_MISSING", "Missing source or evidence", binding=id
        ) from e
    except (
        StudioError,
        OSError,
        KeyError,
        ValueError,
        TypeError,
        StopIteration,
        IndexError,
        AttributeError,
    ) as e:
        raise TimelineError(
            "SOURCE_BINDING_MISMATCH", "Check original and registered evidence", binding=id
        ) from e


def verify_sources(s, p, t, *, publishing=False):
    for b in t.sources:
        require(b == bind(s, p, b.id, b.manifest, b.kind), "SOURCE_BINDING_MISMATCH", b.id)
    project = Path(p.path)
    for a in t.assets:
        path = Path(a.path)
        require(
            any(
                path.is_relative_to(base)
                for base in [
                    Path("Assets"),
                    project.parent.parent / "Assets",
                    project.parent.parent / "Brand",
                    project / "Assets",
                ]
            ),
            "SOURCE_BINDING_MISMATCH",
            a.id,
        )
        lineage = verify_lineage(s, a.path, a.sha256)
        if lineage:
            require(
                re.fullmatch(r"asset\.[0-9a-f]{64}", a.provenance), "ASSET_BINDING_INVALID", a.id
            )
        if re.fullmatch(r"asset\.[0-9a-f]{64}", a.provenance):
            try:
                snapshot = s.read_json(Path(".state/asset-bindings") / (a.provenance + ".json"))
            except (OSError, StudioError):
                require(False, "ASSET_BINDING_INVALID", a.id)
            require(
                isinstance(snapshot, dict)
                and "asset." + content_hash(snapshot) == a.provenance
                and snapshot.get("schema_version") == 1
                and snapshot.get("lineage") == lineage
                and snapshot.get("kind") == a.kind
                and snapshot.get("sha256") == a.sha256
                and snapshot.get("path") == a.path
                and snapshot.get("permission") in ("permitted", "unknown"),
                "ASSET_BINDING_INVALID",
                a.id,
            )
            if publishing:
                key = snapshot.get("catalog_id")
                require(
                    isinstance(key, str) and re.fullmatch("[a-f0-9]{64}", key),
                    "ASSET_BINDING_INVALID",
                    a.id,
                )
                notes = Path(".state/asset-notes") / key[:2] / (key + ".json")
                if s.paths.read_path(notes).exists():
                    data = s.read_json(notes)
                    require(
                        isinstance(data, dict)
                        and data.get("catalog_id") == key
                        and isinstance(data.get("history"), list),
                        "ASSET_BINDING_INVALID",
                        a.id,
                    )
                    for event in reversed(data["history"]):
                        require(
                            isinstance(event, dict) and isinstance(event.get("note"), dict),
                            "ASSET_BINDING_INVALID",
                            a.id,
                        )
                        note = event["note"]
                        if note.get("origin") == "USER_AUTHORED":
                            require(
                                note.get("permission") not in ("denied", "restricted"),
                                "ASSET_BINDING_INVALID",
                                a.id,
                            )
                            break
        with pinned(s.paths, path, a.sha256):
            pass


def map_frame(s, t, clip_id, frame):
    c = next((x for x in t.clips if x.id == clip_id), None)
    require(
        c and c.source and type(frame) is int and c.span.start <= frame < c.span.end,
        "CLIP_MAPPING_INVALID",
        clip_id,
    )
    b = next(b for b in t.sources if b.id == c.source)
    local = frame_to_time(frame - c.span.start, t.settings.fps)
    when = c.source_in.fraction + local.fraction
    result = dict(
        master=str(frame),
        local=local,
        normalized=q(when),
        raw=q(b.origin.fraction + when),
        origin=b.origin,
        stream=b.stream,
    )
    if b.kind == "video":
        path = Path(b.manifest).parent / "timing-index.jsonl"
        with pinned(s.paths, path, b.index_hash):
            result["presentation"] = active_frame(s.read_index(path), when)
    else:
        result.update(
            source_sample=str(round(when * b.sample_rate)),
            output_sample=str(boundary(frame, t.settings)),
            alignment="UNVERIFIED",
        )
    return result


def boundary(frame, cfg):
    return time_to_sample(
        frame_to_time(frame, cfg.fps), cfg.sample_rate, rounding=RoundingMode.NEAREST_EVEN
    )


def scene_frame(t, clip, frame):
    """Traverse only the visible instances of a validated composition at one master frame."""
    c = next((item for item in t.clips if item.id == clip), None)
    require(
        c and c.scene and type(frame) is int and c.span.start <= frame < c.span.end,
        "CLIP_MAPPING_INVALID",
        clip,
    )
    track = next(tr for tr in t.tracks if tr.id == c.track)
    if not c.enabled or not track.enabled or not track.visible:
        return []
    scenes = {s.id: s for s in t.graph.scenes}
    from collections import defaultdict

    from personalstudio.scene.geometry import local, multiply
    from personalstudio.scene.models import Transform

    children = defaultdict(list)
    for scene in scenes.values():
        for n in scene.nodes:
            children[scene.id, n.parent].append(n)
    results = []
    visits = 0

    def visit(scene, parent, position, base, path):
        nonlocal visits
        require(len(path) < 64, "GRAPH_LIMIT_EXCEEDED", "instance depth")
        for n in sorted(children[scene, parent], key=lambda n: n.order):
            visits += 1
            require(visits <= 2048, "GRAPH_LIMIT_EXCEEDED", "expanded instances")
            if not n.visible or not n.active.start <= position < n.active.end:
                continue
            offset = position - n.active.start
            matrix = multiply(base, local(n.transform))
            instance = (*path, n.id)
            results.append(
                dict(
                    instance=instance,
                    scene=scene,
                    composition_frame=str(position),
                    node_frame=str(offset),
                    static_world=matrix,
                    kind=n.kind,
                )
            )
            if n.nested:
                visit(n.nested, None, offset, matrix, instance)
            if n.kind == "group":
                visit(scene, n.id, position, matrix, instance)

    position = int(c.source_in.fraction * t.settings.fps.fraction) + frame - c.span.start
    visit(c.scene, None, position, local(c.transform or Transform()), ())
    return results
