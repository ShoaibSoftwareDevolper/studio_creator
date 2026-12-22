"""Rebind mask masks through exact source time, never nominal source FPS."""

from fractions import Fraction
from math import atan2, degrees, hypot

from personalstudio.intelligence.models import fraction
from personalstudio.timeline.sources import active_frame

from .store import blob, inspect, require


def resolve(doc, when, source):
    require(doc["identity"]["source"] == source, "Mask source changed")
    require(isinstance(when, Fraction) and when >= 0, "Exact nonnegative time required")
    if doc["still"]:
        return 0
    rows = doc["rows"]
    t = active_frame([r["clock"] for r in rows], when)
    return t.source_frame_index - rows[0]["clock"]["index"]


def from_edit(doc, timeline, clip, master):
    c = next(x for x in timeline.clips if x.id == clip)
    b = next(x for x in timeline.sources if x.id == c.source)
    require(
        c.enabled and c.span.start <= master < c.span.end and type(master) is int,
        "Inactive source clip",
    )
    return resolve(
        doc,
        c.source_in.fraction + Fraction(master - c.span.start) / timeline.settings.fps.fraction,
        b.sha256,
    )


def proxy_point(point, original, proxy, source_row, verified_row):
    require(
        min(*original, *proxy) > 0
        and abs(original[0] * proxy[1] - original[1] * proxy[0]) <= max(original),
        "Proxy aspect mismatch",
    )
    require(
        verified_row["source_index"] == source_row["index"]
        and verified_row["source_pts"] == source_row["pts"]
        and verified_row["source_time"] == source_row["time"],
        "Unmapped proxy frame",
    )
    require(
        all(type(x) is int and 0 <= x < s for x, s in zip(point, proxy, strict=True)),
        "Outside proxy",
    )
    return [
        Fraction((2 * x + 1) * a - b, 2 * b) for x, a, b in zip(point, original, proxy, strict=True)
    ]


def attachment(doc, count, rate, start=None, scale=1000, offset=(0, 0)):
    """timeline hold keys for an upright label with optional parent rotation."""
    require(
        isinstance(rate, Fraction) and 1 <= count <= 180 and rate > 0, "Unsupported motion range"
    )
    curves = {k: [] for k in ("position", "scale", "rotation", "opacity")}
    base = fraction(doc["clock"]["first"]) if start is None else start
    for i in range(count):
        row = doc["rows"][resolve(doc, base + i / rate, doc["identity"]["source"])]
        t = row["track"]
        require(t is not None, "Expected a point or region track")
        shown = t["status"] != "lost"
        a, b = t["matrix"][0][:2] if shown else (1000000, 0)
        size = round(hypot(a, b) / 1000)
        pos = [round(v * scale / 1e6) + o for v, o in zip(t.get("center", [0, 0]), offset)]
        for prop, value in zip(
            curves, [pos, [size, size], round(degrees(atan2(-b, a)) * 1000), 1000 if shown else 0]
        ):
            curves[prop].append(dict(frame=str(i), value=value))
    return [dict(property=k, keys=v) for k, v in curves.items()]


def prepare(lib, p, stage=None):
    sequences = {}
    seen = set()
    size = 0
    for j, plane in enumerate(p.planes):
        ref = plane.sequence
        if not ref:
            continue
        require(len(sequences) < 4, "Sequence plane limit")
        doc = inspect(lib, ref.revision, False)
        require(
            plane.file == doc["rows"][0]["hashes"]["rgb"] + ".png",
            "Prepare matching RGB poster from mask revision",
        )
        spec = doc["identity"]["plan"]
        frames = []
        for row in p.frames:
            if row[j] is None:
                frames.append(None)
                continue
            when = ref.source_in.fraction + row[j].local_frame / p.fps.fraction
            r = doc["rows"][resolve(doc, when, ref.source)]
            frames.append(r["hashes"])
            if stage is not None:
                for sha in r["hashes"].values():
                    if sha not in seen:
                        data = blob(lib.paths, sha)
                        size += len(data)
                        require(size <= 260000000, "Sequence staging budget")
                        lib.paths.write_bytes(stage.path / "plates" / (sha + ".png"), data)
                        seen.add(sha)
        sequences[str(j)] = dict(
            frames=frames,
            channel=ref.channel,
            key=spec["key"],
            spill=spec["edges"]["spill"] if spec["provider"] == "chroma" else 0,
        )
    if stage and sequences:
        lib.paths.write_json(stage.path / "sequences.json", sequences)
    return sequences
