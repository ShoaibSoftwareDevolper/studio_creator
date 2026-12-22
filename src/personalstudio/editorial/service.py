"""Compile decisions through timeline, with verified external evidence and library asset bindings."""

import json
from fractions import Fraction as F
from statistics import median
from time import perf_counter

from personalstudio.assets.models import Requirement
from personalstudio.assets.search import search
from personalstudio.core.hashing import content_hash
from personalstudio.core.serialization import canonical_json_bytes as encode
from personalstudio.intelligence.models import fraction
from personalstudio.timeline.projections import plan
from personalstudio.timeline.revisions import Batch, Plan, Store, parse
from personalstudio.timeline.sources import bind, q

from .decisions import Policy, Request, pauses, propose
from .speech import CACHE, check, put, verified


def load_analysis(lib, p, key):
    check(len(key) == 64 and all(c in "0123456789abcdef" for c in key), "Invalid analysis key")
    path = CACHE / p.id / "analysis" / key
    record = json.loads(verified(lib, path / "ready.json"))
    job = lib.jobs.get(record["job"])
    check(
        job.kind == "speech"
        and job.state == "SUCCEEDED"
        and job.input_identity == key
        and job.artifacts == [record],
        "Invalid speech receipt",
    )
    data = json.loads(verified(lib, path / job.id / "speech.json", record["sha256"]))
    check(data["key"] == key and data["audio"]["project_id"] == p.id, "Foreign speech result")
    return data


def refs(lib, p, inputs):
    rows = []
    for item in inputs:
        f = lib.paths.read_path(item.manifest)
        check(f.is_relative_to(lib.base(p)), "Reference outside this project")
        m = lib.verify_manifest(f)
        check(
            m["source_role"] == "References" and "video" in m["measured"],
            "Select a registered video reference",
        )
        v = m["measured"]["video"]
        a = m["measured"].get("audio", {})
        # Reference room-tone runs are an energy proxy, never an authority for edits.
        blocks = a.get("energy", [])
        quiet = []
        if blocks:
            threshold = sorted(x["rms"] for x in blocks)[len(blocks) // 4] * 1.7
            total = 0
            for x in [*blocks, None]:
                if x and x["rms"] <= threshold:
                    total += int(x["samples"])
                else:
                    if total >= a["sample_rate"] * 0.18:
                        quiet.append(round(total * 1000 / a["sample_rate"]))
                    total = 0
        shots = v["pacing"]["candidate_shots"]
        duration = float(fraction(v["coverage"]["end"] or v["coverage"]["start"]))
        rows.append(
            dict(
                **item.model_dump(),
                source=m["source_sha256"],
                pacing=v["pacing"],
                motion=v["motion_summary"],
                energy_pauses_ms=quiet[:100],
                pause_ms=median(quiet) if quiet else round(1000 * duration / max(1, shots) * 0.075),
                basis="energy proxy" if quiet else "7.5% mean shot length heuristic",
                cuts_minute=60 * max(0, shots - 1) / max(0.01, duration),
            )
        )
    return rows


def coverage(lib, p, query):
    result = search(
        lib, Requirement(query=query, category="image", min_width=360), limit=20, selection=True
    )
    allowed = []
    for row in result["results"]:
        rec = lib.get(row["catalog_id"])
        if rec.project_id and rec.project_id != p.id:
            continue
        if rec.client_id and rec.client_id != p.client_id:
            continue
        allowed.append(row)
    return dict(
        candidates=allowed,
        evidence="Indexed names and annotations only. Review source, fit and permission.",
        missing=None if allowed else "Keep camera. Request original illustration for " + query,
    )


def store(lib, p):
    return Store(lib.paths.root, p.client_id, p.id)


def descriptor(lib, p, t):
    clip = next((x for x in t.clips if x.id == "design" and x.scene == "editorial"), None)
    check(
        clip and clip.decision and clip.decision.startswith("edit."),
        "Expected editorial-managed assembly",
    )
    sha = clip.decision[5:]
    check(len(sha) == 64 and all(x in "abcdef0123456789" for x in sha), "Bad decision reference")
    data = json.loads(verified(lib, CACHE / p.id / "decisions" / (sha + ".json")))
    check(content_hash(data) == sha, "Changed decision record")
    return data


def compile_cut(lib, p, request, data):
    started = perf_counter()
    audio = bind(lib, p, "speech", request.manifest, "audio")
    video = bind(lib, p, "camera", request.manifest, "video")
    check(
        data["audio"] == audio.model_dump(mode="json")
        and audio.role == "Raw"
        and data["key"] == request.analysis,
        "Source/analysis conflict",
    )
    offset = audio.origin.fraction - video.origin.fraction
    lo = max(audio.first.fraction, video.first.fraction - offset)
    hi = min(audio.limit.fraction, video.limit.fraction - offset)
    result = propose(data, request, lo, hi, refs(lib, p, request.references))
    result["origin_offset"] = str(offset)
    result["source"] = audio.sha256
    return result, perf_counter() - started


def span(a, b):
    return dict(start=str(a), end=str(b))


def ops_for(lib, p, d, old=None):
    req = Request.model_validate(d["request"])
    fps = F(req.fps)
    settings = dict(duration=str(d["frames"]), fps=q(fps), resolution=dict(width=640, height=360))
    ops = []
    if old:
        descriptor(lib, p, old)
        check(
            {t.id for t in old.tracks} == {"V", "D", "F"}
            and len(old.sources) == 2
            and not old.markers
            and not old.transitions
            and all(s.manifest == req.manifest for s in old.sources),
            "Use a dedicated assembly with matching source",
        )
        ops.extend(dict(op="remove", id=x.id) for x in old.clips if not x.audio)
        ops.append(dict(op="settings", settings=settings))
    else:
        for kind, k in [("video", "camera"), ("audio", "speech")]:
            ops.append(dict(op="bind", id=k, kind=kind, manifest=req.manifest))
        for k, role in [("V", "primary"), ("D", "dialogue"), ("F", "graphics")]:
            ops.append(dict(op="add_track", track=dict(id=k, role=role)))
    at = 0
    gaps = []
    for i, (a, b) in enumerate(d["runs"]):
        size = b - a
        for track, src in [("V", "camera"), ("D", "speech")]:
            timing = dict(id=track + str(i), track=track, span=span(at, at + size))
            if a < 0:
                gaps.append(dict(**timing, kind="visual" if track == "V" else "silence"))
                continue
            time = a / fps + (F(d["origin_offset"]) if track == "V" else 0)
            ops.append(
                dict(
                    op="add_clip",
                    clip=dict(
                        **timing,
                        source=src,
                        source_in=q(time),
                        link=f"link{i}",
                        audio={} if track == "D" else None,
                    ),
                )
            )
        at += size
    ops.append(dict(op="layout", gaps=gaps, transitions=[]))
    full = span(0, at)
    nodes = [dict(id="editor", kind="group", order=0, active=full)]
    existing = {a.id for a in old.assets} if old else set()
    for item in d["visuals"]:
        if item["op"] != "INSERT_BROLL":
            continue
        key = item["asset"]
        name = "still." + key
        if name not in existing:
            asset = lib.prepare(key, name, kind="image")
            ops.append(dict(op="asset", asset=asset))
            existing.add(name)
        nodes.append(
            dict(id=f"cover{len(nodes)}", kind="image", asset=name, order=len(nodes), active=full)
        )
    ops.append(
        dict(op="graph", graph=dict(scenes=[dict(id="editorial", duration=str(at), nodes=nodes)]))
    )
    ops.append(
        dict(
            op="add_clip",
            clip=dict(
                id="design",
                scene="editorial",
                track="F",
                span=full,
                decision="edit." + content_hash(d),
            ),
        )
    )
    return settings, ops


def apply_cut(lib, p, req, dry=False):
    data = load_analysis(lib, p, req.analysis)
    d, t = compile_cut(lib, p, req, data)
    st = store(lib, p)
    check(req.expected_head or not st.head_path.exists(), "Expected current revision")
    prior = st.get(req.expected_head) if req.expected_head else None
    if prior:
        check(st.inspect_snapshot().manifest.revision == req.expected_head, "Stale revision")
    settings, ops = ops_for(lib, p, d, prior.timeline if prior else None)
    spec = dict(schema_version=1, operations=ops)
    if prior:
        spec.update(expected_head=req.expected_head)
    else:
        spec.update(settings=settings)
    command = parse(Batch if prior else Plan, encode(spec))
    if dry:
        return dict(proposal=d, seconds=t, operations=len(ops))
    put(lib, CACHE / p.id / "decisions" / (content_hash(d) + ".json"), encode(d))
    if prior:
        rev = st.apply(command)["manifest"].revision
    else:
        rev = st.create(command).manifest.revision
    snap = st.get(rev)
    return dict(
        revision=rev,
        parent=snap.manifest.parent,
        approval=None,
        seconds=t,
        proposal=d,
        projections={k: content_hash(plan(snap.timeline, k)) for k in ("voice", "simple", "final")},
    )


def undo(lib, p, head):
    st = store(lib, p)
    current = st.get(head)
    check(current.manifest.parent, "Already at initial revision")
    old = st.get(current.manifest.parent)
    req = Request.model_validate(descriptor(lib, p, old.timeline)["request"])
    return apply_cut(lib, p, req.model_copy(update={"expected_head": head}))


def page(data, offset, count, query="", policy=Policy()):
    check(0 <= offset <= 5000 and 1 <= count <= 40, "Page too large")
    rows = [x for x in data["phrases"] if query.casefold() in x["text"].casefold()]
    selected = rows[offset : offset + count]
    ids = {i for x in selected for i in x["words"]}
    return dict(
        source=data["audio"]["media_id"],
        language=data["language"],
        matches=len(rows),
        phrases=selected,
        words=[w for w in data["words"] if w["id"] in ids],
        speech=data["speech"][offset : offset + count],
        pauses=pauses(data, policy)[offset : offset + count],
        flags=data["flags"][:count],
        estimated=True,
    )
