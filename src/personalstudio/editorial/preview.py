"""Supervised audition of one verified, unapproved linked assembly."""

import json
import sys
from contextlib import ExitStack
from fractions import Fraction as F
from math import lcm
from pathlib import Path

from personalstudio.core.hashing import content_hash, hash_file
from personalstudio.intelligence.models import Recipe, fraction
from personalstudio.intelligence.source import pinned
from personalstudio.masking.store import inspect
from personalstudio.timeline.projections import plan, spine
from personalstudio.timeline.sources import q, verify_sources
from personalstudio.typography.captions import Cue, Document, remap
from personalstudio.typography.subtitles import export

from .decisions import Request, interval
from .service import descriptor, load_analysis, store
from .speech import CACHE, check, document, verified


def compose(lib, p, t, revision, d):
    req = Request.model_validate(d["request"])
    data = load_analysis(lib, p, req.analysis)
    check(data["audio"]["sha256"] == d["source"], "Different transcript")
    items = {x["id"]: interval(x) for x in [*data["phrases"], *data["words"], *d["pauses"]]}
    items.update({k: (v.start, v.end) for k, v in req.regions.items()})
    cues = None
    if req.captions:
        source = document(data)
        changes = d["corrections"]
        source = source.model_copy(
            update=dict(
                cues=tuple(
                    type(c)(**{**c.model_dump(), "text": changes.get(c.id, c.text)})
                    for c in source.cues
                )
            )
        )
        if req.reviewed_lines:
            check(
                all(c.end <= data["samples"] for c in req.reviewed_lines), "Caption outside source"
            )
            source = Document(
                **{
                    **source.__dict__,
                    "status": "AUTHORED",
                    "cues": tuple(
                        Cue(
                            id=f"line{i}",
                            start=q(F(c.start, 16000)),
                            end=q(F(c.end, 16000)),
                            text=c.text,
                        )
                        for i, c in enumerate(req.reviewed_lines)
                    ),
                }
            )
        cues = remap(source, t, "speech", revision)
        check(cues.cues, "No caption evidence in edit")
    effects = [{**v, "range": items[v["target"]]} for v in d["visuals"]]
    tracks = []
    if req.tracking:
        doc = inspect(lib, req.tracking)
        check(
            doc["identity"]["source"] == d["source"]
            and doc["identity"]["plan"]["provider"] == "region",
            "Track requires a matching mask region",
        )
        w, h = doc["dimensions"]
        for row in doc["rows"]:
            tr = row["track"]
            good = tr["status"] != "lost" and tr["confidence"] >= 400
            tracks.append(
                [
                    row["clock"]["index"],
                    round(tr["center"][0] / w) if good else None,
                    round(tr["center"][1] / h) if good else None,
                    row["reset"],
                ]
            )
    anchored = [(items[k][0], v) for k, v in req.anchors.items()]
    result = dict(
        aspect=req.aspect,
        fit=req.fit,
        effects=effects,
        tracks=tracks,
        anchors=sorted(anchored),
        animated=req.animated,
        captions=[]
        if not cues
        else [[str(c.start.fraction), str(c.end.fraction), c.text, c.clipped] for c in cues.cues],
    )
    return result, cues


def wire(projection, video, audio):
    cfg = projection
    check(
        cfg.sample_rate == 48000 and not cfg.transitions and cfg.frame_range.end <= 10000,
        "Only bounded linked previews",
    )
    clips = {c.id: c for c in cfg.clips}
    links = {c.link: c for c in cfg.clips if c.source == "camera"}
    cuts = []
    for m in cfg.mappings:
        c = clips[m.clip]
        if c.source != "speech":
            continue
        check(
            c.link
            and c.audio
            and not any(
                (
                    c.audio.gain_mdb,
                    c.audio.pan,
                    c.audio.fade_in,
                    c.audio.fade_out,
                    c.audio.automation,
                )
            ),
            "No custom gain, automation or independent audio",
        )
        partner = links.get(c.link)
        check(
            cfg.profile == "voice" or partner and partner.span == c.span and not partner.transform,
            "Linked camera required",
        )
        cuts.append(
            dict(
                start=c.span.start,
                end=c.span.end,
                video=str(partner.source_in.fraction) if partner else None,
                audio=str(c.source_in.fraction),
                left=m.sample_start,
                right=m.sample_end,
            )
        )
    check(cuts and len(cuts) <= 72, "Expected linked dialogue")
    return dict(
        frames=cfg.frame_range.end,
        rate=str(cfg.fps.fraction),
        cuts=sorted(cuts, key=lambda x: x["start"]),
        audio=audio.stream,
        video=video.stream,
        origin=str(video.origin.fraction),
        profile=cfg.profile,
    )


def preview(lib, p, revision, profile="final", event=None, force=False, *, output=None, inserts=()):
    check(profile in ("simple", "voice", "final"), "Unknown projection")
    snap = store(lib, p).get(revision)
    t = snap.timeline
    verify_sources(lib, p, t, publishing=True)
    d = descriptor(lib, p, t) if profile == "final" else None
    sources = {a.id: a for a in t.sources}
    video, audio = sources["camera"], sources["speech"]
    check(
        video.sha256 == audio.sha256
        and (d is None or d["source"] == video.sha256)
        and video.role == "Raw",
        "Source changed",
    )
    projection = plan(t, profile)
    check(
        all(
            c.source in ("camera", "speech") or (profile == "final" and c.id == "design")
            for c in projection.clips
        ),
        "Unsupported extra clip",
    )
    spec = wire(projection, video, audio)
    cues = None
    if profile == "final":
        spec["design"], cues = compose(lib, p, t, revision, d)
    spec["output"] = output or {}
    spec["inserts"] = list(inserts)
    digest = content_hash(projection)
    key = content_hash(
        [
            revision,
            digest,
            output,
            list(inserts),
            hash_file("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf") if cues else None,
            hash_file(Path(__file__)),
            hash_file(Path(__file__).with_name("render.py")),
            lib.versions(),
        ]
    )
    base = CACHE / p.id / "previews" / key
    if not force and lib.paths.read_path(base / "ready.json").exists():
        row = json.loads(verified(lib, base / "ready.json"))
        return verify(lib, p, row["job"], key)
    estimate = 480 * 1024**2
    lib.monitor.admit(estimated_peak_bytes=estimate, estimated_scratch_bytes=700000000).require()
    with lib.operation(
        "edit-preview", key, Recipe(timeout=1200, scratch_bytes=700000000), event
    ) as st:
        try:
            with ExitStack() as stack:
                fd, _ = stack.enter_context(
                    pinned(lib.paths, video.path, video.sha256, max_bytes=400000000)
                )
                check(len(inserts) <= 5, "At most five inserts")
                for j, item in enumerate(inserts):
                    file = Path(item["path"])
                    check(
                        len(file.parts) == 2
                        and file.parts[0] == "Assets"
                        and file.name not in ("..", ".")
                        and item["end"] <= spec["frames"]
                        and 0 <= item["start"] < item["end"],
                        "Select project insert inside current edit",
                    )
                    lib.paths.write_bytes(
                        st.path / f"still.director{j}",
                        verified(lib, Path(p.path) / file, item["sha"], 24000000),
                    )
                for asset in projection.assets:
                    check(
                        asset.kind == "image" and asset.id.startswith("still."),
                        "Unqualified overlay",
                    )
                    lib.paths.write_bytes(
                        st.path / asset.id, verified(lib, asset.path, asset.sha256, 24000000)
                    )
                if profile != "voice":
                    m = lib.verify_manifest(lib.paths.read_path(video.manifest))
                    spec["times"] = [
                        str(fraction(row["time"]))
                        for row in lib.read_index(lib.artifact(m, "timing-index.jsonl"))
                    ]
                lib.paths.write_json(st.path / "job.json", spec)
                st.run(
                    [sys.executable, "-m", "personalstudio.editorial.render", str(fd)],
                    pass_fds=(fd,),
                    label="assemble",
                    timeout=900,
                )
            if profile != "voice":
                st.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-nostdin",
                        "-n",
                        "-threads",
                        "1",
                        "-i",
                        "picture.mp4",
                        "-i",
                        "voice.wav",
                        "-map",
                        "0:v",
                        "-map",
                        "1:a",
                        "-c:v",
                        "copy",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "128k",
                        "-threads",
                        "1",
                        # Keep edit-list durations exact for both the audio and frame grids.
                        "-movie_timescale",
                        str(lcm(48000, projection.fps.fraction.numerator)),
                        "-movflags",
                        "+faststart",
                        "edit.mp4",
                    ],
                    label="mux",
                )
            st.run(
                [sys.executable, "-m", "personalstudio.editorial.render", "check"],
                label="decode",
                timeout=600,
            )
            stats = json.loads(verified(lib, st.path / "quality.json"))
            for name in ["voice.wav", *(["edit.mp4", "sheet.jpg"] if profile != "voice" else [])]:
                check((st.path / name).stat().st_size <= 200000000, "Output exceeds preview cap")
            dst = CACHE / p.id / "published" / st.job.id
            files = {}
            names = ["voice.wav"] if profile == "voice" else ["edit.mp4", "sheet.jpg"]
            if cues:
                lib.paths.write_bytes(st.path / "edited.vtt", export(cues, "vtt").encode())
                names.append("edited.vtt")
            for n in names:
                st.check()
                file = dst / n
                lib.paths.write_bytes(file, (st.path / n).read_bytes())
                files[n] = hash_file(lib.paths.read_path(file))
            report = dict(
                job=st.job.id,
                key=key,
                profile=profile,
                revision=revision,
                projection=digest,
                spine=spine(t),
                folder=str(dst),
                workers=st.telemetry,
                scratch=st.peak_scratch_bytes,
                quality=stats,
                files=files,
            )
            lib.paths.write_json(dst / "receipt.json", report)
            row = dict(job=st.job.id, sha256=hash_file(lib.paths.read_path(dst / "receipt.json")))
            st.check()
            lib.jobs.succeed(st.job.id, st.job.owner_token, artifacts=[row])
            lib.paths.write_json(base / "ready.json", row, overwrite=force)
            return report
        finally:
            lib.paths.delete_regenerable(st.path)


def verify(lib, p, job, key=None):
    check(len(job) == 32 and job.isalnum(), "Invalid job")
    j = lib.jobs.get(job)
    check(
        j.kind == "edit-preview"
        and j.state == "SUCCEEDED"
        and len(j.artifacts) == 1
        and (not key or j.input_identity == key),
        "Unpublished job",
    )
    folder = CACHE / p.id / "published" / job
    d = json.loads(verified(lib, folder / "receipt.json", j.artifacts[0]["sha256"]))
    check(
        d["job"] == job and d["key"] == j.input_identity and d["folder"] == str(folder),
        "Mismatched output",
    )
    for name, sha in d["files"].items():
        with pinned(lib.paths, folder / name, sha):
            pass
    return d
