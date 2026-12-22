"""Voice revisions and immutable verified jobs on the existing workspace supervisor."""

import json
import os
import re
import sys
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from shutil import which

from personalstudio.core.atomic import directory_fd
from personalstudio.core.hashing import content_hash, hash_file
from personalstudio.core.serialization import canonical_json_bytes as encode
from personalstudio.editorial import preview
from personalstudio.editorial.service import descriptor, load_analysis, store
from personalstudio.editorial.speech import check, put, verified
from personalstudio.intelligence.models import Recipe
from personalstudio.intelligence.source import pinned
from personalstudio.timeline.projections import plan, spine
from personalstudio.timeline.sources import verify_sources

from .models import Chain

MODEL = Path("models/voice/std.rnnn")
SHA = "6b8943dc4a9b6b24425873992a44f29c0577503276456af46a8854774faeb294"
CACHE = Path(".cache/voice")
STATE = Path(".state/voice")
LIMIT = 240_000_000
RESOURCES = dict(estimated_peak_bytes=512 * 1024**2, estimated_scratch_bytes=990000000)


def doctor(lib):
    ff = which("ffmpeg")
    model = lib.paths.read_path(MODEL)
    return dict(
        model="missing"
        if not model.exists()
        else "verified"
        if model.stat().st_size == 302903 and hash_file(model) == SHA
        else "invalid",
        ffmpeg=hash_file(Path(ff)) if ff else None,
        versions=dict(lib.versions(), scipy=version("scipy")),
        resources=RESOURCES,
    )


def select(lib, p, source):
    if source.lower().endswith(".wav"):
        check(Path(source).name == source and "\\" not in source, "Select one Raw WAV")
        path = Path(p.path) / "Raw" / source
        with pinned(lib.paths, path, None, max_bytes=LIMIT) as (_, digest):
            return path, digest, {}, []
    row = preview.verify(lib, p, source)
    check(row["profile"] == "voice", "Select a verified dialogue job")
    t = store(lib, p).get(row["revision"]).timeline
    verify_sources(lib, p, t, publishing=True)
    check(row["spine"] == spine(t), "Editorial spine changed")
    assets = {a.id: a for a in t.sources}
    spec = preview.wire(plan(t, "voice"), assets["camera"], assets["speech"])
    spans = []
    if any(x.id == "design" for x in t.clips):
        d = descriptor(lib, p, t)
        vad = load_analysis(lib, p, d["request"]["analysis"])["speech"]
        for cut in spec["cuts"]:
            left, right = cut["left"], cut["right"]
            offset = left - round(Fraction(cut["audio"]) * 48000)
            for a, b in vad:
                start, end = max(left, a * 3 + offset), min(right, b * 3 + offset)
                if start < end:
                    spans.append(dict(start=start, end=end))
    binding = dict(
        revision=row["revision"], spine=row["spine"], cuts=spec["cuts"], fps=spec["rate"]
    )
    return Path(row["folder"]) / "voice.wav", row["files"]["voice.wav"], binding, spans


def revision(lib, p, rid):
    check(re.fullmatch("[a-f0-9]{64}", rid), "Invalid audio revision")
    data = json.loads(verified(lib, STATE / p.id / "settings" / (rid + ".json")))
    check(content_hash(data) == rid, "Invalid settings")
    return data


def transfer(lib, st, source, target, expected=None):
    """Stream into a private stage or unique unpublished job. Receipt commits the bundle."""
    dst = lib.paths.write_path(target, exclusive=True)
    with (
        pinned(lib.paths, source, expected, max_bytes=LIMIT) as (fd, digest),
        directory_fd(dst.parent, create=True) as parent,
    ):
        with os.fdopen(
            os.open(
                dst.name, os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_WRONLY, 0o600, dir_fd=parent
            ),
            "wb",
        ) as f:
            while chunk := os.read(fd, 1024 * 1024):
                if st.event.is_set():
                    st.check()
                f.write(chunk)
            f.flush()
            os.fsync(f.fileno())
    with pinned(lib.paths, dst, digest, max_bytes=LIMIT):
        pass
    return digest


def receipt(lib, p, job, key=None, *, group="voice"):
    check(group in ("voice", "mix", "color", "director"), "Unsupported cache group")
    check(re.fullmatch("[a-f0-9]{32}", job), "Invalid voice job")
    j = lib.jobs.get(job)
    check(
        j.kind == group
        and j.state == "SUCCEEDED"
        and len(j.artifacts) == 1
        and (not key or key == j.input_identity),
        "Unpublished job",
    )
    folder = Path(".cache") / group / p.id / job
    data = json.loads(verified(lib, folder / "receipt.json", j.artifacts[0]["sha256"]))
    check(
        data["folder"] == str(folder) and data["job"] == job and data["key"] == j.input_identity,
        "Invalid receipt",
    )
    return data


def verify(lib, p, job, key=None, *, group="voice"):
    data = receipt(lib, p, job, key, group=group)
    folder = Path(data["folder"])
    for name, digest in data["files"].items():
        with pinned(lib.paths, folder / name, digest, max_bytes=LIMIT):
            pass
    return data


def produce(lib, p, spec, build, event=None, dry=False, *, group="voice"):
    check(group in ("voice", "mix", "color", "director"), "Unsupported cache group")
    cache = Path(".cache") / group
    key = content_hash(spec)
    ready = Path(".state") / group / p.id / "ready" / (key + ".json")
    budget = dict(RESOURCES, estimated_peak_bytes=900 * 1024**2) if group == "color" else RESOURCES
    if dry:
        return dict(key=key, plan=spec, resources=budget)
    if lib.paths.read_path(ready).exists():
        job = json.loads(verified(lib, ready))["job"]
        check(re.fullmatch("[a-f0-9]{32}", job), "Invalid pointer")
        if lib.paths.read_path(cache / p.id / job).exists():
            return dict(verify(lib, p, job, key, group=group), hit=True)
    lib.monitor.admit(**budget).require()
    with lib.operation(
        group, key, Recipe(timeout=900, scratch_bytes=RESOURCES["estimated_scratch_bytes"]), event
    ) as st:
        dst = cache / p.id / st.job.id
        published = False
        try:
            names, summary = build(st)
            size = sum((st.path / n).stat().st_size for n in names)
            used = sum(
                f.stat().st_size for f in lib.paths.read_path(cache).glob("*/*/*") if f.is_file()
            )
            quota = lib.monitor.limits.cache_quota_bytes
            check(
                used + size + 1000000 < min(3000000000, quota),
                "Cache full. Clean verified derivatives",
            )
            cache_root = lib.paths.read_path(".cache")
            total = sum(
                f.stat().st_size
                for f in cache_root.rglob("*")
                if not f.is_symlink() and f.is_file()
            )
            check(total + size + 1000000 <= quota, "Workspace cache quota reached")
            files = {}
            for name in names:
                st.check()
                files[name] = transfer(lib, st, st.path / name, dst / name)
            row = dict(
                job=st.job.id,
                key=key,
                spec=spec,
                workers=st.telemetry,
                scratch=st.peak_scratch_bytes,
                folder=str(dst),
                files=files,
                summary=summary,
                hit=False,
            )
            lib.paths.write_json(dst / "receipt.json", row)
            pointer = dict(
                job=st.job.id, sha256=hash_file(lib.paths.read_path(dst / "receipt.json"))
            )
            st.check()
            lib.jobs.succeed(st.job.id, st.job.owner_token, artifacts=[pointer])
            published = True
            lib.paths.write_json(ready, pointer, overwrite=True)
            return row
        finally:
            if not published and lib.paths.read_path(dst).exists():
                lib.paths.delete_regenerable(dst)
            lib.paths.delete_regenerable(st.path)


def identity(info):
    return dict(
        code={
            n: hash_file(Path(__file__).with_name(n + ".py")) for n in ("worker", "dsp", "models")
        },
        ffmpeg=info["ffmpeg"],
        versions=info["versions"],
    )


def run(lib, p, source, chain, *, analyze=False, parent=None, event=None, dry=False):
    path, digest, binding, vad = select(lib, p, source)
    c = Chain.model_validate(chain.model_dump())
    if vad and not c.phrases:
        c = Chain.model_validate(dict(c.model_dump(), phrases=vad))
    if parent:
        check(revision(lib, p, parent)["source_sha"] == digest, "Rebase on the selected source")
    info = doctor(lib)
    check(info["ffmpeg"], "Missing FFmpeg")
    use = not c.bypass and c.wet and c.denoise == "rnnoise"
    if use:
        check(info["model"] == "verified", "Check local model and digest")
    model = SHA if use and info["model"] == "verified" else None
    config = dict(chain=c.model_dump(), analyze=analyze)
    spec = dict(
        kind="analysis" if analyze else "dialogue",
        source_sha=digest,
        config=config,
        model=model,
        implementation=identity(info),
        format="48k s16 PCM, preserve channels",
    )
    settings = dict(**spec, editorial=binding, parent=parent, source=source, approved=False)
    rid = content_hash(settings)
    if not dry:
        put(lib, STATE / p.id / "settings" / (rid + ".json"), encode(settings))

    def build(st):
        transfer(lib, st, path, st.path / "source.wav", digest)
        lib.paths.write_json(st.path / "request.json", config)
        if model:
            lib.paths.write_bytes(st.path / "model", verified(lib, MODEL, SHA, 302903))
        st.run([sys.executable, "-m", "personalstudio.voice.worker"], label="dialogue", timeout=850)
        d = json.loads(verified(lib, st.path / "report.json", limit=48000000))
        summary = dict(
            source=d["source"],
            warnings=d["diagnosis"]["review"] + d.get("warnings", []),
            decision=d["decision"],
        )
        for k in ("before", "after"):
            if k in d:
                summary[k] = {key: v for key, v in d[k].items() if key != "timeline"}
        return ["report.json"] + ([] if analyze else ["stem.wav", "voice.wav"]), summary

    row = produce(lib, p, spec, build, event, dry)
    return dict(row, audio_revision=rid, editorial=binding)
