"""Scoped audio extensions to library, verified project acquisition and resumable analysis."""

import json
import sys
from pathlib import Path

from personalstudio.core.hashing import content_hash, hash_file
from personalstudio.core.serialization import canonical_json_bytes as encode
from personalstudio.editorial.speech import check, put, verified
from personalstudio.intelligence.models import Recipe
from personalstudio.intelligence.source import pinned
from personalstudio.voice.service import doctor, produce, transfer, verify

from .models import BEDS, Synth, Track

STATE = Path(".state/mix")


def fingerprint(lib, *modules):
    info = doctor(lib)
    return dict(
        code={n: hash_file(Path(__file__).with_name(n + ".py")) for n in ["models", *modules]},
        meter=hash_file(Path(__file__).parents[1] / "voice/worker.py"),
        ffmpeg=info["ffmpeg"],
        versions=info["versions"],
    )


def generate(lib, recipes, event=None, *, shared=False, project=None):
    check(
        1 <= len(recipes) <= 32
        and sum(c.seconds or (36 if c.style in BEDS else 9) for c in recipes) <= 600,
        "Batch limit",
    )
    check(shared or project, "Choose a project or explicit shared scope")
    with lib.operation(
        "sound-generation",
        content_hash([c.model_dump() for c in recipes]),
        Recipe(timeout=480, scratch_bytes=550000000),
        event,
    ) as st:
        try:
            lib.paths.write_json(st.path / "sounds.json", [c.model_dump() for c in recipes])
            st.run([sys.executable, "-m", "personalstudio.mixing.synthesis"], label="synthesize")
            output = json.loads(verified(lib, st.path / "generation.json"))
            for i, item in enumerate(output["items"]):
                st.check()
                check(Synth.model_validate(item["recipe"]) == recipes[i], "Unexpected recipe")
                data = verified(lib, st.path / f"item{i}.wav", limit=15000000)
                sha = hash_file(st.path / f"item{i}.wav")
                path = STATE / "generation" / (sha + ".wav")
                put(lib, path, data)
                item.update(path=str(path), sha=sha)
                put(lib, STATE / "synthesis" / (content_hash(item) + ".json"), encode(item))
            lib.jobs.succeed(st.job.id, st.job.owner_token, artifacts=output["items"])
            result = dict(
                **output, job=st.job.id, workers=st.telemetry, scratch=st.peak_scratch_bytes
            )
        finally:
            lib.paths.delete_regenerable(st.path)

    from personalstudio.acquisition.service import Acquisition

    acquisition = Acquisition(lib.paths.root, config=lib.config)
    for item in result["items"]:
        name = item["recipe"]["style"]
        target = (
            dict(library="Music/Personal" if name in BEDS else "SFX")
            if shared
            else dict(client=project.client_id, project=project.id, role="Assets")
        )
        record = acquisition.acquire(
            str(lib.paths.root / item["path"]),
            event=event,
            creator="PersonalStudio • " + name,
            permission="Original local procedural study",
            **target,
        )
        check(record["sha256"] == item["sha"], "Changed sound")
        item.update(path=record["path"], acquisition=record["job_id"])
    return result


def register(lib, path):
    lib.scan(target=str(path))
    return next(r for r in lib.records() if r.path == str(path))


def live(lib, key):
    r = lib.get(key)
    check(
        r.extraction.validation == "qualified"
        and r.extraction.metadata.get("audio")
        and r.availability == "available",
        "Audio unavailable",
    )
    lib.hydrate(r)
    check(r.permission not in ("denied", "restricted"), "Permission blocked")
    with pinned(lib.paths, r.path, r.sha256, max_bytes=150000000):
        pass
    return r


def analyze(lib, p, key, *, event=None, dry=False):
    r = live(lib, key)
    meta = r.extraction.metadata
    ch = meta["channels"]
    check(
        meta["sample_rate"] in (16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000)
        and ch in (1, 2)
        and meta["seconds"] <= 180,
        "Unsupported format or length",
    )
    spec = dict(
        kind="music-analysis",
        sha=r.sha256,
        channels=ch,
        rate=meta["sample_rate"],
        implementation=fingerprint(lib, "analysis"),
    )

    def build(st):
        transfer(lib, st, r.path, st.path / "source", r.sha256)
        lib.paths.write_bytes(st.path / "channels", str(ch).encode())
        st.run([sys.executable, "-m", "personalstudio.mixing.analysis"], label="music analysis")
        d = json.loads(verified(lib, st.path / "analysis.json"))
        check(
            abs(d["seconds"] - meta["seconds"]) < 0.16, "Confirm audio duration against container"
        )
        summary = {
            k: d[k]
            for k in (
                "samples",
                "channels",
                "seconds",
                "peak",
                "attack",
                "tail",
                "peak_db",
                "rms_db",
                "spread",
                "centroid_hz",
                "transients_second",
                "times",
            )
        }
        summary.update(
            bpm=d["grid"]["bpm"], sections=len(d["sections"]), lufs=d["meter"]["integrated"]
        )
        return ["analysis.json", "editing.pcm"], summary

    return produce(lib, p, spec, build, event, dry, group="mix")


def report(lib, p, row):
    r = verify(lib, p, row["job"], group="mix")
    return json.loads(
        verified(lib, Path(r["folder"]) / "analysis.json", r["files"]["analysis.json"])
    )


def candidate(lib, p, track, asset=None, parent=None):
    r = live(lib, asset) if asset else None
    if parent:
        load_card(lib, p, parent)
    card = dict(track=track.model_dump(), asset=asset, sha=r.sha256 if r else None, parent=parent)
    key = content_hash(card)
    put(lib, STATE / p.id / "cards" / (key + ".json"), encode(card))
    return dict(id=key, **card)


def load_card(lib, p, key):
    import re

    check(re.fullmatch("[a-f0-9]{64}", key), "Candidate identity")
    d = json.loads(verified(lib, STATE / p.id / "cards" / (key + ".json")))
    check(content_hash(d) == key, "Changed candidate")
    return d


def rank(brief, track, stats, ref=None):
    fields = set(
        " ".join([track.name, track.description or "", *track.qualities]).casefold().split()
    )
    desired = set(" ".join([brief.emotion, brief.rhythm, *brief.instruments]).casefold().split())
    if track.decision == "rejected" or any(t.casefold() in fields for t in brief.exclude):
        return None
    reasons = {"semantic_matches": sorted(desired & fields)}
    scores = dict(
        annotation=round(25 * len(fields & desired) / max(1, len(desired)), 2),
        vocal=10 if track.vocals == brief.vocals else 0,
        usage=-min(10, track.previous_uses * 2),
        local=10 if stats else 0,
    )
    if stats:
        activity = min(1, stats["transients_second"] / 5)
        brightness = min(1, stats["centroid_hz"] / 4200)
        scores.update(
            duration=10 * min(stats["seconds"] / brief.seconds, 1),
            structure=5 * min(stats["sections"] / brief.sections, 1),
            rhythm=10
            if brief.bpm is None
            else max(0, 10 - abs((stats["bpm"] or 0) - brief.bpm) / 4),
            density=10 * (1 - abs(activity - brief.density)),
            energy=10 * (1 - abs((activity + brightness) * 0.5 - brief.energy)),
            speech_space=10 * (1 - brief.speech * brightness),
        )
        if ref:
            scores["reference"] = 10 * (
                1
                - min(
                    1,
                    abs(ref["centroid_hz"] - stats["centroid_hz"]) / 4200
                    + abs(ref["transients_second"] - stats["transients_second"]) / 10,
                )
            )
    reasons.update(
        scores={k: round(v, 2) for k, v in scores.items()},
        audition="Check hooks, language and rights",
        score=round(sum(scores.values()), 2),
    )
    return reasons


def active_cards(lib, p):
    folder = lib.paths.read_path(STATE / p.id / "cards")
    from itertools import islice

    files = sorted(islice(folder.glob("*.json"), 501))
    check(len(files) <= 500, "Narrow candidate archive")
    rows = {f.stem: load_card(lib, p, f.stem) for f in files}
    obsolete = {row["parent"] for row in rows.values()}
    return {k: v for k, v in rows.items() if k not in obsolete}


def shortlist(lib, p, brief, kind="music", limit=5):
    rows = active_cards(lib, p)
    ref = analyze(lib, p, brief.reference)["summary"] if brief.reference else None
    out = []
    for key, row in rows.items():
        track = Track.model_validate(row["track"])
        if track.kind != kind or track.decision == "rejected":
            continue
        stats = None
        if row["asset"]:
            r = live(lib, row["asset"])
            check(r.sha256 == row["sha"], "Reindex changed source")
            stats = analyze(lib, p, r.catalog_id)["summary"]
        reasons = rank(brief, track, stats, ref)
        if reasons:
            out.append(dict(id=key, **row, **reasons))
    return sorted(out, key=lambda d: (-d["score"], d["id"]))[:limit]
