"""Immutable sound decisions bound to editorial receipts or pinned silent study renders."""

import json
import sys
from fractions import Fraction
from math import lcm
from pathlib import Path

from personalstudio.core.hashing import content_hash
from personalstudio.core.serialization import canonical_json_bytes as encode
from personalstudio.editorial.preview import verify as picture_job
from personalstudio.editorial.speech import check, put, verified
from personalstudio.intelligence.source import pinned
from personalstudio.voice.delivery import check_binding, stage_file
from personalstudio.voice.service import produce, transfer, verify

from .library import STATE, analyze, fingerprint, live
from .models import Key, Mix, Strict


class Binding(Strict):
    voice: str
    revision: Key
    picture: str


def editorial(lib, p, b):
    voice, _, binding = check_binding(lib, p, b.voice, b.revision)
    picture = picture_job(lib, p, b.picture)
    check(
        binding
        and picture["profile"] in ("final", "simple")
        and all(binding[k] == picture[k] for k in ("revision", "spine")),
        "Picture and dialogue do not belong together",
    )
    check(voice["summary"]["source"]["channels"] == 1, "Use a mono dialogue stem")
    phrases = [[r["start"], r["end"]] for r in voice["spec"]["config"]["chain"]["phrases"]]
    return (
        dict(
            binding=b.model_dump(),
            editorial=binding,
            stem=voice["files"]["stem.wav"],
            video=picture["files"]["edit.mp4"],
            samples=voice["summary"]["source"]["converted"],
            fps=binding["fps"],
            phrases=phrases,
        ),
        voice,
        picture,
    )


def decision(lib, p, key):
    import re

    check(re.fullmatch("[a-f0-9]{64}", key), "Invalid mix revision")
    data = json.loads(verified(lib, STATE / p.id / "settings" / (key + ".json")))
    check(content_hash(data) == key, "Decision changed")
    return data


def arrange(lib, p, mix, *, binding=None, study=None, parent=None, event=None, dry=False):
    mix = Mix.model_validate(mix.model_dump())
    check(bool(binding) != bool(study), "Choose one clock")
    if binding:
        origin, voice, _ = editorial(lib, p, binding)
    else:
        origin = study
        check(not origin.get("binding") and not origin.get("stem"), "Only silent studies")
    check(mix.samples == origin["samples"], "Wrong timeline length")
    if parent:
        check(decision(lib, p, parent)["origin"] == origin, "Unrelated parent")
    keys = sorted({c.asset for c in mix.cues})
    check(len(keys) <= 32, "Too many decoded sources")
    inventory = {k: live(lib, k) for k in keys}
    sources = {}
    duration = 0
    for k, r in inventory.items():
        duration += r.extraction.metadata["seconds"] * r.extraction.metadata["channels"]
        sources[k] = dict(sha=r.sha256, channels=r.extraction.metadata["channels"], path=r.path)
    check(duration <= 1150, "Decode budget exceeded")
    settings = dict(
        mix=mix.model_dump(), sources=sources, origin=origin, parent=parent, approved=False
    )
    rid = content_hash(settings)
    spec = dict(
        kind="mix",
        recipe=content_hash(dict(settings, parent=None)),
        implementation=fingerprint(lib, "analysis", "engine"),
        samples=mix.samples,
    )
    if dry:
        return dict(revision=rid, **produce(lib, p, spec, None, dry=True, group="mix"))
    assets = {k: analyze(lib, p, k, event=event) for k in keys}
    for cue in mix.cues:
        check(
            cue.offset + cue.length <= assets[cue.asset]["summary"]["samples"],
            "Excerpt outside source",
        )
    put(lib, STATE / p.id / "settings" / (rid + ".json"), encode(settings))

    def build(st):
        staged = {}
        if binding:
            stage_file(lib, st, voice, "stem.wav", "stem.wav")
        for i, (k, row) in enumerate(assets.items()):
            name = f"asset{i}.pcm"
            stage_file(lib, st, row, "editing.pcm", name)
            staged[k] = dict(file=name, channels=sources[k]["channels"])
        lib.paths.write_json(
            st.path / "config.json",
            dict(
                mix=mix.model_dump(),
                dialogue=bool(binding),
                phrases=origin.get("phrases", []),
                sources=staged,
            ),
        )
        st.run([sys.executable, "-m", "personalstudio.mixing.engine"], label="mix and master")
        report = json.loads(verified(lib, st.path / "mix.json"))
        info = {
            k: report[k]
            for k in (
                "times",
                "bus_peak_db",
                "bus_rms",
                "counts",
                "issues",
                "correlation",
                "error_lsb",
                "peak_gain_step",
                "master_gain",
            )
        }
        for name in ("pre", "final"):
            info[name] = {k: v for k, v in report[name].items() if k != "timeline"}
        files = ["mix.json"] + [
            s + ".wav" for s in ("Dialogue", "Music", "SFX", "Ambience", "Premaster", "Master")
        ]
        return files, info

    return dict(produce(lib, p, spec, build, event, group="mix"), revision=rid)


def resolve(lib, p, job, rid):
    row = verify(lib, p, job, group="mix")
    d = decision(lib, p, rid)
    check(row["spec"].get("recipe") == content_hash(dict(d, parent=None)), "Wrong mix revision")
    for k, s in d["sources"].items():
        check(live(lib, k).sha256 == s["sha"], "Changed sound source")
    return row, d


def render(lib, p, job, rid, *, study_path=None, event=None, dry=False):
    row, d = resolve(lib, p, job, rid)
    origin = d["origin"]
    if origin.get("binding"):
        actual, _, picture = editorial(lib, p, Binding(**origin["binding"]))
        check(actual == origin and study_path is None, "Recheck source")
    else:
        check(
            study_path and Path(study_path).parent == STATE / p.id / "pictures",
            "Select a registered study movie",
        )
        with pinned(lib.paths, study_path, origin["video"]):
            pass
    spec = dict(
        kind="mixed-preview",
        picture=origin["video"],
        master=row["files"]["Master.wav"],
        duration=origin["samples"],
        fps=origin["fps"],
        ceiling=d["mix"]["ceiling"],
        implementation=fingerprint(lib, "delivery", "service"),
    )

    def build(st):
        if origin.get("binding"):
            stage_file(lib, st, picture, "edit.mp4", "picture.mp4")
        else:
            transfer(lib, st, study_path, st.path / "picture.mp4", origin["video"])
        stage_file(lib, st, row, "Master.wav", "Master.wav")
        scale = lcm(48000, Fraction(spec["fps"]).numerator)
        st.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-n",
                "-threads",
                "1",
                "-i",
                "picture.mp4",
                "-i",
                "Master.wav",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-threads",
                "1",
                "-movie_timescale",
                str(scale),
                "-movflags",
                "+faststart",
                "Final-Edit.mp4",
            ],
            label="AAC and picture copy",
        )
        lib.paths.write_json(st.path / "delivery.json", spec)
        st.run([sys.executable, "-m", "personalstudio.mixing.delivery"], label="decode and inspect")
        result = json.loads(verified(lib, st.path / "encoded.json"))
        return ["Final-Edit.mp4", "encoded.json"], {
            k: v for k, v in result.items() if k not in ("meter", "pts")
        }

    return dict(produce(lib, p, spec, build, event, dry, group="mix"), revision=rid)
