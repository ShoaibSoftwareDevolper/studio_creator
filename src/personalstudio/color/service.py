"""Immutable project-scoped grades, projected from verified jobs or pinned local media."""

import json
import re
import sys
from fractions import Fraction
from math import lcm
from pathlib import Path

from personalstudio.core.hashing import content_hash, hash_file
from personalstudio.core.serialization import canonical_json_bytes as encode
from personalstudio.editorial.preview import compose
from personalstudio.editorial.service import descriptor, store
from personalstudio.editorial.speech import check, put, verified
from personalstudio.intelligence.source import pinned
from personalstudio.mixing.service import Binding, editorial, resolve
from personalstudio.voice.service import doctor, produce, transfer, verify

from .models import Review

STATE = Path(".state/color")


def fingerprint(lib):
    d = doctor(lib)
    root = Path(__file__).parent
    code = {
        f.name: hash_file(f) for f in root.glob("*.py") if f.name not in ("cli.py", "presets.py")
    }
    code["captions"] = hash_file(root.parent / "editorial/render.py")
    return dict(code=code, ffmpeg=d["ffmpeg"], versions=d["versions"])


def decision(lib, p, rid):
    check(re.fullmatch("[a-f0-9]{64}", rid), "Select a color revision")
    d = json.loads(verified(lib, STATE / p.id / "settings" / (rid + ".json")))
    check(content_hash(d) == rid, "Revision identity")
    return d


def origin(lib, p, src):
    captions = []
    cuts = []
    binding = {}
    if src.kind == "raw":
        check(
            Path(src.id).name == src.id and not src.id.startswith(".") and "\\" not in src.id,
            "Choose one project Raw file",
        )
        path = Path(p.path) / "Raw" / src.id
    elif src.kind == "asset":
        r = lib.get(src.id)
        lib.hydrate(r)
        check(
            r.availability == "available"
            and r.permission not in ("denied", "restricted")
            and r.sha256 == src.sha,
            "Unavailable asset",
        )
        path = Path(r.path)
    elif src.kind == "study":
        check(src.id == src.sha, "Select a registered study")
        path = STATE / p.id / "studies" / src.sha
    else:
        check(src.mix_job and src.revision, "Select a mix job and decision")
        row = verify(lib, p, src.id, group="mix")
        mix, d = resolve(lib, p, src.mix_job, src.revision)
        base = d["origin"]
        check(
            row["spec"]["kind"] == "mixed-preview"
            and row["spec"]["master"] == mix["files"]["Master.wav"]
            and row["spec"]["picture"] == base["video"]
            and row["files"]["Final-Edit.mp4"] == src.sha
            and row["summary"]["ceiling_met"],
            "mix picture, soundtrack or ceiling mismatch",
        )
        binding = dict(
            mix=src.revision,
            master=mix["files"]["Master.wav"],
            picture=base["video"],
            samples=base["samples"],
            fps=base["fps"],
        )
        if base.get("binding"):
            actual, _, video = editorial(lib, p, Binding(**base["binding"]))
            check(actual == base, "Changed editorial binding")
            rev = base["editorial"]["revision"]
            binding.update(revision=rev, spine=base["editorial"]["spine"], stem=base["stem"])
            cuts = [c["start"] for c in base["editorial"]["cuts"]]
            if video["profile"] == "final":
                timeline = store(lib, p).get(rev).timeline
                design, _ = compose(lib, p, timeline, rev, descriptor(lib, p, timeline))
                captions = design["captions"]
        path = Path(row["folder"]) / "Final-Edit.mp4"
    with pinned(lib.paths, path, src.sha, max_bytes=240000000):
        pass
    return path, captions, cuts, binding


def execute(lib, p, request, *, preview=True, parent=None, event=None, dry=False):
    r = Review.model_validate(request.model_dump())
    src = r.source
    path, captions, cuts, binding = origin(lib, p, src)
    if parent:
        old = decision(lib, p, parent)
        check(
            old["request"]["source"] == src.model_dump() and old["binding"] == binding,
            "Restore against original input",
        )
    g = r.grade
    masks = sorted({sha for region in g.regions for w in region.windows for sha in w.matte})
    base = STATE / p.id
    files = [(base / "masks" / (k + ".png"), k + ".png", k) for k in masks]
    if g.lut:
        key = g.lut.sha
        files.append((base / "tables" / (key + ".cube"), "look.cube", key))
    total = 0
    import os

    for f, _, sha in files:
        with pinned(lib.paths, f, sha, max_bytes=4000000) as (fd, _):
            total += os.fstat(fd).st_size
    check(total <= 150000000, "External resource limit")
    d = dict(request=r.model_dump(), binding=binding, parent=parent, approved=False, version=1)
    rid = content_hash(d)
    spec = dict(
        kind="grade" if preview else "analysis",
        recipe=content_hash(dict(d, parent=None)),
        implementation=fingerprint(lib),
        captions=content_hash(captions),
        cuts=cuts,
    )
    if not dry:
        put(lib, base / "settings" / (rid + ".json"), encode(d))

    def build(st):
        transfer(lib, st, path, st.path / "source", src.sha)
        for f, name, sha in files:
            transfer(lib, st, f, st.path / name, sha)
        lib.paths.write_json(
            st.path / "stage.json",
            dict(request=r.model_dump(), captions=captions, cuts=cuts, preview=preview),
        )
        lib.paths.write_json(st.path / "recipe.json", r.model_dump())
        st.run(
            [sys.executable, "-m", "personalstudio.color.worker"],
            label="grade" if preview else "scopes",
        )
        report = json.loads(verified(lib, st.path / "report.json"))
        if binding:
            check(
                report["available"] == row_count(binding)
                and Fraction(report["fps"]) == Fraction(binding["fps"])
                and report["audio"],
                "Edited duration changed",
            )
        summary = {
            k: report[k]
            for k in (
                "source_size",
                "size",
                "fps",
                "frames",
                "available",
                "times",
                "caption_frames",
                "copy_audio",
                "lost",
                "video",
                "input",
                "output",
                "proposal",
                "selections",
            )
        }
        names = [
            "recipe.json",
            "report.json",
            "source.png",
            "grade.png",
            "split.png",
            "sheet.png",
            "scopes.png",
            "curves.png",
        ]
        names.extend(sorted(f.name for f in st.path.glob("mask-*.png")))
        for name in ("windows.png", "graded.png"):
            if (st.path / name).exists():
                names.append(name)
        if report["video"]:
            scale = lcm(48000, Fraction(report["fps"]).numerator)
            args = ["ffmpeg", "-nostdin", "-v", "error", "-n", "-threads", "1", "-i", "picture.mp4"]
            if report["copy_audio"]:
                args += [
                    "-threads",
                    "1",
                    "-format_whitelist",
                    "mov",
                    "-i",
                    "source",
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                ]
            else:
                args += ["-map", "0:v:0"]
            st.run(
                args
                + [
                    "-map_metadata",
                    "-1",
                    "-map_chapters",
                    "-1",
                    "-c",
                    "copy",
                    "-movie_timescale",
                    str(scale),
                    "-movflags",
                    "+faststart",
                    "Final-Edit.mp4",
                ],
                label="packet copy",
            )
            st.run([sys.executable, "-m", "personalstudio.color.verify"], label="decode and verify")
            result = json.loads(verified(lib, st.path / "encoded.json"))
            summary["decoded"] = {k: v for k, v in result.items() if k != "pts"}
            names.extend(["Final-Edit.mp4", "encoded.json", "decoded.png"])
        return names, summary

    return dict(produce(lib, p, spec, build, event, dry, group="color"), revision=rid)


def row_count(binding):
    return round(binding["samples"] * Fraction(binding["fps"]) / 48000)


def restore(lib, p, rid, **options):
    return execute(
        lib, p, Review.model_validate(decision(lib, p, rid)["request"]), parent=rid, **options
    )
