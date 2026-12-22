"""Audition master, picture-preserving remux, and matched listening pairs."""

import json
import sys
from fractions import Fraction
from math import lcm
from pathlib import Path

from personalstudio.core.hashing import content_hash, hash_file
from personalstudio.editorial import preview
from personalstudio.editorial.speech import check, verified

from .service import doctor, produce, revision, select, transfer, verify


def stage_file(lib, st, row, file, target):
    transfer(lib, st, Path(row["folder"]) / file, st.path / target, row["files"][file])


def check_binding(lib, p, job, rid):
    row = verify(lib, p, job)
    settings = revision(lib, p, rid)
    check(
        row["spec"]["kind"] == "dialogue"
        and all(settings.get(k) == v for k, v in row["spec"].items()),
        "Expected matching dialogue revision",
    )
    path, digest, binding, _ = select(lib, p, settings["source"])
    check(settings["source_sha"] == digest and settings["editorial"] == binding, "Source changed")
    return row, path, binding


def export(lib, p, job, rid, picture, enhanced=False, event=None, dry=False):
    row, _, binding = check_binding(lib, p, job, rid)
    video = preview.verify(lib, p, picture)
    profile = video["profile"]
    check(
        profile in ("simple", "final")
        and binding
        and all(binding[k] == video[k] for k in ("revision", "spine")),
        "Use one editorial revision",
    )
    wet = profile == "final" or enhanced
    output = "Simple-Cuts.mp4" if profile == "simple" else "Final-Edit.mp4"
    spec = dict(
        kind=profile,
        video=video["files"]["edit.mp4"],
        dialogue=row["files"]["voice.wav"] if wet else "original",
        revision=video["revision"],
        spine=video["spine"],
        implementation=hash_file(Path(__file__)),
        dependencies=doctor(lib),
        meter=hash_file(Path(__file__).with_name("worker.py")),
    )

    def build(st):
        stage_file(lib, st, video, "edit.mp4", "input.mp4")
        if wet:
            stage_file(lib, st, row, "voice.wav", "voice.wav")
            scale = lcm(48000, Fraction(binding["fps"]).numerator)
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
                    "input.mp4",
                    "-i",
                    "voice.wav",
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "160k",
                    "-threads",
                    "1",
                    "-movie_timescale",
                    str(scale),
                    "-movflags",
                    "+faststart",
                    "picture.mp4",
                ],
                label="remux",
            )
        else:
            stage_file(lib, st, video, "edit.mp4", "picture.mp4")
        st.run(
            [sys.executable, "-m", "personalstudio.voice.delivery", "decode"],
            label="verify picture",
        )
        st.run([sys.executable, "-m", "personalstudio.voice.worker", "1"], label="decode loudness")
        decoded = json.loads(verified(lib, st.path / "decoded.json"))
        info = json.loads(verified(lib, st.path / "sync.json"))
        samples = row["summary"]["source"]["converted"]
        check(
            info["samples"] == samples
            and samples <= (st.path / "decoded.pcm").stat().st_size // 4 <= samples + 1024,
            "Decoded length mismatch",
        )
        (st.path / "picture.mp4").rename(st.path / output)
        return [output, "decoded.json", "sync.json"], dict(
            **info,
            peak=decoded["guard_dbtp"],
            integrated=decoded["integrated"],
            ceiling_met=decoded["guard_dbtp"] <= row["spec"]["config"]["chain"]["ceiling"]
            if wet
            else None,
        )

    result = produce(lib, p, spec, build, event, dry)
    return dict(result, audio_revision=rid if wet else None, picture=picture)


def compare(lib, p, job, rid, other=None, start=0, end=None, dry=False):
    row, path, _ = check_binding(lib, p, job, rid)
    src = row["summary"]["source"]
    if other:
        original = verify(lib, p, other)
        check(
            original["spec"]["kind"] == "dialogue"
            and original["spec"]["source_sha"] == row["spec"]["source_sha"],
            "Select the same recording",
        )
    end = src["converted"] if end is None else end
    check(0 <= start < end <= src["converted"], "Invalid sample region")
    spec = dict(
        kind="compare",
        a=original["files"]["voice.wav"] if other else row["spec"]["source_sha"],
        b=row["files"]["voice.wav"],
        start=start,
        end=end,
        implementation=hash_file(Path(__file__)),
        meter=hash_file(Path(__file__).with_name("worker.py")),
        dependencies=doctor(lib),
    )

    def build(st):
        if other:
            stage_file(lib, st, original, "voice.wav", "source.wav")
        else:
            transfer(lib, st, path, st.path / "source.wav", spec["a"])
        stage_file(lib, st, row, "voice.wav", "voice.wav")
        lib.paths.write_json(st.path / "selection.json", spec)
        st.run([sys.executable, "-m", "personalstudio.voice.delivery", "match"], label="comparison")
        return ["A.wav", "B.wav", "AB.wav", "comparison.json"], json.loads(
            verified(lib, st.path / "comparison.json")
        )

    return produce(lib, p, spec, build, dry=dry)


def sync():
    from hashlib import sha256

    import av

    def picture(path):
        with av.open(path) as c:
            s = c.streams.video[0]
            return [
                (str(packet.pts * s.time_base), sha256(packet).hexdigest())
                for packet in c.demux(s)
                if packet.pts is not None
            ]

    packets = picture("input.mp4")
    if not packets or packets != picture("picture.mp4"):
        raise ValueError("Picture changed")
    with av.open("picture.mp4") as c:
        a = c.streams.audio[0]
        if a.channels != 1 or a.rate != 48000 or a.start_time != 0:
            raise ValueError("Unexpected dialogue format")
        n = 0
        for frame in c.decode(a):
            if frame.pts * frame.time_base * 48000 != n:
                raise ValueError("Audio discontinuity")
            n += frame.samples
        expected = a.duration * a.time_base * 48000
        if expected.denominator != 1 or not expected <= n <= expected + 1024:
            raise ValueError("Invalid audio clock")
    Path("sync.json").write_text(
        json.dumps(
            dict(
                packets=content_hash(packets), frames=len(packets), samples=int(expected), decoded=n
            )
        )
    )


def match():
    import wave

    import numpy as np

    from .dsp import blocks
    from .worker import audio, ff, meter, pcm_info

    spec = json.loads(Path("selection.json").read_text())
    a, b = spec["start"], spec["end"]
    x, info = pcm_info()
    ch = info["channels"]
    ff("-i", "voice.wav", "-f", "f32le", "b.pcm")
    metrics = []
    for label, data in zip("AB", (x, audio("b.pcm", ch)), strict=True):
        data[a:b].tofile(label + ".raw")
        metrics.append(meter(label + ".raw", ch, label))
    target = min(
        (
            m["integrated"] + min(0, -1.5 - m["guard_dbtp"])
            for m in metrics
            if m["integrated"] is not None
        ),
        default=None,
    )
    matched = all(m["integrated"] is not None for m in metrics)
    rows = []
    with wave.open("AB.wav", "wb") as pair:
        params = (ch, 2, 48000, 0, "NONE", "PCM")
        pair.setparams(params)
        for label, m in zip("AB", metrics, strict=True):
            gain = (
                target - m["integrated"]
                if matched
                else min(0, -1.5 - max(v["guard_dbtp"] for v in metrics))
            )
            with wave.open(label + ".wav", "wb") as out:
                out.setparams(params)
                for _, z in blocks(audio(label + ".raw", ch)):
                    pcm = (
                        np.clip(np.rint(z * 32768 * 10 ** (gain / 20)), -32768, 32767)
                        .astype("<i2")
                        .tobytes()
                    )
                    out.writeframesraw(pcm)
                    pair.writeframesraw(pcm)
            if label == "A":
                pair.writeframesraw(bytes(48000 * ch))
            ff("-i", label + ".wav", "-f", "f32le", label + ".pcm")
            post = meter(label + ".pcm", ch, label + "post")
            rows.append(
                dict(name=label, gain=gain, integrated=post["integrated"], peak=post["guard_dbtp"])
            )
    ok = (
        all(r["integrated"] is not None for r in rows)
        and abs(rows[0]["integrated"] - rows[1]["integrated"]) <= 0.5
    )
    Path("comparison.json").write_text(json.dumps(dict(matched=ok, rows=rows)))


if __name__ == "__main__":
    if sys.argv[1] == "decode":
        sync()
    else:
        match()
