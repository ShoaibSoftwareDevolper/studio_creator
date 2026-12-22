"""Packet and decoded checks are independent of the muxer's progress log."""

import json
import wave
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import av
import numpy as np

from personalstudio.voice.dsp import audio, blocks
from personalstudio.voice.worker import ff, meter

from .models import frame


def packets(path):
    with av.open(path) as c:
        s = c.streams.video[0]
        return [
            (str(p.pts * s.time_base), sha256(p).hexdigest())
            for p in c.demux(s)
            if p.pts is not None
        ]


def main():
    spec = json.loads(Path("delivery.json").read_text())
    target = "Final-Edit.mp4"
    if packets("picture.mp4") != packets(target):
        raise ValueError("Changed picture")
    with wave.open("Master.wav") as w:
        n = w.getnframes()
        ch = w.getnchannels()
        if n != spec["duration"] or w.getframerate() != 48000:
            raise ValueError("Master length")
    with av.open(target) as c:
        v = c.streams.video[0]
        v.thread_count = 2
        pts = []
        for i, f in enumerate(c.decode(v)):
            stamp = f.pts * f.time_base
            if stamp != i / Fraction(spec["fps"]):
                raise ValueError("Unexpected frame timestamp")
            pts.append(str(stamp))
        if frame(len(pts), spec["fps"]) != n:
            raise ValueError("Picture duration")
    with av.open(target) as c:
        a = c.streams.audio[0]
        if (
            a.channels != ch
            or a.rate != 48000
            or a.start_time != 0
            or a.duration * a.time_base * 48000 != n
        ):
            raise ValueError("Audio metadata")
        count = 0
        for f in c.decode(a):
            if f.pts * f.time_base * 48000 != count:
                raise ValueError("AAC gap")
            count += f.samples
        if not n <= count <= n + 1024:
            raise ValueError("AAC tail")
    ff("-i", target, "-map", "0:a:0", "-f", "f32le", "decoded.pcm")
    decoded = audio("decoded.pcm", ch)
    if not n <= len(decoded) <= n + 1024:
        raise ValueError("Decoder disagreement")
    d = meter("decoded.pcm", ch, "encoded")
    energy = np.zeros(3)
    with wave.open("Master.wav") as w:
        for i, y in blocks(decoded[:n]):
            x = np.frombuffer(w.readframes(len(y)), "<i2").astype(float).reshape(y.shape) / 32768
            energy += [np.sum(x * x), np.sum(y * y), np.sum(x * y)]
    corr = energy[2] / max(1e-14, np.sqrt(energy[0] * energy[1]))
    result = dict(
        pts=pts,
        frames=len(pts),
        samples=n,
        decoded=count,
        ffmpeg=len(decoded),
        correlation=float(corr),
        meter=d,
        loudness=d["integrated"],
        true_peak=d["guard_dbtp"],
        ceiling_met=d["guard_dbtp"] <= spec["ceiling"],
    )
    Path("encoded.json").write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
