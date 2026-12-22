"""Validate actual encoded frames, range, timing, audio packet identity and PCM."""

import hashlib
import json
from fractions import Fraction as F
from pathlib import Path

import av
import numpy as np

from .scopes import picture
from .signal import decode, lab, tags


def audio(name):
    packets = hashlib.sha256()
    pcm = hashlib.sha256()
    n = 0
    with av.open(name, options={"format_whitelist": "mov"}) as c:
        s = c.streams.audio[0]
        if s.rate != 48000 or s.codec_context.name != "aac" or s.start_time != 0:
            raise ValueError("Require qualified 48 kHz AAC")
        duration = s.duration * s.time_base * 48000
        for p in c.demux(s):
            if p.pts is not None:
                packets.update(f"{p.pts * p.time_base}:{p.size}:".encode())
                packets.update(bytes(p))
            for f in p.decode():
                if f.pts * f.time_base * 48000 != n:
                    raise ValueError("AAC gap")
                pcm.update(f.to_ndarray().tobytes())
                n += f.samples
        if duration.denominator != 1 or not duration <= n <= duration + 1024:
            raise ValueError("Audio tail")
    return dict(duration=int(duration), decoded=n, packets=packets.hexdigest(), pcm=pcm.hexdigest())


def main():
    d = json.loads(Path("report.json").read_bytes())
    name = "Final-Edit.mp4"
    fps = F(d["fps"])
    report = {}
    target = np.load("target.npy", allow_pickle=False)
    with av.open(name) as c:
        s = c.streams.video[0]
        s.thread_count = 2
        m = tags(s)
        if m["format"] != "yuv420p" or [
            m[k] for k in ["transfer", "matrix", "primaries", "range"]
        ] != ["bt709"] * 3 + ["limited"]:
            raise ValueError("Output transform mismatch")
        if [s.width, s.height] != d["size"] or s.duration * s.time_base != d["frames"] / fps:
            raise ValueError("Changed output size or duration")
        pts = []
        for i, f in enumerate(c.decode(s)):
            t = f.pts * f.time_base
            if t != i / fps:
                raise ValueError("Changed PTS")
            pts.append(str(t))
            if i == d["still"] - d["first"]:
                x, _ = decode(f, m)
                picture(x).save("decoded.png")
                z = np.abs(x - target) * 255
                report.update(
                    mae=float(z.mean()),
                    peak=float(z.max()),
                    p99=float(np.percentile(z, 99)),
                    mean_delta_e76=float(
                        np.linalg.norm(lab(x[::8, ::8]) - lab(target[::8, ::8]), axis=-1).mean()
                    ),
                )
        if len(pts) != d["frames"] or bool(c.streams.audio) != d["copy_audio"]:
            raise ValueError("Missing frames or changed mapping")
    if d["copy_audio"]:
        original = audio("source")
        current = audio(name)
        if current != original or current["duration"] != round(len(pts) * 48000 / fps):
            raise ValueError("Audio identity mismatch")
        report.update(audio=current, identical=True)
    report.update(output=m, pts=pts)
    Path("encoded.json").write_text(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
