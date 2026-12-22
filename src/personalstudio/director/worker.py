"""Bounded supervised picture composition and independent review decode."""

import io
import json
import wave
import zipfile
from fractions import Fraction as F
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image

from personalstudio.color.signal import decode, encode, rgba_over, tags
from personalstudio.color.verify import audio
from personalstudio.mixing.delivery import main as meter


def require(ok):
    if not ok:
        raise ValueError("Invalid review clock, picture or sound")


def treatment(data, length, size):
    from personalstudio.scene.motion import cubic

    texture = mask = None
    if "paper" in data:
        with Image.open(data["paper"]) as im:
            texture = np.asarray(im.convert("RGB").resize(size), dtype=np.float32) / 255
    if "mask" in data:
        with Image.open(data["mask"]) as im:
            mask = np.asarray(im.convert("L"), dtype=np.float32) / 255

    def apply(x, i):
        if texture is not None:
            weight = 0.48 * np.clip(
                1 - np.linalg.norm(x - x[5, 5], axis=2, keepdims=True) / 0.12, 0, 1
            )
            x = x * (1 - weight) + texture * weight
        if mask is not None:
            hero = data["hero"]
            t = hero["transform"]
            scale = t["scale"][0]
            for curve in hero.get("curves", []):
                a, b = curve["keys"]
                scale += (b["value"][0] - scale) * cubic(a["ease"], i / (length - 1))
            factor = scale * size[0] / 1920000
            dx, dy = [
                v * size[0] / 1920 - u * factor
                for v, u in zip(t["position"], t["anchor"], strict=True)
            ]
            matte = cv2.warpAffine(mask, np.float32([[factor, 0, dx], [0, factor, dy]]), size)
            edge = cv2.GaussianBlur(matte, (0, 0), 2)[:, :, None]
            x = x * (0.91 + 0.09 * edge)
        return x

    return apply


def pictures(conf):
    fps = F(conf["fps"])
    count = 0
    with av.open("picture.mp4", "w") as movie:
        stream = movie.add_stream("libx264", rate=fps)
        size = tuple(conf["size"])
        stream.width, stream.height = size
        stream.pix_fmt = "yuv420p"
        stream.options = dict(
            crf=str(min(conf["crf"], 15)),
            threads="2",
            preset="veryfast",
            bf="0",
            colorspace="bt709",
            color_primaries="bt709",
            color_trc="bt709",
            color_range="tv",
        )
        for name, length, fade in conf["sources"]:
            data = conf["treatments"].get(name)
            process = treatment(data or {}, length, size)
            with av.open(name) as source:
                s = source.streams.video[0]
                s.thread_count = 2
                m = tags(s)
                require((s.width, s.height) == size)
                seen = 0
                for i, f in enumerate(source.decode(s)):
                    require(f.pts * f.time_base == i / fps and i < length)
                    seen += 1
                    if str(count) in conf["overlays"]:
                        archive, entry, amount = conf["overlays"][str(count)]
                        with zipfile.ZipFile(archive) as z:
                            require(z.getinfo(entry).file_size <= 10000000)
                            with Image.open(io.BytesIO(z.read(entry))) as im:
                                require(im.width * im.height <= 2073600)
                                if im.size != size:
                                    im = im.resize(size, Image.Resampling.LANCZOS)
                                pixels = np.asarray(im.convert("RGBA"), dtype=np.float32) / 255
                        pixels[:, :, 3] *= amount
                        f = encode(rgba_over(decode(f, m)[0], pixels))
                    elif data or fade:
                        x = process(decode(f, m)[0], i)
                        f = encode(x * min(1, (i + 1) / 8) if fade else x)
                    f.pts = count
                    f.time_base = 1 / fps
                    for pkt in stream.encode(f):
                        movie.mux(pkt)
                    count += 1
                require(seen == length)
        for pkt in stream.encode():
            movie.mux(pkt)
    return dict(frames=count)


def review(conf):
    fps = F(conf["fps"])
    n = conf["duration"]
    final = "Final-Edit.mp4"
    meter()
    report = json.loads(Path("encoded.json").read_bytes())
    report.pop("meter")
    report.pop("pts")
    require(report["ceiling_met"] and report["correlation"] > 0.90)
    report["audio"] = audio(final)
    require(report["audio"] == audio("reference.mp4"))
    if conf["talk"]:
        with wave.open("Voice.wav") as f:
            require(f.getnframes() == n and f.getframerate() == 48000)
        with av.open("Simple-Cuts.mp4") as c:
            s = c.streams.video[0]
            s.thread_count = 2
            pts = [v.pts * v.time_base for v in c.decode(s)]
            require(pts == [i / fps for i in range(report["frames"])])
            a = c.streams.audio[0]
            require(a.rate == 48000 and abs(a.duration * a.time_base * 48000 - n) <= 1024)
            report["simple_samples"] = str(a.duration * a.time_base * 48000)
    with av.open(final) as c:
        s = c.streams.video[0]
        s.thread_count = 2
        m = tags(s)
        require(
            [m[k] for k in ("matrix", "primaries", "transfer", "range")]
            == ["bt709"] * 3 + ["limited"]
        )
        require([s.width, s.height] == conf["size"])
        strip = Image.new("RGB", (s.width * 3, s.height * 2))
        marks = [round(i * (report["frames"] - 1) / 5) for i in range(6)]
        prev = None
        black = []
        freeze = longest = 0
        jumps = []
        for i, f in enumerate(c.decode(s)):
            x = decode(f, m)[0]
            small = x[::6, ::6]
            if np.percentile(small, 98) < 0.023:
                black.append(i)
            if prev is not None:
                delta = float(np.mean(np.abs(small - prev)))
                if delta > 0.26:
                    jumps.append(i)
                freeze = freeze + 1 if delta < 0.0001 else 0
                longest = max(longest, freeze)
            prev = small
            if i in marks:
                j = marks.index(i)
                strip.paste(
                    Image.fromarray(np.rint(x * 255).astype("uint8")),
                    (j % 3 * s.width, j // 3 * s.height),
                )
        strip.save("review.jpg", quality=95)
        report.update(tags=m, black=black, freeze=longest, jumps=jumps, marks=marks)
    return report


if __name__ == "__main__":
    cv2.setNumThreads(1)
    config = json.loads(Path("director.json").read_bytes())
    result = (review if config["qa"] else pictures)(config)
    Path("checked.json").write_text(json.dumps(result, allow_nan=False))
