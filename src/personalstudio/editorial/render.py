"""Single bounded CPU worker. Only staged assets, fixed paths and a pinned movie FD."""

import hashlib
import json
import sys
import wave
from bisect import bisect_right
from fractions import Fraction as F
from pathlib import Path
from time import perf_counter

import av
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from personalstudio.intelligence.worker import container, exact, stream_at
from personalstudio.scene.motion import cubic

cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
SIZES = {"16:9": (640, 360), "9:16": (360, 640), "1:1": (480, 480), "4:5": (400, 500)}


def require(ok):
    if not ok:
        raise ValueError("Unsupported or inconsistent preview timing or geometry")


def audio(fd, spec):
    n = round(spec["frames"] * 48000 / F(spec["rate"]))
    require(0 < n <= 300 * 48000)
    out = np.zeros(n, dtype="<i2")
    with container(fd) as c:
        s = stream_at(c, spec["audio"], "audio")
        res = av.AudioResampler(format="s16", layout="mono", rate=48000)
        with open("source.pcm", "xb") as f:
            for frame in c.decode(s):
                for block in res.resample(frame):
                    f.write(block.to_ndarray().astype("<i2").tobytes())
                require(f.tell() <= 310 * 96000)
            for block in res.resample(None):
                f.write(block.to_ndarray().astype("<i2").tobytes())
    source = np.memmap("source.pcm", mode="r", dtype="<i2")
    seams = []
    for cut in spec["cuts"]:
        start = round(F(cut["audio"]) * 48000)
        a, b = cut["left"], cut["right"]
        length = b - a
        require(0 <= a < b <= n and start + length <= len(source) + 1)
        x = source[start : start + length]
        out[a : a + len(x)] = x
        if a:
            seams.append(dict(sample=a, step=abs(int(out[a]) - int(out[a - 1]))))
    with wave.open("voice.wav", "wb") as f:
        f.setparams((1, 2, 48000, n, "NONE", "PCM"))
        f.writeframes(out.tobytes())
    return dict(samples=n, pcm_sha256=hashlib.sha256(out.tobytes()).hexdigest(), joins=seams)


def resized(img, w, h, fit, anchor, scale):
    y, x = img.shape[:2]
    if fit:
        ratio = min(w / x, h / y)
        nw, nh = round(x * ratio), round(y * ratio)
        result = np.full((h, w, 3), (19, 27, 36), np.uint8)
        result[(h - nh) // 2 : (h - nh) // 2 + nh, (w - nw) // 2 : (w - nw) // 2 + nw] = cv.resize(
            img, (nw, nh), interpolation=cv.INTER_AREA
        )
        return result
    ratio = max(w / x, h / y) * scale
    rw, rh = min(x, round(w / ratio)), min(y, round(h / ratio))
    left = int(np.clip(round(x * anchor - rw / 2), 0, x - rw))
    top = round((y - rh) * 0.3)
    return cv.resize(
        img[top : top + rh, left : left + rw],
        (w, h),
        interpolation=cv.INTER_AREA if ratio < 1 else cv.INTER_LINEAR,
    )


def source_pixels(sample, draft):
    # Keep source PTS and crop coordinates. One proxy frame is live at a time.
    short = min(sample.width, sample.height)
    if draft and short > 720:
        sample = sample.reformat(
            width=round(720 * sample.width / short),
            height=round(720 * sample.height / short),
            format="rgb24",
            interpolation="AREA",
        )
    return sample.to_ndarray(format="rgb24")


def caption(img, words):
    h, w = img.shape[:2]
    base = Image.fromarray(img)
    draw = ImageDraw.Draw(base)
    scale = max(1, min(w, h) / 360)
    for size in range(round((23 if w >= h else 22) * scale), round(14 * scale), -1):
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
        lines = [""]
        for word in words.split():
            test = (lines[-1] + " " + word).strip()
            if draw.textlength(test, font=font) > 0.84 * w:
                lines.append(word)
            else:
                lines[-1] = test
        if len(lines) <= 3 and all(draw.textlength(line, font=font) <= 0.84 * w for line in lines):
            break
    else:
        raise ValueError("Long caption. Split into reviewed cues.")
    step = size + round(7 * scale)
    bottom = round(h * 0.855)
    for i, line in enumerate(lines):
        y = bottom - step * (len(lines) - i)
        half = int(draw.textlength(line, font=font) / 2) + 9
        draw.rounded_rectangle(
            (w // 2 - half, y - 2, w // 2 + half, y + step + 2), radius=5, fill=(16, 26, 38)
        )
        draw.text((w // 2, y + step // 2), line, font=font, anchor="mm", fill="#FFF5DB")
    return np.asarray(base)


def pictures(fd, spec, stats):
    fps = F(spec["rate"])
    times = [F(x) for x in spec["times"]]
    design = spec.get("design", {})
    out = spec.get("output", {})
    w, h = out.get("size", SIZES[design.get("aspect", "16:9")])
    require(240 <= min(w, h) and max(w, h) <= 1920 and w * h <= 2073600 and not (w % 2 or h % 2))
    tracks = {i: (x, y, reset) for i, x, y, reset in design.get("tracks", [])}
    caps = [(F(a), F(b), text) for a, b, text, _ in design.get("captions", [])]
    cuts = {r["start"]: r for r in spec["cuts"]}
    active = None
    src = None
    idx = -1
    cache = {}
    old = None
    anchor = None
    camera = []
    jumps = []
    encode_seconds = 0
    with av.open("picture.mp4", "w") as movie:
        stream = movie.add_stream("libx264", rate=fps)
        stream.width, stream.height = w, h
        stream.codec_context.thread_count = 2
        stream.pix_fmt = "yuv420p"
        stream.options = {
            "crf": str(out.get("crf", 18)),
            "preset": "veryfast",
            "bf": "0",
            "colorspace": "bt709",
            "color_primaries": "bt709",
            "color_trc": "bt709",
        }
        try:
            for i in range(spec["frames"]):
                if i in cuts:
                    active = cuts[i]
                    anchor = None
                if active is None or i >= active["end"]:
                    frame = np.full((h, w, 3), 19, np.uint8)
                else:
                    local = (F(2 * (i - active["start"]) + 1, 2)) / fps
                    source_time = F(active["video"]) + local
                    target = bisect_right(times, source_time) - 1
                    require(0 <= target < len(times))
                    if target < idx or src is None:
                        if src:
                            src.close()
                        src = container(fd)
                        stream_in = stream_at(src, spec["video"], "video")
                        require(
                            stream_in.width * stream_in.height <= 2073600
                            and (stream_in.sample_aspect_ratio or 1) == 1
                        )
                        decoder = src.decode(stream_in)
                        idx = -1
                    while idx < target:
                        sample = next(decoder)
                        idx += 1
                        require(
                            sample.pts is not None
                            and not sample.rotation
                            and sample.pts * exact(sample.time_base) - F(spec["origin"])
                            == times[idx]
                        )
                    img = source_pixels(sample, out.get("quality") == "draft")
                    stamp = (F(active["audio"]) + local) * 16000
                    x, y, reset = tracks.get(idx, (None, None, False))
                    manual = None
                    for clock, value in design.get("anchors", []):
                        if stamp >= clock:
                            manual = value
                    zoom = 1
                    still = None
                    for effect in design.get("effects", []):
                        a, b = effect["range"]
                        if not a <= stamp < b:
                            continue
                        if effect["op"] == "INSERT_BROLL":
                            still = effect["asset"]
                        elif effect["op"] == "REFRAME":
                            manual = effect["value"]
                        elif (
                            effect["op"] == "PUNCH_IN"
                            and x is not None
                            and 280 <= y <= 550
                            and 300 <= x <= 700
                            and b - a >= 24000
                            and img.shape[1] >= w * 1.15
                        ):
                            factor = (
                                cubic(
                                    (250, 100, 250, 1000),
                                    min(1, float(min(stamp - a, b - stamp)) / 8000),
                                )
                                if design["animated"]
                                else 1
                            )
                            zoom = 1 + (effect["value"] / 1000 - 1) * factor
                    aim = (manual if manual is not None else x if x is not None else 500) / 1000
                    if anchor is None or reset:
                        anchor = aim
                    elif abs(aim - anchor) > 0.008:
                        anchor += max(-0.002, min(0.002, (aim - anchor) * 0.12))
                    fit = design.get("fit", False) or (w < h and manual is None and x is None)
                    mode = out.get("framing", "smart")
                    if mode != "smart":
                        fit = mode in ("fit", "background")
                    for j, insert in enumerate(spec.get("inserts", [])):
                        if insert["start"] <= i < insert["end"]:
                            still = f"director{j}"
                    if still:
                        if still not in cache:
                            require(len(cache) < 5)
                            with Image.open("still." + still, formats=["PNG", "JPEG"]) as picture:
                                require(picture.width * picture.height <= 4000000)
                                cache[still] = resized(
                                    np.asarray(picture.convert("RGB")), w, h, True, 0.5, 1
                                )
                        frame = cache[still]
                    else:
                        frame = resized(img, w, h, fit, anchor, zoom)
                        if mode == "background":
                            plate = cv.resize(
                                cv.GaussianBlur(
                                    resized(img, 96, 96, False, anchor, 1), (19, 19), 5
                                ),
                                (w, h),
                            )
                            ratio = min(w / img.shape[1], h / img.shape[0])
                            nw, nh = round(img.shape[1] * ratio), round(img.shape[0] * ratio)
                            left, top = (w - nw) // 2, (h - nh) // 2
                            plate[top : top + nh, left : left + nw] = frame[
                                top : top + nh, left : left + nw
                            ]
                            frame = plate
                    if design:
                        camera.append(
                            [
                                i,
                                idx,
                                round(anchor * 1000),
                                round(zoom * 1000),
                                bool(still),
                                bool(fit),
                            ]
                        )
                    small = cv.resize(frame, (80, 45))
                    if old is not None and i in cuts:
                        change = float(cv.absdiff(small, old).mean())
                        jumps.append(
                            dict(
                                frame=i,
                                rgb_mae=change,
                                suggestion="Inspect pose change. Hold longer or cover with relevant detail."
                                if change > 12
                                else "Inspect clean cut.",
                            )
                        )
                    old = small
                    for a, b, text in caps:
                        if a <= (i + F(1, 2)) / fps < b:
                            frame = caption(frame, text)
                            break
                start = perf_counter()
                picture = av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="rgb24")
                picture = picture.reformat(format="yuv420p", dst_colorspace="ITU709")
                picture.pts = i
                picture.time_base = 1 / fps
                for packet in stream.encode(picture):
                    movie.mux(packet)
                encode_seconds += perf_counter() - start
                if i % 24 == 0:
                    Path("progress").write_text(str(i))
            start = perf_counter()
            for packet in stream.encode():
                movie.mux(packet)
            encode_seconds += perf_counter() - start
        finally:
            if src:
                src.close()
    stats.update(size=[w, h], jumps=jumps, camera=camera, encode_seconds=encode_seconds)


def inspect(spec):
    d = json.loads(Path("assembly.json").read_bytes())
    with wave.open("voice.wav") as w:
        require(w.getnframes() == d["samples"] and w.getframerate() == 48000)
        original = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    if spec["profile"] != "voice":
        rate = F(spec["rate"])
        marks = {0, spec["frames"] - 1, *[round(i * spec["frames"] / 12) for i in range(1, 12)]}
        for r in spec["cuts"][:12]:
            marks.update(
                x for x in range(r["start"] - 2, r["start"] + 3) if 0 <= x < spec["frames"]
            )
        frames = sorted(marks)
        w, h = (160, 284) if d["size"][1] > d["size"][0] else (224, 126)
        sheet = Image.new("RGB", (w * 5, (len(frames) + 4) // 5 * (h + 18)), "#142332")
        draw = ImageDraw.Draw(sheet)
        black = []
        held = []
        prev = None
        with av.open("edit.mp4") as c:
            s = stream_at(c, None, "video")
            require([s.width, s.height] == d["size"])
            for i, f in enumerate(c.decode(s)):
                require(f.pts * exact(f.time_base) == i / rate)
                rgb = f.to_ndarray(format="rgb24")
                if rgb.max() < 9:
                    black.append(i)
                if prev is not None and np.array_equal(rgb, prev):
                    held.append(i)
                prev = rgb
                if i in marks:
                    k = frames.index(i)
                    xx, yy = k % 5 * w, k // 5 * (h + 18)
                    sheet.paste(Image.fromarray(cv.resize(rgb, (w, h))), (xx, yy))
                    draw.text((xx + 4, yy + h + 1), str(i), fill="white")
            require(i + 1 == spec["frames"])
        sheet.save("sheet.jpg", quality=90)
        with av.open("edit.mp4") as c:
            stream = stream_at(c, None, "audio")
            require(stream.codec_context.sample_rate == 48000 and stream.start_time == 0)
            pcm = []
            count = 0
            for f in c.decode(stream):
                require(f.pts * exact(f.time_base) == F(count, 48000))
                pcm.append(f.to_ndarray().reshape(-1))
                count += f.samples
                require(count <= len(original) + 1024)
            decoded = np.concatenate(pcm)
            require(0 <= len(decoded) - len(original) <= 1024)
            energy = float(np.linalg.norm(original.astype("float32")))
            norm = float(np.linalg.norm(decoded[: len(original)]))
            corr = (
                float(np.dot(original.astype("float32"), decoded[: len(original)]))
                / (energy * norm)
                if energy and norm
                else None
            )
            require(energy == 0 or corr is not None and corr > 0.88)
        d.update(
            frames=i + 1,
            seconds=float((i + 1) / rate),
            decoded_samples=len(decoded),
            correlation=corr,
            black=black,
            holds=held,
        )
    Path("quality.json").write_text(json.dumps(d, allow_nan=False))


if __name__ == "__main__":
    job = json.loads(Path("job.json").read_bytes())
    if sys.argv[1] == "check":
        inspect(job)
    else:
        fd = int(sys.argv[1])
        before = perf_counter()
        report = audio(fd, job)
        report["audio_seconds"] = perf_counter() - before
        if job["profile"] != "voice":
            pictures(fd, job, report)
        report["wall_seconds"] = perf_counter() - before
        Path("assembly.json").write_text(json.dumps(report))
