"""Fixed stage paths only. Decode one frame at a time and inspect native signal."""

import json
from fractions import Fraction as F
from pathlib import Path
from time import perf_counter as now

import av
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw

from personalstudio.editorial.render import caption

from . import cube
from .analysis import profile, propose
from .engine import deflicker, render
from .models import Review
from .scopes import INK, compare, picture, plot_curves, title
from .signal import decode, encode, interpret, lab, luma, tags, transfer


def save(name, data):
    Path(name).write_text(json.dumps(data, allow_nan=False))


def media():
    return av.open(
        "source", options={"format_whitelist": "mov,matroska,webm", "protocol_whitelist": "file"}
    )


def evidence(x, y, r, masks, graphic):
    compare(x, y)
    plot_curves(r.grade.curves)
    a = profile(x, r.patch)
    b = profile(y, r.patch)
    rows = {}
    if graphic is not None:
        masks["graphics"] = graphic
    for k, alpha in masks.items():
        Image.fromarray(np.rint(alpha * 255).astype("uint8")).save(f"mask-{k}.png")
        inside = alpha > 0.5
        if inside.any():
            u, v = x[inside], y[inside]
            de = np.linalg.norm(lab(u[::8]) - lab(v[::8]), axis=-1)
            rows[k] = dict(
                samples=len(u),
                mean_delta_e76=float(de.mean()),
                p95_delta_e76=float(np.percentile(de, 95)),
                max_signal=float(np.max(abs(u - v))),
                before=u.mean(0, dtype=float).tolist(),
                after=v.mean(0, dtype=float).tolist(),
            )
    return dict(before=a, after=b, proposal=propose(a, r.intent), selections=rows)


def matte(key):
    with Image.open(key + ".png", formats=["PNG"]) as im:
        if im.width * im.height > 2073600 or im.mode not in ("L", "RGBA"):
            raise ValueError("Use grayscale or straight alpha")
        return np.array(im.getchannel("A") if im.mode == "RGBA" else im, np.float32) / 255


def still(r):
    with Image.open("source", formats=["PNG", "JPEG"]) as im:
        if (
            im.mode not in ("RGB", "RGBA")
            or im.width * im.height > 8294400
            or im.getexif().get(274, 1) != 1
            or im.info.get("icc_profile")
            or getattr(im, "n_frames", 1) != 1
        ):
            raise ValueError("Prepare an oriented unprofiled sRGB still")
        info = interpret(
            dict(
                format="rgba",
                matrix="rgb",
                bits=8,
                chroma="444",
                alpha="straight",
                primaries="bt709" if "srgb" in im.info else None,
                transfer="srgb" if "srgb" in im.info else None,
                range="full",
            ),
            r.source,
        )
        x = np.asarray(im.convert("RGBA"), np.float32) / 255
    rgb = x[..., :3].copy()
    if info["transfer"] == "srgb":
        rgb = transfer(transfer(rgb, space="srgb"), False)
    return rgb, x[..., 3], info


def load_meta(r):
    with Path("source").open("rb") as f:
        magic = f.read(8)
    if magic.startswith((b"\x89PNG", b"\xff\xd8")):
        x, a, info = still(r)
        return info, 1, F(1), x.shape[1], x.shape[0], False
    with media() as c:
        if len(c.streams.video) != 1 or len(c.streams.audio) > 1:
            raise ValueError("Select one main track")
        v = c.streams.video[0]
        fps = F(v.average_rate)
        if not (
            0 < fps <= 60
            and 0 < v.frames <= 5400
            and v.frames / fps <= 180
            and v.width * v.height <= 2073600
            and v.width % 2 == v.height % 2 == 0
            and (v.sample_aspect_ratio or 1) == 1
        ):
            raise ValueError("Unsupported layout or duration")
        return interpret(tags(v), r.source), v.frames, fps, v.width, v.height, bool(c.streams.audio)


def frames(first, last, fps, info, request):
    if info["tags"]["format"] == "rgba":
        x, alpha, _ = still(request)
        yield 0, x, 0, alpha
        return
    with media() as c:
        s = c.streams.video[0]
        s.thread_count = 2
        seen = 0
        for i, f in enumerate(c.decode(s)):
            if i >= last:
                break
            if f.pts is None or f.pts * f.time_base != i / fps:
                raise ValueError("Expected exact CFR timestamps starting at zero")
            if i < first:
                continue
            x, off = decode(f, info)
            seen += 1
            yield i, x, off, None
        if seen != last - first:
            raise ValueError("Incomplete decode")


def thumbnail(x):
    return cv.resize(x, (96, 54), interpolation=cv.INTER_AREA)


def main():
    doc = json.loads(Path("stage.json").read_bytes())
    r = Review.model_validate(doc["request"])
    g = r.grade
    info, n, fps, w, h, has_audio = load_meta(r)
    a, b = (r.interval.start, r.interval.end) if r.interval else (0, n)
    if b > n or not a <= r.still < b or any(s.end > n for s in g.shots):
        raise ValueError("Interval outside source")
    image = info["tags"]["format"] == "rgba"
    if image and (r.interval or g.shots or g.exposure):
        raise ValueError("No temporal controls on stills")
    preview = doc["preview"] and not image
    table = cube.parse(Path("look.cube").read_bytes()) if g.lut else None
    caps = [(F(t), F(u), text) for t, u, text, _ in doc["captions"]]
    times = {}
    adapt = np.zeros(n)
    t = now()
    if any(s.steady for s in g.shots):
        levels = [float(luma(thumbnail(x)).mean()) for _, x, _, _ in frames(0, n, fps, info, r)]
        for s in g.shots:
            if s.steady:
                stops = deflicker(levels[s.start : s.end], [p - s.start for p in s.protected])
                adapt[s.start : s.end] = stops
    times["temporal"] = now() - t
    ratio = min(1, 360 / min(w, h)) if r.quality == "draft" and not image else 1
    ow, oh = (max(2, round(v * ratio / 2) * 2) for v in (w, h)) if not image else (w, h)
    if ow * oh > 2073600 and not image:
        raise ValueError("Unsupported output")
    if preview:
        mux = av.open("picture.mp4", "w")
        stream = mux.add_stream("libx264", rate=fps)
        stream.width, stream.height = ow, oh
        stream.pix_fmt = "yuv420p"
        stream.options = dict(
            crf={"draft": "20", "balanced": "16", "high": "13"}[r.quality],
            preset="veryfast",
            threads="2",
            bf="0",
            colorspace="bt709",
            color_primaries="bt709",
            color_trc="bt709",
            color_range="tv",
        )
    selected = {}
    sheet = Image.new("RGB", (1248, 528), INK)
    tile = Image.new("RGB", (840, 468), INK)
    picks = set(np.linspace(a, b - 1, 4, dtype=int).tolist() + [r.still])
    shots = doc["cuts"] or [0]
    picks.update(s for s in shots if a <= s < b)
    picks.update(s.start for s in g.shots if a <= s.start < b)
    timeline = []
    lost = []
    covered = 0
    still_result = None
    active = None
    hold = None
    saved = 0
    start = now()
    for i, x, outside, alpha in frames(a, b, fps, info, r):
        if i % 12 == 0:
            Path("progress").write_text(str(i))
        if ratio < 1:
            x = cv.resize(x, (ow, oh), interpolation=cv.INTER_AREA)
        if not preview and i not in picks:
            timeline.append([i, float(luma(thumbnail(x)).mean()), None, outside])
            continue
        words = next((s for t, u, s in caps if t <= (i + F(1, 2)) / fps < u), None)
        if words != active:
            active = words
            if words:
                base = np.zeros((h, w, 3), "u1")
                coverage = (caption(base, words).max(axis=2) > 0).astype(np.float32)
                hold = cv.resize(cv.dilate(coverage, np.ones((5, 5), "u1")), (ow, oh))
            else:
                hold = None
        if hold is not None:
            covered += 1

        def mask(key):
            z = matte(key)
            if z.shape != (h, w):
                raise ValueError("Unregistered mask size")
            return cv.resize(z, (ow, oh), interpolation=cv.INTER_AREA) if ratio < 1 else z

        y, masks, missing, cost = render(x, g, i, table, mask, hold, adapt[i])
        for k, v in cost.items():
            times[k] = times.get(k, 0) + v
        if missing:
            lost.append(i)
        if alpha is not None:
            rgba = picture(y).convert("RGBA")
            rgba.putalpha(Image.fromarray(np.rint(alpha * 255).astype("uint8")))
            rgba.save("graded.png")
        t = now()
        timeline.append(
            [i, float(luma(thumbnail(x)).mean()), float(luma(thumbnail(y)).mean()), outside]
        )
        if i in picks and len(selected) < 128:
            selected[i] = profile(thumbnail(x))
        if i == r.still:
            still_result = evidence(x, y, r, masks, hold)
            np.save("target.npy", y, allow_pickle=False)
        if i in set(np.linspace(a, b - 1, 4, dtype=int)) and saved < 4:
            for j, z in enumerate([x, y]):
                pic = picture(z)
                pic.thumbnail((304, 219))
                sheet.paste(pic, (saved * 312 + 4 + (304 - pic.width) // 2, j * 254 + 32))
                title(
                    ImageDraw.Draw(sheet),
                    saved * 312 + 10,
                    j * 254 + 6,
                    f"{i:04d}    /    " + ("Source" if not j else "Treatment"),
                    14,
                )
            saved += 1
        if masks and i in set(np.linspace(a, b - 1, 3, dtype=int)) and len(masks):
            idx = list(np.linspace(a, b - 1, 3, dtype=int)).index(i)
            for j, z in enumerate(
                [picture(x), Image.fromarray(np.uint8(masks[0] * 255)).convert("RGB"), picture(y)]
            ):
                z.thumbnail((278, 154))
                tile.paste(z, (j * 280, idx * 156))
        times["analysis_scopes"] = times.get("analysis_scopes", 0) + now() - t
        if preview:
            t = now()
            f = encode(y)
            f.pts = i - a
            f.time_base = 1 / fps
            for pkt in stream.encode(f):
                mux.mux(pkt)
            times["encode"] = times.get("encode", 0) + now() - t
    if preview:
        t = now()
        for pkt in stream.encode():
            mux.mux(pkt)
        mux.close()
        times["encode"] += now() - t
    if still_result is None:
        raise ValueError("Missing selected frame")
    sheet.save("sheet.png")
    if g.regions:
        tile.save("windows.png")
    times["pipeline"] = now() - start
    save(
        "report.json",
        dict(
            input=info,
            source_size=[w, h],
            size=[ow, oh],
            precision="float32 RGB 709",
            output="sRGB straight PNG" if image else "limited 709 yuv420p 8-bit",
            fps=str(fps),
            frames=b - a,
            first=a,
            still=r.still,
            available=n,
            audio=has_audio,
            copy_audio=has_audio and preview and a == 0 and b == n,
            video=preview,
            times=times,
            motion=timeline,
            adapt=adapt.tolist(),
            lost=lost,
            caption_frames=covered,
            shots=shots,
            profiles=selected,
            **still_result,
        ),
    )


if __name__ == "__main__":
    main()
