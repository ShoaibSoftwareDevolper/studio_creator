"""One supervised, sequential batch of inherited file descriptors. No path inputs."""

import json
import math
import os
import time
import warnings
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont, ImageOps, PngImagePlugin

from .models import safe

cv2.setNumThreads(1)
MAX_PIXELS = 24_000_000
MAX_METADATA = 1_048_576
EDGE = 320
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
PngImagePlugin.MAX_TEXT_CHUNK = 262144
PngImagePlugin.MAX_TEXT_MEMORY = MAX_METADATA
warnings.simplefilter("error", Image.DecompressionBombWarning)


def require(condition):
    if not condition:
        raise ValueError("invalid input")


def dimensions(w, h):
    if not (0 < w <= 10000 and 0 < h <= 10000 and w * h <= MAX_PIXELS):
        raise OverflowError


def result(category, fmt, meta, tags=(), limits=()):
    return dict(
        category=category,
        format=fmt,
        metadata=meta,
        measured=list(tags),
        validation="qualified",
        limitations=list(limits),
    )


def aspect(w, h):
    return "landscape" if w > h else "portrait" if h > w else "square"


def thumb(im, out):
    im.thumbnail((EDGE, EDGE), Image.Resampling.LANCZOS)
    # Construct from raw samples to avoid copying EXIF, ICC or text chunks.
    marker = PngImagePlugin.PngInfo()
    marker.add_text("Purpose", "PersonalStudio thumbnail v2")
    Image.frombytes(im.mode, im.size, im.tobytes()).save(out, format="PNG", pnginfo=marker)


def visual(im):
    small = im.resize((128, 128), Image.Resampling.LANCZOS)
    neutral = Image.new("RGB", small.size, "#808080")
    neutral.paste(small, mask=small.getchannel("A"))
    rgb = np.asarray(neutral)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dct = cv2.dct(cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))[
        :8, :8
    ].ravel()[1:]
    hist = np.histogramdd(rgb.reshape(-1, 3), bins=4, range=((0, 256),) * 3)[0].ravel().astype(int)
    palette = sorted(neutral.quantize(5).convert("RGB").getcolors(), reverse=True)
    return dict(
        phash=f"{int.from_bytes(np.packbits(dct > np.median(dct)).tobytes()):016x}",
        histogram=hist.tolist(),
        palette=["#{:02x}{:02x}{:02x}".format(*c) for _, c in palette],
        brightness=float(gray.mean()),
        percentiles=np.percentile(gray, [10, 50, 90]).tolist(),
        contrast=float(gray.std()),
        saturation=float(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1].mean()),
        edge_density=float((cv2.Canny(gray, 60, 140) > 0).mean()),
    )


def raster(f, out, fmt):
    with Image.open(f, formats=[fmt]) as im:
        dimensions(*im.size)
        if (
            sum(len(v) if isinstance(v, (bytes, str)) else 64 for v in im.info.values())
            > MAX_METADATA
        ):
            raise OverflowError
        frames = getattr(im, "n_frames", 1)
        if frames != 1:
            return dict(
                category="image",
                format=fmt,
                validation="limited",
                metadata=dict(frames=frames),
                limitations=["animated image excluded"],
            )
        im.verify()
    f.seek(0)
    with Image.open(f, formats=[fmt]) as raw:
        orientation = raw.getexif().get(274, 1)
        require(type(orientation) is int and 1 <= orientation <= 8)
        has_alpha = "A" in raw.getbands()
        im = ImageOps.exif_transpose(raw).convert("RGBA")
        w, h = im.size
        alpha = im.getchannel("A").histogram()
        transparent = alpha[-1] != w * h
        stats = visual(im)
        tags = [aspect(w, h), "dark-palette" if stats["brightness"] < 90 else "mid-or-light"]
        if transparent:
            tags.append("transparent")
        if max(w, h) >= 1920:
            tags.append("high-resolution")
        meta = dict(
            original=list(raw.size),
            width=w,
            height=h,
            ratio=str(Fraction(w, h)),
            mode=raw.mode,
            alpha_channel=has_alpha,
            transparent=transparent,
            nonopaque_fraction=1 - alpha[-1] / (w * h),
            fully_clear_fraction=alpha[0] / (w * h),
            icc=bool(raw.info.get("icc_profile")),
            orientation=orientation,
            frames=frames,
            visual=stats,
            decoded=True,
            decoded_bits=8,
        )
        thumb(im, out)
        return result(
            "image", fmt, meta, tags, ["display statistics on neutral gray", "uncalibrated color"]
        )


def font(f, fmt):
    with TTFont(f, lazy=True) as face:
        require(all(k in face for k in ("name", "head", "cmap", "maxp", "OS/2")))
        require("glyf" in face or "CFF " in face or "CFF2" in face)
        if (
            sum(face.reader.tables[k].length for k in ("name", "cmap", "OS/2", "fvar") if k in face)
            > MAX_METADATA
        ):
            raise OverflowError
        names = face["name"]

        def name(i):
            return safe(names.getDebugName(i) or "") or None

        style = face["OS/2"]
        weight, width = style.usWeightClass, style.usWidthClass
        tags = []
        if 1 <= width <= 4:
            tags.append("condensed")
        if 700 <= weight <= 1000:
            tags.append("bold")
        elif weight == 400 and not style.fsSelection & 1:
            tags.append("regular")
        if style.fsSelection & 1:
            tags.append("italic")
        if "post" in face and face["post"].isFixedPitch:
            tags.append("monospace")
        if style.panose.bFamilyType == 2:
            serif = style.panose.bSerifStyle
            if 2 <= serif <= 10:
                tags.append("serif")
            elif 11 <= serif <= 15:
                tags.append("sans-serif")
        ranges = []
        for cp, glyph in sorted((face.getBestCmap() or {}).items()):
            if glyph == ".notdef" or not 0 <= cp <= 0x10FFFF:
                continue
            if ranges and cp == ranges[-1][1] + 1:
                ranges[-1][1] = cp
            else:
                ranges.append([cp, cp])
        require(ranges)
        if len(ranges) > 4096:
            raise OverflowError
        axes = (
            {a.axisTag: [a.minValue, a.defaultValue, a.maxValue] for a in face["fvar"].axes}
            if "fvar" in face
            else {}
        )
        require(len(axes) <= 32 and name(1))
        return result(
            "font",
            fmt,
            dict(
                family=name(16) or name(1),
                subfamily=name(17) or name(2),
                full=name(4),
                postscript=name(6),
                license=name(13),
                license_link=name(14),
                embedding_flags=style.fsType,
                weight=weight,
                width_class=width,
                axes=axes,
                cmap=ranges,
                gsub="GSUB" in face,
                gpos="GPOS" in face,
            ),
            tags,
            ["coverage only, shaping unverified", "license requires review"],
        )


def media(fd, probe, out):
    streams = probe["streams"]
    fmt = probe["format"]
    require(0 < len(streams) <= 32)
    video = next(
        (
            s
            for s in streams
            if s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic")
        ),
        None,
    )
    audio = next((s for s in streams if s["codec_type"] == "audio"), None)
    seconds = float(fmt["duration"])
    require(math.isfinite(seconds) and seconds > 0 and (audio or video))
    meta = dict(
        seconds=seconds,
        stream_ids=[s["index"] for s in streams],
        audio=bool(audio),
        source_timing="UNINDEXED",
        probe=probe["program_version"]["version"][:64],
    )
    if audio:
        meta.update(
            sample_rate=int(audio["sample_rate"]),
            channels=audio["channels"],
            audio_codec=audio["codec_name"],
            bitrate=int(audio.get("bit_rate", fmt.get("bit_rate", 0))) or None,
            supplied={
                k.lower(): safe(v)
                for source in (fmt, audio)
                for k, v in source.get("tags", {}).items()
                if k.lower() in ("title", "artist", "album", "genre", "bpm", "mood", "tbpm")
            },
        )
        require(meta["channels"] > 0 and meta["sample_rate"] > 0)
    if not video:
        return result(
            "audio", fmt["format_name"], meta, limits=["metadata only, listening unverified"]
        )
    from personalstudio.intelligence.worker import container, oriented, stream_at

    dimensions(video["width"], video["height"])
    rotation = int(
        next(
            (s["rotation"] for s in video.get("side_data_list", []) if "rotation" in s),
            video.get("tags", {}).get("rotate", 0),
        )
    )
    require(rotation % 90 == 0)
    with container(fd) as c:
        stream = stream_at(c, video["index"], "video")
        for i, packet in enumerate(c.demux(stream)):
            if i >= 64:
                break
            frames = packet.decode()
            if not frames:
                continue
            frame = frames[0]
            dimensions(frame.width, frame.height)
            require(frame.pts is not None and frame.time_base)
            sar = stream.sample_aspect_ratio or Fraction(1)
            require(sar > 0)
            ratio = Fraction(frame.width, frame.height) * sar
            w, h = frame.width, frame.height
            if rotation % 180:
                ratio = 1 / ratio
                w, h = h, w
            meta.update(
                width=w,
                height=h,
                ratio=str(ratio),
                codec=video["codec_name"],
                fps=video.get("avg_frame_rate"),
                rotation=rotation,
                color={k: v for k, v in video.items() if k.startswith("color_")},
                preview_pts=frame.pts,
                time_base=str(frame.time_base),
                timestamp=str(frame.pts * frame.time_base),
            )
            thumb(Image.fromarray(oriented(frame, EDGE, rotation, sar)), out)
            return result(
                "video",
                fmt["format_name"],
                meta,
                [aspect(ratio, 1)],
                ["first decoded frame only", "analysis timing analysis required"],
            )
    raise ValueError


def cube(f):
    size = None
    count = 0
    for line in f:
        require(len(line) < 512)
        parts = line.decode("ascii").partition("#")[0].split()
        if not parts:
            continue
        if parts[0] == "LUT_3D_SIZE":
            require(size is None and len(parts) == 2)
            size = int(parts[1])
            require(2 <= size <= 33)
        else:
            require(size and len(parts) == 3 and all(math.isfinite(float(v)) for v in parts))
            count += 1
    require(size and count == size**3)
    return result(
        "resource", "CUBE", {"edge": size}, limits=["simple 3D table only, application unavailable"]
    )


def extract(item, i):
    fd, kind, fmt, probe = item
    size = os.fstat(fd).st_size
    out = Path(f"{i}.png")
    if kind == "resource" and fmt != "CUBE":
        return dict(
            category=kind,
            format=fmt,
            validation="unsupported",
            limitations=["discovery only, no qualified parser"],
        )
    try:
        with os.fdopen(os.dup(fd), "rb") as f:
            f.seek(0)
            if kind == "media":
                return media(fd, probe, out)
            if size > {"resource": 2, "font": 16, "image": 32}[kind] * 1024**2:
                raise OverflowError
            if kind == "font":
                return font(f, fmt)
            if kind == "image":
                return raster(f, out, fmt)
            return cube(f)
    except Exception as e:
        limited = isinstance(
            e, (OverflowError, Image.DecompressionBombError, Image.DecompressionBombWarning)
        )
        return dict(
            category=kind if kind != "media" else "resource",
            format=fmt,
            validation="limited" if limited else "invalid",
            limitations=["ASSET_LIMIT_EXCEEDED" if limited else "ASSET_DECODE_FAILED"],
        )


def sheet(rows):
    cols = min(3, len(rows))
    page = Image.new("RGB", (cols * 352, ((len(rows) + cols - 1) // cols) * 278), "#17212a")
    draw = ImageDraw.Draw(page)
    for i, label in enumerate(rows):
        x, y = i % cols * 352 + 16, i // cols * 278 + 14
        with Image.open(f"{i}.png", formats=["PNG"]) as im:
            require(max(im.size) <= EDGE)
            im = im.convert("RGBA")
            im.thumbnail((320, 204))
            box = (x + (320 - im.width) // 2, y + (204 - im.height) // 2)
            for a in range(0, im.width, 12):
                for b in range(0, im.height, 12):
                    draw.rectangle(
                        (
                            box[0] + a,
                            box[1] + b,
                            box[0] + min(a + 11, im.width - 1),
                            box[1] + min(b + 11, im.height - 1),
                        ),
                        fill=("#c2c7ca" if (a + b) % 24 else "#eceeef"),
                    )
            page.paste(im, box, im)
        draw.text((x, y + 215), label, fill="#eef5f8", font=ImageFont.load_default(size=16))
    page.save("sheet.png")


if __name__ == "__main__":
    req = json.loads(Path("input.json").read_bytes())
    if "sheet" in req:
        sheet(req["sheet"])
    else:
        results = []
        for i, item in enumerate(req["items"]):
            start = time.monotonic()
            obj = extract(item, i)
            results.append([obj, time.monotonic() - start])
        Path("result.json").write_text(json.dumps(results, allow_nan=False))
