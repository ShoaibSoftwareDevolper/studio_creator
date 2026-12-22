"""Straight RGBA8 at the PNG boundary, premultiplied linear float32 for transforms."""

import io
import math
import warnings

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps, PngImagePlugin

from .drawing import draw, shape_mask
from .materials import material


def configure_worker():
    Image.MAX_IMAGE_PIXELS = 24_000_000
    PngImagePlugin.MAX_TEXT_MEMORY = 1_048_576
    warnings.simplefilter("error", Image.DecompressionBombWarning)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)


def check(ok):
    if not ok:
        raise ValueError("unsupported image or geometry")


def load_image(file):
    if hasattr(file, "seek"):
        file.seek(0)
    with Image.open(file, formats=["JPEG", "WEBP", "PNG"]) as im:
        im.verify()
    if hasattr(file, "seek"):
        file.seek(0)
    with Image.open(file, formats=["JPEG", "WEBP", "PNG"]) as raw:
        check(
            raw.width * raw.height <= 24_000_000
            and max(raw.size) <= 10000
            and getattr(raw, "n_frames", 1) == 1
        )
        check(
            raw.mode in ("RGB", "RGBA", "P", "L", "LA")
            and sum(len(x) for x in raw.info.values() if isinstance(x, (str, bytes))) <= 1_048_576
        )
        orientation = raw.getexif().get(274, 1)
        check(type(orientation) is int and 1 <= orientation <= 8)
        icc = raw.info.get("icc_profile")
        im = ImageOps.exif_transpose(raw).convert("RGBA")
        if icc:
            source = ImageCms.ImageCmsProfile(io.BytesIO(icc))
            im = ImageCms.profileToProfile(
                im, source, ImageCms.createProfile("sRGB"), outputMode="RGBA"
            )
        return im, dict(
            format=raw.format,
            source_size=list(raw.size),
            oriented=list(im.size),
            color="ICC to sRGB"
            if icc
            else "declared sRGB"
            if "srgb" in raw.info
            else "untagged assumed sRGB",
        )


def linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def premultiply(a):
    out = a.astype(np.float32) / 255
    for i in range(0, len(out), 128):
        block = out[i : i + 128]
        block[:, :, :3] = linear(block[:, :, :3]) * block[:, :, 3:]
    return out


def straight(a):
    out = np.empty(a.shape, np.uint8)
    for i in range(0, len(a), 128):
        block = a[i : i + 128]
        alpha = np.clip(block[:, :, 3:], 0, 1)
        rgb = np.clip(block[:, :, :3] / np.maximum(alpha, 1e-7), 0, 1)
        rgb = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - 0.055)
        out[i : i + 128, :, :3] = np.rint(np.where(alpha >= 0.5 / 255, rgb, 0) * 255)
        out[i : i + 128, :, 3:] = np.rint(alpha * 255)
    return out


def over(dst, src):
    for i in range(0, len(dst), 128):
        a = src[i : i + 128]
        b = dst[i : i + 128]
        b *= 1 - a[:, :, 3:]
        b += a


def save(file, a, size):
    if a.shape[:2] != (size[1], size[0]):
        a = cv2.resize(a, size, interpolation=cv2.INTER_AREA)
    im = Image.fromarray(straight(a))
    info = PngImagePlugin.PngInfo()
    info.add(b"sRGB", bytes([0]))
    im.save(file, compress_level=5, pnginfo=info)
    bbox = im.getchannel("A").getbbox()
    check(bbox)
    return list(bbox)


def photograph(im, crop, w, h, fit):
    x, y, cw, ch = crop
    left, top = round(x * im.width), round(y * im.height)
    right, bottom = round((x + cw) * im.width), round((y + ch) * im.height)
    check(right > left and bottom > top)
    if fit == "cover":
        cutw = min(right - left, round((bottom - top) * w / h))
        cuth = min(bottom - top, round((right - left) * h / w))
        left += (right - left - cutw) // 2
        top += (bottom - top - cuth) // 2
        right, bottom = left + cutw, top + cuth
    cw, ch = right - left, bottom - top
    check(min(cw, ch) > 0)
    scale = min(w / cw, h / ch)
    dims = (
        (max(1, min(w, round(cw * scale))), max(1, min(h, round(ch * scale))))
        if fit == "contain"
        else (w, h)
    )
    data = premultiply(np.asarray(im.crop((left, top, right, bottom))))
    target = cv2.resize(data, dims, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    if dims != (w, h):
        padded = np.zeros((h, w, 4), np.float32)
        x, y = (w - dims[0]) // 2, (h - dims[1]) // 2
        padded[y : y + dims[1], x : x + dims[0]] = target
        target = padded
    return target, dict(
        crop=[left, top, right, bottom], useful=[cw, ch], upscaled=dims[0] > cw or dims[1] > ch
    )


def soften(a, sigma):
    if not sigma:
        return a
    h, w = a.shape[:2]
    factor = max(1, math.ceil(sigma / 6))
    small = (
        cv2.resize(a, (max(1, w // factor), max(1, h // factor)), interpolation=cv2.INTER_AREA)
        if factor > 1
        else a
    )
    blurred = cv2.GaussianBlur(small, (0, 0), sigma / factor, borderType=cv2.BORDER_CONSTANT)
    return cv2.resize(blurred, (w, h)) if factor > 1 else blurred


def place(tile, layer, W, H):
    h, w = tile.shape[:2]
    x, y = layer.box[0] * W, layer.box[1] * H
    if layer.quad:
        corners = np.float32(layer.quad) * np.float32([W - 1, H - 1])
        matrix = cv2.getPerspectiveTransform(
            np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]), corners
        )
        return cv2.warpPerspective(tile, matrix, (W, H))
    if w == W and h == H and not layer.rotation:
        return tile
    mat = cv2.getRotationMatrix2D((w / 2, h / 2), layer.rotation, 1)
    mat[:, 2] += [x, y]
    corners = np.float32([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]]) @ mat.T
    check(layer.allow_clip or (corners.min() >= -1 and (corners <= [W + 1, H + 1]).all()))
    return cv2.warpAffine(tile, mat, (W, H))


def shadow(a, layer, s):
    h, w = a.shape[:2]
    mask = a[:, :, 3]
    if layer.shadow == "contact":
        x, y, bw, bh = cv2.boundingRect((mask > 0.02).astype(np.uint8))
        mask = np.zeros((h, w), np.float32)
        cv2.ellipse(
            mask,
            (x + bw // 2, y + bh),
            (max(1, round(bw * 0.47)), max(1, round(bh * 0.035))),
            0,
            0,
            360,
            1,
            -1,
        )
    if layer.shadow != "ambient":
        mask = cv2.warpAffine(
            mask, np.float32([[1, 0, layer.offset[0] * s], [0, 1, layer.offset[1] * s]]), (w, h)
        )
    result = np.zeros_like(a)
    result[:, :, 3] = soften(mask, layer.softness * s) * layer.shadow_opacity
    return result


def compose(recipe, sources, directory):
    s = recipe.supersample
    size = (recipe.width, recipe.height)
    W, H = recipe.width * s, recipe.height * s
    canvas = np.zeros((H, W, 4), np.float32)
    manifest = []

    def blend(a, layer, n, role, source):
        record = dict(
            layer=layer.name,
            role=role,
            placement=layer.box,
            quad=layer.quad,
            rotation=layer.rotation,
            motion=layer.motion,
            source=source,
        )
        if recipe.export_layers:
            name = f"part-{n:02}-{role}.png"
            box = save(directory / name, a, size)
            record.update(
                file=name,
                bounds=box,
                anchor=[(box[0] + box[2]) / 2, (box[1] + box[3]) / 2],
                dimensions=size,
                alpha="straight",
            )
        manifest.append(record)
        over(canvas, a)

    for n, layer in enumerate(recipe.layers):
        rng = np.random.default_rng(np.random.SeedSequence([recipe.seed, n]))
        w, h = round(W * layer.box[2]), round(H * layer.box[3])
        source = {}
        if layer.parent:
            im, source = load_image(sources[layer.parent.catalog_id])
            tile, evidence = photograph(im, layer.crop, w, h, layer.fit)
            source.update(evidence)
            del im
        else:
            if layer.op in ("paper", "atmosphere", "metal", "spot"):
                pixels = material(layer, w, h, rng, recipe.focal, recipe.negative_space)
            else:
                pixels = draw(layer, w, h)
            tile = premultiply(pixels)
            del pixels
        if layer.gain != 1 or layer.contrast != 1:
            for i in range(0, h, 128):
                z = tile[i : i + 128]
                z[:, :, :3] = np.clip(
                    (z[:, :, :3] * layer.contrast + 0.18 * z[:, :, 3:] * (1 - layer.contrast))
                    * layer.gain,
                    0,
                    z[:, :, 3:],
                )
        if layer.matte:
            im, _ = load_image(sources[layer.matte.catalog_id])
            mask = (
                im.getchannel("A") if im.getchannel("A").getextrema()[0] < 255 else im.convert("L")
            )
            im.putalpha(mask)
            fitted, source["matte"] = photograph(im, layer.crop, w, h, layer.fit)
            tile *= fitted[:, :, 3:]
            del im, mask, fitted
        if layer.mask != "none":
            tile *= shape_mask(w, h, layer.mask, rng)[:, :, None].astype(np.float32) / 255
        tile *= layer.opacity
        a = place(tile, layer, W, H)
        del tile
        if layer.op == "glass":
            backdrop = soften(canvas, max(1, layer.blur * s))
            backdrop *= np.minimum(1, a[:, :, 3:] * 4)
            over(backdrop, a)
            a = backdrop
            del backdrop
        elif layer.blur:
            a = soften(a, layer.blur * s)
        if layer.shadow != "none":
            shade = shadow(a, layer, s)
            blend(shade, layer, n, "shadow", {})
            del shade
        blend(a, layer, n, layer.role, source)
        del a
    save(directory / "original.png", canvas, size)
    return manifest


def validate(path, preview=False):
    im, meta = load_image(path)
    w, h = im.size
    check(w <= 4096 and h <= 4096 and w * h <= 8847360)
    alpha = im.getchannel("A")
    hist = alpha.histogram()
    check(hist[0] < w * h)
    small = im.resize((128, 128))
    values = np.asarray(small)
    variation = float(np.max(values.reshape(-1, 4).std(axis=0)))
    check(variation >= 0.5)
    if preview:
        im.thumbnail((960, 720), Image.Resampling.LANCZOS)
        im.save(path.parent / "preview.png")
    return dict(
        **meta,
        alpha="straight",
        bbox=list(alpha.getbbox()),
        alpha_touches_canvas=bool(
            hist[-1] != w * h
            and any(
                edge == value for edge, value in zip(alpha.getbbox(), (0, 0, w, h), strict=True)
            )
        ),
        transparent=hist[-1] != w * h,
        clear_fraction=hist[0] / (w * h),
        mixed_fraction=sum(hist[1:-1]) / (w * h),
        variation=variation,
    )
