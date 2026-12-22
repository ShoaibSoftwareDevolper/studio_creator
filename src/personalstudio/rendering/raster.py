"""CPU raster for the image, solid, group and rectangular clip subset."""

from pathlib import Path

import numpy as np
import skia
from PIL import Image

from personalstudio.creation.raster import configure_worker, load_image, premultiply, straight

from .compiler import Display, check


def texture(im, linear):
    a = np.asarray(im.convert("RGBA"))
    if linear:
        data = premultiply(a).astype(np.float16)
    else:
        data = a.copy()
        for i in range(0, len(data), 64):
            b = data[i : i + 64]
            b[:, :, :3] = ((b[:, :, :3].astype(np.uint16) * b[:, :, 3:] + 127) // 255).astype(
                np.uint8
            )
    return skia.Image.fromarray(
        data,
        colorType=skia.kRGBA_F16_ColorType if linear else skia.kRGBA_8888_ColorType,
        alphaType=skia.kPremul_AlphaType,
    )


def draw(p, row, images, under=None, *, raw=False, band=None):
    w, h = p.resolution.width, p.resolution.height
    offset, h = band or (0, h)
    ct = skia.kRGBA_F16_ColorType if p.linear else skia.kRGBA_8888_ColorType
    surface = skia.Surface.MakeRaster(skia.ImageInfo.Make(w, h, ct, skia.kPremul_AlphaType))
    canvas = surface.getCanvas()
    canvas.clear(skia.ColorBLACK if p.mode == "movie" else skia.ColorTRANSPARENT)
    sampling = skia.SamplingOptions(skia.FilterMode.kLinear)
    if under is not None:
        canvas.drawImageRect(under, skia.Rect.MakeWH(w, h), sampling)
    canvas.translate(0, -offset)
    canvas.scale(w / p.canvas.width, p.resolution.height / p.canvas.height)

    from .effects import composite, isolate

    def render(parent, canvas):
        for i, (layer, s) in enumerate(zip(p.planes, row, strict=True)):
            if layer.parent != parent or s is None:
                continue
            depth = canvas.save()
            a, b, c, d, x, y = [v / 1e6 for v in s.matrix]
            canvas.concat(skia.Matrix.MakeAll(a, c, x, b, d, y, 0, 0, 1))
            if s.clip:
                canvas.clipRect(
                    skia.Rect.MakeXYWH(*(v / (1e6 if p.shutter else 1) for v in s.clip)),
                    doAntiAlias=True,
                )
            target = canvas
            alpha = s.opacity / 1e6
            if layer.finish:
                isolated = isolate(surface, canvas)
                canvas = isolated.getCanvas()
                alpha = 1
            paint = skia.Paint(AntiAlias=True)
            paint.setAlphaf(alpha)
            if layer.matte and not layer.finish:
                matte = images[layer.matte]
                canvas.saveLayer(None, None)
            if layer.text and layer.text.typeset:
                from personalstudio.typography.raster import paint_text

                paint_text(canvas, layer, s, images, p, alpha)
            elif layer.kind == "text":
                # Same narrow graphics label subset. Individual ASCII advances, no shaping.
                t = layer.text
                font = skia.Font(images[layer.file], t.size)
                font.setLinearMetrics(True)
                metrics = font.getMetrics()
                baseline = (t.line_height - metrics.fAscent - metrics.fDescent) / 2
                canvas.clipRect(skia.Rect.MakeWH(*t.box))
                paint.setColor(int(t.fill[1:], 16) | 0xFF000000)
                paint.setAlphaf(alpha)
                cursor = 0
                for char in t.content:
                    canvas.drawString(char, cursor, baseline, font, paint)
                    cursor += font.measureText(char) + t.tracking
            elif layer.kind == "group":
                if (
                    alpha < 1
                    or not layer.finish
                    and any(child.parent == i and child.blend != "normal" for child in p.planes)
                ):
                    canvas.saveLayer(None, paint)
                render(i, canvas)
            elif layer.kind == "image":
                canvas.drawImage(images[i if layer.sequence else layer.file], 0, 0, sampling, paint)
            else:
                check(layer.kind in ("rectangle", "ellipse"), "Skia unsupported primitive")
                rgb = np.array(list(bytes.fromhex(layer.fill[1:])), np.float32) / 255
                if p.linear:
                    from personalstudio.creation.raster import linear

                    rgb = linear(rgb)
                paint.setColor4f(skia.Color4f(*rgb, alpha))
                fn = canvas.drawRect if layer.kind == "rectangle" else canvas.drawOval
                fn(skia.Rect.MakeWH(*layer.size), paint)
            if layer.finish:
                canvas = target
                composite(canvas, isolated, layer, s, images, p, offset, i)
                del isolated
            elif layer.matte:
                # Destination-in must visit the *whole* isolated layer. Clipping
                # the mask image itself leaves partial coverage at its outer edge.
                decal = skia.TileMode.kDecal
                mask = matte.makeShader(decal, decal, sampling)
                canvas.drawPaint(skia.Paint(Shader=mask, BlendMode=skia.BlendMode.kDstIn))
            canvas.restoreToCount(depth)

    render(-1, canvas)
    image = surface.makeImageSnapshot()
    if p.linear:
        data = image.toarray(colorType=skia.kRGBA_F32_ColorType, alphaType=skia.kPremul_AlphaType)
        return data if raw else Image.fromarray(straight(data))
    return Image.fromarray(image.toarray(colorType=ct, alphaType=skia.kUnpremul_AlphaType))


def integrate(plan, group, images, band=None):
    check(
        plan.linear and plan.shutter and len(group) == plan.shutter.samples, "Incomplete exposure"
    )
    total = None
    for sample in group:
        pixel = draw(plan, sample.row, images, raw=True, band=band)
        if total is None:
            total = pixel
        else:
            total += pixel
        del pixel
    total /= len(group)
    return Image.fromarray(straight(total))


def strips(plan, index, images):
    w, h = plan.resolution.width, plan.resolution.height
    out = Image.new("RGBA", (w, h))
    from .compiler import padding

    pad = padding(plan.planes, w / plan.canvas.width)
    for y in range(0, h, 128):
        top = max(0, y - pad)
        band = (top, min(h, y + 128 + pad) - top)
        part = (
            integrate(plan, plan.exposures[index], images, band)
            if plan.exposures
            else draw(plan, plan.frames[index], images, band=band)
        )
        if pad:
            part = part.crop((0, y - top, w, min(y + 128, h) - top))
        out.paste(part, (0, y))
    return out


def main():
    import sys

    banded = "--bands" in sys.argv
    configure_worker()
    plan = Display.model_validate_json(Path("display.json").read_bytes())
    if banded:
        from .compiler import padding

        check(
            padding(plan.planes, plan.resolution.width / plan.canvas.width) <= 96, "Strip support"
        )
    from .effects import StampCache

    cache = StampCache()
    images = {None: cache}
    for layer in plan.planes:
        for name in (layer.file, layer.matte):
            if name and name not in images:
                source = Path("bundle/public") / name
                if name.endswith(".ttf"):
                    face = skia.Typeface.MakeFromFile(str(source))
                    check(face is not None, "Font rejected")
                    images[name] = face
                else:
                    im, _ = load_image(source)
                    images[name] = texture(im, plan.linear)
                    del im
    Path("frames").mkdir()
    import time

    sequences = {}
    if any(layer.sequence for layer in plan.planes):
        import json

        from personalstudio.masking.plates import frame

        sequences = json.loads(Path("sequences.json").read_bytes())
        images.pop(None)  # dynamic textures also invalidate filtered ancestors
    drawing = 0.0
    for i, row in enumerate(plan.frames):
        for index, seq in sequences.items():
            if seq["frames"][i]:
                images[int(index)] = texture(frame(seq, i), plan.linear)
        path = Path(f"under{i}.png")
        under = texture(load_image(path)[0], plan.linear) if Path("source.mp4").exists() else None
        before = time.perf_counter()
        output = (
            strips(plan, i, images)
            if banded
            else integrate(plan, plan.exposures[i], images)
            if plan.exposures
            else draw(plan, row, images, under)
        )
        drawing += time.perf_counter() - before
        output.save(f"frames/{i}.png", compress_level=2)
        Path("progress").write_text(str(i + 1))
    if any(lay.text and lay.text.typeset for lay in plan.planes):
        import json

        from personalstudio.typography.raster import metrics

        Path("typeset.json").write_text(
            json.dumps(
                dict(
                    **metrics(),
                    frame_seconds=drawing,
                    filters=dict(hits=cache.hits, misses=cache.misses, bytes=cache.size),
                )
            )
        )


if __name__ == "__main__":
    main()
