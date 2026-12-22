"""Draw cached positioned glyphs in the existing isolated Skia plane."""

from functools import lru_cache
from time import perf_counter

import skia

from .animation import accents, counter, progress, units
from .errors import TypeFailure, require
from .layout import layout, union
from .shaping import blob, shape

stats = {
    "layouts": 0,
    "layout_seconds": 0.0,
    "preparation_seconds": 0.0,
    "draw_seconds": 0.0,
    "layers": {},
}


def paint(color, linear, alpha=1.0):
    rgb = [v / 255 for v in bytes.fromhex(color[1:])]
    if linear:
        rgb = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    p = skia.Paint(AntiAlias=True)
    p.setColor4f(skia.Color4f(*rgb, alpha))
    return p


@lru_cache(maxsize=8)
def typeface(name):
    ft = skia.Typeface.MakeFromFile("bundle/public/" + name)
    require(ft is not None, "FONT_MISSING")
    return ft


@lru_cache(maxsize=32)
def prepare(t, names, layer_id):
    begin = perf_counter()
    result = layout(t, names)
    end = perf_counter()
    style = t.typeset
    parts = []
    for rank, delay, word, name, gs, rtl in units(t, result):
        parts.append(
            (
                rank,
                delay,
                word,
                blob(typeface(name), result.size, gs),
                union([g.ink for g in gs]),
                rtl,
            )
        )
    if style.counter:
        ft = typeface(names[0])
        require(ft.isFixedPitch() and not style.fallback, "FEATURE_UNSUPPORTED")
    stats["layouts"] += 1
    stats["layout_seconds"] += end - begin
    stats["preparation_seconds"] += perf_counter() - end
    stats["layers"][layer_id] = dict(
        characters=len(t.content),
        lines=len(result.lines),
        glyphs=sum(len(r.glyphs) for line in result.lines for r in line.runs),
        units=len({p[0] for p in parts}),
        fonts=names,
        ink=result.bounds,
        size=result.size,
    )
    return result, parts


def draw(canvas, layer, frame, p, alpha):
    t = layer.text
    style = t.typeset
    if style.counter:
        t = t.model_copy(update={"content": counter(style.counter, frame)})
    result, parts = prepare(t, (layer.file, *layer.fallback), layer.id)
    begin = perf_counter()
    if alpha < 1:
        canvas.saveLayer(None, paint("#ffffff", p.linear, alpha))
    box = skia.Rect.MakeWH(*t.box)
    canvas.clipRect(box)
    if style.background:
        canvas.drawRect(box, paint(style.background, p.linear))
    mark = accents(style, frame)
    fps = p.fps.fraction
    e = style.entrance
    if e:
        last = max(part[1] for part in parts) + (0 if e.effect == "type" else e.frames)
        require(layer.duration is not None and last < layer.duration, "ANIMATION_INVALID")
    for rank, delay, word, b, rect, rtl in parts:
        depth = canvas.save()
        left, top, right, bottom = rect
        color = t.fill
        if e:
            u = (
                progress(frame - delay, e.frames, fps)
                if e.effect != "type"
                else float(frame >= delay)
            )
            if e.effect == "rise":
                canvas.translate(0, e.travel * (1 - u))
            elif e.effect == "tracking":
                canvas.translate(rank * e.travel * (1 - u), 0)
            elif e.effect == "wipe" and u < 1:
                pad = 3 + style.stroke_width + (abs(style.shadow[1]) if style.shadow else 0)
                if mark:
                    pad += 7 + (right - left) * 0.05
                width = (right - left + 2 * pad) * u
                canvas.clipRect(
                    skia.Rect.MakeXYWH(
                        right + pad - width if rtl else left - pad, 0, width, t.box[1]
                    )
                )
            if u < 1:
                canvas.saveLayer(None, paint("#ffffff", p.linear, u))
        if mark and word and mark.start <= word[0] and word[1] <= mark.end:
            u = progress(1 + frame - mark.active.start, mark.attack, fps)
            color = "#" + "".join(
                f"{round(a + (b - a) * u):02x}"
                for a, b in zip(
                    bytes.fromhex(t.fill[1:]), bytes.fromhex(mark.color[1:]), strict=True
                )
            )
            if mark.scale != 1000:
                x, y = (left + right) / 2, (top + bottom) / 2
                canvas.translate(x, y)
                canvas.scale(*([1 + (mark.scale / 1000 - 1) * u] * 2))
                canvas.translate(-x, -y)
            if mark.background:
                canvas.drawRoundRect(
                    skia.Rect.MakeLTRB(left - 5, top - 5, right + 5, bottom + 5),
                    5,
                    5,
                    paint(mark.background, p.linear, u),
                )
        if style.shadow:
            shadow, x, y = style.shadow
            canvas.drawTextBlob(b, x, y, paint(shadow, p.linear))
        if t.stroke:
            pen = paint(t.stroke, p.linear)
            pen.setStyle(skia.Paint.kStroke_Style)
            pen.setStrokeJoin(skia.Paint.kRound_Join)
            pen.setStrokeWidth(style.stroke_width)
            canvas.drawTextBlob(b, 0, 0, pen)
        canvas.drawTextBlob(b, 0, 0, paint(color, p.linear))
        canvas.restoreToCount(depth)
    if style.underline:
        for line in result.lines:
            canvas.drawRect(
                skia.Rect.MakeXYWH(
                    line.ink[0],
                    line.baseline + result.size * 0.09,
                    line.ink[2] - line.ink[0],
                    result.size * 0.04,
                ),
                paint(t.fill, p.linear),
            )
    stats["draw_seconds"] += perf_counter() - begin


def paint_text(canvas, layer, s, images, p, alpha):
    try:
        draw(canvas, layer, s.local_frame, p, alpha)
    except TypeFailure as exc:
        import json
        from pathlib import Path

        Path("type-error.json").write_text(json.dumps([exc.code, layer.id]))
        raise


def metrics():
    return dict(
        **stats,
        prepared_cache=prepare.cache_info()._asdict(),
        shape_cache=shape.cache_info()._asdict(),
    )
