"""CPU Skia for antialiased paths, engraving, clipped patterns and gradients."""

import math

import skia


def color(hexcode, opacity=1):
    return skia.Color(*bytes.fromhex(hexcode[1:]), max(0, min(255, round(255 * opacity))))


def paint(hexcode, opacity=1, stroke=0):
    p = skia.Paint(Color=color(hexcode, opacity), AntiAlias=True)
    if stroke:
        p.setStyle(skia.Paint.kStroke_Style)
        p.setStrokeWidth(stroke)
    return p


def gradient(w, h, colors):
    p = skia.Paint(AntiAlias=True)
    p.setShader(skia.GradientShader.MakeLinear([(0, 0), (w, h)], colors))
    return p


def path(points, closed=False):
    p = skia.Path()
    p.moveTo(*points[0])
    for pt in points[1:]:
        p.lineTo(*pt)
    if closed:
        p.close()
    return p


def rgba(surface):
    return surface.makeImageSnapshot().toarray(
        colorType=skia.ColorType.kRGBA_8888_ColorType, alphaType=skia.AlphaType.kUnpremul_AlphaType
    )


def shape_mask(w, h, kind, rng):
    surface = skia.Surface(w, h)
    c = surface.getCanvas()
    c.clear(0)
    p = paint("#ffffff")
    if kind == "round":
        c.drawRoundRect(skia.Rect.MakeWH(w, h), 0.05 * h, 0.05 * h, p)
    elif kind == "tear":
        n = min(1400, w)
        upper = [
            (i * w / n, h * (0.025 + 0.011 * math.sin(i * 0.045) + 0.009 * rng.random()))
            for i in range(n + 1)
        ]
        lower = [
            (i * w / n, h * (0.967 + 0.011 * math.sin(i * 0.022) + 0.013 * rng.random()))
            for i in range(n, -1, -1)
        ]
        c.drawPath(path(upper + lower, True), p)
    else:
        c.drawOval(skia.Rect.MakeWH(w, h), p)
    return rgba(surface)[:, :, 3]


def seal(c, w, h, layer):
    c.translate(w * 0.5, h * 0.5)
    r = min(w, h) * 0.49
    c.scale(r / 500, r / 500)
    c.translate(-500, -500)
    ivory = layer.light
    patina = layer.color
    gold = [patina, "#80532f", ivory, "#e6b879", "#7c481e", "#fcdea1", patina]
    metal = gradient(1000, 790, [color(v) for v in gold])
    c.drawCircle(500, 500, 498, metal)
    c.drawCircle(500, 500, 474, paint(patina, 0.9))

    def ring(radius, ink):
        c.drawCircle(500, 500, radius, ink)

    def polar(a, radius):
        return 500 + math.cos(a) * radius, 500 + math.sin(a) * radius

    for i in range(360):
        a = i * math.tau / 360
        c.drawLine(
            *polar(a, 438 if i % 5 else 422),
            *polar(a, 463),
            paint(ivory, 0.76 if i % 5 else 1, 2 if i % 5 else 4),
        )
    for radius, weight in [
        (491, 2),
        (484, 1),
        (478, 3),
        (469, 1),
        (414, 6),
        (406, 1),
        (248, 3),
        (238, 2),
    ]:
        p = gradient(870, 950, [color(x) for x in gold[::-1]])
        p.setStyle(skia.Paint.kStroke_Style)
        p.setStrokeWidth(weight)
        ring(radius, p)
    lobes = max(5, min(32, layer.density))
    for j in range(24):
        pts = []
        for i in range(961):
            t = i * math.tau / 960
            pts.append(
                polar(
                    t,
                    326
                    + 47 * math.cos(lobes * t + j * 0.158)
                    + 22 * math.sin(t * lobes * 0.5 + j * 0.29),
                )
            )
        c.drawPath(path(pts, True), paint(ivory, 0.38 + (0.38 * math.sin(j * 0.25) ** 2), 1.45))
    ring(228, metal)
    for i in range(-204, 205, 6):
        a = (214**2 - i**2) ** 0.5
        c.drawLine(500 - a, 500 + i, 500 + a, 500 + i, paint(patina, 0.42, 1.4))
    # An abstract relief of folded ribbons.
    for i in range(3):
        x = 362 + i * 76
        y = 571 - i * 56
        c.drawPath(
            path([(x, y), (x, y - 92), (x + 61, y - 134), (x + 61, 609), (x, 609)], True),
            paint(patina, 0.96),
        )
        c.drawPath(
            path([(x + 2, y - 92), (x + 62, y - 134), (x + 96, y - 110), (x + 35, y - 67)], True),
            paint(ivory, 0.8),
        )
    c.drawCircle(500, 500, 495, paint(ivory, 0.7, 3))


def chart(c, w, h, layer):
    def pt(i, v):
        return (0.035 + 0.93 * i / (len(layer.values) - 1)) * w, (0.90 - 0.79 * v) * h

    base = layer.color
    accent = layer.light
    for i in range(9):
        y = h * (0.11 + i * 0.09875)
        c.drawLine(0.035 * w, y, 0.965 * w, y, paint(base, 0.33, 1 if i % 2 else 1.8))
    pts = [pt(i, v) for i, v in enumerate(layer.values)]
    for i, (x, y) in enumerate(pts):
        c.drawLine(x, h * 0.9, x, h * 0.925, paint(base, 0.75, 1.5))
    under = path([*pts, (0.965 * w, h * 0.9), (0.035 * w, h * 0.9)], True)
    c.drawPath(under, gradient(0, h, [color(accent, 0.64), color(accent, 0.02)]))
    c.save()
    c.clipPath(under, doAntiAlias=True)
    step = max(w / 150, 5)
    for n in range(-180, 180):
        c.drawLine(n * step, 0, n * step + h, h, paint(accent, 0.4, 1.2))
    c.restore()
    c.drawPath(path(pts), paint(accent, 1, max(2, h * 0.008)))
    for i, (x, y) in enumerate(pts):
        if i in (0, len(pts) - 1) or i % 4 == 0:
            c.drawCircle(x, y, h * 0.015, paint(base))
            c.drawCircle(x, y, h * 0.009, paint(accent))
    x, y = max(pts, key=lambda z: -z[1])
    c.drawCircle(x, y, h * 0.037, paint(accent, 0.85, 2))
    c.drawLine(x, y + h * 0.04, x, 0.9 * h, paint(accent, 0.56, 2))


def draw(layer, w, h):
    surface = skia.Surface(w, h)
    c = surface.getCanvas()
    c.clear(0)
    base, light = layer.color, layer.light
    if layer.op == "seal":
        seal(c, w, h, layer)
    elif layer.op == "chart":
        chart(c, w, h, layer)
    elif layer.op == "ledger":
        for i in range(layer.density):
            y = (i + 0.5) * h / layer.density
            c.drawLine(0, y, w, y, paint(base, 0.45 if i % 5 else 0.87, 1.1))
        for x in (0.08, 0.085, 0.36, 0.55, 0.72, 0.87, 0.92):
            c.drawLine(w * x, 0, w * x, h, paint(light, 0.85, 1.5))
    elif layer.op == "halftone":
        step = max(3, w / layer.density)
        for j in range(min(512, int(h / step) + 1)):
            for i in range(layer.density):
                c.drawCircle(
                    (i + 0.5 * (j % 2)) * step,
                    j * step,
                    step * 0.42 * (1 - i / layer.density) ** 0.7,
                    paint(base),
                )
    elif layer.op in ("path", "line"):
        c.drawPath(
            path([(x * w, y * h) for x, y in layer.points], layer.op == "path"),
            paint(base, 1, 0 if layer.op == "path" else max(1, h * layer.intensity * 0.05)),
        )
    elif layer.op in ("panel", "glass"):
        glass = layer.op == "glass"
        rect = skia.Rect.MakeXYWH(1, 1, w - 2, h - 2)
        r = h * 0.055 if glass else 0
        c.drawRoundRect(
            rect,
            r,
            r,
            gradient(
                w,
                h,
                [
                    color(light, 0.42 if glass else 1),
                    color(base, 0.23 if glass else 1),
                    color(light, 0.08 if glass else 1),
                ],
            ),
        )
        if glass:
            c.drawRoundRect(rect, r, r, paint(light, 0.65, 1.6))
    else:
        raise ValueError("unsupported operation")
    return rgba(surface)
