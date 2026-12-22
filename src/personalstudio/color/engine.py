"""Ordered float32 SDR color operations and temporal controls."""

from functools import lru_cache
from time import perf_counter

import cv2 as cv
import numpy as np
from scipy.interpolate import PchipInterpolator

from . import cube
from .models import Curves, Primary
from .signal import luma, transfer

ZERO = Primary()
NONE = Curves()


def clip(x):
    return np.clip(x, 0.0, 1.0)


def smooth(t):
    x = clip(t)
    return x * x * (3 - 2 * x)


def mix(x, y, w):
    return x + (y - x) * w


def primary(x, p):
    if p == ZERO:
        return x
    if p.exposure or p.temperature or p.tint or any(p.balance):
        t = p.temperature * 0.26
        s = p.tint * 0.18
        factors = np.exp2(
            np.array(p.balance, np.float32) + np.array([t + s, -s, -t + s], np.float32) + p.exposure
        )
        x = transfer(transfer(x) * factors, False)
    if p.lift or p.gain != 1 or p.gamma != 1 or p.offset:
        x = x * (1 - p.lift * 0.25) + p.lift * 0.25
        x = np.maximum(0, x) ** (1 / p.gamma) * p.gain + p.offset * 0.25
    if p.contrast != 1:
        x = (x - p.pivot) * p.contrast + p.pivot
    if p.black or p.white:
        x = x * (1 + 0.18 * (p.white - p.black)) + 0.18 * p.black
    if any((p.shadows, p.highlights, p.midtones, *p.low, *p.mid, *p.high)):
        v = clip(luma(x))
        for w, level, wheel in [
            ((1 - v) ** 2, p.shadows, p.low),
            (4 * v * (1 - v), p.midtones, p.mid),
            (v * v, p.highlights, p.high),
        ]:
            if level or any(wheel):
                x = x + cv.merge([w * (level * 0.15 + c * 0.12) for c in wheel])
    if p.roll:
        t = 1 - 0.35 * p.roll
        d = np.maximum(0, x - t)
        x = x - d + d / (1 + d / (1 - t))
    if p.saturation != 1 or p.vibrance or p.desaturate:
        y = luma(x)
        factor = p.saturation
        if p.vibrance:
            a, b, c = cv.split(x)
            factor = factor + p.vibrance * (
                1 - clip(np.maximum(np.maximum(a, b), c) - np.minimum(np.minimum(a, b), c))
            )
        if p.desaturate:
            factor = factor * (1 - p.desaturate * smooth((y - 0.62) / 0.36))
        if isinstance(factor, np.ndarray):
            factor = factor[..., None]
        x = mix(y[..., None], x, factor)
    return clip(x)


@lru_cache(128)
def spline(knots, cyclic):
    a = np.asarray(knots)
    if cyclic:
        a = np.concatenate([a - [1, 0], a, a + [1, 0]])
    return PchipInterpolator(*a.T, extrapolate=False)


def evaluate(line, x, cyclic=False):
    return spline(tuple(tuple(k) for k in line), cyclic)(x % 1 if cyclic else clip(x)).astype(
        np.float32
    )


def curves(x, c):
    if c == NONE:
        return x
    if c.master:
        x = evaluate(c.master, x)
    if c.red or c.green or c.blue:
        x = cv.merge(
            [
                evaluate(k, v) if k else v
                for k, v in zip([c.red, c.green, c.blue], cv.split(x), strict=True)
            ]
        )
    if c.luma:
        y = luma(x)
        x = clip(x + (evaluate(c.luma, y) - y)[..., None])
    if c.hue_hue or c.hue_sat or c.hue_luma or c.luma_sat:
        h, s, v = cv.split(cv.cvtColor(x, cv.COLOR_RGB2HSV))
        u = h / 360
        if c.hue_hue:
            h = (h + 360 * (evaluate(c.hue_hue, u, True) - 0.5)) % 360
        if c.hue_sat:
            s *= 2 * evaluate(c.hue_sat, u, True)
        if c.luma_sat:
            s *= 2 * evaluate(c.luma_sat, luma(x))
        x = cv.cvtColor(cv.merge([h, clip(s), v]), cv.COLOR_HSV2RGB)
        if c.hue_luma:
            x = clip(x + ((evaluate(c.hue_luma, u, True) - 0.5) * s * 0.5)[..., None])
    return x


def global_color(x, g, shot=None, stops=0, table=None):
    if g.bypass or (shot and shot.bypass):
        return x
    x = primary(x, g.source)
    if shot:
        x = primary(x, shot.primary)
    if stops:
        x = primary(x, Primary(exposure=float(np.clip(stops, -3, 3))))
    x = primary(x, g.group)
    if g.strength:
        z = curves(primary(x, g.look), g.curves)
        if z is not x:
            x = z if g.strength == 1 else mix(x, z, g.strength)
    if g.lut and not g.lut.bypass and g.lut.strength:
        if table is None:
            raise ValueError("Missing LUT")
        x = clip(mix(x, cube.apply(x, table), g.lut.strength))
    return x


def pose(window, i):
    keys = window.keys
    if not keys:
        return (*window.center, 1)
    if i < keys[0].at or i > keys[-1].at:
        return None
    j = next(k for k, v in enumerate(keys) if v.at >= i)
    b = keys[j]
    a = b if b.at == i else keys[j - 1]
    if any(k.lost or k.confidence < window.min_confidence for k in (a, b)):
        return None
    f = (i - a.at) / max(1, b.at - a.at)
    return (
        *[mix(x, y, f) for x, y in zip(a.center, b.center, strict=True)],
        mix(a.scale, b.scale, f),
    )


def soften(a, amount):
    if not amount:
        return a
    h, w = a.shape[:2]
    step = max(1, int(amount / 6))
    v = (
        cv.resize(a, (max(1, w // step), max(1, h // step)), interpolation=cv.INTER_AREA)
        if step > 1
        else a
    )
    v = cv.GaussianBlur(v, (0, 0), max(0.25, amount / step))
    return cv.resize(v, (w, h)) if step > 1 else v


def window(w, i, shape, load):
    h, width = shape
    p = pose(w, i)
    if p is None:
        return None
    x, y, scale = p
    if w.matte:
        if len(w.matte) > 1 and i >= len(w.matte):
            return None
        a = load(w.matte[0 if len(w.matte) == 1 else i])
        if a.shape != shape:
            raise ValueError("Unregistered mask geometry")
    else:
        a = np.zeros(shape, np.float32)
        center = (round(x * width), round(y * h))
        radius = (round(w.radius[0] * width * scale), round(w.radius[1] * h * scale))
        if w.shape == "ellipse":
            cv.ellipse(a, center, radius, 0, 0, 360, 1, -1)
        if w.shape == "rectangle":
            cv.rectangle(
                a, tuple(np.subtract(center, radius)), tuple(np.add(center, radius)), 1, -1
            )
        if w.shape == "polygon":
            pts = ((np.asarray(w.polygon) - w.center) * scale + [x, y]) * [width, h]
            cv.fillPoly(a, [np.rint(pts).astype(np.int32)], 1)
    a = clip(soften(a, w.feather * min(shape)))
    return 1 - a if w.invert else a


def selection(region, x, i, load):
    shape = x.shape[:2]
    include = exclude = None
    for w in region.windows:
        a = window(w, i, shape, load)
        if a is None:
            return None
        if w.exclude:
            exclude = a if exclude is None else np.maximum(exclude, a)
        elif include is None:
            include = a
        else:
            include = (np.maximum if region.combine == "union" else np.minimum)(include, a)
    if include is None:
        include = np.ones(shape, np.float32)
    if exclude is not None:
        include = include * (1 - exclude)
    q = region.qualifier
    if q:
        h, s, _ = cv.split(cv.cvtColor(x, cv.COLOR_RGB2HSV))
        for v, (lo, hi) in [(s, q.sat), (luma(x), q.luma)]:
            if lo:
                include *= smooth(1 + (v - lo) / max(1e-6, q.soft))
            if hi < 1:
                include *= smooth(1 + (hi - v) / max(1e-6, q.soft))
        if q.width < 180:
            delta = np.abs((h - q.hue + 180) % 360 - 180)
            include *= smooth(1 + (q.width - delta) / max(0.001, q.soft * 180))
    return include * region.strength


def finish(x, c, i):
    if c.vignette:
        h, w = x.shape[:2]
        u, v = np.ogrid[-1 : 1 : complex(h), -1 : 1 : complex(w)]
        radial = smooth(((u * u + v * v).astype(np.float32) - 0.18) / 1.6)
        x = x * (1 - 0.28 * c.vignette * radial[..., None])
    if c.bloom or c.halation:
        bright = np.maximum(transfer(x) - 0.5, 0)
        glow = soften(bright, 0.012 * min(x.shape[:2]))
        x = transfer(
            transfer(x)
            + glow * (np.array([0.26, 0.05, 0.018], np.float32) * c.halation + 0.22 * c.bloom),
            False,
        )
    if c.grain:
        rng = np.random.default_rng([c.seed, i])
        x = x + rng.standard_normal(x.shape[:2], dtype=np.float32)[..., None] * (c.grain * 0.018)
    return clip(x)


def render(x, g, i, table=None, load=None, graphic=None, adapt=0):
    shot = next((s for s in g.shots if s.start <= i < s.end), None)
    if g.bypass or (shot and shot.bypass):
        return x, {}, [], {}
    t = perf_counter()
    stops = (
        np.interp(i, [p.at for p in g.exposure], [p.stops for p in g.exposure]) if g.exposure else 0
    )
    y = global_color(x, g, shot, stops + adapt, table)
    cost = {"global": perf_counter() - t}
    masks = {}
    lost = []
    t = perf_counter()
    for k, r in enumerate(g.regions):
        mask = selection(r, x, i, load)
        if mask is None:
            lost.append(k)
        else:
            masks[k] = mask
    cost["windows"] = perf_counter() - t
    if lost:
        return x, masks, lost, cost
    t = perf_counter()
    for k, r in enumerate(g.regions):
        if r.role != "adjust":
            continue
        changed = primary(y, r.primary)
        if r.rotate:
            hsv = cv.cvtColor(changed, cv.COLOR_RGB2HSV)
            hsv[:, :, 0] = (hsv[:, :, 0] + r.rotate) % 360
            changed = cv.cvtColor(hsv, cv.COLOR_HSV2RGB)
        y = mix(y, changed, masks[k][..., None])
    cost["secondary"] = perf_counter() - t
    t = perf_counter()
    y = finish(y, g.finish, i)
    for k, r in enumerate(g.regions):
        if r.role != "adjust":
            y = mix(y, x, masks[k][..., None])
    if graphic is not None and g.protect_graphics:
        y = mix(y, x, graphic[..., None])
    cost["finish_holdouts"] = perf_counter() - t
    if not np.isfinite(y).all():
        raise ValueError("Non-finite grade")
    return clip(y), masks, lost, cost


def deflicker(levels, protected=(), threshold=0.085):
    result = np.zeros(len(levels))
    for i in range(2, len(levels) - 2):
        if any(abs(i - p) <= 2 for p in protected):
            continue
        a = np.asarray(levels[i - 2 : i + 3])
        if a.min() < 0.04 or np.ptp(a) > threshold:
            continue
        residual = a[2] - a.mean()
        if (a[2] - a[1]) * (a[3] - a[2]) >= 0 or (a[1] - a[0]) * (a[2] - a[1]) >= 0:
            continue
        result[i] = np.clip(np.log2(transfer(a[2] - residual * 1.6) / transfer(a[2])), -0.18, 0.18)
    return result
