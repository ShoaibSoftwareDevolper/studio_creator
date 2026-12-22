"""Pure local motion. Frames remain rational until a segment is selected."""

from bisect import bisect_left
from fractions import Fraction
from functools import lru_cache
from math import cos, exp, expm1, hypot, isfinite, sin, sqrt

from .models import Motion

PRESETS = {
    "gentle": (1, 100, 20),
    "restrained": (1, 256, 30),
    "heavy": (4, 320, 66),
    "soft": (1, 144, 16),
    "accent": (1, 225, 12),
}


def cubic(controls, u, iterations=56):
    if u <= 0:
        return 0.0
    if u >= 1:
        return 1.0
    x, y, z, w = (v / 1000 for v in controls)

    def at(t, p, q):
        return 3 * t * (1 - t) ** 2 * p + 3 * t * t * (1 - t) * q + t**3

    lo, hi = 0.0, 1.0
    for _ in range(iterations):
        t = (lo + hi) / 2
        if at(t, x, z) < u:
            lo = t
        else:
            hi = t
    return at((lo + hi) / 2, y, w)


def spring(m, k, c, x, v, t):
    """Residual position, velocity and acceleration relative to a constant target."""
    if (
        not all(isfinite(n) for n in (m, k, c, x, v, t))
        or not all(1 <= n <= 16384 for n in (m, k, c))
        or not 0 <= t <= 86400
    ):
        raise ValueError("Invalid physical parameters")
    a = c / (2 * m)
    q = k / m
    d = (c * c - 4 * m * k) / (4 * m * m)
    if d > 0:
        b = sqrt(d)
        slow = -q / (a + b)
        p = exp(slow * t)
        # Stable divided difference at almost coincident roots.
        s = p * (-expm1(-2 * b * t)) / (2 * b)
        h = p - b * s
    else:
        b = sqrt(-d)
        p = exp(-a * t)
        s = p * (sin(b * t) / b if b else t)
        h = p * cos(b * t)
    pos = h * x + s * (v + a * x)
    vel = h * v - s * (q * x + a * v)
    return pos, vel, -2 * a * vel - q * pos


def path_point(points, u):
    while len(points) > 1:
        points = tuple(
            tuple(a + (b - a) * u for a, b in zip(p, q, strict=True))
            for p, q in zip(points, points[1:], strict=False)
        )
    return points[0]


@lru_cache(maxsize=128)
def lengths(points):
    out = [0.0]
    prev = points[0]
    for i in range(1, 129):
        cur = path_point(points, i / 128)
        out.append(out[-1] + hypot(cur[0] - prev[0], cur[1] - prev[1]))
        prev = cur
    return tuple(out)


def travel(points, u, arc):
    if arc:
        table = lengths(points)
        if not table[-1] or u == 0:
            return points[0]
        goal = u * table[-1]
        i = bisect_left(table, goal)
        u = (i - 1 + (goal - table[i - 1]) / (table[i] - table[i - 1])) / 128
    return path_point(points, u)


def components(x):
    return x if isinstance(x, tuple) else (x,)


def segment(a, b, t, rate):
    frames = b.frame - a.frame
    u = Fraction(t - a.frame, frames)
    mode = a.interpolation
    if mode == "hold":
        return a.value
    if mode == "bezier":
        u = cubic(a.bezier, float(u), 38)
    if mode in ("path", "cubic") and a.ease:
        u = cubic(a.ease, float(u))
    if mode == "path":
        return travel((a.value, *a.controls, b.value), float(u), a.arc)
    duration = float(frames / rate)
    seconds = float((t - a.frame) / rate)

    def axis(i, x, y):
        if mode in ("linear", "cubic", "bezier"):
            return x + (y - x) * u
        v = 0 if a.velocity is None else components(a.velocity)[i]
        if mode == "hermite":
            end = 0 if b.velocity is None else components(b.velocity)[i]
            z = float(u)
            return (
                x + (y - x) * z * z * (3 - 2 * z) + duration * z * (1 - z) * ((1 - z) * v - z * end)
            )
        if mode != "oscillator":
            raise NotImplementedError(mode)
        p = a.physics

        def solve(start, target, speed, dt):
            d, vel, _ = spring(p.mass, p.stiffness, p.damping, start - target, speed, dt)
            return target + d, vel

        dt, total = seconds, duration
        if a.redirect:
            switch = float(a.redirect.after / rate)
            target = components(a.redirect.target)[i]
            if t - a.frame < a.redirect.after:
                return solve(x, target, v, seconds)[0]
            x, v = solve(x, target, v, switch)
            dt = float((t - a.frame - a.redirect.after) / rate)
            total = float((frames - a.redirect.after) / rate)
        result = solve(x, y, v, dt)[0]
        z = max(0.0, min(1.0, 4 * dt / total - 3))
        return result + (y - result) * z**3 * (10 - 15 * z + 6 * z * z)

    out = tuple(
        axis(i, x, y)
        for i, (x, y) in enumerate(zip(components(a.value), components(b.value), strict=True))
    )
    return out if isinstance(a.value, tuple) else out[0]


def sample(curve, frame, rate):
    if (
        type(frame) not in (int, Fraction)
        or frame < 0
        or type(rate) not in (int, Fraction)
        or rate <= 0
    ):
        raise ValueError("Exact nonnegative local frame and positive FPS required")
    rate = Fraction(rate)
    keys = curve.keys
    if frame <= keys[0].frame:
        return keys[0].value
    for a, b in zip(keys, keys[1:], strict=False):
        if frame == b.frame:
            return b.value
        if frame < b.frame:
            out = segment(a, b, frame, rate)
            if isinstance(curve, Motion):
                if not all(isfinite(x) and abs(x) <= 1000000 for x in components(out)):
                    raise ValueError("Motion outside numerical envelope")
                if curve.property == "scale" and min(out) <= 0:
                    raise ValueError("Nonpositive animated scale")
                if curve.property == "opacity" and not 0 <= out <= 1000:
                    if curve.bounds == "saturate":
                        return max(0, min(out, 1000))
                    raise ValueError("Opacity overshoot")
            return out
    return keys[-1].value
