"""Bounded local property measurements. Flags invite review and are not quality scores."""

from fractions import Fraction
from math import hypot

from personalstudio.core.hashing import content_hash
from personalstudio.scene.motion import components, sample

from .compiler import check, check_curves


def at(c, t, fps):
    def coords(x):
        return [float(v) for v in components(sample(c, x, fps))]

    y = coords(t)
    h = Fraction(1, 1024)
    breaks = [
        b.frame
        for a, b in zip(c.keys, c.keys[1:], strict=False)
        if a.interpolation == "hold" and a.value != b.value
    ]
    jump = t in breaks
    h = min([h] + [abs(t - b) / 2 for b in breaks if b != t])
    prev = coords(t - h) if t >= h else None
    nxt = coords(t + h)
    k = float(fps / h)
    left = None if jump or prev is None else [(x - p) * k for x, p in zip(y, prev, strict=True)]
    right = [(n - x) * k for x, n in zip(y, nxt, strict=True)]
    smooth = left and all(
        abs(previous_speed - r) < 0.15 + max(abs(previous_speed), abs(r)) * 0.005
        for previous_speed, r in zip(left, right, strict=True)
    )
    acceleration = (
        [(n - 2 * x + p) * k * k for n, x, p in zip(nxt, y, prev, strict=True)]
        if smooth
        and not any(
            t == key.frame or getattr(key, "redirect", None) and t == key.frame + key.redirect.after
            for key in c.keys
        )
        else None
    )
    return dict(
        frame=str(t),
        seconds=str(t / fps),
        position=y,
        velocity=right,
        left_velocity=left,
        acceleration=acceleration,
        jump=jump,
    )


def diagnose(c, start, end, fps, canvas=None):
    check(0 <= start < end and end - start <= 180, "Diagnostics require 1–180 frames")
    times = [Fraction(i, 4) for i in range(start * 4, end * 4)]
    rows = []
    findings = {}

    def flag(code, t, fix):
        findings.setdefault(code, dict(frame=str(t), seconds=str(t / fps), suggestion=fix))

    for t in times:
        try:
            rows.append(at(c, t, fps))
        except ValueError as e:
            return dict(
                property=c.property,
                invalid=str(e),
                frame=str(t),
                suggestion="Reduce overshoot or choose a bounded easing",
            )
    first = rows[0]["position"]
    last = components(c.keys[-1].value)
    targets = [
        components(x)
        for k in c.keys
        for x in (k.value, *([k.redirect.target] if getattr(k, "redirect", None) else []))
    ]
    limits = [(min(col), max(col)) for col in zip(*targets, strict=True)]
    span = max(1.0, hypot(*(hi - lo for lo, hi in limits)))
    threshold = (
        next((k.physics.threshold for k in reversed(c.keys) if getattr(k, "physics", None)), 5)
        / 1000
    )
    overshoot = 0.0
    outside = -1
    previous = None
    for i, row in enumerate(rows):
        t = times[i]
        pos = row["position"]
        vel = row["velocity"]
        if row["jump"]:
            flag("jump", t, "Check the authored hold transition")
        if (
            row["left_velocity"]
            and hypot(
                *(
                    v - previous_speed
                    for v, previous_speed in zip(vel, row["left_velocity"], strict=True)
                )
            )
            > span * 0.5
        ):
            flag("velocity break", t, "Match endpoint velocities or use inherited spring state")
        if previous and sum(a * b for a, b in zip(previous, vel, strict=True)) < 0:
            flag("reversal", t, "Check the change of direction")
        previous = vel
        if hypot(*vel) > span * 10:
            flag("abrupt", t, "Extend the interval")
        if c.property == "scale" and max(pos) > 2500:
            flag("scale", t, "Inspect source resolution")
        if (
            canvas
            and c.property == "position"
            and any(x < 0 or x > limit for x, limit in zip(pos, canvas, strict=True))
        ):
            flag("local bounds", t, "Inspect world bounds after parent transforms")
        for (a, b), x in zip(limits, pos, strict=True):
            overshoot = max(overshoot, min(a, b) - x, x - max(a, b))
        if overshoot > span * 0.1:
            flag("excursion", t, "Inspect path or increase damping")
        if (
            hypot(*(x - b for x, b in zip(pos, last, strict=True))) > threshold * span
            or hypot(*vel) > threshold * span
        ):
            outside = i
    if outside == len(rows) - 1:
        flag("unsettled", times[-1], "Allow a longer hold or inspect the next range")
    if all(r["position"] == first for r in rows):
        flag("static", times[0], "Confirm this property is intended to hold")
    return dict(
        property=c.property,
        method="one-sided velocity and central acceleration estimates, 1/1024 frame",
        rows=rows,
        peak_speed=max(hypot(*r["velocity"]) for r in rows),
        displacement=[x - y for x, y in zip(rows[-1]["position"], first, strict=True)],
        excursion=overshoot,
        threshold=threshold,
        settled_seconds=rows[outside + 1]["seconds"] if outside < len(rows) - 1 else None,
        findings=findings,
    )


def inspect_track(snapshot, scene, node, prop, *, seconds=None, start=0, end=None):
    t = snapshot.timeline
    s = next((s for s in t.graph.scenes if s.id == scene), None)
    check(s, "Unknown scene")
    n = next((n for n in s.nodes if n.id == node), None)
    check(n, "Unknown node")
    check_curves(n)
    track = next((c for c in n.curves if c.property == prop), None)
    check(track, "Property has no animation")
    rate = t.settings.fps.fraction
    if seconds is not None:
        check(0 <= seconds * rate < n.active.count, "Outside local interval")
        return at(track, seconds * rate, rate)
    check(end and end <= n.active.count, "Outside local interval")
    result = diagnose(
        track, start, end, rate, (t.settings.resolution.width, t.settings.resolution.height)
    )
    result["identical_tracks"] = [
        o.id
        for o in s.nodes
        if o.id != node and any(content_hash(c) == content_hash(track) for c in o.curves)
    ]
    return result
