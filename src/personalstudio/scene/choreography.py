"""Helpers emit ordinary inspectable wire objects. No playback state."""

from .motion import PRESETS


def stagger(count, step=3, order="forward", delays=None, group=1):
    if not 1 <= count <= 128 or not 1 <= group <= count or step < 0:
        raise ValueError("Invalid stagger")
    if delays is not None:
        if len(delays) != count or any(type(x) is not int or x < 0 for x in delays):
            raise ValueError("Explicit delays")
        return list(delays)
    n = (count + group - 1) // group

    def rank(i):
        if order == "forward":
            return i
        if order == "reverse":
            return n - 1 - i
        if order == "center":
            return abs(2 * i - (n - 1)) // 2
        raise ValueError("Unknown order")

    return [step * rank(i // group) for i in range(count)]


def key(frame, value, mode="hold", **kwargs):
    return dict(frame=str(frame), value=value, interpolation=mode, **kwargs)


def piece(prop, *keys):
    return dict(version=2, property=prop, keys=keys)


def move(prop, a, b, end, *, delay=0, mode="cubic", preset=None, **opts):
    if preset:
        m, k, c = PRESETS[preset]
        mode = "oscillator"
        opts.update(physics=dict(mass=m, stiffness=k, damping=c))
    if mode == "cubic":
        opts.setdefault("ease", [245, 0, 245, 1000])
    return piece(prop, key(delay, a, mode, **opts), key(end, b))


def anticipate(prop, start, windup, target, follow, frames=(5, 20, 32)):
    a, b, c = frames
    return piece(
        prop,
        key(0, start, "hermite"),
        key(a, windup, "hermite"),
        key(b, follow, "hermite"),
        key(c, target),
    )
