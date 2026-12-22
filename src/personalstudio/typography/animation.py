"""Work on shaped units in source order. The evaluator never advances a mutable playhead."""

import re
from fractions import Fraction
from functools import lru_cache
from itertools import groupby

from personalstudio.core.serialization import canonical_json_bytes
from personalstudio.scene.choreography import move, stagger
from personalstudio.scene.models import Motion
from personalstudio.scene.motion import sample

from .errors import require
from .unicode import boundaries


def counter(c, frame):
    u = Fraction(max(0, min(c.frames, frame)), c.frames)
    a, b = Fraction(c.initial), Fraction(c.target)
    n = (a + (b - a) * u * u * (3 - 2 * u)) / {"K": 1000, "M": 10**6, "B": 10**9}.get(c.suffix, 1)
    factor = 10**c.places
    magnitude = abs(n) * factor
    value = round(magnitude) if c.rounding == "half_even" else int(magnitude + Fraction(1, 2))
    sign = "-" if n < 0 and value else "+" if c.sign and value else ""
    whole, part = divmod(value, factor)
    fraction = f".{part:0{c.places}}" if c.places else ""
    return sign + c.currency + format(whole, "," if c.grouping else "") + fraction + c.suffix


@lru_cache(maxsize=180)
def ramp(frames):
    return Motion.model_validate_json(canonical_json_bytes(move("opacity", 0, 1000, frames)))


def progress(frame, frames, fps):
    return sample(ramp(frames), max(frame, 0), fps) / 1000 if frames else 1.0


def accents(style, frame):
    return next((m for m in style.accents if m.active.contains(frame)), None)


def units(t, plan):
    style = t.typeset
    e = style.entrance
    kind = e.unit if e else "block"
    words = list(re.finditer(r"\S+", t.content))
    spans = {i: (m.start(), m.end()) for m in words for i in range(m.start(), m.end())}
    for m in style.accents:
        require(
            m.start in {w.start() for w in words} and m.end in {w.end() for w in words},
            "ANIMATION_INVALID",
        )
    if kind in ("cluster", "grapheme") or e and e.effect == "tracking":
        require(
            all(run.script == "Latn" for line in plan.lines for run in line.runs),
            "ANIMATION_INVALID",
        )
    rows = []
    for index, line in enumerate(plan.lines):
        for run in line.runs:

            def key(g):
                word = spans.get(g.start)
                if kind == "grapheme":
                    edges = boundaries(t.content)
                    require(
                        g.start in edges and edges[edges.index(g.start) + 1] == g.end,
                        "ANIMATION_INVALID",
                    )
                if style.accents or kind == "word":
                    require(word == spans.get(g.end - 1), "ANIMATION_INVALID")
                rank = {"block": 0, "line": index, "word": word[0] if word else -1}.get(
                    kind, g.start
                )
                return rank, word if style.accents else None

            for (rank, word), group in groupby(run.glyphs, key):
                glyphs = tuple(g for g in group if g.ink[2] > g.ink[0])
                if glyphs:
                    rows.append((rank, word, run.name, glyphs, line.rtl))
    ranks = sorted({r[0] for r in rows})
    require(0 < len(ranks) <= 128, "ANIMATION_INVALID")
    delays = stagger(len(ranks), step=e.step if e else 0)
    for rank, word, name, glyphs, rtl in rows:
        i = ranks.index(rank)
        yield i, delays[i], word, name, glyphs, rtl
