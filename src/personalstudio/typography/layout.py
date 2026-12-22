"""Paragraph-aware line layout. No persistent cache of client text."""

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import groupby, pairwise

import uharfbuzz as hb
from fontTools.unicodedata import script

from .errors import TypeFailure, require
from .shaping import Glyph, face, shape
from .unicode import boundaries, runs


@dataclass(frozen=True)
class Run:
    name: str
    script: str
    direction: str
    start: int
    end: int
    glyphs: tuple[Glyph, ...]
    ascent: float
    descent: float
    gap: float


@dataclass(frozen=True)
class Line:
    runs: tuple[Run, ...]
    width: float
    rtl: bool
    baseline: float
    ink: tuple[float, float, float, float]


@dataclass(frozen=True)
class Layout:
    size: int
    lines: tuple[Line, ...]
    bounds: tuple[float, float, float, float]


def union(boxes):
    xmin, t, r, b = zip(*boxes, strict=True)
    return min(xmin), min(t), max(r), max(b)


def offset(rect, x, y):
    xmin, t, r, b = rect
    return xmin + x, t + y, r + x, b + y


def shifted(g, x, y, base):
    return replace(
        g, start=g.start + base, end=g.end + base, x=g.x + x, y=g.y + y, ink=offset(g.ink, x, y)
    )


def items(text, a, b, direction):
    # Resolve weak script spans within a UBA run, never through a grapheme.
    points = boundaries(text)
    require(a in points and b in points, "DIRECTION_INVALID")
    spans = []
    previous = None
    for i, j in pairwise(p for p in points if a <= p <= b):
        tags = {script(c) for c in text[i:j]} - {"Zyyy", "Zinh"}
        require(len(tags) <= 1 and tags <= {"Latn", "Arab", "Deva"}, "SCRIPT_UNSUPPORTED")
        if text[i:j] in "()[]{}":
            # Mirrored punctuation can require the explicit Latin fallback even
            # when the adjacent joining run must use Naskh.
            spans.append((i, j, "Latn"))
            continue
        tag = next(iter(tags), previous)
        if tag:
            previous = tag
        spans.append((i, j, tag))
    previous = next((s for _, _, s in spans if s), "Latn")
    result = []
    for tag, part in groupby(spans, lambda row: row[2] or previous):
        group = list(part)
        result.append((group[0][0], group[-1][1], tag))
    return result[::-1] if direction == "rtl" else result


def make_run(t, names, size, chunk, tag, direction, base, x):
    style = t.typeset
    require(
        style.script in ("auto", tag) or not any(c.isalpha() for c in chunk), "SCRIPT_UNSUPPORTED"
    )
    require(not t.tracking or tag == "Latn", "FEATURE_UNSUPPORTED")
    for name in names:
        try:
            glyphs, width = shape(name, size, chunk, direction, t.language, tag, style.features)
            break
        except TypeFailure as exc:
            if exc.code != "TYPOGRAPHY_GLYPH_MISSING":
                raise
    else:
        raise TypeFailure("GLYPH_MISSING")
    font = hb.Font(face(name))
    font.scale = (size * 64,) * 2
    metrics = font.get_font_extents(direction)
    result = []
    for i, g in enumerate(glyphs):
        if i and g.start != glyphs[i - 1].start:
            x += t.tracking
        result.append(shifted(g, x, 0, base))
    return Run(
        name,
        tag,
        direction,
        base,
        base + len(chunk),
        tuple(result),
        metrics.ascender / 64,
        -metrics.descender / 64,
        metrics.line_gap / 64,
    ), x + width


def measure_line(t, names, size, para, base, a, b):
    rtl, order = runs(para, a, b, t.direction)
    x = 0
    shaped = []
    for lo, hi, direction in order:
        for i, j, tag in items(para, lo, hi, direction):
            run, x = make_run(t, names, size, para[i:j], tag, direction, base + i, x)
            shaped.append(run)
    boxes = [g.ink for r in shaped for g in r.glyphs if g.ink[2] > g.ink[0]]
    require(boxes, "LAYOUT_OVERFLOW")
    return Line(tuple(shaped), x, rtl, 0, union(boxes))


def extent(line, t):
    xmin, y, r, b = line.ink
    style = t.typeset
    if style.underline:
        b = max(b, t.size * 0.14)
    if style.shadow:
        _, dx, dy = style.shadow
        xmin, y, r, b = union([(xmin, y, r, b), offset(line.ink, dx, dy)])
    pad = 2 + style.stroke_width / 2
    if style.accents:
        pad += max(
            (m.scale - 1000) / 2000 * max(r - xmin, b - y) + (6 if m.background else 0)
            for m in style.accents
        )
    return min(xmin - pad, 0), y - pad, max(r + pad, line.width), b + pad


def wrap(t, names, size):
    style = t.typeset
    base = 0
    y = 0
    count = 0
    for para in t.content.split("\n"):
        require(para.strip(), "LAYOUT_OVERFLOW")
        breaks = boundaries(para, "line")[1:] if style.wrap else (len(para),)
        require(len(breaks) <= 96, "RESOURCE_BLOCKED")
        start = 0
        while start < len(para):
            count += 1
            require(count <= style.lines, "LAYOUT_OVERFLOW")
            best = None
            for stop in breaks:
                if stop <= start:
                    continue
                end = stop
                if stop < len(para):
                    while end > start and para[end - 1] == " ":
                        end -= 1
                if end <= start:
                    continue
                line = measure_line(t, names, size, para, base, start, end)
                xmin, top, r, b = extent(line, t)
                if r - xmin > t.box[0]:
                    break
                best = (line, stop, (xmin, top, r, b))
            require(best, "LAYOUT_OVERFLOW")
            line, start, (xmin, top, r, b) = best
            spare = t.box[0] - (r - xmin)
            x = -xmin + (
                spare / 2 if t.align == "center" else spare if (t.align == "end") != line.rtl else 0
            )
            if style.counter:
                x = t.box[0] - line.width - size * 0.2
                require(x + xmin >= 0 and x + r <= t.box[0], "LAYOUT_OVERFLOW")
            yield line, x, y, offset((xmin, top, r, b), x, y)
            y += t.line_height
        base += len(para) + 1
        y += style.paragraph_gap


def arrange(t, names, size):
    style = t.typeset
    rows = list(wrap(t, names, size))
    for a, b in pairwise(rows):
        require(a[3][3] <= b[3][1], "LAYOUT_OVERFLOW")
    rect = union([row[3] for row in rows])
    dy = style.baseline
    if dy is None:
        dy = (
            -rect[1]
            + (t.box[1] - (rect[3] - rect[1]))
            * {"top": 0, "middle": 0.5, "bottom": 1}[style.valign]
        )
    require(rect[1] + dy >= 0 and rect[3] + dy <= t.box[1], "LAYOUT_OVERFLOW")
    lines = []
    for line, x, y, _ in rows:
        y += dy
        translated = tuple(
            replace(run, glyphs=tuple(shifted(g, x, y, 0) for g in run.glyphs)) for run in line.runs
        )
        lines.append(replace(line, runs=translated, baseline=y, ink=offset(line.ink, x, y)))
    return Layout(size, tuple(lines), offset(rect, 0, dy))


@lru_cache(maxsize=32)
def layout(t, names):
    for size in range(t.size, (t.typeset.minimum or t.size) - 1, -1):
        try:
            return arrange(t, names, size)
        except TypeFailure as exc:
            if exc.code != "TYPOGRAPHY_LAYOUT_OVERFLOW":
                raise
    raise TypeFailure("LAYOUT_OVERFLOW")
