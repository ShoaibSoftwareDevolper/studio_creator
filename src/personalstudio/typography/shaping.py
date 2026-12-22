"""HarfBuzz clusters are Unicode scalar offsets. Coordinates are in design pixels."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import skia
import uharfbuzz as hb

from .errors import require


@dataclass(frozen=True)
class Glyph:
    gid: int
    start: int
    end: int
    x: float
    y: float
    advance: float
    ink: tuple[float, float, float, float]


@lru_cache(maxsize=8)
def face(name):
    import re

    require(re.fullmatch(r"[0-9a-f]{64}\.ttf", name), "FONT_MISSING")
    path = Path("bundle/public") / name
    require(
        path.is_file() and not path.is_symlink() and path.stat().st_size <= 16 * 1024**2,
        "FONT_MISSING",
    )
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() + ".ttf" == name, "FONT_CHANGED")
    result = hb.Face(raw)
    require(result.glyph_count and not result.axis_infos, "FEATURE_UNSUPPORTED")
    return result


@lru_cache(maxsize=128)
def shape(name, size, content, direction, language, script, features):
    font = hb.Font(face(name))
    font.scale = (size * 64,) * 2
    buf = hb.Buffer()
    buf.add_codepoints(list(map(ord, content)))
    buf.direction = direction
    buf.language = language
    if script != "auto":
        buf.script = script
    buf.guess_segment_properties()
    hb.shape(font, buf, {f.lstrip("-"): not f.startswith("-") for f in features})
    records = buf.glyph_infos
    boundaries = sorted({r.cluster for r in records} | {len(content)})
    ends = dict(zip(boundaries, boundaries[1:], strict=False))
    glyphs = []
    x = 0
    for g, p in zip(records, buf.glyph_positions, strict=True):
        if not g.codepoint:
            from .errors import TypeFailure

            raise TypeFailure("GLYPH_MISSING")
        left = x + p.x_offset / 64
        top = -p.y_offset / 64
        e = font.get_glyph_extents(g.codepoint)
        require(e is not None, "SHAPING_FAILED")
        xmin = left + e.x_bearing / 64
        t = top - e.y_bearing / 64
        glyphs.append(
            Glyph(
                g.codepoint,
                g.cluster,
                ends[g.cluster],
                left,
                top,
                p.x_advance / 64,
                (xmin, t, xmin + e.width / 64, t - e.height / 64),
            )
        )
        x += p.x_advance / 64
    return tuple(glyphs), x


def blob(ft, size, glyphs):
    font = skia.Font(ft, size)
    font.setLinearMetrics(True)
    font.setSubpixel(True)
    font.setHinting(skia.FontHinting.kNone)
    builder = skia.TextBlobBuilder()
    builder.allocRunPos(font, [g.gid for g in glyphs], [skia.Point(g.x, g.y) for g in glyphs])
    return builder.make()
