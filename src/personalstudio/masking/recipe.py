"""Immutable source-space correction instructions. All points use display pixels."""

from typing import Annotated, Literal

from pydantic import Field, model_validator

from personalstudio.core.timebase import ContractModel
from personalstudio.media.contracts import Sha256

Coord = Annotated[int, Field(ge=0, le=8192)]
Point = tuple[Coord, Coord]
Index = Annotated[int, Field(ge=0, le=179)]
Polygon = Annotated[tuple[Point, ...], Field(min_length=3, max_length=128)]
Box = tuple[Coord, Coord, Coord, Coord]
Byte = Annotated[int, Field(ge=0, le=255)]
Radius = Annotated[int, Field(ge=0, le=12)]


def polygon_ok(points):
    if len(set(points)) != len(points):
        return False

    def side(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    if not sum(side((0, 0), p, points[i - 1]) for i, p in enumerate(points)):
        return False
    for i, b in enumerate(points):
        a = points[i - 1]
        for j in range(i + 2, len(points)):
            if i == 0 and j == len(points) - 1:
                continue
            c, d = points[j - 1], points[j]
            if any(
                max(a[k], b[k]) < min(c[k], d[k]) or max(c[k], d[k]) < min(a[k], b[k])
                for k in (0, 1)
            ):
                continue
            if side(a, b, c) * side(a, b, d) <= 0 and side(c, d, a) * side(c, d, b) <= 0:
                return False
    return True


class Outline(ContractModel):
    frame: Index
    points: Polygon

    @model_validator(mode="after")
    def valid(self):
        if not polygon_ok(self.points):
            raise ValueError("Outline is degenerate or crossed")
        return self


class Stroke(ContractModel):
    action: Literal["add", "subtract", "intersect", "protect", "exclude"]
    keys: tuple[Outline, ...] = Field(min_length=1, max_length=32)
    end: int = Field(ge=1, le=180)

    @model_validator(mode="after")
    def valid(self):
        if self.end <= self.keys[-1].frame or any(
            a.frame >= b.frame or len(a.points) != len(b.points)
            for a, b in zip(self.keys, self.keys[1:])
        ):
            raise ValueError("Use matching outlines on increasing frames before end")
        return self


class Anchor(ContractModel):
    frame: Index
    box: Box


class Edges(ContractModel):
    threshold: Byte = 128
    softness: Byte = 128
    feather: Radius = 0
    expand: int = Field(default=0, ge=-12, le=12)
    opening: Radius = 0
    closing: Radius = 0
    islands: int = Field(default=0, ge=0, le=15000)
    holes: int = Field(default=0, ge=0, le=15000)
    smooth: Radius = 0
    guided: Radius = 0
    spill: Byte = 0
    opacity: Byte = 255
    invert: bool = False
    temporal: Byte = 100


class MaskPlan(ContractModel):
    version: Literal[1] = 1
    provider: Literal[
        "person", "grabcut", "polygon", "alpha", "gray", "chroma", "point", "region", "propagate"
    ]
    profile: Literal["draft", "balanced", "high", "assisted"] = "balanced"
    start: int = Field(default=0, ge=0, le=3600)
    frames: int = Field(default=1, ge=1, le=180)
    cuts: tuple[Index, ...] = Field(default=(), max_length=64)
    box: Box | None = None
    polygon: Polygon | None = None
    anchors: tuple[Anchor, ...] = Field(default=(), max_length=32)
    corrections: tuple[Stroke, ...] = Field(default=(), max_length=32)
    edges: Edges = Edges()
    key: tuple[Byte, Byte, Byte] = (0, 255, 0)
    tolerance: Byte = 50
    softness: Byte = 70
    parent: Sha256 | None = None

    @model_validator(mode="after")
    def valid(self):
        if self.provider in ("grabcut", "point", "region", "propagate") and not (
            self.box or self.polygon
        ):
            raise ValueError("Select box or polygon")
        if self.provider == "polygon" and not self.polygon:
            raise ValueError("Missing polygon")
        if self.polygon and not polygon_ok(self.polygon):
            raise ValueError("Invalid outline")
        if self.anchors and self.provider not in ("point", "region", "propagate"):
            raise ValueError("Anchors need a tracker")
        for group in [self.cuts, tuple(a.frame for a in self.anchors)]:
            if tuple(sorted(set(group))) != group or any(f == 0 or f >= self.frames for f in group):
                raise ValueError("Invalid reset frame")
        if any(c.end > self.frames for c in self.corrections):
            raise ValueError("Correction exceeds range")
        if sum(len(c.keys) * len(c.keys[0].points) for c in self.corrections) > 4096:
            raise ValueError("Vertex budget")
        return self

    def check_geometry(self, w, h):
        for x, y, a, b in ([self.box] if self.box else []) + [k.box for k in self.anchors]:
            if a < 3 or b < 3 or x + a > w or y + b > h:
                raise ValueError("Rectangle outside frame")
        for poly in ([self.polygon] if self.polygon else []) + [
            o.points for c in self.corrections for o in c.keys
        ]:
            if any(x >= w or y >= h for x, y in poly):
                raise ValueError("Point outside display")
