"""Strict declarative data only. All rectangles use normalized x,y,width,height."""

import re
from fractions import Fraction
from typing import Annotated, Literal, Self

from pydantic import Field, field_validator, model_validator

from personalstudio.assets.models import Model, Requirement, Scope, Tags, Text, safe
from personalstudio.core.errors import StudioError
from personalstudio.media.contracts import Sha256


class CreationError(StudioError):
    def __init__(self, code, message):
        self.code = "CREATION_" + code
        super().__init__(
            message,
            operation="creation",
            next_step="Check current coverage, scope, recipe bounds, original bytes and review evidence.",
        )


def ensure(ok, code="VALIDATION_FAILED", message="Check the asset and requirement"):
    if not ok:
        raise CreationError(code, message)


Unit = Annotated[float, Field(ge=0, le=1)]
Color = Annotated[str, Field(pattern="^#[0-9A-Fa-f]{6}$")]
Name = Annotated[str, Field(pattern="^[a-z][a-z0-9-]{0,39}$")]
Rect = list[Unit]
Method = Literal[
    "procedural", "photo", "collage", "adapt", "native", "external", "reuse", "defer", "unresolved"
]


def public_notes(value):
    from personalstudio.core.logging import redact

    if isinstance(value, dict):
        for k, v in value.items():
            public_notes(k)
            public_notes(v)
    elif isinstance(value, list):
        for v in value:
            public_notes(v)
    elif isinstance(value, str) and (
        redact(value) != value or re.search(r"(?i)https?://|[?&](sig|key|signature)=", value)
    ):
        raise ValueError("Do not persist credentials or signed links")
    return value


class Binding(Model):
    catalog_id: Sha256
    sha256: Sha256


class Plan(Model):
    schema_version: Literal[1] = 1
    domain: str
    scope: Scope
    requirement_id: Sha256
    requirement: Requirement
    evidence: dict
    method: Method
    rationale: Text
    inputs: Tags = []
    unresolved: Tags = []
    cost: Literal["free-only"] = "free-only"
    useful_width: int = Field(default=1, ge=1, le=4096)
    useful_height: int = Field(default=1, ge=1, le=4096)
    layering: Text = "flattened still"

    @model_validator(mode="after")
    def sanitized(self):
        public_notes(self.model_dump())
        return self


def rect(v):
    return (
        len(v) == 4
        and v[2] > 0
        and v[3] > 0
        and v[0] + v[2] <= 1.000001
        and v[1] + v[3] <= 1.000001
    )


class Layer(Model):
    name: Name
    op: Literal[
        "paper",
        "metal",
        "atmosphere",
        "glass",
        "seal",
        "chart",
        "image",
        "path",
        "panel",
        "spot",
        "halftone",
        "ledger",
        "line",
    ]
    role: Literal[
        "background", "foreground", "subject", "texture", "accent", "highlight", "matte", "shadow"
    ] = "subject"
    motion: Text = "hold"
    box: Rect = [0.0, 0.0, 1.0, 1.0]
    crop: Rect = [0.0, 0.0, 1.0, 1.0]
    parent: Binding | None = None
    matte: Binding | None = None
    fit: Literal["cover", "contain"] = "cover"
    mask: Literal["none", "round", "oval", "tear"] = "none"
    color: Color = "#172631"
    light: Color = "#edc386"
    opacity: Unit = 1.0
    intensity: Unit = 0.5
    roughness: Unit = 0.5
    direction: float = Field(default=0, ge=-360, le=360)
    density: int = Field(default=35, ge=3, le=150)
    rotation: float = Field(default=0, ge=-180, le=180)
    contrast: float = Field(default=1, ge=0.1, le=2)
    gain: float = Field(default=1, ge=0.1, le=2)
    blur: float = Field(default=0, ge=0, le=40)
    shadow: Literal["none", "cast", "contact", "ambient"] = "none"
    shadow_opacity: Unit = 0.55
    softness: float = Field(default=15, ge=0.5, le=50)
    offset: list[float] = Field(default=[12.0, 22.0], min_length=2, max_length=2)
    points: list[list[Unit]] = Field(default=[], max_length=128)
    quad: list[list[Unit]] = Field(default=[], max_length=4)
    values: list[Unit] = Field(default=[], max_length=128)
    allow_clip: bool = False

    @model_validator(mode="after")
    def check(self) -> Self:
        if not rect(self.box) or not rect(self.crop) or max(map(abs, self.offset)) > 200:
            raise ValueError("invalid bounds")
        if self.role == "shadow" and self.shadow != "none":
            raise ValueError("Shadow on shadow")
        if (self.op == "image") != bool(self.parent):
            raise ValueError("only image operations take a parent")
        if self.op == "chart" and len(self.values) < 3:
            raise ValueError("supply illustrative series")
        if self.op in ("line", "path") and len(self.points) < (2 if self.op == "line" else 3):
            raise ValueError("supply geometry")
        if any(len(p) != 2 for p in self.points + self.quad):
            raise ValueError("invalid point")
        if self.quad:
            if len(self.quad) != 4 or self.rotation:
                raise ValueError("use either clockwise corners or rotation")
            for i, c in enumerate(self.quad):
                a, b = self.quad[i - 2], self.quad[i - 1]
                if (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]) < 0.0001:
                    raise ValueError("degenerate quadrilateral")
        return self


class Recipe(Model):
    schema_version: Literal[1] = 1
    generator: Literal["skia-cpu-v1"] = "skia-cpu-v1"
    id: Name
    requirement_id: Sha256
    scope: Scope
    usage: Text
    folder: Literal["Graphics", "Textures", "Backgrounds", "Collages", "Cutouts", "Overlays"] = (
        "Graphics"
    )
    format: Literal["PNG"] = "PNG"
    working: Literal["linear-srgb"] = "linear-srgb"
    alpha: Literal["straight"] = "straight"
    width: int = Field(ge=64, le=4096)
    height: int = Field(ge=64, le=4096)
    seed: int = Field(ge=0, lt=2**32)
    supersample: Literal[1, 2] = 1
    layers: list[Layer] = Field(min_length=1, max_length=16)
    export_layers: bool = False
    focal: list[Unit] = Field(default=[0.7, 0.45], min_length=2, max_length=2)
    negative_space: Rect | None = None

    @model_validator(mode="after")
    def bounds(self) -> Self:
        public_notes(self.model_dump())
        if self.negative_space and not rect(self.negative_space):
            raise ValueError("invalid negative space")
        n = self.width * self.height
        if (
            n * self.supersample**2 > 8_847_360
            or n * (len(self.layers) * 2 + 1 if self.export_layers else 1) > 68_000_000
        ):
            raise ValueError("pixel budget")
        if len(set(x.name for x in self.layers)) != len(self.layers):
            raise ValueError("duplicate layer name")
        for layer in self.layers:
            if min(self.width * layer.box[2], self.height * layer.box[3]) < 2:
                raise ValueError("empty layer")
        return self


class Review(Model):
    @field_validator("inspected", mode="before")
    @classmethod
    def boolean(cls, v):
        if v is not True:
            raise ValueError("Record actual inspection")
        return v

    candidate: Sha256
    inspected: Literal[True]
    verdict: Literal["revise", "accept_fixture", "accept_candidate", "unresolved"]
    observations: Text
    limitations: Text
    next_action: Text
    tags: Tags = []

    @model_validator(mode="after")
    def plain(self):
        for v in [self.observations, self.limitations, self.next_action, *self.tags]:
            if safe(v) != v or re.search(r"https?://", v, re.I):
                raise ValueError("use safe plain notes")
        return self


def dimensions(plan, w, h):
    q = plan.requirement
    ensure(
        q.category in (None, "image")
        and w >= (q.min_width or 1)
        and h >= (q.min_height or 1)
        and (
            not q.aspect
            or q.aspect == ("portrait" if w < h else "landscape" if w > h else "square")
        )
        and (not q.ratio or Fraction(q.ratio) == Fraction(w, h))
        and w <= 4096
        and h <= 4096
        and w * h <= 8847360
        and w >= plan.useful_width
        and h >= plan.useful_height,
        "REQUIREMENT_INVALID",
        "Output dimensions or category cannot satisfy the brief",
    )


def estimate(recipe, source_pixels=0):
    ensure(type(source_pixels) is int and 0 <= source_pixels <= 24_000_000, "LIMIT_EXCEEDED")
    px = recipe.width * recipe.height * recipe.supersample**2
    peak = 160 * 1024**2 + px * 112 + source_pixels * 20
    ensure(peak <= 4 * 1024**3, "LIMIT_EXCEEDED")
    return peak
