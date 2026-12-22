"""Finite, bounded grade recipes. All frame spans are absolute, half open."""

from typing import Annotated, Literal

from pydantic import Field, model_validator

from personalstudio.editorial.speech import Strict
from personalstudio.mixing.models import Key, Label

Unit = Annotated[float, Field(ge=0, le=1)]
Signed = Annotated[float, Field(ge=-1, le=1)]
Frame = Annotated[int, Field(ge=0, le=5400)]
Pair = Annotated[list[Unit], Field(min_length=2, max_length=2)]
RGB = Annotated[list[Signed], Field(min_length=3, max_length=3)]
Rectangle = Annotated[list[Unit], Field(min_length=4, max_length=4)]
Line = Annotated[list[Pair], Field(max_length=24)]


class Interpretation(Strict):
    primaries: Literal["bt709"] = "bt709"
    matrix: Literal["bt709", "bt470bg", "smpte170m", "rgb"] = "bt709"
    transfer: Literal["bt709", "srgb"] = "bt709"
    range: Literal["limited", "full"] = "limited"
    reason: Label
    override: bool = False


class Source(Strict):
    kind: Literal["raw", "mix", "study", "asset"]
    id: Label
    sha: Key
    revision: Key | None = None
    mix_job: str | None = Field(default=None, pattern="^[0-9a-f]{32}$")
    assume: Interpretation | None = None
    camera: Literal["sdr", "log", "hdr", "unknown"] = "sdr"


class Primary(Strict):
    exposure: float = Field(default=0, ge=-3, le=3)
    offset: Signed = 0
    lift: Signed = 0
    gamma: float = Field(default=1, ge=0.45, le=2.2)
    gain: float = Field(default=1, ge=0.25, le=2)
    contrast: float = Field(default=1, ge=0, le=2)
    pivot: Unit = 0.42
    temperature: Signed = 0
    tint: Signed = 0
    balance: RGB = [0.0, 0.0, 0.0]
    saturation: float = Field(default=1, ge=0, le=2)
    vibrance: Signed = 0
    shadows: Signed = 0
    midtones: Signed = 0
    highlights: Signed = 0
    black: Signed = 0
    white: Signed = 0
    low: RGB = [0.0, 0.0, 0.0]
    mid: RGB = [0.0, 0.0, 0.0]
    high: RGB = [0.0, 0.0, 0.0]
    roll: Unit = 0
    desaturate: Unit = 0


class Curves(Strict):
    master: Line = []
    red: Line = []
    green: Line = []
    blue: Line = []
    luma: Line = []
    hue_hue: Line = []
    hue_sat: Line = []
    hue_luma: Line = []
    luma_sat: Line = []

    @model_validator(mode="after")
    def knots(self):
        for k, line in self.model_dump().items():
            if not line:
                continue
            if len(line) < 2 or any(x[0] >= y[0] for x, y in zip(line, line[1:], strict=False)):
                raise ValueError("Ordered knots required")
            if k.startswith("hue_"):
                if line[-1][0] >= 1:
                    raise ValueError("Cyclic knots must be in [0,1)")
            elif line[0][0] != 0 or line[-1][0] != 1:
                raise ValueError("Cover the unit interval")
            elif k != "luma_sat" and any(x[1] > y[1] for x, y in zip(line, line[1:], strict=False)):
                raise ValueError("Use a monotone tonal curve")
        return self


class Keyframe(Strict):
    at: Frame
    center: Pair
    scale: float = Field(default=1, ge=0.2, le=4)
    confidence: Unit = 1
    lost: bool = False


def ordered(points):
    if any(a.at >= b.at for a, b in zip(points, points[1:], strict=False)):
        raise ValueError("Order keyframes strictly")


class Window(Strict):
    shape: Literal["ellipse", "rectangle", "polygon", "matte"] = "ellipse"
    center: Pair = [0.5, 0.5]
    radius: Pair = [0.25, 0.25]
    polygon: list[Pair] = Field(default_factory=list, max_length=80)
    feather: float = Field(default=0.025, ge=0, le=0.2)
    invert: bool = False
    exclude: bool = False
    keys: list[Keyframe] = Field(default_factory=list, max_length=600)
    min_confidence: Unit = 0.1
    matte: list[Key] = Field(default_factory=list, max_length=300)

    @model_validator(mode="after")
    def valid(self):
        ordered(self.keys)
        if (
            min(self.radius) == 0
            or (self.shape == "polygon" and len(self.polygon) < 3)
            or (self.shape == "matte") != bool(self.matte)
            or (self.keys and self.shape == "matte")
        ):
            raise ValueError("Invalid window")
        return self


class Qualifier(Strict):
    hue: float = Field(default=30, ge=0, lt=360)
    width: float = Field(default=180, ge=0, le=180)
    sat: Pair = [0.0, 1.0]
    luma: Pair = [0.0, 1.0]
    soft: Unit = 0.06

    @model_validator(mode="after")
    def order(self):
        if any(a > b for a, b in (self.sat, self.luma)):
            raise ValueError("Qualification bounds")
        return self


class Region(Strict):
    role: Literal["adjust", "skin", "protect"] = "adjust"
    windows: list[Window] = Field(min_length=1, max_length=8)
    combine: Literal["union", "intersection"] = "union"
    qualifier: Qualifier | None = None
    strength: Unit = 1
    primary: Primary = Primary()
    rotate: float = Field(default=0, ge=-180, le=180)
    name: Label = "window"


class Range(Strict):
    start: Frame
    end: Frame

    @model_validator(mode="after")
    def valid(self):
        if self.start >= self.end:
            raise ValueError("Empty range")
        return self


class Shot(Range):
    primary: Primary = Primary()
    bypass: bool = False
    related: Label | None = None
    steady: bool = False
    protected: list[Frame] = Field(default_factory=list, max_length=100)


class Point(Strict):
    at: Frame
    stops: float = Field(ge=-2, le=2)


class Table(Strict):
    sha: Key
    input_space: Literal["bt709"]
    output_space: Literal["bt709"]
    strength: Unit = 1
    bypass: bool = False


class Finish(Strict):
    vignette: Unit = 0
    grain: Unit = 0
    bloom: Unit = 0
    halation: Unit = 0
    seed: int = Field(default=17, ge=0, le=100000)


class Grade(Strict):
    source: Primary = Primary()
    group: Primary = Primary()
    shots: list[Shot] = Field(default_factory=list, max_length=120)
    regions: list[Region] = Field(default_factory=list, max_length=12)
    exposure: list[Point] = Field(default_factory=list, max_length=120)
    look: Primary = Primary()
    strength: Unit = 1
    curves: Curves = Curves()
    lut: Table | None = None
    finish: Finish = Finish()
    bypass: bool = False
    protect_graphics: bool = True
    existing_effects: list[Literal["grain", "bloom", "halation", "vignette"]] = []

    @model_validator(mode="after")
    def valid(self):
        ordered(self.exposure)
        if any(a.end > b.start for a, b in zip(self.shots, self.shots[1:], strict=False)):
            raise ValueError("Conflicting shots")
        if any(getattr(self.finish, k) for k in self.existing_effects):
            raise ValueError("Duplicate finish")
        if sum(len(w.matte) for r in self.regions for w in r.windows) > 600:
            raise ValueError("Matte budget")
        return self


class Review(Strict):
    source: Source
    grade: Grade = Grade()
    quality: Literal["draft", "balanced", "high"] = "balanced"
    interval: Range | None = None
    still: Frame = 0
    patch: Rectangle | None = None
    intent: Literal["normal", "night", "sunset", "backlit", "product", "stage", "monochrome"] = (
        "normal"
    )

    @model_validator(mode="after")
    def valid(self):
        if self.patch:
            x, y, u, v = self.patch
            if x >= u or y >= v:
                raise ValueError("Select an interior patch")
        if self.interval and not self.interval.start <= self.still < self.interval.end:
            raise ValueError("Select a frame in range")
        return self
