"""Bounded, fixed routing. All offsets are half-open output samples at 48 kHz."""

from fractions import Fraction
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import Field, model_validator

from personalstudio.editorial.speech import Strict
from personalstudio.voice.models import Span

RATE = 48000
MAX = RATE * 180
Key = Annotated[str, Field(pattern="^[a-f0-9]{64}$")]
Label = Annotated[str, Field(min_length=1, max_length=200)]
Words = Annotated[list[Label], Field(max_length=24)]
Time = Annotated[int, Field(ge=0, le=MAX)]
Kind = Literal["music", "sfx", "ambience", "reference"]
Route = Literal["music", "sfx", "ambience"]


def frame(index, fps):
    return round(Fraction(index * RATE, 1) / Fraction(fps))


class Track(Strict):
    name: Label
    artist: Label | None = None
    kind: Kind = "music"
    qualities: Words = []
    vocals: Literal["instrumental", "vocal", "unknown"] = "unknown"
    source: Label | None = None
    license: Label | None = None
    credit: Label | None = None
    reason: Label | None = None
    availability: Literal["research", "manual", "direct", "local"] = "research"
    description: Label | None = None
    decision: Literal["review", "selected", "rejected"] = "review"
    previous_uses: int = Field(default=0, ge=0, le=10000)
    group: Label | None = None
    strength: float = Field(default=0.5, ge=0, le=1)

    @model_validator(mode="after")
    def public(self):
        if self.source:
            u = urlsplit(self.source)
            if (
                u.scheme != "https"
                or not u.hostname
                or u.username is not None
                or u.query
                or u.fragment
                or any(c.isspace() for c in self.source)
            ):
                raise ValueError("Use a public HTTPS credit page without credentials or query")
        return self


class Brief(Strict):
    topic: Label
    emotion: Label
    audience: Label = "general"
    rhythm: Label = "measured"
    density: float = Field(default=0.35, ge=0, le=1)
    energy: float = Field(default=0.45, ge=0, le=1)
    speech: float = Field(default=0.65, ge=0, le=1)
    instruments: Words = []
    exclude: Words = []
    vocals: Literal["instrumental", "vocal", "unknown"] = "instrumental"
    seconds: float = Field(gt=0, le=180)
    bpm: float | None = Field(default=None, ge=35, le=240)
    sections: int = Field(default=1, ge=1, le=32)
    reference: Key | None = None


class Point(Strict):
    at: Time
    value: float = Field(ge=-90, le=12)
    curve: Literal["linear", "smooth", "hold"] = "smooth"


class Controls(Strict):
    db: float = Field(default=0, ge=-90, le=12)
    pan: float = Field(default=0, ge=-1, le=1)
    gain: list[Point] = Field(default_factory=list, max_length=256)
    move: list[Point] = Field(default_factory=list, max_length=256)
    mute: bool = False
    solo: bool = False
    bypass: bool = False

    @model_validator(mode="after")
    def automation(self):
        for points in (self.gain, self.move):
            if any(a.at >= b.at for a, b in zip(points, points[1:], strict=False)):
                raise ValueError("Automation must increase")
        if any(abs(p.value) > 1 for p in self.move):
            raise ValueError("Pan range")
        return self


class Cue(Controls):
    id: Label
    asset: Key
    route: Route = "music"
    start: int = Field(ge=-2 * RATE, lt=MAX)
    length: int = Field(ge=2, le=MAX)
    offset: Time = 0
    fade_in: Time = 480
    fade_out: Time = 2400
    law: Literal["power", "linear", "smooth"] = "power"
    event: Label | None = None

    @model_validator(mode="after")
    def bounds(self):
        if (
            self.fade_in + self.fade_out > self.length
            or self.start + self.length <= 0
            or any(p.at >= self.length for p in self.gain + self.move)
        ):
            raise ValueError("Cue bounds")
        return self


class Override(Span):
    amount: float = Field(ge=0, le=30)


class Duck(Strict):
    mode: Literal["static", "sidechain", "speech"] = "speech"
    threshold: float = Field(default=-42, ge=-80, le=-12)
    depth: float = Field(default=10, ge=0, le=30)
    floor: float = Field(default=-18, ge=-48, le=0)
    ahead: int = Field(default=120, ge=0, le=500)
    attack: int = Field(default=65, ge=5, le=800)
    hold: int = Field(default=310, ge=0, le=1200)
    release: int = Field(default=370, ge=30, le=2500)
    mid_cut: float = Field(default=0, ge=0, le=4)
    protect_fx: float = Field(default=4, ge=0, le=12)
    overrides: list[Override] = Field(default_factory=list, max_length=64)

    @model_validator(mode="after")
    def bounds(self):
        if any(a.end > b.start for a, b in zip(self.overrides, self.overrides[1:], strict=False)):
            raise ValueError("Overlapping overrides")
        return self


class Event(Strict):
    id: Label
    at: Time
    kind: Literal[
        "title",
        "number",
        "chart",
        "camera",
        "product",
        "layer",
        "object",
        "image",
        "transition",
        "cut",
        "text",
    ]
    priority: int = Field(default=1, ge=0, le=5)
    source: Label = "authored"


class Mix(Strict):
    samples: int = Field(ge=480, le=MAX)
    cues: list[Cue] = Field(default_factory=list, max_length=128)
    dialogue: Controls = Controls()
    music: Controls = Controls()
    sfx: Controls = Controls()
    ambience: Controls = Controls()
    master: Controls = Controls()
    duck: Duck = Duck()
    events: list[Event] = Field(default_factory=list, max_length=256)
    channels: Literal[1, 2] = 2
    target: float | None = Field(default=-19, ge=-32, le=-14)
    ceiling: float = Field(default=-2, ge=-12, le=-1)

    @model_validator(mode="after")
    def bounds(self):
        for c in (self.dialogue, self.music, self.sfx, self.ambience, self.master):
            if any(p.at >= self.samples for p in c.move + c.gain):
                raise ValueError("Point past picture")
        if (
            self.dialogue.pan
            or self.dialogue.move
            or self.master.pan
            or self.master.move
            or self.master.solo
        ):
            raise ValueError("Keep dialogue centered")
        for group in [self.cues, self.events]:
            if len(set(a.id for a in group)) != len(group):
                raise ValueError("Duplicate ID")
        if any(e.at >= self.samples for e in self.events) or any(
            e.end > self.samples for e in self.duck.overrides
        ):
            raise ValueError("Event beyond programme")
        for c in self.cues:
            if c.start >= self.samples or c.start + c.length > self.samples:
                raise ValueError("Trim cue to picture")
            if sum(e.start <= c.start < e.start + e.length for e in self.cues) > 8:
                raise ValueError("Excess overlap")
        return self


EFFECTS = (
    "air",
    "directional",
    "reverse",
    "impact",
    "bass",
    "data",
    "counter",
    "interface",
    "rise",
    "fall",
    "shimmer",
    "atmosphere",
    "paper",
    "room",
    "deep",
    "camera",
    "transition",
    "environment",
    "fast",
    "cinematic",
)
BEDS = ("still", "pulse", "ledger", "glass")


class Synth(Strict):
    style: Label
    seed: int = Field(default=16, ge=0, le=100000)
    bpm: float = Field(default=112, ge=48, le=184)
    notes: list[int] = Field(default=[50, 53, 57, 60, 62, 65, 69], min_length=4, max_length=16)
    seconds: float | None = Field(default=None, ge=0.06, le=65)
    decay: float = Field(default=0.48, ge=0.04, le=3)
    peak: float = Field(default=-12, ge=-38, le=-8)

    @model_validator(mode="after")
    def limits(self):
        if self.style not in EFFECTS + BEDS or any(n < 30 or n > 88 for n in self.notes):
            raise ValueError("Unknown style or note")
        if self.style in EFFECTS and (self.seconds or 1) > 9:
            raise ValueError("SFX cap")
        return self
