"""Immutable voice recipes. Times use half-open 48 kHz sample ranges."""

from typing import Literal

from pydantic import Field, model_validator

from personalstudio.editorial.speech import Strict

RATE = 48000
ORDER = [
    "denoise",
    "repair, DC and clip gain",
    "high-pass, notches and tone",
    "de-ess",
    "phrase and track gain",
    "linked compressor",
    "region restore",
    "headroom stem",
    "loudness and peak guard",
]
TARGETS = {
    "natural": (-20.0, -2.0),
    "online": (-16.0, -1.5),
    "podcast": (-18.0, -2.0),
    "broadcast": (-23.0, -1.0),
    "stem": (-24.0, -6.0),
}


class Band(Strict):
    mode: Literal["highpass", "lowpass", "low", "high", "bell", "notch"]
    hz: float = Field(ge=16, le=21000)
    q: float = Field(default=0.707, ge=0.2, le=80)
    gain: float = Field(default=0, ge=-24, le=9)
    order: Literal[2, 4] = 2
    enabled: bool = True


class Span(Strict):
    start: int = Field(ge=0)
    end: int = Field(gt=0, le=300 * RATE)

    @model_validator(mode="after")
    def valid(self):
        if self.start >= self.end:
            raise ValueError("Empty interval")
        return self


class Edit(Span):
    action: Literal["restore", "gain", "breath", "plosive", "click"]
    db: float = Field(default=-4, ge=-18, le=12)

    @model_validator(mode="after")
    def limited(self):
        if self.action == "click" and self.end - self.start > 96:
            raise ValueError("Click exceeds 2 ms")
        if self.action in ("plosive", "breath") and self.db > 0:
            raise ValueError("Attenuation only")
        return self


class Compressor(Strict):
    threshold: float = Field(default=-21, ge=-50, le=0)
    ratio: float = Field(default=2, ge=1, le=8)
    knee: float = Field(default=6, ge=0, le=20)
    attack: float = Field(default=18, ge=2, le=200)
    release: float = Field(default=180, ge=25, le=1500)
    limit: float = Field(default=5, ge=0, le=12)
    makeup: float = Field(default=0, ge=0, le=6)
    mix: float = Field(default=1, ge=0, le=1)


class Ess(Strict):
    low: float = Field(default=4800, ge=2500, le=9000)
    high: float = Field(default=10500, ge=5000, le=16000)
    threshold: float = Field(default=-10, ge=-30, le=-1)
    reduction: float = Field(default=4, ge=0, le=9)
    attack: float = Field(default=5, ge=1, le=80)
    release: float = Field(default=70, ge=10, le=400)

    @model_validator(mode="after")
    def bounds(self):
        if self.high <= self.low:
            raise ValueError("Inverted detection band")
        return self


class Chain(Strict):
    bypass: bool = False
    adaptive: bool = True
    dc: bool = False
    highpass: float = Field(default=0, ge=0, le=180)
    hum: bool = True
    denoise: Literal["auto", "rnnoise", "wiener", "off"] = "auto"
    wet: float = Field(default=0.4, ge=0, le=1)
    noise: Span | None = None
    expand: float = Field(default=0, ge=0, le=8)
    tail: float = Field(default=0, ge=0, le=6)
    clicks: bool = False
    clip_db: float = Field(default=0, ge=-24, le=12)
    track_db: float = Field(default=0, ge=-24, le=12)
    channels_db: list[float] = Field(default_factory=list, max_length=2)
    eq: list[Band] = Field(default_factory=list, max_length=8)
    ess: Ess | None = None
    level: float = Field(default=0, ge=0, le=8)
    compressor: Compressor | None = None
    edits: list[Edit] = Field(default_factory=list, max_length=150)
    phrases: list[Span] = Field(default_factory=list, max_length=512)
    target: float | None = Field(default=None, ge=-36, le=-12)
    ceiling: float = Field(default=-2, ge=-12, le=-1)

    @model_validator(mode="after")
    def validate_parameters(self):
        if any(not -18 <= x <= 12 for x in self.channels_db):
            raise ValueError("Channel gain")
        if 0 < self.highpass < 20:
            raise ValueError("High-pass range")
        if self.noise and self.noise.end - self.noise.start < 9600:
            raise ValueError("Need 200 ms profile")
        for rows in [self.edits, self.phrases]:
            if any(a.end > b.start for a, b in zip(rows, rows[1:], strict=False)):
                raise ValueError("Unordered or overlapping intervals")
        if sum(max(0, b.gain) * (b.order // 2) for b in self.eq if b.enabled) > 15:
            raise ValueError("Excessive boost")
        return self


def tone(hz, gain, mode="bell"):
    return Band(mode=mode, hz=hz, gain=gain)


def profiles():
    return {
        "natural-clean": Chain(target=-20),
        "studio-podcast": Chain(
            highpass=65,
            eq=[tone(250, -1), tone(3100, 1.4)],
            level=4,
            compressor=Compressor(ratio=2.6, threshold=-23),
            ess=Ess(),
            target=-19.5,
        ),
        "warm-documentary": Chain(
            eq=[tone(185, 1.6, "low"), tone(450, -0.9)],
            level=2,
            compressor=Compressor(ratio=1.6),
            target=-20,
        ),
        "crisp-educational": Chain(
            highpass=70,
            eq=[tone(320, -1.5), tone(3400, 1.8), tone(9000, 0.7, "high")],
            ess=Ess(),
            level=3,
            target=-17,
        ),
        "premium-commercial": Chain(
            highpass=60,
            eq=[tone(145, 1), tone(2600, 1.2)],
            compressor=Compressor(threshold=-24, ratio=3, limit=6),
            ess=Ess(reduction=5),
            target=-16,
        ),
        "social-media-dialogue": Chain(
            highpass=85,
            level=4,
            compressor=Compressor(threshold=-25, ratio=3.2),
            target=-16,
            ceiling=-1.5,
        ),
        "mobile-recording-rescue": Chain(
            highpass=80,
            eq=[tone(3200, -1.5), tone(600, 1)],
            ess=Ess(),
            level=3,
            wet=0.5,
            target=-19,
        ),
        "noisy-room-rescue": Chain(
            denoise="rnnoise", wet=0.48, highpass=60, expand=2, tail=2, target=-20
        ),
        "interview-consistency": Chain(
            level=6, compressor=Compressor(ratio=1.7, limit=3), target=-20
        ),
        "minimal-restoration": Chain(adaptive=False, hum=False, denoise="off", wet=0),
    }
