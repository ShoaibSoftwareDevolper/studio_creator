"""Canonical project meaning. All nested sequences are immutable."""

from typing import Annotated, Literal

from pydantic import Field, model_validator

from personalstudio.contracts.renderer import RenderColorPolicy, Resolution
from personalstudio.core.errors import StudioError
from personalstudio.core.timebase import (
    ContractModel,
    FrameRange,
    FrameRate,
    NonNegativeInt,
    PositiveInt,
    Rational,
    TimeBase,
)
from personalstudio.media.contracts import ColorMetadata, RelativePath, SafeSmallInt, Sha256
from personalstudio.media.contracts import Identifier as ID
from personalstudio.scene.models import Curve, SceneGraph, Transform, Version


class TimelineError(StudioError):
    def __init__(self, code, message, **details):
        self.code = code
        super().__init__(
            message,
            operation="timeline",
            details=details,
            next_step="Check the named entity, source evidence and current revision before retrying.",
        )


def require(test, code, entity):
    if not test:
        raise TimelineError(code, code.replace("_", " ").capitalize(), entity=entity)


ZERO = Rational(num=0, den=1)
AUDIO = ("dialogue", "voiceover", "music", "ambience", "sfx")
VOICE = ("dialogue", "voiceover")
PROFILES = ("voice", "simple", "final")
Profile = Literal["voice", "simple", "final"]
SDR = RenderColorPolicy(
    working_space="bt709",
    working_transfer="linear",
    compositing_domain="linear",
    linear_light_required=True,
    output=ColorMetadata(
        primaries="bt709",
        transfer="bt709",
        matrix="bt709",
        range="limited",
        pixel_format="yuv420p",
        alpha="none",
    ),
)


# Explicit opt-in for encoded display graphics. Existing SDR stays linear.
BROWSER_SDR = SDR.model_copy(
    update=dict(working_transfer="srgb", compositing_domain="encoded", linear_light_required=False)
)


class Settings(ContractModel):
    duration: PositiveInt
    fps: FrameRate
    resolution: Resolution = Resolution(width=1920, height=1080)
    sample_rate: Literal[44100, 48000, 96000] = 48000
    color: RenderColorPolicy = SDR
    intermediate_alpha: Literal["premultiplied"] = "premultiplied"
    profiles: tuple[Literal["voice"], Literal["simple"], Literal["final"]] = PROFILES

    @model_validator(mode="after")
    def limits(self):
        if (
            self.color not in (SDR, BROWSER_SDR)
            or self.resolution.width % 2
            or self.resolution.height % 2
        ):
            raise ValueError("Expected SDR plan with even dimensions")
        if not 1 <= self.fps.fraction <= 240 or self.duration / self.fps.fraction > 86400:
            raise ValueError("Outside one day or 1–240 fps")
        return self


class Binding(ContractModel):
    schema_version: Version = 1
    id: ID
    media_id: Annotated[str, Field(pattern=r"^media:[0-9a-f]{64}$")]
    acquisition_id: ID
    ingestion_id: Sha256
    project_id: ID
    role: Literal["Raw", "References", "Assets"]
    path: RelativePath
    sha256: Sha256
    manifest: RelativePath
    manifest_hash: Sha256
    index_hash: Sha256
    stream: SafeSmallInt
    kind: Literal["audio", "video"]
    origin: Rational
    time_base: TimeBase
    first: Rational
    limit: Rational
    terminal_known: bool
    sample_rate: int | None = Field(default=None, gt=0, le=768000)
    layout: str | None = Field(default=None, max_length=128)
    color: ColorMetadata
    authority: Literal["original"] = "original"

    @model_validator(mode="after")
    def clock(self):
        if (
            self.media_id != "media:" + self.sha256
            or self.first.num < 0
            or self.limit.fraction <= self.first.fraction
            or (self.kind == "audio") != (self.sample_rate is not None)
        ):
            raise ValueError("Invalid source identity or clock")
        return self


class Asset(ContractModel):
    id: ID
    kind: Literal["font", "image", "matte"]
    path: RelativePath
    sha256: Sha256
    provenance: ID


class Track(ContractModel):
    id: ID
    role: Literal[
        "primary",
        "secondary",
        "broll",
        "graphics",
        "typography",
        "captions",
        "overlay",
        "dialogue",
        "voiceover",
        "music",
        "ambience",
        "sfx",
    ]
    enabled: bool = True
    visible: bool = True
    mute: bool = False
    overlap: bool = False
    clean_requested: bool = False

    @model_validator(mode="after")
    def flags(self):
        if (
            (self.role == "primary" and self.overlap)
            or (self.role in AUDIO and not self.visible)
            or (self.mute and self.role not in AUDIO)
            or (self.clean_requested and self.role not in VOICE)
        ):
            raise ValueError("Incompatible track flags")
        return self


class Audio(ContractModel):
    gain_mdb: int = Field(default=0, ge=-96000, le=24000)
    pan: int = Field(default=0, ge=-1000, le=1000)
    fade_in: NonNegativeInt = 0
    fade_out: NonNegativeInt = 0
    automation: Curve | None = None


class Clip(ContractModel):
    id: ID
    track: ID
    span: FrameRange
    source: ID | None = None
    scene: ID | None = None
    source_in: Rational = ZERO
    playback: Literal["forward_1x"] = "forward_1x"
    link: ID | None = None
    enabled: bool = True
    audio: Audio | None = None
    transform: Transform | None = None
    decision: ID | None = None

    @model_validator(mode="after")
    def assignment(self):
        if bool(self.source) == bool(self.scene) or self.source_in.num < 0 or not self.span.count:
            raise ValueError("Clip requires one input and a nonempty range")
        if self.audio:
            a = self.audio
            if (
                self.transform
                or a.fade_in + a.fade_out > self.span.count
                or (
                    a.automation
                    and (
                        a.automation.property != "gain"
                        or a.automation.keys[-1].frame >= self.span.count
                    )
                )
            ):
                raise ValueError("Invalid clip audio")
        return self

    def source_out(self, fps):
        return self.source_in.fraction + self.span.count / fps.fraction


class Gap(ContractModel):
    id: ID
    track: ID
    span: FrameRange
    kind: Literal["silence", "visual"]


class Transition(ContractModel):
    id: ID
    left: ID
    right: ID
    kind: Literal["cut", "cross_dissolve"]
    before: NonNegativeInt = 0
    after: NonNegativeInt = 0


class Marker(ContractModel):
    id: ID
    frame: NonNegativeInt
    label: str = Field(min_length=1, max_length=512)


class Timeline(ContractModel):
    schema_version: Version
    timeline_id: ID
    client_id: ID
    project_id: ID
    parent: Sha256 | None
    settings: Settings
    sources: tuple[Binding, ...] = Field(default=(), max_length=64)
    assets: tuple[Asset, ...] = Field(default=(), max_length=256)
    tracks: tuple[Track, ...] = Field(default=(), max_length=64)
    clips: tuple[Clip, ...] = Field(default=(), max_length=2048)
    graph: SceneGraph = SceneGraph()
    gaps: tuple[Gap, ...] = Field(default=(), max_length=1024)
    transitions: tuple[Transition, ...] = Field(default=(), max_length=512)
    markers: tuple[Marker, ...] = Field(default=(), max_length=1024)
    brief: ID | None = None
    storyboard: ID | None = None


class Manifest(ContractModel):
    schema_version: Version
    revision: Sha256
    parent: Sha256 | None
    project_id: ID
    timeline_id: ID
    document_sha256: Sha256


class Approval(ContractModel):
    schema_version: Version
    revision: Sha256
    project_id: ID
    intent: Literal["owner_approved", "synthetic_fixture"]
    declared_by: str = Field(min_length=1, max_length=128, pattern=r"\S")
    recorded_at: str = Field(min_length=1, max_length=64)
