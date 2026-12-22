"""Only structured, reversible review decisions enter the runner."""

from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator

from personalstudio.color.models import Grade
from personalstudio.core.paths import validate_name
from personalstudio.editorial.decisions import CaptionLine, Decision, Policy, Range
from personalstudio.editorial.speech import Speech, Strict
from personalstudio.masking.recipe import MaskPlan
from personalstudio.mixing.models import Key, Label, Synth
from personalstudio.voice.models import Chain

Text = Annotated[str, Field(min_length=1, max_length=2000)]
Words = Annotated[list[Label], Field(max_length=32)]
Name = Annotated[str, Field(pattern="^[a-z][a-z0-9-]{0,30}$")]
Color = Annotated[str, Field(pattern="^#[a-fA-F0-9]{6}$")]
Role = Literal[
    "pacing",
    "graphics",
    "typography",
    "motion",
    "camera",
    "transition",
    "color",
    "sound",
    "music",
    "composition",
    "story",
]


class Reference(Strict):
    file: Label
    roles: list[Role] = Field(min_length=1, max_length=11)
    observation: Text | None = None
    weight: int = Field(default=1, ge=1, le=100)


class Treatment(Strict):
    concept: Text
    emotion: Label
    structure: Label
    hierarchy: Label
    composition: Label
    image: Label
    lighting: Label
    texture: Label = "subtle"
    typography: Label
    motion: Label
    density: Label = "one emphasis per beat"
    restraint: Words = []
    targets: Words = []
    alternatives: Words = []
    fusion: Text | None = None


class Style(Strict):
    serif: Label = "Serif.ttf"
    sans: Label = "Sans.ttf"
    size: int = Field(default=105, ge=48, le=160)
    ink: Color = "#FAEED6"
    accent: Color = "#ECC08B"
    ground: Color = "#13252D"
    margin: int = Field(default=128, ge=80, le=180)
    spacing: int = Field(default=42, ge=20, le=80)
    rule: int = Field(default=5, ge=3, le=12)
    align: Literal["left"] = "left"
    shadow: bool = True
    movement: Literal["push", "pull", "still"] = "push"
    captions: Label = "ivory on charcoal"
    transitions: Words = ["cut", "fade"]
    sound: Words = []


class Scene(Strict):
    id: Name
    start: int = Field(ge=0, le=5400)
    end: int = Field(gt=0, le=5400)
    purpose: Label
    dialogue: Label | None = None
    visual: Label
    support: Label | None = None
    layout: Literal["footage", "folio", "product", "title", "insert"] = "footage"
    title: Label | None = None
    kicker: Label | None = None
    detail: Label | None = None
    asset: Label | None = None
    mask: MaskPlan | None = None
    camera: Literal["push", "pull", "still"] | None = None
    transition: Literal["cut", "fade"] = "cut"
    audio: Label | None = None
    color: Label | None = None
    exception: Label | None = None
    concerns: Words = []

    @model_validator(mode="after")
    def bounds(self):
        if (
            self.start >= self.end
            or self.layout not in ("footage", "insert")
            and (not self.title or not 24 <= self.end - self.start <= 180)
        ):
            raise ValueError("Review scene bounds and title")
        if self.layout == "insert" and (not self.asset or self.mask or self.title):
            raise ValueError("Select one still for an editorial insert")
        if self.mask and (
            not self.asset or self.mask.frames != 1 or self.mask.start != 0 or self.mask.parent
        ):
            raise ValueError("Select one registered still for the matte")
        if self.layout == "footage" and (self.asset or self.title or self.mask):
            raise ValueError("Use a visual insert or a title for artwork")
        return self


class Edit(Strict):
    policy: Policy = Policy()
    actions: list[Decision] = Field(default_factory=list, max_length=96)
    regions: dict[Name, Range] = Field(default_factory=dict, max_length=48)
    captions: bool = False
    reviewed_lines: list[CaptionLine] = Field(default_factory=list, max_length=128)
    window: Range | None = None
    tracking: MaskPlan | None = None

    @model_validator(mode="after")
    def safe(self):
        if self.tracking and (self.tracking.provider != "region" or self.tracking.parent):
            raise ValueError("Select a fresh region track")
        if any(a.asset or a.op == "INSERT_BROLL" for a in self.actions):
            raise ValueError("Bind inserts through project scene assets")
        return self


class Sound(Strict):
    direction: Label
    strategy: Label
    music: Synth | None = None
    local: Label | None = None
    license: Label | None = None
    level: float = Field(default=-14, ge=-40, le=-2)
    music_start: int = Field(default=0, ge=0, le=5400)
    effects: dict[Name, Synth] = Field(default_factory=dict, max_length=12)
    alternatives: Words = []

    @model_validator(mode="after")
    def valid(self):
        from personalstudio.mixing.models import BEDS

        if (
            self.local
            and (self.music or not self.license)
            or self.music
            and self.music.style not in BEDS
            or any(x.style in BEDS for x in self.effects.values())
        ):
            raise ValueError("Confirm one credited bed and distinct effects")
        return self


class Brief(Strict):
    version: Literal[1] = 1
    client: Label
    project: Label
    wording: Text
    kind: Literal["dialogue", "motion"]
    raw: Label | None = None
    platform: Label
    aspect: Literal["16:9", "9:16", "1:1", "4:5"] = "16:9"
    fps: Literal["24", "25", "30", "24000/1001", "30000/1001"] = "24000/1001"
    target_seconds: float = Field(gt=0, le=180)
    language: Label = "English"
    transcript: Speech = Speech(language="en")
    objective: Text
    audience: Label
    genre: Label
    rhythm: Label
    references: list[Reference] = Field(default_factory=list, max_length=5)
    treatment: Treatment
    style: Style = Style()
    scenes: list[Scene] = Field(min_length=1, max_length=16)
    edit: Edit = Edit()
    voice: Chain = Chain(target=-20)
    sound: Sound
    grade: Grade = Grade()
    color_direction: Label
    brand: Words = []
    required_text: Words = []
    required_assets: Words = []
    rejected: Words = []
    excluded: Words = []
    notes: Words = []
    pending: Words = []
    origins: dict[
        Label, Literal["owner", "setting", "assistant", "inferred", "default", "unresolved"]
    ] = Field(default_factory=dict, max_length=96)
    projections: Literal["three", "picture"] = "three"
    passes: int = Field(default=2, ge=0, le=3)
    max_seconds: int = Field(default=100, ge=1, le=180)

    @model_validator(mode="after")
    def consistent(self):
        motion = self.kind == "motion"
        if (
            motion != (self.projections == "picture")
            or motion
            and (self.raw or self.edit != Edit() or self.aspect != "16:9")
        ):
            raise ValueError("Motion review is a landscape picture study")
        ids = [x.id for x in self.scenes]
        if len(set(ids)) != len(ids) or not set(self.sound.effects) <= set(ids):
            raise ValueError("Check scene and sound identifiers")
        prev = 0
        for s in self.scenes:
            if (
                s.start < prev
                or motion
                and (s.start != prev or s.layout in ("footage", "title", "insert"))
            ):
                raise ValueError("Check order, coverage and motion scenes")
            if (
                s.camera
                and s.camera != self.style.movement
                or s.transition not in self.style.transitions
            ) and not s.exception:
                raise ValueError("Explain the style exception")
            if s.layout not in ("footage", "insert") and self.aspect != "16:9":
                raise ValueError("Decorative plates require landscape")
            prev = s.end
        if self.grade.lut or any(w.matte for r in self.grade.regions for w in r.windows):
            raise ValueError("External resources require separate color registration")
        for v in [
            self.client,
            self.project,
            self.style.serif,
            self.style.sans,
            self.raw,
            self.sound.local,
            *self.required_assets,
            *[x.asset for x in self.scenes],
            *[x.file for x in self.references],
        ]:
            if v is not None:
                validate_name(v)
                if v.startswith("."):
                    raise ValueError("Select a visible project file")
        return self


class Revision(Strict):
    parent: Key
    feedback: Text
    changes: dict[Label, object] = Field(default_factory=dict, max_length=30)
    scenes: dict[Name, dict[Label, object]] = Field(default_factory=dict, max_length=16)
    restore: Key | None = None

    @field_validator("changes")
    @classmethod
    def fields(cls, v):
        if not set(v) <= set(Brief.model_fields) - {
            "wording",
            "client",
            "project",
            "version",
            "kind",
            "projections",
        }:
            raise ValueError("Unsupported decision")
        return v
