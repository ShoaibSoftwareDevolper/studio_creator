"""Scene-local frame coordinates, integer pixels, thousandths and millidegrees."""

from typing import Annotated, Literal

from pydantic import BeforeValidator, Field, model_validator

from personalstudio.core.timebase import ContractModel, FrameRange, NonNegativeInt, PositiveInt
from personalstudio.media.contracts import Identifier as ID


def strict_version(v):
    if type(v) is not int:
        raise ValueError("Expected integer schema version")
    return v


Version = Annotated[Literal[1], BeforeValidator(strict_version)]

Number = Annotated[int, Field(ge=-1_000_000, le=1_000_000)]
Point = tuple[Number, Number]
Unit = Annotated[int, Field(ge=0, le=1000)]
Hex = Annotated[str, Field(pattern="^#[0-9A-Fa-f]{6}$")]
Size = Annotated[int, Field(ge=1, le=16384)]


class Transform(ContractModel):
    position: Point = (0, 0)
    anchor: Point = (0, 0)
    scale: Point = (1000, 1000)
    rotation: Number = 0

    @model_validator(mode="after")
    def nonzero(self):
        if min(self.scale) <= 0:
            raise ValueError("Scale must be positive")
        return self


class Key(ContractModel):
    frame: NonNegativeInt
    value: Number | Point | Hex
    interpolation: Literal["hold", "linear", "bezier", "spring", "future"] = "hold"
    bezier: tuple[Unit, Number, Unit, Number] | None = None
    spring: tuple[Size, Size, Size] | None = None
    future: ID | None = None

    @model_validator(mode="after")
    def descriptor(self):
        for name in ("bezier", "spring", "future"):
            if (getattr(self, name) is not None) != (self.interpolation == name):
                raise ValueError("Mismatched interpolation descriptor")
        return self


class Curve(ContractModel):
    property: Literal[
        "position",
        "scale",
        "anchor",
        "rotation",
        "opacity",
        "color",
        "blur",
        "feather",
        "zoom",
        "gain",
    ]
    keys: tuple[Key, ...] = Field(min_length=1, max_length=256)
    extrapolation: Literal["clamp"] = "clamp"

    @model_validator(mode="after")
    def typed_keys(self):
        last = -1
        for k in self.keys:
            v, p = k.value, self.property
            if k.frame <= last:
                raise ValueError("Key times must strictly increase")
            last = k.frame
            if p in ("position", "scale", "anchor"):
                valid = isinstance(v, tuple) and (p != "scale" or min(v) > 0)
            elif p == "color":
                valid = isinstance(v, str) and k.interpolation == "hold"
            else:
                low, high = {
                    "opacity": (0, 1000),
                    "blur": (0, 16384),
                    "feather": (0, 16384),
                    "zoom": (1, 16384),
                    "gain": (-96000, 24000),
                }.get(p, (-1000000, 1000000))
                valid = type(v) is int and low <= v <= high
            if not valid:
                raise ValueError("Invalid property dimensions or bounds")
        return self


# Keep the v1 branch byte-for-byte stable when serializing old snapshots.
class Oscillator(ContractModel):
    mass: Size
    stiffness: Size
    damping: Size
    threshold: Annotated[int, Field(ge=1, le=500)] = 5
    ending: Literal["blend_last_quarter"] = "blend_last_quarter"


class Redirect(ContractModel):
    after: PositiveInt
    target: Number | Point


class Knot(ContractModel):
    frame: NonNegativeInt
    value: Number | Point
    interpolation: Literal["hold", "linear", "cubic", "hermite", "oscillator", "path"] = "hold"
    ease: tuple[Unit, Number, Unit, Number] | None = None
    velocity: Number | Point | None = None
    physics: Oscillator | None = None
    redirect: Redirect | None = None
    controls: tuple[Point, ...] = Field(default=(), max_length=2)
    arc: bool = False

    @model_validator(mode="after")
    def parameters(self):
        mode = self.interpolation
        if (
            (self.physics is not None) != (mode == "oscillator")
            or self.redirect
            and not self.physics
        ):
            raise ValueError("Invalid spring descriptor")
        if self.ease:
            x, y, z, w = self.ease
            if mode not in ("path", "cubic") or x > z or min(y, w) < (-2000) or max(y, w) > 3000:
                raise ValueError("Invalid time or value controls")
            if mode == "path" and not 0 <= y <= w <= 1000:
                raise ValueError("Path progress must stay monotone")
        elif mode == "cubic":
            raise ValueError("Missing cubic")
        if mode != "path" and (self.controls or self.arc):
            raise ValueError("Unexpected path")
        return self


class Motion(ContractModel):
    version: Literal[2]
    property: Literal["position", "anchor", "scale", "rotation", "opacity"]
    keys: tuple[Knot, ...] = Field(min_length=2, max_length=64)
    extrapolation: Literal["clamp"] = "clamp"
    bounds: Literal["reject", "saturate"] = "reject"

    @model_validator(mode="after")
    def segments(self):
        vector = self.property in ("position", "anchor", "scale")
        if self.bounds == "saturate" and self.property != "opacity":
            raise ValueError("Only opacity may saturate")
        for i, k in enumerate(self.keys):
            values = [k.value]
            if k.velocity is not None:
                values.append(k.velocity)
                if k.interpolation not in ("oscillator", "hermite") and not (
                    i and self.keys[i - 1].interpolation == "hermite"
                ):
                    raise ValueError("Unused velocity")
            if k.redirect:
                values.append(k.redirect.target)
            if any(isinstance(x, tuple) != vector for x in values):
                raise ValueError("Wrong dimension")
            if (
                self.property == "scale"
                and min(k.value) <= 0
                or self.property == "opacity"
                and not 0 <= k.value <= 1000
            ):
                raise ValueError("Invalid key bounds")
            if k.interpolation == "path" and self.property != "position":
                raise ValueError("Position paths only")
            if i + 1 < len(self.keys):
                length = self.keys[i + 1].frame - k.frame
                if length <= 0 or k.redirect and k.redirect.after >= length:
                    raise ValueError("Invalid segment clock")
            elif k.interpolation != "hold":
                raise ValueError("Last key must hold")
        return self


class Rig(ContractModel):
    pan: Motion
    zoom: Motion
    layers: tuple[tuple[ID, Unit], ...] = Field(min_length=1, max_length=64)

    @model_validator(mode="after")
    def policy(self):
        if (
            self.pan.property != "position"
            or self.zoom.property != "scale"
            or len(dict(self.layers)) != len(self.layers)
        ):
            raise ValueError("Expected pan, uniform zoom and unique layers")
        if any(
            v[0] != v[1]
            for k in self.zoom.keys
            for v in (k.value, k.velocity, k.redirect.target if k.redirect else None)
            if v is not None
        ):
            raise ValueError("Uniform zoom only")
        return self


class Entrance(ContractModel):
    unit: Literal["word", "line", "cluster", "grapheme", "block"]
    effect: Literal["rise", "wipe", "fade", "tracking", "type"]
    frames: int = Field(default=10, ge=1, le=180)
    step: int = Field(default=3, ge=0, le=120)
    travel: int = Field(default=32, ge=0, le=512)


class Accent(ContractModel):
    start: int = Field(ge=0, lt=512)
    end: int = Field(gt=0, le=512)
    active: FrameRange
    color: Hex
    background: Hex | None = None
    scale: int = Field(default=1000, ge=1000, le=1100)
    attack: int = Field(default=0, ge=0, le=12)


class Counter(ContractModel):
    initial: str = Field(pattern=r"^-?[0-9]{1,12}(\.[0-9]{1,6})?$")
    target: str = Field(pattern=r"^-?[0-9]{1,12}(\.[0-9]{1,6})?$")
    frames: int = Field(ge=1, le=3600)
    places: int = Field(default=0, ge=0, le=4)
    grouping: bool = True
    sign: bool = False
    currency: Literal["", "$", "€", "£", "Rs "] = ""
    suffix: Literal["", "%", "K", "M", "B"] = ""
    rounding: Literal["half_up", "half_even"] = "half_up"


class Typeset(ContractModel):
    version: Version
    script: Literal["Latn", "Arab", "Deva", "auto"] = "auto"
    fallback: tuple[ID, ...] = Field(default=(), max_length=4, exclude_if=lambda v: v == ())
    features: tuple[Literal["kern", "liga", "tnum", "lnum", "-kern", "-liga"], ...] = Field(
        default=(), max_length=6, exclude_if=lambda v: v == ()
    )
    valign: Literal["top", "middle", "bottom"] = Field(
        default="middle", exclude_if=lambda v: v == "middle"
    )
    baseline: int | None = Field(default=None, ge=0, le=4096, exclude_if=lambda v: v is None)
    lines: int = Field(default=1, ge=1, le=8, exclude_if=lambda v: v == 1)
    wrap: bool = Field(default=False, exclude_if=lambda v: not v)
    paragraph_gap: int = Field(default=0, ge=0, le=400, exclude_if=lambda v: v == 0)
    minimum: int | None = Field(default=None, ge=10, le=480, exclude_if=lambda v: v is None)
    stroke_width: int = Field(default=0, ge=0, le=16, exclude_if=lambda v: v == 0)
    shadow: (
        tuple[Hex, Annotated[int, Field(ge=-40, le=40)], Annotated[int, Field(ge=-40, le=40)]]
        | None
    ) = Field(default=None, exclude_if=lambda v: v is None)
    background: Hex | None = Field(default=None, exclude_if=lambda v: v is None)
    underline: bool = Field(default=False, exclude_if=lambda v: not v)
    role: ID = Field(default="title", exclude_if=lambda v: v == "title")
    entrance: Entrance | None = Field(default=None, exclude_if=lambda v: v is None)
    accents: tuple[Accent, ...] = Field(default=(), max_length=64, exclude_if=lambda v: v == ())
    counter: Counter | None = Field(default=None, exclude_if=lambda v: v is None)


class Text(ContractModel):
    content: str = Field(min_length=1, max_length=8192)
    family: str = Field(min_length=1, max_length=128)
    font_asset: ID | None = None
    weight: int = Field(default=400, ge=1, le=1000)
    size: Size
    line_height: Size
    tracking: Number = 0
    align: Literal["start", "center", "end"] = "start"
    direction: Literal["ltr", "rtl", "auto"] = "auto"
    language: ID = "und"
    box: tuple[Size, Size]
    fill: Hex = "#ffffff"
    stroke: Hex | None = None
    typeset: Typeset | None = Field(default=None, exclude_if=lambda v: v is None)

    @model_validator(mode="after")
    def qualification(self):
        t = self.typeset
        if not t:
            return self
        from personalstudio.typography.errors import TypeFailure
        from personalstudio.typography.unicode import safe

        try:
            safe(self.content)
        except TypeFailure as exc:
            raise ValueError("Invalid Unicode controls") from exc
        if (
            not self.font_asset
            or len(self.content) > 512
            or max(self.box) > 4096
            or not 10 <= self.size <= 480
            or abs(self.tracking) > 48
            or t.minimum
            and not self.size - 32 <= t.minimum <= self.size
            or len(set((self.font_asset, *t.fallback))) != 1 + len(t.fallback)
            or len({f.lstrip("-") for f in t.features}) != len(t.features)
            or bool(self.stroke) != bool(t.stroke_width)
            or t.counter
            and (
                t.accents
                or t.entrance
                or t.wrap
                or t.minimum
                or self.align != "end"
                or self.direction != "ltr"
            )
        ):
            raise ValueError("Invalid typeset binding, style or counter")
        last = 0
        for a in t.accents:
            if (
                not 0 <= a.start < a.end <= len(self.content)
                or not a.active.count
                or a.active.start < last
            ):
                raise ValueError("Invalid highlight")
            last = a.active.end
        return self


class Mask(ContractModel):
    mode: Literal["alpha", "luminance", "rectangle", "ellipse"]
    inverted: bool = False
    feather: int = Field(default=0, ge=0, le=16384)
    size: tuple[Size, Size] | None = None


class Ramp(ContractModel):
    start: int = Field(ge=0, le=1000000)
    end: int = Field(gt=0, le=1000000)
    initial: Unit = 0
    final: Unit = 1000

    @model_validator(mode="after")
    def clock(self):
        if self.end <= self.start:
            raise ValueError("Empty effect ramp")
        return self


class Filter(ContractModel):
    enabled: bool = True
    amount: Unit = 1000
    ramp: Ramp | None = None


Radius = Annotated[int, Field(ge=1, le=24)]
Offset = Annotated[int, Field(ge=-48, le=48)]
Location = Annotated[int, Field(ge=-2000, le=3000)]


class Shade(Filter):
    kind: Literal["shadow"]
    amount: Unit = 320
    sigma: Radius = 6
    offset: tuple[Offset, Offset] = (2, 5)
    color: Hex = "#130e0c"


class Bloom(Filter):
    kind: Literal["bloom"]
    amount: Unit = 160
    sigma: Radius = 9
    threshold: Unit = 650
    knee: Unit = 80


class Defocus(Filter):
    kind: Literal["blur", "defocus"]
    sigma: Radius = 4
    edge: Literal["clear", "clamp"] = "clear"


class Lamp(Filter):
    kind: Literal["spot", "sweep", "leak", "rim", "vignette", "haze"]
    amount: Unit = 180
    color: Hex = "#ffe6be"
    center: tuple[Location, Location] = (500, 500)
    to: tuple[Location, Location] | None = None
    width: int = Field(default=550, ge=1, le=3000)
    tilt: int = Field(default=0, ge=-1000, le=1000)

    @model_validator(mode="after")
    def travel(self):
        if self.to and (not self.ramp or self.kind not in ("spot", "leak", "sweep")):
            raise ValueError("Moving light requires a ramp")
        return self


class Texture(Filter):
    kind: Literal["paper", "grain"]
    seed: int = Field(default=11, ge=1, le=65535)
    amount: Unit = 24


class Dust(Filter):
    kind: Literal["dust"]
    seed: int = Field(default=11, ge=1, le=65535)
    amount: Unit = 140
    count: int = Field(default=26, ge=1, le=128)
    radius: int = Field(default=3, ge=1, le=12)
    color: Hex = "#fff4dc"


class Reveal(ContractModel):
    kind: Literal["dissolve", "matte", "directional", "depth", "focus", "light"]
    timing: Ramp
    reverse: bool = False

    @model_validator(mode="after")
    def endpoints(self):
        if self.reverse and self.kind not in ("matte", "directional", "light"):
            raise ValueError("Transition has no direction")
        if (self.timing.initial, self.timing.final) != (0, 1000):
            raise ValueError("Reveal must reach both endpoints")
        return self


Operation = Annotated[Shade | Bloom | Defocus | Lamp | Texture | Dust, Field(discriminator="kind")]
Blend = Literal[
    "normal",
    "multiply",
    "screen",
    "overlay",
    "soft_light",
    "darken",
    "lighten",
    "add",
    "difference",
]


class Finish(ContractModel):
    version: Version
    stack: tuple[Operation, ...] = Field(default=(), max_length=8)
    distance: Unit = 0
    transition: Reveal | None = None
    matte_stage: Literal["before", "after"] = "after"

    @model_validator(mode="after")
    def stages(self):
        if self.transition and self.transition.kind == "matte" and self.matte_stage == "before":
            raise ValueError("Matte reveal consumes coverage after effects")
        return self


from personalstudio.core.timebase import NonNegativeRational  # noqa: E402
from personalstudio.media.contracts import Sha256  # noqa: E402


class SequenceRef(ContractModel):
    version: Version
    source: Sha256
    revision: Sha256
    channel: Literal["rgb", "initial", "cutout", "raw", "mask"]
    source_in: NonNegativeRational


class Node(ContractModel):
    sequence: SequenceRef | None = Field(default=None, exclude_if=lambda x: x is None)
    finish: Finish | None = Field(default=None, exclude_if=lambda x: x is None)
    id: ID
    kind: Literal["group", "text", "image", "shape", "mask", "effect", "nested", "camera"]
    parent: ID | None = None
    order: int = Field(ge=0, le=4095)
    active: FrameRange
    visible: bool = True
    opacity: Unit = 1000
    transform: Transform = Transform()
    blend: Blend = "normal"
    masks: tuple[ID, ...] = Field(default=(), max_length=16)
    effects: tuple[ID, ...] = Field(default=(), max_length=16)
    curves: tuple[Curve | Motion, ...] = Field(default=(), max_length=9)
    text: Text | None = None
    asset: ID | None = None
    mask: Mask | None = None
    shape: Literal["rectangle", "ellipse"] | None = None
    size: tuple[Size, Size] | None = None
    fill: Hex | None = None
    nested: ID | None = None
    blur: int | None = Field(default=None, ge=0, le=16384)
    zoom: Size | None = None

    @model_validator(mode="after")
    def fields(self):
        if self.sequence and self.kind != "image":
            raise ValueError("Sequence needs RGB poster")
        required = {
            "shape": {"shape", "size", "fill"},
            "image": {"asset"},
            "effect": {"blur"},
            "camera": {"zoom"},
            "group": set(),
        }.get(self.kind, {self.kind})
        if self.mask:
            raster = self.mask.mode in ("alpha", "luminance")
            if raster:
                required = required | {"asset"}
            if raster == (self.mask.size is not None):
                raise ValueError("Mask size is geometric only")
        if {
            n
            for n in ("text", "asset", "mask", "shape", "size", "fill", "nested", "blur", "zoom")
            if getattr(self, n) is not None
        } != required:
            raise ValueError("Node payload does not match kind")
        if f := self.finish:
            if self.kind in ("mask", "effect", "camera") or self.effects or len(self.masks) > 1:
                raise ValueError("Invalid compositing target")
            if (
                f.matte_stage == "before" or f.transition and f.transition.kind == "matte"
            ) and not self.masks:
                raise ValueError("Missing matte")
            times = [e.ramp for e in f.stack]
            if f.transition:
                times.append(f.transition.timing)
            if any(t and t.end >= self.active.count for t in times):
                raise ValueError("Effect exceeds local clock")
        if not self.active.count:
            raise ValueError("Empty node")
        if self.text and (style := self.text.typeset):
            if (
                any(a.active.end > self.active.count for a in style.accents)
                or style.counter
                and style.counter.frames >= self.active.count
            ):
                raise ValueError("Invalid text time")
        names = set()
        for curve in self.curves:
            allowed = {
                "color": {"text", "shape"},
                "blur": {"effect"},
                "feather": {"mask"},
                "zoom": {"camera"},
                "gain": set(),
            }
            if (
                curve.property in names
                or self.kind not in allowed.get(curve.property, {self.kind})
                or curve.keys[-1].frame >= self.active.count
            ):
                raise ValueError("Invalid or repeated local animation")
            names.add(curve.property)
        return self


class Scene(ContractModel):
    id: ID
    duration: PositiveInt
    nodes: tuple[Node, ...] = Field(min_length=1, max_length=512)


class Shutter(ContractModel):
    samples: Literal[1, 4, 8]
    angle: Annotated[int, Field(ge=1, le=360)] = 180
    phase: Unit = 500
    cuts: tuple[PositiveInt, ...] = Field(default=(), max_length=64)

    @model_validator(mode="after")
    def order(self):
        if self.cuts != tuple(sorted(set(self.cuts))):
            raise ValueError("Unordered cuts")
        return self


class MotionScene(Scene):
    shutter: Shutter | None = None
    version: Literal[2]
    camera: Rig | None = None

    @model_validator(mode="after")
    def scope(self):
        if self.shutter and any(f >= self.duration for f in self.shutter.cuts):
            raise ValueError("Cut outside scene")
        if self.camera:
            ids = {
                n.id
                for n in self.nodes
                if not n.parent and n.kind not in ("mask", "effect", "camera")
            }
            if (
                not set(dict(self.camera.layers)) <= ids
                or max(self.camera.pan.keys[-1].frame, self.camera.zoom.keys[-1].frame)
                >= self.duration
            ):
                raise ValueError("Camera requires root layers and local times")
        return self


class SceneGraph(ContractModel):
    schema_version: Version = 1
    scenes: tuple[Scene | MotionScene, ...] = Field(default=(), max_length=128)
