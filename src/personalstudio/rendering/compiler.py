"""Canonical timeline scene to a bounded display list. Python owns every local clock."""

from fractions import Fraction
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator

from personalstudio.contracts.renderer import Resolution
from personalstudio.core.errors import StudioError
from personalstudio.core.timebase import (
    ContractModel,
    FrameRange,
    FrameRate,
    NonNegativeInt,
    Rational,
)
from personalstudio.media.contracts import Identifier, Sha256
from personalstudio.scene.geometry import evaluate, local, multiply
from personalstudio.scene.models import Blend, Finish, Mask, Motion, SequenceRef, Shutter, Text

ROOT = Path(__file__).resolve().parents[3]
GRAPHICS = ROOT / "graphics"
RATES = {Fraction(n) for n in (24, 25, 30)} | {Fraction(24000, 1001), Fraction(30000, 1001)}
PROFILES = {"draft": 360, "review": 720, "final": 1080}


class RenderError(StudioError):
    def __init__(self, code, message):
        self.code = "RENDER_" + code
        super().__init__(
            message,
            operation="render",
            next_step="Check the selected revision, supported scene subset and resource limits.",
        )


def check(ok, reason, code="UNSUPPORTED"):
    if not ok:
        raise RenderError(code, reason)


def depth_key(node):
    return (-(node.finish.distance if node.finish else 0), node.order)


def padding(planes, scale):
    """Conservative device halo, including accumulated parent support."""
    pads = []
    count = 0
    for layer in planes:
        halo = pads[layer.parent] if layer.parent >= 0 else 0
        f = layer.finish
        if f:
            count += 1 + len(f.stack)
            for effect in f.stack:
                if not effect.enabled:
                    continue
                if hasattr(effect, "sigma"):
                    halo += 4 * effect.sigma + abs(getattr(effect, "offset", (0, 0))[1]) + 3
                if effect.kind == "rim":
                    halo += 4
            if layer.coverage and layer.coverage.feather:
                halo += 4 * layer.coverage.feather + 3
            if f.transition and f.transition.kind in ("depth", "focus"):
                halo += 36
        pads.append(halo)
    check(count <= 36, "Effect work budget")
    import math

    return math.ceil(max(pads, default=0) * scale) + (4 if count else 0)


def mask_matrix(mask, time, rate):
    values = {c.property: value(c, time, rate) for c in mask.curves}
    (a, c, x), (b, d, y), _ = local(mask.transform.model_copy(update=values))
    matrix = tuple(round(float(v) * 1000000) for v in (a, b, c, d, x, y))
    check(max(map(abs, matrix)) <= 2**53 - 1, "Unsafe mask transform")
    return matrix


class Plane(ContractModel):
    sequence: SequenceRef | None = Field(default=None, exclude_if=lambda x: x is None)
    finish: Finish | None = Field(default=None, exclude_if=lambda x: x is None)
    blend: Blend = Field(default="normal", exclude_if=lambda x: x == "normal")
    coverage: Mask | None = Field(default=None, exclude_if=lambda x: x is None)
    id: Identifier
    parent: int = Field(ge=-1, lt=128)
    kind: Literal["image", "rectangle", "ellipse", "group", "text"]
    file: Annotated[str, Field(pattern=r"^[0-9a-f]{64}\.(png|ttf|otf)$")] | None
    matte: Annotated[str, Field(pattern=r"^[0-9a-f]{64}\.png$")] | None
    size: tuple[int, int]
    fill: str | None
    text: Text | None
    duration: NonNegativeInt | None = Field(default=None, exclude_if=lambda v: v is None)
    fallback: tuple[Annotated[str, Field(pattern=r"^[0-9a-f]{64}\.ttf$")], ...] = Field(
        default=(), max_length=4, exclude_if=lambda x: not x
    )


class Sample(ContractModel):
    mask_matrix: tuple[int, int, int, int, int, int] | None = Field(
        default=None, exclude_if=lambda x: x is None
    )
    local_frame: NonNegativeInt
    # Fixed-point affine coefficients in canvas units. Avoid hashing trig floats.
    matrix: tuple[int, int, int, int, int, int]
    opacity: int = Field(ge=0, le=1000000)
    clip: tuple[int, int, int, int] | None


class Exposure(ContractModel):
    time: Rational
    row: tuple[Sample | None, ...] = Field(min_length=1, max_length=128)


class Display(ContractModel):
    version: Literal[1, 2]
    shutter: Shutter | None = Field(default=None, exclude_if=lambda x: x is None)
    exposures: tuple[tuple[Exposure, ...], ...] = Field(
        default=(), max_length=180, exclude_if=lambda x: not x
    )
    revision: Sha256
    scene: Identifier
    canvas: Resolution
    resolution: Resolution
    fps: FrameRate
    span: FrameRange
    profile: Literal["draft", "review", "final"]
    backend: Literal["remotion", "skia"]
    mode: Literal["movie", "still", "overlay"]
    linear: bool
    planes: tuple[Plane, ...] = Field(min_length=1, max_length=128)
    frames: tuple[tuple[Sample | None, ...], ...] = Field(min_length=1, max_length=180)

    @model_validator(mode="after")
    def consistent(self):
        for i, layer in enumerate(self.planes):
            if layer.parent >= i or (
                layer.parent >= 0 and self.planes[layer.parent].kind != "group"
            ):
                raise ValueError("Invalid parent")
            if layer.sequence and (
                layer.kind != "image" or not layer.file or self.backend != "skia" or self.shutter
            ):
                raise ValueError("Mask sequences require single-sample Skia images")
            if layer.finish or layer.blend != "normal" or layer.coverage:
                if self.backend != "skia" or not layer.finish or self.shutter:
                    raise ValueError("Finish v1 requires single-sample Skia")
                mask = layer.coverage
                f = layer.finish
                if mask:
                    raster = mask.mode in ("alpha", "luminance")
                    if (
                        mask.feather > 16
                        or raster != bool(layer.matte)
                        or raster == bool(mask.size)
                    ):
                        raise ValueError("Invalid finish coverage")
                elif (
                    layer.matte
                    or f.matte_stage == "before"
                    or f.transition
                    and f.transition.kind == "matte"
                ):
                    raise ValueError("Missing finish coverage")
        if self.span.count != len(self.frames) or any(
            len(row) != len(self.planes) for row in self.frames
        ):
            raise ValueError("Incomplete frame")
        if any(layer.finish for layer in self.planes):
            if (
                max(self.resolution.width, self.resolution.height) > 1920
                or sum(x.kind == "group" for x in self.planes) > 8
            ):
                raise ValueError("Composite allocation")
            try:
                if padding(self.planes, Fraction(self.resolution.width, self.canvas.width)) > 320:
                    raise ValueError("Composite support")
            except RenderError as exc:
                raise ValueError("Composite budget") from exc
        for row in self.frames:
            world = []
            for plane, sample in zip(self.planes, row, strict=True):
                if not sample:
                    world.append(None)
                    continue
                if bool(plane.coverage) != bool(sample.mask_matrix) or plane.finish and sample.clip:
                    raise ValueError("Invalid matte sample")
                m = world[plane.parent] if plane.parent >= 0 else ((1, 0, 0), (0, 1, 0), (0, 0, 1))
                if m is None:
                    raise ValueError("Missing parent sample")
                for matrix in (sample.matrix, sample.mask_matrix):
                    if matrix is None:
                        continue
                    if max(map(abs, matrix)) > 2**53 - 1:
                        raise ValueError("Unsafe matrix")
                    a, b, c, d, x, y = (v / 1e6 for v in matrix)
                    m = multiply(m, ((a, c, x), (b, d, y), (0, 0, 1)))
                    if any(abs(v) > 1e10 for r in m for v in r):
                        raise ValueError("Unsafe accumulated matrix")
                    if matrix is sample.matrix:
                        world.append(m)
        n = self.shutter.samples if self.shutter else 1
        if self.shutter and (self.version != 2 or self.backend != "skia" or not self.linear):
            raise ValueError("Temporal plan requires v2 linear Skia")
        if len(self.exposures) != (len(self.frames) if n > 1 else 0) or any(
            len(group) != n or any(len(e.row) != len(self.planes) for e in group)
            for group in self.exposures
        ):
            raise ValueError("Incomplete exposure")
        return self


def shutter_times(frame, shutter, stops):
    if shutter.samples == 1:
        return (Fraction(frame),)
    width = Fraction(shutter.angle, 360)
    # One frame or less. A discontinuity at this frame cannot look backwards.
    start = frame - width * Fraction(shutter.phase, 1000)
    return tuple(
        max(
            Fraction(frame if frame in stops else 0),
            start + width * Fraction(2 * i + 1, 2 * shutter.samples),
        )
        for i in range(shutter.samples)
    )


def camera_matrix(rig, frame, rate, w, h, weight):
    x, y = value(rig.pan, frame, rate)
    sx, sy = value(rig.zoom, frame, rate)
    check(
        sx == sy and 800 <= sx <= 1250 and abs(x) <= w / 4 and abs(y) <= h / 4,
        "Camera outside drift envelope",
    )
    amount = weight / 1000
    scale = 1 + amount * (sx / 1000 - 1)
    return (
        (scale, 0, (1 - scale) * w / 2 - x * amount),
        (0, scale, (1 - scale) * h / 2 - y * amount),
        (0, 0, 1),
    )


def value(curve, time, rate=1):
    try:
        return evaluate(curve, time, rate)
    except (ValueError, ArithmeticError) as error:
        raise RenderError("RANGE", str(error)) from error


def check_curves(n):
    for c in n.curves:
        check(
            c.property in ("position", "rotation", "scale", "anchor", "opacity"),
            "Unsupported property",
        )
        if isinstance(c, Motion):
            continue
        for k in c.keys:
            if k.bezier:
                x, y, z, w = k.bezier
                check(0 <= y <= w <= 1000 and x <= z, "Require monotone unit cubic")
            else:
                check(k.interpolation in ("linear", "hold"), "Interpolation unsupported")


def geometry(mask, time, rate, precision):
    values = {c.property: value(c, time, rate) for c in mask.curves}
    tr = mask.transform.model_copy(update=values)
    x, y = tr.position
    width, height = mask.mask.size
    return (
        round(x * precision),
        round(y * precision),
        round(width * tr.scale[0] * precision / 1000),
        round(height * tr.scale[1] * precision / 1000),
    )


def compile_scene(snapshot, scene, start, end, profile, backend, mode, *, banded=False):
    t = snapshot.timeline
    cfg = t.settings
    scenes = {x.id: x for x in t.graph.scenes}
    assets = {x.id: x for x in t.assets}
    check(
        scene in scenes
        and profile in PROFILES
        and backend in ("remotion", "skia")
        and mode in ("movie", "still", "overlay"),
        "Unknown scene, profile, backend or mode",
        "REQUEST",
    )
    check(
        type(start) is int
        and type(end) is int
        and 0 <= start < end <= scenes[scene].duration
        and end - start <= 180
        and (mode != "still" or end == start + 1),
        "Invalid half-open range or duration",
        "RANGE",
    )
    check(cfg.fps.fraction in RATES, "Unsupported output rate")
    linear = cfg.color.linear_light_required
    check(backend != "remotion" or not linear, "Browser requires explicit encoded sRGB composition")
    check(not banded or backend == "skia", "Banded drawing requires Skia")
    labels = banded and not linear
    w, h = cfg.resolution.width, cfg.resolution.height
    ratio = Fraction(PROFILES[profile], min(w, h))
    dims = [n * ratio for n in (w, h)]
    check(
        all(v.denominator == 1 and v % 2 == 0 and v <= 1920 for v in dims),
        "Profile requires even dimensions and exact aspect",
    )
    resolution = Resolution(width=int(dims[0]), height=int(dims[1]))
    root = scenes[scene]
    rig = getattr(root, "camera", None)
    depths = dict(rig.layers) if rig else {}
    shutter = getattr(root, "shutter", None)
    if shutter:
        check(backend == "skia" and linear, "Temporal exposure requires linear Skia")
        check(
            (end - start) * shutter.samples <= 384
            and (end - start) * shutter.samples * resolution.width * resolution.height
            <= 200_000_000,
            "Exposure work budget",
        )
    planes = []
    clocks = []
    inputs = {}

    def walk(sid, parent, base, parent_idx, until, depth):
        check(depth <= 20, "Instance depth")
        check(
            sid == scene
            or not (getattr(scenes[sid], "camera", None) or getattr(scenes[sid], "shutter", None)),
            "Nested rig or exposure unsupported",
        )
        members = {n.id: n for n in scenes[sid].nodes}
        for n in sorted(members.values(), key=depth_key):
            if n.parent != parent:
                continue
            if n.kind == "mask":
                check(any(n.id in other.masks for other in members.values()), "Unused mask")
                continue
            check(
                n.kind in ("group", "image", "shape", "nested", "text")
                and not n.effects
                and len(n.masks) <= 1
                and (
                    (n.finish and backend == "skia" and not shutter)
                    or (not n.finish and n.blend == "normal")
                ),
                "Unsupported layer or compositing requirement",
            )
            check(len(planes) < 128, "Expanded layer budget")
            check_curves(n)
            mask = members[n.masks[0]] if n.masks else None
            matte = None
            if mask:
                check(
                    mask.active.start <= n.active.start and mask.active.end >= n.active.end,
                    "Mask must cover full layer range",
                )
                check_curves(mask)
                check(
                    mask.parent is None
                    and mask.visible
                    and mask.opacity == 1000
                    and not mask.masks
                    and not mask.effects
                    and mask.blend == "normal"
                    and (n.finish or not mask.mask.feather and not mask.mask.inverted),
                    "Mask must be plain and unparented",
                )
                if n.finish:
                    check(
                        mask.mask.feather <= 16
                        and all(c.property != "opacity" for c in mask.curves),
                        "Mask feather or opacity",
                    )
                    if mask.asset:
                        a = assets[mask.asset]
                        inputs[a.id] = a
                        matte = a.sha256 + ".png"
                elif mask.mask.mode == "rectangle":
                    check(
                        not mask.transform.rotation
                        and mask.transform.anchor == (0, 0)
                        and all(c.property in ("position", "scale") for c in mask.curves),
                        "Mask coordinates unsupported",
                    )
                else:
                    from personalstudio.scene.models import Transform

                    check(
                        (backend == "remotion" or labels)
                        and mask.mask.mode == "alpha"
                        and not mask.curves
                        and mask.transform == Transform(),
                        "Only static alpha or translated rectangle mask",
                    )
                    a = assets[mask.asset]
                    inputs[a.id] = a
                    matte = a.sha256 + ".png"
            file = None
            if n.asset:
                a = assets[n.asset]
                check(a.kind == "image", "Expected raster binding")
                inputs[a.id] = a
                file = a.sha256 + ".png"
            if n.text:
                tx = n.text
                check(
                    (backend == "skia" and tx.typeset and tx.font_asset)
                    or not tx.typeset
                    and (
                        backend == "remotion"
                        or labels
                        and tx.align == "start"
                        and len(tx.content) <= 128
                    )
                    and tx.font_asset
                    and tx.content.isascii()
                    and tx.content.isprintable()
                    and tx.direction != "rtl"
                    and not tx.stroke
                    and abs(tx.tracking) <= 100
                    and tx.size <= 480,
                    "Require a bound static single-line Latin font",
                )
                a = assets[tx.font_asset]
                inputs[a.id] = a
                file = a.sha256 + ".ttf"
                if tx.typeset:
                    style = tx.typeset
                    if style.role == "caption":
                        from personalstudio.typography.captions import safe_box

                        check(
                            not n.parent
                            and sid == scene
                            and n.id not in depths
                            and n.transform.anchor == (0, 0)
                            and n.transform.scale == (1000, 1000)
                            and not n.transform.rotation
                            and all(c.property == "opacity" for c in n.curves),
                            "Use a screen-space caption",
                        )
                        safe_box((w, h), (*n.transform.position, *tx.box), margins=(0, 0, 0, 0))
                    check(
                        not shutter or not (style.counter or style.entrance or style.accents),
                        "Exposure supports whole shaped blocks only",
                    )
                    check(
                        not style.underline or not style.entrance, "Underline requires stable text"
                    )
                    for ref in style.fallback:
                        inputs[ref] = assets[ref]
            kind = n.shape or ("group" if n.nested else n.kind)
            i = len(planes)
            planes.append(
                Plane(
                    id=n.id,
                    finish=n.finish,
                    sequence=n.sequence,
                    blend=n.blend,
                    coverage=mask.mask if mask and n.finish else None,
                    parent=parent_idx,
                    kind=kind,
                    file=file,
                    matte=matte,
                    size=n.size or (n.text.box if n.text else (w, h)),
                    fill=n.fill,
                    text=n.text,
                    duration=n.active.count if n.text and n.text.typeset else None,
                    fallback=tuple(assets[ref].sha256 + ".ttf" for ref in n.text.typeset.fallback)
                    if n.text and n.text.typeset
                    else (),
                )
            )
            first = base + n.active.start
            last = min(until, base + n.active.end)
            clocks.append((n, first, last, mask, base))
            if n.kind == "group":
                walk(sid, n.id, base, i, last, depth + 1)
            if n.nested:
                walk(n.nested, None, first, i, last, depth + 1)

    walk(scene, None, 0, -1, end, 0)
    check(padding(planes, ratio) <= (96 if banded else 320), "Compositing halo budget")
    check(
        sum(len(x.text.content) for x in planes if x.text and x.text.typeset) <= 4096
        and sum(a.kind == "font" for a in inputs.values()) <= 8,
        "Text budget",
    )
    samples = shutter.samples if shutter else 1
    check((end - start) * samples * len(planes) <= 16000, "Expanded sample limit")
    stops = {0, *shutter.cuts} if shutter else {0}

    def boundaries(curves, base, lo=0, hi=end):
        for c in curves:
            for a, b in zip(c.keys, c.keys[1:], strict=False):
                if a.interpolation == "hold" and a.value != b.value and lo <= base + b.frame < hi:
                    stops.add(base + b.frame)

    if rig:
        boundaries((rig.pan, rig.zoom), 0)
    windows = []
    for plane, (n, first, last, mask, base) in zip(planes, clocks, strict=True):
        lo, hi = windows[plane.parent] if plane.parent >= 0 else (0, end)
        lo = max(lo, first)
        hi = min(hi, last) if n.visible else 0
        windows.append((lo, hi))
        if lo >= hi:
            continue
        stops.update((lo, hi))
        boundaries(n.curves, first, lo, hi)
        if mask:
            boundaries(mask.curves, base + mask.active.start, lo, hi)

    def row_at(frame):
        row = []
        for plane, (n, first, last, mask, base) in zip(planes, clocks, strict=True):
            if (
                not n.visible
                or not first <= frame < last
                or (plane.parent >= 0 and row[plane.parent] is None)
            ):
                row.append(None)
                continue
            values = {c.property: value(c, frame - first, cfg.fps.fraction) for c in n.curves}
            opacity = values.pop("opacity", n.opacity)
            tr = n.transform.model_copy(update=values)
            m = local(tr)
            if plane.parent == -1 and n.id in depths:
                m = multiply(camera_matrix(rig, frame, cfg.fps.fraction, w, h, depths[n.id]), m)
            (a, c, e), (b, d, f), _ = m
            matrix = tuple(round(float(v) * 1000000) for v in (a, b, c, d, e, f))
            check(max(map(abs, matrix)) <= 2**53 - 1, "Unsafe transform")
            row.append(
                Sample(
                    local_frame=int(frame - first),
                    matrix=matrix,
                    opacity=round(opacity * 1000),
                    clip=geometry(
                        mask,
                        frame - base - mask.active.start,
                        cfg.fps.fraction,
                        1000000 if shutter else 1,
                    )
                    if mask and not plane.matte and not plane.coverage
                    else None,
                    mask_matrix=mask_matrix(
                        mask, frame - base - mask.active.start, cfg.fps.fraction
                    )
                    if plane.coverage
                    else None,
                )
            )
        return tuple(row)

    frames = [row_at(i) for i in range(start, end)]
    exposures = (
        tuple(
            tuple(
                Exposure(time=Rational.from_fraction(t), row=row_at(t))
                for t in shutter_times(i, shutter, stops)
            )
            for i in range(start, end)
        )
        if samples > 1
        else ()
    )
    plan = Display(
        version=2
        if shutter
        or rig
        or any(
            isinstance(c, Motion)
            for n, _, _, mask, _ in clocks
            for c in (*n.curves, *(mask.curves if mask else ()))
        )
        else 1,
        shutter=shutter,
        exposures=exposures,
        revision=snapshot.manifest.revision,
        scene=scene,
        canvas=cfg.resolution,
        resolution=resolution,
        fps=cfg.fps,
        span=FrameRange(start=start, end=end),
        backend=backend,
        profile=profile,
        mode=mode,
        linear=linear,
        planes=tuple(planes),
        frames=tuple(frames),
    )
    return plan, inputs
