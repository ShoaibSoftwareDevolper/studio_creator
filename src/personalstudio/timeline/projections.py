"""Frozen plans only. Delivery roles are distinct from infrastructure renderer quality levels."""

from typing import Literal

from pydantic import model_validator

from personalstudio.contracts.renderer import RenderColorPolicy, RendererResources, Resolution
from personalstudio.core.hashing import content_hash, revision_hash
from personalstudio.core.serialization import canonical_json_bytes
from personalstudio.core.timebase import (
    ContractModel,
    FrameRange,
    FrameRate,
    NonNegativeInt,
    Rational,
)
from personalstudio.media.contracts import Identifier as ID
from personalstudio.media.contracts import Sha256
from personalstudio.scene.models import SceneGraph, Version

from .models import (
    AUDIO,
    BROWSER_SDR,
    PROFILES,
    SDR,
    VOICE,
    Asset,
    Binding,
    Clip,
    Gap,
    Profile,
    Track,
    Transition,
    require,
)
from .sources import boundary, q
from .validation import graph_check, unique, validate


class Mapping(ContractModel):
    clip: ID
    source_out: Rational
    sample_start: NonNegativeInt
    sample_end: NonNegativeInt
    source_samples: tuple[NonNegativeInt, NonNegativeInt] | None
    resample: bool
    alignment: Literal["UNVERIFIED", "NOT_AUDIO"]
    linked_audio_minus_video: Rational | None


class RenderPlan(ContractModel):
    profile: Profile
    filename: Literal["Voice.wav", "Simple-Cuts.mp4", "Final-Edit.mp4"]
    frame_range: FrameRange
    fps: FrameRate
    sample_rate: Literal[44100, 48000, 96000]
    color: RenderColorPolicy | None
    intermediate_alpha: Literal["premultiplied"] | None
    resolution: Resolution | None
    tracks: tuple[Track, ...]
    clips: tuple[Clip, ...]
    gaps: tuple[Gap, ...]
    transitions: tuple[Transition, ...]
    graph: SceneGraph
    assets: tuple[Asset, ...]
    sources: tuple[Binding, ...]
    mappings: tuple[Mapping, ...]
    requirements: tuple[ID, ...]
    resources: RendererResources


class Projection(ContractModel):
    schema_version: Version
    revision: Sha256
    approval: Literal["owner_approved", "synthetic_fixture"]
    spine_hash: Sha256
    plan: RenderPlan
    excluded_tracks: tuple[ID, ...]
    excluded_clips: tuple[ID, ...]
    render_content_hash: Sha256
    projection_hash: Sha256
    validation: Literal["VALIDATED_METADATA"]
    capability: Literal["PROJECTION_CAPABILITY_UNAVAILABLE"]

    @model_validator(mode="after")
    def integrity(self):
        p = self.plan
        if p.frame_range.start != 0 or p.frame_range.end == 0 or not 1 <= p.fps.fraction <= 240:
            raise ValueError("Invalid output frame range")
        if p.profile == "voice":
            if any(
                (
                    p.resolution,
                    p.color,
                    p.intermediate_alpha,
                    p.graph.scenes,
                    p.assets,
                    p.transitions,
                )
            ):
                raise ValueError("Visual contract on voice plan")
        elif (
            not p.resolution
            or p.color not in (SDR, BROWSER_SDR)
            or p.intermediate_alpha != "premultiplied"
        ):
            raise ValueError("Missing visual contract")
        if p.profile == "simple" and (
            p.graph.scenes or p.assets or any(x.kind != "cut" for x in p.transitions)
        ):
            raise ValueError("Decorative content in simple plan")
        graph_check(p.graph, unique(p.assets))
        tracks = {t.id: t for t in p.tracks}
        sources = {s.id: s for s in p.sources}
        if (
            len(tracks) != len(p.tracks)
            or len(sources) != len(p.sources)
            or set(sources) != {c.source for c in p.clips if c.source}
            or len({c.id for c in p.clips}) != len(p.clips)
            or len(p.mappings) != len(p.clips)
        ):
            raise ValueError("Invalid plan references")
        for c, m in zip(p.clips, p.mappings, strict=True):
            if (
                not c.enabled
                or c.track not in tracks
                or c.span.end > p.frame_range.end
                or (tracks[c.track].role in AUDIO) != bool(c.audio)
                or m.clip != c.id
                or m.source_out.fraction != c.source_out(p.fps)
                or m.sample_start != boundary(c.span.start, p)
                or m.sample_end != boundary(c.span.end, p)
            ):
                raise ValueError("Invalid projected clip")
            if not c.audio and (
                m.source_samples is not None
                or m.alignment != "NOT_AUDIO"
                or m.resample
                or m.linked_audio_minus_video is not None
            ):
                raise ValueError("Audio mapping on visual clip")
            if c.source:
                b = sources[c.source]
                if (
                    b.kind != ("audio" if c.audio else "video")
                    or c.source_in.fraction < b.first.fraction
                    or m.source_out.fraction > b.limit.fraction
                ):
                    raise ValueError("Invalid projected source")
                if c.audio:
                    rate = b.sample_rate
                    if (
                        m.source_samples
                        != (round(c.source_in.fraction * rate), round(m.source_out.fraction * rate))
                        or m.resample != (p.sample_rate != rate)
                        or m.alignment != "UNVERIFIED"
                        or bool(c.link) != (m.linked_audio_minus_video is not None)
                    ):
                        raise ValueError("Incorrect audio placement")
            elif c.scene not in {s.id for s in p.graph.scenes}:
                raise ValueError("Invalid projected scene")
        if (
            p.filename
            != {"voice": "Voice.wav", "simple": "Simple-Cuts.mp4", "final": "Final-Edit.mp4"}[
                p.profile
            ]
            or included(p, p.profile) != p.tracks
        ):
            raise ValueError("Profile inclusion mismatch")
        if self.render_content_hash != content_hash(p) or self.projection_hash != content_hash(
            self.model_dump(mode="json", exclude={"projection_hash"})
        ):
            raise ValueError("Invalid projection digest")
        return self

    def freeze(self):
        data = canonical_json_bytes(self)
        require(len(data) <= 1048576, "TIMELINE_LIMIT_EXCEEDED", "projection")
        Projection.model_validate_json(data)
        return data


def included(t, profile):
    return tuple(
        tr
        for tr in t.tracks
        if tr.enabled
        and tr.visible
        and not tr.mute
        and (
            profile == "final" or tr.role in VOICE or (profile == "simple" and tr.role == "primary")
        )
    )


def spine(t):
    tracks = [tr for tr in t.tracks if tr.role in (*VOICE, "primary")]
    clips = [
        (c.id, c.track, c.source, c.span, c.source_in, c.link, c.enabled, c.decision)
        for c in t.clips
        if c.track in {tr.id for tr in tracks}
    ]
    ids = {c[2] for c in clips}
    return content_hash(
        [
            t.settings.duration,
            t.settings.fps,
            t.settings.sample_rate,
            tracks,
            clips,
            [s for s in t.sources if s.id in ids],
        ]
    )


def plan(t, profile):
    require(profile in PROFILES, "TIMELINE_VALIDATION_FAILED", "profile")
    cfg = t.settings
    tracks = included(t, profile)
    ids = {tr.id for tr in tracks}
    clips = tuple(c for c in t.clips if c.track in ids and c.enabled)
    active = {c.id for c in clips}
    by_scene = {s.id: s for s in t.graph.scenes}
    refs = {c.scene for c in clips if c.scene}
    todo = list(refs)
    while todo:
        for n in by_scene[todo.pop()].nodes:
            if n.nested and n.nested not in refs:
                refs.add(n.nested)
                todo.append(n.nested)
    graph = SceneGraph(
        scenes=tuple(
            s.model_copy(
                update=dict(nodes=tuple(sorted(s.nodes, key=lambda n: (n.parent or "", n.order))))
            )
            for s in t.graph.scenes
            if s.id in refs
        )
    )
    nodes = [n for s in graph.scenes for n in s.nodes]
    asset_ids = {n.asset for n in nodes} | {n.text.font_asset for n in nodes if n.text}
    asset_ids.update(
        font for n in nodes if n.text and n.text.typeset for font in n.text.typeset.fallback
    )
    source_ids = {c.source for c in clips}
    sources = {b.id: b for b in t.sources}
    links = {c.link: sources[c.source].origin.fraction for c in t.clips if c.link and not c.audio}
    mappings = []
    for c in clips:
        end = c.source_out(cfg.fps)
        rate = sources[c.source].sample_rate if c.audio else None
        mappings.append(
            Mapping(
                clip=c.id,
                source_out=q(end),
                sample_start=boundary(c.span.start, cfg),
                sample_end=boundary(c.span.end, cfg),
                source_samples=(round(c.source_in.fraction * rate), round(end * rate))
                if rate
                else None,
                resample=bool(rate and rate != cfg.sample_rate),
                alignment="UNVERIFIED" if rate else "NOT_AUDIO",
                linked_audio_minus_video=q(sources[c.source].origin.fraction - links[c.link])
                if c.link and c.audio
                else None,
            )
        )
    transitions = tuple(
        tr
        for tr in t.transitions
        if tr.left in active and tr.right in active and (profile == "final" or tr.kind == "cut")
    )
    visual = profile != "voice"
    capabilities = {"audio_pcm", "source_mapping"}
    if visual:
        capabilities.update(["video_encode", "linear_compositing", "sdr_conversion"])
    if any(x.clean_requested for x in tracks):
        capabilities.add("voice_restoration")
    if any(x.kind == "cross_dissolve" for x in transitions):
        capabilities.add("cross_dissolve")
    if any(x.role in AUDIO and x.role not in VOICE for x in tracks):
        capabilities.add("audio_mix")
    if any(c.audio and c.audio.automation for c in clips):
        capabilities.add("audio_automation")
    if any(x.resample for x in mappings):
        capabilities.add("resample")
    for scene in graph.scenes:
        if getattr(scene, "shutter", None):
            capabilities.add("animation.exposure")
        if getattr(scene, "camera", None):
            capabilities.add("animation.parallax")
    for n in nodes:
        capabilities.add("scene." + n.kind)
        capabilities.update("animation." + k.interpolation for c in n.curves for k in c.keys)
    return RenderPlan(
        profile=profile,
        filename={"voice": "Voice.wav", "simple": "Simple-Cuts.mp4", "final": "Final-Edit.mp4"}[
            profile
        ],
        frame_range=FrameRange(start=0, end=cfg.duration),
        fps=cfg.fps,
        sample_rate=cfg.sample_rate,
        color=cfg.color if visual else None,
        intermediate_alpha=cfg.intermediate_alpha if visual else None,
        resolution=cfg.resolution if visual else None,
        tracks=tracks,
        clips=clips,
        gaps=tuple(g for g in t.gaps if g.track in ids),
        transitions=transitions,
        graph=graph,
        assets=tuple(a for a in t.assets if a.id in asset_ids),
        sources=tuple(b for b in t.sources if b.id in source_ids),
        mappings=tuple(mappings),
        requirements=tuple(sorted(capabilities)),
        resources=RendererResources(
            cpu_threads=4,
            browser_workers=1,
            memory_limit_bytes=4 * 1024**3,
            timeout_seconds=180,
            max_output_bytes=400000000,
        ),
    )


def project(t, manifest, approval, profile):
    validate(t)
    require(
        manifest.revision == approval.revision == revision_hash(t.model_dump(mode="json"))
        and approval.project_id == manifest.project_id == t.project_id
        and manifest.parent == t.parent
        and manifest.timeline_id == t.timeline_id
        and manifest.document_sha256 == content_hash(t),
        "APPROVAL_REQUIRED",
        "revision",
    )
    data = plan(t, profile)
    ids = {tr.id for tr in data.tracks}
    kept = {c.id for c in data.clips}
    body = dict(
        schema_version=1,
        revision=manifest.revision,
        approval=approval.intent,
        spine_hash=spine(t),
        plan=data,
        excluded_tracks=tuple(tr.id for tr in t.tracks if tr.id not in ids),
        excluded_clips=tuple(c.id for c in t.clips if c.id not in kept),
        render_content_hash=content_hash(data),
        validation="VALIDATED_METADATA",
        capability="PROJECTION_CAPABILITY_UNAVAILABLE",
    )
    result = Projection(**body, projection_hash=content_hash(body))
    result.freeze()
    return result


def diff(a, b):
    def changed(xs, ys):
        left, right = ({x.id: x for x in items} for items in (xs, ys))
        return sorted(k for k in left.keys() | right.keys() if left.get(k) != right.get(k))

    result = {
        k: changed(getattr(a, k), getattr(b, k))
        for k in ("tracks", "clips", "sources", "markers", "transitions", "assets", "gaps")
    }
    result["scene_nodes"] = changed(
        *(tuple(n for s in t.graph.scenes for n in s.nodes) for t in (a, b))
    )
    result["scenes"] = changed(a.graph.scenes, b.graph.scenes)
    result["track_order_changed"] = [x.id for x in a.tracks] != [x.id for x in b.tracks]
    result["settings_changed"] = a.settings != b.settings
    result["audio_changed"] = (
        a.settings.sample_rate != b.settings.sample_rate
        or any((c.audio and c.id in result["clips"]) for t in (a, b) for c in t.clips)
        or any(tr.role in AUDIO and tr.id in result["tracks"] for t in (a, b) for tr in t.tracks)
    )
    result["profiles"] = [p for p in PROFILES if plan(a, p) != plan(b, p)]
    result["spine_changed"] = spine(a) != spine(b)
    affected = {
        c.span
        for t in (a, b)
        for c in t.clips
        if c.id in result["clips"]
        or c.track in result["tracks"]
        or c.source in result["sources"]
        or (c.scene and (result["scenes"] or result["assets"]))
    }
    affected.update(g.span for t in (a, b) for g in t.gaps if g.id in result["gaps"])
    if result["track_order_changed"] or result["settings_changed"] or result["transitions"]:
        affected = {FrameRange(start=0, end=max(a.settings.duration, b.settings.duration))}
    result["affected_ranges"] = sorted(affected, key=lambda x: (x.start, x.end))
    return result
