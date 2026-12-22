"""Strict operation union. Intermediate states are private until whole-document validation."""

import re
from typing import Annotated, Literal

from pydantic import Field

from personalstudio.core.timebase import ContractModel, FrameRange, NonNegativeInt
from personalstudio.media.contracts import Identifier as ID
from personalstudio.media.contracts import RelativePath, Sha256
from personalstudio.scene.models import SceneGraph, Version

from .models import (
    Asset,
    Clip,
    Gap,
    Marker,
    Settings,
    Timeline,
    TimelineError,
    Track,
    Transition,
    require,
)
from .sources import q
from .validation import validate


class AddTrack(ContractModel):
    op: Literal["add_track"]
    track: Track


class RemoveTrack(ContractModel):
    op: Literal["remove_track"]
    id: ID


class Order(ContractModel):
    op: Literal["order"]
    ids: tuple[ID, ...] = Field(max_length=64)


class Enable(ContractModel):
    op: Literal["enable"]
    id: ID
    enabled: bool


class Insert(ContractModel):
    op: Literal["add_clip"]
    clip: Clip


class Move(ContractModel):
    op: Literal["move"]
    id: ID
    start: NonNegativeInt


class Trim(ContractModel):
    op: Literal["trim"]
    id: ID
    span: FrameRange


class Split(ContractModel):
    op: Literal["split"]
    id: ID
    frame: NonNegativeInt
    suffix: ID


class Remove(ContractModel):
    op: Literal["remove"]
    id: ID


class Scenes(ContractModel):
    op: Literal["graph"]
    graph: SceneGraph


class Configure(ContractModel):
    op: Literal["settings"]
    settings: Settings


class Mark(ContractModel):
    op: Literal["marker"]
    marker: Marker


class Layout(ContractModel):
    op: Literal["layout"]
    gaps: tuple[Gap, ...] = Field(max_length=1024)
    transitions: tuple[Transition, ...] = Field(max_length=512)


class Bind(ContractModel):
    op: Literal["bind"]
    id: ID
    manifest: RelativePath
    kind: Literal["video", "audio"]


class AddAsset(ContractModel):
    op: Literal["asset"]
    asset: Asset


class RelinkAsset(ContractModel):
    op: Literal["relink_asset"]
    previous: Asset
    asset: Asset


def asset_scope(path):
    parts = path.split("/")
    if parts[0] == "Assets":
        return ("global",)
    if len(parts) > 3 and parts[0] == "Clients" and parts[2] in ("Brand", "Assets"):
        return tuple(parts[:2])
    return tuple(parts[:5])


Operation = Annotated[
    AddTrack
    | RemoveTrack
    | Order
    | Enable
    | Insert
    | Move
    | Trim
    | Split
    | Remove
    | Scenes
    | Configure
    | Mark
    | Layout
    | Bind
    | AddAsset
    | RelinkAsset,
    Field(discriminator="op"),
]


class Batch(ContractModel):
    schema_version: Version
    expected_head: Sha256
    operations: tuple[Operation, ...] = Field(min_length=1, max_length=256)


class Plan(ContractModel):
    schema_version: Version
    settings: Settings
    brief: ID | None = None
    storyboard: ID | None = None
    operations: tuple[Operation, ...] = Field(default=(), max_length=256)


def apply(t, operations, resolve):
    tracks = {x.id: x for x in t.tracks}
    clips = {x.id: x for x in t.clips}

    def add(items, value):
        require(value.id not in items, "DUPLICATE_ID", value.id)
        items[value.id] = value

    for index, o in enumerate(operations):
        try:
            if isinstance(o, AddTrack):
                add(tracks, o.track)
            elif isinstance(o, RemoveTrack):
                require(
                    o.id in tracks and not any(c.track == o.id for c in (*clips.values(), *t.gaps)),
                    "TRACK_IN_USE",
                    o.id,
                )
                del tracks[o.id]
            elif isinstance(o, Order):
                require(
                    len(o.ids) == len(tracks) and set(o.ids) == tracks.keys(),
                    "TRACK_ORDER_INVALID",
                    "order",
                )
                tracks = {id: tracks[id] for id in o.ids}
            elif isinstance(o, Enable):
                require(o.id in tracks, "TRACK_NOT_FOUND", o.id)
                tracks[o.id] = tracks[o.id].model_copy(update=dict(enabled=o.enabled))
            elif isinstance(o, Insert):
                add(clips, o.clip)
            elif isinstance(o, Scenes):
                t = t.model_copy(update=dict(graph=o.graph))
            elif isinstance(o, Configure):
                require(
                    not clips or o.settings.fps == t.settings.fps,
                    "CLIP_MAPPING_INVALID",
                    "cannot retime populated timeline",
                )
                t = t.model_copy(update=dict(settings=o.settings))
            elif isinstance(o, Mark):
                t = t.model_copy(update=dict(markers=(*t.markers, o.marker)))
            elif isinstance(o, Layout):
                t = t.model_copy(update=dict(gaps=o.gaps, transitions=o.transitions))
            elif isinstance(o, Bind):
                t = t.model_copy(update=dict(sources=(*t.sources, resolve(o))))
            elif isinstance(o, RelinkAsset):
                a, b = o.previous, o.asset
                require(
                    a in t.assets
                    and a.path != b.path
                    and re.fullmatch(r"asset\.[0-9a-f]{64}", b.provenance)
                    and (a.id, a.kind, a.sha256, asset_scope(a.path))
                    == (b.id, b.kind, b.sha256, asset_scope(b.path)),
                    "ASSET_BINDING_INVALID",
                    a.id,
                )
                t = t.model_copy(update=dict(assets=tuple(b if x == a else x for x in t.assets)))
            elif isinstance(o, AddAsset):
                t = t.model_copy(update=dict(assets=(*t.assets, o.asset)))
            else:
                require(o.id in clips, "CLIP_NOT_FOUND", o.id)
                selected = clips[o.id]
                for c in tuple(clips.values()):
                    if c.id != o.id and (not c.link or c.link != selected.link):
                        continue
                    a, b = c.span.start, c.span.end
                    if isinstance(o, Remove):
                        del clips[c.id]
                    elif isinstance(o, Move):
                        clips[c.id] = c.model_copy(
                            update=dict(span=FrameRange(start=o.start, end=o.start + b - a))
                        )
                    else:
                        require(
                            not c.audio
                            or not (c.audio.automation or c.audio.fade_in or c.audio.fade_out),
                            "CLIP_MAPPING_INVALID",
                            "remove automation or fades before trimming",
                        )
                        if isinstance(o, Trim):
                            require(
                                a <= o.span.start < o.span.end <= b, "CLIP_MAPPING_INVALID", c.id
                            )
                            clips[c.id] = c.model_copy(
                                update=dict(
                                    span=o.span,
                                    source_in=q(
                                        c.source_in.fraction
                                        + (o.span.start - a) / t.settings.fps.fraction
                                    ),
                                )
                            )
                        else:
                            require(a < o.frame < b, "CLIP_MAPPING_INVALID", c.id)
                            clips[c.id] = c.model_copy(
                                update=dict(span=FrameRange(start=a, end=o.frame))
                            )
                            add(
                                clips,
                                c.model_copy(
                                    update=dict(
                                        id=c.id + "." + o.suffix,
                                        link=c.link + "." + o.suffix if c.link else None,
                                        span=FrameRange(start=o.frame, end=b),
                                        source_in=q(
                                            c.source_in.fraction
                                            + (o.frame - a) / t.settings.fps.fraction
                                        ),
                                    )
                                ),
                            )
            require(
                len(clips) <= 2048 and len(tracks) <= 64 and len(t.sources) <= 64,
                "TIMELINE_LIMIT_EXCEEDED",
                o.op,
            )
        except TimelineError as e:
            e.details["operation_index"] = index
            raise
    t = t.model_copy(update=dict(tracks=tuple(tracks.values()), clips=tuple(clips.values())))
    return validate(Timeline.model_validate_json(t.model_dump_json()))
