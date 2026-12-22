"""Versioned media evidence contracts. Missing source metadata stays unknown."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import AfterValidator, BeforeValidator, Field, WithJsonSchema

from personalstudio.core.timebase import (
    ContractModel,
    FrameRate,
    NonNegativeInt,
    NonNegativeRational,
    Rational,
    TimeBase,
    WireInt,
    parse_bounded_json_integer,
)


def _relative_path(value: str) -> str:
    if (
        not value
        or value.startswith("/")
        or ":" in value
        or "\\" in value
        or any(ord(c) < 32 for c in value)
        or any(part in ("", ".", "..") for part in value.split("/"))
    ):
        raise ValueError("expected a portable relative path without traversal")
    return value


RelativePath = Annotated[
    str,
    Field(strict=True),
    AfterValidator(_relative_path),
    WithJsonSchema({"type": "string", "minLength": 1, "x-relative-path": True}),
]
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Identifier = Annotated[
    str, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")
]
SafeSmallInt = Annotated[
    int, Field(ge=0, le=2147483647, strict=True), BeforeValidator(parse_bounded_json_integer)
]
Dimension = Annotated[
    int, Field(gt=0, le=16384, strict=True), BeforeValidator(parse_bounded_json_integer)
]


MetadataLabel = Annotated[str, Field(min_length=1, max_length=128)]


class ColorMetadata(ContractModel):
    primaries: MetadataLabel | None = None
    transfer: MetadataLabel | None = None
    matrix: MetadataLabel | None = None
    range: Literal["limited", "full"] | None = None
    pixel_format: MetadataLabel | None = None
    alpha: Literal["none", "straight", "premultiplied"] | None = None


class StreamRecord(ContractModel):
    index: SafeSmallInt
    kind: Literal["video", "audio", "subtitle", "data", "attachment", "unknown"]
    codec: str | None = None
    time_base: TimeBase | None = None
    start_pts: WireInt | None = None
    start_time: Rational | None = None
    duration_pts: NonNegativeInt | None = None
    duration: NonNegativeRational | None = None
    duration_source: Literal["duration_pts", "stream_decimal"] | None = None
    width: Dimension | None = None
    height: Dimension | None = None
    average_frame_rate: FrameRate | None = None
    nominal_frame_rate: FrameRate | None = None
    frame_rate_mode: Literal["cfr", "vfr", "unknown"] = "unknown"
    frame_count: NonNegativeInt | None = None
    sample_rate: (
        Annotated[
            int,
            Field(gt=0, le=2147483647, strict=True),
            BeforeValidator(parse_bounded_json_integer),
        ]
        | None
    ) = None
    channels: (
        Annotated[
            int, Field(gt=0, le=1024, strict=True), BeforeValidator(parse_bounded_json_integer)
        ]
        | None
    ) = None
    channel_layout: str | None = None
    rotation_degrees: Rational | None = None
    color: ColorMetadata = Field(default_factory=ColorMetadata)
    warnings: tuple[str, ...] = ()


class MediaRecord(ContractModel):
    contract_version: Literal["1.0"] = "1.0"
    media_id: Identifier
    source_path: RelativePath
    source_location: Literal["workspace", "registered_external"] = "workspace"
    content_sha256: Sha256
    size_bytes: NonNegativeInt
    container: str | None = None
    duration: NonNegativeRational | None = None
    duration_source: Literal["format_decimal"] | None = None
    streams: tuple[StreamRecord, ...]
    probe_version: str | None = None
    warnings: tuple[str, ...] = ()

    @property
    def video_streams(self) -> tuple[StreamRecord, ...]:
        return tuple(s for s in self.streams if s.kind == "video")

    @property
    def audio_streams(self) -> tuple[StreamRecord, ...]:
        return tuple(s for s in self.streams if s.kind == "audio")


class ArtifactRef(ContractModel):
    path: RelativePath
    content_sha256: Sha256
    size_bytes: NonNegativeInt
    media_type: Annotated[str, Field(min_length=1)]
    producer: Annotated[str, Field(min_length=1)]
    parent_hashes: tuple[Sha256, ...] = ()
    codec: str | None = None
    frame_count: NonNegativeInt | None = None
    sample_count: NonNegativeInt | None = None
    duration: NonNegativeRational | None = None
    color: ColorMetadata = Field(default_factory=ColorMetadata)
