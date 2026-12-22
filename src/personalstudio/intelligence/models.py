"""Versioned evidence contracts sharing the canonical exact-time primitives."""

from fractions import Fraction
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from personalstudio.core.errors import StudioError
from personalstudio.core.hashing import content_hash
from personalstudio.core.timebase import Rational
from personalstudio.media.contracts import MediaRecord


class AnalysisError(StudioError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(
            message,
            operation="intelligence",
            next_step="Inspect evidence coverage and supported limits; preserve originals",
        )


def rational(value):
    if isinstance(value, (float, bool)):
        raise ValueError("exact time requires integers, decimal text or Fraction, not floats")
    return Rational.from_fraction(Fraction(value)).model_dump(mode="json")


def fraction(value):
    return Rational.model_validate(value).fraction


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Recipe(Model):
    schema_version: Literal[1] = 1
    profile: Literal["quick", "standard", "deep"] = "quick"
    video_stream: int | None = Field(default=None, ge=0)
    audio_stream: int | None = Field(default=None, ge=0)
    start: Rational = Field(default_factory=lambda: Rational(num=0, den=1))
    end: Rational | None = None
    max_seconds: int = Field(default=60, ge=1, le=300)
    max_frames: int = Field(default=3600, ge=1, le=18000)
    max_images: int = Field(default=24, ge=1, le=96)
    analysis_width: int = Field(default=320, ge=64, le=720)
    threshold: float = Field(default=27.0, gt=0, le=255)
    min_shot_seconds: float = Field(default=0.25, ge=0, le=10)
    motion: Literal["sparse", "dense", "none"] = "sparse"
    sample_rate: Literal[16000, 48000] = 16000
    scratch_bytes: int = Field(default=400_000_000, ge=1_000_000, le=1_000_000_000)
    timeout: int = Field(default=180, ge=1, le=1800)

    @model_validator(mode="after")
    def ranges(self):
        if self.start.fraction < 0 or (self.end and self.end.fraction <= self.start.fraction):
            raise ValueError("source range must be nonnegative and nonempty")
        if self.end and self.end.fraction - self.start.fraction > self.max_seconds:
            raise ValueError("requested range exceeds explicit duration limit")
        return self


class Ingestion(Model):
    schema_version: Literal[1] = 1
    ingestion_id: str
    media_id: str
    acquisition_id: str | None = None
    source_role: Literal["Raw", "References", "Assets"]
    source: MediaRecord
    client_id: str
    project_id: str
    source_clock_status: str = "UNINDEXED"
    proxy_status: str = "NOT_REQUESTED"
    analysis_status: str = "NOT_REQUESTED"
    recipe: str = "ingestion-v1"
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def identities(self):
        if (
            self.media_id != self.source.media_id
            or self.media_id != f"media:{self.source.content_sha256}"
        ):
            raise ValueError("source identity mismatch")
        if self.source.source_location != "workspace":
            raise ValueError("ingestion requires a registered workspace source")
        expected = content_hash(
            {
                "source": self.source.content_sha256,
                "path": self.source.source_path,
                "project": self.project_id,
                "role": self.source_role,
                "schema": self.schema_version,
            }
        )
        if self.ingestion_id != expected:
            raise ValueError("ingestion identity differs from source/project/role binding")
        return self


class TranscriptSegment(Model):
    start: Rational
    end: Rational
    text: str = Field(max_length=10000)
    confidence: float | None = Field(default=None, ge=0, le=1)
    uncertainty: str = Field(max_length=2000)
    kind: Literal["segment", "word", "speech_candidate"] = "segment"

    @model_validator(mode="after")
    def ordered(self):
        if self.start.fraction < 0 or self.end.fraction <= self.start.fraction:
            raise ValueError("transcript interval must be nonempty")
        return self


class Transcript(Model):
    schema_version: Literal[1] = 1
    media_id: str
    stream_index: int = Field(ge=0)
    source_origin: Rational
    provenance: str = Field(min_length=1, max_length=2000)
    language: str | None = Field(default=None, max_length=100)
    status: Literal["IMPORTED_UNVERIFIED", "HUMAN_REVIEWED"] = "IMPORTED_UNVERIFIED"
    segments: list[TranscriptSegment] = Field(max_length=10000)


class Observation(Model):
    classification: Literal["OBSERVED", "INFERRED", "PROPOSED", "UNKNOWN"]
    text: str = Field(min_length=1, max_length=4000)
    evidence: list[str] = Field(min_length=1, max_length=32)
    limitations: str = Field(min_length=1, max_length=2000)


class Interpretation(Model):
    schema_version: Literal[1] = 1
    analysis_id: str
    author: str = Field(min_length=1, max_length=200)
    coverage: str = Field(min_length=1, max_length=2000)
    audio_listened: bool = False
    observations: list[Observation] = Field(max_length=100)
