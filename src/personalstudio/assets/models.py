"""Bounded public inputs and location-specific catalog records."""

import re
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from personalstudio.core.errors import StudioError
from personalstudio.core.hashing import content_hash
from personalstudio.core.logging import redact
from personalstudio.media.contracts import RelativePath, Sha256


class AssetError(StudioError):
    def __init__(self, code, message):
        self.code = "ASSET_" + code
        super().__init__(
            message,
            operation="assets",
            next_step="Check scope, original bytes and scan coverage before retrying.",
        )


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)


Scope = Literal["global", "client", "project"]
Category = Literal["image", "video", "audio", "font", "resource"]
Text = Annotated[str, Field(min_length=1, max_length=512)]
Tag = Annotated[str, Field(min_length=1, max_length=64)]
Tags = Annotated[list[Tag], Field(max_length=32)]
Origin = Literal["USER_AUTHORED", "AGENT_OBSERVED", "INFERRED"]
Validation = Literal["qualified", "unsupported", "invalid", "limited"]
Availability = Literal["available", "missing", "blocked"]
Permission = Literal["unknown", "permitted", "restricted", "denied"]


def safe(value):
    return redact(" ".join(str(value).split()))[:512]


class Annotation(Model):
    origin: Origin
    tags: Tags = []
    description: Text | None = None
    collections: Tags = []
    notes: Text | None = None
    preferred: Tags = []
    rejected: Tags = []
    favorite: bool | None = None
    review: Literal["pending", "selected", "rejected"] | None = None
    creator: Text | None = None
    license: Text | None = None
    permission: Permission | None = None
    source: Text | None = None
    generation: Text | None = None
    tool_version: Text | None = None
    parents: list[Sha256] = Field(default=[], max_length=8)

    @model_validator(mode="after")
    def guard(self):
        if self.origin != "USER_AUTHORED" and (
            self.permission is not None or self.favorite is not None
        ):
            raise ValueError("Only the owner declares permission or favorite")
        for v in self.model_dump().values():
            for x in v if isinstance(v, list) else [v]:
                if isinstance(x, str) and (
                    not x.strip() or safe(x) != x or re.search(r"(?i)https?://|[?&](sig|key)=", x)
                ):
                    raise ValueError("Use plain bounded notes and safe source references")
        return self


class Requirement(Model):
    schema_version: Literal[1] = 1
    purpose: Text = "discover"
    category: Category | None = None
    query: str = Field(default="", max_length=240)
    filename: Tag | None = None
    tags: Tags = []
    scopes: list[Scope] = Field(default=[], max_length=3)
    min_width: int | None = Field(default=None, ge=1)
    min_height: int | None = Field(default=None, ge=1)
    aspect: Literal["portrait", "landscape", "square"] | None = None
    ratio: str | None = Field(default=None, pattern=r"^[1-9]\d{0,5}/[1-9]\d{0,5}$")
    transparent: bool | None = None
    min_seconds: float | None = Field(default=None, ge=0)
    max_seconds: float | None = Field(default=None, ge=0)
    characters: Text | None = None
    font_family: Text | None = None
    font_weight: int | None = Field(default=None, ge=1, le=1000)
    width_class: int | None = Field(default=None, ge=1, le=9)
    font_styles: list[
        Literal["condensed", "regular", "bold", "serif", "sans-serif", "monospace", "italic"]
    ] = Field(default=[], max_length=7)
    availability: Availability | None = "available"
    validation: Validation | None = None
    permission: Permission | None = None
    acquired: bool | None = None
    favorite: bool | None = None
    prefer: Tags = []
    color: str | None = Field(default=None, pattern=r"^#[a-fA-F0-9]{6}$")
    motion: Text | None = None
    composition: Text | None = None
    creation_method: Text | None = None

    @model_validator(mode="after")
    def limits(self):
        if (
            self.min_seconds is not None
            and self.max_seconds is not None
            and self.min_seconds > self.max_seconds
        ):
            raise ValueError("Inverted duration")
        return self


class Preview(Model):
    key: Sha256
    sha256: Sha256


class Extraction(Model):
    category: Category
    format: Tag
    validation: Validation
    metadata: dict = {}
    measured: Tags = []
    limitations: Tags = []
    preview: Preview | None = None


class AcquisitionLink(Model):
    job_id: Tag
    media_id: Text
    creator: Text | None = None
    license: Text | None = None
    parent_sha256: Sha256 | None = None


class Record(Model):
    schema_version: Literal[1] = 1
    location_id: Sha256
    catalog_id: Sha256
    sha256: Sha256
    scope: Scope
    client_id: str | None
    project_id: str | None
    path: RelativePath
    filename: str
    discovered: str
    verified: str
    size: int = Field(gt=0)
    state: list[int] = Field(min_length=5, max_length=5)
    recipe: Sha256
    lineage: Sha256 | None = None
    previous_sha256: Sha256 | None = None
    availability: Availability = "available"
    acquired: list[AcquisitionLink] = Field(default=[], max_length=32)
    annotations: dict[Origin, Annotation] = {}
    extraction: Extraction

    @property
    def permission(self):
        a = self.annotations.get("USER_AUTHORED")
        return a.permission if a and a.permission else "unknown"

    @model_validator(mode="after")
    def identities(self):
        if (
            self.filename != Path(self.path).name
            or self.size != self.state[0]
            or self.location_id != location(self.scope, self.client_id, self.project_id, self.path)
            or self.catalog_id != catalog(self.location_id, self.sha256)
            or any(k != v.origin for k, v in self.annotations.items())
        ):
            raise ValueError("Location or content identity mismatch")
        return self


def location(scope, client, project, path):
    return content_hash([scope, client, project, str(path)])


def catalog(loc, sha):
    return content_hash([loc, sha])
