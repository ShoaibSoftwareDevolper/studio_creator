"""Recoverable organization metadata and explicit bounded acquisition policy."""

from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from personalstudio.core.errors import StudioError


def now():
    return datetime.now(UTC).isoformat()


class AcquisitionError(StudioError):
    def __init__(self, code, message, **kwargs):
        self.code = code
        super().__init__(message, **kwargs)


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1] = 1
    id: str = Field(default_factory=lambda: uuid4().hex, pattern=r"^[0-9a-f]{32}$")
    kind: Literal["client", "project"]
    name: str
    directory: str
    path: str
    client_id: str | None = None
    created_at: str = Field(default_factory=now)
    updated_at: str = Field(default_factory=now)
    notes: str | None = None
    archived: bool = False
    brand: dict = Field(default_factory=dict)
    delivery: dict = Field(default_factory=dict)
    brief: str | None = None
    reference_notes: str | None = None
    status: str = "new"
    aspect: str = "16:9"
    resolution: tuple[int, int] = (1920, 1080)
    fps_num: int = Field(default=30, gt=0)
    fps_den: int = Field(default=1, gt=0)
    source_manifest: str = "Project/Sources"
    revision_metadata: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def valid_profile(self):
        from personalstudio.core.paths import validate_name
        from personalstudio.media.contracts import _relative_path

        validate_name(self.name)
        validate_name(self.directory)
        _relative_path(self.path)
        if any(type(x) is not int or not 0 < x <= 16384 for x in self.resolution):
            raise ValueError("Resolution dimensions must be between 1 and 16384")
        if self.kind == "project" and not self.client_id:
            raise ValueError("Project requires client identity")
        return self


class Limits(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    max_bytes: int = Field(default=100_000_000, gt=0, le=500_000_000)
    total_bytes: int = Field(default=300_000_000, gt=0, le=500_000_000)
    staging_bytes: int = Field(default=400_000_000, gt=0, le=1_000_000_000)
    files: int = Field(default=10, gt=0, le=50)
    deadline: float = Field(default=180, gt=0, le=1800)
    retries: int = Field(default=1, ge=0, le=3)
