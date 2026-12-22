"""Renderer boundary only: this module neither imports nor runs a renderer."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import BeforeValidator, ConfigDict, Field, model_validator

from personalstudio.core.timebase import (
    ContractModel,
    FrameRange,
    FrameRate,
    NonNegativeInt,
    NonNegativeRational,
    PositiveInt,
    parse_bounded_json_integer,
)
from personalstudio.media.contracts import (
    ArtifactRef,
    ColorMetadata,
    Dimension,
    Identifier,
    RelativePath,
    Sha256,
)


class Resolution(ContractModel):
    width: Dimension
    height: Dimension


class RenderColorPolicy(ContractModel):
    model_config = ConfigDict(json_schema_extra={"x-render-color": True})
    working_space: Annotated[str, Field(min_length=1)]
    working_transfer: Literal["linear", "srgb", "bt709"]
    compositing_domain: Literal["linear", "encoded"]
    linear_light_required: bool
    output: ColorMetadata

    @model_validator(mode="after")
    def explicit_output(self) -> Self:
        if any(
            getattr(self.output, name) is None
            for name in ("primaries", "transfer", "matrix", "range", "pixel_format", "alpha")
        ):
            raise ValueError("renderer output color and alpha must be explicit")
        if self.linear_light_required and (
            self.compositing_domain != "linear" or self.working_transfer != "linear"
        ):
            raise ValueError("linear-light work must precede any encoded/browser flattening")
        return self


class RendererResources(ContractModel):
    cpu_threads: Annotated[int, Field(gt=0, le=256), BeforeValidator(parse_bounded_json_integer)]
    browser_workers: Annotated[int, Field(gt=0, le=16), BeforeValidator(parse_bounded_json_integer)]
    memory_limit_bytes: PositiveInt
    timeout_seconds: PositiveInt
    max_output_bytes: PositiveInt


class RendererRequest(ContractModel):
    model_config = ConfigDict(json_schema_extra={"x-render-request": True})
    contract_version: Literal["1.0"] = "1.0"
    job_id: Identifier
    scene_id: Identifier
    revision_hash: Sha256
    input_manifest: tuple[ArtifactRef, ...]
    output_destination: RelativePath
    resolution: Resolution
    frame_rate: FrameRate
    frame_range: FrameRange
    profile: Literal["draft", "review", "final", "diagnostic"]
    color: RenderColorPolicy
    resources: RendererResources
    backend: Annotated[str, Field(min_length=1, max_length=128)]
    # Narrow foundation options. Nested backend plans belong to later versioned schemas.
    backend_options: dict[
        str,
        str
        | bool
        | Annotated[
            int, Field(ge=-2147483648, le=2147483647), BeforeValidator(parse_bounded_json_integer)
        ]
        | None,
    ] = Field(default_factory=dict)

    @model_validator(mode="after")
    def nonempty(self) -> Self:
        if self.frame_range.count == 0:
            raise ValueError("renderer requests require at least one frame")
        if len({item.path for item in self.input_manifest}) != len(self.input_manifest):
            raise ValueError("input manifest paths must be unique")
        if self.output_destination in {item.path for item in self.input_manifest}:
            raise ValueError("renderer output must not overwrite an input")
        return self


class RendererError(ContractModel):
    code: Annotated[str, Field(min_length=1)]
    operation: Annotated[str, Field(min_length=1)]
    message: Annotated[str, Field(min_length=1)]
    retryable: bool = False
    next_step: str = ""


class RenderValidation(ContractModel):
    status: Literal["passed", "failed", "not_run"]
    checks: tuple[str, ...] = ()
    # Tags and pixel fidelity are distinct; neither implies the other.
    color_metadata_matches: bool | None = None
    calibrated_color_verified: bool | None = None


class RendererResult(ContractModel):
    model_config = ConfigDict(json_schema_extra={"x-render-result": True})
    contract_version: Literal["1.0"] = "1.0"
    job_id: Identifier
    scene_id: Identifier
    revision_hash: Sha256
    status: Literal["succeeded", "failed", "cancelled"]
    artifacts: tuple[ArtifactRef, ...]
    actual_frame_count: NonNegativeInt
    actual_resolution: Resolution | None
    elapsed: NonNegativeRational
    validation: RenderValidation
    warnings: tuple[str, ...] = ()
    errors: tuple[RendererError, ...] = ()

    @model_validator(mode="after")
    def coherent_result(self) -> Self:
        if self.status == "succeeded":
            if (
                not self.artifacts
                or self.actual_frame_count == 0
                or self.actual_resolution is None
                or self.errors
                or self.validation.status != "passed"
            ):
                raise ValueError(
                    "success requires output, frame evidence and passed validation without errors"
                )
        elif not self.errors:
            raise ValueError("failed/cancelled results require structured errors")
        return self


def validate_result_for_request(request: RendererRequest, result: RendererResult) -> RendererResult:
    """Check relational evidence; byte hashes/probing remain the future orchestrator's duty."""
    from personalstudio.core.errors import ContractValidationError

    if (result.job_id, result.scene_id, result.revision_hash) != (
        request.job_id,
        request.scene_id,
        request.revision_hash,
    ):
        raise ContractValidationError(
            "Renderer result identity differs from the request", operation="renderer.result"
        )
    if result.status == "succeeded":
        if (
            result.actual_frame_count != request.frame_range.count
            or result.actual_resolution != request.resolution
        ):
            raise ContractValidationError(
                "Renderer result dimensions/count differ from the request",
                operation="renderer.result",
            )
        if request.output_destination not in {artifact.path for artifact in result.artifacts}:
            raise ContractValidationError(
                "Renderer result omits the requested output destination",
                operation="renderer.result",
            )
    return result


def schema_documents() -> dict[str, dict]:
    """Authoritative wire schemas; custom keywords cover cross-field exact invariants."""
    from personalstudio.media.contracts import MediaRecord

    models = {
        "renderer-request": RendererRequest,
        "renderer-result": RendererResult,
        "media-record": MediaRecord,
    }
    result = {}
    for name, model in models.items():
        schema = model.model_json_schema(mode="serialization")
        schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
        schema["$id"] = f"urn:personalstudio:{name}:1.0"
        schema["$comment"] = (
            "Generated from Pydantic; do not edit. x-* assertion keywords require the PersonalStudio binding."
        )
        result[f"{name}.schema.json"] = schema
    return result
