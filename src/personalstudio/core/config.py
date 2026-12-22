"""One typed configuration authority with explicit, auditable precedence."""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from personalstudio.core.atomic import directory_fd
from personalstudio.core.errors import ConfigurationError, SerializationError
from personalstudio.core.paths import WorkspacePaths
from personalstudio.core.serialization import canonical_json_bytes, loads_json
from personalstudio.core.timebase import FrameRate

GiB = 1024**3
PositiveInteger = Annotated[int, Field(strict=True, gt=0)]
NonNegativeInteger = Annotated[int, Field(strict=True, ge=0)]


class ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


class ResourceLimits(ConfigModel):
    max_heavy_jobs: PositiveInteger = 1
    browser_concurrency: PositiveInteger = 1
    cpu_budget: PositiveInteger = 4
    process_rss_limit_bytes: PositiveInteger = 4 * GiB
    min_available_ram_bytes: NonNegativeInteger = 3 * GiB
    disk_stop_bytes: NonNegativeInteger = 8 * GiB
    scratch_headroom_bytes: NonNegativeInteger = 12 * GiB
    cache_quota_bytes: PositiveInteger = 4 * GiB

    @model_validator(mode="after")
    def coherent(self) -> Self:
        if self.scratch_headroom_bytes < self.disk_stop_bytes:
            raise ValueError("preferred scratch headroom must be >= the disk stop threshold")
        if self.browser_concurrency > self.cpu_budget:
            raise ValueError("browser concurrency must not exceed the logical CPU budget")
        return self


class RenderDefaults(ConfigModel):
    profile: Literal["draft", "review", "master"] = "review"
    aspect: Literal["landscape", "portrait", "square"] = "landscape"
    frame_rate: FrameRate = Field(default_factory=lambda: FrameRate(num=30, den=1))
    enable_60_fps: bool = False

    @model_validator(mode="after")
    def qualified_rates(self) -> Self:
        ordinary = {
            Fraction(24),
            Fraction(25),
            Fraction(30),
            Fraction(24000, 1001),
            Fraction(30000, 1001),
        }
        optional = {Fraction(60), Fraction(60000, 1001)}
        rate = self.frame_rate.fraction
        if rate in optional and not self.enable_60_fps:
            raise ValueError(
                "60-class FPS requires explicit enable_60_fps and workload qualification"
            )
        if rate not in ordinary | optional:
            raise ValueError(
                "render rate must be a supported deliberate integer or fractional rate"
            )
        return self

    def dimensions(self, profile: str | None = None, aspect: str | None = None) -> tuple[int, int]:
        short_side = {"draft": 360, "review": 720, "master": 1080}[profile or self.profile]
        long_side = short_side * 16 // 9
        chosen = aspect or self.aspect
        if chosen == "landscape":
            return long_side, short_side
        if chosen == "portrait":
            return short_side, long_side
        if chosen == "square":
            return short_side, short_side
        raise ValueError("unknown aspect")


class StudioConfig(ConfigModel):
    schema_version: Literal[1] = 1
    resources: ResourceLimits = Field(default_factory=ResourceLimits)
    render: RenderDefaults = Field(default_factory=RenderDefaults)
    external_read_roots: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def explicit_external_roots(self) -> Self:
        for root in self.external_read_roots:
            path = Path(root)
            if not path.is_absolute() or ".." in path.parts or path == Path(path.anchor):
                raise ValueError("external read roots must be explicit absolute, non-root paths")
        return self


ENV_OVERRIDES = {
    "STUDIO_MAX_HEAVY_JOBS": "resources.max_heavy_jobs",
    "STUDIO_BROWSER_CONCURRENCY": "resources.browser_concurrency",
    "STUDIO_CPU_BUDGET": "resources.cpu_budget",
    "STUDIO_RSS_LIMIT_BYTES": "resources.process_rss_limit_bytes",
    "STUDIO_RAM_RESERVE_BYTES": "resources.min_available_ram_bytes",
    "STUDIO_DISK_STOP_BYTES": "resources.disk_stop_bytes",
    "STUDIO_SCRATCH_HEADROOM_BYTES": "resources.scratch_headroom_bytes",
    "STUDIO_CACHE_QUOTA_BYTES": "resources.cache_quota_bytes",
    "STUDIO_PROFILE": "render.profile",
    "STUDIO_ASPECT": "render.aspect",
    "STUDIO_ENABLE_60_FPS": "render.enable_60_fps",
    "STUDIO_FPS": "render.frame_rate",
}


def _leaves(value: dict, prefix="") -> dict[str, Any]:
    result = {}
    for key, item in value.items():
        name = f"{prefix}.{key}" if prefix else key
        result.update(_leaves(item, name) if isinstance(item, dict) else {name: item})
    return result


def _merge(target: dict, update: dict, sources: dict, source: str, prefix=""):
    for key, value in update.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge(target[key], value, sources, source, name)
        else:
            target[key] = value
            sources[name] = source


def _set(target, dotted, value, sources, source):
    parts = dotted.split(".")
    current = target
    for part in parts[:-1]:
        if not isinstance(current.get(part), dict):
            raise ConfigurationError("Unknown configuration override", details={"field": dotted})
        current = current[part]
    if parts[-1] not in current:
        raise ConfigurationError("Unknown configuration override", details={"field": dotted})
    if isinstance(value, dict) and isinstance(current[parts[-1]], dict):
        # Partial branch overrides preserve lower-precedence sibling values and
        # their original provenance, just like workspace object merging.
        _merge(current[parts[-1]], value, sources, source, dotted)
    else:
        current[parts[-1]] = value
        sources[dotted] = source


@dataclass(frozen=True)
class LoadedConfig:
    config: StudioConfig
    sources: dict[str, str]
    workspace: Path

    def to_dict(self) -> dict:
        values = self.config.model_dump(mode="json")
        values["external_read_roots"] = [
            f"[external-read-root:{i}]" for i, _ in enumerate(self.config.external_read_roots)
        ]
        return {
            "configuration": values,
            "sources": dict(sorted(self.sources.items())),
            "precedence": ["defaults", "workspace", "supported_environment", "explicit_cli"],
        }


def _read_configuration(path: Path) -> bytes:
    """Read a regular managed file without following links or blocking on FIFOs."""
    limit = 1_048_576
    with directory_fd(path.parent) as parent:
        descriptor = os.open(
            path.name,
            os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
            dir_fd=parent,
        )
        try:
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode):
                raise ConfigurationError("Configuration must be a regular JSON file")
            if info.st_size > limit:
                raise ConfigurationError("Configuration exceeds the 1 MiB input bound")
            # Bound actual bytes too: a regular file may grow after fstat.
            data = bytearray()
            while len(data) <= limit:
                chunk = os.read(descriptor, min(65536, limit + 1 - len(data)))
                if not chunk:
                    break
                data.extend(chunk)
            if len(data) > limit:
                raise ConfigurationError("Configuration exceeds the 1 MiB input bound")
            return bytes(data)
        finally:
            os.close(descriptor)


def load_config(
    workspace: str | Path,
    *,
    config_file: str | Path | None = None,
    environ: dict[str, str] | None = None,
    overrides: dict[str, Any] | None = None,
) -> LoadedConfig:
    paths = WorkspacePaths(workspace)
    selected = paths.read_path(config_file or "config/studio.json")
    values = StudioConfig().model_dump(mode="json")
    sources = {name: "default" for name in _leaves(values)}
    if selected.exists():
        try:
            update = loads_json(_read_configuration(selected))
            if not isinstance(update, dict):
                raise ConfigurationError("Workspace configuration must be a JSON object")
            _merge(
                values, update, sources, "workspace:" + selected.relative_to(paths.root).as_posix()
            )
        except (OSError, SerializationError) as exc:
            raise ConfigurationError(
                "Cannot read a valid workspace configuration",
                operation="load_config",
                next_step="Provide a readable JSON object without duplicate keys or non-finite numbers.",
            ) from exc
    elif config_file is not None:
        raise ConfigurationError("Explicit configuration file is missing", operation="load_config")
    env = os.environ if environ is None else environ
    for name, dotted in ENV_OVERRIDES.items():
        if name not in env:
            continue
        raw = env[name]
        try:
            if name == "STUDIO_FPS":
                rate = Fraction(raw)
                value = FrameRate.from_fraction(rate).model_dump(mode="json")
            elif name in {"STUDIO_PROFILE", "STUDIO_ASPECT"}:
                value = raw
            else:
                value = loads_json(raw)
            _set(values, dotted, value, sources, "environment:" + name)
        except (ValueError, ZeroDivisionError, SerializationError) as exc:
            raise ConfigurationError(
                "Invalid supported environment override", details={"variable": name}
            ) from exc
    for key, value in (overrides or {}).items():
        _set(values, key, value, sources, "explicit_cli")
    try:
        # JSON mode enforces exact decimal-string rational wire representation.
        config = StudioConfig.model_validate_json(canonical_json_bytes(values))
    except (ValidationError, SerializationError) as exc:
        details = (
            {"issues": exc.errors(include_input=False, include_context=False, include_url=False)}
            if isinstance(exc, ValidationError)
            else {}
        )
        raise ConfigurationError(
            "Effective configuration failed validation",
            operation="load_config",
            details=details,
            next_step="Correct the reported fields; values are never silently clamped.",
        ) from exc
    return LoadedConfig(config, sources, paths.root)


def parse_cli_overrides(items: list[str]) -> dict[str, Any]:
    result = {}
    for item in items:
        if "=" not in item:
            raise ConfigurationError("Override syntax is dotted.field=JSON-value")
        key, text = item.split("=", 1)
        if key in result:
            raise ConfigurationError("Duplicate explicit override", details={"field": key})
        try:
            value = loads_json(text)
        except SerializationError:
            # Enum values need no shell-escaped JSON quotes; other wrong types fail validation.
            value = text
        result[key] = value
    return result
