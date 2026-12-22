"""Resource admission and sampled monitoring, separate from atomic job ownership.

Memory values are bytes. Summed process RSS can count shared pages repeatedly and
miss short peaks; these checks are cooperative soft limits, not kernel quotas.
The database claim must enforce the heavy-job count atomically after admission.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

import psutil

from personalstudio.core.errors import ResourceAdmissionError

if TYPE_CHECKING:
    from personalstudio.core.config import ResourceLimits


class AdmissionStatus(StrEnum):
    ADMITTED = "ADMITTED"
    INSUFFICIENT_MEMORY = "INSUFFICIENT_MEMORY"
    INSUFFICIENT_DISK = "INSUFFICIENT_DISK"
    HEAVY_JOB_ACTIVE = "HEAVY_JOB_ACTIVE"
    INVALID_REQUIREMENTS = "INVALID_REQUIREMENTS"
    UNSUPPORTED_CAPABILITY = "UNSUPPORTED_CAPABILITY"
    PROCESS_MEMORY_LIMIT = "PROCESS_MEMORY_LIMIT"


@dataclass(frozen=True)
class ResourceSnapshot:
    available_ram_bytes: int
    disk_free_bytes: int
    total_ram_bytes: int = 0

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class AdmissionResult:
    status: AdmissionStatus
    reason: str
    snapshot: ResourceSnapshot
    warnings: tuple[str, ...] = ()

    @property
    def admitted(self) -> bool:
        return self.status == AdmissionStatus.ADMITTED

    @property
    def allowed(self) -> bool:
        return self.admitted

    def to_dict(self) -> dict:
        return {
            "status": self.status.value,
            "admitted": self.admitted,
            "reason": self.reason,
            "snapshot": self.snapshot.to_dict(),
            "warnings": list(self.warnings),
        }

    def require(self) -> AdmissionResult:
        if not self.admitted:
            raise ResourceAdmissionError(
                self.reason,
                operation="resource_admission",
                details={"admission": self.to_dict()},
                next_step="Wait for resources or revise the explicit job budget.",
                retryable=self.status
                in {
                    AdmissionStatus.INSUFFICIENT_MEMORY,
                    AdmissionStatus.INSUFFICIENT_DISK,
                    AdmissionStatus.HEAVY_JOB_ACTIVE,
                },
            )
        return self


class ResourceMonitor:
    def __init__(
        self,
        limits: ResourceLimits,
        workspace: Path,
        *,
        snapshot_provider: Callable[[], ResourceSnapshot] | None = None,
    ) -> None:
        self.limits = limits
        self.workspace = Path(workspace)
        self._provider = snapshot_provider

    def snapshot(self) -> ResourceSnapshot:
        if self._provider is not None:
            return self._provider()
        try:
            memory = psutil.virtual_memory()
            disk = shutil.disk_usage(self.workspace)
        except (OSError, psutil.Error) as exc:
            raise ResourceAdmissionError(
                "Resource readings are unavailable.",
                operation="resource_snapshot",
                details={"cause": type(exc).__name__},
                next_step="Check workspace access and retry diagnostics.",
            ) from None
        return ResourceSnapshot(memory.available, disk.free, memory.total)

    def admit(
        self,
        *,
        estimated_peak_bytes: int = 0,
        estimated_scratch_bytes: int = 0,
        active_heavy_jobs: int = 0,
        capability_available: bool = True,
    ) -> AdmissionResult:
        reading = self.snapshot()

        def result(status: AdmissionStatus, reason: str) -> AdmissionResult:
            return AdmissionResult(status, reason, reading)

        if any(
            type(value) is not int or value < 0
            for value in (
                estimated_peak_bytes,
                estimated_scratch_bytes,
                active_heavy_jobs,
                reading.available_ram_bytes,
                reading.disk_free_bytes,
            )
        ):
            return result(
                AdmissionStatus.INVALID_REQUIREMENTS,
                "Resource requirements and readings must be nonnegative integers.",
            )
        if not capability_available:
            return result(
                AdmissionStatus.UNSUPPORTED_CAPABILITY,
                "The requested capability is unavailable or unqualified.",
            )
        if estimated_peak_bytes > self.limits.process_rss_limit_bytes:
            return result(
                AdmissionStatus.INVALID_REQUIREMENTS,
                "The estimated process memory exceeds the configured job ceiling.",
            )
        if active_heavy_jobs >= self.limits.max_heavy_jobs:
            return result(
                AdmissionStatus.HEAVY_JOB_ACTIVE,
                "The configured concurrent heavy-job limit is reached.",
            )
        if reading.available_ram_bytes < estimated_peak_bytes + self.limits.min_available_ram_bytes:
            return result(
                AdmissionStatus.INSUFFICIENT_MEMORY,
                "Available system RAM cannot preserve the reserve for this job.",
            )
        if reading.disk_free_bytes < estimated_scratch_bytes + self.limits.disk_stop_bytes:
            return result(
                AdmissionStatus.INSUFFICIENT_DISK,
                "Workspace free space cannot preserve the stop threshold.",
            )
        warnings = ()
        if reading.disk_free_bytes - estimated_scratch_bytes < self.limits.scratch_headroom_bytes:
            warnings = ("Available scratch space is below preferred headroom.",)
        return AdmissionResult(
            AdmissionStatus.ADMITTED,
            "The resource snapshot permits admission; an atomic job claim is still required.",
            reading,
            warnings,
        )

    def check_running(self, rss_bytes: int) -> AdmissionResult:
        reading = self.snapshot()
        if any(
            type(value) is not int or value < 0
            for value in (rss_bytes, reading.available_ram_bytes, reading.disk_free_bytes)
        ):
            return AdmissionResult(
                AdmissionStatus.INVALID_REQUIREMENTS,
                "Sampled resource readings must be nonnegative integers.",
                reading,
            )
        if rss_bytes > self.limits.process_rss_limit_bytes:
            return AdmissionResult(
                AdmissionStatus.PROCESS_MEMORY_LIMIT,
                "Sampled job process-tree RSS exceeded its soft ceiling.",
                reading,
            )
        if reading.available_ram_bytes < self.limits.min_available_ram_bytes:
            return AdmissionResult(
                AdmissionStatus.INSUFFICIENT_MEMORY,
                "System available RAM fell below its reserve.",
                reading,
            )
        if reading.disk_free_bytes < self.limits.disk_stop_bytes:
            return AdmissionResult(
                AdmissionStatus.INSUFFICIENT_DISK,
                "Workspace free space fell below its stop threshold.",
                reading,
            )
        return AdmissionResult(AdmissionStatus.ADMITTED, "Within soft limits.", reading)
