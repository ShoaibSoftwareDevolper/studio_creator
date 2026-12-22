"""Stable, sanitized errors shared by adapters, CLI and persisted jobs."""

from __future__ import annotations

from typing import Any

from personalstudio.core.logging import redact, sanitize


class StudioError(Exception):
    code = "STUDIO_ERROR"
    exit_code = 1

    def __init__(
        self,
        message: str,
        *,
        operation: str = "",
        details: dict[str, Any] | None = None,
        next_step: str = "Inspect the operation and retry after correcting its inputs.",
        retryable: bool = False,
    ):
        self.message = redact(message)
        self.operation = redact(operation)
        self.details = sanitize(details or {})
        self.next_step = redact(next_step)
        self.retryable = retryable
        super().__init__(self.message)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "category": type(self).__name__,
            "message": self.message,
            "operation": self.operation,
            "next_step": self.next_step,
            "retryable": self.retryable,
            "details": self.details,
        }

    as_dict = to_dict


class ConfigurationError(StudioError):
    code = "CONFIGURATION_INVALID"
    exit_code = 2


class WorkspacePathError(StudioError):
    code = "WORKSPACE_PATH_DENIED"
    exit_code = 2


class DependencyUnavailableError(StudioError):
    code = "DEPENDENCY_UNAVAILABLE"
    exit_code = 3


class MediaProbeError(StudioError):
    code = "MEDIA_PROBE_FAILED"
    exit_code = 3


class ProcessExecutionError(StudioError):
    code = "PROCESS_FAILED"
    exit_code = 4


class ProcessTimeoutError(ProcessExecutionError):
    code = "PROCESS_TIMEOUT"


class ProcessCancelledError(ProcessExecutionError):
    code = "PROCESS_CANCELLED"
    exit_code = 130


class ResourceAdmissionError(StudioError):
    code = "RESOURCE_ADMISSION_DENIED"
    exit_code = 5


class JobStateError(StudioError):
    code = "JOB_STATE_INVALID"
    exit_code = 6


class SerializationError(StudioError):
    code = "SERIALIZATION_INVALID"
    exit_code = 2


class StorageError(StudioError):
    code = "STORAGE_FAILED"
    exit_code = 6


class ContractValidationError(StudioError):
    code = "CONTRACT_INVALID"
    exit_code = 2
