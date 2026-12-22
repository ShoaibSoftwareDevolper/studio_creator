"""Persistent single-host job leases and atomic heavy-job claims."""

from __future__ import annotations

import math
import os
import re
import sqlite3
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

import psutil

from personalstudio.core.errors import JobStateError, SerializationError, StorageError
from personalstudio.core.serialization import canonical_json_bytes, loads_json
from personalstudio.storage.database import Database


class JobState(StrEnum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    INTERRUPTED = "INTERRUPTED"


TRANSITIONS = {
    JobState.QUEUED: {JobState.RUNNING, JobState.CANCELLED},
    JobState.RUNNING: {
        JobState.SUCCEEDED,
        JobState.FAILED,
        JobState.CANCELLED,
        JobState.INTERRUPTED,
    },
    JobState.FAILED: {JobState.QUEUED},
    JobState.INTERRUPTED: {JobState.QUEUED},
    JobState.SUCCEEDED: set(),
    JobState.CANCELLED: set(),
}


@dataclass(frozen=True)
class Job:
    id: str
    kind: str
    state: JobState
    heavy: bool
    created_at: str
    started_at: str | None
    completed_at: str | None
    input_identity: Any
    metadata: dict[str, Any]
    artifacts: list[dict[str, Any]]
    error: dict[str, Any] | None
    attempt: int
    owner_token: str | None = field(repr=False)
    owner_pid: int | None
    owner_created_at: float | None
    owner_boot_time: float | None
    heartbeat_at: float | None
    lease_expires_at: float | None
    cancel_requested: bool

    def as_dict(self, *, include_ownership: bool = False) -> dict[str, Any]:
        result = asdict(self)
        result["state"] = self.state.value
        if not include_ownership:
            for key in ("owner_token", "owner_pid", "owner_created_at", "owner_boot_time"):
                result.pop(key)
        return result


def _json(value: Any) -> str:
    return canonical_json_bytes(value).decode("utf-8")


def _timestamp(now: float) -> str:
    return datetime.fromtimestamp(now, UTC).isoformat()


def _job(row: sqlite3.Row) -> Job:
    try:
        data = dict(row)
        data["state"] = JobState(data["state"])
        for name in ("input_identity", "metadata", "artifacts", "error"):
            data[name] = loads_json(data[name]) if data[name] is not None else None
        if (
            not isinstance(data["metadata"], dict)
            or not isinstance(data["artifacts"], list)
            or any(not isinstance(item, dict) for item in data["artifacts"])
            or (data["error"] is not None and not isinstance(data["error"], dict))
        ):
            raise ValueError("Invalid persisted record shape")
        for name in ("heavy", "cancel_requested"):
            data[name] = bool(data[name])
        return Job(**data)
    except (ValueError, TypeError, KeyError, SerializationError) as error:
        raise StorageError(
            "Persisted job record is invalid.",
            operation="jobs.load",
            next_step="Inspect the operational database; preserve canonical project files.",
        ) from error


def owner_is_dead(job: Job) -> bool:
    """Prove the saved local owner is gone; uncertainty never recovers a job.

    PID reuse is distinguished using creation time within the same boot-clock
    epoch. A changed boot timestamp with an existing PID is uncertain (the wall
    clock might have moved), so it is NOT sufficient to interrupt a job. Database
    storage is single-host only; copying it between live hosts is unsupported.
    """
    if any(value is None for value in (job.owner_pid, job.owner_created_at, job.owner_boot_time)):
        return False
    try:
        process = psutil.Process(job.owner_pid)
        if not math.isclose(psutil.boot_time(), job.owner_boot_time, abs_tol=0.01, rel_tol=0):
            return False
        if not math.isclose(process.create_time(), job.owner_created_at, abs_tol=0.001, rel_tol=0):
            return True
        return process.status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True
    except (psutil.AccessDenied, OSError):
        return False


class JobStore:
    def __init__(
        self,
        database: Database,
        *,
        max_heavy_jobs: int = 1,
        lease_seconds: float = 30,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if type(max_heavy_jobs) is not int or max_heavy_jobs < 1:
            raise JobStateError(
                "Heavy-job capacity must be a positive integer.", operation="jobs.configure"
            )
        if (
            type(lease_seconds) not in (int, float)
            or not math.isfinite(lease_seconds)
            or lease_seconds <= 0
        ):
            raise JobStateError(
                "Lease duration must be finite and positive.", operation="jobs.configure"
            )
        self.database = database
        self.max_heavy_jobs = max_heavy_jobs
        self.lease_seconds = lease_seconds
        self.clock = clock

    @staticmethod
    def _row(connection: sqlite3.Connection, job_id: str) -> sqlite3.Row:
        row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise JobStateError(
                "Job does not exist.", operation="jobs.lookup", details={"job_id": job_id}
            )
        return row

    @staticmethod
    def _event(
        connection: sqlite3.Connection,
        job_id: str,
        previous: str | None,
        state: str,
        now: float,
        details: dict[str, Any] | None = None,
    ) -> None:
        connection.execute(
            "INSERT INTO job_events(job_id, previous_state, state, recorded_at, details) "
            "VALUES (?, ?, ?, ?, ?)",
            (job_id, previous, state, _timestamp(now), _json(details or {})),
        )

    def create(
        self,
        kind: str,
        *,
        input_identity: Any = None,
        heavy: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> Job:
        if not isinstance(kind, str) or not re.fullmatch(r"[a-z][a-z0-9._-]{0,63}", kind):
            raise JobStateError(
                "Job kind must be a short lowercase identifier.", operation="jobs.create"
            )
        if type(heavy) is not bool or (metadata is not None and not isinstance(metadata, dict)):
            raise JobStateError(
                "Job heavy flag and metadata have invalid types.", operation="jobs.create"
            )
        job_id, now = uuid.uuid4().hex, self.clock()
        with self.database.transaction() as connection:
            connection.execute(
                "INSERT INTO jobs(id,kind,state,heavy,created_at,input_identity,metadata) "
                "VALUES (?,?,?,?,?,?,?)",
                (
                    job_id,
                    kind,
                    JobState.QUEUED,
                    int(heavy),
                    _timestamp(now),
                    _json(input_identity),
                    _json(metadata or {}),
                ),
            )
            self._event(connection, job_id, None, JobState.QUEUED, now)
            return _job(self._row(connection, job_id))

    def get(self, job_id: str) -> Job:
        with self.database.connect() as connection:
            return _job(self._row(connection, job_id))

    def list(self, *, state: JobState | str | None = None) -> list[Job]:
        with self.database.connect() as connection:
            if state is None:
                rows = connection.execute("SELECT * FROM jobs ORDER BY created_at, id")
            else:
                rows = connection.execute(
                    "SELECT * FROM jobs WHERE state=? ORDER BY created_at,id", (JobState(state),)
                )
            return [_job(row) for row in rows]

    def counts(self) -> dict[str, int]:
        counts = {state.value: 0 for state in JobState}
        with self.database.connect() as connection:
            counts.update(
                dict(connection.execute("SELECT state,count(*) FROM jobs GROUP BY state"))
            )
        return counts

    def claim(self, job_id: str | None = None) -> Job | None:
        """Check capacity and claim under the SAME BEGIN IMMEDIATE transaction."""
        with self.database.transaction() as connection:
            active = connection.execute(
                "SELECT count(*) FROM jobs WHERE state='RUNNING' AND heavy=1"
            ).fetchone()[0]
            if job_id is None:
                row = connection.execute(
                    "SELECT * FROM jobs WHERE state='QUEUED' AND (heavy=0 OR ? < ?) "
                    "ORDER BY created_at,id LIMIT 1",
                    (active, self.max_heavy_jobs),
                ).fetchone()
            else:
                row = self._row(connection, job_id)
            if row is None or row["state"] != JobState.QUEUED:
                return None
            if row["heavy"] and active >= self.max_heavy_jobs:
                return None
            now = self.clock()
            connection.execute(
                "UPDATE jobs SET state='RUNNING',started_at=?,completed_at=NULL,"
                "attempt=attempt+1,owner_token=?,owner_pid=?,owner_created_at=?,"
                "owner_boot_time=?,heartbeat_at=?,lease_expires_at=?,cancel_requested=0 "
                "WHERE id=? AND state='QUEUED'",
                (
                    _timestamp(now),
                    uuid.uuid4().hex,
                    os.getpid(),
                    psutil.Process().create_time(),
                    psutil.boot_time(),
                    now,
                    now + self.lease_seconds,
                    row["id"],
                ),
            )
            self._event(connection, row["id"], JobState.QUEUED, JobState.RUNNING, now)
            return _job(self._row(connection, row["id"]))

    @staticmethod
    def _check_owner(job: Job, token: str | None) -> None:
        if job.state != JobState.RUNNING or not token or job.owner_token != token:
            raise JobStateError(
                "Operation requires the running job's ownership token.",
                operation="jobs.ownership",
                details={"job_id": job.id},
            )

    def heartbeat(self, job_id: str, token: str) -> Job:
        with self.database.transaction() as connection:
            job = _job(self._row(connection, job_id))
            self._check_owner(job, token)
            now = self.clock()
            connection.execute(
                "UPDATE jobs SET heartbeat_at=?,lease_expires_at=? WHERE id=?",
                (now, now + self.lease_seconds, job_id),
            )
            return _job(self._row(connection, job_id))

    def request_cancel(self, job_id: str) -> Job:
        """Cooperative request; a running owner must stop children before final cancellation."""
        with self.database.transaction() as connection:
            job = _job(self._row(connection, job_id))
            if job.state not in (JobState.QUEUED, JobState.RUNNING):
                raise JobStateError(
                    "Only queued or running jobs can request cancellation.",
                    operation="jobs.cancel",
                    details={"state": job.state.value},
                )
            if job.state == JobState.QUEUED:
                self._finish(connection, job, JobState.CANCELLED, None, None, None)
            else:
                connection.execute("UPDATE jobs SET cancel_requested=1 WHERE id=?", (job_id,))
            return _job(self._row(connection, job_id))

    def _finish(
        self,
        connection: sqlite3.Connection,
        job: Job,
        state: JobState,
        token: str | None,
        artifacts: list[dict[str, Any]] | None,
        error: dict[str, Any] | None,
    ) -> None:
        if state not in TRANSITIONS[job.state]:
            raise JobStateError(
                "Invalid job state transition.",
                operation="jobs.transition",
                details={"from": job.state.value, "to": state.value},
            )
        if job.state == JobState.RUNNING:
            self._check_owner(job, token)
        if state == JobState.SUCCEEDED and job.cancel_requested:
            raise JobStateError(
                "A cancellation-requested job cannot be marked successful.",
                operation="jobs.transition",
            )
        now = self.clock()
        connection.execute(
            "UPDATE jobs SET state=?,completed_at=?,artifacts=?,error=?,"
            "lease_expires_at=NULL WHERE id=?",
            (
                state,
                _timestamp(now),
                _json(artifacts or []),
                _json(error) if error is not None else None,
                job.id,
            ),
        )
        self._event(connection, job.id, job.state, state, now)

    def _complete(
        self,
        job_id: str,
        state: JobState,
        token: str | None,
        *,
        artifacts: list[dict[str, Any]] | None = None,
        error: dict[str, Any] | None = None,
    ) -> Job:
        if artifacts is not None and (
            not isinstance(artifacts, list) or any(not isinstance(x, dict) for x in artifacts)
        ):
            raise JobStateError("Artifacts must be a list of records.", operation="jobs.complete")
        if error is not None and not isinstance(error, dict):
            raise JobStateError("Job error must be a structured record.", operation="jobs.complete")
        with self.database.transaction() as connection:
            job = _job(self._row(connection, job_id))
            self._finish(connection, job, state, token, artifacts, error)
            return _job(self._row(connection, job_id))

    def succeed_in_transaction(self, connection, job_id: str, token: str) -> None:
        """Publish job completion atomically with a caller's operational database changes."""
        if not connection.in_transaction:
            raise JobStateError(
                "Expected an active database transaction", operation="jobs.complete"
            )
        self._finish(
            connection, _job(self._row(connection, job_id)), JobState.SUCCEEDED, token, None, None
        )

    def succeed(
        self, job_id: str, token: str, *, artifacts: list[dict[str, Any]] | None = None
    ) -> Job:
        """Caller must validate artifacts before recording success; this is not a renderer."""
        return self._complete(job_id, JobState.SUCCEEDED, token, artifacts=artifacts)

    def fail(self, job_id: str, token: str, *, error: dict[str, Any]) -> Job:
        return self._complete(job_id, JobState.FAILED, token, error=error)

    def cancel(self, job_id: str, token: str | None = None) -> Job:
        return self._complete(job_id, JobState.CANCELLED, token)

    def retry(self, job_id: str) -> Job:
        """Explicit retry only; history keeps prior transitions and errors remain in metadata."""
        with self.database.transaction() as connection:
            job = _job(self._row(connection, job_id))
            if JobState.QUEUED not in TRANSITIONS[job.state]:
                raise JobStateError(
                    "Only failed or interrupted jobs may be retried.", operation="jobs.retry"
                )
            now = self.clock()
            self._event(
                connection,
                job.id,
                job.state,
                JobState.QUEUED,
                now,
                {"previous_error": job.error, "previous_artifacts": job.artifacts},
            )
            connection.execute(
                "UPDATE jobs SET state='QUEUED',started_at=NULL,completed_at=NULL,"
                "owner_token=NULL,owner_pid=NULL,owner_created_at=NULL,owner_boot_time=NULL,"
                "heartbeat_at=NULL,lease_expires_at=NULL,cancel_requested=0,artifacts='[]',"
                "error=NULL WHERE id=?",
                (job.id,),
            )
            return _job(self._row(connection, job_id))

    def recover_stale(self) -> list[str]:
        """No implicit recovery: expired lease AND demonstrably dead local owner required."""
        recovered = []
        with self.database.transaction() as connection:
            now = self.clock()
            rows = connection.execute(
                "SELECT * FROM jobs WHERE state='RUNNING' AND lease_expires_at < ?", (now,)
            ).fetchall()
            for row in rows:
                job = _job(row)
                if not owner_is_dead(job):
                    continue
                self._finish(
                    connection,
                    job,
                    JobState.INTERRUPTED,
                    job.owner_token,
                    None,
                    {
                        "code": "OWNER_INTERRUPTED",
                        "retryable": True,
                        "message": "Expired lease and dead local owner were verified.",
                    },
                )
                recovered.append(job.id)
        return recovered
