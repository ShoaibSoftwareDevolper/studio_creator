"""Per-project job reads. Files without a successful job receipt are provisional."""

import os
from pathlib import Path

from personalstudio.core.hashing import content_hash
from personalstudio.intelligence.models import AnalysisError
from personalstudio.intelligence.source import pinned
from personalstudio.storage.jobs import JobState

from .compiler import check


class JobReads:
    def authorized(self, j):
        return (
            j.kind == "motion"
            and isinstance(j.input_identity, dict)
            and j.input_identity.get("project") == self.store.p.id
        )

    def status(self, job=None, cancel=False):
        if not job:
            return dict(
                jobs=[
                    dict(job=j.id, state=j.state.value)
                    for j in self.lib.jobs.list()
                    if self.authorized(j)
                ]
            )
        j = self.lib.jobs.get(job)
        check(self.authorized(j), "Unknown render job", "JOB")
        if cancel:
            j = self.lib.jobs.request_cancel(job)
        frames = None
        if j.state == JobState.RUNNING:
            try:
                with pinned(
                    self.lib.paths,
                    Path(".state/tmp") / ("analysis-" + job) / "progress",
                    max_bytes=32,
                ) as (fd, _):
                    frames = int(os.pread(fd, 32, 0))
            except (FileNotFoundError, ValueError, AnalysisError):
                pass
        return dict(
            job=job,
            state=j.state.value,
            error=j.error,
            cancel_requested=j.cancel_requested,
            frames=frames,
        )

    def inspect(self, job):
        j = self.lib.jobs.get(job)
        check(
            self.authorized(j) and j.state == JobState.SUCCEEDED and len(j.artifacts) == 1,
            "No committed job",
            "JOB",
        )
        base = self.base / job
        m = self.lib.read_json(base / "manifest.json")
        p = self.lib.read_json(base / "display.json")
        a = m["result"]["artifacts"][0]
        check(
            j.artifacts == [dict(artifact=a, manifest=content_hash(m), display=content_hash(p))]
            and m["identity"] == j.input_identity["identity"]
            and m["request"]["job_id"] == job,
            "Render evidence changed",
            "VALIDATION",
        )
        with pinned(self.lib.paths, a["path"], a["content_sha256"], max_bytes=64 * 1024**2):
            pass
        return m
