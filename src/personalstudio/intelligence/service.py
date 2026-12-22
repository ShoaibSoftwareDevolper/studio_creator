"""project-bound ingestion and durable, validated reference evidence packages."""

import importlib.metadata
import json
import os
import re
import stat
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

from personalstudio.acquisition.models import now
from personalstudio.acquisition.organization import locked
from personalstudio.acquisition.service import Acquisition
from personalstudio.core.atomic import directory_fd
from personalstudio.core.errors import ProcessCancelledError, StudioError
from personalstudio.core.hashing import content_hash
from personalstudio.core.serialization import loads_json
from personalstudio.media.probe import probe_media
from personalstudio.storage.jobs import JobState

from .clock import proxy_mapping, select_time, validate_clock
from .models import AnalysisError, Ingestion, Interpretation, Recipe, Transcript, fraction
from .selection import request_time, samples
from .source import input_args, pinned


def reference_summary(report):
    lines = [
        "# Reference evidence",
        "",
        f"{report['status']} · {report['source_role']} · `{report['media_id']}`",
        "",
    ]
    video = report["measured"].get("video")
    if video:
        clock, coverage = video["clock"], video["coverage"]
        motion = video["motion_summary"]
        end = str(fraction(coverage["end"])) if coverage["end"] else "unknown"
        lines += [
            f"- Video stream {video['stream_index']} has {clock['frames']} indexed frames "
            f"({clock['mode']}). Normalized coverage starts at {fraction(coverage['start'])} s "
            f"and ends at {end} s ({coverage['stop_reason']}).",
            f"- {video['pacing']['candidate_shots']} candidate shots. "
            "Review the [boundaries](shots.json) against the [overview](sheet-01.jpg).",
            f"- Motion method `{motion['method']}` produced {motion['estimated_pairs']} "
            f"estimated pairs and {motion['unreliable_pairs']} unreliable pairs. "
            "Inspect [apparent motion](motion.json) before inferring causes.",
            "- [RGB8 palettes](palette.png) show encoded appearance. Calibration is unknown.",
        ]
    audio = report["measured"]["audio"]
    if "sample_count" in audio:
        lines.append(
            f"- Audio stream {audio['stream_index']} yielded {audio['sample_count']} mono "
            f"samples at {audio['sample_rate']} Hz ({audio['coverage']['stop_reason']}). "
            "Inspect the [energy plot](waveform.png). No listening review was performed."
        )
    else:
        lines.append(f"- Audio status is {audio['status']}.")
    lines.extend(f"- Missing coverage or stage — {x}" for x in report["missing_stages"])
    lines += [
        "",
        "Measurements only. Record inspected frames and interpretation separately. "
        "Original software, layers, fonts, LUT and keyframes remain unknown.",
    ]
    return "\n".join(lines) + "\n"


class Stage:
    def __init__(self, service, job, recipe, event):
        self.service = service
        self.job = job
        self.recipe = recipe
        self.event = event or threading.Event()
        self.started = time.monotonic()
        self.telemetry = []
        self.peak_scratch_bytes = 0
        self.path = service.paths.ensure_directory(f".state/tmp/analysis-{job.id}")

    def check(self):
        if self.event.is_set() or self.service.jobs.get(self.job.id).cancel_requested:
            raise AnalysisError(
                "ANALYSIS_CANCELLED", "Analysis cancelled; validated earlier evidence is retained"
            )
        if time.monotonic() - self.started > self.recipe.timeout:
            raise AnalysisError("ANALYSIS_LIMIT_EXCEEDED", "Analysis wall-time limit exceeded")
        self.service.monitor.admit().require()
        size = 0
        for p in self.path.rglob("*"):
            s = p.lstat()
            if stat.S_ISLNK(s.st_mode):
                raise AnalysisError("EVIDENCE_VALIDATION_FAILED", "Linked stage output")
            if stat.S_ISREG(s.st_mode):
                size += s.st_size
        self.peak_scratch_bytes = max(self.peak_scratch_bytes, size)
        if size > self.recipe.scratch_bytes:
            raise AnalysisError("ANALYSIS_LIMIT_EXCEEDED", "Owned scratch limit exceeded")
        self.service.jobs.heartbeat(self.job.id, self.job.owner_token)

    def run(
        self,
        argv,
        *,
        cwd=None,
        pass_fds=(),
        label="worker",
        timeout=1800,
        capture_limit_bytes=1_048_576,
        check=True,
    ):
        self.check()
        stop = threading.Event()
        errors = []

        def watch():
            while not stop.wait(0.1):
                try:
                    self.check()
                except Exception as exc:
                    errors.append(exc)
                    self.event.set()
                    return

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            r = self.service.runner.run(
                argv,
                cwd=cwd or self.path,
                timeout=min(
                    timeout, max(0.01, self.recipe.timeout - (time.monotonic() - self.started))
                ),
                cancel_event=self.event,
                pass_fds=pass_fds,
                capture_limit_bytes=capture_limit_bytes,
                check=check,
            )
            self.telemetry.append(
                {
                    "stage": label,
                    "wall_seconds": r.duration_seconds,
                    "peak_sampled_rss": r.peak_rss_bytes,
                    "cpu_seconds": r.cpu_seconds,
                }
            )
            if errors:
                raise errors[0]
            self.check()
            return r
        except ProcessCancelledError:
            if errors:
                raise errors[0]
            raise AnalysisError("ANALYSIS_CANCELLED", "Analysis cancelled") from None
        finally:
            stop.set()
            watcher.join(2)

    def worker(self, fd, mode, **options):
        directory = self.path / f"{mode}-{uuid.uuid4().hex[:8]}"
        directory.mkdir()
        request = {"mode": mode, "fd": fd, **options}
        req = directory / "request.json"
        req.write_text(json.dumps(request))
        result = self.run(
            [sys.executable, "-m", "personalstudio.intelligence.worker", str(req)],
            cwd=directory,
            pass_fds=() if fd is None else (fd,),
            label=mode,
            check=False,
        )
        if result.returncode:
            try:
                failure = json.loads(result.stdout)
                code = failure.get("code", "FRAME_DECODE_FAILED")
            except ValueError:
                code = "FRAME_DECODE_FAILED"
            raise AnalysisError(
                code, "Analysis worker failed; inspect supported input and stage limits"
            )
        return directory


class Intelligence(Acquisition):
    def read_json(self, path):
        with (
            pinned(self.paths, path, max_bytes=32 * 1024**2) as (fd, _),
            os.fdopen(os.dup(fd), "rb") as stream,
        ):
            data = stream.read(32 * 1024**2 + 1)
        if len(data) > 32 * 1024**2:
            raise AnalysisError("ANALYSIS_LIMIT_EXCEEDED", "Evidence JSON exceeds 32 MiB")
        return loads_json(data)

    def project(self, client, project):
        return self.org.resolve("project", project, client)

    def base(self, p):
        return self.paths.ensure_directory(f"{p.path}/Project/Analysis")

    def ingest(self, query, *, client, project, register=False, role="Raw"):
        with self.operation("ingestion", {"project": project}, Recipe()) as stage:
            result = self._ingest(
                query, client=client, project=project, register=register, role=role, stage=stage
            )
            stage.check()
            self.jobs.succeed(
                stage.job.id,
                stage.job.owner_token,
                artifacts=[{"ingestion_id": result["ingestion_id"]}],
            )
            self.paths.delete_regenerable(stage.path)
            return result

    def _ingest(self, query, *, client, project, register=False, role="Raw", stage):
        p = self.project(client, project)
        if role not in {"Raw", "References", "Assets"}:
            raise AnalysisError("MEDIA_NOT_REGISTERED", "Invalid source role")
        if register:
            query = self.paths.read_path(query).relative_to(self.paths.root).as_posix()
        records = self.media(client, project)
        matches = [x for x in records if query in (x["media_id"], x["acquisition_id"], x["path"])]
        if not matches and not register:
            raise AnalysisError(
                "MEDIA_NOT_REGISTERED",
                "Select a registered media/acquisition ID or explicitly register a local project source",
            )
        if matches:
            if len({x["path"] for x in matches}) != 1:
                raise AnalysisError(
                    "MEDIA_NOT_REGISTERED",
                    "This media ID has multiple roles. Select an acquisition ID",
                )
            record = matches[0]
            if (
                record["role"] not in {"Raw", "References", "Assets"}
                or record["media_id"] != "media:" + record["sha256"]
            ):
                raise AnalysisError(
                    "SOURCE_IDENTITY_MISMATCH", "Invalid registration role or content binding"
                )
            source = record["path"]
            role = record["role"]
            if record["project_id"] != p.id or record["client_id"] != p.client_id:
                raise AnalysisError("SOURCE_IDENTITY_MISMATCH", "Source project binding differs")
        else:
            source = self.paths.read_path(query).relative_to(self.paths.root).as_posix()
            record = None
        path = self.paths.read_path(source)
        allowed = self.paths.read_path(f"{p.path}/{role}")
        if path.parent != allowed:
            raise AnalysisError(
                "MEDIA_NOT_REGISTERED",
                "Registration requires a direct file in the selected project source role; use project import for external files",
            )
        self.monitor.admit(estimated_peak_bytes=64 * 1024**2).require()
        with pinned(self.paths, source, record["sha256"] if record else None) as (_, digest):
            media = probe_media(source, workspace=self.paths, runner=stage)
            if media.content_sha256 != digest or not (media.video_streams or media.audio_streams):
                raise AnalysisError("SOURCE_IDENTITY_MISMATCH", "Source probe identity differs")
        with locked(self.paths):
            if record is None:
                aid = uuid.uuid4().hex
                record = {
                    "schema_version": 1,
                    "acquisition_id": aid,
                    "job_id": None,
                    "media_id": media.media_id,
                    "client_id": p.client_id,
                    "project_id": p.id,
                    "role": role,
                    "path": source,
                    "sha256": digest,
                    "size_bytes": media.size_bytes,
                    "source_type": "local_registration",
                    "source": "explicit project-local registration",
                    "retrieved_at": now(),
                    "creator": None,
                    "license": None,
                    "media": media.model_dump(mode="json"),
                }
                self.paths.write_json(f"{p.path}/Project/Sources/{aid}.json", record)
            identity = content_hash(
                {"source": digest, "path": source, "project": p.id, "role": role, "schema": 1}
            )
            result = Ingestion(
                ingestion_id=identity,
                media_id=media.media_id,
                acquisition_id=record["acquisition_id"],
                source_role=role,
                source=media,
                client_id=p.client_id,
                project_id=p.id,
            )
            target = self.base(p) / identity / "ingestion.json"
            if target.exists():
                old = Ingestion.model_validate_json(json.dumps(self.read_json(target)))
                if old.source.content_sha256 != digest:
                    raise AnalysisError(
                        "SOURCE_IDENTITY_MISMATCH", "Stored ingestion identity differs"
                    )
                return old.model_dump(mode="json")
            self.paths.write_json(target, result.model_dump(mode="json"))
            return result.model_dump(mode="json")

    def ingestions(self, client, project):
        p = self.project(client, project)
        base = self.base(p)
        return [
            Ingestion.model_validate_json(json.dumps(self.read_json(x)))
            for x in sorted(base.glob("*/ingestion.json"))
        ]

    def resolve(self, query, client, project):
        p = self.project(client, project)
        rows = [
            x
            for x in self.ingestions(client, project)
            if query in (x.ingestion_id, x.media_id, x.acquisition_id)
        ]
        if len(rows) != 1:
            raise AnalysisError("MEDIA_NOT_REGISTERED", "Select an unambiguous ingestion ID")
        i = rows[0]
        if (
            i.project_id != p.id
            or i.client_id != p.client_id
            or not re.fullmatch("[a-f0-9]{64}", i.ingestion_id)
        ):
            raise AnalysisError("SOURCE_IDENTITY_MISMATCH", "Ingestion binding invalid")
        path = self.paths.read_path(i.source.source_path)
        if path.parent != self.paths.read_path(f"{p.path}/{i.source_role}"):
            raise AnalysisError(
                "SOURCE_IDENTITY_MISMATCH", "Ingestion source escaped its authorized role"
            )
        return p, i

    @contextmanager
    def operation(self, kind, identity, recipe, event=None):
        job = self.jobs.create(kind, input_identity=identity, heavy=True)
        job = self.jobs.claim(job.id)
        if job is None:
            raise AnalysisError(
                "ANALYSIS_RESOURCE_BLOCKED",
                "Another heavy job is active; queued request can be cancelled",
            )
        try:
            self.monitor.admit(
                estimated_peak_bytes=256 * 1024**2, estimated_scratch_bytes=recipe.scratch_bytes
            ).require()
            stage = Stage(self, job, recipe, event)
            # Until yield, the caller cannot enter its own cleanup block.
            try:
                stage.check()
            except BaseException:
                self.paths.delete_regenerable(stage.path)
                raise
            yield stage
        except BaseException as exc:
            if self.jobs.get(job.id).state == JobState.RUNNING:
                if getattr(exc, "code", None) == "ANALYSIS_CANCELLED":
                    self.jobs.cancel(job.id, job.owner_token)
                    # The scan has no resumable output until a validated stage completes.
                    # Preserve later-stage partial evidence for the existing recovery flow.
                    if kind == "analysis" and not stage.telemetry and stage.path.exists():
                        self.paths.delete_regenerable(stage.path)
                else:
                    self.jobs.fail(
                        job.id,
                        job.owner_token,
                        error={
                            "code": getattr(exc, "code", "ANALYSIS_INCOMPLETE"),
                            "message": "Stage failed; no completed manifest published",
                        },
                    )
            raise

    def publish_evidence(self, stage, files, manifest, target):
        stage.check()
        artifacts = []
        # Durable evidence is never automatically evicted; publish each file exclusively.
        folder = self.paths.ensure_directory(target)
        for relative, source in files.items():
            stage.check()
            if "/" in relative or "\\" in relative or relative.startswith("."):
                raise AnalysisError("EVIDENCE_VALIDATION_FAILED", "Invalid artifact name")
            checked = self.paths.read_path(source)
            if not checked.is_relative_to(stage.path):
                raise AnalysisError("EVIDENCE_VALIDATION_FAILED", "Artifact is outside owned stage")
            with pinned(self.paths, checked) as (fd, digest):
                with directory_fd(folder) as parent:
                    out = os.open(
                        relative,
                        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                        0o600,
                        dir_fd=parent,
                    )
                    try:
                        os.lseek(fd, 0, os.SEEK_SET)
                        with (
                            os.fdopen(os.dup(out), "wb") as dst,
                            os.fdopen(os.dup(fd), "rb") as src,
                        ):
                            while block := src.read(65536):
                                dst.write(block)
                            dst.flush()
                            os.fsync(dst.fileno())
                    finally:
                        os.close(out)
                with pinned(self.paths, folder / relative, digest):
                    pass
                artifacts.append(
                    {
                        "name": relative,
                        "path": str((folder / relative).relative_to(self.paths.root)),
                        "sha256": digest,
                        "size_bytes": checked.stat().st_size,
                    }
                )
        manifest = {
            **manifest,
            "artifacts": artifacts,
            "job_id": stage.job.id,
            "telemetry": stage.telemetry,
            "peak_sampled_scratch_bytes": stage.peak_scratch_bytes,
        }
        stage.check()
        self.paths.write_json(folder / "manifest.json", manifest)
        self.jobs.succeed(
            stage.job.id,
            stage.job.owner_token,
            artifacts=[{"path": str((folder / "manifest.json").relative_to(self.paths.root))}],
        )
        self.paths.delete_regenerable(stage.path)
        return manifest

    def verify_manifest(self, path):
        path = self.paths.read_path(path)
        if (
            not path.is_relative_to(self.paths.root)
            or "Analysis" not in path.parts
            or path.name != "manifest.json"
        ):
            raise AnalysisError(
                "EVIDENCE_VALIDATION_FAILED", "Select a canonical analysis manifest"
            )
        m = self.read_json(path)
        if (
            not isinstance(m, dict)
            or m.get("schema_version") != 1
            or not isinstance(m.get("artifacts"), list)
            or not 1 <= len(m["artifacts"]) <= 256
            or not re.fullmatch("[a-f0-9]{64}", str(m.get("analysis_id", "")))
            or not re.fullmatch("[a-f0-9]{64}", str(m.get("ingestion_id", "")))
            or m.get("status")
            not in {
                "COMPLETE_REQUESTED_SCOPE",
                "PARTIAL",
                "VERIFIED_VIDEO_MAPPING",
                "MEASURED_COMPARISON",
            }
        ):
            raise AnalysisError("EVIDENCE_VALIDATION_FAILED", "Malformed evidence manifest")
        names = set()
        for a in m["artifacts"]:
            if (
                not isinstance(a, dict)
                or set(a) != {"name", "path", "sha256", "size_bytes"}
                or not all(isinstance(a[k], str) for k in ("name", "path", "sha256"))
                or not re.fullmatch("[a-f0-9]{64}", a["sha256"])
                or type(a["size_bytes"]) is not int
                or a["size_bytes"] <= 0
            ):
                raise AnalysisError("EVIDENCE_VALIDATION_FAILED", "Malformed artifact record")
            if (
                a["name"] in names
                or self.paths.read_path(a["path"]).parent != path.parent
                or Path(a["path"]).name != a["name"]
            ):
                raise AnalysisError(
                    "EVIDENCE_VALIDATION_FAILED",
                    "Artifact escaped manifest directory or duplicates a name",
                )
            names.add(a["name"])
            with pinned(self.paths, a["path"], a["sha256"]) as (fd, _):
                if os.fstat(fd).st_size != a["size_bytes"]:
                    raise AnalysisError("EVIDENCE_VALIDATION_FAILED", "Evidence size differs")
        required = (
            {"comparison.json", "cells.json"}
            if m["status"] == "MEASURED_COMPARISON"
            else {"reference-report.json", "reference-summary.md"}
            if "measured" in m
            else {"proxy.mp4", "mapping.json"}
            if m["status"] == "VERIFIED_VIDEO_MAPPING"
            else {"frames.json", "cells.json"}
        )
        if "measured" in m:
            if not isinstance(m["measured"], dict) or not isinstance(
                m["measured"].get("audio"), dict
            ):
                raise AnalysisError("EVIDENCE_VALIDATION_FAILED", "Missing stream status")
            if "video" in m["measured"]:
                required.update(
                    {
                        "frames.json",
                        "cells.json",
                        "sheet-01.jpg",
                        "scan.json",
                        "timing-index.jsonl",
                        "shots.json",
                        "color.json",
                        "motion.json",
                        "palette.png",
                    }
                )
            if "sample_count" in m["measured"]["audio"]:
                required.update({"audio.json", "analysis.wav", "waveform.png"})
            report = self.read_json(self.artifact(m, "reference-report.json"))
            if not isinstance(report, dict) or any(
                report.get(k) != m.get(k)
                for k in (
                    "analysis_id",
                    "ingestion_id",
                    "source_sha256",
                    "recipe",
                    "status",
                    "measured",
                    "media_id",
                )
            ):
                raise AnalysisError(
                    "EVIDENCE_VALIDATION_FAILED", "Analysis manifest differs from measured report"
                )
        if "frames.json" in required:
            frames = self.read_json(self.artifact(m, "frames.json"))
            if not isinstance(frames, list) or not 1 <= len(frames) <= 96:
                raise AnalysisError("EVIDENCE_VALIDATION_FAILED", "Invalid frame count")
            for frame in frames:
                if (
                    not isinstance(frame, dict)
                    or not isinstance(frame.get("path"), str)
                    or not any(
                        a["name"] == frame["path"] and a["sha256"] == frame.get("sha256")
                        for a in m["artifacts"]
                    )
                ):
                    raise AnalysisError(
                        "EVIDENCE_VALIDATION_FAILED", "Missing or changed frame binding"
                    )
            required.update(page["path"] for page in self.read_json(self.artifact(m, "cells.json")))
        if not required <= names:
            raise AnalysisError("EVIDENCE_VALIDATION_FAILED", "Required evidence is absent")
        return m

    def versions(self):
        try:
            return {
                x: importlib.metadata.version(x)
                for x in ["av", "numpy", "pillow", "opencv-python-headless", "scenedetect"]
            }
        except importlib.metadata.PackageNotFoundError:
            raise AnalysisError(
                "ANALYSIS_DEPENDENCY_UNAVAILABLE", "Install the locked optional analysis group"
            ) from None

    def analyze(self, query, *, client, project, recipe=None, event=None):
        recipe = recipe or Recipe()
        p, i = self.resolve(query, client, project)
        identity = content_hash(
            {
                "ingestion": i.model_dump(mode="json"),
                "recipe": recipe.model_dump(mode="json"),
                "versions": self.versions(),
                "implementation": "m05-v5",
                "color": "decoder RGB8 unknown-aware",
            }
        )
        root = self.base(p) / i.ingestion_id / identity
        with pinned(self.paths, i.source.source_path, i.source.content_sha256):
            existing = (
                sorted(root.glob("*/manifest.json"), key=lambda x: x.lstat().st_mtime_ns)
                if root.exists()
                else []
            )
            if existing:
                m = self.verify_manifest(existing[-1])
                if (
                    m["analysis_id"] != identity
                    or m["ingestion_id"] != i.ingestion_id
                    or m.get("source_sha256") != i.source.content_sha256
                    or m.get("recipe") != recipe.model_dump(mode="json")
                ):
                    raise AnalysisError(
                        "EVIDENCE_VALIDATION_FAILED", "Cached analysis identity differs"
                    )
                if (
                    m["status"] != "PARTIAL"
                    and self.jobs.get(m["job_id"]).state == JobState.SUCCEEDED
                ):
                    return {**m, "reused": True}
        with self.operation("analysis", identity, recipe, event) as stage:
            files = {}
            report = {
                "schema_version": 1,
                "analysis_id": identity,
                "ingestion_id": i.ingestion_id,
                "media_id": i.media_id,
                "source_sha256": i.source.content_sha256,
                "recipe": recipe.model_dump(mode="json"),
                "status": "COMPLETE_REQUESTED_SCOPE",
                "measured": {},
                "observations": [],
                "interpretations": [],
                "unknown": [
                    "original software",
                    "plugins",
                    "keyframes",
                    "font identity",
                    "LUT",
                    "hidden layers",
                    "audio processing chain",
                ],
                "missing_stages": [],
            }
            video = next(
                (
                    s
                    for s in i.source.video_streams
                    if recipe.video_stream is None or s.index == recipe.video_stream
                ),
                None,
            )
            audio = next(
                (
                    s
                    for s in i.source.audio_streams
                    if recipe.audio_stream is None or s.index == recipe.audio_stream
                ),
                None,
            )
            if recipe.video_stream is not None and video is None:
                raise AnalysisError("SOURCE_STREAM_UNAVAILABLE", "Requested video stream is absent")
            if recipe.audio_stream is not None and audio is None:
                raise AnalysisError("AUDIO_STREAM_UNAVAILABLE", "Requested audio stream is absent")
            with pinned(self.paths, i.source.source_path, i.source.content_sha256) as (fd, _):
                if video:
                    rotation_value = (
                        video.rotation_degrees.fraction if video.rotation_degrees else Fraction(0)
                    )
                    if rotation_value.denominator != 1 or rotation_value % 90:
                        raise AnalysisError(
                            "FRAME_DECODE_FAILED", "Only exact quarter-turn rotations are supported"
                        )
                    rotation = int(rotation_value)
                    scan = stage.worker(
                        fd,
                        "scan",
                        recipe=recipe.model_copy(update={"video_stream": video.index}).model_dump(
                            mode="json"
                        ),
                        rotation=rotation,
                        color=video.color.model_dump(mode="json"),
                    )
                    data = self.read_json(scan / "scan.json")
                    rows = self.read_index(scan / "timing-index.jsonl")
                    report["measured"]["video"] = data
                    if data["coverage"]["stop_reason"] in {"duration_limit", "frame_limit"}:
                        report["status"] = "PARTIAL"
                        report["missing_stages"].append(
                            "unprocessed source coverage; select an explicit range"
                        )
                    for name in [
                        "scan.json",
                        "timing-index.jsonl",
                        "shots.json",
                        "motion.json",
                        "color.json",
                        "palette.png",
                    ]:
                        files[name] = scan / name
                    shots = self.read_json(scan / "shots.json")
                    motion = (
                        self.read_json(scan / "motion.json")["pairs"]
                        if recipe.profile == "deep"
                        else []
                    )
                    selected, window = samples(rows, shots["candidates"], recipe, motion)
                    data["pacing"] = shots["pacing"]
                    data["candidate_boundaries"] = shots["candidates"]
                    data["motion_window_indices"] = window
                    extract = stage.worker(
                        fd,
                        "frames",
                        indices=sorted(selected),
                        shots=selected,
                        media_id=i.media_id,
                        source_sha256=i.source.content_sha256,
                        stream=video.index,
                        rotation=rotation,
                        width=1280,
                        expected={str(r["index"]): r for r in rows if r["index"] in selected},
                    )
                    frames = self.read_json(extract / "frames.json")
                    files["frames.json"] = extract / "frames.json"
                    for frame in frames:
                        files[frame["path"]] = extract / frame["path"]
                    cells = [
                        {
                            **f,
                            "path": str(extract / f["path"]),
                            "label": f"Shot {f['shot']} | PTS {f['pts']}",
                        }
                        for f in frames
                    ]
                    if len(window) >= 2:
                        sequence = [dict(c) for c in cells if c["index"] in window]
                        for n, cell in enumerate(sequence):
                            cell["label"] = (
                                "start"
                                if not n
                                else f"dt {float(fraction(cell['time']) - fraction(sequence[n - 1]['time'])):.6f}s"
                            )
                        strip = stage.worker(
                            None,
                            "sheets",
                            cells=sequence,
                            title="Detail | consecutive source frames | stride 1",
                        )
                        files["motion-strip.jpg"] = strip / "sheet-01.jpg"

                    sheet = stage.worker(
                        None,
                        "sheets",
                        cells=cells,
                        title="Reference overview | normalized source time",
                    )
                    sheet_data = self.read_json(sheet / "sheets.json")
                    for page in sheet_data:
                        for cell in page["cells"]:
                            cell["path"] = Path(cell["path"]).name
                        files[page["path"]] = sheet / page["path"]
                    self.paths.write_json(sheet / "cells.json", sheet_data)
                    files["cells.json"] = sheet / "cells.json"
                if audio:
                    try:
                        au = stage.worker(
                            fd,
                            "audio",
                            recipe=recipe.model_copy(
                                update={"audio_stream": audio.index}
                            ).model_dump(mode="json"),
                        )
                        report["measured"]["audio"] = self.read_json(au / "audio.json")
                        for name in ["audio.json", "analysis.wav", "waveform.png"]:
                            files[name] = au / name
                    except StudioError as error:
                        if not files or error.code == "ANALYSIS_CANCELLED":
                            raise
                        report["status"] = "PARTIAL"
                        report["missing_stages"].append("audio analysis failed: " + error.code)
                        report["measured"]["audio"] = {
                            "status": "FAILED",
                            "code": error.code,
                            "listened": False,
                        }
                        self.paths.write_json(
                            stage.path / "partial-evidence.json",
                            {
                                "report": report,
                                "validated_files": {
                                    name: str(path.relative_to(self.paths.root))
                                    for name, path in files.items()
                                },
                            },
                        )
                else:
                    report["measured"]["audio"] = {"status": "NO_AUDIO_STREAM", "listened": False}
            if (
                report["measured"]["audio"].get("coverage", {}).get("stop_reason")
                == "duration_limit"
            ):
                report["status"] = "PARTIAL"
                report["missing_stages"].append("unprocessed audio coverage")
            report["source"] = i.source.model_dump(mode="json")
            report["evidence_files"] = sorted(files)
            report["source_role"] = i.source_role
            self.paths.write_json(stage.path / "reference-report.json", report)
            files["reference-report.json"] = stage.path / "reference-report.json"
            summary = reference_summary(report)
            self.paths.write_bytes(stage.path / "reference-summary.md", summary.encode())
            files["reference-summary.md"] = stage.path / "reference-summary.md"
            template = {
                "schema_version": 1,
                "analysis_id": identity,
                "author": "pending actual agent review",
                "coverage": "pending",
                "audio_listened": False,
                "observations": [],
            }
            self.paths.write_json(stage.path / "interpretation-template.json", template)
            files["interpretation-template.json"] = stage.path / "interpretation-template.json"
            planning = {
                "status": "PROPOSED",
                "analysis_id": identity,
                "reference_evidence": [],
                "scene_concepts": [],
                "assets": [],
                "typography": [],
                "motion": [],
                "compositing": [],
                "masking": [],
                "color": [],
                "audio": [],
                "limitations": ["planning only; not an approved timeline; recipes DESIGN_ONLY"],
            }
            self.paths.write_json(stage.path / "planning-template.json", planning)
            files["planning-template.json"] = stage.path / "planning-template.json"
            return self.publish_evidence(stage, files, report, root / stage.job.id)

    def read_index(self, path):
        rows = []
        with (
            pinned(self.paths, path, max_bytes=64 * 1024**2) as (fd, _),
            os.fdopen(os.dup(fd), "r") as stream,
        ):
            while line := stream.readline(16385):
                if len(line) > 16384 or len(rows) >= 18000:
                    raise AnalysisError("ANALYSIS_LIMIT_EXCEEDED", "Frame index exceeds limit")
                rows.append(loads_json(line))
        validate_clock(rows)
        return rows

    def artifact(self, manifest, name):
        matches = [x for x in manifest["artifacts"] if x["name"] == name]
        if len(matches) != 1:
            raise AnalysisError("EVIDENCE_VALIDATION_FAILED", "Required artifact missing")
        return self.paths.read_path(matches[0]["path"])

    def evidence(
        self,
        manifest_path,
        *,
        client,
        project,
        times=(),
        start_index=None,
        count=12,
        stride=1,
        roi=None,
    ):
        m = self.verify_manifest(manifest_path)
        p, i = self.resolve(m["ingestion_id"], client, project)
        if "measured" not in m or "video" not in m["measured"] or "recipe" not in m:
            raise AnalysisError(
                "EVIDENCE_VALIDATION_FAILED",
                "This operation requires a video reference-analysis manifest",
            )
        if m.get("source_sha256") != i.source.content_sha256:
            raise AnalysisError("SOURCE_IDENTITY_MISMATCH", "Analysis source binding differs")
        rows = self.read_index(self.artifact(m, "timing-index.jsonl"))
        if not 1 <= count <= 96 or not 1 <= stride <= 100:
            raise AnalysisError("ANALYSIS_LIMIT_EXCEEDED", "Invalid strip budget")
        if times:
            if len(times) > 96:
                raise AnalysisError("ANALYSIS_LIMIT_EXCEEDED", "At most 96 requested frames")
            selected = [select_time(rows, request_time(t)) for t in times]
        else:
            start = rows[0]["index"] if start_index is None else start_index
            if not rows[0]["index"] <= start <= rows[-1]["index"]:
                raise AnalysisError(
                    "FRAME_TIMESTAMP_UNAVAILABLE", "Strip start outside indexed coverage"
                )
            selected = [
                r for r in rows if r["index"] >= start and (r["index"] - start) % stride == 0
            ][:count]
        if not selected or len(selected) > 96:
            raise AnalysisError("FRAME_TIMESTAMP_UNAVAILABLE", "No selected indexed frames")
        recipe = Recipe(max_images=96)
        video = m["measured"]["video"]
        with self.operation(
            "evidence",
            {"analysis": m["analysis_id"], "indices": [r["index"] for r in selected], "roi": roi},
            recipe,
        ) as stage:
            with pinned(self.paths, i.source.source_path, i.source.content_sha256) as (fd, _):
                extract = stage.worker(
                    fd,
                    "frames",
                    indices=sorted({r["index"] for r in selected}),
                    stream=video["stream_index"],
                    rotation=video["rotation"],
                    width=1920,
                    media_id=i.media_id,
                    source_sha256=i.source.content_sha256,
                    roi=roi,
                    expected={str(r["index"]): r for r in selected},
                )
            frames = self.read_json(extract / "frames.json")
            cells = []
            for n, f in enumerate(frames):
                delta = (
                    "start"
                    if n == 0
                    else f"dt {float(fraction(f['time']) - fraction(frames[n - 1]['time'])):.6f}s"
                )
                cells.append({**f, "path": str(extract / f["path"]), "label": delta})
            sheet = stage.worker(
                None,
                "sheets",
                cells=cells,
                title=(
                    "Requested source frames" if times else f"Source motion strip | stride {stride}"
                )
                + (f" | ROI {roi}" if roi else ""),
            )
            pages = self.read_json(sheet / "sheets.json")
            files = {"frames.json": extract / "frames.json"}
            for f in frames:
                files[f["path"]] = extract / f["path"]
            for page in pages:
                for cell in page["cells"]:
                    cell["path"] = Path(cell["path"]).name
                files[page["path"]] = sheet / page["path"]
            self.paths.write_json(sheet / "cells.json", pages)
            files["cells.json"] = sheet / "cells.json"
            return self.publish_evidence(
                stage,
                files,
                {
                    "schema_version": 1,
                    "analysis_id": m["analysis_id"],
                    "ingestion_id": i.ingestion_id,
                    "status": "PARTIAL"
                    if not times and len(selected) < count
                    else "COMPLETE_REQUESTED_SCOPE",
                    "selected": selected,
                    "source_sha256": i.source.content_sha256,
                    "media_id": i.media_id,
                    "requested_count": len(times) if times else count,
                    "returned_count": len(frames),
                    "roi": roi,
                    "stride": stride,
                    "limitations": "sampled source images; original keyframes and easing unknown",
                },
                self.base(p) / i.ingestion_id / "evidence" / stage.job.id,
            )

    def proxy(self, manifest_path, *, client, project, profile="draft", audio=False, event=None):
        if profile not in {"draft", "review"}:
            raise AnalysisError("PROXY_GENERATION_FAILED", "Unknown proxy profile")
        m = self.verify_manifest(manifest_path)
        p, i = self.resolve(m["ingestion_id"], client, project)
        if "measured" not in m or "video" not in m["measured"] or "recipe" not in m:
            raise AnalysisError(
                "EVIDENCE_VALIDATION_FAILED",
                "This operation requires a video reference-analysis manifest",
            )
        if m.get("source_sha256") != i.source.content_sha256:
            raise AnalysisError("SOURCE_IDENTITY_MISMATCH", "Analysis source binding differs")
        rows = self.read_index(self.artifact(m, "timing-index.jsonl"))
        video = m["measured"]["video"]
        recipe = Recipe.model_validate(m["recipe"])
        if audio and (rows[0]["index"] != 0 or not video["coverage"]["full_source"]):
            raise AnalysisError(
                "PROXY_MAPPING_INVALID", "Audio-preserving proxy requires full source coverage"
            )
        with self.operation(
            "proxy",
            {"analysis": m["analysis_id"], "profile": profile, "audio": audio},
            recipe,
            event,
        ) as stage:
            out = stage.path / "proxy.mp4"
            tb = fraction(rows[0]["time_base"])
            short = 360 if profile == "draft" else 720
            rotation = video["rotation"] % 360
            rotate = {
                0: "",
                90: ",transpose=cclock",
                180: ",hflip,vflip",
                270: ",transpose=clock",
                -90: ",transpose=clock",
            }.get(rotation)
            if rotate is None:
                raise AnalysisError("PROXY_GENERATION_FAILED", "Unsupported rotation")
            # Rasterize sample aspect, then orient, then fit short side without stretching.
            filters = f"trim=start_frame={rows[0]['index']}:end_frame={rows[-1]['index'] + 1},setpts=PTS-STARTPTS,scale=trunc(iw*sar/2)*2:ih,setsar=1{rotate},scale=w='if(gte(iw,ih),-2,{short})':h='if(gte(iw,ih),{short},-2)'"
            with pinned(self.paths, i.source.source_path, i.source.content_sha256) as (fd, _):
                args = [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-nostdin",
                    "-n",
                    "-threads",
                    "4",
                    "-filter_threads",
                    "1",
                    "-copyts",
                    "-noautorotate",
                    "-display_rotation:" + str(video["stream_index"]),
                    "0",
                    *input_args(fd, i.source.container),
                    "-map",
                    f"0:{video['stream_index']}",
                    "-vf",
                    filters,
                    "-fps_mode",
                    "passthrough",
                    "-enc_time_base",
                    f"{tb.numerator}:{tb.denominator}",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "4",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-video_track_timescale",
                    str(tb.denominator),
                ]
                if audio:
                    audio_stream = (
                        recipe.audio_stream
                        if recipe.audio_stream is not None
                        else (i.source.audio_streams[0].index if i.source.audio_streams else None)
                    )
                    if audio_stream is None:
                        raise AnalysisError("AUDIO_STREAM_UNAVAILABLE", "No audio for proxy")
                    args += [
                        "-map",
                        f"0:{audio_stream}",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "128k",
                        "-af",
                        f"asetpts=PTS-({fraction(video['origin'])})/TB",
                    ]
                else:
                    args += ["-an"]
                args += [
                    "-map_metadata",
                    "-1",
                    "-metadata:s:v:0",
                    "rotate=0",
                    "-fs",
                    str(recipe.scratch_bytes // 2),
                    str(out),
                ]
                stage.run(args, pass_fds=(fd,), label="proxy_encode")
            probe = probe_media(out, workspace=self.paths, runner=stage)
            if len(probe.video_streams) != 1 or bool(probe.audio_streams) != audio:
                raise AnalysisError("PROXY_MAPPING_INVALID", "Unexpected proxy streams")
            output_stream = probe.video_streams[0]
            if (
                output_stream.rotation_degrees and output_stream.rotation_degrees.fraction % 360
            ) or min(output_stream.width, output_stream.height) != short:
                raise AnalysisError(
                    "PROXY_MAPPING_INVALID", "Unexpected proxy orientation or dimensions"
                )
            with pinned(self.paths, out) as (fd, _):
                scan = stage.worker(
                    fd,
                    "scan",
                    recipe=recipe.model_copy(
                        update={
                            "start": Recipe().start,
                            "end": None,
                            "max_frames": min(18000, len(rows) + 1),
                            "max_seconds": 300,
                            "video_stream": 0,
                            "profile": "quick",
                            "motion": "none",
                        }
                    ).model_dump(mode="json"),
                    rotation=0,
                )
            actual = self.read_index(scan / "timing-index.jsonl")
            mapping = proxy_mapping(rows, actual)
            validation = self.read_json(scan / "scan.json")
            if not validation["coverage"]["full_source"]:
                raise AnalysisError(
                    "PROXY_MAPPING_INVALID", "Proxy did not fully decode within bounds"
                )
            self.paths.write_json(stage.path / "mapping.json", mapping)
            report = {
                "schema_version": 1,
                "status": "VERIFIED_VIDEO_MAPPING",
                "analysis_id": m["analysis_id"],
                "ingestion_id": i.ingestion_id,
                "profile": profile,
                "source_sha256": i.source.content_sha256,
                "probe": {
                    **probe.model_dump(mode="json"),
                    "source_path": str(
                        (
                            self.base(p) / i.ingestion_id / "proxies" / stage.job.id / "proxy.mp4"
                        ).relative_to(self.paths.root)
                    ),
                },
                "proxy_recipe_id": content_hash(
                    {
                        "analysis": m["analysis_id"],
                        "profile": profile,
                        "audio": audio,
                        "encoder": "libx264-crf18-v1",
                        "probe": probe.probe_version,
                    }
                ),
                "mapping_method": "exact decoded PTS deltas + per-frame 8x8 RGB fingerprint MAE <=18",
                "duplicates_or_drops": 0,
                "terminal_duration": "VERIFIED"
                if rows[-1]["duration"] and actual[-1]["duration"]
                else "UNKNOWN",
                "visual_identity_limit": "Approximate fingerprint correspondence; repeated or nearly identical images are not uniquely distinguishable",
                "audio_alignment": "UNVERIFIED encoder priming" if audio else "NO_AUDIO",
                "authoritative_source": i.source.source_path,
            }
            return self.publish_evidence(
                stage,
                {"proxy.mp4": out, "mapping.json": stage.path / "mapping.json"},
                report,
                self.base(p) / i.ingestion_id / "proxies" / stage.job.id,
            )

    def compare(self, manifests):
        if not 2 <= len(manifests) <= 10:
            raise AnalysisError(
                "ANALYSIS_LIMIT_EXCEEDED", "Compare two to ten independently analyzed references"
            )
        reports = [self.verify_manifest(x) for x in manifests]
        entries = []
        for m, manifest_path in zip(reports, manifests, strict=True):
            if "measured" not in m:
                raise AnalysisError(
                    "EVIDENCE_VALIDATION_FAILED", "Comparison requires reference-analysis manifests"
                )
            shots = (
                self.read_json(self.artifact(m, "shots.json")) if "video" in m["measured"] else None
            )
            color = self.read_json(self.artifact(m, "color.json")) if shots else None
            motion = self.read_json(self.artifact(m, "motion.json")) if shots else None
            entries.append(
                {
                    "analysis_id": m["analysis_id"],
                    "media_id": m["media_id"],
                    "coverage": m["measured"].get("video", {}).get("coverage"),
                    "pacing": shots["pacing"] if shots else None,
                    "mean_edge_density": sum(f["edge_density"] for f in color["frames"])
                    / len(color["frames"])
                    if color
                    else None,
                    "color": color["representation"] if color else None,
                    "mean_encoded_luma": sum(f["mean_encoded_luma"] for f in color["frames"])
                    / len(color["frames"])
                    if color
                    else None,
                    "mean_saturation": sum(f["saturation_mean"] for f in color["frames"])
                    / len(color["frames"])
                    if color
                    else None,
                    "mean_apparent_motion": sum(
                        x.get("magnitude_normalized_per_second", 0) for x in motion["pairs"]
                    )
                    / max(1, sum(x["status"] == "ESTIMATED" for x in motion["pairs"]))
                    if motion and any(x["status"] == "ESTIMATED" for x in motion["pairs"])
                    else None,
                    "mean_audio_rms": sum(
                        x["rms"] for x in m["measured"]["audio"].get("energy", [])
                    )
                    / len(m["measured"]["audio"]["energy"])
                    if m["measured"]["audio"].get("energy")
                    else None,
                    "audio_evidence_blocks": len(m["measured"]["audio"].get("energy", [])),
                    "reliable_motion_pairs": sum(
                        x["status"] == "ESTIMATED" for x in motion["pairs"]
                    )
                    if motion
                    else 0,
                    "display_dimensions": m["measured"].get("video", {}).get("display_dimensions"),
                    "motion_pairs": len(motion["pairs"]) if motion else 0,
                    "audio_samples": m["measured"]["audio"].get("sample_count"),
                    "creative_observations": self.interpretations(manifest_path, m),
                }
            )
        result = {
            "schema_version": 1,
            "status": "MEASURED_COMPARISON",
            "references": entries,
            "priorities": [],
            "shared_observed_techniques": [],
            "style_conflicts": [],
            "limitations": "independent coverage; no automatic averaging of creative styles",
        }
        identity = content_hash(result)
        result.update(analysis_id=identity, ingestion_id=reports[0]["ingestion_id"])
        # Comparison belongs beside the first selected report; each reference keeps its identity.
        first_folder = self.paths.read_path(manifests[0]).parent
        with self.operation("comparison", identity, Recipe()) as stage:
            files = {}
            cells = []
            for number, report in enumerate(reports):
                if "video" not in report["measured"]:
                    continue
                frames = self.read_json(self.artifact(report, "frames.json"))
                for position in sorted({0, len(frames) // 2, len(frames) - 1}):
                    frame = frames[position]
                    name = f"reference-{number}-{frame['path']}"
                    source = self.artifact(report, frame["path"])
                    with (
                        pinned(self.paths, source) as (fd, _),
                        os.fdopen(os.dup(fd), "rb") as stream,
                    ):
                        data = stream.read(16 * 1024**2 + 1)
                    if len(data) > 16 * 1024**2:
                        raise AnalysisError(
                            "ANALYSIS_LIMIT_EXCEEDED", "Comparison image exceeds limit"
                        )
                    self.paths.write_bytes(stage.path / name, data)
                    files[name] = stage.path / name
                    cells.append(
                        {
                            **frame,
                            "path": str(stage.path / name),
                            "label": f"Reference {number + 1} | {report['media_id'][6:18]}",
                        }
                    )
            if cells:
                sheets = stage.worker(
                    None,
                    "sheets",
                    cells=cells,
                    title="Independent references | normalized source times",
                )
                pages = self.read_json(sheets / "sheets.json")
                for page in pages:
                    for cell in page["cells"]:
                        cell["path"] = Path(cell["path"]).name
                    files[page["path"]] = sheets / page["path"]
            else:
                pages = []
            self.paths.write_json(stage.path / "cells.json", pages)
            self.paths.write_json(stage.path / "comparison.json", result)
            files.update(
                {
                    "cells.json": stage.path / "cells.json",
                    "comparison.json": stage.path / "comparison.json",
                }
            )
            target = first_folder / "comparisons" / identity / stage.job.id
            published = self.publish_evidence(stage, files, result, target)
            return {
                **published,
                "path": str((target / "manifest.json").relative_to(self.paths.root)),
            }

    def interpretations(self, path, manifest):
        documents = []
        folder = self.paths.read_path(path).parent
        for document in folder.glob("creative-observations-*.json"):
            if len(documents) >= 16:
                raise AnalysisError(
                    "ANALYSIS_LIMIT_EXCEEDED", "Too many interpretations for one comparison"
                )
            value = Interpretation.model_validate(self.read_json(document)).model_dump(mode="json")
            if value["analysis_id"] != manifest[
                "analysis_id"
            ] or document.stem != "creative-observations-" + content_hash(value):
                raise AnalysisError(
                    "EVIDENCE_VALIDATION_FAILED", "Interpretation identity mismatch"
                )
            documents.append(value)
        return documents

    def save_interpretation(self, manifest_path, value):
        m = self.verify_manifest(manifest_path)
        doc = Interpretation.model_validate(value)
        if doc.analysis_id != m["analysis_id"]:
            raise AnalysisError(
                "EVIDENCE_VALIDATION_FAILED", "Interpretation references another analysis"
            )
        names = {a["name"] for a in m["artifacts"]}
        if any(e not in names for o in doc.observations for e in o.evidence):
            raise AnalysisError(
                "EVIDENCE_VALIDATION_FAILED", "Observation references missing evidence"
            )
        path = (
            Path(manifest_path).parent
            / f"creative-observations-{content_hash(doc.model_dump(mode='json'))}.json"
        )
        self.paths.write_json(path, doc.model_dump(mode="json"))
        return {"path": str(path), "status": "AGENT_AUTHORED"}

    def import_transcript(self, query, value, *, client, project):
        p, i = self.resolve(query, client, project)
        doc = Transcript.model_validate(value)
        if doc.media_id != i.media_id or doc.stream_index not in {
            s.index for s in i.source.audio_streams
        }:
            raise AnalysisError(
                "SOURCE_IDENTITY_MISMATCH", "Transcript source/audio binding differs"
            )
        path = (
            self.base(p)
            / i.ingestion_id
            / f"transcript-{content_hash(doc.model_dump(mode='json'))}.json"
        )
        self.paths.write_json(path, doc.model_dump(mode="json"))
        return {"path": str(path.relative_to(self.paths.root)), "status": doc.status}
