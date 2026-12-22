"""Bounded acquisitions, durable publication intents and existing JobStore ownership."""

import hashlib
import os
import re
import shutil
import stat
import sys
import threading
import time
import uuid
from pathlib import Path

from personalstudio.core.atomic import atomic_write_json, directory_fd
from personalstudio.core.config import load_config
from personalstudio.core.errors import ProcessCancelledError
from personalstudio.core.paths import WorkspacePaths, validate_name
from personalstudio.core.serialization import canonical_json
from personalstudio.media.probe import probe_media
from personalstudio.storage.database import Database
from personalstudio.storage.jobs import JobState, JobStore
from personalstudio.system.processes import ProcessRunner, controlled_environment
from personalstudio.system.resources import ResourceMonitor

from .models import AcquisitionError, Limits, now
from .network import download, sanitized_url, validate_url
from .organization import Organization, locked


class Control:
    def __init__(self, service, job, event):
        self.service = service
        self.job = job
        self.event = event
        self.limits = service.limits
        self.started = time.monotonic()
        self.transferred = 0

    def check(self):
        if self.event.is_set() or self.service.jobs.get(self.job.id).cancel_requested:
            raise AcquisitionError("DOWNLOAD_CANCELLED", "Acquisition cancelled")
        if time.monotonic() - self.started > self.limits.deadline:
            raise AcquisitionError("DOWNLOAD_TIMEOUT", "Acquisition deadline exceeded")
        self.service.monitor.admit().require()
        stage = self.service.paths.root / ".state/tmp" / ("acquisition-" + self.job.id)
        stage_bytes = (
            sum(p.lstat().st_size for p in stage.iterdir() if p.is_file()) if stage.exists() else 0
        )
        if stage_bytes > self.limits.staging_bytes:
            raise AcquisitionError("DOWNLOAD_SIZE_LIMIT", "Owned staging budget exceeded")
        self.service.jobs.heartbeat(self.job.id, self.job.owner_token)
        with self.service.database.transaction() as connection:
            current = self.service.jobs.get(self.job.id)
            metadata = {
                **current.metadata,
                "bytes_transferred": self.transferred,
                "staging_bytes": stage_bytes,
                "progress_at": now(),
            }
            connection.execute(
                "UPDATE jobs SET metadata=? WHERE id=? AND owner_token=? AND state='RUNNING'",
                (canonical_json(metadata), self.job.id, self.job.owner_token),
            )

    def run(self, argv, *, cwd, timeout, **kwargs):
        """Observe persistent cancellation and sampled staging limits during workers."""
        stop = threading.Event()
        failures = []

        def monitor():
            while not stop.wait(0.1):
                try:
                    self.check()
                except Exception as error:
                    failures.append(error)
                    self.event.set()
                    return

        self.check()
        watcher = threading.Thread(target=monitor, daemon=True)
        watcher.start()
        try:
            remaining = self.limits.deadline - (time.monotonic() - self.started)
            return self.service.runner.run(
                argv,
                cwd=cwd,
                timeout=min(timeout, max(0.001, remaining)),
                cancel_event=self.event,
                **kwargs,
            )
        except ProcessCancelledError:
            if failures:
                raise failures[0]
            raise AcquisitionError("DOWNLOAD_CANCELLED", "Acquisition cancelled") from None
        finally:
            stop.set()
            watcher.join(timeout=2)

    def consume(self, amount, size):
        self.transferred += amount
        self.check()
        if size > self.limits.max_bytes or self.transferred > self.limits.total_bytes:
            raise AcquisitionError("DOWNLOAD_SIZE_LIMIT", "Acquisition byte budget exceeded")


class Acquisition:
    def __init__(self, root, *, external_roots=(), limits=None, config=None):
        self.config = config or load_config(root).config
        self.paths = WorkspacePaths(
            root, external_read_roots=(*self.config.external_read_roots, *external_roots)
        )
        self.org = Organization(self.paths)
        self.limits = limits or Limits()
        self.database = Database(self.paths)
        self.database.initialize()
        self.jobs = JobStore(self.database, max_heavy_jobs=self.config.resources.max_heavy_jobs)
        self.monitor = ResourceMonitor(self.config.resources, self.paths.root)
        self.runner = ProcessRunner(self.config.resources, monitor=self.monitor)
        self.paths.ensure_directory(".state/acquisition")

    def inspect(self, path):
        record = probe_media(path, workspace=self.paths, runner=self.runner)
        if (
            not record.size_bytes
            or not (record.video_streams or record.audio_streams)
            or not record.duration
            or record.duration.fraction <= 0
        ):
            raise AcquisitionError(
                "DOWNLOAD_VALIDATION_FAILED", "Expected nonempty timed audio/video media"
            )
        for s in record.video_streams:
            if not s.width or not s.height:
                raise AcquisitionError("DOWNLOAD_VALIDATION_FAILED", "Invalid video dimensions")
        for s in record.audio_streams:
            if not s.sample_rate or not s.channels:
                raise AcquisitionError("DOWNLOAD_VALIDATION_FAILED", "Invalid audio stream")
        return record

    def copy(self, source, target, control):
        source = self.paths.read_path(source)
        with directory_fd(source.parent) as parent:
            fd = os.open(source.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        with os.fdopen(fd, "rb") as stream, target.open("xb") as out:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
                raise AcquisitionError(
                    "UNSUPPORTED_SOURCE", "Import requires a regular nonlinked file"
                )
            size = 0
            while block := stream.read(65536):
                size += len(block)
                control.consume(len(block), size)
                out.write(block)
            out.flush()
            os.fsync(out.fileno())
            after = os.fstat(stream.fileno())
            if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                after.st_size,
                after.st_mtime_ns,
                after.st_ctime_ns,
            ):
                raise AcquisitionError("DOWNLOAD_INTERRUPTED", "Source changed during copy")

    def acquire(
        self,
        source,
        *,
        adapter="local",
        client=None,
        project=None,
        role="Raw",
        library=None,
        output_format=None,
        mono=False,
        event=None,
        transport=None,
        quality="720",
        creator=None,
        permission=None,
    ):
        for value in (creator, permission):
            if value is not None and (not isinstance(value, str) or len(value) > 2000):
                raise AcquisitionError(
                    "METADATA_INVALID", "Attribution/permission must be text up to 2000 characters"
                )
        # Retain acquired originals before deriving audio; conversion never
        # replaces the sole downloaded source with a lossy derivative.
        if output_format and adapter != "local":
            original = self.acquire(
                source,
                adapter=adapter,
                client=client,
                project=project,
                role=role,
                library=library,
                event=event,
                transport=transport,
                quality=quality,
                creator=creator,
                permission=permission,
            )
            return self.acquire(
                str(self.paths.root / original["path"]),
                adapter="local",
                client=client,
                project=project,
                role=role,
                library=library,
                output_format=output_format,
                mono=mono,
                event=event,
                creator=creator,
                permission=permission,
            )
        destination, p = self.org.destination(client, project, role, library)
        if adapter not in ("local", "http", "yt-dlp"):
            raise AcquisitionError(
                "UNSUPPORTED_SOURCE",
                "Supported adapters: local, http, yt-dlp progressive streams; cloud authentication is not configured",
            )
        identity = sanitized_url(source) if adapter != "local" else "authorized-local-file"
        self.monitor.admit(
            estimated_peak_bytes=128 * 1024**2, estimated_scratch_bytes=self.limits.staging_bytes
        ).require()
        job = self.jobs.create(
            "acquisition",
            input_identity=identity,
            metadata={
                "adapter": adapter,
                "project_id": p.id if p else None,
                "role": role if p else library,
                "destination": destination.relative_to(self.paths.root).as_posix(),
            },
        )
        job = self.jobs.claim(job.id)
        if job is None:
            raise AcquisitionError("ACQUISITION_BUSY", "One heavy acquisition is already active")
        event = event or threading.Event()
        control = Control(self, job, event)
        stage = self.paths.ensure_directory(f".state/tmp/acquisition-{job.id}")
        artifact = stage / "source.bin"
        try:
            control.check()
            if adapter == "local":
                self.copy(source, artifact, control)
                original_name = Path(source).name
                extra = {}
            elif adapter == "http":
                extra = download(source, artifact, control, transport=transport)
                original_name = "download"
            else:
                url = self.extract_url(source, stage, quality, control)
                extra = download(url, artifact, control)
                extra["source"] = identity
                original_name = "download"
            media = self.inspect(artifact)
            parent_hash = None
            if output_format:
                parent_hash = media.content_sha256
                artifact = self.convert(artifact, stage, media, output_format, mono, control)
                media = self.inspect(artifact)
            suffix = {
                "wav": ".wav",
                "mp3": ".mp3",
                "flac": ".flac",
                "ogg": ".ogg",
                "aac": ".aac",
                "mov,mp4,m4a,3gp,3g2,mj2": ".m4a" if not media.video_streams else ".mp4",
                "matroska,webm": ".webm",
            }.get(media.container, ".media")
            if output_format:
                suffix = "." + output_format
            name = f"{media.content_sha256}{suffix}"
            record = {
                "schema_version": 1,
                "acquisition_id": job.id,
                "job_id": job.id,
                "media_id": media.media_id,
                "client_id": p.client_id if p else None,
                "project_id": p.id if p else None,
                "role": role if p else library,
                "original_filename": original_name,
                "published_filename": name,
                "path": (destination / name).relative_to(self.paths.root).as_posix(),
                "source_type": adapter,
                "source": identity,
                "retrieved_at": now(),
                "size_bytes": int(media.size_bytes),
                "sha256": media.content_sha256,
                "media": {
                    **media.model_dump(mode="json"),
                    "source_path": (destination / name).relative_to(self.paths.root).as_posix(),
                },
                "parent_sha256": parent_hash,
                "parent_source_path": str(self.paths.read_path(source).relative_to(self.paths.root))
                if parent_hash
                and adapter == "local"
                and self.paths.read_path(source).is_relative_to(self.paths.root)
                else None,
                "creator": creator,
                "license": permission,
                "validation": "METADATA_VALIDATED_NOT_FULL_DECODE",
                "adapter": adapter,
                "adapter_version": self.capabilities().get(adapter, {}).get("version"),
                "transfer": extra,
            }
            control.check()
            with locked(self.paths):
                control.check()
                intent = self.paths.root / f".state/acquisition/{job.id}.json"
                atomic_write_json(intent, record, overwrite=False)
                target = destination / name
                if target.exists():
                    existing = self.inspect(target)
                    if existing.content_sha256 != record["sha256"] or target.stat().st_nlink != 1:
                        raise AcquisitionError(
                            "PUBLICATION_CONFLICT",
                            "Existing original differs from recorded identity",
                        )
                    record["deduplicated"] = True
                else:
                    self.publish(artifact, target, record, control=control)
                    record["deduplicated"] = False
                # Point of no return is the exclusive publication; never delete
                # an original if later metadata/DB persistence fails.
                manifest = self.manifest_directory(p)
                atomic_write_json(manifest / f"{job.id}.json", record, overwrite=False)
                self.jobs.succeed(job.id, job.owner_token, artifacts=[record])
            self.paths.delete_regenerable(stage)
            return record
        except BaseException as error:
            current = self.jobs.get(job.id)
            if current.state == JobState.RUNNING:
                if isinstance(error, AcquisitionError) and error.code == "DOWNLOAD_CANCELLED":
                    self.jobs.cancel(job.id, job.owner_token)
                else:
                    self.jobs.fail(
                        job.id,
                        job.owner_token,
                        error={
                            "code": getattr(error, "code", "ACQUISITION_FAILED"),
                            "message": "Acquisition failed; inspect recovery status; no original removed",
                        },
                    )
            if isinstance(error, (KeyboardInterrupt, SystemExit)):
                raise
            if isinstance(error, AcquisitionError):
                raise
            raise AcquisitionError(
                "ACQUISITION_RECOVERY_REQUIRED",
                "Operation did not complete; inspect job and recovery records",
                details={"job_id": job.id},
            ) from None

    def manifest_directory(self, p):
        return (
            self.org.directory(Path(p.path) / "Project/Sources")
            if p
            else self.paths.ensure_directory(".state/library-sources")
        )

    def publication_target(self, record):
        """Derive authority from stable organization identities and the saved job."""
        try:
            if (
                not re.fullmatch(r"[0-9a-f]{32}", record["job_id"])
                or record["acquisition_id"] != record["job_id"]
            ):
                raise ValueError()
            if not re.fullmatch(r"[0-9a-f]{64}", record["sha256"]):
                raise ValueError()
            if (
                type(record["size_bytes"]) is not int
                or not 0 < record["size_bytes"] <= self.limits.max_bytes
            ):
                raise ValueError()
            name = validate_name(record["published_filename"])
            if not name.startswith(record["sha256"] + "."):
                raise ValueError()
            if record["project_id"]:
                destination, project = self.org.destination(
                    record["client_id"], record["project_id"], record["role"]
                )
            else:
                if record["client_id"] is not None:
                    raise ValueError()
                destination, project = self.org.destination(library=record["role"])
            target = destination / name
            job = self.jobs.get(record["job_id"])
            if (
                record["path"] != target.relative_to(self.paths.root).as_posix()
                or job.kind != "acquisition"
                or job.metadata.get("destination")
                != destination.relative_to(self.paths.root).as_posix()
                or job.metadata.get("project_id") != record["project_id"]
                or job.metadata.get("role") != record["role"]
            ):
                raise ValueError()
            return target, project
        except (KeyError, TypeError, ValueError) as error:
            raise AcquisitionError(
                "DOWNLOAD_DESTINATION_INVALID",
                "Publication record does not match its authorized job destination",
            ) from error

    def publish(self, stage, target, record, *, control):
        expected, _ = self.publication_target(record)
        stage = self.paths.read_path(stage)
        if target != expected or stage.parent != self.paths.root / ".state/tmp" / (
            "acquisition-" + record["job_id"]
        ):
            raise AcquisitionError("DOWNLOAD_DESTINATION_INVALID", "Invalid publication")
        # Copy through pinned descriptors into a destination-local temporary;
        # only the complete validated file is linked into its exclusive name.
        temporary = "." + uuid.uuid4().hex + ".partial"
        with directory_fd(stage.parent) as src, directory_fd(target.parent) as dst:
            fd = os.open(stage.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=src)
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
                    raise AcquisitionError("PUBLICATION_CONFLICT", "Unsafe staging artifact")
                out = os.open(
                    temporary,
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,
                    0o600,
                    dir_fd=dst,
                )
                digest = hashlib.sha256()
                size = 0
                with os.fdopen(os.dup(fd), "rb") as source, os.fdopen(out, "wb") as output:
                    while block := source.read(65536):
                        size += len(block)
                        if size > self.limits.max_bytes:
                            raise AcquisitionError("DOWNLOAD_SIZE_LIMIT", "Publication too large")
                        digest.update(block)
                        output.write(block)
                    output.flush()
                    os.fsync(output.fileno())
                if digest.hexdigest() != record["sha256"] or size != record["size_bytes"]:
                    raise AcquisitionError("PUBLICATION_CONFLICT", "Staging identity changed")
                control.check()
                os.link(
                    temporary, target.name, src_dir_fd=dst, dst_dir_fd=dst, follow_symlinks=False
                )
                os.unlink(temporary, dir_fd=dst)
                os.fsync(dst)
            finally:
                os.close(fd)
                try:
                    os.unlink(temporary, dir_fd=dst)
                except FileNotFoundError:
                    pass
        if self.inspect(target).content_sha256 != record["sha256"]:
            raise AcquisitionError("PUBLICATION_CONFLICT", "Published identity changed")

    def convert(self, source, stage, media, fmt, mono, control):
        if fmt not in ("mp3", "wav", "m4a"):
            raise AcquisitionError("UNSUPPORTED_MEDIA", "Choose mp3, wav or m4a")
        if not media.audio_streams:
            raise AcquisitionError("AUDIO_STREAM_MISSING", "Source has no audio stream")
        target = stage / ("audio." + fmt)
        codec = {
            "mp3": ["-c:a", "libmp3lame", "-b:a", "192k"],
            "wav": ["-c:a", "pcm_s24le", "-ar", "48000"],
            "m4a": ["-c:a", "aac", "-b:a", "192k"],
        }[fmt]
        args = [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-n",
            "-threads",
            str(self.config.resources.cpu_budget),
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            "mov,matroska,webm,wav,mp3,flac,ogg,aac",
            *(
                ["-enable_drefs", "0", "-use_absolute_path", "0"]
                if "mov" in (media.container or "").split(",")
                else []
            ),
            "-i",
            str(source),
            "-map",
            "0:a:0",
            "-vn",
            *codec,
        ]
        if mono:
            args += ["-ac", "1"]
        args += [
            "-threads",
            str(self.config.resources.cpu_budget),
            "-fs",
            str(self.limits.max_bytes),
            str(target),
        ]
        control.run(args, cwd=self.paths.root, timeout=self.limits.deadline)
        control.check()
        output = self.inspect(target)
        if (
            target.stat().st_size >= self.limits.max_bytes
            or abs(float(output.duration.fraction) - float(media.duration.fraction)) > 0.15
        ):
            raise AcquisitionError(
                "AUDIO_CONVERSION_FAILED", "Conversion truncated or duration differs"
            )
        return target

    def extract_url(self, url, stage, quality, control):
        p = validate_url(url)
        if p.hostname not in (
            "www.youtube.com",
            "youtube.com",
            "youtu.be",
            "www.instagram.com",
            "instagram.com",
            "archive.org",
        ):
            raise AcquisitionError(
                "UNSUPPORTED_SOURCE",
                "Extractor route limited to explicitly qualified platform families",
            )
        if quality not in ("best", "720", "1080"):
            raise AcquisitionError("UNSUPPORTED_SOURCE", "Choose best, 720 or 1080")
        fmt = "best[protocol=https][vcodec!=none][acodec!=none]"
        if quality != "best":
            fmt += f"[height<={quality}]"
        import json

        node = shutil.which("node", path=controlled_environment()["PATH"])
        if node is None:
            raise AcquisitionError(
                "DOWNLOAD_DEPENDENCY_UNAVAILABLE", "A supported Node runtime is unavailable"
            )
        result = control.run(
            [
                sys.executable,
                "-m",
                "yt_dlp",
                "--ignore-config",
                "--no-plugin-dirs",
                "--no-remote-components",
                "--no-js-runtimes",
                "--js-runtimes",
                "node:" + node,
                "--no-playlist",
                "--playlist-end",
                "1",
                "--skip-download",
                "--dump-single-json",
                "--no-warnings",
                "--socket-timeout",
                "10",
                "--retries",
                "0",
                "--extractor-retries",
                "0",
                "-f",
                fmt,
                "--",
                url,
            ],
            cwd=stage,
            timeout=min(60, self.limits.deadline),
            capture_limit_bytes=2_000_000,
        )
        if result.stdout_truncated:
            raise AcquisitionError("DOWNLOAD_UNAVAILABLE", "Extractor metadata exceeds limit")
        try:
            value = json.loads(result.stdout)
            if not isinstance(value, dict) or not isinstance(value.get("url"), str):
                raise ValueError()
        except (ValueError, TypeError):
            raise AcquisitionError(
                "DOWNLOAD_VALIDATION_FAILED", "Extractor metadata is invalid"
            ) from None
        if (
            value.get("_type", "video") != "video"
            or value.get("is_live")
            or value.get("fragments")
            or value.get("requested_formats")
            or value.get("protocol") not in ("http", "https")
        ):
            raise AcquisitionError(
                "UNSUPPORTED_SOURCE",
                "Only single progressive streams are qualified; fragmented/merged/live streams declined",
            )
        return value["url"]

    def media(self, client, project):
        p = self.org.resolve("project", project, client)
        folder = self.manifest_directory(p)
        return [self.org.read(path) for path in sorted(folder.glob("*.json"))]

    def recover(self):
        self.jobs.recover_stale()
        results = []
        with locked(self.paths):
            for intent in (self.paths.root / ".state/acquisition").glob("*.json"):
                r = self.org.read(intent)
                job = self.jobs.get(r["job_id"])
                if job.state in (JobState.RUNNING, JobState.CANCELLED, JobState.SUCCEEDED):
                    continue
                if job.cancel_requested:
                    results.append({"job_id": job.id, "status": "CANCEL_REQUEST_REQUIRES_REVIEW"})
                    continue
                if intent.stem != r.get("job_id"):
                    raise AcquisitionError(
                        "ACQUISITION_RECOVERY_REQUIRED", "Intent filename and job identity disagree"
                    )
                target, p = self.publication_target(r)
                if not target.exists():
                    results.append({"job_id": job.id, "status": "NO_PUBLICATION_RETRY_SOURCE"})
                    continue
                if (
                    self.inspect(target).content_sha256 != r["sha256"]
                    or target.stat().st_nlink != 1
                ):
                    results.append({"job_id": job.id, "status": "IDENTITY_CONFLICT"})
                    continue
                manifest = self.manifest_directory(p) / f"{job.id}.json"
                if not manifest.exists():
                    atomic_write_json(manifest, r, overwrite=False)
                elif any(
                    self.org.read(manifest).get(key) != r.get(key)
                    for key in ("sha256", "path", "job_id", "project_id", "role", "size_bytes")
                ):
                    raise AcquisitionError("PUBLICATION_CONFLICT", "Manifest conflict")
                if job.state != JobState.QUEUED:
                    self.jobs.retry(job.id)
                claimed = self.jobs.claim(job.id)
                if claimed:
                    self.jobs.succeed(job.id, claimed.owner_token, artifacts=[r])
                    results.append({"job_id": job.id, "status": "RECOVERED"})
        return results

    @staticmethod
    def capabilities():
        from importlib.metadata import version

        return {
            "local": {"status": "IMPLEMENTED", "version": "1"},
            "http": {
                "status": "IMPLEMENTED",
                "version": version("httpx"),
                "resume": "restart only",
            },
            "yt-dlp": {
                "status": "IMPLEMENTED_PROGRESSIVE_ONLY",
                "version": version("yt-dlp"),
                "ejs": version("yt-dlp-ejs"),
                "youtube": "UNVERIFIED",
                "instagram": "UNVERIFIED",
                "limits": "No fragments, merges or external downloader; extractor networking is not isolated by HTTP backend",
            },
            "drive": {
                "status": "UNVERIFIED",
                "next_step": "Public direct blob URLs can use HTTP; share pages/folders/authenticated API not configured",
            },
            "rclone": {"status": "NOT_CONFIGURED"},
            "audio": {"formats": ["mp3", "wav", "m4a"], "scope": "Conversion only; no restoration"},
        }
