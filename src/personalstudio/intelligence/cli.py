"""Agent-facing JSON operations; no replacement chat or editorial timeline."""

from pathlib import Path

import typer
from pydantic import ValidationError

from personalstudio.core.timebase import Rational

from .models import AnalysisError, Recipe
from .service import Intelligence


def register(app, load, execute):
    ingest = typer.Typer(no_args_is_help=True)
    analyze = typer.Typer(no_args_is_help=True)
    evidence = typer.Typer(no_args_is_help=True)
    proxy = typer.Typer(no_args_is_help=True)
    for name, group in [
        ("ingest", ingest),
        ("analyze", analyze),
        ("evidence", evidence),
        ("proxy", proxy),
    ]:
        app.add_typer(group, name=name)

    def service(ctx):
        loaded, paths = load(ctx)
        return Intelligence(paths.root, config=loaded.config)

    def run(fn):
        def validated():
            try:
                return fn()
            except (ValidationError, ValueError, TypeError):
                raise AnalysisError(
                    "ANALYSIS_INPUT_INVALID", "Invalid input; inspect command help and typed limits"
                ) from None

        execute(validated, json_output=True, title="Media intelligence")

    @ingest.command("media")
    def ingest_media(
        ctx: typer.Context,
        source: str,
        client: str = typer.Option(...),
        project: str = typer.Option(...),
        register: bool = False,
        role: str = "Raw",
    ):
        """Ingest an project ID/path, or explicitly register a project-local source in place."""
        run(
            lambda: service(ctx).ingest(
                source, client=client, project=project, register=register, role=role
            )
        )

    @ingest.command("project")
    def ingest_project(
        ctx: typer.Context,
        client: str = typer.Option(...),
        project: str = typer.Option(...),
        role: str = "References",
    ):
        """Ingest registered sources of one role; never crawl arbitrary media."""

        def action():
            s = service(ctx)
            records = [r for r in s.media(client, project) if r["role"] == role]
            if len(records) > 50:
                raise AnalysisError("ANALYSIS_LIMIT_EXCEEDED", "Select up to 50 sources explicitly")
            return {
                "ingestions": [
                    s.ingest(r["acquisition_id"], client=client, project=project) for r in records
                ]
            }

        run(action)

    @ingest.command("status")
    def ingest_status(
        ctx: typer.Context, client: str = typer.Option(...), project: str = typer.Option(...)
    ):
        run(
            lambda: {
                "ingestions": [
                    i.model_dump(mode="json") for i in service(ctx).ingestions(client, project)
                ]
            }
        )

    @analyze.command("reference")
    @analyze.command("footage")
    def reference(
        ctx: typer.Context,
        source: str,
        client: str = typer.Option(...),
        project: str = typer.Option(...),
        profile: str = "quick",
        start: str = "0",
        end: str | None = None,
        max_seconds: int = 60,
        max_frames: int = 3600,
        video_stream: int | None = None,
        audio_stream: int | None = None,
        threshold: float = 27.0,
    ):
        """Build measured evidence for a bounded source interval; interpretations remain empty."""
        run(
            lambda: service(ctx).analyze(
                source,
                client=client,
                project=project,
                recipe=Recipe(
                    profile=profile,
                    start=Rational.from_decimal(start),
                    end=Rational.from_decimal(end) if end else None,
                    max_seconds=max_seconds,
                    max_frames=max_frames,
                    video_stream=video_stream,
                    audio_stream=audio_stream,
                    threshold=threshold,
                ),
            )
        )

    @analyze.command("compare")
    def compare(ctx: typer.Context, manifests: list[Path]):
        run(lambda: service(ctx).compare(manifests))

    @analyze.command("status")
    def status(ctx: typer.Context):
        run(
            lambda: {
                "jobs": [
                    j.as_dict()
                    for j in service(ctx).jobs.list()
                    if j.kind in {"analysis", "proxy", "evidence", "comparison", "ingestion"}
                ]
            }
        )

    @analyze.command("cancel")
    def cancel(ctx: typer.Context, job_id: str):
        run(lambda: service(ctx).jobs.request_cancel(job_id).as_dict())

    @analyze.command("recover")
    def recover(ctx: typer.Context):
        """Mark only expired, proven-dead jobs interrupted; never publish incomplete staging."""
        run(lambda: {"recovered": service(ctx).jobs.recover_stale()})

    @evidence.command("report")
    @proxy.command("inspect")
    def report(ctx: typer.Context, manifest: Path):
        run(lambda: service(ctx).verify_manifest(manifest))

    @evidence.command("motion-strip")
    @evidence.command("contact-sheet")
    @evidence.command("frames")
    def frames(
        ctx: typer.Context,
        manifest: Path,
        client: str = typer.Option(...),
        project: str = typer.Option(...),
        times: list[str] = typer.Option([]),
        start_index: int | None = None,
        count: int = 12,
        stride: int = 1,
        roi: str | None = None,
    ):
        """Extract exact indexed frames, paginated sheets or consecutive strips; ROI is x,y,w,h in oriented extraction pixels."""
        run(
            lambda: service(ctx).evidence(
                manifest,
                client=client,
                project=project,
                times=times,
                start_index=start_index,
                count=count,
                stride=stride,
                roi=[int(x) for x in roi.split(",")] if roi else None,
            )
        )

    @proxy.command("create")
    def create_proxy(
        ctx: typer.Context,
        manifest: Path,
        client: str = typer.Option(...),
        project: str = typer.Option(...),
        profile: str = "draft",
        audio: bool = False,
    ):
        run(
            lambda: service(ctx).proxy(
                manifest, client=client, project=project, profile=profile, audio=audio
            )
        )

    @evidence.command("interpret")
    def interpret(ctx: typer.Context, manifest: Path, document: Path):
        def action():
            s = service(ctx)
            return s.save_interpretation(manifest, s.org.read(s.paths.read_path(document)))

        run(action)

    @ingest.command("transcript")
    def transcript(
        ctx: typer.Context,
        source: str,
        document: Path,
        client: str = typer.Option(...),
        project: str = typer.Option(...),
    ):
        def action():
            s = service(ctx)
            return s.import_transcript(
                source, s.org.read(s.paths.read_path(document)), client=client, project=project
            )

        run(action)
