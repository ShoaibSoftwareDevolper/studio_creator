"""JSON interface. Inputs are bounded, local, and never executed."""

import os
from pathlib import Path

import typer
from pydantic import ValidationError

from personalstudio.core.serialization import loads_json
from personalstudio.intelligence.source import pinned

from .models import CreationError, Recipe, Review, ensure
from .research import Candidate, Candidates, ProviderResult, capabilities, shortlist
from .service import Creator, backend, checked


def register(app, load, execute):
    create = typer.Typer(no_args_is_help=True)
    research = typer.Typer(no_args_is_help=True)

    def context(
        ctx: typer.Context,
        scope: str = "global",
        client: str | None = None,
        project: str | None = None,
    ):
        ctx.meta["creation"] = (scope, client, project)

    for group, name in [(create, "create"), (research, "research")]:
        app.add_typer(group, name=name)
        group.callback()(context)

    def run(ctx, fn):
        def call():
            loaded, paths = load(ctx)
            try:
                return dict(
                    untrusted_data=True,
                    **fn(Creator(paths.root, *ctx.meta["creation"], config=loaded.config)),
                )
            except OSError:
                raise CreationError(
                    "INPUT_MISSING", "Check file availability, permissions and workspace storage"
                ) from None
            except (ValidationError, TypeError, ValueError, KeyError, RecursionError):
                raise CreationError(
                    "RECIPE_INVALID",
                    "Invalid input. Check typed fields, bounds and receipt identifiers",
                ) from None

        execute(call, json_output=True, title="Static assets")

    def data(s, path):
        ensure(
            not path.is_absolute()
            and ".." not in path.parts
            and path.suffix == ".json"
            and not s.paths.is_protected(path)
            and path.parts[0] not in ("Clients", ".state", ".cache"),
            "INPUT_MISSING",
            "Use an explicit workspace recipe JSON file",
        )
        with pinned(s.paths, path, max_bytes=262144) as (fd, _):
            return loads_json(os.pread(fd, 262144, 0))

    @create.command()
    def plan(ctx: typer.Context, brief: Path):
        """Supply JSON containing missing, method, rationale and optional crop requirements."""
        run(ctx, lambda s: s.plan(**data(s, brief)))

    @create.command()
    def generate(ctx: typer.Context, plan_id: str, source: Path, kind: str = "recipe"):
        """Choose --kind recipe, provider for returned bytes, or external for a reviewed HTTPS source."""

        def produce(s):
            model = {"recipe": Recipe, "provider": ProviderResult, "external": Candidate}[kind]
            return s.generate(plan_id, model.model_validate(data(s, source)))

        run(ctx, produce)

    @create.command()
    def inspect(ctx: typer.Context, candidate: str):
        run(ctx, lambda s: s.inspect_candidate(candidate))

    @create.command()
    def review(ctx: typer.Context, record: Path):
        run(ctx, lambda s: s.review(Review.model_validate(data(s, record))))

    @create.command()
    def publish(ctx: typer.Context, candidate: str):
        """Publish or resume an accepted candidate and refresh the exact catalog location."""
        run(ctx, lambda s: s.publish_candidate(candidate))

    @create.command()
    def history(ctx: typer.Context, plan_id: str):
        run(ctx, lambda s: s.history(plan_id))

    @create.command("capabilities")
    def available(ctx: typer.Context):
        def show(s):
            info = capabilities()
            try:
                info["versions"] = backend()
            except CreationError:
                info["skia"] = "UNAVAILABLE"
            return dict(**info, inbox=str(s.home / "inbox"))

        run(ctx, show)

    @create.command()
    def job(ctx: typer.Context, plan_id: str, job_id: str, cancel: bool = False):
        def status(s):
            ensure(
                job_id in {row["job"] for row in s.history(checked(plan_id))["attempts"]},
                "INPUT_MISSING",
            )
            if cancel:
                s.jobs.request_cancel(job_id)
            job = s.jobs.get(job_id)
            return dict(job=job.id, state=job.state.value, cancel_requested=job.cancel_requested)

        run(ctx, status)

    @research.command("shortlist")
    def compare(ctx: typer.Context, plan_id: str, candidates: Path):
        """Index up to twelve agent-researched candidates without contacting providers."""

        def collect(s):
            from personalstudio.core.hashing import content_hash

            report = shortlist(s.read_plan(plan_id), Candidates.model_validate(data(s, candidates)))
            folder = s.home / "research"
            s.paths.ensure_directory(folder)
            receipt = folder / (content_hash(report) + ".json")
            if not s.paths.read_path(receipt).exists():
                s.paths.write_json(receipt, report)
            return dict(**report, receipt=str(receipt))

        run(ctx, collect)
