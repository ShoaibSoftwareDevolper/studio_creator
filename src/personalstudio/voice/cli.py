"""Assistant controls. JSON patches replace each named stage as a whole."""

import json
from pathlib import Path

import typer
from pydantic import ValidationError

from personalstudio.assets.service import Library
from personalstudio.editorial.speech import check, verified
from personalstudio.intelligence.models import AnalysisError

from .delivery import compare, export
from .models import ORDER, TARGETS, Chain, profiles
from .service import CACHE, doctor, receipt, revision, run, verify


def register(app, load, execute):
    voice = typer.Typer(no_args_is_help=True)
    app.add_typer(voice, name="voice")

    @voice.callback()
    def setup(ctx: typer.Context, client: str = "", project: str = ""):
        ctx.meta["voice"] = dict(client=client, project=project)

    def call(ctx, task, global_op=False):
        def invoke():
            cfg, paths = load(ctx)
            args = ctx.meta["voice"]
            try:
                if global_op:
                    return task(Library(paths.root, config=cfg.config), None)
                check(all(args.values()), "Select --client and --project before the command")
                lib = Library(paths.root, scope="combined", config=cfg.config, **args)
                return task(lib, lib.project(**args))
            except ValidationError as exc:
                err = exc.errors(include_input=False)[0]
                raise AnalysisError("VOICE_INPUT", str(err["loc"]) + " " + err["type"]) from None
            except (
                ValueError,
                KeyError,
                IndexError,
                TypeError,
                StopIteration,
                OSError,
                ImportError,
            ):
                raise AnalysisError(
                    "VOICE_INPUT", "Check settings, identifiers, local analysis group and media"
                ) from None

        execute(invoke, title="Voice", json_output=True)

    @voice.command("doctor")
    def diagnose(ctx: typer.Context):
        call(ctx, lambda lib, p: doctor(lib), True)

    @voice.command()
    def presets(ctx: typer.Context):
        call(
            ctx,
            lambda lib, p: dict(
                order=ORDER,
                targets=TARGETS,
                profiles={k: v.model_dump() for k, v in profiles().items()},
                schema=Chain.model_json_schema(),
            ),
            True,
        )

    @voice.command("enhance")
    @voice.command("analyze")
    def process(
        ctx: typer.Context,
        source: str,
        preset: str | None = None,
        settings: str | None = None,
        parent: str | None = None,
        dry_run: bool = False,
    ):
        """Select Raw basename or editorial Voice job. Settings is a workspace JSON stage patch."""

        def task(lib, p):
            if parent and not preset:
                data = revision(lib, p, parent)["config"]["chain"]
            else:
                data = profiles()[preset or "natural-clean"].model_dump()
            if settings:
                check(
                    not Path(settings).is_absolute()
                    and ".." not in Path(settings).parts
                    and settings.endswith(".json"),
                    "Workspace JSON required",
                )
                patch = json.loads(verified(lib, settings, limit=160000))
                check(isinstance(patch, dict), "Expected a chain patch")
                data.update(patch)
            return run(
                lib,
                p,
                source,
                Chain.model_validate(data),
                analyze=ctx.info_name == "analyze",
                parent=parent,
                dry=dry_run,
            )

        call(ctx, task)

    @voice.command("inspect")
    def inspect_revision(ctx: typer.Context, audio_revision: str):
        call(ctx, lambda lib, p: revision(lib, p, audio_revision))

    @voice.command("verify")
    def verify_job(ctx: typer.Context, job: str):
        call(ctx, lambda lib, p: verify(lib, p, job))

    @voice.command("compare")
    def listen(
        ctx: typer.Context,
        job: str,
        audio_revision: str,
        other: str | None = None,
        start: int = 0,
        end: int | None = None,
        dry_run: bool = False,
    ):
        """Matched A then B with half a second between. End is exclusive, in 48 kHz samples."""
        call(ctx, lambda lib, p: compare(lib, p, job, audio_revision, other, start, end, dry_run))

    @voice.command("export")
    def publish(
        ctx: typer.Context,
        job: str,
        audio_revision: str,
        picture: str,
        enhanced: bool = False,
        dry_run: bool = False,
    ):
        """Verified picture job. Simple keeps original dialogue unless --enhanced."""
        call(
            ctx, lambda lib, p: export(lib, p, job, audio_revision, picture, enhanced, dry=dry_run)
        )

    @voice.command()
    def cleanup(ctx: typer.Context, job: str, apply: bool = False):
        """Remove one receipted derivative, including damaged payloads. Defaults to a preview."""

        def task(lib, p):
            row = receipt(lib, p, job)
            if apply:
                lib.paths.delete_regenerable(CACHE / p.id / job)
            return dict(job=job, removed=apply, files=row["files"])

        call(ctx, task)
