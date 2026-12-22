"""Machine-readable mask operations. No model or input discovery on startup."""

import json
import sys
from fractions import Fraction
from pathlib import Path

import typer
from pydantic import ValidationError

from personalstudio.core.serialization import canonical_json_bytes as encode
from personalstudio.core.serialization import loads_json
from personalstudio.intelligence.models import AnalysisError, Recipe

from . import providers
from .store import BASE, Library, MaskPlan, analyze, blob, inspect, read, require


def register(app, load, execute):
    mask = typer.Typer(no_args_is_help=True)
    track = typer.Typer(no_args_is_help=True)
    models = typer.Typer(no_args_is_help=True)
    key = typer.Typer(no_args_is_help=True)
    for name, sub in [("mask", mask), ("track", track), ("models", models), ("key", key)]:
        app.add_typer(sub, name=name)

    def call(ctx, fn):
        def op():
            cfg, p = load(ctx)
            try:
                return fn(Library(p.root, config=cfg.config))
            except ValidationError as exc:
                e = exc.errors(include_input=False)[0]
                raise AnalysisError("MASK_PLAN", str(e["loc"]) + ": " + e["msg"]) from exc
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise AnalysisError(
                    "MASK_INVALID", "Check revision, frame, source and plan"
                ) from exc

        execute(op, title="Masking", json_output=True)

    @models.command("list")
    def listing(ctx: typer.Context):
        call(ctx, lambda lib: providers.capabilities(lib.paths))

    @models.command("doctor")
    def doctor(ctx: typer.Context):
        call(ctx, lambda lib: managed(lib, None, "doctor", 0))

    def command(group, name, choices=()):
        @group.command(name)
        def analyze_source(
            ctx: typer.Context, source: Path, plan: Path, dry_run: bool = False, force: bool = False
        ):
            """Read a complete MaskPlan JSON. Corrections name the parent revision."""

            def run(lib):
                data = loads_json(read(lib.paths, plan, limit=262144))
                require(isinstance(data, dict), "Expected plan object")
                if len(choices) == 1:
                    data.setdefault("provider", choices[0])
                spec = MaskPlan.model_validate_json(encode(data))
                require(
                    not choices or spec.provider in choices, "Provider does not match operation"
                )
                require(
                    name not in ("correct", "refine") or spec.parent,
                    "Supply a parent mask revision",
                )
                return analyze(
                    lib.paths.root, source, spec, dry=dry_run, force=force, config=lib.config
                )

            call(ctx, run)

    for name, choices in [
        ("analyze", ()),
        ("person", ("person",)),
        ("object", ("grabcut", "polygon", "alpha", "gray")),
        ("refine", ()),
        ("propagate", ("propagate",)),
        ("correct", ()),
    ]:
        command(mask, name, choices)
    for name in ("region", "point"):
        command(track, name, (name,))
    command(track, "correct", ("point", "region", "propagate"))
    command(key, "chroma", ("chroma",))

    @mask.command("inspect")
    @track.command("inspect")
    def show(ctx: typer.Context, revision: str):
        call(ctx, lambda lib: inspect(lib, revision))

    @track.command("attach")
    def attach(
        ctx: typer.Context, revision: str, count: int, fps: str = "24000/1001", scale: int = 1000
    ):
        from .binding import attachment

        def curves(lib):
            require(
                0 < scale <= 10000
                and len(fps) <= 24
                and fps.count("/") == 1
                and all(x.isdecimal() and int(x) > 0 for x in fps.split("/")),
                "Check rate and scale",
            )
            return dict(
                curves=attachment(inspect(lib, revision), count, Fraction(fps), scale=scale)
            )

        call(ctx, curves)

    @mask.command("export")
    def export(ctx: typer.Context, revision: str, frame: int = 0, channel: str = "cutout"):
        call(ctx, lambda lib: managed(lib, revision, channel, frame))

    @mask.command("jobs")
    def jobs(ctx: typer.Context):
        call(
            ctx,
            lambda lib: dict(
                jobs=[
                    dict(id=j.id, state=j.state.value) for j in lib.jobs.list() if j.kind == "mask"
                ]
            ),
        )

    @mask.command("cancel")
    def cancel(ctx: typer.Context, job: str):
        def stop(lib):
            require(lib.jobs.get(job).kind == "mask", "Expected mask job")
            return dict(state=lib.jobs.request_cancel(job).state.value)

        call(ctx, stop)


def managed(lib, rev, channel, index):
    info = providers.capabilities(lib.paths)
    if rev:
        doc = inspect(lib, rev, False)
        require(
            channel in ("raw", "mask", "rgb", "cutout", "initial")
            and 0 <= index < len(doc["rows"]),
            "Invalid channel or index",
        )
    else:
        require(info["model"]["installed"], "Install the pinned file per docs/owner/manual.md")
    lib.monitor.admit(estimated_peak_bytes=384 * 1024**2).require()
    with lib.operation("mask-export", dict(revision=rev), Recipe()) as stage:
        try:
            if rev:
                hashes = doc["rows"][index]["hashes"]
                plan = doc["identity"]["plan"]
                for sha in set(hashes.values()):
                    lib.paths.write_bytes(
                        stage.path / "plates" / (sha + ".png"), blob(lib.paths, sha)
                    )
                lib.paths.write_json(
                    stage.path / "frame.json",
                    dict(
                        frames=[hashes],
                        channel=channel,
                        spill=plan["edges"]["spill"] if plan["provider"] == "chroma" else 0,
                        key=plan["key"],
                    ),
                )
            else:
                lib.paths.write_bytes(stage.path / "model.onnx", providers.model(lib.paths))
            stage.run([sys.executable, "-m", "personalstudio.masking.cli", channel])
            if rev:
                out = BASE / "exports" / stage.job.id / (channel + ".png")
                src = stage.path / "frame.png"
                lib.paths.write_bytes(out, read(lib.paths, src))
                info = dict(output=str(out), revision=rev, frame=index)
            else:
                info["smoke_test"] = "192x192 finite binary class probabilities"
            lib.jobs.succeed(stage.job.id, stage.job.owner_token)
            return info
        finally:
            lib.paths.delete_regenerable(stage.path)


if __name__ == "__main__":
    if sys.argv[1] == "doctor":
        import cv2
        import numpy as np

        cv2.setNumThreads(2)
        cv2.ocl.setUseOpenCL(False)
        providers.person(
            providers.load(Path("model.onnx").read_bytes()), np.zeros((192, 192, 3), np.uint8)
        )
    else:
        from .plates import frame

        data = json.loads(Path("frame.json").read_bytes())
        if data["channel"] in ("mask", "raw", "rgb"):
            Path("frame.png").write_bytes(
                Path("plates/" + data["frames"][0][data["channel"]] + ".png").read_bytes()
            )
        else:
            frame(data, 0).save("frame.png")
