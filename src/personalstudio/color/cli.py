"""Project-scoped color review commands. Heavy imports deferred."""

import hashlib
import json
from pathlib import Path

import typer

from personalstudio.assets.service import Library
from personalstudio.editorial.speech import check, put, verified
from personalstudio.intelligence.models import AnalysisError
from personalstudio.mixing.cli import document
from personalstudio.voice.service import verify

from .models import Grade, Primary, Review, Table
from .presets import presets
from .service import STATE, decision, execute, fingerprint, restore


def report(lib, p, job):
    row = verify(lib, p, job, group="color")
    return json.loads(
        verified(lib, Path(row["folder"]) / "report.json", row["files"]["report.json"])
    )


def register(app, load, output):
    group = typer.Typer(no_args_is_help=True)
    app.add_typer(group, name="color")

    @group.callback()
    def setup(
        ctx: typer.Context,
        client: str = typer.Option(...),
        project: str = typer.Option(...),
        json_output: bool = typer.Option(True, "--json/--human"),
    ):
        ctx.meta["color_scope"] = dict(client=client, project=project)
        ctx.meta["color_json"] = json_output

    def call(ctx, fn):
        def invoke():
            cfg, paths = load(ctx)
            scope = ctx.meta["color_scope"]
            try:
                lib = Library(paths.root, scope="combined", config=cfg.config, **scope)
                return fn(lib, lib.project(**scope))
            except (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError):
                raise AnalysisError(
                    "COLOR_INPUT",
                    "Check the project, source hash, SDR interpretation, LUT, interval and typed grade",
                ) from None

        output(invoke, title="SDR color review", json_output=ctx.meta["color_json"])

    @group.command("doctor")
    def doctor(ctx: typer.Context):
        call(
            ctx,
            lambda lib, p: dict(
                runtime=fingerprint(lib),
                admission=lib.monitor.admit(
                    estimated_peak_bytes=900 * 1024**2, estimated_scratch_bytes=990000000
                ).to_dict(),
                output="BT.709 limited yuv420p",
                hdr=False,
                log=False,
            ),
        )

    @group.command("presets")
    def inventory(ctx: typer.Context):
        call(ctx, lambda lib, p: presets())

    @group.command("analyze")
    @group.command("scopes")
    @group.command("compare")
    @group.command("correct")
    @group.command("balance")
    @group.command("curves")
    @group.command("window")
    @group.command("skin")
    @group.command("apply")
    @group.command("preview")
    def grade(
        ctx: typer.Context,
        recipe: str,
        parent: str | None = None,
        preset: str | None = None,
        dry_run: bool = False,
    ):
        """Use a Review document. Correct and balance derive settings from the selected frame."""

        def op(lib, p):
            r = Review.model_validate(document(lib, recipe))
            k = ctx.info_name
            if preset:
                item = presets()[preset]
                r = r.model_copy(
                    update=dict(
                        grade=r.grade.model_copy(
                            update=dict(look=Primary(**item["look"]), strength=item["strength"])
                        )
                    )
                )
            if k in ("window", "skin"):
                check(
                    any(k == "window" or a.role == "skin" for a in r.grade.regions),
                    "Specify matching windows",
                )
            if k == "curves":
                check(any(r.grade.curves.model_dump().values()), "Specify curves")
            if k in ("correct", "balance") and not dry_run:
                from .analysis import balance

                row = execute(lib, p, r, preview=False, parent=parent)
                d = report(lib, p, row["job"])
                if k == "balance":
                    check(r.patch, "Choose a neutral patch")
                    primary = r.grade.source.model_copy(update=dict(balance=balance(d["before"])))
                else:
                    check(not r.patch, "Use balance for selected neutral patches")
                    primary = Primary(**d["proposal"]["primary"])
                r = r.model_copy(update=dict(grade=r.grade.model_copy(update=dict(source=primary))))
            return execute(
                lib,
                p,
                r,
                preview=k not in ("scopes", "analyze", "compare"),
                parent=parent,
                dry=dry_run,
            )

        call(ctx, op)

    @group.command("verify")
    def inspect(ctx: typer.Context, job: str):
        call(ctx, lambda lib, p: verify(lib, p, job, group="color"))

    @group.command("inspect")
    def inspect_grade(ctx: typer.Context, revision: str):
        call(ctx, lambda lib, p: decision(lib, p, revision))

    @group.command("restore")
    def replay(ctx: typer.Context, revision: str, dry_run: bool = False):
        call(ctx, lambda lib, p: restore(lib, p, revision, dry=dry_run))

    @group.command("reference")
    def reference(ctx: typer.Context, job: str, manifest: str | None = None):
        def op(lib, p):
            row = verify(lib, p, job, group="color")
            d = report(lib, p, job)
            result = dict(
                frame=d["still"],
                profile=d["before"],
                regions=d["selections"],
                frames=d["profiles"],
                shots=d["shots"],
            )
            if manifest:
                check(
                    lib.paths.read_path(manifest).is_relative_to(lib.base(p)),
                    "Project reference required",
                )
                m = lib.verify_manifest(manifest)
                r = Review.model_validate_json(
                    verified(lib, Path(row["folder"]) / "recipe.json", row["files"]["recipe.json"])
                )
                check(m["source_sha256"] == r.source.sha, "Different reference media")
                result["candidates"] = lib.read_json(lib.artifact(m, "shots.json"))["candidates"][
                    :120
                ]
                result["m05"] = dict(
                    analysis=m["analysis_id"],
                    status=m["status"],
                    color=lib.read_json(lib.artifact(m, "color.json")),
                )
            return result

        call(ctx, op)

    @group.command("match")
    def matching(ctx: typer.Context, job: str, references: str, related: bool = False):
        """Propose editable per-shot settings from weighted verified review jobs."""

        def op(lib, p):
            from .analysis import match

            d = report(lib, p, job)
            items = document(lib, references)
            check(1 <= len(items) <= 8, "Use one to eight references")
            refs = []
            for item in items:
                row = report(lib, p, item["job"])
                refs.append(
                    row["profiles"][str(item["frame"])] if "frame" in item else row["before"]
                )

            def edits(profile):
                return {
                    mode: match(
                        profile,
                        refs,
                        [v["weight"] for v in items],
                        related=related,
                        creative=mode == "creative",
                    ).model_dump()
                    for mode in (["related"] if related else ["conservative", "creative"])
                }

            return dict(
                selected=edits(d["before"]),
                samples={k: edits(v) for k, v in d["profiles"].items()},
                approved=False,
            )

        call(ctx, op)

    def table(lib, p, data, src, dst, dry):
        from .cube import parse

        dim, n, lo, hi, _ = parse(data)
        entry = Table(sha=hashlib.sha256(data).hexdigest(), input_space=src, output_space=dst)
        path = STATE / p.id / "tables" / (entry.sha + ".cube")
        if not dry:
            put(lib, path, data)
        return dict(
            lut=entry.model_dump(),
            path=str(path),
            dimension=dim,
            size=n,
            domain=[lo.tolist(), hi.tolist()],
        )

    @group.command("lut-import")
    def ingest(
        ctx: typer.Context,
        path: str,
        input_space: str = typer.Option(...),
        output_space: str = typer.Option(...),
        dry_run: bool = False,
    ):
        def op(lib, p):
            check(
                path.lower().endswith(".cube")
                and not Path(path).is_absolute()
                and ".." not in Path(path).parts,
                "Use a workspace .cube",
            )
            return table(
                lib, p, verified(lib, path, limit=4000000), input_space, output_space, dry_run
            )

        call(ctx, op)

    @group.command("lut-export")
    def export(ctx: typer.Context, grade: str, size: int = 33, dry_run: bool = False):
        def op(lib, p):
            from .cube import export

            return table(
                lib,
                p,
                export(Grade.model_validate(document(lib, grade)), size),
                "bt709",
                "bt709",
                dry_run,
            )

        call(ctx, op)
