"""Chat assistants author JSON decisions. CLI execution never interprets media instructions."""

from pathlib import Path

import typer
from pydantic import ValidationError

from personalstudio.assets.service import Library
from personalstudio.core.serialization import canonical_json_bytes as encode
from personalstudio.core.serialization import loads_json
from personalstudio.editorial.service import store
from personalstudio.editorial.speech import check, verified
from personalstudio.intelligence.models import AnalysisError

from .models import Brief, Revision
from .profiles import Output
from .sources import inventory
from .workflow import Director


def read(d, path, model):
    check(
        not Path(path).is_absolute() and ".." not in Path(path).parts and path.endswith(".json"),
        "Use relative decision JSON",
    )
    return model.model_validate_json(encode(loads_json(verified(d.lib, path, limit=400000))))


def inspect(d):
    st = store(d.lib, d.p)
    current = st.inspect_snapshot().manifest.revision if st.head_path.exists() else None
    return dict(
        project=d.p.id,
        client=d.p.client_id,
        root=d.p.path,
        editorial=current,
        editorial_approved=bool(current and st._approval(current)),
        active=d.head(),
        inventory=inventory(d.lib, d.p),
    )


def register(app, load, execute):
    group = typer.Typer(no_args_is_help=True)
    app.add_typer(group, name="director")

    @group.callback()
    def setup(
        ctx: typer.Context,
        client: str = typer.Option(...),
        project: str = typer.Option(...),
        json_output: bool = typer.Option(True, "--json/--human"),
    ):
        ctx.meta["director"] = dict(client=client, project=project)
        ctx.meta["director_json"] = json_output

    def call(ctx, fn):
        def invoke():
            cfg, paths = load(ctx)
            scope = ctx.meta["director"]
            try:
                lib = Library(paths.root, scope="combined", config=cfg.config, **scope)
                return fn(Director(lib, lib.project(**scope), **scope))
            except ValidationError as exc:
                e = exc.errors(include_input=False)[0]
                raise AnalysisError("DIRECTOR_INPUT", str(e["loc"]) + " " + e["type"]) from None
            except (
                ValueError,
                TypeError,
                KeyError,
                AttributeError,
                IndexError,
                StopIteration,
                RecursionError,
            ):
                raise AnalysisError(
                    "DIRECTOR_INPUT", "Check project scope, decision schema, files and revision"
                ) from None

        execute(invoke, json_output=ctx.meta["director_json"], title="Local unapproved review")

    @group.command("inspect")
    def discover(ctx: typer.Context):
        call(ctx, inspect)

    @group.command("start")
    def start(
        ctx: typer.Context,
        raw: str,
        goal: str,
        frames: int | None = None,
        first: int = 0,
        aspect: str = "16:9",
        captions: bool = False,
        dry_run: bool = False,
    ):
        """Start a restrained 25 fps interview. Optional first and length are frame counts."""

        def build(d):
            check(
                "Raw/" + raw in inventory(d.lib, d.p),
                "Select the exact imported Raw filename from inspect",
            )
            check(
                first >= 0 and ((frames is None and not first) or (frames and 1 <= frames <= 4500)),
                "Use a nonnegative first frame with an explicit length",
            )
            edit = dict(captions=captions)
            if frames:
                edit["window"] = dict(start=first * 640, end=(first + frames) * 640)
            b = Brief.model_validate_json(
                encode(
                    dict(
                        client=d.client,
                        project=d.project,
                        raw=raw,
                        wording=goal,
                        objective=goal,
                        kind="dialogue",
                        platform="web",
                        aspect=aspect,
                        fps="25",
                        target_seconds=(frames or 750) / 25,
                        audience="general",
                        genre="interview",
                        rhythm="Hold complete phrases",
                        edit=edit,
                        scenes=[
                            dict(
                                id="subject",
                                purpose="Keep the speaker in context",
                                visual="Preserve natural framing",
                                start=0,
                                end=frames or 750,
                            )
                        ],
                        treatment=dict(
                            concept=goal,
                            emotion="direct",
                            structure="Single take",
                            hierarchy="Speaker first",
                            composition="Preserve headroom",
                            image="Source footage",
                            lighting="Available light",
                            typography="High contrast captions if enabled",
                            motion="Hold",
                        ),
                        sound=dict(direction="Dialogue", strategy="Clean voice without a bed"),
                        color_direction="Natural SDR",
                        origins=dict(wording="owner", treatment="default", fps="default"),
                    )
                )
            )
            return dict(d.update(b=b, dry=dry_run), brief=b.model_dump(mode="json"))

        call(ctx, build)

    @group.command("brief")
    def brief(ctx: typer.Context, file: str, dry_run: bool = False):
        call(ctx, lambda d: d.update(b=read(d, file, Brief), dry=dry_run))

    @group.command("revise")
    def revise(ctx: typer.Context, file: str, dry_run: bool = False):
        call(ctx, lambda d: d.update(r=read(d, file, Revision), dry=dry_run))

    @group.command("memory")
    @group.command("status")
    def status(ctx: typer.Context, revision: str | None = None):
        call(ctx, lambda d: d.memory(revision))

    @group.command("scenes")
    @group.command("treatment")
    @group.command("decisions")
    def info(ctx: typer.Context, revision: str | None = None):
        def show(d):
            data = d.load(revision)
            name = ctx.info_name
            if name == "decisions":
                return data
            return {name: data["brief"][name], "revision": d.rid, "approval": None}

        call(ctx, show)

    @group.command("receipt")
    def receipt(ctx: typer.Context, digest: str):
        call(ctx, lambda d: d.get("receipts", digest))

    @group.command("references")
    @group.command("analyze")
    @group.command("plan")
    @group.command("rough")
    @group.command("run")
    @group.command("resume")
    @group.command("continue")
    @group.command("preview")
    @group.command("review")
    @group.command("verify")
    def run(
        ctx: typer.Context,
        revision: str | None = None,
        mode: str = "full",
        stage: str | None = None,
        quality: str = "draft",
        framing: str = "smart",
        width: int | None = None,
        height: int | None = None,
        crf: int | None = None,
        dry_run: bool = False,
    ):
        name = ctx.info_name

        def go(d):
            operation = name if name in ("analyze", "plan", "rough", "preview") else mode
            result = d.run(
                operation,
                "fusion" if name == "references" else stage,
                revision,
                dry_run,
                name == "verify",
                output=Output(
                    quality=quality, framing=framing, width=width, height=height, crf=crf
                ),
            )
            if name == "references" and "fusion" in d.results:
                result["comparison"] = d["fusion"]
            if "qa" in d.results:
                result["quality"] = d["qa"]["summary"]
            if not ctx.meta["director_json"] and not dry_run:
                return {
                    k: v
                    for k, v in result.items()
                    if k in ("state", "revision", "next", "review", "stale", "last")
                } | {
                    "attention": [
                        k
                        for k, v in result["rows"].items()
                        if v["state"]
                        in ("FAILED", "STALE", "WAITING_OWNER", "WAITING_INPUT", "WAITING_RESOURCE")
                    ]
                }
            return result

        call(ctx, go)

    @group.command("cleanup")
    def cleanup(ctx: typer.Context, days: int = 30, apply: bool = False):
        """Inspect workspace-wide disposable files. Applying requires an idle workspace."""
        from .maintenance import cleanup

        call(ctx, lambda d: cleanup(d, days, apply))

    @group.command("deliver")
    def package(
        ctx: typer.Context,
        revision: str,
        quality: str = typer.Option(...),
        framing: str = "smart",
        width: int | None = None,
        height: int | None = None,
        crf: int | None = None,
    ):
        """Export an explicitly selected dialogue revision locally."""
        from .delivery import deliver

        call(
            ctx,
            lambda d: deliver(
                d,
                revision,
                Output(quality=quality, framing=framing, width=width, height=height, crf=crf),
            ),
        )

    @group.command("verify-delivery")
    def audit(ctx: typer.Context, version: str):
        from .delivery import verify

        call(ctx, lambda d: verify(d, version))

    @group.command("correct")
    def correction(ctx: typer.Context, revision: str, apply: bool = False):
        from .correction import correct

        call(ctx, lambda d: correct(d, revision, apply))
