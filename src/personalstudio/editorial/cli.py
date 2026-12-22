"""The existing assistant-facing CLI. Project and revision are always explicit."""

from pathlib import Path

import typer
from pydantic import ValidationError

from personalstudio.assets.service import Library
from personalstudio.core.serialization import loads_json
from personalstudio.intelligence.models import AnalysisError, Recipe
from personalstudio.timeline.projections import diff

from .decisions import Policy, Request, hooks, suggestions
from .preview import preview, verify
from .service import apply_cut, coverage, descriptor, load_analysis, page, store, undo
from .speech import Speech, check, model_check, subtitles, transcribe, verified


def register(app, load, execute):
    edit = typer.Typer(no_args_is_help=True)
    app.add_typer(edit, name="edit")

    @edit.callback()
    def setup(
        ctx: typer.Context, client: str = typer.Option(...), project: str = typer.Option(...)
    ):
        ctx.meta["editor"] = dict(client=client, project=project)

    def call(ctx, fn):
        def operation():
            cfg, paths = load(ctx)
            args = ctx.meta["editor"]
            try:
                lib = Library(paths.root, scope="combined", config=cfg.config, **args)
                return fn(lib, lib.project(**args))
            except ValidationError as exc:
                err = exc.errors(include_input=False)[0]
                raise AnalysisError("EDIT_INPUT", str(err["loc"]) + ": " + err["type"]) from exc
            except (ValueError, KeyError, IndexError, TypeError, StopIteration) as exc:
                raise AnalysisError(
                    "EDIT_INPUT",
                    "Check project, clocks, registered source, evidence and decision IDs",
                ) from exc

        execute(operation, title="Editorial review", json_output=True)

    @edit.command()
    def analyze(ctx: typer.Context, source: str, role: str = "Raw", seconds: int = 180):
        """Register a designated project file and collect analysis timing, sound and shots."""

        def run(lib, p):
            ctx_args = ctx.meta["editor"]
            recipe = Recipe(max_seconds=seconds, max_frames=12000, timeout=900, max_images=16)
            record = lib.ingest(source, register=True, role=role, **ctx_args)
            m = lib.analyze(record["ingestion_id"], recipe=recipe, **ctx_args)
            return dict(
                manifest=str(Path(m["artifacts"][0]["path"]).parent / "manifest.json"),
                status=m["status"],
                missing=m["missing_stages"],
                sha256=m["source_sha256"],
            )

        call(ctx, run)

    @edit.command("transcribe")
    def recognize(
        ctx: typer.Context,
        manifest: str,
        language: str = "auto",
        dry_run: bool = False,
        config: Path | None = None,
    ):
        def run(lib, p):
            cfg = (
                Speech.model_validate_json(verified(lib, config, limit=16384))
                if config
                else Speech(language=language)
            )
            if dry_run:
                return dict(model=model_check(), peak_mib=768, config=cfg.model_dump())
            d = transcribe(lib, p, manifest, cfg)
            if d["phrases"]:
                subtitles(lib, d)
            return dict(
                analysis=d["key"],
                folder=d["folder"],
                words=len(d["words"]),
                language=d["language"],
                flags=d["flags"][:30],
                seconds=d["seconds"],
            )

        call(ctx, run)

    @edit.command()
    def evidence(
        ctx: typer.Context,
        analysis: str,
        view: str = "speech",
        offset: int = 0,
        count: int = 12,
        query: str = "",
        seconds: int = 30,
        mode: str = "conservative",
    ):
        """Inspect speech, pauses, takes, fillers or hooks with stable IDs."""

        def run(lib, p):
            data = load_analysis(lib, p, analysis)
            policy = Policy(review=mode)
            result = page(data, offset, count, query, policy)
            m = lib.verify_manifest(lib.paths.read_path(data["audio"]["manifest"]))
            v = m["measured"].get("video", {})
            info = dict(
                contact_sheets=[
                    a["path"] for a in m["artifacts"] if a["name"].startswith("sheet-")
                ],
                pacing=v.get("pacing"),
                motion=v.get("motion_summary"),
            )
            if view == "assembly":
                current = store(lib, p).get()
                record = descriptor(lib, p, current.timeline)
                check(record["request"]["analysis"] == analysis, "Select the active speech result")
                return dict(
                    revision=current.manifest.revision,
                    parent=current.manifest.parent,
                    frames=record["frames"],
                    fps=record["request"]["fps"],
                    sources=[
                        dict(id=x.id, kind=x.kind, media=x.media_id, sha256=x.sha256)
                        for x in current.timeline.sources
                    ],
                    references=[
                        dict(
                            source=x["source"],
                            basis=x["basis"],
                            pause_ms=x["pause_ms"],
                            weight=x["weight"],
                        )
                        for x in record["references"]
                    ],
                    protected=record["locks"][offset : offset + count],
                    reviewed_text=list(record["corrections"].items())[offset : offset + count],
                    actions=record["request"]["actions"][offset : offset + count],
                    cuts=record["removed"][offset : offset + count],
                    warnings=record["flags"][offset : offset + count],
                )
            if view == "speech":
                return dict(**result, visual=info)
            if view == "hooks":
                return dict(hooks=hooks(data, seconds))
            if view == "pauses":
                return dict(pauses=result["pauses"])
            check(view in ("takes", "fillers"), "Choose speech, hooks, takes, pauses or fillers")
            rows = suggestions(data, policy, info)["retakes" if view == "takes" else "fillers"]
            return dict(total=len(rows), items=rows[offset : offset + count])

        call(ctx, run)

    @edit.command()
    def broll(ctx: typer.Context, query: str):
        call(ctx, lambda lib, p: coverage(lib, p, query))

    @edit.command()
    def apply(ctx: typer.Context, decisions: Path, dry_run: bool = False):
        """Validate a complete rough cut. Supply the expected head for revisions."""

        def run(lib, p):
            req = Request.model_validate(loads_json(verified(lib, decisions, limit=256000)))
            result = apply_cut(lib, p, req, dry_run)
            d = result["proposal"]
            result["summary"] = (
                f"{d['end'] - d['start']} source frames to {d['frames']} output frames. {len(d['removed'])} removals or lifts. Review before approval."
            )
            return result

        call(ctx, run)

    @edit.command("preview")
    def render(ctx: typer.Context, revision: str, profile: str = "simple"):
        call(ctx, lambda lib, p: preview(lib, p, revision, profile))

    @edit.command("verify")
    def inspect(ctx: typer.Context, job: str):
        call(ctx, lambda lib, p: verify(lib, p, job))

    @edit.command("undo")
    def revert(ctx: typer.Context, revision: str):
        call(ctx, lambda lib, p: undo(lib, p, revision))

    @edit.command()
    def compare(ctx: typer.Context, before: str, after: str):
        def run(lib, p):
            st = store(lib, p)
            return diff(st.get(before).timeline, st.get(after).timeline)

        call(ctx, run)

    @edit.command()
    def jobs(ctx: typer.Context, cancel: str = ""):
        def run(lib, p):
            rows = [j for j in lib.jobs.list() if j.kind in ("speech", "edit-preview")]
            if cancel:
                check(any(j.id == cancel for j in rows), "Select an editorial job")
                return dict(state=lib.jobs.request_cancel(cancel).state.value)
            return dict(
                workspace_jobs=[
                    dict(job=j.id, state=j.state.value, stage=j.kind) for j in rows[:80]
                ]
            )

        call(ctx, run)
