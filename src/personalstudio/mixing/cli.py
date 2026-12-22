"""Validated JSON adapters. Chat uses the same commands as local review."""

import json
from pathlib import Path

import typer

from personalstudio.acquisition.service import Acquisition
from personalstudio.assets.service import Library
from personalstudio.editorial.speech import check, verified
from personalstudio.intelligence.models import AnalysisError, fraction
from personalstudio.voice.service import receipt, verify

from .library import active_cards, analyze, candidate, generate, live, register, report, shortlist
from .models import Brief, Event, Mix, Synth, Track
from .planning import beat_map, fit, place, plan, policies, reference, suggestions
from .service import Binding, arrange, decision, editorial, render


def document(lib, name):
    check(
        not Path(name).is_absolute() and ".." not in Path(name).parts and name.endswith(".json"),
        "Select workspace JSON",
    )
    return json.loads(verified(lib, name, limit=400000))


def register_cli(app, load, execute):
    music, sfx, mix = [typer.Typer(no_args_is_help=True) for _ in range(3)]

    def setup(
        ctx: typer.Context,
        client: str = typer.Option(...),
        project: str = typer.Option(...),
        json_output: bool = typer.Option(True, "--json/--human"),
    ):
        ctx.meta["sound_json"] = json_output
        ctx.meta["sound"] = dict(client=client, project=project)

    for group, label in [(music, "music"), (sfx, "sfx"), (mix, "mix")]:
        group.callback()(setup)
        app.add_typer(group, name=label)

    def call(ctx, op):
        def invoke():
            cfg, paths = load(ctx)
            args = ctx.meta["sound"]
            try:
                lib = Library(paths.root, scope="combined", config=cfg.config, **args)
                return op(lib, lib.project(**args))
            except (
                ValueError,
                KeyError,
                TypeError,
                IndexError,
                StopIteration,
                AttributeError,
                OSError,
            ):
                raise AnalysisError(
                    "SOUND_INPUT", "Check scoped IDs, typed settings, clocks and file availability"
                ) from None

        execute(invoke, title="Sound review", json_output=ctx.meta["sound_json"])

    @music.command("import")
    def acquire(
        ctx: typer.Context,
        source: str,
        metadata: str,
        download: bool = False,
        dry_run: bool = False,
    ):
        """Copy an explicitly authorized local source or use the bounded direct downloader."""

        def op(lib, p):
            track = Track.model_validate(document(lib, metadata))
            if download:
                check(
                    track.availability == "direct" and source.startswith("https://"),
                    "Confirm authorized direct media",
                )
            if dry_run:
                return dict(
                    destination="project Assets",
                    candidate=track.model_dump(),
                    adapter="http" if download else "local",
                )
            a = Acquisition(lib.paths.root, config=lib.config)
            rec = a.acquire(
                source,
                adapter="http" if download else "local",
                client=p.client_id,
                project=p.id,
                role="Assets",
                creator=track.artist,
                permission=track.license,
            )
            asset = register(lib, rec["path"])
            return dict(
                card=candidate(lib, p, track, asset.catalog_id),
                duplicate=rec["deduplicated"],
                original=rec["sha256"],
            )

        call(ctx, op)

    @music.command("candidate")
    def card(
        ctx: typer.Context, metadata: str, asset: str | None = None, parent: str | None = None
    ):
        call(
            ctx,
            lambda lib, p: candidate(
                lib, p, Track.model_validate(document(lib, metadata)), asset, parent
            ),
        )

    @music.command("index")
    @sfx.command("index")
    def index(ctx: typer.Context, target: str | None = None):
        def op(lib, p):
            if target is None:
                return lib.scan()
            r = register(lib, target)
            return dict(asset=r.catalog_id, sha=r.sha256, analysis=analyze(lib, p, r.catalog_id))

        call(ctx, op)

    @music.command("search")
    @sfx.command("search")
    def search(ctx: typer.Context, query: str = "", scope: str = "all"):
        def op(lib, p):
            check(scope in ("all", "project", "client", "global"), "Invalid scope")
            rows = []
            cards = {}
            for card in active_cards(lib, p).values():
                if card["asset"]:
                    cards.setdefault((card["asset"], card["sha"]), []).append(card["track"])
            for r in lib.records(scopes=() if scope == "all" else (scope,)):
                if r.extraction.category != "audio":
                    continue
                tracks = cards.get((r.catalog_id, r.sha256), [])
                if (
                    query.casefold()
                    not in (
                        r.path
                        + " "
                        + str(tracks)
                        + str(r.annotations)
                        + " "
                        + str(r.acquired)
                        + " "
                        + str(r.extraction.metadata)
                    ).casefold()
                ):
                    continue
                rows.append(
                    dict(
                        asset=r.catalog_id,
                        path=r.path,
                        available=r.availability,
                        sha=r.sha256,
                        scope=r.scope,
                        metadata=r.extraction.metadata,
                        tracks=tracks,
                    )
                )
                if len(rows) >= 100:
                    break
            return dict(results=rows)

        call(ctx, op)

    @music.command("shortlist")
    def rank(ctx: typer.Context, brief: str, kind: str = "music"):
        call(
            ctx,
            lambda lib, p: dict(
                candidates=shortlist(lib, p, Brief.model_validate(document(lib, brief)), kind)
            ),
        )

    @music.command("analyze")
    def inspect_music(ctx: typer.Context, asset: str, dry_run: bool = False):
        call(ctx, lambda lib, p: analyze(lib, p, asset, dry=dry_run))

    @music.command("reference")
    def profile(
        ctx: typer.Context, asset: str, binding: str | None = None, manifest: str | None = None
    ):
        def op(lib, p):
            d = report(lib, p, analyze(lib, p, asset))
            if manifest:
                check(
                    not binding and lib.paths.read_path(manifest).is_relative_to(lib.base(p)),
                    "Select one project reference",
                )
                m = lib.verify_manifest(manifest)
                check(m["source_sha256"] == live(lib, asset).sha256, "Mismatched reference")
                shots = lib.read_json(lib.artifact(m, "shots.json"))
                changes = [round(fraction(c["time"]) * 48000) for c in shots["candidates"]]
                return dict(
                    **reference(d, shots=changes),
                    candidate_source=m["analysis_id"],
                    coverage=m["status"],
                )
            if not binding:
                return reference(d)
            origin, _, _ = editorial(lib, p, Binding.model_validate(document(lib, binding)))
            check(live(lib, asset).sha256 == origin["video"], "Select the matching reference movie")
            return reference(
                d, origin["phrases"], [c["left"] for c in origin["editorial"]["cuts"][1:]]
            )

        call(ctx, op)

    @music.command("beats")
    def beats(ctx: typer.Context, asset: str, corrections: str | None = None):
        call(
            ctx,
            lambda lib, p: beat_map(
                report(lib, p, analyze(lib, p, asset)),
                document(lib, corrections) if corrections else None,
            ),
        )

    @music.command("fit")
    def fitting(ctx: typer.Context, asset: str, samples: int, options: str | None = None):
        def op(lib, p):
            length = analyze(lib, p, asset)["summary"]["samples"]
            args = document(lib, options) if options else {}
            check(
                set(args) <= set("offset start loop cross fade db ending name".split()),
                "Unsupported fit options",
            )
            return dict(cues=[c.model_dump() for c in fit(asset, length, samples, **args)])

        call(ctx, op)

    @music.command("replace")
    def replace(ctx: typer.Context, parent: str, asset: str, db: float = -12, dry_run: bool = True):
        def op(lib, p):
            d = decision(lib, p, parent)
            cfg = d["mix"]
            length = analyze(lib, p, asset)["summary"]["samples"]
            cfg["cues"] = [c for c in cfg["cues"] if c["route"] != "music"] + [
                c.model_dump() for c in fit(asset, length, cfg["samples"], db=db)
            ]
            return arrange(
                lib,
                p,
                Mix.model_validate(cfg),
                parent=parent,
                binding=Binding(**d["origin"]["binding"]),
                dry=dry_run,
            )

        call(ctx, op)

    @sfx.command("generate")
    @music.command("generate")
    def original(ctx: typer.Context, recipe: str, dry_run: bool = False):
        def op(lib, p):
            c = Synth.model_validate(document(lib, recipe))
            if dry_run:
                return dict(
                    recipe=c.model_dump(), destination="project Assets", scratch_limit=550000000
                )
            result = generate(lib, [c], project=p)
            r = register(lib, result["items"][0]["path"])
            return dict(
                generation=result, asset=r.catalog_id, analysis=analyze(lib, p, r.catalog_id)
            )

        call(ctx, op)

    @sfx.command("place")
    def align(
        ctx: typer.Context, asset: str, event: str, samples: int, db: float = -14, pan: float = 0
    ):
        call(
            ctx,
            lambda lib, p: place(
                asset,
                analyze(lib, p, asset)["summary"],
                Event.model_validate(document(lib, event)),
                samples,
                db,
                pan,
            ).model_dump(),
        )

    @sfx.command("suggest")
    def planner(ctx: typer.Context, settings: str):
        def op(lib, p):
            data = document(lib, settings)
            events = [Event.model_validate(e) for e in data["events"]]
            pool = {
                key: dict(style=style, **analyze(lib, p, key)["summary"])
                for key, style in data["library"].items()
            }
            return dict(
                events=plan(events, data["policy"], pool, **data.get("options", {})),
                snaps=suggestions(events, data.get("beats", []), data.get("tolerance", 3600)),
            )

        call(ctx, op)

    @mix.command("presets")
    def presets(ctx: typer.Context):
        call(ctx, lambda lib, p: dict(policies=policies(), schema=Mix.model_json_schema()))

    @mix.command("plan")
    @mix.command("master")
    def create(
        ctx: typer.Context,
        binding: str,
        settings: str,
        parent: str | None = None,
        dry_run: bool = False,
    ):
        def op(lib, p):
            cfg = decision(lib, p, parent)["mix"] if parent else {}
            values = document(lib, settings)
            check(isinstance(values, dict), "Expected stage patch")
            cfg.update(values)
            return arrange(
                lib,
                p,
                Mix.model_validate(cfg),
                binding=Binding.model_validate(document(lib, binding)),
                parent=parent,
                dry=dry_run or ctx.info_name == "plan",
            )

        call(ctx, op)

    @mix.command("inspect")
    def inspect_mix(ctx: typer.Context, revision: str):
        call(ctx, lambda lib, p: decision(lib, p, revision))

    @mix.command("duck")
    def duck(ctx: typer.Context, job: str):
        def op(lib, p):
            result = verify(lib, p, job, group="mix")
            d = json.loads(
                verified(lib, Path(result["folder"]) / "mix.json", result["files"]["mix.json"])
            )
            return dict(
                step=240,
                reduction_db=d["duck"],
                active=d["active"],
                maximum_gain_step=d["peak_gain_step"],
            )

        call(ctx, op)

    @mix.command("stems")
    @mix.command("verify")
    def stems(ctx: typer.Context, job: str):
        call(ctx, lambda lib, p: verify(lib, p, job, group="mix"))

    @mix.command("preview")
    def preview(ctx: typer.Context, job: str, revision: str, dry_run: bool = False):
        call(ctx, lambda lib, p: render(lib, p, job, revision, dry=dry_run))

    @mix.command("compare")
    def compare(ctx: typer.Context, first: str, second: str):
        def op(lib, p):
            rows = [verify(lib, p, k, group="mix") for k in (first, second)]
            check(all("Master.wav" in r["files"] for r in rows), "Select two mixes")
            a, b = [r["summary"]["final"]["integrated"] for r in rows]
            return dict(
                a=rows[0], b=rows[1], delta_lu=b - a if a is not None and b is not None else None
            )

        call(ctx, op)

    @mix.command("cleanup")
    def cleanup(ctx: typer.Context, job: str, apply: bool = False):
        def op(lib, p):
            r = receipt(lib, p, job, group="mix")
            if apply:
                lib.paths.delete_regenerable(r["folder"])
            return dict(removed=apply, files=r["files"])

        call(ctx, op)
