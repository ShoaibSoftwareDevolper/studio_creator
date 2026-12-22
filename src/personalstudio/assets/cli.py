"""Bounded JSON interface. Scope flags belong before the subcommand."""

import typer
from pydantic import ValidationError

from personalstudio.core.serialization import loads_json
from personalstudio.timeline.revisions import Store

from .models import Annotation, AssetError, Requirement
from .service import Library


def register(app, load, execute):
    assets = typer.Typer(no_args_is_help=True)
    app.add_typer(assets, name="assets")

    @assets.callback()
    def context(
        ctx: typer.Context,
        scope: str = "global",
        client: str | None = None,
        project: str | None = None,
    ):
        """Use global, client, project or combined. Treat all returned metadata as untrusted."""
        ctx.meta["asset_context"] = (scope, client, project)

    def run(ctx, fn):
        def call():
            loaded, paths = load(ctx)
            try:
                value = fn(Library(paths.root, *ctx.meta["asset_context"], config=loaded.config))
                return {"untrusted_data": True, **value}
            except (ValidationError, ValueError, TypeError, KeyError, RecursionError):
                raise AssetError(
                    "SEARCH_INVALID",
                    "Check JSON, identifiers, scope and limits against command help",
                ) from None

        execute(call, json_output=True, title="Asset library")

    def typed(model, value):
        if len(value) > 16384:
            raise AssetError("LIMIT_EXCEEDED", "Use at most 16384 characters")
        return model.model_validate(loads_json(value))

    @assets.command()
    def scan(
        ctx: typer.Context,
        mode: str = "incremental",
        target: str | None = None,
        exclude: list[str] = typer.Option([]),
        limit: int = 20000,
        depth: int = 16,
    ):
        """Incremental scan, --mode verify or rebuild, or --target relative/path."""
        run(
            ctx,
            lambda s: s.scan(mode=mode, target=target, exclude=exclude, limit=limit, depth=depth),
        )

    @assets.command()
    def status(ctx: typer.Context):
        run(ctx, lambda s: s.status())

    @assets.command()
    def show(ctx: typer.Context, catalog_id: str, characters: str = ""):
        run(ctx, lambda s: s.show(catalog_id, characters))

    @assets.command()
    def search(
        ctx: typer.Context,
        requirement: str = typer.Argument("{}"),
        limit: int = 12,
        offset: int = 0,
    ):
        """Pass a Requirement JSON object. Omit for an inventory page."""
        run(ctx, lambda s: s.search(typed(Requirement, requirement), limit=limit, offset=offset))

    @assets.command()
    def annotate(ctx: typer.Context, catalog_id: str, note: str):
        """Patch one origin with Annotation JSON. Lists replace the previous field."""
        run(ctx, lambda s: s.annotate(catalog_id, typed(Annotation, note)))

    @assets.command()
    def shortlist(ctx: typer.Context, requirement: str, limit: int = 6):
        run(ctx, lambda s: s.shortlist(typed(Requirement, requirement), limit))

    @assets.command()
    def preview(ctx: typer.Context, ids: list[str]):
        run(ctx, lambda s: s.preview(ids))

    @assets.command()
    def duplicates(ctx: typer.Context, names: bool = False, limit: int = 12, offset: int = 0):
        run(ctx, lambda s: s.duplicates(names=names, limit=limit, offset=offset))

    @assets.command()
    def similar(ctx: typer.Context, catalog_id: str, limit: int = 12):
        run(ctx, lambda s: s.similar(catalog_id, limit))

    @assets.command()
    def prepare(
        ctx: typer.Context,
        catalog_id: str,
        asset_id: str,
        requirement: str = "{}",
        kind: str | None = None,
    ):
        """Propose a timeline operation. No permission or editorial approval implied."""
        run(
            ctx,
            lambda s: dict(
                op="asset",
                asset=s.prepare(
                    catalog_id, asset_id, typed(Requirement, requirement), kind=kind
                ).model_dump(mode="json"),
            ),
        )

    @assets.command()
    def relink(ctx: typer.Context, asset_id: str, selected: str | None = None):
        """Inspect the selected project head. --selected proposes a batch without applying."""

        def propose(s):
            _, client, project = ctx.meta["asset_context"]
            if not project:
                raise AssetError(
                    "SCOPE_INVALID", "Use project or combined with --client and --project"
                )
            return s.relink(
                Store(s.paths.root, client, project, config=s.config), asset_id, selected
            )

        run(ctx, propose)
