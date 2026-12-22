"""Bounded JSON commands. Group options identify a single project project."""

from pathlib import Path

import typer
from pydantic import ValidationError

from personalstudio.core.serialization import canonical_json_bytes, loads_json
from personalstudio.scene.geometry import world

from .models import TimelineError, require
from .projections import diff
from .revisions import Batch, Plan, Store, parse


def register(app, load, execute):
    timeline = typer.Typer(
        no_args_is_help=True, help="Create, validate and edit immutable project revisions."
    )
    scene = typer.Typer(
        no_args_is_help=True, help="Inspect validated scene data and static transforms."
    )
    app.add_typer(timeline, name="timeline")
    app.add_typer(scene, name="scene")

    @timeline.callback()
    @scene.callback()
    def select(
        ctx: typer.Context, client: str = typer.Option(...), project: str = typer.Option(...)
    ):
        ctx.meta["project"] = (client, project)

    def run(ctx, fn):
        def action():
            loaded, paths = load(ctx)
            try:
                store = Store(paths.root, *ctx.meta["project"], config=loaded.config)
                return loads_json(canonical_json_bytes(fn(store)))
            except (ValidationError, ValueError, TypeError) as e:
                raise TimelineError(
                    "TIMELINE_VALIDATION_FAILED", "Invalid timeline operation or parameter"
                ) from e

        execute(action, json_output=True, title="Timeline")

    @timeline.command("create")
    def create(ctx: typer.Context, plan: Path):
        """Create a validated draft from a workspace plan JSON file."""
        run(ctx, lambda s: s.create(parse(Plan, s.read(plan))).manifest)

    @timeline.command("apply")
    def edit(ctx: typer.Context, batch: Path):
        """Apply an atomic batch containing the expected head hash."""
        run(ctx, lambda s: s.apply(parse(Batch, s.read(batch))))

    @timeline.command("show")
    def show(ctx: typer.Context, revision: str | None = None):
        """Read a reachable snapshot and verify its original sources."""
        run(ctx, lambda s: s.get(revision))

    @timeline.command("validate")
    @scene.command("validate")
    def validate(ctx: typer.Context, revision: str | None = None):
        """Recheck the snapshot, dependencies and source identities."""
        run(ctx, lambda s: dict(status="VALIDATED", manifest=s.get(revision).manifest))

    @timeline.command("history")
    def history(ctx: typer.Context):
        """List reachable revisions and separate approval records."""
        run(ctx, lambda s: s.history())

    @timeline.command("recover")
    def recover(ctx: typer.Context):
        """Complete a durable head update after an interruption."""
        run(ctx, lambda s: dict(head=s.recover()))

    @timeline.command("diff")
    def compare(ctx: typer.Context, before: str, after: str):
        """Compare two committed revisions and affected profiles."""
        run(ctx, lambda s: diff(s.get(before).timeline, s.get(after).timeline))

    @timeline.command("approve")
    def approve(
        ctx: typer.Context,
        revision: str,
        intent: str = typer.Option(...),
        declared_by: str = typer.Option(...),
    ):
        """Record explicit owner_approved or synthetic_fixture intent on the current head."""
        run(ctx, lambda s: s.approve(revision, intent=intent, declared_by=declared_by))

    @timeline.command("project-profile")
    def export(ctx: typer.Context, revision: str, profile: str):
        """Return a voice, simple or final metadata projection. Never render."""
        run(ctx, lambda s: s.projection(revision, profile))

    @timeline.command("map-frame")
    def mapping(ctx: typer.Context, clip: str, frame: int, revision: str | None = None):
        """Map a master frame to an original source presentation or sample boundary."""
        run(ctx, lambda s: s.mapping(clip, frame, revision))

    @scene.command("inspect")
    def inspect(ctx: typer.Context, scene_id: str, revision: str | None = None):
        """Show composition-local nodes and static world matrices."""

        def action(s):
            graph = s.get(revision).timeline.graph
            item = next((x for x in graph.scenes if x.id == scene_id), None)
            require(item, "SCENE_REFERENCE_INVALID", scene_id)
            return dict(scene=item, static_world={n.id: world(item, n.id) for n in item.nodes})

        run(ctx, action)

    @scene.command("at")
    def at(ctx: typer.Context, clip: str, frame: int, revision: str | None = None):
        """Inspect active local times and static transforms without evaluating a renderer."""
        from .sources import scene_frame

        run(ctx, lambda s: dict(instances=scene_frame(s.get(revision).timeline, clip, frame)))
