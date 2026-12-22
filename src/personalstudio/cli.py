"""Thin local operational CLI; no generic shell command or creative renderer."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from personalstudio import __version__
from personalstudio.core.config import LoadedConfig, load_config, parse_cli_overrides
from personalstudio.core.errors import StorageError, StudioError
from personalstudio.core.logging import configure_logging
from personalstudio.core.paths import WorkspacePaths
from personalstudio.storage.database import Database
from personalstudio.storage.jobs import JobStore
from personalstudio.system.capabilities import diagnose_capabilities
from personalstudio.system.hardware import collect_hardware
from personalstudio.system.resources import ResourceMonitor

app = typer.Typer(
    name="studio",
    help="PersonalStudio local organization, acquisition and media infrastructure.",
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    add_completion=False,
)
config_app = typer.Typer(
    help="Validate and inspect the effective workspace configuration.", no_args_is_help=True
)
app.add_typer(config_app, name="config")


@dataclass(frozen=True)
class CLIOptions:
    workspace: Path
    config_file: Path | None
    overrides: tuple[str, ...]


def _version(value: bool):
    if value:
        typer.echo(f"studio {__version__}")
        raise typer.Exit(0)


@app.callback()
def entry(
    ctx: typer.Context,
    workspace: Annotated[
        Path,
        typer.Option("--workspace", help="Explicit workspace root; defaults to current directory."),
    ] = Path("."),
    config_file: Annotated[
        Path | None, typer.Option("--config", help="Workspace-local configuration JSON.")
    ] = None,
    overrides: Annotated[
        list[str] | None,
        typer.Option("--set", help="Override dotted.field=JSON-value; repeat as needed."),
    ] = None,
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version, is_eager=True, help="Show package version."),
    ] = False,
):
    ctx.obj = CLIOptions(workspace.absolute(), config_file, tuple(overrides or ()))


def _load(
    ctx: typer.Context, config_file: Path | None = None
) -> tuple[LoadedConfig, WorkspacePaths]:
    options: CLIOptions = ctx.obj
    loaded = load_config(
        options.workspace,
        config_file=config_file if config_file is not None else options.config_file,
        overrides=parse_cli_overrides(list(options.overrides)),
    )
    return loaded, WorkspacePaths(
        loaded.workspace, external_read_roots=loaded.config.external_read_roots
    )


def _execute(operation: Callable[[], dict], *, json_output: bool, title: str):
    try:
        payload = operation()
    except StudioError as exc:
        if json_output:
            typer.echo(
                json.dumps(
                    {"ok": False, "error": exc.to_dict()}, ensure_ascii=False, sort_keys=True
                ),
                err=True,
            )
        else:
            Console(stderr=True).print(
                f"[red]{exc.code}[/red]: {exc.message}\n{exc.next_step}", markup=True
            )
        raise typer.Exit(exc.exit_code) from None
    except OSError as exc:
        error = StorageError(
            "An operating-system operation failed", operation=title, details={"errno": exc.errno}
        )
        typer.echo(json.dumps({"ok": False, "error": error.to_dict()}, sort_keys=True), err=True)
        raise typer.Exit(error.exit_code) from None
    if json_output:
        typer.echo(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        )
    else:
        console = Console()
        console.print(title, style="bold")
        if title == "PersonalStudio doctor":
            hardware = payload["hardware"]
            console.print(
                f"Workspace: {payload['workspace']}\nPython: {payload['python']}\nPersonalStudio {payload['production']['version']}"
            )
            table = Table("Evidence", "Result")
            prod = payload["production"]
            for key in (
                "database",
                "graphics",
                "caption_font",
                "speech",
                "color_and_music",
                "voice",
                "warnings",
            ):
                table.add_row(key, str(prod[key]))
            for key in ("ffmpeg", "ffprobe", "node", "browser"):
                tool = payload["capabilities"]["tools"][key]
                table.add_row(key, tool.get("version") or tool["status"])
            table.add_row("Admission", str(prod["resources"]["status"]))
            table.add_row("CPU", str(hardware.get("cpu", {}))[:120])
            table.add_row("Memory", str(hardware.get("memory", {})))
            table.add_row("Disk", str(hardware.get("workspace_disk", {})))
            table.add_row(
                "Tool capabilities",
                "See studio doctor --json for detected/verified/historical distinctions",
            )
            console.print(table)
        else:
            console.print_json(json.dumps(payload, ensure_ascii=False, sort_keys=True))


@app.command()
def doctor(
    ctx: typer.Context,
    json_output: Annotated[
        bool, typer.Option("--json", help="Emit only machine-readable JSON to stdout.")
    ] = False,
):
    """Inspect current hardware/tools and dated capability evidence, without rendering."""

    def collect():
        import platform

        loaded, paths = _load(ctx)
        from personalstudio.system.health import health

        hardware = collect_hardware(paths.root)
        capabilities = diagnose_capabilities(paths.root, hardware=hardware)
        return {
            "schema_version": 1,
            "workspace": str(paths.root),
            "python": platform.python_version(),
            "hardware": hardware,
            "capabilities": capabilities,
            "resource_budgets": loaded.config.resources.model_dump(mode="json"),
            "resource_snapshot": ResourceMonitor(loaded.config.resources, paths.root)
            .snapshot()
            .to_dict(),
            "production": health(paths, loaded.config.resources),
            "scope": "Tool detection and file integrity. Render and inspect a representative excerpt before committing to delivery.",
        }

    _execute(collect, json_output=json_output, title="PersonalStudio doctor")


@config_app.command("show")
def config_show(ctx: typer.Context, json_output: Annotated[bool, typer.Option("--json")] = False):
    """Display validated configuration and per-field source precedence."""
    _execute(
        lambda: _load(ctx)[0].to_dict(), json_output=json_output, title="Effective configuration"
    )


@config_app.command("validate")
def config_validate(
    ctx: typer.Context,
    path: Annotated[
        Path | None, typer.Argument(help="Optional workspace-local configuration file.")
    ] = None,
    json_output: Annotated[bool, typer.Option("--json")] = False,
):
    """Validate effective configuration; invalid settings are never silently clamped."""

    def validate():
        loaded, _ = _load(ctx, path)
        return {
            "schema_version": 1,
            "valid": True,
            "dimensions": list(loaded.config.render.dimensions()),
            **loaded.to_dict(),
        }

    _execute(validate, json_output=json_output, title="Configuration validation")


@app.command()
def status(ctx: typer.Context, json_output: Annotated[bool, typer.Option("--json")] = False):
    """Initialize/reopen local operational state and report job/resource health."""

    def collect():
        loaded, paths = _load(ctx)
        database = Database(paths)
        schema = database.initialize()
        jobs = JobStore(database, max_heavy_jobs=loaded.config.resources.max_heavy_jobs)
        with database.connect() as connection:
            active_heavy = connection.execute(
                "SELECT count(*) FROM jobs WHERE heavy=1 AND state='RUNNING'"
            ).fetchone()[0]
            journal = connection.execute("PRAGMA journal_mode").fetchone()[0]
            integrity = connection.execute("PRAGMA quick_check").fetchone()[0]
        logger = configure_logging(paths)
        logger.info(
            "status_checked",
            extra={"operation_id": "status", "details": {"schema_version": schema}},
        )
        monitor = ResourceMonitor(loaded.config.resources, paths.root)
        return {
            "schema_version": 1,
            "workspace_healthy": integrity == "ok",
            "database": {
                "path": ".state/operational.sqlite3",
                "schema_version": schema,
                "journal_mode": journal,
                "quick_check": integrity,
            },
            "jobs": {
                "counts": jobs.counts(),
                "active_heavy": active_heavy,
                "maximum_heavy": loaded.config.resources.max_heavy_jobs,
                "recovery": "explicit; opening status never interrupts running jobs",
            },
            "resources": monitor.admit(active_heavy_jobs=active_heavy).to_dict(),
            "creative_engines": "NOT_IMPLEMENTED",
        }

    _execute(collect, json_output=json_output, title="PersonalStudio status")


from personalstudio.acquisition.cli import register  # noqa: E402

register(app, _load, _execute)

from personalstudio.intelligence.cli import register as register_intelligence  # noqa: E402

register_intelligence(app, _load, _execute)


from personalstudio.timeline.cli import register as register_timeline  # noqa: E402

register_timeline(app, _load, _execute)


from personalstudio.assets.cli import register as register_assets  # noqa: E402

register_assets(app, _load, _execute)


from personalstudio.creation.cli import register as register_creation  # noqa: E402

register_creation(app, _load, _execute)


from personalstudio.rendering.cli import register as register_render  # noqa: E402

register_render(app, _load, _execute)

from personalstudio.typography.cli import register as register_type  # noqa: E402

register_type(app, _load, _execute)


from personalstudio.masking.cli import register as register_mask  # noqa: E402

register_mask(app, _load, _execute)


from personalstudio.editorial.cli import register as register_edit  # noqa: E402

register_edit(app, _load, _execute)


def main():
    app()


from personalstudio.voice.cli import register as register_voice  # noqa: E402

register_voice(app, _load, _execute)

from personalstudio.mixing.cli import register_cli as register_mix  # noqa: E402

register_mix(app, _load, _execute)

from personalstudio.color.cli import register as register_color  # noqa: E402

register_color(app, _load, _execute)

from personalstudio.director.cli import register as register_director  # noqa: E402

register_director(app, _load, _execute)
