"""Operational commands return JSON; caller retains explicit project context."""

import json
from pathlib import Path

import typer
from pydantic import ValidationError

from .models import AcquisitionError, Limits
from .service import Acquisition


def register(app, load, execute):
    client = typer.Typer(no_args_is_help=True)
    project = typer.Typer(no_args_is_help=True)
    media = typer.Typer(no_args_is_help=True)
    audio = typer.Typer(no_args_is_help=True)
    acq = typer.Typer(no_args_is_help=True)
    for name, group in [
        ("client", client),
        ("project", project),
        ("media", media),
        ("audio", audio),
        ("acquisition", acq),
    ]:
        app.add_typer(group, name=name)

    def service(ctx, roots=(), max_bytes=100_000_000):
        config, paths = load(ctx)
        return Acquisition(
            paths.root,
            external_roots=roots,
            config=config.config,
            limits=Limits(max_bytes=max_bytes),
        )

    def run(fn):
        def validated():
            try:
                return fn()
            except (ValidationError, ValueError, TypeError):
                raise AcquisitionError(
                    "METADATA_INVALID",
                    "Invalid typed input; inspect command help and permitted field values",
                ) from None

        execute(validated, json_output=True, title="Acquisition")

    @client.command("create")
    def client_create(ctx: typer.Context, name: str):
        run(lambda: service(ctx).org.create("client", name).model_dump(mode="json"))

    @client.command("list")
    def client_list(ctx: typer.Context):
        run(
            lambda: {
                "clients": [p.model_dump(mode="json") for p in service(ctx).org.list("client")]
            }
        )

    @client.command("show")
    def client_show(ctx: typer.Context, query: str):
        run(lambda: service(ctx).org.resolve("client", query).model_dump(mode="json"))

    @client.command("update")
    def client_update(ctx: typer.Context, query: str, fields: str):
        def action():
            try:
                changes = json.loads(fields)
            except ValueError:
                raise AcquisitionError("METADATA_INVALID", "Provide a JSON object") from None
            return service(ctx).org.update("client", query, changes).model_dump(mode="json")

        run(action)

    @project.command("create")
    def project_create(ctx: typer.Context, name: str, client: str = typer.Option(...)):
        run(lambda: service(ctx).org.create("project", name, client).model_dump(mode="json"))

    @project.command("list")
    def project_list(ctx: typer.Context, client: str = typer.Option(...)):
        run(
            lambda: {
                "projects": [
                    p.model_dump(mode="json") for p in service(ctx).org.list("project", client)
                ]
            }
        )

    @project.command("show")
    def project_show(ctx: typer.Context, query: str, client: str = typer.Option(...)):
        run(lambda: service(ctx).org.validate(client, query))

    @project.command("update")
    def project_update(
        ctx: typer.Context, query: str, fields: str, client: str = typer.Option(...)
    ):
        def action():
            try:
                changes = json.loads(fields)
            except ValueError:
                raise AcquisitionError("METADATA_INVALID", "Provide a JSON object") from None
            return (
                service(ctx).org.update("project", query, changes, client).model_dump(mode="json")
            )

        run(action)

    @project.command("media")
    def project_media(ctx: typer.Context, query: str, client: str = typer.Option(...)):
        run(lambda: {"media": service(ctx).media(client, query)})

    @media.command("import")
    def media_import(
        ctx: typer.Context,
        source: list[Path],
        client: str | None = None,
        project: str | None = None,
        role: str = "Raw",
        library: str | None = None,
        read_root: Path | None = None,
        max_bytes: int = 100_000_000,
    ):
        def action():
            s = service(ctx, (read_root,) if read_root else (), max_bytes)
            batch = []
            for item in source:
                location = s.paths.read_path(item)
                if location.is_dir():
                    for child in location.iterdir():
                        if (
                            len(batch) >= s.limits.files
                            or child.is_symlink()
                            or not child.is_file()
                            or child.name.startswith(".")
                        ):
                            raise AcquisitionError(
                                "DOWNLOAD_DESTINATION_INVALID",
                                "Select a flat folder of visible regular media files",
                            )
                        batch.append(child)
                else:
                    batch.append(location)
            if not batch or len(batch) > s.limits.files:
                raise AcquisitionError("DOWNLOAD_SIZE_LIMIT", "Too many selected files")
            if (
                sum(p.stat().st_size for p in [s.paths.read_path(x) for x in batch])
                > s.limits.total_bytes
            ):
                raise AcquisitionError("DOWNLOAD_SIZE_LIMIT", "Batch byte limit exceeded")
            return {
                "results": [
                    s.acquire(str(p), client=client, project=project, role=role, library=library)
                    for p in sorted(batch)
                ]
            }

        run(action)

    @media.command("download")
    def media_download(
        ctx: typer.Context,
        url: str,
        client: str | None = None,
        project: str | None = None,
        role: str = "Raw",
        library: str | None = None,
        adapter: str = "http",
        quality: str = "720",
        max_bytes: int = 100_000_000,
        format: str | None = None,
    ):
        run(
            lambda: service(ctx, max_bytes=max_bytes).acquire(
                url,
                adapter=adapter,
                client=client,
                project=project,
                role=role,
                library=library,
                quality=quality,
                output_format=format,
            )
        )

    @media.command("inspect")
    def inspect(ctx: typer.Context, source: Path, read_root: Path | None = None):
        run(
            lambda: (
                service(ctx, (read_root,) if read_root else ())
                .inspect(source)
                .model_dump(mode="json")
            )
        )

    @audio.command("extract")
    @audio.command("convert")
    def convert(
        ctx: typer.Context,
        source: Path,
        format: str = "mp3",
        library: str = "Music/Downloaded",
        read_root: Path | None = None,
        mono: bool = False,
    ):
        run(
            lambda: service(ctx, (read_root,) if read_root else ()).acquire(
                str(source), library=library, output_format=format, mono=mono
            )
        )

    @acq.command("capabilities")
    def capabilities():
        run(Acquisition.capabilities)

    @acq.command("status")
    def status(ctx: typer.Context):
        run(
            lambda: {
                "jobs": [j.as_dict() for j in service(ctx).jobs.list() if j.kind == "acquisition"]
            }
        )

    @acq.command("cancel")
    def cancel(ctx: typer.Context, job_id: str):
        run(lambda: service(ctx).jobs.request_cancel(job_id).as_dict())

    @acq.command("recover")
    def recover(ctx: typer.Context):
        run(lambda: {"results": service(ctx).recover()})

    @acq.command("init-assets")
    def assets(ctx: typer.Context):
        run(lambda: {"paths": service(ctx).org.assets()})
