"""Bounded stdin. No arbitrary file loading, HTML or project writes."""

import sys

import typer

from personalstudio.core.serialization import loads_json
from personalstudio.intelligence.models import Transcript
from personalstudio.rendering.service import Renderer

from . import subtitles
from .captions import Document, from_transcript, remap
from .errors import TypeFailure, require
from .service import inspect


def register(app, load, execute):
    group = typer.Typer(no_args_is_help=True)
    app.add_typer(group, name="typography")

    def data():
        raw = sys.stdin.buffer.read(1048577)
        require(0 < len(raw) <= 1048576, "CAPTION_FORMAT_INVALID")
        return raw

    def doc():
        raw = data()
        loads_json(raw)
        return Document.model_validate_json(raw)

    def run(fn):
        def call():
            try:
                return {"untrusted_data": True, **fn()}
            except (ValueError, KeyError, TypeError, RecursionError):
                raise TypeFailure("CAPTION_FORMAT_INVALID") from None

        execute(call, json_output=True, title="Local type")

    @group.command()
    def capabilities():
        def versions():
            from importlib.metadata import version

            import uharfbuzz as hb

            from .unicode import api

            api()
            return dict(
                icu=74,
                harfbuzz=hb.version_string(),
                uharfbuzz=version("uharfbuzz"),
                skia=version("skia-python"),
                scripts=["Latn", "Arab", "Deva"],
                faces="static TTF",
                subtitles=["plain SRT", "plain WebVTT", "analysis JSON"],
            )

        run(versions)

    @group.command()
    def layout(
        ctx: typer.Context,
        client: str,
        project: str,
        revision: str,
        node: str,
        group_words: bool = False,
    ):
        """Measure a revision node. Optionally group a word document from stdin against that box."""

        def call():
            cfg, paths = load(ctx)
            return inspect(
                Renderer(paths.root, client, project, cfg.config),
                revision,
                node,
                doc() if group_words else None,
            )

        run(call)

    @group.command()
    def captions(fmt: str, language: str = "und", media_id: str = "unbound", stream: int = 0):
        """Read SRT, VTT, analysis or canonical JSON from stdin."""

        def call():
            if fmt == "json":
                result = doc()
            elif fmt == "m05":
                raw = data()
                loads_json(raw)
                result = from_transcript(Transcript.model_validate_json(raw))
            else:
                result = subtitles.read(
                    data(), fmt, language=language, media_id=media_id, stream=stream
                )
            return dict(document=result.model_dump(mode="json"))

        run(call)

    @group.command()
    def export(fmt: str):
        """Convert canonical stdin to plain subtitle text inside JSON."""
        run(lambda: dict(text=subtitles.export(doc(), fmt)))

    @group.command()
    def map_captions(ctx: typer.Context, client: str, project: str, revision: str, source: str):
        """Map source-relative stdin against an approved spine."""

        def call():
            cfg, paths = load(ctx)
            r = Renderer(paths.root, client, project, cfg.config)
            r.store.projection(revision, "final")
            return dict(
                document=remap(doc(), r.store.get(revision).timeline, source, revision).model_dump(
                    mode="json"
                )
            )

        run(call)
