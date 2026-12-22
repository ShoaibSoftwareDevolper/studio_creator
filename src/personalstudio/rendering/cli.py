"""Scene previews only. Never accept destination paths or user-supplied browser code."""

import typer
from pydantic import ValidationError

from .compiler import RenderError
from .service import Renderer


def register(app, load, execute):
    group = typer.Typer(no_args_is_help=True)
    app.add_typer(group, name="render")

    @group.callback()
    def context(ctx: typer.Context, client: str | None = None, project: str | None = None):
        ctx.meta["render"] = (client, project)

    def run(ctx, fn):
        def process():
            client, project = ctx.meta["render"]
            if not client or not project:
                raise RenderError("CONTEXT", "Supply client and project before the subcommand")
            cfg, paths = load(ctx)
            try:
                return fn(Renderer(paths.root, client, project, cfg.config))
            except (ValidationError, ValueError, KeyError, TypeError, OSError, ImportError):
                raise RenderError("INVALID", "Invalid request or corrupt local evidence") from None

        execute(process, json_output=True, title="Graphics previews")

    @group.command()
    def capabilities():
        import shutil
        from importlib.metadata import PackageNotFoundError, version

        from .compiler import GRAPHICS

        def info():
            try:
                skia = version("skia-python")
            except PackageNotFoundError:
                skia = None
            return dict(
                browser_worker_built=(GRAPHICS / "dist/worker.js").is_file(),
                chrome=bool(shutil.which("google-chrome")),
                ffmpeg=bool(shutil.which("ffmpeg")),
                skia=skia,
                IMPLEMENTED_AND_VERIFIED=[
                    "PNG",
                    "solid",
                    "ellipse",
                    "group",
                    "nested",
                    "affine",
                    "opacity",
                    "visibility",
                    "hold",
                    "linear",
                    "monotone cubic",
                    "v2 cubic / Hermite",
                    "analytic spring and redirection",
                    "position path",
                    "rectangular clip",
                    "root parallax on Archive",
                    "banded encoded ASCII and static matte on qualified fixtures",
                    "linear Skia shutter on qualified 1/4/8 sample plates",
                ],
                browser_or_banded_encoded_skia=["static TTF ASCII", "static alpha mask"],
                skia_only=[
                    "finish v1 on single-sample planes and isolated groups",
                    "authored alpha, luminance and geometric masks on finish v1",
                    "bounded shadow, bloom, defocus, lighting, texture and reveals",
                    "typeset v1 with hash-bound static TTF and explicit fallback",
                    "linear light",
                    "linear temporal 1/4/8 samples",
                    "explicit CFR primary underlay up to 32 frames",
                ],
                IMPLEMENTED_BUT_UNVERIFIED=[
                    "arbitrary local TTF faces",
                    "non-fixture matte quality",
                ],
                profiles={"draft": 360, "review": 720, "final": 1080},
                rates=["24", "25", "30", "24000/1001", "30000/1001"],
                OPTIONAL=["Skia CPU", "PNG sequence"],
                UNSUPPORTED=[
                    "browser linear-required",
                    "temporal video",
                    "temporal browser",
                    "nested camera",
                    "legacy spring",
                    "VFR browser playback",
                    "unbound fonts",
                    "arbitrary filters and shader programs",
                    "finish with shutter or browser",
                    "HDR",
                    "4K",
                    "live gradient (use a prepared PNG)",
                    "fractional renderMedia",
                ],
                FUTURE_MILESTONE=["3D camera", "AI masks", "delivery"],
            )

        execute(info, json_output=True, title="Capabilities")

    @group.command()
    def plan(
        ctx: typer.Context,
        revision: str,
        scene: str,
        start: int,
        end: int,
        profile: str = "review",
        backend: str = "remotion",
        banded: bool = False,
        mode: str = "movie",
        video: str | None = None,
    ):
        run(
            ctx,
            lambda r: r.render(
                revision,
                scene,
                start,
                end,
                profile=profile,
                backend=backend,
                banded=banded,
                mode=mode,
                video=video,
                plan_only=True,
            ),
        )

    @group.command()
    def still(
        ctx: typer.Context,
        revision: str,
        scene: str,
        frame: int,
        profile: str = "review",
        backend: str = "remotion",
        banded: bool = False,
        reuse: bool = False,
    ):
        run(
            ctx,
            lambda r: r.render(
                revision,
                scene,
                frame,
                frame + 1,
                profile=profile,
                backend=backend,
                banded=banded,
                mode="still",
                reuse=reuse,
            ),
        )

    @group.command()
    def scene(
        ctx: typer.Context,
        revision: str,
        scene: str,
        start: int,
        end: int,
        profile: str = "review",
        backend: str = "remotion",
        banded: bool = False,
        overlay: bool = False,
        video: str | None = None,
        reuse: bool = False,
    ):
        run(
            ctx,
            lambda r: r.render(
                revision,
                scene,
                start,
                end,
                profile=profile,
                backend=backend,
                banded=banded,
                video=video,
                reuse=reuse,
                mode="overlay" if overlay else "movie",
            ),
        )

    @group.command()
    def status(ctx: typer.Context, job: str | None = None):
        run(ctx, lambda r: r.status(job))

    @group.command()
    def inspect(ctx: typer.Context, job: str):
        run(ctx, lambda r: r.inspect(job))

    @group.command()
    def cancel(ctx: typer.Context, job: str):
        run(ctx, lambda r: r.status(job, cancel=True))

    @group.command()
    def sample(ctx: typer.Context, revision: str, scene: str, node: str, prop: str, seconds: str):
        """Sample a node-local rational time in seconds (e.g. 1001/24000)."""
        from fractions import Fraction

        from .compiler import check
        from .diagnostics import inspect_track

        def action(r):
            check(
                len(seconds) <= 64
                and all(c in "0123456789/" for c in seconds)
                and not seconds.endswith("/0"),
                "Expected a rational number",
            )
            try:
                t = Fraction(seconds)
            except (ValueError, ZeroDivisionError):
                raise RenderError("TIME", "Invalid rational seconds") from None
            return inspect_track(r.store.get(revision), scene, node, prop, seconds=t)

        run(ctx, action)

    @group.command()
    def diagnostics(
        ctx: typer.Context, revision: str, scene: str, node: str, prop: str, start: int, end: int
    ):
        """Measure one node-local property over a half-open frame range."""
        from .diagnostics import inspect_track

        run(
            ctx,
            lambda r: inspect_track(r.store.get(revision), scene, node, prop, start=start, end=end),
        )
