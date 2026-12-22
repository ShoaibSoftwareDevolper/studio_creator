"""Local render authority. Only job-owned outputs are published."""

import os
import sys
import time
import zipfile
from fractions import Fraction
from pathlib import Path

from personalstudio.acquisition.organization import locked
from personalstudio.assets.service import Library
from personalstudio.contracts.renderer import (
    RendererRequest,
    RendererResources,
    RendererResult,
    RenderValidation,
    validate_result_for_request,
)
from personalstudio.core.hashing import cache_key, content_hash, hash_file
from personalstudio.core.serialization import canonical_json_bytes as encode
from personalstudio.core.timebase import NonNegativeRational
from personalstudio.intelligence.models import Recipe
from personalstudio.intelligence.source import pinned
from personalstudio.media.contracts import ArtifactRef, ColorMetadata
from personalstudio.timeline.revisions import Store
from personalstudio.timeline.sources import verify_sources

from .compiler import GRAPHICS, check, compile_scene
from .jobs import JobReads

NODE = ["node", str(GRAPHICS / "dist/worker.js")]
MIB = 1024**2


def code_id(backend):
    import json
    import platform
    import shutil
    from importlib.metadata import version

    check(
        shutil.which("ffmpeg")
        and shutil.which("ffprobe")
        and (
            backend == "skia"
            or shutil.which("node")
            and Path("/opt/google/chrome/chrome").is_file()
        ),
        "Required local tools missing",
        "DEPENDENCY",
    )
    runtime = dict(
        python=platform.python_version(),
        typography={
            x.name: hash_file(x) for x in (Path(__file__).parents[1] / "typography").glob("*.py")
        },
        harfbuzz=version("uharfbuzz") if backend == "skia" else None,
        fonttools=version("fonttools") if backend == "skia" else None,
        modules={x.name: hash_file(x) for x in Path(__file__).parent.glob("*.py")},
        tools={
            name: hash_file(shutil.which(name))
            for name in (
                ["ffmpeg", "ffprobe", "node"] if backend == "remotion" else ["ffmpeg", "ffprobe"]
            )
        },
        evaluator={
            x.name: hash_file(x) for x in (Path(__file__).parents[1] / "scene").glob("*.py")
        },
        raster=hash_file(Path(__file__).parents[1] / "creation/raster.py"),
        pillow=version("pillow"),
    )
    if backend == "skia":
        runtime["masking"] = {
            n.name: hash_file(n)
            for n in (Path(__file__).parents[1] / "masking").glob("*.py")
            if n.name != "cli.py"
        }
        runtime["icu74"] = {
            name: hash_file(path.resolve())
            for name in ("icuuc", "icudata")
            if (path := Path(f"/usr/lib/x86_64-linux-gnu/lib{name}.so.74")).is_file()
        }
        return content_hash(
            dict(runtime=runtime, skia=version("skia-python"), numpy=version("numpy"))
        )
    runtime["chrome"] = hash_file(Path("/opt/google/chrome/chrome"))
    files = [
        GRAPHICS / f
        for f in (
            "stamp.mjs",
            "package-lock.json",
            "package.json",
            "tsconfig.json",
            "../schemas/render-display.schema.json",
        )
    ]
    files += sorted((GRAPHICS / "src").rglob("*.ts*")) + sorted((GRAPHICS / "dist").glob("*.js"))
    actual = {str(f.relative_to(GRAPHICS)): hash_file(f) for f in files}
    stamp = GRAPHICS / "dist/build.json"
    check(
        stamp.is_file()
        and (GRAPHICS / "dist/worker.js").is_file()
        and actual == json.loads(stamp.read_bytes()),
        "Run npm --prefix graphics run build",
        "STALE_BUILD",
    )
    return content_hash(dict(runtime=runtime, build=actual))


def bundle(lib, stage, key):
    identity = dict(kind="motion-bundle-v1", code=key)
    entry = lib.cache.get(cache_key(identity))
    base = stage.path / "bundle"
    if entry:
        with (
            pinned(lib.paths, entry.path, entry.sha256, max_bytes=64 * MIB) as (fd, _),
            os.fdopen(os.dup(fd), "rb") as stream,
            zipfile.ZipFile(stream) as archive,
        ):
            check(sum(i.file_size for i in archive.infolist()) <= 64 * MIB, "Bundle budget")
            for item in archive.infolist():
                check(
                    not Path(item.filename).is_absolute() and ".." not in Path(item.filename).parts,
                    "Unsafe bundle",
                )
                lib.paths.write_bytes(base / item.filename, archive.read(item))
        return True
    stage.run([*NODE, "bundle"], label="bundle")
    archive = stage.path / "bundle.zip"
    with zipfile.ZipFile(archive, "x") as z:
        for file in sorted(base.rglob("*")):
            if file.is_file():
                z.write(file, str(file.relative_to(base)))
    lib.cache.put(archive, identity)
    return False


def encode_movie(stage, p):
    rate = f"{p.fps.num}/{p.fps.den}"
    graph = "format=gbrp,zscale=matrixin=gbr:rangein=full:primariesin=709:transferin=iec61966-2-1:transfer=709:matrix=709:primaries=709:range=limited,format=yuv420p"
    stage.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-n",
            "-threads",
            "2",
            "-filter_threads",
            "2",
            "-framerate",
            rate,
            "-start_number",
            "0",
            "-i",
            "frames/%d.png",
            "-vf",
            graph,
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-crf",
            str({"draft": 22, "review": 18, "final": 16}[p.profile]),
            "-preset",
            "veryfast",
            "-color_primaries",
            "bt709",
            "-colorspace",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
            "-movflags",
            "+faststart",
            "movie.mp4",
        ],
        label="encode",
    )
    return stage.path / "movie.mp4"


def probe(stage, p):
    import json

    output = stage.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-show_frames",
            "-show_entries",
            "frame=pts",
            "-of",
            "json",
            "movie.mp4",
        ],
        label="probe",
    )
    result = json.loads(output.stdout)
    check(
        "mp4" in result["format"]["format_name"] and len(result["streams"]) == 1,
        "Unexpected streams",
        "VALIDATION",
    )
    s = result["streams"][0]
    expected = dict(
        width=p.resolution.width,
        height=p.resolution.height,
        codec_name="h264",
        pix_fmt="yuv420p",
        color_space="bt709",
        color_range="tv",
        color_transfer="bt709",
        color_primaries="bt709",
        codec_type="video",
    )
    check(all(s.get(k) == v for k, v in expected.items()), "Stream format or colors", "VALIDATION")
    tb = Fraction(s["time_base"])
    count = len(p.frames)
    check(
        Fraction(s["avg_frame_rate"]) == p.fps.fraction
        and len(result["frames"]) == count
        and int(s["duration_ts"]) * tb == count / p.fps.fraction
        and all(x["pts"] * tb == i / p.fps.fraction for i, x in enumerate(result["frames"])),
        f"Frame cadence or duration (rate {s.get('avg_frame_rate')}, count {len(result['frames'])}, span {s.get('duration_ts')} × {tb})",
        "VALIDATION",
    )
    stage.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "2",
            "-filter_threads",
            "1",
            "-i",
            "movie.mp4",
            "-vf",
            "scale=160:-2",
            "-f",
            "framemd5",
            "quality.txt",
        ],
        label="decode",
    )
    hashes = [
        line.rsplit(",", 1)[-1].strip()
        for line in (stage.path / "quality.txt").read_text().splitlines()
        if not line.startswith("#")
    ]
    check(len(hashes) == count, "Incomplete decode", "VALIDATION")
    return dict(
        stream=s, pts=[x["pts"] for x in result["frames"]], unique_small_frames=len(set(hashes))
    )


class Renderer(JobReads):
    def __init__(self, root, client, project, config=None):
        self.store = Store(root, client, project, config=config)
        self.lib = Library(root, "combined", client, project, config=config)
        self.base = Path(".state/renders") / self.store.p.id

    def render(
        self,
        revision,
        scene,
        start,
        end,
        *,
        profile="draft",
        backend="remotion",
        mode="movie",
        event=None,
        plan_only=False,
        encoder="controlled",
        graphics="angle",
        video=None,
        reuse=False,
        banded=False,
    ):
        lib = self.lib
        if banded:
            from copy import copy

            from personalstudio.system.processes import ProcessRunner

            # Isolate this job. The tighter limit applies to every subprocess, including FFmpeg.
            lib = copy(lib)
            lib.monitor = copy(lib.monitor)
            limits = lib.monitor.limits
            lib.monitor.limits = limits.model_copy(
                update=dict(process_rss_limit_bytes=min(448 * MIB, limits.process_rss_limit_bytes))
            )
            lib.runner = ProcessRunner(monitor=lib.monitor)
        check(
            isinstance(revision, str) and len(revision) == 64,
            "Select an explicit revision",
            "REQUEST",
        )
        snap = self.store.get(revision)
        verify_sources(self.store.media, self.store.p, snap.timeline, publishing=True)
        started = time.perf_counter()
        p, inputs = compile_scene(snap, scene, start, end, profile, backend, mode, banded=banded)
        evaluation_seconds = time.perf_counter() - started
        check(len(encode(p)) <= 4 * MIB, "Plan size limit")
        check(
            encoder in ("controlled", "native")
            and graphics in ("angle", "default")
            and (
                encoder != "native" or backend == "remotion" and mode == "movie" and p.fps.den == 1
            ),
            "Invalid backend option",
        )
        options = dict(mode=mode, encoder=encoder, graphics=graphics, motion_version=p.version)
        if p.shutter:
            check(video is None, "No temporal video source interpolation")
            options.update(samples=p.shutter.samples, angle=p.shutter.angle, phase=p.shutter.phase)
        source_files = {}
        decoded = {}
        bindings = []
        refs = []
        for a in inputs.values():
            check(a.provenance.startswith("asset."), "Require a prepared catalog snapshot")
            provenance = lib.read_json(Path(".state/asset-bindings") / (a.provenance + ".json"))
            cid = provenance["catalog_id"]
            check(
                lib.prepare(cid, a.id, kind=a.kind) == a,
                "Stale or different asset snapshot",
                "INPUT",
            )
            bindings.append((cid, a))
            rec = lib.get(cid)
            meta = rec.extraction.metadata
            if a.kind == "font":
                check(rec.extraction.format == "TTF" and not meta["axes"], "Only static TTF")
                for layer in p.planes:
                    if not layer.text or layer.text.font_asset != a.id:
                        continue
                    tx = layer.text
                    check(
                        tx.family == meta["family"]
                        and tx.weight == meta["weight"]
                        and (
                            tx.typeset
                            or all(
                                any(lo <= ord(ch) <= hi for lo, hi in meta["cmap"])
                                for ch in tx.content
                            )
                        ),
                        "Wrong family, weight or missing glyph",
                        "FONT",
                    )
            else:
                check(
                    rec.extraction.format == "PNG"
                    and meta["width"] * meta["height"] <= 8847360
                    and meta["orientation"] == 1
                    and not meta["icc"],
                    "Require an oriented sRGB PNG without embedded profile",
                )
                decoded[a.sha256] = meta["width"] * meta["height"]
                if any(layer.matte == a.sha256 + ".png" for layer in p.planes):
                    check(
                        max(meta["width"], meta["height"]) <= 1920,
                        "Matte outside supported dimensions",
                    )
            if a.path in source_files:
                continue
            source_files[a.path] = a
            refs.append(
                ArtifactRef(
                    path=a.path,
                    content_sha256=a.sha256,
                    size_bytes=rec.size,
                    media_type="font/ttf" if a.kind == "font" else "image/png",
                    producer="catalog",
                )
            )
        check(sum(r.size_bytes for r in refs) <= 128 * MIB, "Source budget")
        check(mode != "overlay" or len(p.frames) <= 32, "Overlay range at most 32 frames")
        check(
            sum(decoded.values()) <= 48000000
            and sum(layer.kind == "group" for layer in p.planes) <= 8,
            "Decoded image or group budget",
        )
        if banded:
            check(
                video is None
                and sum(decoded.values()) <= (2100000 if p.linear else 25000000)
                and max(decoded.values(), default=0) <= 3700000
                and sum(r.size_bytes for r in refs) <= 32 * MIB
                and sum(layer.kind == "group" for layer in p.planes) <= 4,
                "Banded source budget",
            )
            options["band_height"] = 128
        peak = (
            448
            if banded
            else (
                1800 + 192 * (profile == "final")
                if backend == "remotion"
                else 1560
                if p.exposures
                else 1200
            )
        )
        placement_info = None
        if video is not None:
            from .video import placement, prepare_video

            video_ref, placement_info = placement(self.store, snap.timeline, p, video)
            refs.append(video_ref)
        animated = any(plane.sequence for plane in p.planes)
        if animated:
            from personalstudio.masking.binding import prepare as prepare_masks

            check(not video, "Use a sequence RGB plane instead of a separate underlay")
            if banded:
                check(
                    not p.linear
                    and sum(decoded[x.file[:-4]] for x in p.planes if x.sequence) <= 5000000,
                    "Banded sequence budget",
                )
            prepare_masks(lib, p)
        fingerprint = code_id(backend)
        identity = content_hash(
            dict(
                display=p,
                placement=placement_info,
                refs=refs,
                options=options,
                code=fingerprint,
                project=self.store.p.id,
            )
        )
        if plan_only:
            return dict(
                identity=identity,
                placement=placement_info,
                inputs=[x.model_dump(mode="json") for x in refs],
                options=options,
                display=p.model_dump(mode="json"),
            )
        lib.monitor.admit(
            estimated_peak_bytes=peak * MIB,
            estimated_scratch_bytes=1000000000,
        ).require()
        with lib.operation(
            "motion",
            dict(project=self.store.p.id, identity=identity),
            Recipe(timeout=600, scratch_bytes=1000000000),
            event,
        ) as stage:
            try:
                lib.monitor.admit(
                    estimated_peak_bytes=peak * MIB,
                    estimated_scratch_bytes=1000000000,
                ).require()
                directory = self.base / stage.job.id
                dest = (
                    directory
                    / {"movie": "movie.mp4", "still": "still.png", "overlay": "overlay.zip"}[mode]
                )
                color = snap.timeline.settings.color
                if mode != "movie":
                    color = color.model_copy(
                        update=dict(
                            output=ColorMetadata(
                                primaries="bt709",
                                transfer="srgb",
                                matrix="rgb",
                                range="full",
                                pixel_format="rgba",
                                alpha="straight",
                            )
                        )
                    )
                request = RendererRequest(
                    job_id=stage.job.id,
                    scene_id=p.scene,
                    revision_hash=p.revision,
                    input_manifest=tuple(refs),
                    output_destination=str(dest),
                    resolution=p.resolution,
                    frame_rate=p.fps,
                    frame_range=p.span,
                    profile=p.profile,
                    color=color,
                    resources=RendererResources(
                        cpu_threads=4,
                        browser_workers=1,
                        memory_limit_bytes=lib.monitor.limits.process_rss_limit_bytes,
                        timeout_seconds=600,
                        max_output_bytes=64 * MIB,
                    ),
                    backend=backend,
                    backend_options=options,
                )
                root = stage.path
                lib.paths.write_json(root / "request.json", request)
                lib.paths.write_json(root / "display.json", p)
                cache_spec = dict(kind="motion-validated-v1", key=identity)
                cached = (
                    lib.cache.get(cache_key(cache_spec)) if reuse and mode != "overlay" else None
                )
                hit = (
                    bundle(lib, stage, fingerprint)
                    if backend == "remotion" and not cached
                    else False
                )
                public = lib.paths.ensure_directory(root / "bundle/public")
                staged = set()
                for a in source_files.values():
                    with pinned(lib.paths, a.path, a.sha256, max_bytes=32 * MIB) as (fd, _):
                        name = a.sha256 + (".ttf" if a.kind == "font" else ".png")
                        if name not in staged:
                            lib.paths.write_bytes(public / name, os.pread(fd, 32 * MIB, 0))
                            staged.add(name)
                command = (
                    NODE
                    if backend == "remotion"
                    else [
                        sys.executable,
                        "-m",
                        "personalstudio.rendering.raster",
                        *(["--bands"] if banded else []),
                    ]
                )
                if cached:
                    with pinned(lib.paths, cached.path, cached.sha256, max_bytes=64 * MIB) as (
                        fd,
                        _,
                    ):
                        lib.paths.write_bytes(
                            root / ("movie.mp4" if mode == "movie" else "frames/0.png"),
                            os.pread(fd, 64 * MIB, 0),
                        )
                else:
                    if animated:
                        prepare_masks(lib, p, stage)
                    if placement_info:
                        prepare_video(stage, video_ref, placement_info, p)
                    output = stage.run(command, label=backend, check=False)
                    if output.returncode and (root / "type-error.json").is_file():
                        from personalstudio.typography.errors import TypeFailure

                        code, subject = lib.read_json(root / "type-error.json")
                        raise TypeFailure(code.removeprefix("TYPOGRAPHY_"), subject)
                    check(not output.returncode, "Graphics worker failed", "WORKER")
                stage.check()
                if mode == "movie":
                    out = (
                        encode_movie(stage, p)
                        if encoder == "controlled" and not cached
                        else root / "movie.mp4"
                    )
                    quality = probe(stage, p)
                else:
                    stage.run(
                        [sys.executable, "-m", "personalstudio.rendering.alpha"],
                        label="validate PNG",
                    )
                    quality = lib.read_json(root / "quality.json")
                    out = root / "frames/0.png" if mode == "still" else root / "overlay.zip"
                check(self.store.get(revision) == snap, "Project changed", "INPUT")
                with pinned(lib.paths, out, max_bytes=64 * MIB) as (fd, sha):
                    payload = os.pread(fd, 64 * MIB, 0)
                artifact = ArtifactRef(
                    path=str(dest),
                    content_sha256=sha,
                    size_bytes=len(payload),
                    media_type={
                        "movie": "video/mp4",
                        "still": "image/png",
                        "overlay": "application/zip",
                    }[mode],
                    producer=backend,
                    frame_count=len(p.frames),
                    duration=NonNegativeRational.from_fraction(len(p.frames) / p.fps.fraction),
                    color=request.color.output,
                    parent_hashes=tuple(a.content_sha256 for a in refs),
                )
                result = RendererResult(
                    job_id=stage.job.id,
                    scene_id=p.scene,
                    revision_hash=p.revision,
                    status="succeeded",
                    artifacts=(artifact,),
                    actual_frame_count=len(p.frames),
                    actual_resolution=p.resolution,
                    elapsed=NonNegativeRational.from_fraction(
                        Fraction(round((time.monotonic() - stage.started) * 1000), 1000)
                    ),
                    validation=RenderValidation(
                        status="passed",
                        checks=("format", "cadence", "full decode")
                        if mode == "movie"
                        else ("PNG", "bounds", "alpha"),
                        color_metadata_matches=True if mode == "movie" else None,
                    ),
                )
                validate_result_for_request(request, result)
                stage.check()
                record = dict(
                    typography=lib.read_json(root / "typeset.json")
                    if (root / "typeset.json").exists()
                    else None,
                    placement=placement_info,
                    cache_hit=bool(cached),
                    identity=identity,
                    code=fingerprint,
                    request=request,
                    result=result,
                    quality=quality,
                    evaluation_seconds=evaluation_seconds,
                    workers=stage.telemetry,
                    scratch=stage.peak_scratch_bytes,
                    bundle_hit=hit,
                    browser=lib.read_json(root / "browser.json")
                    if backend == "remotion" and not cached
                    else None,
                    available=lib.monitor.snapshot().to_dict(),
                )
                check(code_id(backend) == fingerprint, "Changed renderer", "STALE_BUILD")
                with locked(lib.paths):
                    verify_sources(self.store.media, self.store.p, snap.timeline, publishing=True)
                    for cid, a in bindings:
                        check(lib.prepare(cid, a.id, kind=a.kind) == a, "Changed input", "INPUT")
                    if (
                        mode != "overlay"
                        and len(payload) <= 8 * MIB
                        and not lib.cache.get(cache_key(cache_spec))
                    ):
                        lib.cache.put(out, cache_spec, expected_sha256=sha)
                    stage.check()
                    lib.paths.write_bytes(dest, payload)
                    lib.paths.write_json(directory / "display.json", p)
                    lib.paths.write_json(directory / "manifest.json", record)
                    lib.jobs.succeed(
                        stage.job.id,
                        stage.job.owner_token,
                        artifacts=[
                            dict(
                                artifact=artifact.model_dump(mode="json"),
                                manifest=content_hash(record),
                                display=content_hash(p),
                            )
                        ],
                    )
                return self.inspect(stage.job.id)
            finally:
                lib.paths.delete_regenerable(stage.path)
