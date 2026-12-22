"""Bounded analysis subprocess. Never accepts a source name or executable graph."""

import hashlib
import json
import os
import sys
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
from PIL import Image

from personalstudio.intelligence.clock import frame_record, validate_clock
from personalstudio.intelligence.worker import container, exact, oriented, stream_at

from . import providers
from . import vision as v
from .recipe import MaskPlan


def decode(fd, plan, still):
    if still:
        if plan.frames != 1 or plan.start:
            raise ValueError("Single still expected")
        with os.fdopen(os.dup(fd), "rb") as f, Image.open(f, formats=["PNG", "JPEG"]) as im:
            if (
                im.width * im.height > 2073600
                or im.info.get("icc_profile")
                or im.getexif().get(274, 1) != 1
                or getattr(im, "n_frames", 1) != 1
            ):
                raise ValueError("Require upright unprofiled still")
            if plan.provider == "alpha" and "A" not in im.getbands():
                raise ValueError("Missing alpha")
            yield (
                frame_record(0, 0, Fraction(1), Fraction(0), 1),
                np.asarray(im.convert("RGB")),
                np.asarray(im.convert("RGBA"))[:, :, 3],
                0,
            )
        return
    if plan.provider == "alpha":
        raise ValueError("Alpha interchange requires PNG")
    with container(fd) as c:
        s = stream_at(c, None, "video")
        if s.width * s.height > 2073600 or (s.sample_aspect_ratio or 1) != 1:
            raise ValueError("Expected square pixels at most 1080p")
        for i, f in enumerate(c.decode(s)):
            if i >= plan.start + plan.frames:
                break
            if f.pts is None:
                raise ValueError("Missing PTS")
            if i == 0:
                origin = f.pts * exact(f.time_base)
            if i < plan.start:
                continue
            rot = int(f.rotation or 0)
            if f.width * f.height > 2073600 or f.width != s.width or f.height != s.height:
                raise ValueError("Changing video dimensions")
            yield (
                frame_record(i, f.pts, exact(f.time_base), origin, f.duration),
                oriented(f, f.width, rot, 1),
                None,
                rot,
            )


def write(name, data):
    target = Path(name)
    Image.fromarray(data).save(target, compress_level=1)
    with Image.open(target) as im:
        if not np.array_equal(np.asarray(im), data):
            raise ValueError("Lossless derivative mismatch")
    return hashlib.sha256(target.read_bytes()).hexdigest()


def process(plan, frames, model=None):
    cv.setNumThreads(2)
    cv.ocl.setUseOpenCL(False)
    cv.setRNGSeed(13)
    start = perf_counter()
    net = providers.load(model) if plan.provider == "person" else None
    times = dict(
        load=perf_counter() - start, inference=0.0, tracking=0.0, refinement=0.0, storage=0.0
    )
    rows = []
    prev = last = None
    tracker = v.Tracker()
    anchors = {k.frame: k.box for k in plan.anchors}
    e = plan.edges
    for i, (clock, rgb, alpha, rotation) in enumerate(frames):
        h, w = rgb.shape[:2]
        if i == 0:
            plan.check_geometry(w, h)
            dims = [w, h]
            turn = rotation
            if w * h * plan.frames > 130000000 or min(w, h) < 16:
                raise ValueError("Pixel budget")
        if dims != [w, h] or turn != rotation:
            raise ValueError("Display geometry changed")
        start = perf_counter()
        changes = [(c.action, p) for c in plan.corrections if (p := v.outline(c, i)) is not None]
        gray = v.reduced(
            rgb, {"draft": 240, "balanced": 400, "high": 640, "assisted": 480}[plan.profile]
        )
        cut = prev is None or i in plan.cuts or cv.absdiff(prev, gray).mean() > 42
        track = None
        provider = plan.provider
        if provider in ("point", "region", "propagate"):
            box = plan.box if i == 0 else anchors.get(i)
            poly = plan.polygon if i == 0 else None
            track = tracker.step(cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), cut, box, poly)
            if track["status"] == "anchor":
                if poly is not None:
                    seed = v.stencil((h, w), poly)
                elif provider == "propagate":
                    seed = v.grab(rgb, plan.model_copy(update=dict(box=box, polygon=None)), changes)
                else:
                    seed = np.zeros((h, w), np.uint8)
                    x, y, a, b = box
                    seed[y : y + b, x : x + a] = 255
            if track["status"] == "lost":
                raw = np.zeros((h, w), np.uint8)
            else:
                raw = cv.warpAffine(seed, tracker.matrix[:2], (w, h))
            times["tracking"] += perf_counter() - start
        else:
            if provider == "person":
                raw = providers.person(net, rgb)
            elif provider == "grabcut":
                raw = v.grab(rgb, plan, changes)
            elif provider == "alpha":
                raw = alpha
            elif provider == "gray":
                raw = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
            elif provider == "polygon":
                raw = v.stencil((h, w), plan.polygon)
            elif provider == "chroma":
                raw = v.chroma(rgb, plan.key, plan.tolerance, plan.softness)
            else:
                raise ValueError("Unknown provider")
            times["inference"] += perf_counter() - start
        start = perf_counter()
        a = v.refine(rgb, raw, e)
        if not cut and plan.profile != "draft" and provider in ("person", "grabcut", "chroma"):
            a = v.stabilize(prev, gray, last, a, e.temporal)
        prev, last = gray, a
        result = v.adjust(v.adjust(a, changes, True), changes, False)
        if e.invert:
            result = 255 - result
        if e.opacity < 255:
            result = np.rint(result * (e.opacity / 255.0)).astype(np.uint8)
        if track and track["status"] == "lost":
            result = np.zeros_like(a)
        times["refinement"] += perf_counter() - start
        start = perf_counter()
        hashes = {
            k: write(f"{i}-{k}.png", data)
            for k, data in [("rgb", rgb), ("raw", raw), ("mask", result)]
        }
        rows.append(
            dict(
                clock=clock,
                track=track,
                reset=bool(cut),
                hashes=hashes,
                foreground=int((result >= 128).sum()),
                uncertain=int(((raw > 32) & (raw < 223)).sum()),
            )
        )
        times["storage"] += perf_counter() - start
        Path("progress").write_text(str(i + 1))
    if len(rows) != plan.frames:
        raise ValueError("Incomplete requested frame range")
    clock = validate_clock([r["clock"] for r in rows])
    return dict(dimensions=dims, rotation=turn, clock=clock, rows=rows), times


if __name__ == "__main__":
    try:
        plan = MaskPlan.model_validate_json(Path("plan.json").read_bytes())
        spec, metrics = process(
            plan,
            decode(int(sys.argv[1]), plan, sys.argv[2] == "still"),
            Path("model.onnx").read_bytes() if plan.provider == "person" else None,
        )
        Path("finished.json").write_text(json.dumps([spec, metrics], allow_nan=False))
    except Exception as exc:
        Path("failure.json").write_text(
            json.dumps(
                str(exc)[:160]
                if type(exc) is ValueError or hasattr(exc, "code")
                else type(exc).__name__
            )
        )
        raise
