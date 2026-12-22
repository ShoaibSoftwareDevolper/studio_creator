"""Availability and integrity probes for the local toolchain. No network calls."""

import os
import re
import sqlite3
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from personalstudio import __version__
from personalstudio.core.errors import StudioError
from personalstudio.storage.database import Database
from personalstudio.system.processes import ProcessRunner
from personalstudio.system.resources import ResourceMonitor


def health(paths, budget):
    from personalstudio.editorial.speech import model_check
    from personalstudio.intelligence.source import pinned
    from personalstudio.masking.providers import capabilities
    from personalstudio.rendering.service import code_id
    from personalstudio.voice.service import MODEL, SHA

    def probe(action):
        try:
            action()
            return "verified"
        except (ImportError, ValueError, KeyError, StudioError, OSError, PackageNotFoundError):
            return "missing or invalid"

    modules = {}
    for dep in [
        "av",
        "numpy",
        "pillow",
        "scipy",
        "fonttools",
        "skia-python",
        "uharfbuzz",
        "scenedetect",
        "opencv-python-headless",
    ]:
        try:
            modules[dep] = version(dep)
        except PackageNotFoundError:
            modules[dep] = None

    def rnnoise():
        with pinned(paths, MODEL, SHA, max_bytes=302903):
            pass

    try:
        raw = (
            ProcessRunner()
            .run(
                ["ffmpeg", "-hide_banner", "-filters"],
                cwd=paths.root,
                timeout=5,
                capture_limit_bytes=131072,
            )
            .stdout
        )
    except (StudioError, OSError):
        raw = ""
    filters = sorted(set(re.findall(r"^\s*[.A-Z]{3}\s+([a-zA-Z0-9_]+)\s", raw, re.MULTILINE)))
    db = "run studio status"
    path = paths.read_path(".state/operational.sqlite3")
    if path.is_file():
        try:
            with Database(paths).connect() as c:
                db = c.execute("PRAGMA quick_check").fetchone()[0]
        except (StudioError, sqlite3.Error, OSError):
            db = "inspect database"
    writable = {}
    for k in [".state", ".cache", "Clients", "Assets", "models"]:
        p = paths.read_path(k)
        writable[k] = os.access(p if p.exists() else paths.root, os.W_OK | os.X_OK)
    font = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
    report = dict(
        version=__version__,
        python=Path(sys.executable).parent.name,
        dependencies=modules,
        filters=filters,
        database=db,
        writable=writable,
        resources=ResourceMonitor(budget, paths.root)
        .admit(estimated_peak_bytes=1200 * 1024**2, estimated_scratch_bytes=990000000)
        .to_dict(),
        speech=probe(model_check),
        caption_font=font.is_file(),
        masking=capabilities(paths),
        graphics={k: probe(lambda: code_id(k)) for k in ["skia", "remotion"]},
        voice=dict(
            rnnoise=probe(rnnoise), highpass="highpass" in filters, afftdn="afftdn" in filters
        ),
        color_and_music=all(
            modules[k] for k in ["av", "numpy", "scipy", "pillow", "opencv-python-headless"]
        ),
        warnings=["SceneDetect declares GUI OpenCV. The lock selects the headless cv2 provider."]
        if modules["scenedetect"]
        else ["Run recommended setup for creative processing."],
    )
    return report
