"""Lightweight capability detection, separate from qualified rendering evidence."""

from __future__ import annotations

import re
import shutil
import sqlite3
from pathlib import Path

from personalstudio.core.errors import StudioError
from personalstudio.core.logging import redact
from personalstudio.system.hardware import collect_hardware
from personalstudio.system.processes import ProcessRunner


def _tool(name: str, args: list[str], workspace: Path) -> dict:
    executable = shutil.which(name)
    if executable is None:
        return {"status": "UNAVAILABLE", "version": None}
    try:
        result = ProcessRunner().run(
            [executable, *args], cwd=workspace, timeout=5, capture_limit_bytes=131072
        )
    except (StudioError, OSError):
        return {
            "status": "UNVERIFIED",
            "version": None,
            "reason": "Executable found, but its bounded version probe failed.",
        }
    lines = (result.stdout or result.stderr).splitlines()
    return {"status": "DETECTED", "version": redact(lines[0][:512].strip()) if lines else None}


def diagnose_capabilities(
    workspace: Path, hardware: dict | None = None, evidence_path: Path | None = None
) -> dict:
    """Probe versions and compiled features only; no media, network, or GPU workloads."""
    workspace = Path(workspace).resolve()
    hardware = hardware if hardware is not None else collect_hardware(workspace)
    tools = {
        name: _tool(name, args, workspace)
        for name, args in {
            "ffmpeg": ["-version"],
            "ffprobe": ["-version"],
            "node": ["--version"],
        }.items()
    }
    browser = next(
        (name for name in ("google-chrome", "chromium", "chromium-browser") if shutil.which(name)),
        None,
    )
    tools["browser"] = (
        _tool(browser, ["--version"], workspace)
        if browser
        else {"status": "UNAVAILABLE", "version": None}
    )
    tools["browser"]["name"] = browser
    tools["mesa_va_driver"] = _tool(
        "dpkg-query", ["-W", "-f=${Version}", "mesa-va-drivers"], workspace
    )
    encoders: list[str] = []
    encoder_status = "UNAVAILABLE" if tools["ffmpeg"]["status"] == "UNAVAILABLE" else "UNVERIFIED"
    if tools["ffmpeg"]["status"] == "DETECTED":
        try:
            result = ProcessRunner().run(
                ["ffmpeg", "-hide_banner", "-encoders"],
                cwd=workspace,
                timeout=5,
                capture_limit_bytes=131072,
            )
            if not result.stdout_truncated:
                encoders = sorted(
                    set(
                        re.findall(
                            r"^\s*V[.A-Z]{5}\s+([a-zA-Z0-9][\w-]*)", result.stdout, re.MULTILINE
                        )
                    )
                )
                encoder_status = "DETECTED"
        except (StudioError, OSError):
            pass
    with sqlite3.connect(":memory:") as connection:
        fts5 = bool(
            connection.execute("SELECT sqlite_compileoption_used('ENABLE_FTS5')").fetchone()[0]
        )
    return {
        "schema_version": 1,
        "tools": tools,
        "sqlite": {
            "status": "DETECTED",
            "version": sqlite3.sqlite_version,
            "fts5_compiled": fts5,
            "fts5_use_enabled": False,
        },
        "compiled_video_encoders": {
            "status": encoder_status,
            "names": encoders,
            "note": "Compiled encoder names do not establish usable hardware acceleration.",
        },
        "graphics": {
            "status": "DETECTED" if hardware["graphics"] else "UNAVAILABLE",
            "webgl_runtime": "UNVERIFIED",
            "fresh_gpu_encode_test": "UNVERIFIED",
        },
        "historical_evidence": {"status": "UNAVAILABLE", "scope": "Local runtime only"},
    }
