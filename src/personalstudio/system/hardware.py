"""Small, read-only hardware inventory; deliberately excludes machine identifiers."""

from __future__ import annotations

import os
import platform
import re
import shutil
from pathlib import Path

import psutil


def _read(path: Path, limit: int = 131072) -> str | None:
    try:
        with path.open("rb") as stream:
            return stream.read(limit).decode("utf-8", errors="replace").strip()
    except OSError:
        return None


def _number(path: Path) -> int | None:
    value = _read(path, 64)
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None


def _graphics(root: Path = Path("/sys/class/drm")) -> list[dict]:
    result = []
    for card in sorted(root.glob("card*")):
        if not re.fullmatch(r"card\d+", card.name):
            continue
        device = card / "device"
        vendor, product = _read(device / "vendor", 32), _read(device / "device", 32)
        if not vendor or not product:
            continue
        driver = device / "driver"
        result.append(
            {
                "vendor_id": vendor,
                "device_id": product,
                "kernel_driver": driver.resolve().name if driver.exists() else None,
                "driver_visible_vram_bytes": _number(device / "mem_info_vram_total"),
                "driver_gtt_capacity_bytes": _number(device / "mem_info_gtt_total"),
                "dedicated_physical_vram_bytes": None,
                "memory_note": "Driver VRAM may be an integrated GPU reservation; GTT capacity is neither dedicated VRAM nor extra system RAM.",
                "status": "DETECTED",
            }
        )
    return result


def collect_hardware(workspace: Path) -> dict:
    """Return a stable JSON schema with fresh measurements and no host/user/serial IDs."""
    os_release = {}
    for line in (_read(Path("/etc/os-release"), 8192) or "").splitlines():
        key, sep, value = line.partition("=")
        if sep and key in {"PRETTY_NAME", "ID", "VERSION_ID"}:
            os_release[key.lower()] = value.strip('"')
    cpu_model = None
    flags: set[str] = set()
    for line in (_read(Path("/proc/cpuinfo")) or "").splitlines():
        key, _, value = line.partition(":")
        if key.strip() == "model name" and cpu_model is None:
            cpu_model = value.strip()
        if key.strip() in {"flags", "Features"}:
            flags.update(value.split())
    memory = psutil.virtual_memory()
    disk = shutil.disk_usage(workspace)
    try:
        affinity_count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity_count = None
    return {
        "schema_version": 1,
        "status": "DETECTED",
        "system": {
            "os": platform.system(),
            "kernel": platform.release(),
            "architecture": platform.machine(),
            "distribution": os_release,
            "vendor": _read(Path("/sys/class/dmi/id/sys_vendor"), 256),
            "model": _read(Path("/sys/class/dmi/id/product_name"), 256),
        },
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
        },
        "cpu": {
            "model": cpu_model or platform.processor() or None,
            "logical_cores": psutil.cpu_count(logical=True),
            "physical_cores": psutil.cpu_count(logical=False),
            "affinity_cores": affinity_count,
            "avx2": "avx2" in flags,
        },
        "memory": {"total_bytes": memory.total, "available_bytes": memory.available},
        "workspace_disk": {
            "total_bytes": disk.total,
            "used_bytes": disk.used,
            "free_bytes": disk.free,
        },
        "graphics": _graphics(),
        "render_nodes": [
            {"name": node.name, "read_write_access": os.access(node, os.R_OK | os.W_OK)}
            for node in sorted(Path("/dev/dri").glob("renderD*"))
            if re.fullmatch(r"renderD\d+", node.name)
        ],
    }
