"""Only clear validated disposable objects with no running or queued work."""

import os
import re
import stat
import time
from pathlib import Path

from personalstudio.editorial.speech import check


def measure(root, strict=False):
    if not root.exists() and not root.is_symlink():
        return 0
    total = 0

    def fail(exc):
        raise exc

    check(stat.S_ISDIR(root.lstat().st_mode), "Expected local storage directory")
    for base, dirs, files in os.walk(root, onerror=fail):
        if strict:
            for name in dirs:
                check(stat.S_ISDIR((Path(base) / name).lstat().st_mode), "Linked scratch directory")
        for name in files:
            info = (Path(base) / name).lstat()
            if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                total += info.st_size
            elif strict:
                check(False, "Linked or special scratch entry")
    return total


def cleanup(d, days, apply):
    check(0 <= days <= 3650, "Retention must be between zero and 3650 days")
    lib = d.lib
    cutoff = time.time() - days * 86400
    roots = [".cache", ".state/tmp", "models", d.p.path + "/Previews", d.p.path + "/Delivery"]
    usage = {k: measure(lib.paths.read_path(k)) for k in roots}
    selected = {}
    cache = lib.cache
    with lib.jobs.database.transaction() as db, cache._locked() as fd:
        active = db.execute(
            "SELECT count(*) FROM jobs WHERE state IN ('RUNNING','QUEUED')"
        ).fetchone()[0]
        check(not apply or not active, "Wait for jobs or recover stale leases before cleaning")
        for e in cache._entries(fd):
            if e.created_at_ns < cutoff * 1e9:
                cache._read_entry(fd, e.key)
                selected[e.key] = e.stored_bytes
        for jid, kind in db.execute(
            "SELECT id,kind FROM jobs WHERE state IN ('FAILED','INTERRUPTED','CANCELLED') AND heavy=1"
        ):
            if kind not in {
                "analysis",
                "director",
                "voice",
                "mix",
                "color",
                "delivery",
                "motion",
                "edit-preview",
                "asset-preview",
                "asset-scan",
                "mask-export",
                "mask",
                "speech",
            } or not re.fullmatch("[0-9a-f]{32}", jid):
                continue
            name = ".state/tmp/analysis-" + jid
            path = lib.paths.read_path(name)
            if path.exists() and path.lstat().st_mtime < cutoff:
                selected[name] = measure(path, True)
        if apply:
            for key in selected:
                if key.startswith(".state/tmp/analysis-"):
                    check(
                        measure(lib.paths.read_path(key), True) == selected[key], "Scratch changed"
                    )
                    lib.paths.delete_regenerable(key)
                else:
                    cache._remove(fd, key)
    return dict(
        usage_before=usage,
        retention_days=days,
        workspace_wide=True,
        active=active,
        eligible=selected,
        bytes=sum(selected.values()),
        applied=apply,
    )
