"""Bounded traversal, per-batch commits and a separate complete-coverage sweep."""

import os
import stat
import time
import unicodedata
from contextlib import ExitStack
from itertools import batched
from pathlib import Path

from personalstudio.acquisition.models import now
from personalstudio.core.atomic import directory_fd
from personalstudio.core.errors import StudioError
from personalstudio.core.paths import validate_name
from personalstudio.core.serialization import canonical_json
from personalstudio.intelligence.models import Recipe
from personalstudio.intelligence.source import pinned

from .decode import decode, recipe
from .index import Index
from .lineage import verify_lineage
from .models import AcquisitionLink, AssetError, Extraction, Record, catalog, location, safe


def state(st):
    return [st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_dev, st.st_ino]


def file_state(paths, path):
    file = paths.read_path(path)
    with directory_fd(file.parent) as d:
        st = os.stat(file.name, dir_fd=d, follow_symlinks=False)
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or not 0 < st.st_size <= 4 * 1024**3:
        raise AssetError("PATH_INVALID", "Expected a nonempty single-link regular file up to 4 GiB")
    return state(st)


def walk(lib, root, path, stats, stage, limit, depth, omit):
    with directory_fd(lib.paths.read_path(path)) as d, os.scandir(d) as entries:
        names = {}
        for item in entries:
            stats["entries"] += 1
            if stats["entries"] > limit:
                raise AssetError("LIMIT_EXCEEDED", "Traversal entry limit reached")
            if stats["entries"] % 64 == 0:
                stage.check()
            name = item.name
            key = unicodedata.normalize("NFC", name).casefold()
            if key in names:
                stats["case_collisions"] += 1
                names[key] = None
            else:
                names[key] = name
        for name in names.values():
            if name is None:
                continue
            if name.startswith(".") or name in omit:
                stats["excluded"] += 1
                continue
            try:
                validate_name(name)
            except (StudioError, UnicodeError):
                stats["unsafe"] += 1
                continue
            rel = path / name
            st = os.stat(name, dir_fd=d, follow_symlinks=False)
            if stat.S_ISDIR(st.st_mode):
                if depth <= 0:
                    raise AssetError("LIMIT_EXCEEDED", "Traversal depth exceeded")
                yield from walk(lib, root, rel, stats, stage, limit, depth - 1, omit)
            elif stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and 0 < st.st_size <= 4 * 1024**3:
                yield root, rel
            else:
                stats["unsafe"] += 1


def source_links(lib):
    links = {}
    for root in lib.roots:
        if root.scope == "client":
            continue
        p = lib.project(root.client, root.project) if root.project else None
        folder = lib.manifest_directory(p)
        with directory_fd(folder) as d, os.scandir(d) as entries:
            for n, item in enumerate(entries):
                if n >= 10000:
                    raise AssetError("LIMIT_EXCEEDED", "Too many acquisition manifests")
                if not item.name.endswith(".json"):
                    continue
                value = lib.read_json(folder / item.name)
                if (value.get("client_id"), value.get("project_id")) != (
                    root.client,
                    root.project,
                ) or root.path not in Path(value["path"]).parents:
                    continue
                lib.publication_target(value)
                key = (value["path"], value["sha256"])
                links.setdefault(key, []).append(
                    AcquisitionLink(
                        job_id=value["acquisition_id"],
                        media_id=value["media_id"],
                        creator=safe(value.get("creator") or "") or None,
                        license=safe(value.get("license") or "") or None,
                        parent_sha256=value.get("parent_sha256"),
                    )
                )
    for entries in links.values():
        entries.sort(key=lambda link: link.job_id)
    return links


class Scanner(Index):
    def _batch(self, batch, stage, stats, links, full):
        pending = []
        items = []
        with ExitStack() as stack:
            for root, path in batch:
                stage.check()
                info = file_state(self.paths, path)
                stats["files"] += 1
                stats["bytes"] += info[0]
                loc = location(root.scope, root.client, root.project, path)
                old = next(self.records(condition="location=?", params=(loc,)), None)
                if (
                    old
                    and old.state == info
                    and old.recipe == stats["recipe"]
                    and not full
                    and old.availability == "available"
                    and (not old.extraction.preview or self.cache.get(old.extraction.preview.key))
                ):
                    r = old
                    stats["hits"] += 1
                else:
                    fd, sha = stack.enter_context(pinned(self.paths, path, max_bytes=4 * 1024**3))
                    if state(os.fstat(fd)) != info:
                        raise AssetError("CONTENT_CHANGED", "Changed while opening")
                    stats["hashed"] += 1
                    changed = old and old.sha256 != sha
                    stats["new"] += int(old is None)
                    stats["changed"] += int(bool(changed))
                    r = Record(
                        location_id=loc,
                        catalog_id=catalog(loc, sha),
                        sha256=sha,
                        scope=root.scope,
                        client_id=root.client,
                        project_id=root.project,
                        path=str(path),
                        filename=path.name,
                        discovered=old.discovered if old and not changed else now(),
                        verified=now(),
                        size=info[0],
                        state=info,
                        recipe=stats["recipe"],
                        previous_sha256=(old.sha256 if changed else old.previous_sha256)
                        if old
                        else None,
                        extraction=Extraction(
                            category="resource", format="unknown", validation="unsupported"
                        ),
                    )
                    items.append((fd, r))
                r.lineage = verify_lineage(self, r.path, r.sha256, root.domain)
                r.acquired = links.get((r.path, r.sha256), [])
                pending.append(r)
            decode(self, stage, items, stats)
        stage.check()
        with self.database.transaction() as c:
            for r in pending:
                if file_state(self.paths, r.path) != r.state:
                    raise AssetError("CONTENT_CHANGED", "Changed during extraction")
                self.save(c, self.hydrate(r), stage.job.id)
            self._report(c, stats)

    def _report(self, c, stats):
        for domain in self.domains:
            c.execute(
                "INSERT OR REPLACE INTO asset_runs_v1 VALUES(?,?,?,?)",
                (
                    stats["job"],
                    domain,
                    stats["started"],
                    canonical_json(
                        stats
                        if len(self.domains) == 1
                        else {
                            k: stats[k]
                            for k in ("complete", "mode", "started", "error")
                            if k in stats
                        }
                    ),
                ),
            )

    def _finish(self, c, stats, omit, stage):
        # No sweep before enumeration and all worker batches succeed.
        last = 0
        while True:
            row = c.execute(
                f"SELECT rowid,catalog,path FROM asset_locations_v1 WHERE rowid>? AND {self.where} AND seen<>? AND present<>0 ORDER BY rowid LIMIT 1",
                (last, *self.domains, stage.job.id),
            ).fetchone()
            if row is None:
                break
            last, key, path = row
            if any(p in omit for p in Path(path).parts):
                continue
            r = self.get(key, c)
            # A path may now be excluded by safety rules, or may have appeared
            # after enumeration. Do not assert absence without checking it.
            try:
                still_present = self.paths.read_path(path).lstat()
            except FileNotFoundError:
                still_present = None
            except StudioError:
                still_present = True
            if still_present:
                r.availability = "blocked"
                self.save(c, r)
                continue
            r.availability = "missing"
            self.save(c, r)
            stats["missing"] += 1
            if c.execute(
                "SELECT 1 FROM asset_locations_v1 WHERE domain=? AND seen=? AND sha=? LIMIT 1",
                (self.authorize(r).domain, stage.job.id, r.sha256),
            ).fetchone():
                stats["relocation_candidates"] += 1
        if self.fts and stats["mode"] == "rebuild":
            c.execute("INSERT INTO asset_text_v1(asset_text_v1) VALUES('integrity-check')")
        if (
            stage.event.is_set()
            or c.execute(
                "SELECT cancel_requested FROM jobs WHERE id=?", (stage.job.id,)
            ).fetchone()[0]
        ):
            from personalstudio.intelligence.models import AnalysisError

            raise AnalysisError("ANALYSIS_CANCELLED", "Cancelled before sweep commit")
        stats["complete"] = True

    def scan(
        self, *, mode="incremental", target=None, exclude=(), limit=20000, depth=16, event=None
    ):
        if (
            mode not in ("incremental", "verify", "rebuild")
            or not 1 <= limit <= 20000
            or not 0 <= depth <= 24
            or len(exclude) > 64
        ):
            raise AssetError("LIMIT_EXCEEDED", "Invalid scan limits or mode")
        omit = {validate_name(s) for s in exclude}
        if target is not None:
            path = Path(target)
            root = next((r for r in self.roots if r.path in path.parents), None)
            if root is None or any(p.startswith(".") or p in omit for p in path.parts):
                raise AssetError("PATH_INVALID", "Refresh only an authorized relative asset path")
            for part in path.parts:
                validate_name(part)
            file_state(self.paths, path)
        started = time.monotonic()
        stats = dict.fromkeys(
            "entries files bytes hashed hits new changed missing relocation_candidates excluded unsafe qualified decoded unsupported invalid limited case_collisions preview_pipeline_seconds".split(),
            0,
        )
        stats.update(
            mode="refresh" if target else mode,
            recipe=recipe(),
            started=now(),
            complete=False,
            exclusions=sorted(omit),
        )
        with self.operation(
            "asset-scan", {"domains": self.domains}, Recipe(timeout=1800), event
        ) as stage:
            stats["job"] = stage.job.id
            with self.database.transaction() as c:
                self._report(c, stats)
            try:
                links = source_links(self)
                paths = (
                    [(root, path)]
                    if target
                    else (
                        pair
                        for base in self.roots
                        for pair in walk(self, base, base.path, stats, stage, limit, depth, omit)
                    )
                )
                for batch in batched(paths, 12):
                    self._batch(
                        batch, stage, stats, links, mode != "incremental" or target is not None
                    )
                stage.check()
                stats.update(
                    wall_seconds=time.monotonic() - started,
                    peak_scratch_bytes=stage.peak_scratch_bytes,
                    worker_peak_rss=max(
                        (x["peak_sampled_rss"] or 0 for x in stage.telemetry), default=0
                    ),
                )
                with self.database.transaction() as c:
                    if target is None:
                        self._finish(c, stats, omit, stage)
                    self._report(c, stats)
                    self.jobs.succeed_in_transaction(c, stage.job.id, stage.job.owner_token)
            except BaseException as e:
                stats.update(
                    complete=False, missing=0, error=getattr(e, "code", "ASSET_SCAN_INCOMPLETE")
                )
                with self.database.transaction() as c:
                    self._report(c, stats)
                raise
            finally:
                self.paths.delete_regenerable(stage.path)
        return stats
