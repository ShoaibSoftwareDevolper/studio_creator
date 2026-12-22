"""Agent operations producing proposals and cache snapshots, never editing a timeline."""

from pathlib import Path

from personalstudio.core.errors import StudioError
from personalstudio.core.hashing import content_hash
from personalstudio.intelligence.models import Recipe
from personalstudio.intelligence.source import pinned
from personalstudio.timeline.edits import Batch, RelinkAsset
from personalstudio.timeline.models import Asset

from .decode import detect, recipe, snapshot, worker
from .lineage import verify_lineage
from .models import AssetError, Requirement
from .scanner import Scanner, file_state, source_links
from .search import brief, failures, missing_chars, query_words, search, similar, tags


class Library(Scanner):
    search = search
    similar = similar

    def show(self, catalog_id, characters=""):
        if len(characters) > 512:
            raise AssetError("LIMIT_EXCEEDED", "Use up to 512 characters")
        r = self.get(catalog_id)
        return dict(
            record=r.model_dump(),
            tags=tags(r),
            missing_codepoints=missing_chars(r, characters),
            shaping="UNVERIFIED",
        )

    def preview(self, ids):
        if not 1 <= len(ids) <= 12:
            raise AssetError("LIMIT_EXCEEDED", "Choose 1–12 available visual records")
        rows = [self.get(key) for key in ids]
        labels = []
        identity = {"sheet": 1, "cells": []}
        with self.operation("asset-preview", {"count": len(ids)}, Recipe()) as stage:
            try:
                for i, r in enumerate(rows):
                    if r.availability != "available" or file_state(self.paths, r.path) != r.state:
                        raise AssetError("CONTENT_CHANGED", "Refresh stale asset")
                    (stage.path / f"{i}.png").write_bytes(snapshot(self, r))
                    m = r.extraction.metadata
                    labels.append(
                        f"{i + 1:02}   {r.catalog_id[:10]}   {r.extraction.category}   {m['width']} x {m['height']}"
                    )
                    identity["cells"].append([r.catalog_id, r.extraction.preview.sha256])
                worker(stage, dict(sheet=labels))
                entry = self.cache.put(stage.path / "sheet.png", identity)
                marker = Path(".state/asset-derivatives") / entry.sha256
                if not self.paths.read_path(marker).exists():
                    self.paths.ensure_directory(marker.parent)
                    self.paths.write_json(marker, {"type": "sheet"})
                self.jobs.succeed(stage.job.id, stage.job.owner_token)
                return dict(
                    **identity,
                    labels=labels,
                    key=entry.key,
                    sha256=entry.sha256,
                    path=str(entry.path.relative_to(self.paths.root)),
                    lifetime="regenerable, verify before reading",
                )
            finally:
                self.paths.delete_regenerable(stage.path)

    def shortlist(self, q: Requirement, limit=6):
        if (
            not 1 <= limit <= 12
            or q.availability not in ("available", None)
            or q.validation not in ("qualified", None)
        ):
            raise AssetError("SEARCH_INVALID", "Shortlist requires 1–12 available qualified items")
        report = self.search(
            q.model_copy(update=dict(availability="available", validation="qualified")),
            limit=limit,
            selection=True,
        )
        ids = [r["catalog_id"] for r in report["results"] if r["preview"]]
        report["sheet"] = self.preview(ids) if ids else None
        report["selection"] = "Pending visual, listening or typography review"
        return report

    def prepare(self, catalog_id, asset_id, requirement=None, *, kind=None):
        r = self.get(catalog_id)
        x = r.extraction
        kind = kind or x.category
        if (
            x.category not in ("font", "image")
            or x.validation != "qualified"
            or r.availability != "available"
            or kind != x.category
            and not (kind == "matte" and x.category == "image")
            or r.permission in ("denied", "restricted")
            or r.recipe != recipe()
        ):
            raise AssetError(
                "BINDING_INVALID",
                "Requires a current qualified still or font and no known usage block",
            )
        if requirement:
            if next(failures(r, requirement), None) or not next(
                self.records(
                    tokens=query_words(requirement), condition="catalog=?", params=(catalog_id,)
                ),
                None,
            ):
                raise AssetError("BINDING_INVALID", "Hard requirements failed")
        if self.paths.read_path(Path(".state/asset-derivatives") / r.sha256).exists():
            raise AssetError("BINDING_INVALID", "Known preview bytes cannot replace an original")
        if (
            self.hydrate(r.model_copy(deep=True)).annotations != r.annotations
            or source_links(self).get((r.path, r.sha256), []) != r.acquired
        ):
            raise AssetError("BINDING_INVALID", "Refresh stale provenance")
        try:
            with pinned(self.paths, r.path, r.sha256, max_bytes=4 * 1024**3) as (fd, _):
                if detect(fd, r.path) != (x.category, x.format):
                    raise AssetError("BINDING_INVALID", "Signature mismatch")
        except (OSError, StudioError):
            raise AssetError("CONTENT_CHANGED", "Refresh missing or changed original") from None
        if verify_lineage(self, r.path, r.sha256, self.authorize(r).domain) != r.lineage:
            raise AssetError("LINEAGE_INVALID", "Refresh the managed original")
        provenance = dict(
            lineage=r.lineage,
            schema_version=1,
            kind=kind,
            catalog_id=r.catalog_id,
            sha256=r.sha256,
            path=r.path,
            permission=r.permission,
            acquired=r.model_dump()["acquired"],
            annotations=r.model_dump()["annotations"],
        )
        token = "asset." + content_hash(provenance)
        file = Path(".state/asset-bindings") / (token + ".json")
        if self.paths.read_path(file).exists():
            if self.read_json(file) != provenance:
                raise AssetError("IDENTITY_MISMATCH", "Provenance snapshot mismatch")
        else:
            self.paths.ensure_directory(file.parent)
            self.paths.write_json(file, provenance)
        return Asset(id=asset_id, kind=kind, path=r.path, sha256=r.sha256, provenance=token)

    def relink(self, store, asset_id, selected=None):
        if self.paths.root != store.paths.root or any(
            b.client not in (None, store.p.client_id) or b.project not in (None, store.p.id)
            for b in self.roots
        ):
            raise AssetError("SCOPE_INVALID", "Use the same workspace")
        head = store.inspect_snapshot()
        old = next((a for a in head.timeline.assets if a.id == asset_id), None)
        if not old:
            raise AssetError("NOT_FOUND", "Unknown timeline asset")
        root = next((b for b in self.roots if b.path in Path(old.path).parents), None)
        if (
            not root
            or root.client not in (None, store.p.client_id)
            or root.project not in (None, store.p.id)
        ):
            raise AssetError("SCOPE_INVALID", "Select the original asset scope")
        try:
            with pinned(self.paths, old.path, old.sha256, max_bytes=4 * 1024**3):
                return {"status": "current", "candidates": []}
        except (OSError, StudioError):
            pass
        candidates = []
        proposed = None
        for r in self.records(
            condition="sha=? AND domain=? AND present=1 AND path<>?",
            params=(old.sha256, root.domain, old.path),
        ):
            try:
                asset = self.prepare(r.catalog_id, old.id, kind=old.kind)
            except (StudioError, OSError):
                continue
            if len(candidates) >= 32:
                raise AssetError(
                    "LIMIT_EXCEEDED", "Too many identical locations, inspect duplicates"
                )
            candidates.append(brief(r))
            if selected == r.catalog_id:
                proposed = asset
        if selected and not proposed:
            raise AssetError("BINDING_INVALID", "Select a verified same-scope exact copy")
        candidates.sort(key=lambda row: row["path"])
        report = dict(
            status="ambiguous" if len(candidates) > 1 else "missing_or_changed",
            candidates=candidates,
            original=old.model_dump(mode="json"),
            review="Recheck independent permission and provenance before applying",
        )
        if proposed:
            report["batch"] = Batch(
                schema_version=1,
                expected_head=head.manifest.revision,
                operations=(RelinkAsset(op="relink_asset", previous=old, asset=proposed),),
            ).model_dump(mode="json")
        return report
