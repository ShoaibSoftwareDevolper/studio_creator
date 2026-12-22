"""Scoped creation plans, bounded supervised candidate generation and review."""

import importlib.metadata
import os
import re
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from personalstudio.acquisition.models import Limits, now
from personalstudio.acquisition.network import download
from personalstudio.acquisition.organization import locked
from personalstudio.acquisition.service import Control
from personalstudio.assets.models import Requirement
from personalstudio.assets.service import Library
from personalstudio.contracts.renderer import RenderColorPolicy
from personalstudio.core.hashing import content_hash
from personalstudio.intelligence.models import Recipe as StageLimits
from personalstudio.intelligence.source import pinned
from personalstudio.media.contracts import ColorMetadata
from personalstudio.storage.jobs import JobState

from .models import Plan, Recipe, Review, dimensions, ensure, estimate
from .publication import publish
from .research import Candidate, ProviderResult

MIB = 1024**2


def checked(value):
    ensure(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "INPUT_MISSING")
    return value


def backend():
    try:
        return {
            p: importlib.metadata.version(p)
            for p in ("skia-python", "numpy", "pillow", "opencv-python-headless")
        }
    except importlib.metadata.PackageNotFoundError:
        ensure(False, "BACKEND_UNAVAILABLE", "Install the locked analysis and creation groups")


class Creator(Library):
    publish_candidate = publish

    @property
    def output(self):
        return [r for r in self.roots if r.path.name == "Assets"][-1]

    @property
    def home(self):
        return Path(".state/creation") / self.output.domain.replace(":", "-")

    def bytes(self, file, sha=None):
        with pinned(self.paths, file, sha, max_bytes=32 * MIB) as (fd, _):
            value = os.pread(fd, 32 * MIB + 1, 0)
            ensure(len(value) == os.fstat(fd).st_size and len(value) <= 32 * MIB, "LIMIT_EXCEEDED")
            return value

    def plan(self, missing, method, rationale, **options):
        ensure(
            isinstance(missing, dict)
            and isinstance(missing.get("requirement"), dict)
            and isinstance(missing.get("coverage"), dict),
            "REQUIREMENT_INVALID",
            "Supply the missing object from a scoped search",
        )
        q = Requirement.model_validate(missing["requirement"])
        domains = {r.domain for r in self.roots if not q.scopes or r.scope in q.scopes}
        ensure(
            domains and set(missing["coverage"]) == domains and self.output.domain in domains,
            "SCOPE_INVALID",
            "Missing evidence and output domain must match current context",
        )
        ensure(
            set(options) <= {"useful_width", "useful_height", "inputs", "layering", "unresolved"},
            "REQUIREMENT_INVALID",
        )
        stats = self.scan()
        result = self.search(q, limit=6, selection=True)
        ident = content_hash([q.model_dump(), sorted(domains)])
        status = method
        if result["total"]:
            status = "reuse"
        if not stats["complete"]:
            status = "unresolved"
        if (
            q.category not in (None, "image")
            or q.characters
            or q.font_styles
            or q.min_seconds is not None
            or q.max_seconds is not None
            or q.permission not in (None, "unknown")
            or q.acquired
            or q.favorite
            or q.filename
            or q.validation not in (None, "qualified")
            or q.availability not in (None, "available")
        ) and not result["total"]:
            status = "unresolved"
        plan = Plan(
            domain=self.output.domain,
            scope=self.output.scope,
            requirement_id=ident,
            requirement=q,
            method=status,
            rationale=rationale,
            evidence=dict(original=missing, scan=stats, current=result),
            **options,
        )
        key = content_hash(plan)
        self.paths.ensure_directory(self.home / "plans")
        target = self.home / "plans" / (key + ".json")
        if self.paths.read_path(target).exists():
            ensure(self.read_plan(key) == plan, "LINEAGE_INVALID")
        else:
            self.paths.write_json(target, plan.model_dump())
        return dict(plan_id=key, plan=plan.model_dump())

    def read_plan(self, key):
        plan = Plan.model_validate(self.read_json(self.home / "plans" / (checked(key) + ".json")))
        ensure(
            content_hash(plan) == key
            and plan.domain == self.output.domain
            and plan.scope == self.output.scope,
            "LINEAGE_INVALID",
        )
        return plan

    def attempt_dir(self, key):
        return self.home / "attempts" / checked(key)

    def inspect_candidate(self, key):
        folder = self.attempt_dir(key)
        data = self.read_json(folder / "manifest.json")
        ensure(
            content_hash(data) == key and data["plan"]["domain"] == self.output.domain,
            "LINEAGE_INVALID",
        )
        job = self.jobs.get(data["job"])
        ensure(
            job.kind == "create-candidate"
            and job.state == JobState.SUCCEEDED
            and job.artifacts == [{"candidate": key}],
            "LINEAGE_INVALID",
            "No validated candidate job",
        )
        for item in data["assets"].values():
            with pinned(self.paths, folder / item["file"], item["sha256"], max_bytes=32 * MIB):
                pass
        review = folder / "review.json"
        return dict(
            attempt=data,
            review=self.read_json(review) if self.paths.read_path(review).exists() else None,
            directory=str(folder),
        )

    def review(self, note: Review):
        note = Review.model_validate(note.model_dump())
        with locked(self.paths):
            self.inspect_candidate(note.candidate)
            self.paths.write_json(
                self.attempt_dir(note.candidate) / "review.json", note.model_dump()
            )
        return note.model_dump()

    def check_parents(self, data):
        for item in data["parents"]:
            asset = self.prepare(item["catalog_id"], "parent")
            ensure(
                asset.sha256 == item["sha256"]
                and item["path"] == asset.path
                and asset.provenance == item["provenance"],
                "LINEAGE_INVALID",
            )

    def history(self, plan_id):
        self.read_plan(plan_id)
        rows = []
        for n in range(1, 4):
            file = self.home / "trials" / f"{plan_id}-{n}.json"
            if self.paths.read_path(file).exists():
                rows.append(self.read_json(file))
        return dict(attempts=rows)

    def generate(self, plan_id, source, *, event=None, transport=None):
        ensure(type(source) in (Candidate, Recipe, ProviderResult), "RECIPE_INVALID")
        source = type(source).model_validate(source.model_dump())
        start = time.monotonic()
        plan = self.read_plan(plan_id)
        recipe = source if isinstance(source, Recipe) else None
        external = isinstance(source, Candidate)
        method = plan.method
        ensure(
            not plan.unresolved,
            "REQUIREMENT_INVALID",
            "Resolve outstanding constraints before generating",
        )
        valid = (
            (recipe and method in ("procedural", "photo", "collage", "adapt"))
            or (external and method == "external")
            or (isinstance(source, ProviderResult) and method == "native")
        )
        ensure(
            valid, "REQUIREMENT_INVALID", "Reuse an existing match or resolve the planned method"
        )
        versions = backend()
        bindings = {}
        records = {}
        pixels = 0
        if recipe:
            ensure(
                recipe.scope == self.output.scope and recipe.requirement_id == plan.requirement_id,
                "SCOPE_INVALID",
            )
            dimensions(plan, recipe.width, recipe.height)
            for layer in recipe.layers:
                for b in (layer.parent, layer.matte):
                    if not b:
                        continue
                    r = self.get(b.catalog_id)
                    ensure(
                        not plan.requirement.scopes or r.scope in plan.requirement.scopes,
                        "SCOPE_INVALID",
                    )
                    ensure(
                        b.sha256 == r.sha256
                        and r.extraction.category == "image"
                        and r.extraction.validation == "qualified",
                        "INPUT_MISSING",
                    )
                    bindings[b.catalog_id] = b
                    records[b.catalog_id] = r
                    m = r.extraction.metadata
                    pixels = max(pixels, m["width"] * m["height"])
            ensure(len(bindings) <= 12 and (method == "procedural" or bindings), "INPUT_MISSING")
            budget = estimate(recipe, pixels)
        elif external:
            ensure(source.requirement_id == plan.requirement_id, "REQUIREMENT_INVALID")
            source.original()
            budget = 480 * MIB
        else:
            ensure(
                source.provider in ("codex", "manual", "antigravity"), "PROVIDER_APPROVAL_REQUIRED"
            )
            budget = 480 * MIB
        stats = self.scan(event=event)
        ensure(
            stats["complete"]
            and not self.search(plan.requirement, selection=True, limit=1)["total"],
            "REQUIREMENT_INVALID",
            "Recheck catalog coverage and reuse any available match",
        )
        with self.operation(
            "create-candidate", {"plan": plan_id}, StageLimits(timeout=300), event
        ) as stage:
            try:
                self.monitor.admit(
                    estimated_peak_bytes=budget, estimated_scratch_bytes=400000000
                ).require()
                trials = self.history(plan_id)["attempts"]
                ensure(
                    len(trials) < 3, "LIMIT_EXCEEDED", "Three trials per plan. Reassess the brief"
                )
                if trials and "candidate" in trials[-1]:
                    prior = self.inspect_candidate(trials[-1]["candidate"])
                    ensure(
                        prior["review"] and prior["review"]["verdict"] == "revise",
                        "REVIEW_INCOMPLETE",
                        "Review the preceding candidate before iterating",
                    )
                n = len(trials) + 1
                slot = self.home / "trials" / f"{plan_id}-{n}.json"
                self.paths.ensure_directory(slot.parent)
                trial = dict(job=stage.job.id, number=n, source_hash=content_hash(source))
                self.paths.write_json(slot, trial)
                original = "original.png"
                kind = "local"
                parents = []
                transfer = None
                with ExitStack() as stack:
                    fds = {}
                    for cid, b in bindings.items():
                        asset = self.prepare(cid, "parent")
                        r = records[cid]
                        ensure(asset.sha256 == b.sha256, "INPUT_MISSING")
                        fd, _ = stack.enter_context(
                            pinned(self.paths, r.path, b.sha256, max_bytes=32 * MIB)
                        )
                        fds[cid] = fd
                        parents.append(
                            dict(
                                **b.model_dump(),
                                path=r.path,
                                provenance=asset.provenance,
                                lineage=r.lineage,
                                source_size=r.extraction.metadata["original"],
                            )
                        )
                    if external:
                        original = "original.bin"
                        kind = "external"
                        control = Control(self, stage.job, stage.event)
                        control.limits = Limits(
                            max_bytes=32 * MIB, total_bytes=32 * MIB, deadline=45, retries=0
                        )
                        transfer = download(
                            source.original(), stage.path / original, control, transport=transport
                        )
                        if source.size:
                            ensure(
                                (stage.path / original).stat().st_size == source.size,
                                "VALIDATION_FAILED",
                                "Reported byte count mismatch",
                            )
                    elif not recipe:
                        kind = "provider"
                        original = "original.bin"
                        data = self.bytes(self.home / "inbox" / source.filename, source.sha256)
                        self.paths.write_bytes(stage.path / original, data)
                    stage.check()
                    self.paths.write_json(
                        stage.path / "request.json",
                        dict(
                            recipe=recipe.model_dump() if recipe else None,
                            sources=fds,
                            original=original,
                        ),
                    )
                    p = stage.run(
                        [sys.executable, "-m", "personalstudio.creation.worker"],
                        pass_fds=tuple(fds.values()),
                        label="static raster",
                        check=False,
                    )
                    ensure(
                        not p.returncode,
                        "VALIDATION_FAILED",
                        "Unsupported decoder, invalid geometry, uniform or empty image",
                    )
                result = self.read_json(stage.path / "result.json")
                files = result.pop("files")
                main = files["original"]
                w, h = main["oriented"]
                dimensions(plan, w, h)
                if recipe:
                    ensure([w, h] == [recipe.width, recipe.height] and main["format"] == "PNG")
                    if recipe.export_layers:
                        ensure(
                            len(files)
                            == 1
                            + len(recipe.layers)
                            + sum(layer.shadow != "none" for layer in recipe.layers)
                        )
                    for layer in result["layers"]:
                        if "useful" in layer["source"]:
                            uw, uh = layer["source"]["useful"]
                            ensure(
                                uw >= plan.useful_width and uh >= plan.useful_height,
                                "REQUIREMENT_INVALID",
                                "Insufficient useful source crop",
                            )
                if external:
                    ensure(
                        (not source.width or source.width == w)
                        and (not source.height or source.height == h),
                        "VALIDATION_FAILED",
                        "Reported dimensions do not match original",
                    )
                q = plan.requirement
                ensure(
                    q.transparent is None or q.transparent == main["transparent"],
                    "VALIDATION_FAILED",
                    "Actual alpha does not satisfy the brief",
                )
                assets = {}
                for name, meta in {**files, "preview": {}}.items():
                    file = (
                        original
                        if name == "original"
                        else "preview.png"
                        if name == "preview"
                        else name
                    )
                    ensure(
                        re.fullmatch(
                            r"original\.(png|bin)|preview\.png|part-\d\d-[a-z]+\.png", file
                        )
                    )
                    with pinned(self.paths, stage.path / file, max_bytes=32 * MIB) as (fd, sha):
                        assets[name] = dict(
                            file=file, sha256=sha, size=os.fstat(fd).st_size, **meta
                        )
                ensure(
                    not self.paths.read_path(
                        Path(".state/asset-derivatives") / assets["original"]["sha256"]
                    ).exists(),
                    "VALIDATION_FAILED",
                    "Known derivative is not an original",
                )
                data = dict(
                    schema_version=1,
                    plan_id=plan_id,
                    plan=plan.model_dump(),
                    job=stage.job.id,
                    source_kind=kind,
                    transfer=transfer,
                    source=source.model_dump(),
                    recipe_hash=content_hash(source),
                    color_policy=RenderColorPolicy(
                        working_space="srgb",
                        working_transfer="linear",
                        compositing_domain="linear",
                        linear_light_required=True,
                        output=ColorMetadata(
                            primaries="bt709",
                            transfer="srgb",
                            matrix="rgb",
                            range="full",
                            pixel_format="rgba",
                            alpha="straight",
                        ),
                    ).model_dump(mode="json")
                    if recipe
                    else None,
                    versions=versions,
                    name=recipe.id if recipe else "acquired" if external else source.filename,
                    folder=recipe.folder if recipe else "Graphics",
                    created=now(),
                    parents=parents,
                    assets=assets,
                    reproducible=bool(recipe),
                    permission="unknown",
                    attempt=n,
                    resource_estimate_bytes=budget,
                    worker=stage.telemetry,
                    peak_scratch_bytes=stage.peak_scratch_bytes,
                    elapsed=time.monotonic() - start,
                    **result,
                )
                key = content_hash(data)
                folder = self.attempt_dir(key)
                self.paths.ensure_directory(folder)
                for item in assets.values():
                    stage.check()
                    file = item["file"]
                    self.paths.write_bytes(
                        folder / file, self.bytes(stage.path / file, item["sha256"])
                    )
                self.paths.write_json(folder / "manifest.json", data)
                self.jobs.succeed(
                    stage.job.id, stage.job.owner_token, artifacts=[{"candidate": key}]
                )
                self.paths.write_json(slot, dict(**trial, candidate=key), overwrite=True)
                return dict(
                    candidate=key,
                    directory=str(folder),
                    preview=str(folder / "preview.png"),
                    sha256=assets["original"]["sha256"],
                    dimensions=[w, h],
                    elapsed=data["elapsed"],
                )
            finally:
                self.paths.delete_regenerable(stage.path)
