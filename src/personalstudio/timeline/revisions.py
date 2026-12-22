"""One protected envelope per revision. The local organization lock serializes CAS."""

import os
import re
import uuid
from pathlib import Path

from pydantic import ValidationError

from personalstudio.acquisition.models import now
from personalstudio.acquisition.organization import locked
from personalstudio.core.atomic import atomic_write_bytes, directory_fd
from personalstudio.core.errors import StudioError
from personalstudio.core.hashing import content_hash, revision_hash
from personalstudio.core.serialization import canonical_json_bytes as encode
from personalstudio.core.serialization import loads_json
from personalstudio.core.timebase import ContractModel
from personalstudio.intelligence.service import Intelligence
from personalstudio.intelligence.source import pinned
from personalstudio.media.contracts import Sha256
from personalstudio.scene.models import Version

from .edits import Batch, Plan, apply
from .models import PROFILES, Approval, Manifest, Timeline, TimelineError, require
from .projections import diff, project
from .sources import bind, map_frame, verify_sources
from .validation import validate


class Snapshot(ContractModel):
    manifest: Manifest
    timeline: Timeline


class Head(ContractModel):
    schema_version: Version
    revision: Sha256
    parent: Sha256 | None


def parse(model, data):
    require(len(data) <= 1048576, "TIMELINE_LIMIT_EXCEEDED", "input")
    try:
        obj = loads_json(data)
        if isinstance(obj, dict) and "schema_version" in obj:
            require(
                type(obj["schema_version"]) is int and obj["schema_version"] == 1,
                "TIMELINE_SCHEMA_UNSUPPORTED",
                "schema_version",
            )
        return model.model_validate_json(data)
    except ValidationError as exc:
        issue = exc.errors(include_input=False, include_context=False)[0]
        raise TimelineError(
            "TIMELINE_VALIDATION_FAILED",
            "Invalid typed document",
            field=list(issue["loc"]),
            reason=issue["type"],
        ) from exc


def snapshot(t):
    validate(t)
    rev = revision_hash(t.model_dump(mode="json"))
    return Snapshot(
        manifest=Manifest(
            schema_version=1,
            revision=rev,
            project_id=t.project_id,
            timeline_id=t.timeline_id,
            parent=t.parent,
            document_sha256=content_hash(t),
        ),
        timeline=t,
    )


class Store:
    def __init__(self, root, client, project, *, config=None):
        self.media = Intelligence(root, config=config)
        self.paths = self.media.paths
        self.p = self.media.project(client, project)
        self.base = self.paths.read_path(Path(self.p.path) / "Project")
        self.revisions = self.base / "Revisions"
        self.head_path = self.base / "Timeline/head.json"
        self.intent = self.base / "Timeline/pending.json"

    def read(self, file):
        with pinned(self.paths, file, max_bytes=1048576) as (fd, _):
            data = os.read(fd, 1048577)
        require(len(data) <= 1048576, "TIMELINE_LIMIT_EXCEEDED", "input")
        return data

    def _typed(self, path, model):
        try:
            data = self.read(path)
            value = parse(model, data)
            require(encode(value) == data, "REVISION_INTEGRITY_FAILED", "canonical encoding")
            return value
        except (StudioError, ValueError, OSError) as e:
            raise TimelineError(
                "REVISION_INTEGRITY_FAILED",
                "Missing, corrupt or unsafe revision metadata",
                record=model.__name__,
            ) from e

    def _file(self, revision):
        require(
            isinstance(revision, str) and re.fullmatch("[0-9a-f]{64}", revision),
            "REVISION_INTEGRITY_FAILED",
            "revision",
        )
        return self.revisions / (revision + ".json")

    def _load(self, revision):
        x = self._typed(self._file(revision), Snapshot)
        require(
            x.manifest.revision == revision
            and snapshot(x.timeline) == x
            and x.timeline.client_id == self.p.client_id
            and x.timeline.project_id == self.p.id,
            "REVISION_INTEGRITY_FAILED",
            revision,
        )
        return x

    def _head(self):
        if not self.paths.read_path(self.head_path).exists():
            return None
        return self._typed(self.head_path, Head).revision

    def _advance(self, ptr):
        self.paths.write_bytes(self.head_path, encode(ptr), overwrite=True)

    def _recover(self):
        current = self._head()
        if self.paths.read_path(self.intent).exists():
            ptr = self._typed(self.intent, Head)
            if current == ptr.revision:
                require(
                    ptr == self._typed(self.head_path, Head)
                    and ptr.parent == self._load(current).manifest.parent,
                    "REVISION_INTEGRITY_FAILED",
                    "head",
                )
            if current != ptr.revision:
                require(current == ptr.parent, "REVISION_CONFLICT", "recovery")
                child = self._load(ptr.revision)
                require(child.manifest.parent == current, "REVISION_INTEGRITY_FAILED", "pending")
                if current:
                    require(
                        self._load(current).manifest.timeline_id == child.manifest.timeline_id,
                        "REVISION_INTEGRITY_FAILED",
                        "timeline",
                    )
                self._advance(ptr)
                current = ptr.revision
        elif current:
            raise TimelineError("REVISION_INTEGRITY_FAILED", "Missing durable head intent")
        return current

    def recover(self):
        with locked(self.paths):
            return self._recover()

    def _publish(self, t, expected):
        require(
            t.parent == expected and self._head() == expected, "REVISION_CONFLICT", "expected_head"
        )
        require(
            (t.project_id, t.client_id) == (self.p.id, self.p.client_id),
            "SOURCE_BINDING_MISMATCH",
            "project",
        )
        x = snapshot(t)
        verify_sources(self.media, self.p, t, publishing=True)
        self.media.monitor.admit(
            estimated_peak_bytes=32 * 1024**2, estimated_scratch_bytes=3 * 1048576
        ).require()
        destination = self._file(x.manifest.revision)
        # Narrow authority over a derived project folder and a computed hash only.
        with directory_fd(self.revisions, create=True) as parent:
            os.fsync(parent)
        if self.paths.read_path(destination).exists():
            require(
                self._load(x.manifest.revision) == x,
                "REVISION_INTEGRITY_FAILED",
                "orphan collision",
            )
        else:
            atomic_write_bytes(destination, encode(x), overwrite=False)
        with directory_fd(self.base) as parent:
            os.fsync(parent)
        ptr = Head(schema_version=1, revision=x.manifest.revision, parent=expected)
        self.paths.ensure_directory(self.intent.parent)
        with directory_fd(self.base) as parent:
            os.fsync(parent)
        self.paths.write_bytes(self.intent, encode(ptr), overwrite=True)
        self._advance(ptr)
        return x

    def _edit(self, t, ops):
        return apply(t, ops, lambda o: bind(self.media, self.p, o.id, o.manifest, o.kind))

    def create(self, plan: Plan):
        plan = parse(Plan, encode(plan))
        with locked(self.paths):
            require(self._recover() is None, "REVISION_CONFLICT", "already initialized")
            t = Timeline(
                schema_version=1,
                timeline_id=uuid.uuid4().hex,
                client_id=self.p.client_id,
                project_id=self.p.id,
                parent=None,
                settings=plan.settings,
                brief=plan.brief,
                storyboard=plan.storyboard,
            )
            return self._publish(self._edit(t, plan.operations), None)

    def apply(self, batch: Batch):
        batch = parse(Batch, encode(batch))
        with locked(self.paths):
            current = self._recover()
            require(
                current and current == batch.expected_head, "REVISION_CONFLICT", "expected_head"
            )
            old = self._load(current)
            updated = self._edit(
                old.timeline.model_copy(update=dict(parent=current)), batch.operations
            )
            changes = diff(old.timeline, updated)
            new = self._publish(updated, current)
            return {"manifest": new.manifest, "changes": changes}

    def _get(self, revision):
        current = self._recover()
        require(current, "TIMELINE_NOT_FOUND", "head")
        for _ in range(1024):
            x = self._load(current)
            if revision is None or revision == current:
                return x
            current = x.manifest.parent
            if not current:
                break
        raise TimelineError("TIMELINE_NOT_FOUND", "Revision outside reachable history window")

    def inspect_snapshot(self, revision=None):
        """Verify immutable history only. Live inputs may be missing during relink."""
        with locked(self.paths):
            return self._get(revision)

    def get(self, revision=None):
        x = self.inspect_snapshot(revision)
        verify_sources(self.media, self.p, x.timeline)
        return x

    def _approval(self, revision):
        file = self.revisions / "Approvals" / (revision + ".json")
        if not self.paths.read_path(file).exists():
            return None
        a = self._typed(file, Approval)
        require(
            a.revision == revision and a.project_id == self.p.id,
            "REVISION_INTEGRITY_FAILED",
            "approval",
        )
        return a

    def approve(self, revision, *, intent, declared_by):
        with locked(self.paths):
            x = self._get(revision)
            require(revision == self._head(), "REVISION_CONFLICT", "approval head")
            verify_sources(self.media, self.p, x.timeline, publishing=True)
            a = Approval(
                schema_version=1,
                revision=revision,
                project_id=self.p.id,
                intent=intent,
                declared_by=declared_by,
                recorded_at=now(),
            )
            require(self._approval(revision) is None, "REVISION_CONFLICT", "existing approval")
            for profile in PROFILES:
                project(x.timeline, x.manifest, a, profile)
            atomic_write_bytes(
                self.revisions / "Approvals" / (revision + ".json"), encode(a), overwrite=False
            )
            with directory_fd(self.revisions) as parent:
                os.fsync(parent)
            return a

    def history(self):
        with locked(self.paths):
            result = []
            rev = self._recover()
            while rev and len(result) < 1024:
                m = self._load(rev).manifest
                result.append(dict(manifest=m, approval=self._approval(rev)))
                rev = m.parent
            return dict(revisions=result, remaining_parent=rev)

    def projection(self, revision, profile):
        x = self.get(revision)
        approval = self._approval(revision)
        require(approval, "APPROVAL_REQUIRED", revision)
        return project(x.timeline, x.manifest, approval, profile)

    def mapping(self, clip, frame, revision=None):
        return map_frame(self.media, self.get(revision).timeline, clip, frame)
