"""Narrow original writer. Persist validated lineage before exclusively publishing bytes."""

import time

from personalstudio.acquisition.organization import locked
from personalstudio.assets.lineage import manifest_path, verify_lineage
from personalstudio.assets.models import Annotation, catalog, location
from personalstudio.assets.search import query_words, words
from personalstudio.core.atomic import atomic_write_bytes
from personalstudio.core.hashing import content_hash
from personalstudio.intelligence.models import Recipe as StageLimits
from personalstudio.intelligence.source import pinned

from .models import Review, ensure


def destination(root, attempt, review):
    body = dict(schema_version=1, attempt=attempt, review=review.model_dump())
    folder = root.path
    external = attempt["source_kind"] == "external"
    if external:
        folder /= "Downloaded"
    else:
        folder = folder / "Generated" / attempt["folder"]
    body["directory"] = str(folder)
    key = content_hash(body)
    ext = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}[attempt["assets"]["original"]["format"]]
    target = folder / f"ps8-{attempt['name']}-{key}.{ext}"
    return target, dict(path=str(target), generation_id=key, body=body)


def publish(service, key, event=None):
    started = time.monotonic()
    record = service.inspect_candidate(key)
    review = Review.model_validate(record["review"]) if record.get("review") else None
    ensure(
        review and review.candidate == key and review.verdict.startswith("accept_"),
        "REVIEW_INCOMPLETE",
        "Inspect the candidate and record its disposition",
    )
    data = record["attempt"]
    plan = service.read_plan(data["plan_id"])
    ensure(plan.model_dump() == data["plan"], "LINEAGE_INVALID")
    q = plan.requirement
    ensure(
        {s.casefold() for s in q.tags} <= {s.casefold() for s in review.tags}
        and all(any(w.startswith(t) for w in words(" ".join(review.tags))) for t in query_words(q)),
        "REQUIREMENT_INVALID",
        "Confirm the required terms as observed tags or leave unresolved",
    )
    path, manifest = destination(service.output, data, review)
    generation = manifest["generation_id"]
    evidence = data["assets"]["original"]
    sha = evidence["sha256"]
    original = service.attempt_dir(key) / evidence["file"]
    with service.operation("create-publish", {"candidate": key}, StageLimits(), event) as stage:
        try:
            service.check_parents(data)
            with locked(service.paths):
                stage.check()
                target = service.paths.read_path(path)
                meta = manifest_path(generation)
                exists = service.paths.read_path(meta).exists()
                if exists:
                    ensure(service.read_json(meta) == manifest, "LINEAGE_INVALID")
                else:
                    ensure(not target.exists(), "PUBLICATION_FAILED", "Reserved name collision")
                    service.paths.ensure_directory(meta.parent)
                    service.paths.write_json(meta, manifest)
                if not target.exists():
                    payload = service.bytes(original, sha)
                    stage.check()
                    atomic_write_bytes(target, payload, overwrite=False)
                with pinned(service.paths, target, sha, max_bytes=32 * 1024**2):
                    ensure(
                        verify_lineage(service, path, sha, plan.domain) == generation,
                        "LINEAGE_INVALID",
                    )
            service.jobs.succeed(stage.job.id, stage.job.owner_token)
        finally:
            service.paths.delete_regenerable(stage.path)
    written = time.monotonic()
    service.scan(target=str(path), event=event)
    root = service.output
    cid = catalog(location(root.scope, root.client, root.project, path), sha)
    r = service.get(cid)
    ensure(
        r.lineage == generation and r.extraction.validation == "qualified" and r.extraction.preview,
        "LINEAGE_INVALID",
    )
    note = Annotation(
        origin="AGENT_OBSERVED",
        tags=review.tags,
        notes=review.observations,
        generation=generation,
        review="selected",
    )
    prior = r.annotations.get(note.origin)
    if prior is None:
        service.annotate(cid, note)
    binding = service.prepare(cid, data["name"], q)
    return dict(
        generation_id=generation,
        path=str(path),
        sha256=sha,
        catalog_id=cid,
        proposed=binding.model_dump(mode="json"),
        publish_seconds=written - started,
        registration_seconds=time.monotonic() - written,
    )
