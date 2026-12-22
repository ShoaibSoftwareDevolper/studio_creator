"""Durable content-addressed evidence. Database completion gates every manifest."""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

from personalstudio.assets.service import Library
from personalstudio.core.hashing import content_hash, hash_file
from personalstudio.core.serialization import canonical_json_bytes as encode
from personalstudio.intelligence.clock import validate_clock
from personalstudio.intelligence.models import AnalysisError, Recipe
from personalstudio.intelligence.source import pinned
from personalstudio.storage.jobs import JobState

from . import providers
from .recipe import MaskPlan

BASE = Path(".state/masks")
MIB = 1024**2


def require(ok, message):
    if not ok:
        raise AnalysisError("MASK_INVALID", message)


def digest(value):
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "Expected SHA-256")
    return value


def read(paths, path, sha=None, limit=12 * MIB):
    with pinned(paths, path, sha, max_bytes=limit) as (fd, _):
        return os.pread(fd, limit, 0)


def blob(paths, sha):
    data = read(paths, BASE / "png" / (digest(sha) + ".png"), sha)
    require(data.startswith(b"\x89PNG\r\n\x1a\n"), "Expected PNG")
    return data


def put(paths, path, data):
    if paths.read_path(path).exists():
        read(paths, path, hashlib.sha256(data).hexdigest())
    else:
        paths.write_bytes(path, data)


def validate(doc):
    plan = MaskPlan.model_validate_json(encode(doc["identity"]["plan"]))
    rows = doc["rows"]
    require(
        len(rows) == plan.frames and doc["clock"] == validate_clock([r["clock"] for r in rows]),
        "Incomplete derivative",
    )
    w, h = doc["dimensions"]
    require(16 <= min(w, h) and w * h <= 2073600, "Invalid dimensions")
    for i, r in enumerate(rows):
        require(
            r["clock"]["index"] == plan.start + i and set(r["hashes"]) == {"rgb", "raw", "mask"},
            "Missing frame",
        )
        for sha in r["hashes"].values():
            digest(sha)
    return plan


def inspect(lib, revision, full=True):
    doc = json.loads(
        read(lib.paths, BASE / "manifests" / (digest(revision) + ".json"), revision, 2 * MIB)
    )
    validate(doc)
    job = lib.jobs.get(doc["job"])
    require(
        job.kind == "mask"
        and job.state == JobState.SUCCEEDED
        and job.input_identity == {"key": content_hash(doc["identity"])},
        "Incomplete or mismatched mask job",
    )
    if job.artifacts:
        require(job.artifacts == [dict(revision=revision)], "Job output hash mismatch")
    if full:
        for sha in {v for r in doc["rows"] for v in r["hashes"].values()}:
            data = blob(lib.paths, sha)
            require(
                [int.from_bytes(data[n : n + 4], "big") for n in (16, 20)] == doc["dimensions"],
                "Changed PNG size",
            )
    return doc


def identity(paths, plan, source):
    caps = providers.capabilities(paths)
    which = "pphumanseg-2023mar" if plan.provider == "person" else "opencv"
    info = caps["providers"][which]
    require(info["available"], ", ".join(info["reasons"]))
    modules = Path(__file__).parent
    return dict(
        plan=plan.model_dump(mode="json"),
        source=source,
        provider=which,
        versions=caps["versions"],
        model=providers.SHA if which != "opencv" else None,
        implementation=content_hash(
            {
                n.name: hash_file(n)
                for n in [
                    modules / f
                    for f in ("worker.py", "providers.py", "recipe.py", "vision.py", "store.py")
                ]
            }
        ),
        coordinates="display-pixel centers, x right/y down",
        proxy=[1, 1],
        color="decoder RGB8 assumed sRGB, uncalibrated",
    )


def analyze(root, source, plan, *, event=None, force=False, dry=False, config=None):
    lib = Library(root, config=config)
    paths = lib.paths
    ext = Path(source).suffix.lower()
    require(
        ext in (".png", ".jpg", ".jpeg", ".webm", ".mp4", ".mov", ".mkv"),
        "Expected local image or movie",
    )
    still = ext in (".png", ".jpg", ".jpeg")
    with pinned(paths, source, max_bytes=100000000) as (fd, sha):
        ident = identity(paths, plan, sha)
        key = content_hash(ident)
        if plan.parent:
            prior = inspect(lib, plan.parent, False)["identity"]
            require(
                prior["source"] == sha
                and all(prior["plan"][k] == ident["plan"][k] for k in ("start", "frames")),
                "Correction conflict: source or interval changed",
            )
        estimate = dict(estimated_peak_bytes=640 * MIB, estimated_scratch_bytes=1000000000)
        if dry:
            return dict(key=key, identity=ident, **estimate)
        cached = BASE / "completed" / (key + ".json")
        if not force and paths.read_path(cached).exists():
            rev = json.loads(read(paths, cached, limit=512))
            doc = inspect(lib, rev)
            require(doc["identity"] == ident, "Stale cache")
            return dict(revision=rev, job=doc["job"], cache_hit=True)
        lib.monitor.admit(**estimate).require()
        with lib.operation(
            "mask", dict(key=key), Recipe(timeout=600, scratch_bytes=1000000000), event
        ) as stage:
            try:
                lib.monitor.admit(**estimate).require()
                paths.write_json(stage.path / "plan.json", plan)
                if plan.provider == "person":
                    paths.write_bytes(stage.path / "model.onnx", providers.model(paths))
                result = stage.run(
                    [
                        sys.executable,
                        "-m",
                        "personalstudio.masking.worker",
                        str(fd),
                        "still" if still else "movie",
                    ],
                    pass_fds=(fd,),
                    label=plan.provider,
                    check=False,
                )
                error = stage.path / "failure.json"
                if result.returncode:
                    raise AnalysisError(
                        "MASK_WORKER",
                        json.loads(read(paths, error, limit=1024))
                        if error.exists()
                        else "Worker failed",
                    )
                doc, metrics = json.loads(read(paths, stage.path / "finished.json", limit=2 * MIB))
                doc.update(identity=ident, job=stage.job.id, still=still)
                validate(doc)
                require(identity(paths, plan, sha) == ident, "Provider changed during analysis")
                with pinned(paths, source, sha, max_bytes=100000000):
                    pass
                total = new = 0
                for i, row in enumerate(doc["rows"]):
                    if i % 8 == 0:
                        stage.check()
                    for kind, signature in row["hashes"].items():
                        data = read(paths, stage.path / f"{i}-{kind}.png", signature)
                        dest = BASE / "png" / (signature + ".png")
                        total += len(data)
                        if not paths.read_path(dest).exists():
                            new += len(data)
                        put(paths, dest, data)
                stage.check()
                rev = hashlib.sha256(encode(doc)).hexdigest()
                dest = BASE / "manifests" / (rev + ".json")
                paths.write_bytes(dest, encode(doc))
                report = dict(
                    revision=rev,
                    job=stage.job.id,
                    cache_hit=False,
                    times=metrics,
                    workers=stage.telemetry,
                    scratch=stage.peak_scratch_bytes,
                    bytes=total,
                    new_bytes=new,
                    frames=len(doc["rows"]),
                    dimensions=doc["dimensions"],
                )
                paths.write_json(BASE / "reports" / (rev + ".json"), report)
                stage.check()
                lib.jobs.succeed(
                    stage.job.id, stage.job.owner_token, artifacts=[dict(revision=rev)]
                )
                paths.write_json(cached, rev, overwrite=True)
                return report
            finally:
                paths.delete_regenerable(stage.path)
