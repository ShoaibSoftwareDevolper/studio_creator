"""Read-only verification of the reserved creation publication namespace."""

import re
from pathlib import Path

from personalstudio.core.errors import StudioError
from personalstudio.core.hashing import content_hash

from .models import AssetError


def manifest_path(key):
    return Path(".state/creation-manifests") / key[:2] / (key + ".json")


def verify_lineage(service, path, sha, domain=None):
    match = re.fullmatch(
        r"ps8-[a-z][a-z0-9-]{0,39}-([0-9a-f]{64})\.(png|jpg|webp)", Path(path).name
    )
    if not match:
        return None
    key = match[1]
    try:
        doc = service.read_json(manifest_path(key))
        body = doc["body"]
        attempt = body["attempt"]
        if (
            doc["path"] == str(path)
            and body["directory"] == str(Path(path).parent)
            and Path(path).name == f"ps8-{attempt['name']}-{key}.{match[2]}"
            and match[2]
            == {"JPEG": "jpg", "WEBP": "webp", "PNG": "png"}[
                attempt["assets"]["original"]["format"]
            ]
            and doc["generation_id"] == key == content_hash(body)
            and body["schema_version"] == 1
            and attempt["assets"]["original"]["sha256"] == sha
            and (domain is None or attempt["plan"]["domain"] == domain)
            and content_hash(attempt) == body["review"]["candidate"]
            and body["review"]["verdict"] in ("accept_candidate", "accept_fixture")
        ):
            return key
    except (StudioError, OSError, KeyError, TypeError):
        pass
    raise AssetError(
        "LINEAGE_INVALID",
        "Missing or changed creation manifest or original. Recover the authorized publication.",
    )
