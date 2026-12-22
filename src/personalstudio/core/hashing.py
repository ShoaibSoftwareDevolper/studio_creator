"""SHA-256 identities with explicit versioned preimages and streaming file IO."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from personalstudio.core.errors import SerializationError
from personalstudio.core.serialization import CANONICALIZATION_VERSION, canonical_json_bytes


def hash_file(path: str | Path, *, chunk_size: int = 1_048_576) -> str:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def content_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def cache_key(identity: dict[str, Any]) -> str:
    return content_hash(
        {
            "namespace": "personalstudio-cache-v1",
            "canonicalization": CANONICALIZATION_VERSION,
            "identity": identity,
        }
    )


_REVISION_METADATA = frozenset(
    {
        "revision_id",
        "approval",
        "approvals",
        "status",
        "created_at",
        "updated_at",
        "operational",
        "logs",
    }
)


def revision_payload(revision: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(revision, dict) or type(revision.get("schema_version")) is not int:
        raise SerializationError("Revision identity requires an integer schema_version")
    return {k: v for k, v in revision.items() if k not in _REVISION_METADATA}


def revision_hash(revision: dict[str, Any]) -> str:
    """Only root operational fields are excluded; nested creative status remains content."""
    return content_hash(
        {
            "namespace": "personalstudio-revision-v1",
            "canonicalization": CANONICALIZATION_VERSION,
            "payload": revision_payload(revision),
        }
    )
