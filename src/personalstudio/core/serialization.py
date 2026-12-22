"""PersonalStudio canonical JSON v1; not a claim of RFC 8785 conformance."""

from __future__ import annotations

import json
import math
from enum import Enum
from fractions import Fraction
from typing import Any

from pydantic import BaseModel

from personalstudio.core.errors import SerializationError

CANONICALIZATION_VERSION = "personalstudio-json-v1"


def _normalize(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return _normalize(value.model_dump(mode="json", exclude_none=False))
    if isinstance(value, Fraction):
        return {"num": str(value.numerator), "den": str(value.denominator)}
    if isinstance(value, Enum):
        return _normalize(value.value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SerializationError("NaN and infinity are not valid canonical values")
        return 0.0 if value == 0 else value
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise SerializationError("Canonical object keys must be strings")
        return {key: _normalize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize(item) for item in value]
    raise SerializationError(
        "Unsupported canonical data type", details={"type": type(value).__name__}
    )


def canonical_json_bytes(value: Any) -> bytes:
    """Sorted keys, compact UTF-8, explicit nulls; preserve Unicode codepoints/list order."""
    try:
        return json.dumps(
            _normalize(value),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (ValueError, TypeError, UnicodeError, RecursionError) as exc:
        raise SerializationError("Cannot serialize canonical JSON", operation="serialize") from exc


def canonical_json(value: Any) -> str:
    return canonical_json_bytes(value).decode("utf-8")


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise SerializationError("Duplicate JSON object key", details={"key": key})
        result[key] = value
    return result


def loads_json(text: str | bytes) -> Any:
    """Reject duplicate keys and non-standard numeric constants at every JSON boundary."""

    def invalid_constant(_value):
        raise SerializationError("Non-finite JSON numbers are not accepted")

    try:
        result = json.loads(text, object_pairs_hook=_pairs, parse_constant=invalid_constant)
        _normalize(result)  # Also reject overflowed exponent literals such as 1e999.
        return result
    except (ValueError, TypeError, UnicodeError, RecursionError) as exc:
        raise SerializationError("Invalid JSON document", operation="parse") from exc
