"""Lexical recall with deterministic scope-local ranking. No inferred subject labels."""

import heapq
import math
import re
import unicodedata
from fractions import Fraction

from .models import AssetError, Requirement


def words(value):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFC", value).lower())


def tags(r):
    x = r.extraction
    return {
        "EXTRACTED_METADATA": [
            x.category,
            x.format,
            *words(r.path),
            *x.metadata.get("supplied", {}).values(),
        ],
        "MEASURED": x.measured,
        **{k: v.tags for k, v in r.annotations.items()},
    }


def document(r):
    m = r.extraction.metadata
    fields = [t for group in tags(r).values() for t in group]
    fields.extend(
        m.get(k) for k in ("family", "subfamily", "full", "postscript", "codec", "audio_codec")
    )
    for link in r.acquired:
        fields.extend([link.creator, link.license])
    for a in r.annotations.values():
        fields.extend([a.creator, a.license, a.description, a.notes, *a.preferred, *a.collections])
    return " ".join(words(" ".join(filter(None, fields))))


def missing_chars(r, chars):
    ranges = r.extraction.metadata.get("cmap", [])
    return [
        f"U+{ord(c):04X}"
        for c in dict.fromkeys(chars)
        if not any(a <= ord(c) <= b for a, b in ranges)
    ]


def failures(r, q):
    x = r.extraction
    m = x.metadata
    owner = r.annotations.get("USER_AUTHORED")
    if q.scopes and r.scope not in q.scopes:
        yield "scope"
    for field, value in (
        ("category", x.category),
        ("font_family", m.get("family")),
        ("font_weight", m.get("weight")),
        ("width_class", m.get("width_class")),
        ("availability", r.availability),
        ("validation", x.validation),
        ("transparent", m.get("transparent")),
        ("permission", r.permission),
        ("acquired", bool(r.acquired)),
        ("favorite", bool(owner and owner.favorite)),
    ):
        if getattr(q, field) is not None and getattr(q, field) != value:
            yield field
    for field, key in (
        ("min_width", "width"),
        ("min_height", "height"),
        ("min_seconds", "seconds"),
        ("max_seconds", "seconds"),
    ):
        v = getattr(q, field)
        if v is not None and (
            key not in m or (m[key] > v if field.startswith("max") else m[key] < v)
        ):
            yield field
    if q.filename and q.filename.casefold() not in r.filename.casefold():
        yield "filename"
    if q.tags and not {s.casefold() for s in q.tags} <= {
        t.casefold() for group in tags(r).values() for t in group
    }:
        yield "tags"
    if q.aspect and q.aspect not in x.measured:
        yield "aspect"
    if q.ratio and ("ratio" not in m or Fraction(q.ratio) != Fraction(m["ratio"])):
        yield "ratio"
    if q.font_styles and (x.category != "font" or not set(q.font_styles) <= set(x.measured)):
        yield "font_styles"
    if q.characters and (
        x.category != "font" or not m.get("cmap") or missing_chars(r, q.characters)
    ):
        yield "characters"


def brief(r):
    x = r.extraction
    return dict(
        catalog_id=r.catalog_id,
        sha256=r.sha256,
        path=r.path,
        scope=r.scope,
        category=x.category,
        format=x.format,
        availability=r.availability,
        validation=x.validation,
        permission=r.permission,
        preview=x.preview.model_dump() if x.preview else None,
        limitations=x.limitations,
        metadata={
            k: v
            for k, v in x.metadata.items()
            if k in ("width", "height", "seconds", "transparent", "family", "weight", "supplied")
        },
    )


def rgb(value):
    return bytes.fromhex(value[1:])


def query_words(q):
    tokens = words(q.query)
    if (q.query and not tokens) or len(tokens) > 16:
        raise AssetError("SEARCH_INVALID", "Supply 1–16 literal search words")
    return tokens


def search(lib, q: Requirement, *, limit=12, offset=0, selection=False):
    if not 1 <= limit <= 50 or not 0 <= offset <= 1000:
        raise AssetError("SEARCH_INVALID", "Use a page of 1–50 and offset 0–1000")
    tokens = query_words(q)
    excluded = {}
    count = 0
    hard = list(
        q.model_dump(
            exclude_defaults=True,
            exclude_none=True,
            exclude={"purpose", "prefer", "color", "motion", "creation_method", "composition"},
        )
    )
    if q.availability and "availability" not in hard:
        hard.append("availability")

    def stream():
        nonlocal count
        for r in lib.records(tokens=tokens, scopes=q.scopes):
            errors = list(failures(r, q))
            if selection and r.permission in ("denied", "restricted"):
                errors.append("usage_block")
            if errors:
                for key in errors:
                    excluded[key] = excluded.get(key, 0) + 1
                continue
            count += 1
            terms = document(r).split()
            matched = [v for v in q.prefer if words(v) and set(words(v)) <= set(terms)]
            score = 10 * len(matched) + sum(
                min(3, terms.count(t)) + 2 * (t in words(r.filename)) for t in tokens
            )
            unknown = ["creative suitability"]
            if r.permission == "unknown":
                unknown.append("permission")
            if q.color:
                palette = r.extraction.metadata.get("visual", {}).get("palette", [])
                if palette:
                    distance = min(math.dist(rgb(q.color), rgb(c)) for c in palette)
                    score += round(5 * (1 - distance / 442), 3)
                    matched.append(f"RGB palette distance {distance:.1f}")
                else:
                    unknown.append("palette")
            yield (
                -score,
                r.path,
                dict(
                    **brief(r),
                    matched=hard,
                    preferences=matched,
                    unknown=unknown,
                    rank_points=score,
                    review="inspect original and permissions before use",
                ),
            )

    results = [t[-1] for t in heapq.nsmallest(offset + limit, stream())][offset:]
    return dict(
        results=results,
        total=count,
        excluded_after_text=excluded,
        backend="fts5" if lib.fts else "bounded literal prefixes",
        missing=None
        if count
        else dict(
            requirement=q.model_dump(),
            reason="No indexed match within requested scope and constraints",
            coverage={
                d: v for d, v in lib.status().items() if not q.scopes or d.split(":")[0] in q.scopes
            },
            external_research="requires separate decision",
        ),
    )


def similar(lib, catalog_id, limit=12):
    if not 1 <= limit <= 50:
        raise AssetError("SEARCH_INVALID", "Limit must be 1–50")
    source = lib.get(catalog_id)
    a = source.extraction.metadata.get("visual")
    if not a or source.availability != "available":
        raise AssetError("FORMAT_UNSUPPORTED", "Choose an available qualified raster")

    def candidates():
        for r in lib.records():
            b = r.extraction.metadata.get("visual")
            if r.catalog_id == catalog_id or r.availability != "available" or not b:
                continue
            bits = (int(a["phash"], 16) ^ int(b["phash"], 16)).bit_count()
            tv = (
                sum(abs(x - y) for x, y in zip(a["histogram"], b["histogram"], strict=True)) / 32768
            )
            distance = round(0.75 * bits / 63 + 0.25 * tv, 6)
            yield (
                distance,
                r.path,
                dict(
                    **brief(r),
                    distance=distance,
                    hamming=bits,
                    histogram_distance=tv,
                    exact=r.sha256 == source.sha256,
                    near=distance <= 0.16,
                ),
            )

    return dict(
        evidence="approximate visual similarity only",
        results=[v[-1] for v in heapq.nsmallest(limit, candidates())],
    )
