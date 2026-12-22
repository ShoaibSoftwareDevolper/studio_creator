"""Agent-supplied evidence, no scraping or automatic provider selection."""

from datetime import datetime
from typing import Literal

from pydantic import Field, model_validator

from personalstudio.acquisition.network import validate_url
from personalstudio.assets.models import Model, Tags, Text, safe
from personalstudio.core.errors import StudioError
from personalstudio.core.hashing import content_hash
from personalstudio.media.contracts import Sha256

from .models import Name, ensure


class Candidate(Model):
    schema_version: Literal[1] = 1
    requirement_id: Sha256
    provider: Text
    title: Text
    creator: Text | None = None
    source: Text
    download: Text | None = None
    preview: Text | None = None
    media: Literal["image", "font", "material", "video", "audio", "model"] = "image"
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)
    size: int | None = Field(default=None, gt=0)
    license: Text | None = None
    license_version: Text | None = None
    terms: Text | None = None
    retrieved: Text
    relevance: Text
    restrictions: Text
    tags: Tags = []
    cost: Literal["unknown", "free", "paid"] = "unknown"
    status: Literal["candidate", "preview_inspected"] = "candidate"
    authorized: bool = False

    @model_validator(mode="after")
    def check(self):
        if not datetime.fromisoformat(self.retrieved).tzinfo:
            raise ValueError("timezone required")
        for u in [self.source, self.download, self.preview]:
            if not u:
                continue
            try:
                p = validate_url(u)
            except StudioError:
                raise ValueError("public HTTPS only") from None
            if (
                p.scheme != "https"
                or not p.hostname
                or "." not in p.hostname
                or p.hostname.endswith((".local", ".internal", ".localhost"))
                or any(
                    k in u.lower()
                    for k in (
                        "?",
                        "#",
                        "%",
                        "@",
                        "\\",
                        "token",
                        "secret",
                        "signature",
                        "credential",
                        "..",
                        "=",
                    )
                )
            ):
                raise ValueError("only direct stable https links")
        for v in [
            self.provider,
            self.title,
            self.creator,
            self.license,
            self.terms,
            self.relevance,
            self.restrictions,
            self.license_version,
            *self.tags,
        ]:
            if v and (safe(v) != v or "://" in v or "?" in v and "=" in v):
                raise ValueError("sensitive metadata")
        return self

    def original(self):
        ensure(
            self.authorized
            and self.license
            and self.terms
            and self.cost == "free"
            and self.media == "image"
            and self.download
            and self.preview
            and self.download != self.preview
            and self.status == "preview_inspected",
            "PERMISSION_REQUIRED",
            "Review preview, source terms and authorized free original first",
        )
        ensure(not self.size or self.size <= 32 * 1024**2, "LIMIT_EXCEEDED")
        return self.download


class Candidates(Model):
    items: list[Candidate] = Field(min_length=1, max_length=12)


class ProviderResult(Model):
    provider: Literal["codex", "antigravity", "manual", "local", "external"]
    model: Text | None = None
    prompt: str = Field(min_length=1, max_length=4096)
    filename: Name
    sha256: Sha256
    permission: Text
    reproducible: Literal[False] = False

    @model_validator(mode="after")
    def plain(self):
        from .models import public_notes

        if self.permission.lower().strip() in ("restricted", "denied"):
            raise ValueError("Provider permission denied")
        public_notes(self.model_dump())
        return self


def capabilities():
    return dict(
        skia="AVAILABLE_NOW",
        codex="AVAILABLE_BUT_UNVERIFIED",
        antigravity="AVAILABLE_BUT_UNVERIFIED",
        manual="AVAILABLE_NOW",
        local="PLANNED_FUTURE",
        external="APPROVAL_REQUIRED",
        direct_native_cli="UNAVAILABLE",
        note="Agent handoff only. Recheck generation availability in the actual session.",
    )


def shortlist(plan, items):
    q = plan.requirement
    results = []
    for c in items.items:
        ensure(c.requirement_id == plan.requirement_id, "REQUIREMENT_INVALID")
        constraints = []
        if (c.width or 0) < (q.min_width or 1) or (c.height or 0) < (q.min_height or 1):
            constraints.append("resolution insufficient or unknown")
        if not c.authorized or not c.terms or c.cost != "free":
            constraints.append("permission or cost unresolved")
        if c.status != "preview_inspected":
            constraints.append("inspect preview")
        if c.media != "image" or not c.download or c.download == c.preview:
            constraints.append("no qualified original link")
        if c.size and c.size > 32 * 1024**2:
            constraints.append("over download limit")
        useful = None
        if c.width and c.height and q.min_width and q.min_height:
            ratio = q.min_width / q.min_height
            useful = [min(c.width, int(c.height * ratio)), min(c.height, int(c.width / ratio))]
            if useful[0] < plan.useful_width or useful[1] < plan.useful_height:
                constraints.append("reported crop below useful area")
        results.append(
            dict(
                id=content_hash(c),
                candidate=c.model_dump(),
                issues=constraints,
                ratio=c.width / c.height if c.height and c.width else None,
                possible_cover_crop=useful,
                alpha="unknown",
                alpha_required=q.transparent,
                dimensions="reported only",
            )
        )
    return dict(
        queries=[
            f"{q.query} {q.purpose} {q.composition or ''} {term}".strip()
            for term in (q.prefer[:3] or ["high resolution texture", "editorial photograph"])
        ],
        results=results,
    )
