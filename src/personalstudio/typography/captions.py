"""Exact, non-overlapping caption evidence independent of the presentation layer."""

from fractions import Fraction
from math import ceil
from typing import Literal

from pydantic import Field, model_validator

from personalstudio.core.timebase import ContractModel, FrameRange, Rational
from personalstudio.media.contracts import Identifier as ID
from personalstudio.media.contracts import Sha256
from personalstudio.scene.models import Accent, Version

from .errors import TypeFailure, require
from .unicode import boundaries, safe

q = Rational.from_fraction


class Interval(ContractModel):
    start: Rational
    end: Rational

    @model_validator(mode="after")
    def check_interval(self):
        if not 0 <= self.start.fraction < self.end.fraction <= 359999:
            raise ValueError("Invalid time")
        return self


class Word(Interval):
    first: int = Field(ge=0, lt=512)
    last: int = Field(gt=0, le=512)
    source_index: int = Field(ge=0, le=1000000)


class Cue(Interval):
    id: ID
    text: str = Field(min_length=1, max_length=512)
    speaker: ID | None = None
    words: tuple[Word, ...] = Field(default=(), max_length=100)
    correction: str | None = Field(default=None, max_length=500)
    style: ID = "caption"
    clipped: bool = False
    source_cue: ID | None = None
    clip: ID | None = None
    contributing: tuple[ID, ...] = Field(default=(), max_length=512, exclude_if=lambda v: not v)

    @model_validator(mode="after")
    def check_cue(self):
        plain(self.text)
        at = 0
        last = self.start.fraction
        edges = boundaries(self.text)
        for w in self.words:
            if not (
                at <= w.first < w.last <= len(self.text)
                and w.first in edges
                and w.last in edges
                and self.text[w.first : w.last].strip()
                and last <= w.start.fraction < w.end.fraction <= self.end.fraction
            ):
                raise ValueError("Invalid word")
            at = w.last
            last = w.end.fraction
        return self


def plain(text):
    import re

    safe(text)
    require(
        all(s.strip() for s in text.split("\n"))
        and not re.search(r"[<>]|(?:https?|file|data|javascript):|\{\\|&(?:#|[a-z]+;)", text, re.I),
        "CAPTION_FORMAT_INVALID",
    )


class Document(ContractModel):
    version: Version = 1
    id: ID
    language: ID
    transcript: Sha256
    media_id: str = Field(min_length=1, max_length=128)
    stream: int = Field(ge=0, le=1024)
    origin: Rational
    provenance: str = Field(min_length=1, max_length=2048)
    status: Literal["IMPORTED_UNVERIFIED", "HUMAN_REVIEWED", "AUTHORED", "ESTIMATED"]
    revision: Sha256 | None = None
    cues: tuple[Cue, ...] = Field(max_length=2000)

    @model_validator(mode="after")
    def ordered(self):
        if len({c.id for c in self.cues}) != len(self.cues) or any(
            a.end.fraction > b.start.fraction
            for a, b in zip(self.cues, self.cues[1:], strict=False)
        ):
            raise ValueError("Overlapping or duplicate cues")
        return self


def from_transcript(t):
    from hashlib import sha256

    cues = []
    for i, s in enumerate(t.segments):
        require(s.kind != "speech_candidate", "CAPTION_WORD_TIMING_UNVERIFIED")
        times = dict(start=s.start, end=s.end)
        words = (
            (Word(**times, first=0, last=len(s.text), source_index=i),) if s.kind == "word" else ()
        )
        cues.append(Cue(id=f"segment{i}", text=s.text, words=words, **times))
    return Document(
        id="imported",
        language=t.language or "und",
        transcript=sha256(t.model_dump_json().encode()).hexdigest(),
        media_id=t.media_id,
        stream=t.stream_index,
        origin=t.source_origin,
        provenance=t.provenance,
        status=t.status,
        cues=tuple(cues),
    )


def remap(doc, timeline, source, revision):
    """Intersect audible source-relative segments with validated, unit-speed timeline clips."""
    src = next((s for s in timeline.sources if s.id == source), None)
    require(
        doc.revision is None
        and src
        and src.kind == "audio"
        and src.media_id == doc.media_id
        and src.stream == doc.stream
        and src.origin == doc.origin,
        "CAPTION_MAPPING_UNSUPPORTED",
    )
    fps = timeline.settings.fps
    tracks = {
        t.id
        for t in timeline.tracks
        if t.enabled and not t.mute and t.role in ("dialogue", "voiceover")
    }
    result = []
    spans = []
    for clip in sorted(timeline.clips, key=lambda c: c.span.start):
        if clip.source != source or not clip.enabled or clip.track not in tracks:
            continue
        require(
            clip.playback == "forward_1x" and clip.audio is not None,
            "CAPTION_MAPPING_UNSUPPORTED",
            clip.id,
        )
        previous = spans[-1][-1] if spans else None
        if (
            previous
            and previous.track == clip.track
            and previous.span.end == clip.span.start
            and previous.source_out(fps) == clip.source_in.fraction
        ):
            spans[-1].append(clip)
        else:
            spans.append([clip])
    require(len(timeline.clips) * len(doc.cues) <= 2000000, "CAPTION_MAPPING_UNSUPPORTED")
    for sequence in spans:
        lo = sequence[0].source_in.fraction
        hi = sequence[-1].source_out(fps)
        shift = sequence[0].span.start / fps.fraction - lo
        for c in doc.cues:
            a, b = max(lo, c.start.fraction), min(hi, c.end.fraction)
            if a >= b:
                continue
            partial = a != c.start.fraction or b != c.end.fraction
            words = []
            for w in c.words:
                if a <= w.start.fraction and w.end.fraction <= b:
                    words.append(
                        w.model_copy(
                            update=dict(
                                start=q(w.start.fraction + shift), end=q(w.end.fraction + shift)
                            )
                        )
                    )
            text = c.text
            if partial and c.words:
                if not words:
                    continue
                first = words[0].first
                text = text[first : words[-1].last]
                words = [
                    w.model_copy(update=dict(first=w.first - first, last=w.last - first))
                    for w in words
                ]
            require(len(result) < 2000, "CAPTION_MAPPING_UNSUPPORTED")
            contributing = tuple(
                item.id
                for item in sequence
                if item.source_in.fraction < b and item.source_out(fps) > a
            )
            result.append(
                Cue(
                    id=f"mapped{len(result)}",
                    text=text,
                    words=tuple(words),
                    start=q(a + shift),
                    end=q(b + shift),
                    speaker=c.speaker,
                    style=c.style,
                    correction=c.correction,
                    source_cue=c.id,
                    clip=contributing[0],
                    contributing=contributing,
                    clipped=partial or c.clipped,
                )
            )
    try:
        return Document(**{**doc.__dict__, "revision": revision, "cues": tuple(result)})
    except ValueError:
        raise TypeFailure("CAPTION_MAPPING_UNSUPPORTED") from None


def group(doc, fits, *, limit=8, pause=Fraction(2, 5), duration=Fraction(4), emphasis=()):
    """Group word evidence, keeping speaker boundaries, source indices and exact intervals."""
    result = []

    def merged(rows):
        c = rows[0]
        parts = []
        words = []
        offset = 0
        for row in rows:
            w = row.words[0]
            words.append(w.model_copy(update=dict(first=offset + w.first, last=offset + w.last)))
            parts.append(row.text)
            offset += len(row.text) + 1
        return Cue(
            id=c.id,
            speaker=c.speaker,
            start=c.start,
            end=rows[-1].end,
            text=" ".join(parts),
            words=tuple(words),
            style=c.style,
            clip=c.clip,
        )

    rows = []
    require(1 <= limit <= 32, "CAPTION_FORMAT_INVALID")
    for c in doc.cues:
        require(
            len(c.words) == 1 and not c.clipped and not c.correction,
            "CAPTION_WORD_TIMING_UNVERIFIED",
            c.id,
        )
        if rows:
            prev = rows[-1]
            if (
                c.speaker != prev.speaker
                or c.style != prev.style
                or c.clip != prev.clip
                or len(rows) >= limit
                or c.id in emphasis
                or prev.text.endswith((".", "?", "!", "؟", "۔", "।"))
                or c.start.fraction - prev.end.fraction > pause
                or c.end.fraction - rows[0].start.fraction > duration
                or sum(len(r.text) + 1 for r in rows) + len(c.text) > 512
                or not fits(merged([*rows, c]).text)
            ):
                result.append(merged(rows))
                rows = []
        require(fits(c.text), "CAPTION_SAFE_AREA_VIOLATION", c.id)
        rows.append(c)
    if rows:
        result.append(merged(rows))
    return doc.model_copy(update={"cues": tuple(result)})


def reading_load(cue, limit=18):
    """Local reading diagnostic. A configurable warning, never an alignment claim."""
    duration = cue.end.fraction - cue.start.fraction
    count = len(boundaries(cue.text)) - 1
    return dict(graphemes=count, per_second=q(count / duration), review=count / duration > limit)


def frames(cue, fps):
    a, b = ceil(cue.start.fraction * fps), ceil(cue.end.fraction * fps)
    require(b > a, "CAPTION_TIMING_INVALID")
    return FrameRange(start=a, end=b)


def highlights(doc, cue, fps, *, color="#FFE495", select=None, **kwargs):
    require(
        doc.status in {"AUTHORED", "HUMAN_REVIEWED"}
        and cue in doc.cues
        and cue.words
        and not cue.clipped,
        "CAPTION_WORD_TIMING_UNVERIFIED",
        cue.id,
    )
    start = frames(cue, fps).start
    out = []
    for w in cue.words:
        if select is not None and w.source_index not in select:
            continue
        active = frames(w, fps)
        out.append(
            Accent(
                start=w.first,
                end=w.last,
                active=FrameRange(start=active.start - start, end=active.end - start),
                color=color,
                **kwargs,
            )
        )
    return tuple(out)


def safe_box(canvas, box, *, margins=(60, 60, 60, 60), exclude=()):
    """Layout units. All rectangles use left, top, width, height."""
    width, height = canvas
    x, y, w, h = box
    lft, top, right, bottom = margins
    require(
        min(margins) >= 0
        and min(w, h) > 0
        and lft <= x
        and top <= y
        and x + w <= width - right
        and y + h <= height - bottom,
        "CAPTION_SAFE_AREA_VIOLATION",
    )
    for a, b, c, d in exclude:
        require(
            c > 0 and d > 0 and (x >= a + c or y >= b + d or x + w <= a or y + h <= b),
            "CAPTION_SAFE_AREA_VIOLATION",
        )
    return True
