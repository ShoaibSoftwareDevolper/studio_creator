"""Decision proposals only. Times in this layer are exact offsets on the analysis 16 kHz grid."""

import re
from difflib import SequenceMatcher
from fractions import Fraction as F
from math import ceil, floor
from statistics import median
from typing import Annotated, Literal

from pydantic import Field, model_validator

from personalstudio.media.contracts import Identifier, Sha256

from .speech import Strict, check

RATE = 16000
STYLES = {
    "natural": 660,
    "balanced": 415,
    "tight": 235,
    "educational": 420,
    "documentary": 700,
    "short": 280,
    "podcast": 560,
    "luxury": 940,
    "finance": 530,
    "interview": 720,
    "cinematic": 980,
}
End = Annotated[int, Field(ge=0, le=4800000)]


class Range(Strict):
    start: End
    end: End

    @model_validator(mode="after")
    def bounds(self):
        if self.start >= self.end:
            raise ValueError("Empty interval")
        return self


class Turn(Range):
    speaker: Identifier
    channel: int | None = Field(default=None, ge=0, le=7)
    protect: bool = True


class Decision(Strict):
    op: Literal[
        "KEEP",
        "REMOVE",
        "RESTORE",
        "SELECT_TAKE",
        "SHORTEN_PAUSE",
        "PROTECT",
        "MOVE",
        "FLAG_FOR_REVIEW",
        "CORRECT",
        "LIFT",
        "SPLIT",
        "PUNCH_IN",
        "REFRAME",
        "INSERT_BROLL",
        "INSERT",
        "RESTORE_PACING",
    ]
    target: Identifier
    other: Identifier | None = None
    reason: str = Field(min_length=1, max_length=300)
    value: int | None = Field(default=None, ge=0, le=60000)
    text: str | None = Field(default=None, min_length=1, max_length=256)
    asset: Sha256 | None = None
    confirmed: bool = False

    @model_validator(mode="after")
    def fields(self):
        required = {
            "MOVE": "other",
            "SELECT_TAKE": "other",
            "INSERT_BROLL": "asset",
            "CORRECT": "text",
            "SHORTEN_PAUSE": "value",
            "PUNCH_IN": "value",
            "REFRAME": "value",
        }
        if any(
            getattr(self, k) is not None and k != required.get(self.op)
            for k in set(required.values())
        ):
            raise ValueError("Unexpected operation parameter")
        if required.get(self.op) and getattr(self, required[self.op]) is None:
            raise ValueError("Missing operation parameter")
        if (
            self.op in ("REMOVE", "LIFT", "SELECT_TAKE", "MOVE", "INSERT", "SPLIT", "INSERT_BROLL")
            and not self.confirmed
        ):
            raise ValueError("Explicit reviewed edit required")
        if self.op == "PUNCH_IN" and not 1000 <= self.value <= 1150:
            raise ValueError("Unsafe punch")
        if self.op == "REFRAME" and self.value > 1000:
            raise ValueError("Anchor outside frame")
        return self


class Policy(Strict):
    style: str = "natural"
    retain_ms: int | None = Field(default=None, ge=160, le=3000)
    min_pause_ms: int = Field(default=500, ge=250, le=5000)
    guard_ms: int = Field(default=110, ge=60, le=800)
    noise_margin: int = Field(default=55, ge=0, le=120)
    floor_percentile: int = Field(default=15, ge=5, le=30)
    max_remove_ms: int = Field(default=4000, ge=0, le=30000)
    automatic: bool = True
    review: Literal["suggest", "conservative", "extended"] = "conservative"

    @model_validator(mode="after")
    def known(self):
        if self.style not in STYLES:
            raise ValueError("Unknown style. Supply an explicit retention override")
        return self


class Ref(Strict):
    manifest: str = Field(min_length=1, max_length=512)
    weight: int = Field(ge=1, le=100, default=1)
    section: Literal["all", "opening", "body"] = "all"


class CaptionLine(Range):
    text: str = Field(min_length=1, max_length=180)


class Request(Strict):
    analysis: Sha256
    manifest: str = Field(min_length=1, max_length=512)
    expected_head: Sha256 | None = None
    fps: Literal["24", "25", "30", "24000/1001", "30000/1001"] = "24000/1001"
    policy: Policy = Policy()
    actions: list[Decision] = Field(default_factory=list, max_length=96)
    turns: list[Turn] = Field(default_factory=list, max_length=128)
    regions: dict[Identifier, Range] = Field(default_factory=dict, max_length=96)
    references: list[Ref] = Field(default_factory=list, max_length=5)
    aspect: Literal["16:9", "9:16", "1:1", "4:5"] = "16:9"
    captions: bool = False
    reviewed_lines: list[CaptionLine] = Field(default_factory=list, max_length=256)
    tracking: Sha256 | None = None
    fit: bool = False
    animated: bool = True
    window: Range | None = None
    anchors: dict[Identifier, int] = Field(default_factory=dict, max_length=64)


def overlap(a, b):
    return a[0] < b[1] and b[0] < a[1]


def merge(spans):
    out = []
    for a, b in sorted(spans):
        if a >= b:
            continue
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def difference(a, b, spans):
    for lo, hi in merge(spans):
        if lo >= b:
            break
        if lo > a:
            yield a, lo
        a = max(a, hi)
    if b > a:
        yield a, b


def interval(x):
    return x["start"], x["end"]


def pauses(d, policy):
    levels = d["levels"]
    if not levels or not d["speech"]:
        return []
    threshold = min(
        -270, sorted(levels)[len(levels) * policy.floor_percentile // 100] + policy.noise_margin
    )
    out = []
    for i, (a, b) in enumerate(difference(0, d["samples"], d["speech"])):
        if b - a < 1600:
            continue
        # Exclusive ends. A loud 20 ms block or conflicting ASR token is a veto.
        active = [
            (j * 320, (j + 1) * 320)
            for j in range(a // 320, min(len(levels), ceil(b / 320)))
            if levels[j] > threshold
        ]
        active.extend(interval(x) for x in d["words"] if overlap(interval(x), (a, b)))
        for seg in d["segments"]:
            if not seg["words"] or any(w["end"] <= w["start"] for w in seg["words"]):
                active.append(interval(seg))
        quiet = max(difference(a, b, active), key=lambda s: s[1] - s[0], default=(a, a))
        eligible = quiet[1] - quiet[0] >= 16 * policy.min_pause_ms
        out.append(
            dict(
                id=f"gap{a}",
                start=a,
                end=b,
                quiet=list(quiet),
                eligible=eligible,
                threshold_tenth_db=threshold,
                reason="VAD gap with sustained low energy"
                if eligible
                else "retain breath, normal pause, uncertain audio or ASR conflict",
            )
        )
    return out


def suggestions(d, policy, video=None):
    import unicodedata

    def norm(t):
        return re.sub(r"[^\w\s]", "", unicodedata.normalize("NFC", t.casefold())).strip()

    fillers = []
    words = d["words"]
    for i, w in enumerate(words):
        token = norm(w["text"])
        prior = norm(words[i - 1]["text"]) if i else ""
        duo = prior + " " + token
        label = None
        if token in ("um", "uh", "erm", "ah", "umm", "hmm"):
            label = "hesitation"
        elif token and token == prior:
            label = "repetition or emphasis"
        elif duo in ("i mean", "sorry i", "let me"):
            label = "possible restart"
        elif (
            token
            in (
                "like",
                "basically",
                "matlab",
                "yani",
                "acha",
                "toh",
                "woh",
                "مطلب",
                "یعنی",
                "मतलब",
                "यानी",
            )
            or duo == "you know"
        ):
            label = "possible meaningful discourse marker"
        if label:
            j = i - 1 if duo == "you know" else i
            context = words[max(0, j - 3) : i + 4]
            fillers.append(
                dict(
                    id=w["id"],
                    start=words[j]["start"],
                    end=w["end"],
                    kind=label if not w["review"] else "uncertain",
                    original=" ".join(x["text"] for x in context),
                    candidate=" ".join(x["text"] for x in context if x not in words[j : i + 1]),
                    review=policy.review,
                    priority="review"
                    if policy.review == "extended" or (label == "hesitation" and not w["review"])
                    else "preserve",
                    automatic=False,
                )
            )
    groups = []
    rows = d["phrases"]
    for i, x in enumerate(rows):
        for y in rows[i + 1 : i + 10]:
            if y["start"] - x["end"] > 45 * RATE:
                break
            a, b = [norm(r["text"]).split() for r in (x, y)]
            if min(len(a), len(b)) < 3:
                continue
            sim = SequenceMatcher(None, a, b).ratio()
            if sim < 0.70 and a[:4] != b[:4]:
                continue

            def describe(r):
                z = [w for w in words if w["id"] in r["words"]]
                return dict(
                    **r,
                    mean_model_probability=round(sum(k["p"] for k in z) / len(z), 3),
                    complete=r["text"].endswith((".", "?", "!")),
                    median_level=median(
                        d["levels"][r["start"] // 320 : ceil(r["end"] / 320)] or [-1200]
                    ),
                    hesitations=sum(f["id"] in r["words"] for f in fillers),
                )

            takes = [describe(x), describe(y)]
            best = max(
                takes,
                key=lambda r: (
                    r["complete"],
                    not r["review"],
                    -r["hesitations"],
                    r["mean_model_probability"],
                ),
            )
            groups.append(
                dict(
                    id="pair" + str(len(groups)),
                    takes=takes,
                    match=round(sim, 3),
                    recommended=best["id"],
                    reason="Prefer punctuation closure, fewer uncertain tokens and hesitations, then ASR probability. Inspect emphasis, factual corrections, voices and framing before choosing.",
                    visual=video or {},
                    automatic=False,
                )
            )
            if len(groups) >= 96:
                break
        if len(groups) >= 96:
            break
    return dict(fillers=fillers, retakes=groups)


def hooks(data, seconds):
    check(1 <= seconds <= 300, "Target outside range")
    rows = data["phrases"]
    result = []
    for i, x in enumerate(rows):
        if i and not rows[i - 1]["text"].endswith((".", "?", "!", "۔", "؟")):
            continue
        ends = [r for r in rows[i : i + 80] if r["text"].endswith((".", "?", "!", "۔", "؟"))]
        if not ends:
            continue
        y = min(ends, key=lambda r: abs(r["end"] - x["start"] - seconds * RATE))
        result.append(
            dict(
                first=x["id"],
                last=y["id"],
                start=x["start"],
                end=y["end"],
                delta_samples=y["end"] - x["start"] - seconds * RATE,
                reason="Continuous phrase range. Check context, qualifiers and speaker intent before trimming.",
            )
        )
    return sorted(result, key=lambda x: abs(x["delta_samples"]))[:8]


def propose(d, request, first, limit, refs=()):
    fps = F(request.fps)
    pol = request.policy
    allrows = [*d["phrases"], *d["words"]]
    gaps = pauses(d, pol)
    items = {x["id"]: interval(x) for x in allrows + gaps}
    check(not items.keys() & request.regions.keys(), "Duplicate region ID")
    items.update({k: (v.start, v.end) for k, v in request.regions.items()})
    guard = 16 * pol.guard_ms
    locks = [(t.start, t.end) for t in request.turns if t.protect]
    words = [interval(x) for x in d["words"]]
    window = request.window
    start = max(ceil(first * fps), ceil(F(window.start, RATE) * fps) if window else 0)
    end = min(
        floor(limit * fps),
        floor(F(window.end, RATE) * fps) if window else floor(F(d["samples"], RATE) * fps),
    )

    def point(f):
        return f * RATE / fps

    def edge(s):
        return ceil(s * fps / RATE)

    def safe(f):
        return not any(a < point(f) < b for a, b in words)

    check(
        start < end and (not window or window.end <= d["samples"] and safe(start) and safe(end)),
        "Invalid excerpt or word split",
    )
    check(
        all(0 <= a < b <= d["samples"] for a, b in [*items.values(), *locks]),
        "Outside analyzed program",
    )
    removed = {}
    lifted = set()
    overrides = {}
    annotations = []
    splits = set()
    replacements = {}
    moves = []
    visuals = []

    def span(key):
        check(key in items, "Unknown phrase, word, region or pause ID")
        return items[key]

    for key, v in request.anchors.items():
        span(key)
        check(0 <= v <= 1000, "Bad normalized anchor")
    for action in request.actions:
        op, k = action.op, action.target
        a, b = span(k)
        if op in ("KEEP", "PROTECT"):
            locks.append((a, b))
        elif op == "RESTORE_PACING":
            check(any(g["id"] == k for g in gaps), "Expected a pause")
            overrides[k] = None
        elif op == "SHORTEN_PAUSE":
            check(any(g["id"] == k and g["eligible"] for g in gaps), "Pause not eligible")
            overrides[k] = action.value
        elif op == "RESTORE":
            removed.pop(k, None)
            lifted.discard(k)
            locks.append((a, b))
        elif op == "SELECT_TAKE":
            check(
                action.other != k and not overlap((a, b), span(action.other)),
                "Overlapping alternatives",
            )
            removed.pop(k, None)
            lifted.discard(action.other)
            removed[action.other] = span(action.other)
        elif op in ("REMOVE", "LIFT"):
            removed[k] = (a, b)
            lifted.discard(k)
            if op == "LIFT":
                lifted.add(k)
        elif op == "CORRECT":
            check(any(r["id"] == k for r in d["phrases"]), "Use a phrase ID")
            replacements[k] = action.text
        elif op in ("PUNCH_IN", "REFRAME", "INSERT_BROLL"):
            visuals.append(action.model_dump())
        elif op == "FLAG_FOR_REVIEW":
            annotations.append(action.model_dump())
        elif op == "SPLIT":
            splits.add(edge(a))
        elif op == "MOVE":
            moves.append((k, action.other))
            splits.update((edge(a), edge(b), edge(span(action.other)[0])))
        elif op == "INSERT":
            check(k in removed, "Insert restores a previously removed source range")
            removed.pop(k)
            lifted.discard(k)
    check(all(start <= f <= end and safe(f) for f in splits), "Split inside a word or outside edit")
    cuts = []
    for key, (a, b) in removed.items():
        if any(row["id"] == key for row in allrows):
            # Cover the selected token completely. A neighboring word still vetoes the cut.
            lo, hi = floor(a * fps / RATE), edge(b)
            before = [x for x, y in d["speech"] if x <= a < y and a - x <= RATE * 3 // 5]
            after = [y for x, y in d["speech"] if x < b <= y and y - b <= RATE * 3 // 5]
            if before and not any(overlap((before[0], a), r) for r in words):
                lo = max(start, floor(before[0] * fps / RATE))
            if after and not any(overlap((b, after[0]), r) for r in words):
                hi = min(end, edge(after[0]))
            check(
                not any(
                    overlap((point(lo), point(hi)), r) and not overlap((a, b), r) for r in words
                ),
                "Adjacent word would be removed",
            )
        else:
            lo, hi = edge(a), floor(b * fps / RATE)
        check(
            start <= lo < hi <= end and safe(lo) and safe(hi),
            "Select a reviewed region with safe frame handles",
        )
        check(not any(overlap((point(lo), point(hi)), x) for x in locks), "Protected selection")
        cuts.append(dict(id=key, start=lo, end=hi, kind="lift" if key in lifted else "manual"))
    for g in gaps:
        a, b = g["quiet"]
        ms = pol.retain_ms if pol.retain_ms is not None else STYLES[pol.style]
        active = [
            r
            for r in refs
            if r["section"] in ("all", "opening" if a < 10 * RATE else "body") and r["pause_ms"]
        ]
        if active:
            guide = sum(r["pause_ms"] * r["weight"] for r in active) / sum(
                r["weight"] for r in active
            )
            ms = round(0.6 * ms + 0.4 * min(1400, max(250, guide)))
        chosen = overrides.get(g["id"], ms if pol.automatic else None)
        if not g["eligible"] or chosen is None:
            continue
        keep = max(guard, chosen * 8)
        left = a + (0 if a == 0 else keep)
        right = b - (0 if b == d["samples"] else keep)
        lo = max(start, edge(left))
        hi = min(end, floor(right * fps / RATE), lo + floor(pol.max_remove_ms * fps / 1000))
        if hi - lo < 2 or any(
            overlap((point(lo), point(hi)), x)
            for x in locks + words + [(point(r["start"]), point(r["end"])) for r in cuts]
        ):
            continue
        cuts.append(
            dict(id=g["id"], start=lo, end=hi, kind="pause", retain_ms=chosen, quiet=[a, b])
        )
    cuts.sort(key=lambda x: x["start"])
    runs = []
    cursor = start
    for row in cuts + [dict(start=end, end=end, kind="stop")]:
        check(cursor <= row["start"], "Overlapping edits")
        bounds = [cursor, *sorted(f for f in splits if cursor < f < row["start"]), row["start"]]
        for a, b in zip(bounds, bounds[1:], strict=False):
            if a < b:
                runs.append([a, b])
        if row["kind"] == "lift":
            runs.append([-row["end"] + row["start"], 0])
        cursor = row["end"]
    for k, other in moves:
        lo, hi = map(edge, span(k))
        dest = edge(span(other)[0])
        piece = [r for r in runs if lo <= r[0] < hi]
        check(
            piece
            and any(r[0] == dest for r in runs)
            and not lo <= dest < hi
            and not any(overlap(span(k), x) for x in locks),
            "Unavailable or protected move",
        )
        runs = [r for r in runs if r not in piece]
        idx = next(i for i, r in enumerate(runs) if r[0] == dest)
        runs[idx:idx] = piece
    check(any(a >= 0 for a, b in runs) and len(runs) <= 72, "Empty or excessive edit")
    return dict(
        start=start,
        end=end,
        frames=sum(b - a for a, b in runs),
        runs=runs,
        removed=cuts,
        pauses=gaps,
        locks=locks,
        corrections=replacements,
        visuals=visuals,
        flags=annotations,
        request=request.model_dump(),
        references=refs,
    )
