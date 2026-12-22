"""Music editing operates on existing timeline offsets. Snap suggestions never edit picture."""

from personalstudio.editorial.speech import check

from .models import RATE as R
from .models import Cue, Event, frame

# Mood, instruments, energy arc, maximum cues per ten seconds, transition,
# voice priority, maximum duck, ambience dB, palette and when to leave space.
POLICIES = {
    "talking-head": (
        "direct",
        "spare pulse",
        "flat",
        1,
        "cut",
        "high",
        12,
        -34,
        ["interface"],
        "explanations",
    ),
    "premium-documentary": (
        "curious",
        "low strings",
        "build",
        2,
        "air",
        "high",
        10,
        -26,
        ["air", "paper", "impact"],
        "personal testimony",
    ),
    "financial-documentary": (
        "inquiry",
        "pizzicato pulse",
        "steps",
        4,
        "paper",
        "high",
        11,
        -32,
        ["data", "counter", "paper", "transition"],
        "reading figures",
    ),
    "luxury-product": (
        "poised",
        "glass keys",
        "bloom",
        3,
        "glide",
        "medium",
        7,
        -24,
        ["shimmer", "bass", "air"],
        "opening",
    ),
    "educational": (
        "clear",
        "muted keys",
        "steps",
        3,
        "soft",
        "high",
        12,
        -36,
        ["data", "interface", "air"],
        "definitions",
    ),
    "short-form": (
        "urgent",
        "syncopated bass",
        "lift",
        5,
        "fast",
        "high",
        10,
        -32,
        ["fast", "data", "impact"],
        "punchline",
    ),
    "podcast": (
        "intimate",
        "intro only",
        "bookend",
        1,
        "none",
        "highest",
        16,
        -30,
        ["interface"],
        "conversation",
    ),
    "emotional": (
        "reflective",
        "felt piano",
        "release",
        1,
        "dissolve",
        "highest",
        9,
        -25,
        ["atmosphere"],
        "breath",
    ),
    "travel": (
        "expansive",
        "acoustic pulse",
        "waves",
        3,
        "sweep",
        "medium",
        8,
        -20,
        ["environment", "rise", "directional"],
        "location dialogue",
    ),
    "technology": (
        "precise",
        "synth arpeggio",
        "build",
        4,
        "reverse",
        "high",
        11,
        -29,
        ["interface", "data", "reverse", "camera"],
        "feature detail",
    ),
}


def policies():
    keys = "mood instruments arc density transition priority depth ambience palette silence".split()
    return {name: dict(zip(keys, values, strict=True)) for name, values in POLICIES.items()}


def fit(
    key,
    available,
    n,
    *,
    offset=0,
    start=0,
    loop=None,
    cross=4800,
    fade=12000,
    db=-12,
    ending=False,
    route="music",
    name="score",
):
    check(0 <= start < n and 0 <= offset < available and 0 <= fade and 0 <= cross, "Fit bounds")
    target = n - start
    if ending and available - offset >= target:
        offset = available - target
    if target <= available - offset:
        spans = [(offset, target)]
    elif loop is None:
        spans = [(offset, available - offset)]
    else:
        a, b = loop
        check(
            offset <= a < b <= available and 0 < cross and b - a >= cross * 3,
            "Loop must contain a crossfade handle",
        )
        # Keep the final full ending, with a shorter initial pickup if necessary.
        tail = available - a
        unit = b - a - cross
        copies = (target - (available - offset) + unit - 1) // unit
        check(copies < 64, "Excessive loop count")
        first = target - tail - (copies - 1) * unit + cross
        check(first >= cross * 2, "Short pickup")
        spans = [(b - first, first)] + [(a, b - a)] * (copies - 1) + [(a, tail)]
    out = []
    for i, (pos, length) in enumerate(spans):
        left = cross if i else min(fade, length // 3)
        right = cross if i + 1 < len(spans) else min(fade, length // 3)
        out.append(
            Cue(
                id=f"{name}-{i}",
                asset=key,
                start=start,
                length=length,
                offset=pos,
                route=route,
                fade_in=left,
                fade_out=right,
                db=db,
            )
        )
        start += length - right
    return out


def beat_map(data, corrected=None):
    grid = data["grid"]
    if corrected is None:
        return dict(origin="estimated", **grid)
    check(
        isinstance(corrected, list)
        and len(corrected) <= 1200
        and all(type(t) is int and 0 <= t < data["samples"] for t in corrected)
        and sorted(set(corrected)) == corrected,
        "Invalid beat correction",
    )
    return dict(origin="authored", beats=corrected, bpm=None, downbeats="unspecified")


def suggestions(events, beats, tolerance=3600, apply=False):
    check(0 <= tolerance <= 12000, "Snap tolerance")
    check(
        len(events) <= 256
        and len(beats) <= 1200
        and all(type(t) is int and 0 <= t <= 180 * R for t in beats),
        "Invalid events or beats",
    )
    out = []
    for e in events:
        i = min(range(len(beats)), key=lambda j: abs(e.at - beats[j]), default=None)
        use = (
            i is not None
            and abs(beats[i] - e.at) <= tolerance
            and e.priority >= 2
            and e.kind != "cut"
        )
        out.append(
            dict(
                event=e.id,
                original=e.at,
                suggested=beats[i] if use else None,
                priority=e.priority,
                beat=i if use else None,
                applied_offset=beats[i] - e.at if apply and use else 0,
                uncertainty="Correct estimates before use. Sound only",
            )
        )
    return out


def display_events(display):
    rate = display["fps"]
    fps = rate["num"] + "/" + rate["den"]
    out = []
    for i, plane in enumerate(display["planes"]):
        rows = [
            j
            for j, states in enumerate(display["frames"])
            if i < len(states) and states[i] and states[i].get("opacity", 0) > 200000
        ]
        if not rows or rows[0] == 0:
            continue
        kind = "text" if plane["kind"] == "text" else "layer"
        out.append(
            Event(
                id=f"plane-{i}",
                at=frame(rows[0], fps),
                kind=kind,
                priority=2,
                source="display:" + display["revision"],
            )
        )
    return out


def plan(
    events,
    policy,
    library,
    protected=(),
    minimum=14400,
    overlap=2,
    variation=0,
    density=None,
    palette=None,
):
    cfg = policies()[policy]
    if density is not None:
        check(type(density) is int and 0 <= density <= 16, "Density range")
        cfg["density"] = density
    if palette is not None:
        check(
            isinstance(palette, list)
            and 0 < len(palette) <= 24
            and all(isinstance(x, str) for x in palette),
            "Choose a palette",
        )
        cfg["palette"] = palette
    check(len(events) <= 256 and len(library) <= 128 and len(protected) <= 512, "Planner bounds")
    check(0 <= minimum <= 10 * R and 1 <= overlap <= 8, "Density bounds")
    chosen = []
    result = []
    palette = cfg["palette"]
    for e in sorted(events, key=lambda e: (-e.priority, e.at, e.id)):
        preferred = {
            "number": "data",
            "chart": "counter",
            "camera": "directional",
            "product": "shimmer",
            "title": "impact",
            "transition": "air",
            "text": "interface",
            "object": "camera",
            "image": "paper",
        }.get(e.kind)
        sound = (
            preferred if preferred in palette else palette[(len(chosen) + variation) % len(palette)]
        )
        options = [k for k, v in library.items() if v["style"] == sound]
        silence = e.priority < 2 or not options or any(a <= e.at < b for a, b in protected)
        if sum(abs(t - e.at) < 10 * R for t, s, start, end in chosen) >= cfg["density"]:
            silence = True
        if any(
            abs(t - e.at) < minimum and (s == sound or abs(t - e.at) < minimum // 2)
            for t, s, start, end in chosen
        ):
            silence = True
        if not silence:
            item = library[options[0]]
            start = e.at - item["peak"]
            stop = start + item["samples"]
            if sum(begin < stop and start < end for t, s, begin, end in chosen) >= overlap:
                silence = True
            else:
                chosen.append((e.at, sound, start, stop))
        result.append(
            dict(
                event=e.model_dump(),
                silence=silence,
                candidates=options,
                category=sound,
                align="peak",
                gain=-24 + e.priority * 2,
                reason="Leave room for speech, spacing or missing sound"
                if silence
                else f"{e.kind} supports {cfg['mood']} emphasis",
            )
        )
    return result


def place(key, summary, event, n, db=-14, pan=0):
    peak = summary["peak"]
    start = event.at - peak
    length = min(summary["samples"], n - start)
    check(0 <= event.at < n and start >= -2 * R, "Outside supported preroll")
    return Cue(
        id=event.id,
        asset=key,
        event=event.id,
        route="sfx",
        db=db,
        pan=pan,
        start=start,
        length=length,
        fade_in=min(48, peak),
        fade_out=min(480, max(0, length - peak - 1)),
    )


def reference(data, speech=None, shots=None):
    return dict(
        combined=True,
        warning="Combined soundtrack observations. No isolated score or source attribution.",
        energy=data["energy_db"][::10],
        tempo=data["grid"],
        possible_changes=data["sections"],
        interval=4800,
        quiet=data["quiet"],
        intense=data["intense"],
        density=data["transients_second"],
        speech_fraction=sum(b - a for a, b in speech) / data["samples"]
        if speech is not None
        else None,
        picture_transitions=shots or [],
        notes="",
    )
