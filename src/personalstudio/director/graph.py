"""Declarative dependencies with content-specific invalidation."""

from dataclasses import dataclass
from graphlib import TopologicalSorter

from personalstudio.core.hashing import content_hash

from .models import Brief


@dataclass(frozen=True)
class Stage:
    name: str
    deps: tuple
    settings: dict
    level: int
    skip: bool = False
    memory: int = 512

    def key(self, prior, engine):
        return content_hash(
            dict(
                stage=self.name,
                inputs=self.settings,
                parents={k: prior[k]["key"] for k in self.deps},
                engine=engine,
            )
        )


LEVEL = {"analyze": 0, "plan": 1, "rough": 2, "preview": 3, "full": 4}
STATES = {
    "PENDING": {"READY", "BLOCKED", "SKIPPED", "WAITING_OWNER", "WAITING_INPUT"},
    "READY": {"RUNNING", "COMPLETED", "STALE", "WAITING_RESOURCE"},
    "RUNNING": {
        "FAILED",
        "COMPLETED",
        "WAITING_RESOURCE",
        "WAITING_INPUT",
        "CANCELLED",
        "WAITING_OWNER",
        "STALE",
    },
    "STALE": {"RUNNING", "WAITING_RESOURCE"},
}


def transition(row, state):
    if state not in STATES.get(row["state"], set()):
        raise ValueError("Invalid workflow transition")
    row["state"] = state


def order(nodes):
    if any(d not in nodes for n in nodes.values() for d in n.deps):
        raise ValueError("Unknown dependency")
    return list(TopologicalSorter({k: n.deps for k, n in nodes.items()}).static_order())


def graph(b: Brief, files, output=None):
    nodes = {}

    def add(name, deps, level, skip=False, mem=512, **settings):
        if name in nodes:
            raise ValueError("Duplicate stage")
        nodes[name] = Stage(name, tuple(deps), settings, level, skip, mem)

    def file(role, name):
        key = role + "/" + str(name)
        return dict(path=key, sha=files.get(key))

    talk = b.kind == "dialogue"
    refs = []
    for i, r in enumerate(b.references):
        k = f"reference-{i}"
        refs.append(k)
        add(k, [], 0, source=file("References", r.file), limit=b.max_seconds)
    add("fusion", refs, 0, not refs, references=b.references)
    add("raw", [], 0, not talk, source=file("Raw", b.raw), limit=b.max_seconds)
    add("speech", ["raw"], 0, not talk, mem=900, config=b.transcript)
    add("tracking", ["raw"], 1, not b.edit.tracking, mem=640, plan=b.edit.tracking)
    add(
        "plan",
        refs + (["speech"] if talk else []),
        1,
        brief=b,
        required=[file("Assets", a) for a in b.required_assets],
    )
    cuts = (
        ["speech"]
        + (["tracking"] if b.edit.tracking else [])
        + [k for k, r in zip(refs, b.references, strict=True) if "pacing" in r.roles]
    )
    add(
        "edit",
        cuts,
        2,
        not talk,
        edit=b.edit,
        fps=b.fps,
        aspect=b.aspect,
        weights=[r.weight for r in b.references if "pacing" in r.roles],
    )
    for k in ["simple", "voice", "final"]:
        settings = {}
        if k != "voice":
            settings["output"] = output
        if k == "final":
            settings["inputs"] = [
                dict(file("Assets", s.asset), start=s.start, end=s.end)
                for s in b.scenes
                if s.layout == "insert"
            ]
        add(k, ["edit"], 2 if k == "simple" else 3, not talk, **settings)
    add("enhance", ["voice"], 3, not talk, chain=b.voice)
    plates = []
    for s in b.scenes:
        if s.layout in ("footage", "insert"):
            continue
        key = "assets-" + s.id
        add(
            key,
            [],
            1,
            inputs=[file("Assets", a) for a in (b.style.serif, b.style.sans, s.asset) if a],
            rejected=b.rejected,
        )
        deps = [key]
        if s.mask:
            deps.append("mask-" + s.id)
            add(deps[-1], [key], 3, mem=640, plan=s.mask)
        if s.layout == "folio":
            deps.append("surface-" + s.id)
            add(deps[-1], [], 3, ground=b.style.ground, accent=b.style.accent)
        name = "art-" + s.id
        plates.append(name)
        add(
            name,
            deps,
            3,
            mem=1200,
            output=output,
            mode=b.kind,
            scene=s.model_dump(exclude={"audio", "dialogue", "concerns", "color", "purpose"}),
            style=b.style,
            fps=b.fps,
            passes=b.passes,
        )
    songs = []
    if b.sound.music or b.sound.local:
        songs.append("bed")
        add(
            "bed",
            [],
            3,
            recipe=b.sound.music,
            local=file("Assets", b.sound.local) if b.sound.local else None,
            license=b.sound.license,
        )
    for name, recipe in b.sound.effects.items():
        key = "cue-" + name
        songs.append(key)
        add(key, [], 3, recipe=recipe)
    total = b.scenes[-1].end
    positions = [
        (s.id, s.start, s.end, s.transition)
        for s in b.scenes
        if s.layout not in ("footage", "insert")
    ]
    add(
        "mix",
        songs + (["final", "enhance"] if talk else []),
        3,
        sound=b.sound,
        fps=b.fps,
        events=[(s.id, s.start) for s in b.scenes if s.id in b.sound.effects],
        duration=None if talk else total,
    )
    add("soundtrack", ["mix"], 3, fps=b.fps)
    add("motion", [] if talk else plates, 3, talk, positions=positions, fps=b.fps)
    add(
        "grade",
        ["final" if talk else "motion"],
        3,
        mem=900,
        grade=b.grade,
        aspect=b.aspect,
        captions=b.edit.captions,
    )
    add("picture", ["grade", *plates], 3, not talk or not plates, positions=positions)
    add("mux", ["picture" if talk and plates else "grade", "soundtrack"], 3)
    add("qa", ["mux", "plan", "mix"] + (["simple", "enhance", "final"] if talk else []), 4)
    order(nodes)
    return nodes
