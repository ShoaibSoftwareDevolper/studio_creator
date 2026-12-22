"""Preflight one editable label using verified catalog assets and supervised scratch."""

import os
import sys
from pathlib import Path

from personalstudio.intelligence.models import Recipe
from personalstudio.intelligence.source import pinned

from .errors import TypeFailure, require


def inspect(r, revision, node, document=None):
    lib = r.lib
    snapshot = r.store.get(revision)
    t = next(
        (n.text for s in snapshot.timeline.graph.scenes for n in s.nodes if n.id == node), None
    )
    require(t and t.typeset, "FEATURE_UNSUPPORTED", node)
    assets = {a.id: a for a in snapshot.timeline.assets}
    names = []
    lib.monitor.admit(
        estimated_peak_bytes=300 * 1024**2, estimated_scratch_bytes=100000000
    ).require()
    with lib.operation("text-layout", {}, Recipe(timeout=60)) as stage:
        try:
            for key in (t.font_asset, *t.typeset.fallback):
                a = assets[key]
                require(
                    a.kind == "font" and a.provenance.startswith("asset."), "FONT_MISSING", node
                )
                cid = lib.read_json(Path(".state/asset-bindings") / (a.provenance + ".json"))[
                    "catalog_id"
                ]
                require(lib.prepare(cid, key, kind="font") == a, "FONT_CHANGED", node)
                x = lib.get(cid).extraction
                m = x.metadata
                require(
                    not m["axes"]
                    and x.format == "TTF"
                    and (key != t.font_asset or (t.family, t.weight) == (m["family"], m["weight"])),
                    "FEATURE_UNSUPPORTED",
                    node,
                )
                name = a.sha256 + ".ttf"
                if name not in names:
                    with pinned(lib.paths, a.path, a.sha256, max_bytes=16 * 1024**2) as (fd, _):
                        lib.paths.write_bytes(
                            stage.path / "bundle/public" / name, os.pread(fd, 16 * 1024**2, 0)
                        )
                names.append(name)
            lib.paths.write_json(
                stage.path / "layout.json", dict(text=t, names=names, document=document)
            )
            result = stage.run(
                [sys.executable, "-m", "personalstudio.typography.service"], check=False
            )
            require(not result.returncode, "SHAPING_FAILED", node)
            data = lib.read_json(stage.path / "out.json")
            if "failure" in data:
                raise TypeFailure(data["failure"].removeprefix("TYPOGRAPHY_"), node)
            lib.jobs.succeed(stage.job.id, stage.job.owner_token)
            return data
        finally:
            lib.paths.delete_regenerable(stage.path)


def worker():
    import json
    from dataclasses import asdict

    from personalstudio.scene.models import Text

    from .captions import Document, group
    from .layout import layout

    raw = json.loads(Path("layout.json").read_bytes())
    t = Text.model_validate_json(json.dumps(raw["text"]))
    names = tuple(raw["names"])
    try:
        if raw["document"] is None:
            data = asdict(layout(t, names))
        else:
            doc = Document.model_validate_json(json.dumps(raw["document"]))

            def fits(s):
                try:
                    layout(t.model_copy(update={"content": s}), names)
                    return True
                except TypeFailure as e:
                    if e.code != "TYPOGRAPHY_LAYOUT_OVERFLOW":
                        raise
                    return False

            data = dict(document=group(doc, fits).model_dump(mode="json"))
    except TypeFailure as e:
        data = dict(failure=e.code)
    Path("out.json").write_text(json.dumps(data))


if __name__ == "__main__":
    worker()
