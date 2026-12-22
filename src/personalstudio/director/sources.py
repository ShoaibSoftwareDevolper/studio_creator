"""Project-only discovery, reference analysis and editorial adapters."""

from pathlib import Path

from personalstudio.editorial import preview, service, speech
from personalstudio.editorial.decisions import Request
from personalstudio.editorial.speech import check
from personalstudio.intelligence.models import Recipe
from personalstudio.intelligence.source import pinned
from personalstudio.masking.store import analyze as mask
from personalstudio.masking.store import inspect
from personalstudio.voice import service as voice


def inventory(lib, p):
    rows = {}
    for role in ["Raw", "References", "Assets", "Previews", "Delivery"]:
        folder = lib.paths.read_path(Path(p.path) / role)
        if not folder.is_dir():
            continue
        for i, path in enumerate(folder.iterdir()):
            check(i < 500, "Narrow the project folder")
            if path.name.startswith(".") or path.is_symlink() or not path.is_file():
                continue
            rows[role + "/" + path.name] = path.stat().st_size
    return rows


def selected(lib, p, b):
    names = [("Raw", b.raw), ("Assets", b.sound.local)]
    names += [("References", r.file) for r in b.references]
    names += [("Assets", s.asset) for s in b.scenes]
    names += [("Assets", k) for k in b.required_assets]
    if any(s.layout not in ("footage", "insert") for s in b.scenes):
        names += [("Assets", b.style.serif), ("Assets", b.style.sans)]
    result = {}
    for role, name in names:
        if name:
            key = role + "/" + name
            path = Path(p.path) / key
            if lib.paths.read_path(path).exists():
                with pinned(lib.paths, path, None, max_bytes=400000000) as (_, sha):
                    result[key] = sha
            else:
                result[key] = None
    return result


def analysis(c, n):
    v = n.settings["source"]
    role = v["path"].split("/")[0]
    args = dict(client=c.p.client_id, project=c.p.id)
    row = c.lib.ingest(str(Path(c.p.path) / v["path"]), register=True, role=role, **args)
    m = c.lib.analyze(
        row["ingestion_id"],
        **args,
        recipe=Recipe(max_seconds=c.b.max_seconds, max_frames=10800, max_images=10, timeout=600),
        event=c.event,
    )
    check(m["source_sha256"] == v["sha"] and "video" in m["measured"], "Select a checked video")
    path = c.lib.base(c.p) / m["ingestion_id"] / m["analysis_id"] / m["job_id"] / "manifest.json"
    v = m["measured"]["video"]
    a = m["measured"].get("audio", {})
    return dict(
        manifest=str(path.relative_to(c.lib.paths.root)),
        job=m["job_id"],
        coverage=m["status"],
        source=m["source_sha256"],
        pacing=v["pacing"],
        motion=v["motion_summary"],
        audio=a.get("sample_count"),
        workers=m.get("telemetry", []),
        scratch=m.get("peak_sampled_scratch_bytes", 0),
    )


def execute(c, n):
    k = n.name
    lib, p, b = c.lib, c.p, c.b
    if k == "raw" or k.startswith("reference-"):
        return analysis(c, n)
    if k == "fusion":
        paths = [c[x]["manifest"] for x in n.deps]
        result = lib.compare(paths) if len(paths) > 1 else {}
        roles = {}
        for i, r in enumerate(b.references):
            for v in r.roles:
                roles.setdefault(v, []).append(dict(index=i, weight=r.weight))
        return dict(
            measured=result.get("references", [c[n.deps[0]]]),
            roles=roles,
            manifest=result.get("path"),
            observations=[x.observation for x in b.references],
            uncertainty="Mixed audio, candidate cuts and encoded color proxies. No automatic style approval.",
        )
    if k == "speech":
        d = speech.transcribe(lib, p, c["raw"]["manifest"], b.transcript, event=c.event)
        check(d["phrases"], "No usable transcript")
        speech.subtitles(lib, d)
        return dict(
            analysis=d["key"],
            phrases=len(d["phrases"]),
            flags=d["flags"][:12],
            folder=d["folder"],
            workers=d["workers"],
            seconds=d["seconds"],
        )
    if k == "tracking" or k.startswith("mask-"):
        src = b.raw if k == "tracking" else c[n.deps[0]]["asset"]
        r = mask(
            lib.paths.root,
            str(Path(p.path) / ("Raw" if k == "tracking" else "Assets") / src),
            n.settings["plan"],
            config=lib.config,
            event=c.event,
        )
        doc = inspect(lib, r["revision"])
        lost = [
            i
            for i, row in enumerate(doc["rows"])
            if (row.get("track") or {}).get("status") == "lost"
        ]
        return dict(**r, lost=lost, edge=doc["rows"][0]["hashes"]["mask"])
    if k == "plan":
        missing = [a for a in b.required_assets if not c.files.get("Assets/" + a)]
        return dict(
            treatment=b.treatment.model_dump(),
            review=b.pending,
            missing=missing,
            art=[
                dict(
                    scene=s.id,
                    visual=s.visual,
                    source=s.asset,
                    priority="local" if s.asset else "footage or original typography",
                    motion=s.camera or b.style.movement,
                    needs_alpha=bool(s.mask),
                    lighting=b.treatment.lighting,
                    canvas=b.aspect,
                )
                for s in b.scenes
            ],
            fusion=b.treatment.fusion,
            approval=None,
        )
    if k == "edit":
        store = service.store(lib, p)
        prev = store.inspect_snapshot().manifest.revision if store.head_path.exists() else None
        r = b.edit.model_dump(exclude={"tracking"})
        r.update(
            manifest=c["raw"]["manifest"],
            analysis=c["speech"]["analysis"],
            expected_head=prev,
            fps=b.fps,
            aspect=b.aspect,
            tracking=c["tracking"]["revision"] if b.edit.tracking else None,
            references=[
                dict(manifest=c[f"reference-{i}"]["manifest"], weight=v.weight)
                for i, v in enumerate(b.references)
                if "pacing" in v.roles
            ],
        )
        if prev:
            old = service.descriptor(lib, p, store.get(prev).timeline)
            if dict(old["request"], expected_head=prev) == Request.model_validate(r).model_dump(
                mode="json"
            ):
                return dict(revision=prev, proposal=old)
            check(prev in c.owned, "Review changed timeline head before editing")
        return service.apply_cut(lib, p, Request.model_validate(r))
    if k in ("voice", "simple", "final"):
        inserts = []
        if k == "final":
            from personalstudio.mixing.library import register

            for ix, item in enumerate(n.settings["inputs"]):
                check(Path(item["path"]).name not in b.rejected, "Replace rejected insert")
                r = register(lib, Path(p.path) / item["path"])
                check(r.sha256 == item["sha"], "Insert changed")
                asset = lib.prepare(r.catalog_id, "insert" + str(ix), kind="image")
                inserts.append(dict(item, provenance=asset.provenance))
        return preview.preview(
            lib,
            p,
            c["edit"]["revision"],
            k,
            event=c.event,
            output=c.output if k != "voice" else None,
            inserts=inserts,
        )
    if k == "enhance":
        return voice.run(lib, p, c["voice"]["job"], b.voice, event=c.event)
    raise ValueError("Unknown input stage")
