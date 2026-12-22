"""Project-scoped bindings, original materials and canonical scene compilation."""

import io
import sys
from fractions import Fraction
from pathlib import Path

from personalstudio.core.hashing import content_hash
from personalstudio.core.serialization import canonical_json_bytes as encode
from personalstudio.creation.models import Recipe as Material
from personalstudio.editorial.speech import check, put, verified
from personalstudio.intelligence.models import Recipe
from personalstudio.mixing.library import register
from personalstudio.rendering.service import Renderer
from personalstudio.timeline.revisions import Plan, parse


def renderer(c):
    return Renderer(c.lib.paths.root, c.p.client_id, c.p.id, config=c.lib.config)


def binding(c, path, alias, sha, kind):
    check(Path(path).parent == Path(c.p.path) / "Assets", "Use local project assets")
    r = register(c.lib, path)
    check(r.sha256 == sha, "Changed binding")
    asset = c.lib.prepare(r.catalog_id, alias, kind=kind)
    return dict(id=r.catalog_id, asset=asset.model_dump(mode="json"), meta=r.extraction.metadata)


def surface(c, n):
    lib = c.lib
    recipe = Material(
        id="grain",
        requirement_id=content_hash(n.settings),
        scope="project",
        usage="Negative space behind archive",
        width=1280,
        height=720,
        seed=188,
        layers=[
            dict(
                name="wash",
                op="atmosphere",
                role="background",
                color=c.b.style.ground,
                light="#395454",
                intensity=0.3,
            ),
            dict(
                name="index",
                op="ledger",
                role="texture",
                color=c.b.style.accent,
                opacity=0.065,
                density=24,
            ),
        ],
    )
    with lib.operation("director-material", content_hash(recipe), Recipe(), c.event) as st:
        try:
            lib.paths.write_json(
                st.path / "request.json",
                dict(recipe=recipe.model_dump(mode="json"), sources={}, original="original.png"),
            )
            st.run([sys.executable, "-m", "personalstudio.creation.worker"], label="paper stock")
            data = verified(lib, st.path / "original.png")
            import hashlib

            sha = hashlib.sha256(data).hexdigest()
            path = c.base / "materials" / (sha + ".png")
            put(lib, path, data)
            st.check()
            lib.jobs.succeed(st.job.id, st.job.owner_token, artifacts=[dict(sha256=sha)])
            row = dict(
                recipe=recipe, job=st.job.id, workers=st.telemetry, scratch=st.peak_scratch_bytes
            )
        finally:
            lib.paths.delete_regenerable(st.path)
    return dict(row, file=str(path), sha=sha)


def verify(c, k, d):
    if "file" in d:
        verified(c.lib, d["file"], d["sha"])
    for item in d.get("bindings", []):
        a = item["asset"]
        check(
            c.lib.prepare(item["id"], a["id"], kind=a["kind"]).model_dump(mode="json") == a,
            "Recheck local binding",
        )
    if k.startswith("art-"):
        r = renderer(c)
        for item in d["parts"]:
            check(
                r.inspect(item["job"])["result"]["artifacts"][0] == item["artifact"],
                "Changed artwork",
            )


def fit(c, s, limit):
    from PIL import ImageFont

    font = verified(
        c.lib, Path(c.p.path) / "Assets" / c.b.style.serif, c.files["Assets/" + c.b.style.serif]
    )
    size = c.b.style.size
    log = []
    for attempt in range(c.b.passes + 1):
        width = ImageFont.truetype(io.BytesIO(font), size).getlength(s.title)
        log.append(
            dict(
                pass_number=attempt,
                size=size,
                pixels=width,
                limit=limit,
                text=s.title,
                accepted=width <= limit,
            )
        )
        if width <= limit:
            return size, log
        size = int(size * limit / width * 0.96)
        check(size >= 48, "Rework the title or reserve more space")
    check(False, "Title too wide, review type size")


def design(c, s, items):
    b = c.b
    style = b.style
    count = s.end - s.start
    end = str(count)
    span = dict(start="0", end=end)
    nodes = []
    title = s.layout == "title"
    product = s.layout == "product"

    def node(name, kind, x, y, **params):
        nodes.append(
            dict(
                id=name,
                kind=kind,
                active=span,
                order=len(nodes),
                transform=dict(position=[x, y]),
                **params,
            )
        )
        return nodes[-1]

    def rect(name, x, y, w, h, color):
        node(name, "shape", x, y, size=[w, h], shape="rectangle", fill=color)

    if title:
        rect("card", style.margin - 32, 312, 545, 348, style.ground)
    if s.layout == "folio":
        rect("stock", 0, 0, 1920, 1080, style.ground)
    if s.asset:
        meta = items["Subject"]["meta"]
        w, h = meta["width"], meta["height"]
        movement = s.camera or style.movement
        scale = (
            round(max(1920000 / w, 1080000 / h)) + 6
            if product
            else round(min(840000 / w, 850000 / h))
        )
        a, z = (scale, round(scale * 1.065))
        if movement == "pull":
            a, z = z, a

        def plate(name, kind="image", **params):
            row = node(name, kind, 960 if product else 1380, 540, **params)
            row["transform"].update(anchor=[w // 2, h // 2], scale=[a, a])
            if movement != "still":
                row["curves"] = [
                    dict(
                        version=2,
                        property="scale",
                        keys=[
                            dict(
                                frame="0",
                                value=[a, a],
                                interpolation="cubic",
                                ease=[245, 0, 350, 1000],
                            ),
                            dict(frame=str(count - 1), value=[z, z], interpolation="hold"),
                        ],
                    )
                ]
            return row

        background = plate("hero", asset="Subject")
        if product:
            background["finish"] = dict(
                version=1,
                stack=[
                    dict(
                        kind="sweep",
                        amount=355,
                        width=86,
                        center=[440, 540],
                        to=[1020, 540],
                        tilt=160,
                        ramp=dict(start=6, end=count - 6, initial=0, final=1000),
                    ),
                    dict(kind="bloom", amount=135, sigma=7, threshold=640),
                ],
            )
        elif style.shadow:
            background["finish"] = dict(
                version=1, stack=[dict(kind="shadow", amount=480, sigma=12, offset=[0, 18])]
            )
    x = style.margin
    width = 458 if title else 745
    size, log = fit(c, s, width - 15)

    def text(key, content, y, pt, font, color, start):
        if not content:
            return
        meta = items[font]["meta"]
        t = dict(
            content=content,
            size=pt,
            box=[width, round(1.7 * pt)],
            family=meta["family"],
            font_asset=font,
            weight=meta["weight"],
            line_height=round(1.3 * pt),
            fill=color,
            align="start",
            tracking=0,
            language="en",
            direction="ltr",
            typeset=dict(
                version=1,
                entrance=dict(
                    effect="rise", frames=min(14, count - start - 1), travel=12, unit="block"
                ),
            ),
        )
        row = node(key, "text", x, y, text=t)
        row["active"] = dict(start=str(start), end=end)

    text("index", s.kicker, 356 if title else 300, 32 if title else 38, "Sans", style.accent, 0)
    text("headline", s.title, 405 if title else 385, size, "Serif", style.ink, 3)
    line = 545 if title else 419 + round(size * 1.3)
    rect("rule", x, line, 92, style.rule, style.accent)
    text("credit", s.detail, line + style.spacing // 2, 35 if title else 45, "Sans", style.ink, 8)
    rate = Fraction(b.fps)
    settings = dict(
        duration=end,
        fps=dict(num=str(rate.numerator), den=str(rate.denominator)),
        resolution=dict(width=1920, height=1080),
        sample_rate=48000,
        intermediate_alpha="premultiplied",
        profiles=["voice", "simple", "final"],
        color=dict(
            working_space="bt709",
            working_transfer="srgb",
            compositing_domain="encoded",
            linear_light_required=False,
            output=dict(
                alpha="none",
                matrix="bt709",
                pixel_format="yuv420p",
                primaries="bt709",
                range="limited",
                transfer="bt709",
            ),
        ),
    )
    ops = [dict(op="asset", asset=i["asset"]) for i in items.values()]
    ops.extend(
        [
            dict(op="graph", graph=dict(scenes=[dict(id=s.id, duration=end, nodes=nodes)])),
            dict(op="add_track", track=dict(id="graphics", role="graphics")),
            dict(op="add_clip", clip=dict(id="plate", scene=s.id, span=span, track="graphics")),
        ]
    )
    return dict(schema_version=1, settings=settings, operations=ops), log


def execute(c, n):
    k = n.name
    if k.startswith("surface-"):
        return surface(c, n)
    s = next(s for s in c.b.scenes if s.id == k.split("-", 1)[1])
    if k.startswith("assets-"):
        rows = []
        for name, v in zip(["Serif", "Sans", "Subject"], n.settings["inputs"], strict=False):
            check(Path(v["path"]).name not in c.b.rejected, "Replace rejected artwork")
            rows.append(
                binding(
                    c,
                    Path(c.p.path) / v["path"],
                    name,
                    v["sha"],
                    "image" if name == "Subject" else "font",
                )
            )
        return dict(bindings=rows, asset=s.asset)
    items = {i["asset"]["id"]: i for d in n.deps for i in c[d].get("bindings", [])}
    doc, log = design(c, s, items)
    r = renderer(c)
    st = r.store
    st.base = st.paths.ensure_directory(c.base / "plates" / content_hash(doc))
    st.revisions = st.base / "Revisions"
    st.head_path = st.base / "Timeline/head.json"
    st.intent = st.base / "Timeline/pending.json"
    snap = st.get() if st.head_path.exists() else st.create(parse(Plan, encode(doc)))
    revision = snap.manifest.revision
    length = s.end - s.start
    overlay = c.b.kind == "dialogue"
    step = 32 if overlay else length
    parts = []
    for i in range(0, length, step):
        m = r.render(
            revision,
            s.id,
            i,
            min(i + step, length),
            profile=c.output["plate"],
            backend="skia",
            mode="overlay" if overlay else "movie",
            event=c.event,
            banded=True,
            reuse=True,
        )
        parts.append(
            dict(
                job=m["request"]["job_id"],
                artifact=m["result"]["artifacts"][0],
                workers=m["workers"],
                scratch=m["scratch"],
                quality=m["quality"],
            )
        )
    return dict(
        parts=parts,
        hero=next(a for a in doc["operations"] if a["op"] == "graph")["graph"]["scenes"][0][
            "nodes"
        ][1 if s.layout == "folio" else 0],
        revision=revision,
        plan=content_hash(doc),
        corrections=log,
        bindings=list(items.values()),
    )
