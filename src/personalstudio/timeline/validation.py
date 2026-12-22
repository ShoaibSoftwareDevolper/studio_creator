"""No rendering or storage authority. Validate whole candidate, including inactive entities."""

from collections import defaultdict

from personalstudio.core.serialization import canonical_json_bytes

from .models import AUDIO, Timeline, require


def unique(items):
    result = {}
    for x in items:
        require(x.id not in result, "DUPLICATE_ID", x.id)
        result[x.id] = x
    return result


def graph_check(graph, assets):
    scenes = unique(graph.scenes)
    nodes = unique(n for s in graph.scenes for n in s.nodes)
    require(
        len(nodes) <= 2048 and sum(len(c.keys) for n in nodes.values() for c in n.curves) <= 8192,
        "GRAPH_LIMIT_EXCEEDED",
        "nodes/keys",
    )
    deps = {}
    for scene in graph.scenes:
        orders = set()
        members = unique(scene.nodes)
        deps[("scene", scene.id)] = [("node", n.id) for n in scene.nodes]
        for n in scene.nodes:

            def check(ok, node=n):
                require(ok, "SCENE_REFERENCE_INVALID", node.id)

            check(n.active.end <= scene.duration and (n.parent, n.order) not in orders)
            orders.add((n.parent, n.order))
            edges = deps[("node", n.id)] = []
            if n.parent:
                p = members.get(n.parent)
                check(
                    p
                    and p.kind == "group"
                    and p.active.start <= n.active.start
                    and p.active.end >= n.active.end
                )
                edges.append(("node", n.parent))
            if n.nested:
                check(n.nested in scenes and n.active.count <= scenes[n.nested].duration)
                edges.append(("scene", n.nested))
            for refs, kind in ((n.masks, "mask"), (n.effects, "effect")):
                check(len(set(refs)) == len(refs))
                for ref in refs:
                    dep = members.get(ref)
                    check(
                        dep
                        and dep.kind == kind
                        and dep.active.start <= n.active.start
                        and dep.active.end >= n.active.end
                    )
                    edges.append(("node", ref))
            for asset, kind in (
                (n.asset, "matte" if n.mask else "image"),
                (n.text.font_asset if n.text else None, "font"),
                *(
                    (font, "font")
                    for font in (n.text.typeset.fallback if n.text and n.text.typeset else ())
                ),
            ):
                if asset:
                    check(asset in assets and assets[asset].kind == kind)
    # Iterative dependency removal also bounds the longest path through shared subgraphs.
    reverse = defaultdict(list)
    for key, links in deps.items():
        for dep in links:
            reverse[dep].append(key)
    counts = {key: len(v) for key, v in deps.items()}
    ready = [k for k, n in counts.items() if not n]
    depths = defaultdict(lambda: 1)
    while ready:
        k = ready.pop()
        for r in reverse[k]:
            depths[r] = max(depths[r], depths[k] + 1)
            require(depths[r] <= 32, "GRAPH_LIMIT_EXCEEDED", r[1])
            counts[r] -= 1
            if counts[r] == 0:
                ready.append(r)
    for k, num in counts.items():
        require(num == 0, "SCENE_GRAPH_CYCLE", k[1])
    return scenes


def validate(t: Timeline):
    require(len(canonical_json_bytes(t)) <= 900000, "TIMELINE_LIMIT_EXCEEDED", "document")
    sources, tracks, clips = (unique(xs) for xs in (t.sources, t.tracks, t.clips))
    for seq in (t.gaps, t.transitions, t.markers):
        unique(seq)
    for s in t.sources:
        require(s.project_id == t.project_id, "SOURCE_BINDING_MISMATCH", s.id)
    require(sum(x.role == "primary" for x in t.tracks) <= 1, "TRACK_OVERLAP_INVALID", "primary")
    scenes = graph_check(t.graph, unique(t.assets))
    require(
        sum(len(k.keys) for s in t.graph.scenes for n in s.nodes for k in n.curves)
        + sum(len(c.audio.automation.keys) for c in t.clips if c.audio and c.audio.automation)
        <= 8192,
        "GRAPH_LIMIT_EXCEEDED",
        "total keys",
    )
    cfg = t.settings
    groups, spans = defaultdict(list), defaultdict(list)
    for m in t.markers:
        require(m.frame < cfg.duration, "CLIP_MAPPING_INVALID", m.id)
    for x in (*t.gaps, *t.clips):
        require(
            x.track in tracks and 0 < x.span.count and x.span.end <= cfg.duration,
            "CLIP_MAPPING_INVALID",
            x.id,
        )
        spans[x.track].append(x)
    for g in t.gaps:
        require(
            (tracks[g.track].role in AUDIO) == (g.kind == "silence"), "CLIP_MAPPING_INVALID", g.id
        )
    for track, items in spans.items():
        furthest = gap_end = 0
        for x in sorted(items, key=lambda v: v.span.start):
            gap = hasattr(x, "kind")
            require(
                x.span.start >= furthest
                or (tracks[track].overlap and not gap and x.span.start >= gap_end),
                "TRACK_OVERLAP_INVALID",
                x.id,
            )
            if gap:
                gap_end = x.span.end
            furthest = max(furthest, x.span.end)
    for c in t.clips:
        tr = tracks[c.track]
        require((tr.role in AUDIO) == bool(c.audio), "CLIP_MAPPING_INVALID", c.id)
        if c.source:
            s = sources.get(c.source)
            require(
                s
                and s.kind == ("audio" if c.audio else "video")
                and tr.role not in ("graphics", "typography", "captions"),
                "SOURCE_BINDING_MISMATCH",
                c.id,
            )
            require(
                s.first.fraction <= c.source_in.fraction
                and c.source_out(cfg.fps) <= s.limit.fraction,
                "SOURCE_RANGE_INVALID",
                c.id,
            )
        else:
            require(
                c.scene in scenes
                and tr.role in ("graphics", "typography", "captions", "overlay", "broll")
                and (c.source_in.fraction * cfg.fps.fraction).denominator == 1
                and c.source_out(cfg.fps) * cfg.fps.fraction <= scenes[c.scene].duration,
                "SCENE_REFERENCE_INVALID",
                c.id,
            )
        if c.link:
            groups[c.link].append(c)
    for name, pair in groups.items():
        require(
            len(pair) == 2 and {tracks[x.track].role for x in pair} == {"primary", "dialogue"},
            "CLIP_MAPPING_INVALID",
            name,
        )
        a, b = pair
        sa, sb = sources[a.source], sources[b.source]
        require(
            sa.ingestion_id == sb.ingestion_id
            and a.span == b.span
            and a.enabled == b.enabled
            and sa.origin.fraction + a.source_in.fraction
            == sb.origin.fraction + b.source_in.fraction,
            "CLIP_MAPPING_INVALID",
            name,
        )
    used = set()
    handles = defaultdict(int)
    for tr in t.transitions:
        a, b = clips.get(tr.left), clips.get(tr.right)
        require(
            a
            and b
            and a.track == b.track
            and tracks[a.track].role == "primary"
            and a.span.end == b.span.start
            and a.enabled
            and b.enabled
            and a.id not in used,
            "CLIP_MAPPING_INVALID",
            tr.id,
        )
        used.add(a.id)
        require((tr.before + tr.after == 0) == (tr.kind == "cut"), "CLIP_MAPPING_INVALID", tr.id)
        handles[a.id] += tr.before
        handles[b.id] += tr.after
        require(
            a.source_out(cfg.fps) + tr.after / cfg.fps.fraction <= sources[a.source].limit.fraction
            and b.source_in.fraction - tr.before / cfg.fps.fraction
            >= sources[b.source].first.fraction,
            "SOURCE_RANGE_INVALID",
            tr.id,
        )
    for id, length in handles.items():
        require(length <= clips[id].span.count, "CLIP_MAPPING_INVALID", id)
    return t
