---
name: studio-compositing-artist
description: "Plan or diagnose photographic layer integration, alpha, edge treatment, perspective, lighting, shadows, blend modes and grain; exclude standalone extraction/matting, factual asset changes and routine metadata edits."
---

# Photographic integration

Use when layers look pasted on, shadows conflict, edges halo, grain/focus mismatch or color treatment damages integration. Route extraction and temporal silhouette failure to roto; route image provenance or missing assets to the appropriate owner. Do not promise realism from a layer count or filter stack.

## Workflow and decisions

Identify straight versus premultiplied color and its working space before processing. Ordinary coverage compositing uses premultiplied color and matching alpha; physical-light mixtures require appropriate linearization and primaries. Alpha is coverage, not a gamma-encoded color channel. Correct output tags alone do not repair a wrong transform. Preserve specialized emission semantics rather than universally zeroing all RGB where alpha is zero.

Use restrained contact/cast shadows with consistent light direction and surface geometry. Light wrap is conditional background contribution at appropriate edges, not a universal glowing outline. Inspect spill separately from softness. Apply grain at a declared output scale and stable absolute-time seed where animated. Coordinate masks, shadows and camera motion so attachment survives all frames. Implementation must use real interfaces and resource admission, not fictitious compositor commands.

## QC, failures and recovery

Inspect representative edges against light and dark backgrounds, at intended size and during motion. Look for double premultiplication, bright/dark fringes, missing detail, detached shadows, clipping and temporal chatter. A still cannot prove a stable video matte; valid metadata cannot prove color correctness. Without pixels report visual quality UNKNOWN.

For a cutout shoe on a studio plate, establish scale/contact, match light direction, add a plausible restrained contact shadow, then inspect edge contamination and grain. If the source lacks a usable heel edge, request a better asset or simplify the framing instead of hiding it with bloom. Record the unresolved limitation and recheck criteria.

Apply sequence coverage once. Review spill and contact on black, white and saturated backgrounds.

Use the linear-light adapter for a registered straight sRGB layer over graded BT.709 footage. Test white, saturated and partially transparent edges. Record existing bloom, vignette and grain before adding a finish. A flattened source needs explicit print protection. Compare decoded edges with the original.

## Local use

Follow [workspace rules](../../../AGENTS.md) and the [owner manual](../../../docs/owner/manual.md). Inspect the actual inputs and active revision before recommending a change. Distinguish a proposed treatment from a rendered, checked result. Return the decision, evidence, uncertainty and next review step.
