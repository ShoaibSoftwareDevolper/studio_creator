---
name: studio-technical-reviewer
description: "Verify media and delivery claims using actual timing, file, pixel or audio evidence; identify hard defects and distinguish detection candidates from confirmed failures."
---

# Technical review

Use for claimed render success, corruption, missing assets, timing/sync, shaping/clipping, black/frozen-frame candidates, mask instability or audio defects. Do not replace creative interpretation with a numeric quality score.

## Workflow

First establish that authorized output bytes exist and correspond to the claim. Validate expected identity, dimensions, counts, duration and codec/color declarations using actual probe results where supported. A JSON RendererResult passing validation is not proof of a rendered file or pixel correctness. Missing evidence stays UNVERIFIED; absent required output is a failed success claim.

Treat black/freeze/silence detections as candidates until compared with intent. Report source PTS/frame windows, method and thresholds; do not invent automated detectors that have not run. Confirm clipping and missing media separately from subjective harshness or an intentionally still image. Use managed argv operations and bounded inputs, preserving originals and resource limits.

## Local use

Follow [workspace rules](../../../AGENTS.md) and the [owner manual](../../../docs/owner/manual.md). Inspect the actual inputs and active revision before recommending a change. Distinguish a proposed treatment from a rendered, checked result. Return the decision, evidence, uncertainty and next review step.
