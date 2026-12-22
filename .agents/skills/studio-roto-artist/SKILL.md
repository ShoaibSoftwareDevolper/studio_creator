---
name: studio-roto-artist
description: "Plan, execute bounded local previews or review foreground extraction, holdout mattes, hair, blur, spill, occlusion and temporal edge stability; exclude general color grading, camera design and claims that unqualified models provide reliable automatic masking."
---

# Roto and temporal matte review

Use when a subject must be separated, text must pass behind it, or a video matte loses detail, drifts or flickers. Do not trigger for an already approved still cutout needing only layout. Distinguish segmentation labels from fractional alpha matting; one does not automatically supply the other.

## Workflow and decisions

Define foreground/background/unknown regions and preserve authentic fractional coverage where needed. Separate boundary placement, edge softness and foreground color contamination. Avoid global erosion, feather or opacity smoothing as a substitute for local diagnosis. For a short bounded span, manual corrections may be more predictable than an unqualified model.

Temporal propagation and optical flow are hypotheses to inspect. Brightness constancy, texture and visibility assumptions can fail; reflections and aperture ambiguity defeat naive tracking. Recurrent model papers do not prove quality, speed, licensing or AMD compatibility here. Reacquire after occlusion instead of inventing hidden silhouettes. Any later model execution must pass actual resource admission and job claiming; do not install heavy dependencies or lower memory reserves merely to finish a plan.

## QC, failures and recovery

Compare consecutive frames and playback on contrasting backgrounds at delivery size. Review missing body parts, hair detail, edge chatter, trails, spill, incorrect holdouts and motion-blur coverage. Raw alpha differences can measure legitimate movement, while a frozen wrong mask can look numerically stable. Combine measurements with inspected evidence; quality is UNKNOWN when frames are unavailable.

For text behind a presenter, inspect hair and gesturing hands during each letter crossing. If fast fingers cannot be separated reliably, shorten the effect to a clean interval, move the text or use a full-frame composition. Return the failing frame range and fallback; never label the mask production-ready from one successful preview.

Match the plate hash, dimensions and presentation clock to the matte. Inspect the head turn and the neck as well as the face. Restrict color selection to the person before softening a hue boundary. Keep eye and lip detail. A lost key must disable the treatment until a reviewed anchor supports it. Inspect the inverse matte against walls and hair.

## Local use

Follow [workspace rules](../../../AGENTS.md) and the [owner manual](../../../docs/owner/manual.md). Inspect the actual inputs and active revision before recommending a change. Distinguish a proposed treatment from a rendered, checked result. Return the decision, evidence, uncertainty and next review step.
