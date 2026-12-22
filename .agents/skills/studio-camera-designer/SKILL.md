---
name: studio-camera-designer
description: "Plan motivated framing, zooms, camera paths, perspective or conservative 2.5D parallax; exclude routine image resizing, random shake and unsupported reconstruction of unseen photographic content."
---

# Motivated camera and layered depth

Use when camera movement or framing can reveal a relationship, guide attention or resolve a scene's depth. Do not add zooms to every shot or shake to imply importance. A precise static crop request does not require a camera choreography exercise.

## Workflow and decisions

Separate moving the camera from changing focal length: perspective depends on viewpoint, while a fixed-viewpoint zoom changes framing. Define a projective or orthographic model rather than mixing their assumptions. For 2.5D, record the near/far order and use conservative parallax; a flat photograph provides neither reliable geometry nor hidden pixels. Check occlusion boundaries, horizon, source crop and potential disocclusion before committing to the path. Do not invent evidence behind a subject to preserve a dramatic move.

Coordinate camera easing with subject movement and text reading windows. Stop or simplify the camera before important information must be read. Record exact phase boundaries through the shared timebase; use absolute-time evaluation and coherent subframe camera samples if a future renderer supports blur. Use bounded source crops/proxies and existing resource admission rather than unqualified 3D dependencies.

## QC, failures and recovery

Inspect destination framing, near-plane clipping, source-edge exposure, scale changes, verticals/horizon, occlusion and caption readability across formats. Quality is UNKNOWN without actual frames/playback. If depth is uncertain, reduce travel, collapse depth groups or use a cut; do not call stretched pixels a realistic reconstruction.

For an archival portrait, anchor the eyes, reserve space for attribution and propose a small lateral move only if the separation and clean plate support it. If hair edges expose gaps, return a stable crop with a restrained reveal and document the tradeoff. Preserve the original photograph and label the plan as design work.

## Local use

Follow [workspace rules](../../../AGENTS.md) and the [owner manual](../../../docs/owner/manual.md). Inspect the actual inputs and active revision before recommending a change. Distinguish a proposed treatment from a rendered, checked result. Return the decision, evidence, uncertainty and next review step.
