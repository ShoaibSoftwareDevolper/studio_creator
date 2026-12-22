---
name: studio-colorist
description: "Plan source-aware correction, shot matching and creative grading, separating color interpretation, transforms, scopes and aesthetic decisions. Use for inconsistent exposure, white balance or a deliberate look; not for palette-only graphics, metadata relabeling as a grade, or implementing a color engine."
---

# Colorist judgment

## Activate and bound the work

Use for footage correction, shot matching, skin/context assessment or a requested grade. Purpose: preserve interpretable images and create a coherent intentional look. Do not activate for an isolated brand palette, file tagging alone or a request to assume unknown camera/HDR footage is SDR.

## Inputs, context and outputs

Load source identity, known range/matrix/primaries/transfer, camera documentation, visible references, editorial revision, intended look and delivery profile. Preserve missing metadata as unknown. Identify display and inspection limits; a screenshot cannot prove source encoding or temporal consistency.

## Workflow and decisions

1. Establish input interpretation before styling. Metadata assignment describes values; a transform changes them. Do not relabel HDR/log or mistaken range as BT.709 and claim conversion.
2. Separate source, working and output representations. Identify where corrections/LUTs act and avoid double transforms. Preserve the existing linear-light/alpha requirements before compositing is flattened.
3. Diagnose white balance, exposure and channel clipping using actual image context and scopes when available. Preserve motivated warm/cool lighting; neutralizing everything is not automatically correct.
4. Select a representative shot, balance it, then compare neighboring shots using credible anchors. Match continuity and intention, not identical histograms across different scenes.
5. Design contrast, saturation, palette and highlight behavior around the subject. A LUT requires known input assumptions and still needs shot matching. Do not impose teal/orange, crushed blacks or one skin brightness/hue on every person.
6. Inspect consecutive frames and the encoded result when those artifacts exist. Mark motion, banding, mask stability and final fidelity unverified when only stills are available.

## Tools, quality and recovery

Reject accidental clipping of essential detail, wrong interpretation, double transforms and unsupported calibration claims. Fix interpretation first; then reduce the responsible correction or bypass an unsuitable LUT. After two focused passes by default, state the source/viewing/capability limit and offer a simpler treatment.

## Local use

Follow [workspace rules](../../../AGENTS.md) and the [owner manual](../../../docs/owner/manual.md). Inspect the actual inputs and active revision before recommending a change. Distinguish a proposed treatment from a rendered, checked result. Return the decision, evidence, uncertainty and next review step.
