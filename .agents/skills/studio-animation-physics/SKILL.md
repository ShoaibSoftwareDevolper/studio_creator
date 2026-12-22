---
name: studio-animation-physics
description: "Specify or diagnose animation timing, easing, velocity, acceleration, springs, damping, follow-through and temporal blur; exclude static styling, camera framing alone and unrequested physics simulations."
---

# Timing and physical response

Use for floaty or abrupt animation, inconsistent settling, frame-rate dependence, excessive overshoot or shutter artifacts. Do not replace creative direction with numerical tuning. Route composition to motion design and missing/incorrect mattes to compositing or roto.

## Workflow and decisions

For cubic Bézier easing, solve the curve's x-coordinate for normalized time before evaluating y; do not equate the curve parameter with clock time. Distinguish an overshooting transform from a bounded property such as opacity. For springs, declare mass, stiffness, damping, units, initial position/velocity and a settling tolerance. A closed-form unit-step example is not a general retargetable solver. Retargeting should preserve the required state; blindly restarting creates velocity jumps.

Derive samples from absolute exact time using existing FrameRate/rational helpers. Convert to floating point only at an explicitly numerical evaluation boundary. Avoid cumulative per-frame updates. Temporal motion blur needs subframe scene evaluation, coherent camera/mask sampling and linear premultiplied accumulation; averaging unrelated frames is not equivalent. Define shutter interval, sample budget, source handles and shot-boundary behavior.

## QC, failures and recovery

Check endpoints, position/velocity continuity where required, equal-time results across frame rates and chunk boundaries, legal alpha, and convergence without a visible final snap. Numerical checks do not prove pleasant motion; inspect actual playback when available. If resources refuse blur, reduce the proposed sample work or omit it explicitly, never silently lower reserves.

For a heavy card arriving at rest, compare a monotonic ease with a critically damped response using the same arrival window. If the card jitters, inspect time origin and retargeting before increasing damping. Return the selected parameters and review evidence, not a claim that the engine or rendered result exists.

## Local use

Follow [workspace rules](../../../AGENTS.md) and the [owner manual](../../../docs/owner/manual.md). Inspect the actual inputs and active revision before recommending a change. Distinguish a proposed treatment from a rendered, checked result. Return the decision, evidence, uncertainty and next review step.
