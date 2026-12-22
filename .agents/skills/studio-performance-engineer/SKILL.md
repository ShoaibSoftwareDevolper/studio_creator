---
name: studio-performance-engineer
description: "Choose a bounded local workflow or diagnose measured render cost under PersonalStudio resource limits; exclude speculative optimization and automatic budget weakening."
---

# Performance and resource decisions

Use when a scene is too expensive, a job is refused, a performance comparison is requested or a preview strategy needs qualification. Do not turn an ordinary prose task into a hardware audit or optimize unmeasured code without a reason.

## Workflow and decisions

Use the actual doctor/config/status commands; inspect per-field provenance rather than assume a host profile changed the settings. Preserve one heavy job, one browser worker, four-CPU budget, 4GiB sampled RSS ceiling, 3GiB available-memory reserve, 8GiB disk stop, 12GiB preferred scratch and 4GiB cache unless the owner deliberately changes configuration. Admission plus an atomic JobStore claim are separate obligations.

If refused, wait or reduce the real workload: lower preview resolution, shorten the diagnostic interval, bake static layers once, reduce unnecessary live blur or process sequentially. Do not lower reserves to make the same request pass. Estimate scratch including staging; cache quota is not a promise of zero extra disk use. Returned cache paths have no active-use lease.

Measure comparable bounded workloads with tool/version, dimensions/rate, input identities, wall time and sampled RSS. Separate startup from sustained-cost interpretation and avoid extrapolating a tiny scene to a long film. Shared GPU memory is system memory, not dedicated VRAM; compiled encoder names do not prove acceleration. Preserve browser sandbox flags.

## Quality, recovery and example

Check that the cheaper preview still tests the intended defect: a low-resolution draft cannot prove final hair edges or small-text legibility. Keep a full-resolution short crop/frame qualification when tools exist. Exact timing and editorial intent survive performance simplification.

Verify weights and hashes offline. Budget PNG derivatives and one CPU analysis worker before starting.

Use sequential speech and preview workers. Verify the analysis key and publication receipt before resuming. Stop when the reserve is unavailable.

## Local use

Follow [workspace rules](../../../AGENTS.md) and the [owner manual](../../../docs/owner/manual.md). Inspect the actual inputs and active revision before recommending a change. Distinguish a proposed treatment from a rendered, checked result. Return the decision, evidence, uncertainty and next review step.
