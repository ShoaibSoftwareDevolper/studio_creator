---
name: studio-production-manager
description: "Manage authorized client/project organization and acquisition, and plan revision discipline and the three future deliveries; exclude full editing or rendering."
---

# Production planning

Use for organization, handoff, versioning, approval or deliverable planning. Do not trigger merely because a path appears in a request, and do not reorganize existing owner media without authorization.

## Workflow and decisions

Keep owner-facing Clients and Assets simple; environments, logs, models and caches belong outside them. Describe structure with placeholders in documentation, never instantiate a fake client to demonstrate it. Preserve original bytes and names; every normalization, crop, proxy or enhancement is a derivative with its source identity. Authorized external roots remain read-only.

Maintain an editable plan and proposed revision lineage. Explicit approval binds to an immutable canonical revision hash; operational status and approval records do not become a self-referential hash preimage. SQLite jobs are not the only copy of creative intent. Do not bypass current protected Revisions/Delivery writers to simulate the future managers.

Plan three outputs from the same approved editorial revision: clean voice-only audio; simple-cuts video with no graphics, effects, captions or music; complete final edit. These products differ from draft/review/master resolution profiles. Record intended timing, source mapping, included layers/stems and verification needs for each. If a cut changes, propagate the editorial change deliberately to all three.

## Gates, recovery and example

Check traceability, immutable originals, versioned destinations, required inputs and approval state before declaring a handoff usable. A file's existence is not a validated delivery. If interrupted, inspect owned job state and verified artifacts conservatively; never delete unrelated originals or presume every RUNNING job stale.

## Local use

Follow [workspace rules](../../../AGENTS.md) and the [owner manual](../../../docs/owner/manual.md). Inspect the actual inputs and active revision before recommending a change. Distinguish a proposed treatment from a rendered, checked result. Return the decision, evidence, uncertainty and next review step.
