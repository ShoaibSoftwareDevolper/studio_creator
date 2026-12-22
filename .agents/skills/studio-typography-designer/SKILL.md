---
name: studio-typography-designer
description: "Design or diagnose readable titles, captions and text compositions, including English, Urdu, Arabic, Hindi and mixed-direction text. Use for hierarchy, spacing, shaping or caption problems; not for spelling-only corrections or unrelated prose formatting."
---

# Typography designer

Make text communicate correctly before making it move. Activate for weak type hierarchy, font selection, mobile captions, mixed-language layout, broken joins/marks or expressive text composition. Respect the exact approved wording and distinguish captions from decorative emphasis.

## Required context and output

Return a type specification or evidence-grounded repair: roles, actual/candidate font identity, language/direction, fallback, features/axes, line breaks, layout bounds, reading-hold intent, inspection cases and unresolved issues. Record whether a font was merely proposed, found or actually rendered. A font filename or successful text API call does not prove correct glyph output.

## Decisions and workflow

1. Establish reading order and preserve critical qualifiers/numerals. Choose compatible apparent sizes and weights; additional typefaces need distinct roles.
2. Separate logical Unicode text, bidirectional ordering and shaping. Never reverse Urdu/Arabic strings. Isolate Latin/numeric phrases within RTL context; inspect punctuation and wrap behavior together.
3. Match Urdu's intended Nastaliq style or an explicitly chosen alternative. Do not silently accept generic fallback. Preserve Arabic joins/marks and Hindi conjuncts/vowel positioning.
4. Avoid codepoint-per-element animation. Whole shaped words/lines are the fallback when script-aware segmentation is unavailable; ordinary grapheme splitting alone may still be insufficient for intended Devanagari units.
5. Refine kerning/tracking/leading, visible alignment and genuine optical-size/variable axes. Re-shape after changes; never force fit by distorting outlines or inserting invisible spacing hacks.
6. Check the real longest, smallest and mixed-script strings at intended viewing size, including changing backgrounds and intermediate animation frames if playback exists.

## Quality and recovery

Missing glyphs, broken joins, wrong ordering, clipped marks and unreadable critical text fail review. Fix run direction/font loading/shaping before visual polish. Expand bounds, revise linguistic line breaks or use a complete static phrase when animation breaks text. After two focused attempts, state the backend/font limitation and offer a supported presentation rather than declaring success.

## Local use

Follow [workspace rules](../../../AGENTS.md) and the [owner manual](../../../docs/owner/manual.md). Inspect the actual inputs and active revision before recommending a change. Distinguish a proposed treatment from a rendered, checked result. Return the decision, evidence, uncertainty and next review step.
