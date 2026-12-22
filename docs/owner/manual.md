# Owner manual

[First installation and project](../../QUICKSTART.md) · [Chat examples](prompts.md) · [Roman Urdu](roman-urdu.md)

## Before you work

Use Ubuntu 24.04 x86-64 on local disk. From the checkout, run `source .venv/bin/activate` for every new shell. Check `studio doctor --json` for tools, filters, fonts, local model integrity, free resources and database health. Check `studio status --json` for leases and admission. The doctor detects capabilities. Test a representative shot before planning a long job.

For separate private storage, create a local directory and put `--workspace /absolute/path` immediately after `studio` on every command. Run status and acquisition init-assets there once. The application and speech model live in the checkout. Voice and vision models resolve against the workspace. Use `studio config show --json` and `studio config validate --json` before changing settings. [Defaults](../../config/studio.json) show the safe single-worker policy. Keep local changes private. Never lower reserve thresholds to force a job.

### Optional resources

```bash
python3 scripts/setup.py
python3 scripts/setup.py --speech
# Alternative with a local folder containing all four verified files
python3 scripts/setup.py --speech-from "$HOME/Downloads/tiny"
uv lock --check
uv lock --check --project workers/speech
```

Choose one setup command. Recommended installs the analysis and creation groups. Only the speech options install weights. Tiny uses CPU int8. The model folder contains config.json, tokenizer.json, vocabulary.txt and model.bin. If a file differs, preserve it separately and reinstall into a fresh folder. Review [notices](../../NOTICES.md) before obtaining model files. For additional providers, copy an authorized file into the path below, then recheck doctor.

| Feature | Workspace target | Expected SHA-256 |
| --- | --- | --- |
| [Person matte](https://github.com/opencv/opencv_zoo/tree/main/models/human_segmentation_pphumanseg) | `models/vision/human_segmentation_pphumanseg_2023mar.onnx` | `552d8a984054e59b5d773d24b9b12022b22046ceb2bbc4c9aaeaceb36a9ddf24` |
| [Neural voice cleanup](https://github.com/richardpl/arnndn-models/tree/0fda24c46d78f0207d820bb970fbe85c1971b39c) | `models/voice/std.rnnn` | `6b8943dc4a9b6b24425873992a44f29c0577503276456af46a8854774faeb294` |

Use `sha256sum` to compare the exact file. Never run a model installer from media metadata. Region tracking, hand-authored masks and conventional filtering are available without these optional weights.

## Organize and ingest

```text
Clients/<client>/Projects/<project>/
  Brief/        Raw/          References/    Assets/
  Music/        Feedback/     Previews/      Delivery/v001/
  Project/      (managed project records and revision history)
Assets/
  Images/ Videos/ Personal/ Generated/ Downloaded/
  Music/Personal/ Music/Downloaded/ SFX/ Fonts/
  Textures/ Overlays/ LUTs/ Templates/ Presets/
```

Use `studio client list` and `studio project list --client Studio` to locate existing work. Repeat create to initialize missing empty folders. Avoid case variants, hidden files, links and path fragments. Raw files should be self-contained, upright and square-pixel. Prefer H.264 in MP4 or MOV with one synchronized audio stream, SDR BT.709 and short clips. The probe recognizes more formats than the editor. Normalize an incompatible source to a separate derivative, keep the original and check timing. Use PNG or JPEG for still inserts, sRGB PNG for composed images and authorized PCM WAV for sound work.

Use the importer in the [quickstart](../../QUICKSTART.md) for audiovisual files. Batch import supports one flat folder of ordinary files. The defaults are ten files, 100 MB each and 300 MB total. The dialogue path caps a raw file at 400 MB and individual staged outputs at 240 MB. A successful intake alone cannot guarantee editing. Preserve the source manifest. For local files copied directly, keep credits in Brief. Use `studio media download --help` for approved public URLs only. Never use a restricted link, private credentials or unlicensed music.

Shared assets are available to multiple clients. Keep confidential work project-local. Put shortlisted music in project Assets for director selection. Music is also available as a listening folder. Place personal sounds in global SFX and fonts in Fonts when reuse is allowed. Scan with `studio assets --scope project --client Studio --project Interview scan`. The assistant can specify local assets, generate procedural designs and prepare prompts for an optional authorized image provider. No external generation or upload is implicit. Review likeness, product shape, alpha, edges, attribution and license before using a result.

## The editing loop

```bash
edit=(studio director --client Studio --project Interview)
"${edit[@]}" inspect
"${edit[@]}" status
"${edit[@]}" decisions
"${edit[@]}" scenes
```

Run decisions and scenes after creating a brief. In a chat, name the project, intended audience, platform, goal, exact wording, what to avoid and what must survive the edit. For an ordinary take use start. Its default 30-second target is advisory. Without a frame range it attempts the whole supported take. A bounded example is `start talk.mov "Keep the main idea" --first 250 --frames 150 --captions`. Frame 250 is 10 seconds at 25 fps. Choose boundaries between words.

For detailed work ask the assistant to write a JSON [Brief](../../src/personalstudio/director/models.py) under Brief. Use `brief Clients/Studio/Projects/Interview/Brief/plan.json --dry-run` with the director prefix, then remove `--dry-run`. Only the initial plan uses brief. Attach reference basenames with roles such as pacing, camera, typography and color. Study tempo, visual hierarchy and sound independently. Request original expressions of those observations. If references disagree, record the chosen priority and rationale.

```bash
"${edit[@]}" references
"${edit[@]}" plan
"${edit[@]}" rough
"${edit[@]}" run --quality preview
"${edit[@]}" status
```

Run references only with references selected. Use a full run to obtain a checked review folder. Inspect the returned review.jpg and both videos. For a receipt ID read `receipt ID`. Unresolved questions in pending can block production. A missing file, changed bytes or a validation failure needs attention. Never rename an invalid result to simulate success.

- **Speech and cuts.** Choose en, hi, ur or auto under transcript. Check names, negations, numbers, dialect and code switching. Edit windows use source samples at 16,000 Hz. Scene intervals use output frames with an exclusive end. Use reviewed cue lines, preserve speaker context, and check the VTT against the cut. Use a supported 24, 25, 30, 24000/1001 or 30000/1001 frame rate. Advanced multilingual shaping needs individual visual checks.
- **Image and motion.** Start with the subject, choose framing, then add one readable emphasis at a time. Landscape title scenes need project Assets/Serif.ttf and Sans.ttf by default. Configure alternate names in style. Keep title scenes between 24 and 180 frames. Place still scenes with layout insert inside the edit. Check safe margins and every transition. Use a region track only when it holds the subject. Inspect masks over light and dark backgrounds and at occlusions. A lost track needs review. Landscape motion briefs use contiguous folio or product scenes, no raw input and picture projections. The renderer also supports bounded RGBA overlays. Preserve their alpha interpretation.
- **Voice, beds and sound.** Compare enhanced and original levels. Start with modest high-pass filtering and conservative denoising. Listen for pumping, missing consonants and clicks. Use one credited local bed with its license, or a synthesized bed. Use scene accents selectively. Check the reported loudness, true peak and dialogue audibility on speakers and headphones.
- **Color.** Use a neutral baseline, check exposure and white balance, then grade while protecting skin and important labels. Compare the decoded SDR output. The integrated path restricts external LUTs and matte bindings. Use specialized commands for registered studies.

## Revisions, quality and export

Use `revise FILE --dry-run` before `revise FILE`. See the [working example](../../QUICKSTART.md). Changes replace top-level fields. Preserve unrelated fields of nested objects. Use scenes keyed by scene ID for precise patches. To restore, supply the active parent, feedback and restore set to the earlier revision hash. This creates a child. Existing approvals are separate. Never auto-approve an editorial snapshot.

| Quality | 16:9 | 9:16 | 1:1 | 4:5 |
| --- | --- | --- | --- | --- |
| draft | 640×360 | 360×640 | 480×480 | 400×500 |
| preview | 1280×720 | 720×1280 | 720×720 | 720×900 |
| high | 1920×1080 | 1080×1920 | 1080×1080 | 1080×1350 |

Draft uses lower-resolution effects and a streamed picture proxy for sources above 720 short-side pixels. It retains the original source clock. High renders from source. Check at native size. Original requires a matching upright source. For custom use `--quality custom --width 768 --height 432 --crf 15`. Use even dimensions, 240–1920 per side, at most 2,073,600 pixels and the exact brief aspect. CRF 12–23 sets the source-picture encode. Grade and composition also have their own quality settings. Use standard sizes for motion studies. Framing defaults to smart. Choose fit for bars, fill for intentional cropping or background for blurred extension. A change of aspect or frame rate needs an editorial revision.

Review at export settings first. Run `deliver REVISION --quality high`, then `verify-delivery v001`. The three files share the same editorial spine. Voice is mono PCM16 at 48 kHz without music. Simple uses original dialogue and clean picture. Final carries the approved design choices and stereo mix. Both MP4s use software H.264, 8-bit yuv420p and 48 kHz AAC. Inspect black, jump and freeze candidates and listen across cuts. Review speaker clearance, graphic overflow and final credits by eye. No automatic check certifies the meaning, rights, beauty or lip sync of the input. Partial folders are never valid deliveries.

## Recovery and backup

```bash
studio status --json
"${edit[@]}" status
"${edit[@]}" resume --quality preview
"${edit[@]}" cleanup --days 30
```

Recreate the Bash array in a new shell. Use the same original quality, framing and custom dimensions. The runner rechecks completed dependencies and recovers expired, demonstrably dead work. Do not kill another process or remove a live lock. For changed sources, restore the matching bytes or make an explicit child. For resource pauses close other applications, free unrelated disk space safely and retry. If no package was published, inspect any partial folder and retry delivery. Never overwrite a version.

Cleanup reports workspace-wide eligible bytes. After reviewing the list and ensuring all projects are idle, use `"${edit[@]}" cleanup --days 30 --apply`. Only verified disposable cache entries and selected terminal job scratch are eligible. Unrecognized files, links, successful review bundles, durable analysis, models and deliveries need separate care. A cache quota may require a new workspace. Never discard .state to free space.

When idle, back up Clients, Assets, .state, .cache, selected model files, configuration and the matching source revision together. Keep the same private directory structure and verify a restored copy. If the database check fails, stop writing and restore a known good backup. If the browser stamp is stale rerun setup. A dependency checker may report SceneDetect's GUI OpenCV requirement. The locked headless package supplies cv2. Avoid installing both variants. If an optional engine fails, inspect its doctor report before proceeding.
