# PersonalStudio

Turn an interview into a cut you can revise, compare and deliver locally. A coding assistant translates your brief into a structured plan. PersonalStudio records those choices, runs the media workers and checks the resulting files. You decide whether the cut is faithful, attractive and cleared for use.

[First project](QUICKSTART.md) · [Owner manual](docs/owner/manual.md) · [Roman Urdu](docs/owner/roman-urdu.md) · [Chat examples](docs/owner/prompts.md) · [Dependencies and rights](NOTICES.md)

## What you can make

| Job | Working path | Review carefully |
| --- | --- | --- |
| Talking head | Analyze speech, protect words, trim pauses, reframe, add titles, captions and still inserts | Transcription, meaning, faces, reading time |
| Short vertical | Follow a selected region or use fitted framing, mix dialogue and a bed | Lost tracking, margins on a phone, source resolution |
| Documentary or product sequence | Combine reference observations, local images, masks, camera curves, type, selective color and original cues | These landscape motion studies produce a picture review. They need real dialogue for the three-file workflow. |
| Revision | Change a scene, gain, grade or wording with a parent revision | Read the changed stage list, review affected shots and listen across joins |

The software does not listen for chat messages. Open this checkout in an assistant that can read files and run local commands. Ask it to read [AGENTS.md](AGENTS.md) and relevant workspace skills if discovery is unavailable. A compatible assistant may require network access. Review its data settings before letting it see client work.

## Prepare Ubuntu

Validated on x86-64 Ubuntu 24.04, Python 3.12, uv 0.12.23, FFmpeg and FFprobe 6.1.1, Node 22.22 and npm. Use a local Linux filesystem with no-replace directory rename support. Other operating systems, WSL and network filesystems are unqualified. Use a CPU with roughly six cores and 16 GB RAM. Keep at least 5 GB RAM available and allow 20 GB free disk plus media. Defaults restrict work to one heavy stage, four CPU threads, a 4 GiB sampled process-tree limit and a 3 GiB available RAM reserve. GPU acceleration is optional and never assumed.

Install Git, Python 3.12 with venv support, [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.12.23 through 0.13.x, FFmpeg with libx264, AAC and audio filters, Node 22.22 or later 22.x, npm, ICU 74 and DejaVu Sans Bold. Use Google Chrome at `/opt/google/chrome/chrome` for the optional Remotion path. Local Skia graphics do not require Chrome. System software and driver changes require your approval. See [rights and models](NOTICES.md).

```bash
git clone https://github.com/ShoaibSoftwareDevolper/studio_creator.git
cd studio_creator
python3 scripts/setup.py --speech
source .venv/bin/activate
studio doctor
studio doctor --json
studio status --json
```

The recommended setup without `--speech` installs the two locked Python environments, runs npm ci from the graphics lock, builds the worker and initializes local state. Speech editing needs Tiny. Add `--speech` to fetch the pinned model or `--speech-from /absolute/path/to/tiny` to verify and copy an existing one. For intake only, start with `--core` on a new checkout. Running core sync later removes extra packages from that local environment. Rerun recommended setup to restore them. No model weights are distributed.

## From a brief to a delivery

```bash
studio client create Studio
studio project create Interview --client Studio
studio director --client Studio --project Interview inspect
```

Copy authorized files into `Clients/Studio/Projects/Interview/`. Use `Raw/` for camera originals, `References/` for inspiration and `Assets/` for project images, music, SFX and fonts. Keep written notes in `Brief/` and `Feedback/`. Reusable material belongs in top-level `Assets/`. The [quickstart](QUICKSTART.md) also shows managed imports and the exact revision and export steps.

> Study the reference for pacing only. Keep complete thoughts. Make a simple rough cut, show the transcript uncertainties and wait for my feedback before adding music.

Use `director status` with your client and project to recover the active revision and review location. Give precise time or scene feedback. Use `revise` for changes and `resume` with the original quality options after a pause. `deliver` requires an explicit revision and quality. Local `Delivery/v001/` contains enhanced `Voice.wav`, clean `Simple-Cuts.mp4` and mixed `Final-Edit.mp4`. Run `verify-delivery v001` before sending. Nothing is sent by that command. Inspect workspace-wide disposable data with `director cleanup`. Read [storage and recovery](docs/owner/manual.md) before using `--apply`.

## Limits and privacy

Best suited to short, self-contained SDR sources and supervised review. A 1080p file cannot recover detail missing in the original. No 4K, HDR mastering, automatic translation, guaranteed identity isolation in masks, full multicamera editor or built-in generative image service. Speech recognition, tracking, color assumptions and musical fit require human checks. Keep originals and project state backed up. Never put footage, personal assets, secrets or results in source control. Use an external workspace for sensitive work. A missing model, insufficient memory or a changed input may stop a stage. Read its reason in `status` and resolve it before resuming.
