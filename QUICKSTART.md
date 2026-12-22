# Your first interview

Use Bash on [the supported Ubuntu setup](README.md). Start with a short, authorized English recording with visible speech and good sound. Keep the same terminal open. Replace the file paths with yours.

### 1. Clone

```bash
git clone https://github.com/ShoaibSoftwareDevolper/studio_creator.git
cd studio_creator
```

### 2. Open this folder in your coding assistant

Ask it to read [the workspace rules](AGENTS.md). Keep private recordings out of external chats.

### 3. Install the local tools

```bash
python3 scripts/setup.py --speech
source .venv/bin/activate
```

This includes the small multilingual transcription model. With an existing set of model files use `--speech-from /absolute/path/to/tiny` in place of `--speech`.

### 4. Check the machine

```bash
studio doctor
studio status --json
```

Look for a healthy database, verified speech and Skia, FFmpeg, FFprobe and enough free resources. Close unused applications if admission is blocked.

### 5. Choose optional features

Use the defaults for a first interview. Neural masking, neural denoising and the browser renderer have separate requirements in the [manual](docs/owner/manual.md). You can leave them off.

### 6. Create the client and project

```bash
studio client create Studio
studio project create Interview --client Studio
project_dir=Clients/Studio/Projects/Interview
edit=(studio director --client Studio --project Interview)
```

### 7. Add footage

Copy a clip into `Raw/` under that project. You can instead import a file or a flat folder. The importer names copies by content hash. Keep the exact filename shown by `inspect`.

```bash
source_file="$HOME/Videos/interview.mov"
studio media import "$source_file" --read-root "$source_file" --client Studio --project Interview --role Raw
"${edit[@]}" inspect
```

### 8. Add references

Copy inspiration clips into `References/`. Alternatively, use the same import command with `--role References` and the correct input path. Tell the assistant what to learn from each clip. Files are never selected just because they are present.

### 9. Add optional assets

Copy permitted images, fonts and audio into `Assets/` under this project. Record credits and usage limits. Use `studio assets --scope combined --client Studio --project Interview scan` for discovery.

### 10. Give the brief

> For Studio / Interview, choose the only Raw clip. Study the first reference for pacing. Make a gentle 16:9 cut and show me uncertain words. Keep music off.

For a plain one-take alternative, begin with exactly one Raw file. Use either the assistant's brief or this command once. The command records your sentence and uses a conservative 25 fps preset. The assistant handles free-form editing requests.

```bash
raw=$(find "$project_dir/Raw" -maxdepth 1 -type f -printf '%f\n')
"${edit[@]}" start "$raw" "Keep the complete take and preserve natural pauses"
"${edit[@]}" plan
"${edit[@]}" run --quality draft
```

### 11. Review

```bash
"${edit[@]}" status
```

Check that `state` is `COMPLETED` and `review` contains a folder. Open its MP4s and listen on headphones. A plan alone has no movie. Read the findings and check the ending.

### 12. Request corrections

> Keep the take. Add a gentle 65 Hz high-pass and let me hear the voice again.

Here is an equivalent structured change for the starter project. Choose a new feedback filename for each revision.

```bash
revision=$("${edit[@]}" status | python3 -c 'import json,sys; print(json.load(sys.stdin)["active"])')
printf '{"parent":"%s","feedback":"Reduce rumble","changes":{"voice":{"highpass":65,"target":-20}}}\n' "$revision" > "$project_dir/Feedback/voice-01.json"
"${edit[@]}" revise "$project_dir/Feedback/voice-01.json" --dry-run
"${edit[@]}" revise "$project_dir/Feedback/voice-01.json"
"${edit[@]}" run --quality preview
```

### 13. Make all three files

After reviewing the current cut, explicitly select its revision. Use `high` for 1080p. Use `preview` for a 720p review package. An interrupted job can resume with `"${edit[@]}" resume --quality high`.

```bash
revision=$("${edit[@]}" status | python3 -c 'import json,sys; print(json.load(sys.stdin)["active"])')
"${edit[@]}" deliver "$revision" --quality high
```

### 14. Verify and locate the files

```bash
"${edit[@]}" verify-delivery v001
ls "$project_dir/Delivery/v001"
```

Use the version actually returned. Check `verified`, listen to `Voice.wav` and compare `Simple-Cuts.mp4` against `Final-Edit.mp4`. Confirm rights, names, caption placement and overall quality yourself. Delivery stays on this computer.

[Roman Urdu](docs/owner/roman-urdu.md) · [More prompts](docs/owner/prompts.md) · [Continue later](docs/owner/manual.md)
