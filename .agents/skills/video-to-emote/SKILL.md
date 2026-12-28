---
name: video-to-emote
description: >-
  Converts a local .mp4 dance video into a smoothed, seamlessly looping Roblox R15
  emote and pushes it into Roblox Studio via MCP execute_luau. Use this skill when
  the user asks to turn a video or dance clip into a Roblox R15 animation or emote.
---

# Video-to-Roblox R15 Emote Workflow

Follow this repeatable procedure to turn a local dance clip into a live, looping Roblox R15 emote inside Roblox Studio.

## Prerequisites
- If the user has not run `dance-forge` before in this environment, run `dance-forge doctor` first to verify Python, `ffmpeg`, required packages, and MediaPipe `.task` model cache status.
- If `ffmpeg` is missing from `PATH`, stop and share the platform install command from `dance-forge doctor` before retrying.

## Step 1: Identify Target Rig & Clip Parameters
- Confirm the input video path (typically under `input/`), desired emote name (`--name`), optional trim window (`--start`, `--duration`, max `9.6s`), and target R15 rig name (`--rig`, default `Rig`).
- If Roblox Studio MCP is connected and the rig name is unknown, run a read-only `execute_luau` (`datamodel_type: "Edit"`) snippet to list `Model` instances in `workspace` with a `Humanoid` child.

## Step 2: Run Local Conversion
Run `dance-forge convert`:

```bash
dance-forge convert <video_path> --name <EmoteName> --rig <RigName>
```

Include optional flags requested by the user (`--start`, `--duration`, `--fps`, `--smooth`, `--loop-blend`, `--model full|heavy`, `--debug-video`, `--no-preview`).

## Step 3: Check Validation & Auto-Retry Once
Inspect the **Pre-Flight Roblox Marketplace Emote Validation** table printed by the CLI:
- If **Max Joint Angular Jump** is `WARN` (`> 35°`), automatically re-run `dance-forge convert` **once** with `--smooth 11` (or `current_smooth + 4`, keeping it odd).
- If **Loop-Seam Pose Delta** is `WARN` or `FAIL`, re-run with `--loop-blend 1.0`.
- If validation returns `PASS` (or acceptable `WARN` after the single retry), proceed to Step 4.

## Step 4: Push Emote into Roblox Studio via MCP
1. Read the generated script at `output/<EmoteName>.luau`.
2. Call Roblox Studio MCP `execute_luau` with:
   - `datamodel_type`: `"Edit"`
   - `code`: full text of `output/<EmoteName>.luau`
3. Verify the Studio output confirms:
   `[r15-dance-forge] Imported '<EmoteName>' (...) into workspace.<RigName>.AnimSaves.<EmoteName>`.

## Step 5: Handle Iterative Tweaks
If the user requests adjustments after previewing in Studio:
- **Jitter / snaps:** re-run with `--smooth 11` or `--smooth 15`, then re-push via `execute_luau`.
- **Loop jump:** re-run with `--loop-blend 1.0` or `--loop-blend 1.2`, then re-push.
- **Trimming:** re-run with `--start <sec> --duration <end - start>` (clamped to `<= 9.6s`), then re-push.
- **Playback speed:** update `Keyframe.Time` scaling in `workspace.<RigName>.AnimSaves.<EmoteName>` (ensuring total duration stays `<= 10.0s`) or call `track:AdjustSpeed(...)` inside `_EmotePreview` via `execute_luau`.

## Step 6: Share Manual Studio Publishing Checklist
Close by reminding the user of the final Studio UI steps:
1. Click **Play** to watch the live preview on `workspace.<RigName>`, then **Stop**.
2. Open **Avatar → Animation Editor** → select `<RigName>` → **`...` → Load → `<EmoteName>`**.
3. Click **`...` → Convert to CurveAnimation**.
4. Click **`...` → Publish to Roblox** → save as **Avatar Item (Emote)**.
