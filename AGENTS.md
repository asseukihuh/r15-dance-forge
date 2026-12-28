# AGENTS.md — `r15-dance-forge` Workspace Rules

This repository converts local dance videos (`.mp4`) into smoothed, seamlessly looping Roblox R15 emotes using a 100% free, local Python pipeline and pushes them directly into Roblox Studio via Roblox Studio's built-in MCP server.

## Strict Constraints
- Keep the stack **100% free, local, and commercial-safe** (Python, `ffmpeg`, MediaPipe `PoseLandmarker`, `opencv-python`, `numpy`, `scipy`, `huggingface_hub`, `typer`, `rich`).
- Never introduce paid mocap APIs or non-commercial model weights (no SMPL).
- Never commit user media files (`input/*.mp4`) or generated `.luau` / `_debug.mp4` artifacts inside `output/`.

---

## End-to-End 1-Prompt Workflow (Video → Roblox Studio Emote)

When the user asks to turn a local dance video into a Roblox R15 emote:

### 1. Run `dance-forge convert` Locally
Execute the CLI against the input video (use `.venv` if present):

```bash
dance-forge convert input/<clip>.mp4 --name <EmoteName> --rig <RigName>
```

- Default `--rig` is `Rig`. If the user did not name a rig and Roblox Studio MCP is connected, you may first run a quick read-only `execute_luau` (`datamodel_type: "Edit"`) snippet to list `Model` instances in `workspace` containing a `Humanoid`.
- Add `--debug-video` whenever the user wants to inspect skeleton tracking quality or record a side-by-side demo.
- Remember `--duration` is hard-clamped to `9.6` seconds to respect Roblox's 10-second Marketplace Emote cap.

### 2. Inspect Validation & Auto-Retry Once on Angular Jump Warnings
Read the pre-flight **Validation Report** printed by `dance-forge convert`:
- If **Max Joint Angular Jump** reports `WARN` (`> 35°/frame`), **automatically re-run once** with a higher odd smoothing window (for example `--smooth 11`, or `--smooth 15` if the user already tried `11`).
- If **Loop-Seam Pose Delta** reports `WARN` or `FAIL`, re-run with a larger `--loop-blend` (e.g. `--loop-blend 1.0`).
- If pose tracking fails (`PoseTrackingError`), report the coverage/visibility stats and advise using a brighter, unobstructed full-body single-dancer clip.

### 3. Push `output/<EmoteName>.luau` into Roblox Studio via MCP
Read the generated `output/<EmoteName>.luau` file and run its full contents inside Roblox Studio using the built-in Studio MCP tool:

- **Tool:** `execute_luau`
- **Parameters:** `datamodel_type: "Edit"`, `code: <contents of output/<EmoteName>.luau>`

Verify the returned summary confirms the `KeyframeSequence` was written to `workspace.<RigName>.AnimSaves.<EmoteName>` (and `_EmotePreview` attached unless `--no-preview` was requested).

### 4. Map Natural-Language User Tweaks to Actions
Translate conversational follow-ups directly into CLI re-runs (then re-push via `execute_luau` in `Edit` mode) or targeted Studio Luau edits:

| User Request | Action |
| :--- | :--- |
| "Too jittery" / "shaky" / "snappy" | Re-run `dance-forge convert` with `--smooth 11` (or `--smooth 15`). |
| "Loop snaps" / "end jumps" | Re-run `dance-forge convert` with `--loop-blend 1.0` (or `1.2`). |
| "Trim seconds 2 to 8" | Re-run with `--start 2 --duration 6` (duration = end - start, max `9.6`). |
| "Smoother motion" / "higher FPS" | Re-run with `--fps 24` (or `--fps 30`). |
| "Make it faster" / "make it slower" | Update `_EmotePreview` (`track:AdjustSpeed(1.25)`) or rescale `Keyframe.Time` values in `workspace.<RigName>.AnimSaves.<EmoteName>` via MCP `execute_luau` (`Edit`). |
| "No auto-play preview script" | Re-run with `--no-preview` (which also cleans up `_EmotePreview`). |
| "Use a different rig name" | Re-run with `--rig <TargetRigName>` and re-push via MCP. |
| "Show me tracking quality" | Re-run with `--debug-video` and point the user to `output/<EmoteName>_debug.mp4`. |

### 5. Remind the User of Final Manual Roblox Studio Steps
After a successful MCP push, remind the user that publishing to Roblox Marketplace requires these brief manual Studio UI actions:
1. Press **Play** in Roblox Studio to preview the looping emote live on `workspace.<RigName>` (via `_EmotePreview`), then press **Stop**.
2. Open **Avatar → Animation Editor** and click `<RigName>`.
3. Open the **`...` menu → Load → `<EmoteName>`**.
4. Click **`...` → Convert to CurveAnimation** (recommended for smooth Marketplace playback and modern Roblox tooling).
5. Click **`...` → Publish to Roblox** → save and configure as an **Avatar Item (Emote)**. (Remove `_EmotePreview` before publishing a live place.)
