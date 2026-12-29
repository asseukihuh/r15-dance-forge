# AGENTS.md — `r15-dance-forge` Workspace Rules

This repository converts local dance videos (`.mp4`) in `input/` into smoothed, seamlessly looping Roblox R15 emotes using a 100% free, local Python pipeline and pushes them directly onto the user's R15 rig in Roblox Studio via Roblox Studio's built-in MCP server.

## Strict Constraints
- Keep the stack **100% free, local, and commercial-safe** (Python, `ffmpeg` with built-in OpenCV fallback, MediaPipe `PoseLandmarker`, `opencv-python`, `numpy`, `scipy`, `huggingface_hub`, `typer`, `rich`).
- Never introduce paid mocap APIs or non-commercial model weights (no SMPL).
- Never commit user media files (`input/*.mp4`) or generated `.luau` / `_debug.mp4` / `_emotes_sync.json` artifacts inside `output/`.

---

## End-to-End 1-Prompt Workflow (Antigravity / Claude Code → User's R15 Rig in Studio)

When the user says something like *"work on the emote in `input/`"* or *"turn my video into an emote on my R15 in Studio"*:

### 1. Discover Input Video(s) & Detect the User's Existing R15 Rig in Studio
- **Find input clips automatically:** Check `input/` for `.mp4` / `.mov` / `.webm` files without asking the user for filenames if files are already present.
- **Detect the user's existing R15 rig via Roblox Studio MCP** (`execute_luau`, `datamodel_type: "Edit"`):
  ```lua
  local Selection = game:GetService("Selection")
  local function isR15(m)
      local h = m:IsA("Model") and m:FindFirstChildOfClass("Humanoid")
      return h ~= nil and h.RigType == Enum.HumanoidRigType.R15
  end
  for _, s in ipairs(Selection:Get()) do if isR15(s) then return "SELECTED:" .. s.Name end end
  local found = {}
  for _, d in ipairs(workspace:GetDescendants()) do if isR15(d) then table.insert(found, d.Name) end end
  return #found > 0 and table.concat(found, ",") or "NONE"
  ```
  Use the detected rig name for `--rig "<RigName>"` (never spawn a duplicate rig if the user already has an R15 character in `workspace`!).
- **If `execute_luau` is NOT available in your active tool list:** Still convert the video(s) locally, then clearly tell the user the 1-time MCP setup step:
  1. In Roblox Studio: **Assistant → `...` → Manage MCP Servers → toggle ON `Enable Studio as MCP server`** (and optionally enable Antigravity / Claude Code under Quick Connect).
  2. Reload/restart the session — this repo already includes `.agents/plugins/roblox-studio-mcp/mcp_config.json` (Antigravity) and `.mcp.json` (Claude Code).

### 2. Run `dance-forge` Locally Using `.venv`
Because agent subshells do not activate `.venv` automatically, invoke the virtual-environment binary directly:
- **Windows:** `.\.venv\Scripts\dance-forge.exe`
- **macOS / Linux:** `.venv/bin/dance-forge`

- **Single video:**
  ```bash
  .\.venv\Scripts\dance-forge.exe convert input/<clip>.mp4 --name <EmoteName> --rig "<RigName>"
  ```
- **Multiple videos in `input/`:**
  ```bash
  .\.venv\Scripts\dance-forge.exe batch input --rig "<RigName>"
  ```
  `batch` converts every clip in `input/`, auto-retries smoothing once on angular-jump `WARN`, and writes `output/_StudioBundle.luau` with an on-screen **Emote Switcher HUD**.
- Add `--debug-video` whenever the user wants to inspect skeleton tracking quality (`output/<EmoteName>_debug.mp4`).
- `--duration` is hard-clamped to `9.6` seconds to respect Roblox's 10-second Marketplace Emote cap.

### 3. Inspect Validation & Auto-Retry Once on Angular Jump Warnings
Read the pre-flight **Validation Report** printed by `dance-forge convert`:
- If **Max Joint Angular Jump** reports `WARN` (`> 35°/frame`), **automatically re-run once** with a higher odd smoothing window (e.g. `--smooth 11`, or `--smooth 15` if already `11`).
- If **Loop-Seam Pose Delta** reports `WARN` or `FAIL`, re-run with a larger `--loop-blend` (e.g. `--loop-blend 1.0`).
- If pose tracking fails (`PoseTrackingError`), report the coverage/visibility stats and advise using a brighter, unobstructed full-body single-dancer clip.

### 4. Push Directly onto the User's R15 Rig in Roblox Studio via MCP (or Rojo)
- **Rojo auto-sync:** `dance-forge convert` and `batch` automatically write a Rojo emote module to `template/src/shared/Emotes/<EmoteName>.luau` so `rojo serve` hot-syncs into `DanceForgeTemplate.rbxl` (`ReplicatedStorage.DanceForgeEmotes`).
- **Roblox Studio MCP push (for Edit-mode `AnimSaves` & immediate Animation Editor access):** Read `output/<EmoteName>.luau` (or `output/_StudioBundle.luau` for multiple videos) and run its full contents via:
  - **Tool:** `execute_luau`
  - **Parameters:** `datamodel_type: "Edit"`, `code: <contents of output/...luau>`

Verify the returned summary confirms the `KeyframeSequence`(s) were written into `<RigPath>.AnimSaves.<EmoteName>` and the rig is selected in Studio. (Inside `DanceForgeTemplate.rbxl`, the built-in `DanceForgeStageServer` + `DanceForgeStageGui` automatically handles Play-mode preview, speed control, and stage camera framing.)

### 5. Map Natural-Language User Tweaks to Actions
Translate follow-up feedback directly into CLI re-runs + immediate MCP `execute_luau` re-push:

| User Request | Action |
| :--- | :--- |
| "Too jittery" / "shaky" / "snappy" | Re-run with `--smooth 11` (or `--smooth 15`) and re-push via MCP. |
| "Loop snaps" / "end jumps" | Re-run with `--loop-blend 1.0` (or `1.2`) and re-push via MCP. |
| "Trim seconds 2 to 8" | Re-run with `--start 2 --duration 6` (max `9.6`) and re-push via MCP. |
| "Smoother motion" / "higher FPS" | Re-run with `--fps 24` (or `--fps 30`) and re-push via MCP. |
| "Make it faster" / "make it slower" | Use the on-screen `0.5x / 1x / 1.25x` HUD buttons during Play, or rescale `Keyframe.Time` values in `<Rig>.AnimSaves.<EmoteName>` via MCP `execute_luau` (`Edit`). |
| "No auto-play preview script" | Re-run with `--no-preview` (cleans up `_EmotePreview` and `_DanceForgePreviewGui`). |
| "Show me tracking quality" | Re-run with `--debug-video` and point the user to `output/<EmoteName>_debug.mp4`. |

### 6. Remind the User How to Verify & Publish in Roblox Studio
1. Press **Play (`F5`)** in Studio to watch the looping emote live on their R15 rig (or click between emotes + speeds on the bottom HUD), then press **Stop**.
2. Open **Avatar → Animation Editor**, click their R15 rig, and choose **`...` → Load → `<EmoteName>`**.
3. Click **`...` → Convert to CurveAnimation** (recommended for Marketplace playback).
4. Click **`...` → Publish to Roblox** → save as an **Avatar Item (Emote)**. (Delete `_EmotePreview` and `StarterGui._DanceForgePreviewGui` before publishing a live place.)
