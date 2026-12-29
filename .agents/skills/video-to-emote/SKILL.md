---
name: video-to-emote
description: >-
  Converts one or more local .mp4 dance videos in input/ into smoothed, seamlessly
  looping Roblox R15 emotes and pushes them directly onto the user's R15 rig in
  Roblox Studio via MCP execute_luau. Use this skill whenever the user asks to turn
  a video or folder of dance clips into Roblox R15 animations or emotes.
---

# Video-to-Roblox R15 Emote Workflow (Antigravity / Claude Code + Studio MCP)

Follow this repeatable procedure whenever the user drops dance video(s) into `input/` and asks to see the emote(s) on their R15 rig in Roblox Studio.

## Step 1: Discover Input Video(s) & Detect the User's R15 Rig in Studio
1. List video files inside `input/` (`*.mp4`, `*.mov`, `*.webm`). Do not ask the user for filenames if files are already in `input/`.
2. Query the user's open Roblox Studio project using MCP `execute_luau` (`datamodel_type: "Edit"`) to detect their existing R15 rig (checking `Selection` first, then `workspace`):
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
3. If `execute_luau` is not connected yet, still run Step 2 locally and remind the user to enable **Assistant → `...` → Manage MCP Servers → Enable Studio as MCP server** in Roblox Studio and reload MCP (`.agents/plugins/roblox-studio-mcp/mcp_config.json` and `.mcp.json` are already pre-configured in the repo).

## Step 2: Run Local Conversion Using `.venv`
Invoke the venv CLI directly so fresh subshells never miss `PATH`:
- **Windows:** `.\.venv\Scripts\dance-forge.exe`
- **macOS / Linux:** `.venv/bin/dance-forge`

- **Single video:**
  ```bash
  .\.venv\Scripts\dance-forge.exe convert input/<clip>.mp4 --name <EmoteName> --rig "<DetectedRigName>"
  ```
- **Multiple videos:**
  ```bash
  .\.venv\Scripts\dance-forge.exe batch input --rig "<DetectedRigName>"
  ```

## Step 3: Check Validation & Auto-Retry Once
- For single-video `convert`: if **Max Joint Angular Jump** reports `WARN` (`> 35°`), automatically re-run once with `--smooth 11` (or `current_smooth + 4`, odd). (`batch` does this automatically.)
- If **Loop-Seam Pose Delta** is `WARN` or `FAIL`, re-run with `--loop-blend 1.0`.

## Step 4: Push Emote(s) Directly into Roblox Studio via MCP (and Rojo)
1. Notice `convert` / `batch` automatically writes a Rojo module into `template/src/shared/Emotes/<EmoteName>.luau` for live `rojo serve` sync with `DanceForgeTemplate.rbxl`.
2. Read `output/<EmoteName>.luau` (single clip) or `output/_StudioBundle.luau` (multiple clips).
3. Call MCP `execute_luau` with:
   - `datamodel_type`: `"Edit"`
   - `code`: full text of the `.luau` file
4. Confirm the returned output shows the `KeyframeSequence`(s) were written into `<Rig>.AnimSaves` and the user's R15 rig is selected in Studio.

## Step 5: Handle Iterative Tweaks
- **Jitter / snaps:** re-run with `--smooth 11` or `--smooth 15`, then re-push via `execute_luau`.
- **Loop jump:** re-run with `--loop-blend 1.0` or `--loop-blend 1.2`, then re-push.
- **Trimming:** re-run with `--start <sec> --duration <end - start>` (clamped to `<= 9.6s`), then re-push.
- **Speed:** use the Play-mode `0.5x / 1x / 1.25x` HUD buttons or rescale `Keyframe.Time` via `execute_luau`.

## Step 6: Share Final Verification & Publishing Steps
1. Press **Play (`F5`)** in Roblox Studio to watch the looping emote live on your R15 rig, then press **Stop**.
2. Open **Avatar → Animation Editor** → click your R15 rig → **`...` → Load → `<EmoteName>`**.
3. Click **`...` → Convert to CurveAnimation**.
4. Click **`...` → Publish to Roblox** → save as **Avatar Item (Emote)**.
