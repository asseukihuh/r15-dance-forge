# r15-dance-forge

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](./LICENSE)
[![CI](https://github.com/YOUR_USERNAME/r15-dance-forge/actions/workflows/ci.yml/badge.svg)](./.github/workflows/ci.yml)
[![100% Free & Local](https://img.shields.io/badge/cost-100%25%20free%20%26%20local-brightgreen)](#architecture)

Convert any local dance video (`.mp4`) — or a whole folder of videos — into **smoothed, seamlessly looping Roblox R15 emotes** directly on your R15 character inside Roblox Studio via **Google Antigravity** or **Claude Code** + **Roblox Studio's official built-in MCP server**. 100% free, 100% local, and commercial-safe.

![r15-dance-forge side-by-side demo](docs/demo.gif)
> *Drop your own side-by-side clip at `docs/demo.gif` — pass `--debug-video` to render a tracked-skeleton overlay `.mp4` right beside your Roblox Studio preview.*

---

## 1-Prompt Loop with Antigravity or Claude Code + Roblox Studio MCP

This repo ships pre-configured for **Google Antigravity** ([`.agents/plugins/roblox-studio-mcp/`](./.agents/plugins/roblox-studio-mcp/mcp_config.json) + [`AGENTS.md`](./AGENTS.md) + [`.agents/skills/video-to-emote/SKILL.md`](./.agents/skills/video-to-emote/SKILL.md)) and **Claude Code** ([`.mcp.json`](./.mcp.json) + [`CLAUDE.md`](./CLAUDE.md)).

### One-Time Studio Toggle (30 seconds)
1. Open your **Roblox Studio project** containing your **R15 rig** in `Workspace`.
2. Click the **Assistant** icon (top-right) → **`...`** → **Manage MCP Servers** → toggle ON **Enable Studio as MCP server**.
   *(On macOS, run `dance-forge setup-mcp` once so `.mcp.json` and `.agents/plugins/roblox-studio-mcp/mcp_config.json` point to `/Applications/RobloxStudio.app/Contents/MacOS/StudioMCP`. Windows is pre-configured out of the box.)*
3. Open this repository in **Antigravity** or **Claude Code** (approve the `Roblox_Studio` MCP server if prompted).

### Every Emote After That (1 Prompt)
1. Drop your `.mp4` dance video (or multiple `.mp4`s) into **`input/`**.
2. Say to **Antigravity** or **Claude Code**:
   > *"Work on the emote in `input/` and push it onto my R15 rig in Studio."*
3. The agent automatically:
   - Detects your existing R15 character inside your open Roblox Studio project via MCP `execute_luau`.
   - Converts the video(s) locally via MediaPipe `PoseLandmarker` + R15 parallel-transport solver + Savitzky-Golay smoother + smoothstep looper (auto-retrying once if angular jumps exceed `35°`).
   - Pushes the `KeyframeSequence` straight into your R15 rig's `AnimSaves` in Studio + attaches a Studio-only preview script & bottom-screen Emote Switcher HUD.
4. Look at **Roblox Studio**: press **Play (`F5`)** to see your R15 dance immediately (with `0.5x / 1x / 1.25x` speed & multi-emote switcher buttons), or open **Avatar → Animation Editor → Load** on your R15 rig!

Iterate conversationally right in chat:
- *"It's a bit jittery — smooth it out."* → re-runs with `--smooth 11` and updates Studio live.
- *"The loop snaps at the end."* → re-runs with `--loop-blend 1.0` and updates Studio live.
- *"Trim seconds 2 to 8 and bump to 24 FPS."* → re-runs with `--start 2 --duration 6 --fps 24` and updates Studio live.

### Reusable Rojo Dance Stage Template (`DanceForgeTemplate.rbxl`)
This repo also includes a ready-to-use **Rojo 7.x Dance Stage Template** ([`default.project.json`](./default.project.json), [`rokit.toml`](./rokit.toml), [`template/`](./template/src/server/StageBootstrap.server.luau), and built [`DanceForgeTemplate.rbxl`](./DanceForgeTemplate.rbxl)):
- Includes a studio showcase stage, cyan dancer mark, R15 `Rig`, built-in `DemoWave` sample emote, and a bottom HUD with **Emote Switcher + `0.5x / 1x / 1.25x` speed + `Cam: Stage / Free`** framing toggle.
- Running `dance-forge convert` or `dance-forge batch` automatically writes a Rojo emote module into `template/src/shared/Emotes/<EmoteName>.luau` so `rojo serve` live-syncs new dances straight into your open Studio session.
- Rebuild the template `.rbxl` anytime via:
  ```bash
  dance-forge build-template -o DanceForgeTemplate.rbxl
  ```

---

## Architecture

```mermaid
flowchart LR
    MP4["Dance Video(s) (.mp4 in input/)"]
    FF["Video Normalizer\n(ffmpeg / OpenCV, <= 9.6s, Constant FPS)"]
    MP["MediaPipe PoseLandmarker\n(3D World -> Roblox Rig Coords)"]
    RT["R15 Joint Solver\n(Parallel Transport + SavGol + Loop Blend)"]
    VAL["Marketplace Validator\n(Duration, Root Drift, Jumps, Seam)"]
    LUA["Self-Contained .luau\n(KeyframeSequence + Switcher HUD)"]
    MCP["Roblox Studio MCP\n(execute_luau Edit -> Your R15 Rig)"]

    MP4 --> FF --> MP --> RT --> VAL --> LUA --> MCP
```

---

## Installation & Standalone CLI

### Prerequisites
1. **Python 3.10+** *(Windows note: Python **3.10–3.12** is recommended because MediaPipe publishes official prebuilt Windows wheels up to Python 3.12).*
2. **`ffmpeg` on your `PATH`** *(optional — built-in OpenCV fallback works out of the box, though `ffmpeg` is faster for H.264 clips)*:
   - **Windows:** `winget install Gyan.FFmpeg`
   - **macOS:** `brew install ffmpeg`
   - **Ubuntu / Debian:** `sudo apt install ffmpeg`

### Install
```bash
git clone https://github.com/YOUR_USERNAME/r15-dance-forge.git
cd r15-dance-forge

# Create virtual environment (Windows with multiple Pythons: `py -3.11 -m venv .venv`)
python -m venv .venv

# Activate:
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate

pip install -e ".[dev]"
dance-forge doctor
```

### CLI Commands
```bash
# Convert a single clip
dance-forge convert input/my_dance.mp4 --name CoolShuffle --rig Rig --debug-video

# Convert all .mp4 files in input/ into output/_StudioBundle.luau
dance-forge batch input

# Configure OS-specific Studio MCP files (.mcp.json + Antigravity plugin)
dance-forge setup-mcp

# Optional non-MCP mode: watch input/ + sync via 1-click Roblox Studio plugin (or double-click run_forge.bat)
dance-forge watch input --install-plugin
```

### CLI Options Reference (`dance-forge convert`)

| Option | Default | Description |
| :--- | :--- | :--- |
| `--name`, `-n` | *Video stem* | Name of the generated `KeyframeSequence` inside `AnimSaves`. |
| `--rig`, `-r` | `Rig` | Target R15 character `Model` name (auto-detects your existing R15 if left at `Rig`). |
| `--start`, `-s` | `0.0` | Trim start time in seconds. |
| `--duration`, `-d` | `9.6` | Clip length in seconds (hard-clamped to `<= 9.6s` for Roblox's 10s Emote cap). |
| `--fps` | `15` | Constant target FPS (`12`–`30`). |
| `--smooth` | `7` | Savitzky-Golay smoothing window in frames (odd integer `>= 3`, or `0` to disable). |
| `--loop-blend` | `0.6` | Smoothstep tail-to-frame-1 loop cross-fade in seconds (`0` to disable). |
| `--model` | `heavy` | MediaPipe PoseLandmarker variant (`heavy` or `full`, auto-cached from Hugging Face). |
| `--output-dir`, `-o` | `output` | Directory where `.luau` and optional `_debug.mp4` files are written. |
| `--debug-video` | `False` | Export a tracked-skeleton overlay `.mp4` for visual inspection and demos. |
| `--no-preview` | `False` | Skip attaching the Studio-only `_EmotePreview` script & Switcher HUD. |

---

## Converting to `CurveAnimation` & Publishing to Roblox Marketplace

1. Press **Play (`F5`)** in Roblox Studio to preview your looping emote(s) on your R15 rig, then press **Stop**.
2. Open **Avatar → Animation Editor** and click your R15 rig.
3. Click **`...` → Load → `<EmoteName>`**.
4. Click **`...` → Convert to CurveAnimation** for modern Roblox Marketplace curve compression and smooth playback.
5. Delete `_EmotePreview` from your rig and `_DanceForgePreviewGui` from `StarterGui` before publishing a live place.
6. Click **`...` → Publish to Roblox** → configure and submit as an **Avatar Item (Emote)**.

---

## Content Rights & Responsible Use

> [!IMPORTANT]
> Only convert **original self-filmed footage** or video clips for which you hold explicit rights/licenses to create derivative animations. Always comply with [Roblox Community Standards](https://en.help.roblox.com/hc/en-us/articles/203313410-Roblox-Community-Standards) and Roblox Marketplace Terms of Use before publishing emotes.

---

## Development & Testing

```bash
ruff check .
pytest -v
```

All unit tests run 100% offline using synthetic 3D landmark sequences and synthetic video clips.

## License

MIT — see [`LICENSE`](./LICENSE).
