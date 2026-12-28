# r15-dance-forge

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](./LICENSE)
[![CI](https://github.com/YOUR_USERNAME/r15-dance-forge/actions/workflows/ci.yml/badge.svg)](./.github/workflows/ci.yml)
[![100% Free & Local](https://img.shields.io/badge/cost-100%25%20free%20%26%20local-brightgreen)](#architecture)

Convert any local dance video (`.mp4`) into a **smoothed, seamlessly looping Roblox R15 emote** inside Roblox Studio — 100% free, 100% local, commercial-safe, and plug-and-play with **Roblox Studio's official built-in MCP server**.

![r15-dance-forge side-by-side demo](docs/demo.gif)
> *Drop your own side-by-side clip at `docs/demo.gif` — tip: pass `--debug-video` to `dance-forge convert` to render a tracked-skeleton overlay `.mp4` right beside your Roblox Studio preview!*

---

## Why `r15-dance-forge`?

- **Zero API fees & commercial-safe weights:** Powered solely by `ffmpeg`, Google MediaPipe `PoseLandmarker` (`litert-community` on Hugging Face), OpenCV, NumPy, and SciPy. No SMPL, no paid mocap SaaS, no cloud uploads.
- **Flip-free R15 retargeting:** Solves all 11 R15 local joint quaternions relative to `HumanoidRootPart` using parallel-transport Z-axis continuity so limbs never snap 180° through straight-arm/straight-leg singularities.
- **Marketplace-ready loops out of the box:** Hard-clamps duration to `<= 9.6s`, grounds vertical hip bounce without root drift, smooths jitter with Savitzky-Golay filtering, blends the loop seam with cubic smoothstep SLERP, and runs pre-flight Marketplace checks.
- **1-Prompt AI Agent + Studio MCP support:** Ships with [`AGENTS.md`](./AGENTS.md), [`CLAUDE.md`](./CLAUDE.md), and an Antigravity Agent Skill ([`.agents/skills/video-to-emote/SKILL.md`](./.agents/skills/video-to-emote/SKILL.md)) to convert, auto-tune, and push `.luau` animations straight into Roblox Studio via `execute_luau`.

---

## Architecture

```mermaid
flowchart LR
    MP4["Dance Video (.mp4)"]
    FF["ffmpeg Normalizer\n(<= 9.6s, Constant FPS, No Audio)"]
    MP["MediaPipe PoseLandmarker\n(3D World -> Roblox Rig Coords)"]
    RT["R15 Joint Solver\n(Parallel Transport + SavGol + Loop Blend)"]
    VAL["Marketplace Validator\n(Duration, Root Drift, Jumps, Seam)"]
    LUA["Self-Contained .luau\n(KeyframeSequence + _EmotePreview)"]
    MCP["Roblox Studio MCP\n(execute_luau Edit Mode)"]

    MP4 --> FF --> MP --> RT --> VAL --> LUA --> MCP
```

---

## 1. Standalone CLI Setup & Usage

### Prerequisites
1. **Python 3.10+** *(Note for Windows users: Python **3.10–3.12** is recommended because MediaPipe publishes official prebuilt Windows wheels up to Python 3.12).*
2. **`ffmpeg` on your `PATH`**:
   - **Windows:** `winget install Gyan.FFmpeg` *(restart your terminal afterward)*
   - **macOS:** `brew install ffmpeg`
   - **Ubuntu / Debian:** `sudo apt install ffmpeg`

### Install
```bash
git clone https://github.com/YOUR_USERNAME/r15-dance-forge.git
cd r15-dance-forge

# Create a virtual environment (on Windows with multiple Pythons: `py -3.11 -m venv .venv`)
python -m venv .venv

# Activate:
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate

pip install -e ".[dev]"
```

### Verify Your Environment
```bash
dance-forge doctor
```

### Convert a Dance Video
Place a short dance clip in `input/` and run:

```bash
dance-forge convert input/my_dance.mp4 \
  --name CoolShuffle \
  --rig Rig \
  --start 1.5 \
  --duration 8.0 \
  --fps 15 \
  --smooth 7 \
  --loop-blend 0.6 \
  --debug-video
```

Outputs:
- `output/CoolShuffle.luau` — self-contained Roblox Studio script that creates `workspace.Rig.AnimSaves.CoolShuffle` (`KeyframeSequence`, `Loop = true`, `Enum.AnimationPriority.Action`) and attaches a Studio-only `_EmotePreview` script (unless `--no-preview` is passed).
- `output/CoolShuffle_debug.mp4` — optional tracked-skeleton overlay video when `--debug-video` is enabled.

### CLI Options Reference (`dance-forge convert`)

| Option | Default | Description |
| :--- | :--- | :--- |
| `--name`, `-n` | *Video stem* | Name of the generated `KeyframeSequence` inside `AnimSaves`. |
| `--rig`, `-r` | `Rig` | Target R15 character `Model` name inside `workspace`. |
| `--start`, `-s` | `0.0` | Trim start time in seconds. |
| `--duration`, `-d` | `9.6` | Clip length in seconds (hard-clamped to `<= 9.6s` for Roblox's 10s Emote cap). |
| `--fps` | `15` | Constant target FPS (`12`–`30`). |
| `--smooth` | `7` | Savitzky-Golay smoothing window in frames (odd integer `>= 3`, or `0` to disable). |
| `--loop-blend` | `0.6` | Smoothstep tail-to-frame-1 loop cross-fade in seconds (`0` to disable). |
| `--model` | `heavy` | MediaPipe PoseLandmarker variant (`heavy` or `full`, auto-cached from Hugging Face). |
| `--output-dir`, `-o` | `output` | Directory where `.luau` and optional `_debug.mp4` files are written. |
| `--debug-video` | `False` | Export a tracked-skeleton overlay `.mp4` for visual inspection and demos. |
| `--no-preview` | `False` | Skip attaching the Studio-only `_EmotePreview` auto-play script. |

---

## 2. 1-Prompt Agent Mode (Antigravity / Gemini CLI / Claude Code + Roblox Studio MCP)

This repository is pre-configured with [`AGENTS.md`](./AGENTS.md), [`CLAUDE.md`](./CLAUDE.md), and the [`.agents/skills/video-to-emote/SKILL.md`](./.agents/skills/video-to-emote/SKILL.md) skill.

1. Open **Roblox Studio**, insert an R15 rig (**Avatar → Rig Builder** → name it `Rig`), and enable Roblox Studio's official built-in **MCP Server** in your agent client (Google Antigravity, Gemini CLI, or Claude Code).
2. Drop your clip in `input/shuffle.mp4`.
3. Send a single natural-language prompt to your agent:
   > *"Convert `input/shuffle.mp4` into a looping R15 emote called `Shuffle` on `workspace.Rig` and push it into Roblox Studio."*
4. The agent automatically runs `dance-forge convert`, checks the Marketplace validation report (auto-retrying once with higher `--smooth` if angular jumps exceed `35°`), and executes `output/Shuffle.luau` via Studio MCP `execute_luau` (`datamodel_type: "Edit"`).
5. Iterate conversationally:
   - *"It's a bit jittery — smooth it out."* → re-runs with `--smooth 11` and re-pushes.
   - *"The loop snaps at the end."* → re-runs with `--loop-blend 1.0` and re-pushes.
   - *"Trim seconds 2 to 8 and bump to 24 FPS."* → re-runs with `--start 2 --duration 6 --fps 24` and re-pushes.
   - *"Make it 20% faster."* → adjusts keyframe timing or preview speed directly in Studio.

---

## 3. Converting to `CurveAnimation` & Publishing to Roblox Marketplace

1. Press **Play** in Roblox Studio to watch `_EmotePreview` loop your emote live on `workspace.Rig`, then press **Stop**.
2. Open **Avatar → Animation Editor** and click your R15 rig (`workspace.Rig`).
3. Click the **`...` menu → Load → `<EmoteName>`**.
4. Click **`...` → Convert to CurveAnimation** to upgrade the keyframes to Roblox's modern curve format for cleaner compression and playback.
5. Delete `_EmotePreview` from the rig once you are done previewing.
6. Click **`...` → Publish to Roblox** → configure and submit as an **Avatar Item (Emote)** following Roblox's Marketplace upload requirements.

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

All unit tests run 100% offline using synthetic 3D landmark sequences (no real video files, `ffmpeg`, or Hugging Face downloads required).

## License

MIT — see [`LICENSE`](./LICENSE).
