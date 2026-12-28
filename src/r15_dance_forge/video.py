"""FFmpeg video normalization wrapper for Roblox Marketplace emote limits."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

MAX_EMOTE_DURATION_SEC: float = 9.6
MIN_FPS: int = 12
MAX_FPS: int = 30
DEFAULT_FPS: int = 15


class FFmpegNotFoundError(RuntimeError):
    """Raised when the ffmpeg executable cannot be found on PATH."""

    def __init__(self) -> None:
        super().__init__(
            "ffmpeg was not found on your PATH. Install it first:\n"
            "  - Windows: winget install Gyan.FFmpeg  (then restart your terminal)\n"
            "  - macOS:   brew install ffmpeg\n"
            "  - Linux:   sudo apt install ffmpeg"
        )


class VideoNormalizationError(RuntimeError):
    """Raised when ffmpeg fails to normalize an input video."""


@dataclass(frozen=True)
class NormalizedVideo:
    """Metadata describing an ffmpeg-normalized intermediate video clip."""

    path: Path
    fps: int
    start_sec: float
    requested_duration_sec: float
    effective_duration_sec: float
    was_clamped: bool


def find_ffmpeg() -> str:
    """Locate the ffmpeg executable on PATH or raise a friendly error."""
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is None:
        raise FFmpegNotFoundError()
    return ffmpeg_path


def clamp_duration(duration: float) -> tuple[float, bool]:
    """Validate and clamp duration to Roblox's 9.6-second emote safety ceiling."""
    if duration <= 0.0:
        raise ValueError(f"duration must be positive, got {duration}")
    if duration > MAX_EMOTE_DURATION_SEC:
        return MAX_EMOTE_DURATION_SEC, True
    return float(duration), False


def validate_fps(fps: int) -> int:
    """Validate target constant frame rate is within supported bounds."""
    if not (MIN_FPS <= fps <= MAX_FPS):
        raise ValueError(f"fps must be between {MIN_FPS} and {MAX_FPS}, got {fps}")
    return int(fps)


def normalize_video(
    input_path: Path,
    output_path: Path,
    *,
    start: float = 0.0,
    duration: float = MAX_EMOTE_DURATION_SEC,
    fps: int = DEFAULT_FPS,
    max_width: int = 720,
) -> NormalizedVideo:
    """Trim, strip audio, scale cleanly, and lock constant FPS using ffmpeg."""
    if start < 0.0:
        raise ValueError(f"start must be >= 0.0 seconds, got {start}")
    if max_width < 64:
        raise ValueError(f"max_width must be >= 64 pixels, got {max_width}")

    checked_fps = validate_fps(fps)
    effective_duration, was_clamped = clamp_duration(duration)

    if not input_path.is_file():
        raise FileNotFoundError(f"Input video not found: {input_path}")

    ffmpeg_bin = find_ffmpeg()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    vf_filter = f"fps={checked_fps},scale='min({max_width},iw)':-2"
    cmd = [
        ffmpeg_bin,
        "-y",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(input_path),
        "-t",
        f"{effective_duration:.3f}",
        "-an",
        "-vf",
        vf_filter,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        str(output_path),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0 or not output_path.is_file() or output_path.stat().st_size == 0:
        stderr_tail = "\n".join(result.stderr.strip().splitlines()[-8:])
        raise VideoNormalizationError(
            f"ffmpeg failed (exit code {result.returncode}) while normalizing {input_path}.\n"
            f"{stderr_tail}"
        )

    return NormalizedVideo(
        path=output_path,
        fps=checked_fps,
        start_sec=float(start),
        requested_duration_sec=float(duration),
        effective_duration_sec=effective_duration,
        was_clamped=was_clamped,
    )
