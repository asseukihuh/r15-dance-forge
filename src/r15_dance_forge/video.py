"""FFmpeg (with OpenCV fallback) video normalization wrapper for Roblox emote limits."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAX_EMOTE_DURATION_SEC: float = 9.6
MIN_FPS: int = 12
MAX_FPS: int = 30
DEFAULT_FPS: int = 24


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
    """Raised when video normalization fails."""


@dataclass(frozen=True)
class NormalizedVideo:
    """Metadata describing a normalized intermediate video clip."""

    path: Path
    fps: int
    start_sec: float
    requested_duration_sec: float
    effective_duration_sec: float
    was_clamped: bool
    used_backend: str = "ffmpeg"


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


def _even_size(width: int, height: int, max_width: int) -> tuple[int, int]:
    if width > max_width:
        scale = max_width / float(width)
        out_w = int(round(width * scale))
        out_h = int(round(height * scale))
    else:
        out_w, out_h = width, height
    out_w = max(2, out_w - (out_w % 2))
    out_h = max(2, out_h - (out_h % 2))
    return out_w, out_h


def _normalize_video_cv2(
    input_path: Path,
    output_path: Path,
    *,
    start: float,
    effective_duration: float,
    checked_fps: int,
    max_width: int,
) -> None:
    """Pure-OpenCV fallback normalizer when ffmpeg CLI is not installed on PATH."""
    import cv2

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise VideoNormalizationError(f"OpenCV could not open input video: {input_path}")

    try:
        src_fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(src_fps) or src_fps <= 1.0:
            src_fps = 30.0

        if start > 0.0:
            cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)

        decoded_frames: list[np.ndarray] = []
        decoded_times: list[float] = []
        read_idx = 0
        base_msec: float | None = None

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            if base_msec is None:
                base_msec = pos_msec if pos_msec >= 0.0 else 0.0

            if pos_msec > base_msec or read_idx == 0:
                rel_sec = max(0.0, (pos_msec - base_msec) / 1000.0)
            else:
                rel_sec = read_idx / src_fps

            if rel_sec > effective_duration + (1.0 / src_fps):
                break

            decoded_frames.append(frame)
            decoded_times.append(rel_sec)
            read_idx += 1

            # Safety guard against corrupt containers without valid timestamps
            if read_idx > int(np.ceil((effective_duration + 1.0) * max(src_fps, 60.0))):
                break
    finally:
        cap.release()

    if len(decoded_frames) < 2:
        raise VideoNormalizationError(
            f"OpenCV decoded fewer than 2 frames from {input_path} (start={start}s)."
        )

    times_arr = np.asarray(decoded_times, dtype=np.float64)
    # Guarantee monotonic timestamps if container returned duplicate POS_MSEC values
    if float(times_arr[-1]) <= 0.0:
        times_arr = np.arange(len(decoded_frames), dtype=np.float64) / src_fps

    actual_span = min(effective_duration, float(times_arr[-1]))
    n_out = max(2, int(round(actual_span * checked_fps)) + 1)
    target_times = np.arange(n_out, dtype=np.float64) / float(checked_fps)

    src_h, src_w = decoded_frames[0].shape[:2]
    out_w, out_h = _even_size(src_w, src_h, max_width)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, float(checked_fps), (out_w, out_h))
    if not writer.isOpened():
        raise VideoNormalizationError(f"OpenCV could not create output video: {output_path}")

    try:
        for t_target in target_times:
            src_idx = int(np.argmin(np.abs(times_arr - t_target)))
            frame = decoded_frames[src_idx]
            if frame.shape[1] != out_w or frame.shape[0] != out_h:
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            writer.write(frame)
    finally:
        writer.release()

    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise VideoNormalizationError(f"OpenCV produced an empty output file for {input_path}")


def normalize_video(
    input_path: Path,
    output_path: Path,
    *,
    start: float = 0.0,
    duration: float = MAX_EMOTE_DURATION_SEC,
    fps: int = DEFAULT_FPS,
    max_width: int = 720,
    allow_cv2_fallback: bool = False,
) -> NormalizedVideo:
    """Trim, strip audio, scale cleanly, and lock constant FPS using ffmpeg (or OpenCV fallback)."""
    if start < 0.0:
        raise ValueError(f"start must be >= 0.0 seconds, got {start}")
    if max_width < 64:
        raise ValueError(f"max_width must be >= 64 pixels, got {max_width}")

    checked_fps = validate_fps(fps)
    effective_duration, was_clamped = clamp_duration(duration)

    if not input_path.is_file():
        raise FileNotFoundError(f"Input video not found: {input_path}")

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        if not allow_cv2_fallback:
            raise FFmpegNotFoundError()
        _normalize_video_cv2(
            input_path,
            output_path,
            start=float(start),
            effective_duration=effective_duration,
            checked_fps=checked_fps,
            max_width=max_width,
        )
        return NormalizedVideo(
            path=output_path,
            fps=checked_fps,
            start_sec=float(start),
            requested_duration_sec=float(duration),
            effective_duration_sec=effective_duration,
            was_clamped=was_clamped,
            used_backend="opencv",
        )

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
        used_backend="ffmpeg",
    )
