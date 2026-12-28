"""Offline unit tests for ffmpeg video normalization wrapper."""

from __future__ import annotations

from pathlib import Path

import pytest

from r15_dance_forge.video import (
    MAX_EMOTE_DURATION_SEC,
    FFmpegNotFoundError,
    clamp_duration,
    find_ffmpeg,
    normalize_video,
    validate_fps,
)


def test_clamp_duration_respects_roblox_limit() -> None:
    clamped, was_clamped = clamp_duration(15.0)
    assert clamped == pytest.approx(MAX_EMOTE_DURATION_SEC)
    assert was_clamped is True

    exact, was_clamped_exact = clamp_duration(6.5)
    assert exact == pytest.approx(6.5)
    assert was_clamped_exact is False


def test_clamp_duration_rejects_non_positive() -> None:
    with pytest.raises(ValueError, match="positive"):
        clamp_duration(0.0)
    with pytest.raises(ValueError, match="positive"):
        clamp_duration(-2.0)


def test_validate_fps_bounds() -> None:
    assert validate_fps(12) == 12
    assert validate_fps(15) == 15
    assert validate_fps(30) == 30
    with pytest.raises(ValueError, match="between"):
        validate_fps(10)
    with pytest.raises(ValueError, match="between"):
        validate_fps(60)


def test_find_ffmpeg_missing_raises_friendly_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("r15_dance_forge.video.shutil.which", lambda _cmd: None)
    with pytest.raises(FFmpegNotFoundError) as exc_info:
        find_ffmpeg()
    msg = str(exc_info.value)
    assert "winget install Gyan.FFmpeg" in msg
    assert "brew install ffmpeg" in msg


def test_normalize_video_checks_missing_input_and_ffmpeg(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing = tmp_path / "does_not_exist.mp4"
    out = tmp_path / "out.mp4"
    with pytest.raises(FileNotFoundError):
        normalize_video(missing, out)

    dummy_in = tmp_path / "dummy.mp4"
    dummy_in.write_bytes(b"fake")
    monkeypatch.setattr("r15_dance_forge.video.shutil.which", lambda _cmd: None)
    with pytest.raises(FFmpegNotFoundError):
        normalize_video(dummy_in, out, duration=20.0)
