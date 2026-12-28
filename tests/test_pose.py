"""Offline unit tests for coordinate transforms and dropped-frame interpolation."""

from __future__ import annotations

import numpy as np
import pytest

from r15_dance_forge.pose import (
    NUM_MEDIAPIPE_LANDMARKS,
    PoseTrackingError,
    interpolate_missing_frames,
    mediapipe_to_roblox_coords,
)


def test_mediapipe_to_roblox_coords_axes_and_right_handedness() -> None:
    # MediaPipe basis vectors: +X (dancer left), +Y (down), +Z (away from camera)
    basis_mp = np.eye(3, dtype=np.float64)
    basis_rbx = mediapipe_to_roblox_coords(basis_mp)

    # Transform matrix columns are mapped basis vectors; determinant must be +1 (no mirroring)
    assert np.linalg.det(basis_rbx.T) == pytest.approx(1.0)

    # Dancer right shoulder in MP: x < 0, y < 0 (above hips), z < 0 (closer to camera)
    right_sh_mp = np.array([-0.20, -0.50, -0.05])
    right_sh_rbx = mediapipe_to_roblox_coords(right_sh_mp)
    assert right_sh_rbx[0] == pytest.approx(0.20)  # +X character-right
    assert right_sh_rbx[1] == pytest.approx(0.50)  # +Y up
    assert right_sh_rbx[2] == pytest.approx(-0.05)  # -Z forward


def test_interpolate_missing_frames_linear_and_edges() -> None:
    n_frames = 6
    lm = np.zeros((n_frames, NUM_MEDIAPIPE_LANDMARKS, 3), dtype=np.float64)
    vis = np.zeros((n_frames, NUM_MEDIAPIPE_LANDMARKS), dtype=np.float64)

    # Valid frames at indices 1, 4 (wait: 4/6 = 66.7% valid -> indices 1, 2, 4, 5 valid)
    valid_mask = np.array([False, True, False, False, True, True], dtype=bool)
    # Coverage = 3/6 = 0.50 (meets default 0.50 threshold)
    lm[1] = 1.0
    lm[4] = 4.0
    lm[5] = 5.0
    vis[valid_mask] = 0.9

    interp_lm, interp_vis, coverage, mean_vis = interpolate_missing_frames(lm, vis, valid_mask)

    assert coverage == pytest.approx(0.5)
    assert mean_vis == pytest.approx(0.9)
    # Leading edge carried back from frame 1
    assert np.allclose(interp_lm[0], 1.0)
    # Internal gap linearly interpolated between frame 1 (1.0) and frame 4 (4.0)
    assert np.allclose(interp_lm[2], 2.0)
    assert np.allclose(interp_lm[3], 3.0)
    assert np.allclose(interp_vis[2], 0.9)


def test_interpolate_missing_frames_fails_on_low_coverage() -> None:
    lm = np.zeros((10, NUM_MEDIAPIPE_LANDMARKS, 3), dtype=np.float64)
    vis = np.ones((10, NUM_MEDIAPIPE_LANDMARKS), dtype=np.float64)
    mask = np.zeros((10,), dtype=bool)
    mask[:3] = True  # 30% coverage < 50%

    with pytest.raises(PoseTrackingError, match="coverage"):
        interpolate_missing_frames(lm, vis, mask, min_coverage=0.5)


def test_interpolate_missing_frames_fails_on_low_visibility() -> None:
    lm = np.zeros((10, NUM_MEDIAPIPE_LANDMARKS, 3), dtype=np.float64)
    vis = np.full((10, NUM_MEDIAPIPE_LANDMARKS), 0.15, dtype=np.float64)
    mask = np.ones((10,), dtype=bool)

    with pytest.raises(PoseTrackingError, match="visibility"):
        interpolate_missing_frames(lm, vis, mask, min_visibility=0.35)
