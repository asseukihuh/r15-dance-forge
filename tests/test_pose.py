"""Offline unit tests for coordinate transforms and dropped-frame interpolation."""

from __future__ import annotations

import numpy as np
import pytest

from r15_dance_forge.pose import (
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NUM_MEDIAPIPE_LANDMARKS,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    PoseTrackingError,
    filter_pose_outliers,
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


def test_filter_pose_outliers_removes_neighbor_arm_spike_and_dancer_swap() -> None:
    n_frames = 30
    world = np.zeros((n_frames, NUM_MEDIAPIPE_LANDMARKS, 3), dtype=np.float64)
    img = np.zeros((n_frames, NUM_MEDIAPIPE_LANDMARKS, 3), dtype=np.float64)
    vis = np.full((n_frames, NUM_MEDIAPIPE_LANDMARKS), 0.95, dtype=np.float64)
    mask = np.ones((n_frames,), dtype=bool)

    # Neutral standing dancer in pixel space (torso = 150 px, shoulder width = 100 px)
    img[:, LEFT_HIP, :2] = [-230.0, -500.0]
    img[:, RIGHT_HIP, :2] = [-170.0, -500.0]
    img[:, LEFT_SHOULDER, :2] = [-250.0, -350.0]
    img[:, RIGHT_SHOULDER, :2] = [-150.0, -350.0]
    img[:, LEFT_ELBOW, :2] = [-260.0, -430.0]
    img[:, LEFT_WRIST, :2] = [-260.0, -510.0]
    img[:, RIGHT_ELBOW, :2] = [-140.0, -430.0]
    img[:, RIGHT_WRIST, :2] = [-140.0, -510.0]
    world[:, RIGHT_WRIST] = [0.20, -0.04, 0.0]

    # Inject a 2-frame whole-body jump to another dancer 400 px away
    img[10:12, :, 0] -= 400.0
    # Inject a 1-frame neighbor wrist snap stretching right forearm 3.5x normal
    img[20, RIGHT_WRIST, :2] = [-520.0, -430.0]
    world[20, RIGHT_WRIST] = [1.40, 0.20, 0.0]

    c_world, c_img, _c_vis, c_mask = filter_pose_outliers(world, img, vis, mask)
    assert c_img is not None
    # Whole-body jump frames rejected from valid mask
    assert not c_mask[10] and not c_mask[11]
    assert c_mask[9] and c_mask[12]
    # Spiked right wrist interpolated back near neighbor frames
    assert np.allclose(c_img[20, RIGHT_WRIST, :2], [-140.0, -510.0], atol=1e-3)
    assert np.allclose(c_world[20, RIGHT_WRIST], [0.20, -0.04, 0.0], atol=1e-3)
