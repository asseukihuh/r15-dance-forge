"""Shared synthetic 3D pose fixtures for fast, 100% offline unit testing."""

from __future__ import annotations

import numpy as np
import pytest

from r15_dance_forge.pose import (
    LEFT_ANKLE,
    LEFT_EAR,
    LEFT_ELBOW,
    LEFT_FOOT_INDEX,
    LEFT_HEEL,
    LEFT_HIP,
    LEFT_INDEX,
    LEFT_KNEE,
    LEFT_PINKY,
    LEFT_SHOULDER,
    LEFT_THUMB,
    LEFT_WRIST,
    NOSE,
    NUM_MEDIAPIPE_LANDMARKS,
    RIGHT_ANKLE,
    RIGHT_EAR,
    RIGHT_ELBOW,
    RIGHT_FOOT_INDEX,
    RIGHT_HEEL,
    RIGHT_HIP,
    RIGHT_INDEX,
    RIGHT_KNEE,
    RIGHT_PINKY,
    RIGHT_SHOULDER,
    RIGHT_THUMB,
    RIGHT_WRIST,
    PoseSequence,
)


def make_neutral_skeleton_rbx() -> np.ndarray:
    """Return a single-frame (33, 3) neutral standing skeleton in Roblox rig coordinates."""
    pts = np.zeros((NUM_MEDIAPIPE_LANDMARKS, 3), dtype=np.float64)

    pts[NOSE] = [0.0, 0.72, -0.12]
    pts[LEFT_EAR] = [-0.08, 0.72, 0.0]
    pts[RIGHT_EAR] = [0.08, 0.72, 0.0]

    pts[LEFT_SHOULDER] = [-0.18, 0.50, 0.0]
    pts[RIGHT_SHOULDER] = [0.18, 0.50, 0.0]
    pts[LEFT_ELBOW] = [-0.18, 0.22, 0.0]
    pts[RIGHT_ELBOW] = [0.18, 0.22, 0.0]
    pts[LEFT_WRIST] = [-0.18, -0.04, 0.0]
    pts[RIGHT_WRIST] = [0.18, -0.04, 0.0]
    pts[LEFT_INDEX] = [-0.18, -0.13, -0.02]
    pts[LEFT_PINKY] = [-0.18, -0.13, 0.02]
    pts[LEFT_THUMB] = [-0.18, -0.09, -0.04]
    pts[RIGHT_INDEX] = [0.18, -0.13, -0.02]
    pts[RIGHT_PINKY] = [0.18, -0.13, 0.02]
    pts[RIGHT_THUMB] = [0.18, -0.09, -0.04]

    pts[LEFT_HIP] = [-0.12, 0.0, 0.0]
    pts[RIGHT_HIP] = [0.12, 0.0, 0.0]
    pts[LEFT_KNEE] = [-0.12, -0.45, 0.0]
    pts[RIGHT_KNEE] = [0.12, -0.45, 0.0]
    pts[LEFT_ANKLE] = [-0.12, -0.90, 0.0]
    pts[RIGHT_ANKLE] = [0.12, -0.90, 0.0]
    pts[LEFT_HEEL] = [-0.12, -0.93, 0.04]
    pts[RIGHT_HEEL] = [0.12, -0.93, 0.04]
    pts[LEFT_FOOT_INDEX] = [-0.12, -0.93, -0.14]
    pts[RIGHT_FOOT_INDEX] = [0.12, -0.93, -0.14]

    return pts


def build_dance_pose_sequence(
    n_frames: int = 60,
    fps: float = 15.0,
    noise_std: float = 0.0,
    seed: int = 42,
) -> PoseSequence:
    """Synthesize a smooth non-periodic dance motion with arm waves and hip bounce."""
    base = make_neutral_skeleton_rbx()
    seq = np.repeat(base[None, :, :], n_frames, axis=0)
    t = np.arange(n_frames, dtype=np.float64) / fps

    for i, ti in enumerate(t):
        # Deliberately non-integer cycle count so frame[-1] != frame[0] before loop blending
        arm_angle = 0.65 * np.sin(2.0 * np.pi * 0.42 * ti) + 0.35
        elbow_bend = 0.45 * np.sin(2.0 * np.pi * 0.65 * ti) + 0.45
        bounce_m = 0.06 * np.sin(2.0 * np.pi * 1.1 * ti)

        # Vertical bounce shifts upper body while feet stay grounded
        for idx in (
            NOSE,
            LEFT_EAR,
            RIGHT_EAR,
            LEFT_SHOULDER,
            RIGHT_SHOULDER,
            LEFT_HIP,
            RIGHT_HIP,
        ):
            seq[i, idx, 1] += bounce_m

        # Right arm swing out & forward
        r_sh = seq[i, RIGHT_SHOULDER]
        r_el_dir = np.array([np.sin(arm_angle), -np.cos(arm_angle), -0.25 * np.sin(arm_angle)])
        r_el_dir /= np.linalg.norm(r_el_dir)
        seq[i, RIGHT_ELBOW] = r_sh + 0.28 * r_el_dir

        r_wr_dir = np.array(
            [np.sin(arm_angle), -np.cos(arm_angle + elbow_bend), -np.sin(elbow_bend)]
        )
        r_wr_dir /= np.linalg.norm(r_wr_dir)
        seq[i, RIGHT_WRIST] = seq[i, RIGHT_ELBOW] + 0.26 * r_wr_dir
        seq[i, RIGHT_INDEX] = seq[i, RIGHT_WRIST] + 0.09 * r_wr_dir + np.array([0.0, 0.0, -0.02])
        seq[i, RIGHT_PINKY] = seq[i, RIGHT_WRIST] + 0.09 * r_wr_dir + np.array([0.0, 0.0, 0.02])
        seq[i, RIGHT_THUMB] = seq[i, RIGHT_WRIST] + 0.05 * r_wr_dir + np.array([0.0, 0.0, -0.04])

        # Left arm counter-motion
        l_sh = seq[i, LEFT_SHOULDER]
        l_el_dir = np.array([-0.4 * np.sin(arm_angle), -np.cos(0.5 * arm_angle), -0.3])
        l_el_dir /= np.linalg.norm(l_el_dir)
        seq[i, LEFT_ELBOW] = l_sh + 0.28 * l_el_dir
        l_fore = np.array([0.05, -0.18, -0.18])
        seq[i, LEFT_WRIST] = seq[i, LEFT_ELBOW] + l_fore
        l_fore_u = l_fore / np.linalg.norm(l_fore)
        seq[i, LEFT_INDEX] = seq[i, LEFT_WRIST] + 0.09 * l_fore_u + np.array([0.0, 0.0, -0.02])
        seq[i, LEFT_PINKY] = seq[i, LEFT_WRIST] + 0.09 * l_fore_u + np.array([0.0, 0.0, 0.02])
        seq[i, LEFT_THUMB] = seq[i, LEFT_WRIST] + 0.05 * l_fore_u + np.array([0.0, 0.0, -0.04])

        # Slight knee bend matching bounce
        knee_z = -0.06 * (1.0 - np.sin(2.0 * np.pi * 1.1 * ti))
        seq[i, LEFT_KNEE, 2] = knee_z
        seq[i, RIGHT_KNEE, 2] = knee_z

    if noise_std > 0.0:
        rng = np.random.default_rng(seed)
        seq += rng.normal(0.0, noise_std, size=seq.shape)

    vis = np.full((n_frames, NUM_MEDIAPIPE_LANDMARKS), 0.95, dtype=np.float64)
    mask = np.ones((n_frames,), dtype=bool)
    return PoseSequence(
        world_landmarks_rbx=seq,
        visibility=vis,
        fps=fps,
        valid_frame_mask=mask,
        coverage_ratio=1.0,
        mean_core_visibility=0.95,
    )


@pytest.fixture
def neutral_pose_sequence() -> PoseSequence:
    """Static neutral standing pose sequence (15 frames @ 15 FPS)."""
    base = make_neutral_skeleton_rbx()
    seq = np.repeat(base[None, :, :], 15, axis=0)
    vis = np.full((15, NUM_MEDIAPIPE_LANDMARKS), 0.98, dtype=np.float64)
    return PoseSequence(
        world_landmarks_rbx=seq,
        visibility=vis,
        fps=15.0,
        valid_frame_mask=np.ones((15,), dtype=bool),
        coverage_ratio=1.0,
        mean_core_visibility=0.98,
    )


@pytest.fixture
def dance_pose_sequence() -> PoseSequence:
    """Smooth 4-second synthetic dance pose sequence @ 15 FPS."""
    return build_dance_pose_sequence(n_frames=60, fps=15.0)
