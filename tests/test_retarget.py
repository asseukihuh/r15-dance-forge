"""Offline unit tests for R15 retargeting, parallel transport, smoothing, and looping."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import build_dance_pose_sequence, make_neutral_skeleton_rbx
from r15_dance_forge.pose import (
    NUM_MEDIAPIPE_LANDMARKS,
    RIGHT_ELBOW,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    PoseSequence,
)
from r15_dance_forge.retarget import (
    MAX_HIP_BOUNCE_STUDS,
    R15_JOINT_NAMES,
    retarget_pose_to_r15,
)
from r15_dance_forge.validator import quat_angle_degrees


def test_neutral_pose_yields_unit_identity_quaternions(
    neutral_pose_sequence: PoseSequence,
) -> None:
    anim = retarget_pose_to_r15(neutral_pose_sequence, smooth_window=5, loop_blend_sec=0.4)
    assert set(anim.local_quats.keys()) == set(R15_JOINT_NAMES)

    identity = np.array([0.0, 0.0, 0.0, 1.0])
    for joint in R15_JOINT_NAMES:
        quats = anim.local_quats[joint]
        assert quats.shape == (15, 4)
        norms = np.linalg.norm(quats, axis=-1)
        assert np.allclose(norms, 1.0, atol=1e-6)
        angles = quat_angle_degrees(quats, np.broadcast_to(identity, quats.shape))
        assert float(np.max(angles)) < 1e-2, f"{joint} deviated from identity in neutral pose"

    assert np.allclose(anim.hip_bounce_y, 0.0, atol=1e-6)


def test_parallel_transport_prevents_straight_limb_twist_flips() -> None:
    """Sweep a completely straight right arm overhead and back; verify zero 180-deg twist flips."""
    n_frames = 48
    base = make_neutral_skeleton_rbx()
    seq = np.repeat(base[None, :, :], n_frames, axis=0)
    angles = np.linspace(0.0, 2.0 * np.pi, n_frames, endpoint=False)

    for i, theta in enumerate(angles):
        # Full 360-degree sweep in sagittal plane (down -> forward -> straight up -> back -> down)
        arm_dir = np.array([0.0, -np.cos(theta), -np.sin(theta)], dtype=np.float64)
        arm_dir /= np.linalg.norm(arm_dir)
        sh = seq[i, RIGHT_SHOULDER]
        seq[i, RIGHT_ELBOW] = sh + 0.28 * arm_dir
        seq[i, RIGHT_WRIST] = seq[i, RIGHT_ELBOW] + 0.26 * arm_dir

    pose_seq = PoseSequence(
        world_landmarks_rbx=seq,
        visibility=np.full((n_frames, NUM_MEDIAPIPE_LANDMARKS), 0.95),
        fps=15.0,
        valid_frame_mask=np.ones((n_frames,), dtype=bool),
        coverage_ratio=1.0,
        mean_core_visibility=0.95,
    )

    anim = retarget_pose_to_r15(pose_seq, smooth_window=0, loop_blend_sec=0.0)
    upper_arm_q = anim.local_quats["RightUpperArm"]
    step_deg = quat_angle_degrees(upper_arm_q[:-1], upper_arm_q[1:])
    # Expected step is 360/48 = 7.5 deg/frame; any twist flip would spike near 90-180 deg
    assert float(np.max(step_deg)) < 20.0


def test_savgol_smoothing_reduces_angular_jitter() -> None:
    noisy_pose = build_dance_pose_sequence(n_frames=60, fps=15.0, noise_std=0.025, seed=7)
    raw_anim = retarget_pose_to_r15(noisy_pose, smooth_window=0, loop_blend_sec=0.0)
    smooth_anim = retarget_pose_to_r15(noisy_pose, smooth_window=9, loop_blend_sec=0.0)

    raw_jumps = quat_angle_degrees(
        raw_anim.local_quats["RightUpperArm"][:-1],
        raw_anim.local_quats["RightUpperArm"][1:],
    )
    smooth_jumps = quat_angle_degrees(
        smooth_anim.local_quats["RightUpperArm"][:-1],
        smooth_anim.local_quats["RightUpperArm"][1:],
    )

    assert float(np.mean(smooth_jumps)) < float(np.mean(raw_jumps)) * 0.75
    assert float(np.max(smooth_jumps)) < float(np.max(raw_jumps))


def test_loop_blend_converges_seam_to_frame_zero(dance_pose_sequence: PoseSequence) -> None:
    unblended = retarget_pose_to_r15(dance_pose_sequence, smooth_window=7, loop_blend_sec=0.0)
    blended = retarget_pose_to_r15(dance_pose_sequence, smooth_window=7, loop_blend_sec=0.6)

    unblended_seam = max(
        float(quat_angle_degrees(q[-1], q[0])) for q in unblended.local_quats.values()
    )
    blended_seam = max(
        float(quat_angle_degrees(q[-1], q[0])) for q in blended.local_quats.values()
    )

    assert unblended_seam > 5.0
    assert blended_seam < 1e-3
    assert blended.hip_bounce_y[-1] == pytest.approx(blended.hip_bounce_y[0], abs=1e-6)


def test_hip_bounce_clamped_within_safe_bounds(dance_pose_sequence: PoseSequence) -> None:
    # Exaggerate vertical jump to 1.5 meters (~5.1 studs) to verify safe clamping
    exaggerated = dance_pose_sequence.world_landmarks_rbx.copy()
    exaggerated[20:30, 0:25, 1] += 1.5
    pose = PoseSequence(
        world_landmarks_rbx=exaggerated,
        visibility=dance_pose_sequence.visibility,
        fps=dance_pose_sequence.fps,
        valid_frame_mask=dance_pose_sequence.valid_frame_mask,
        coverage_ratio=1.0,
        mean_core_visibility=0.95,
    )
    anim = retarget_pose_to_r15(pose, smooth_window=5, loop_blend_sec=0.5)
    assert float(np.max(np.abs(anim.hip_bounce_y))) <= MAX_HIP_BOUNCE_STUDS + 1e-9
