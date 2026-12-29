"""Offline unit tests for R15 retargeting, parallel transport, smoothing, and looping."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from conftest import build_dance_pose_sequence, make_neutral_skeleton_rbx
from r15_dance_forge.pose import (
    LEFT_ANKLE,
    LEFT_FOOT_INDEX,
    LEFT_HEEL,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    NUM_MEDIAPIPE_LANDMARKS,
    RIGHT_ANKLE,
    RIGHT_ELBOW,
    RIGHT_FOOT_INDEX,
    RIGHT_HEEL,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    PoseSequence,
)
from r15_dance_forge.retarget import (
    MAX_HIP_BOUNCE_STUDS,
    R15_JOINT_NAMES,
    _orthonormal_polar_basis,
    blend_loop_quaternions,
    retarget_pose_to_r15,
    smooth_quaternions,
)
from r15_dance_forge.validator import quat_angle_degrees


def test_neutral_pose_yields_unit_identity_quaternions(
    neutral_pose_sequence: PoseSequence,
) -> None:
    anim = retarget_pose_to_r15(neutral_pose_sequence, smooth_window=5, loop_blend_sec=0.4)
    assert len(R15_JOINT_NAMES) == 15
    assert set(anim.local_quats.keys()) == set(R15_JOINT_NAMES)
    assert {"LeftHand", "RightHand", "LeftFoot", "RightFoot"} <= set(anim.local_quats.keys())

    identity = np.array([0.0, 0.0, 0.0, 1.0])
    for joint in R15_JOINT_NAMES:
        quats = anim.local_quats[joint]
        assert quats.shape == (15, 4)
        norms = np.linalg.norm(quats, axis=-1)
        assert np.allclose(norms, 1.0, atol=1e-6)
        angles = quat_angle_degrees(quats, np.broadcast_to(identity, quats.shape))
        assert float(np.max(angles)) < 1e-2, f"{joint} deviated from identity in neutral pose"

    assert np.allclose(anim.hip_bounce_y, 0.0, atol=1e-6)
    assert anim.hip_offset_x is not None and np.allclose(anim.hip_offset_x, 0.0, atol=1e-6)
    assert anim.hip_offset_z is not None and np.allclose(anim.hip_offset_z, 0.0, atol=1e-6)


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


def test_loop_blend_fixed_hemisphere_prevents_mid_blend_flip() -> None:
    """Crossing 180 deg from frame 0 inside the loop tail must never snap opposite ways."""
    # Continuous rotation around Y from 0 deg through 200 deg and back across 180 deg in the tail
    n_frames = 60
    angles_deg = np.concatenate(
        [
            np.linspace(0.0, 200.0, 45, endpoint=False),
            np.linspace(200.0, 165.0, 15),
        ]
    )
    half_rad = np.radians(angles_deg) * 0.5
    quats = np.zeros((n_frames, 4), dtype=np.float64)
    quats[:, 1] = np.sin(half_rad)
    quats[:, 3] = np.cos(half_rad)

    blended = blend_loop_quaternions(quats, blend_frames=15)
    step_deg = quat_angle_degrees(blended[:-1], blended[1:])
    seam_deg = float(quat_angle_degrees(blended[-1], blended[0]))

    assert seam_deg < 1e-3
    assert float(np.max(step_deg)) < 25.0


def test_polar_basis_preserves_hip_and_shoulder_roll() -> None:
    """Weighted polar basis must preserve frontal roll even when spine/up vector is vertical."""
    tilt_rad = np.radians(20.0)
    tilted_right = np.array([np.cos(tilt_rad), np.sin(tilt_rad), 0.0], dtype=np.float64)
    vertical_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    mat = _orthonormal_polar_basis(tilted_right, vertical_up, right_weight=0.85, up_weight=0.15)
    assert np.linalg.det(mat) == pytest.approx(1.0, abs=1e-6)
    z_roll_deg = abs(float(Rotation.from_matrix(mat).as_euler("xyz", degrees=True)[2]))
    assert z_roll_deg > 15.0

    # Verify full retargeting preserves hip-pop roll on LowerTorso and shoulder roll on UpperTorso
    n_frames = 45
    base = make_neutral_skeleton_rbx()
    seq = np.repeat(base[None, :, :], n_frames, axis=0)
    t = np.linspace(0.0, 2.0 * np.pi, n_frames, endpoint=False)
    for i, phi in enumerate(t):
        hip_tilt = np.radians(18.0) * np.sin(phi)
        sh_tilt = -np.radians(22.0) * np.sin(phi)
        seq[i, RIGHT_HIP] = [0.12 * np.cos(hip_tilt), 0.12 * np.sin(hip_tilt), 0.0]
        seq[i, LEFT_HIP] = [-0.12 * np.cos(hip_tilt), -0.12 * np.sin(hip_tilt), 0.0]
        seq[i, RIGHT_SHOULDER] = [0.18 * np.cos(sh_tilt), 0.50 + 0.18 * np.sin(sh_tilt), 0.0]
        seq[i, LEFT_SHOULDER] = [-0.18 * np.cos(sh_tilt), 0.50 - 0.18 * np.sin(sh_tilt), 0.0]

    pose_seq = PoseSequence(
        world_landmarks_rbx=seq,
        visibility=np.full((n_frames, NUM_MEDIAPIPE_LANDMARKS), 0.95),
        fps=15.0,
        valid_frame_mask=np.ones((n_frames,), dtype=bool),
        coverage_ratio=1.0,
        mean_core_visibility=0.95,
    )
    anim = retarget_pose_to_r15(pose_seq, smooth_window=5, loop_blend_sec=0.0, sharpness=0.7)
    lt_euler = Rotation.from_quat(anim.local_quats["LowerTorso"]).as_euler("xyz", degrees=True)
    ut_euler = Rotation.from_quat(anim.local_quats["UpperTorso"]).as_euler("xyz", degrees=True)
    lt_roll = float(np.ptp(lt_euler[:, 2]))
    ut_roll = float(np.ptp(ut_euler[:, 2]))
    assert lt_roll > 20.0
    assert ut_roll > 30.0


def test_lateral_hip_sway_and_cropped_ankle_grounded_legs() -> None:
    """2D lateral hip sway drives hip_offset_x and cropped ankles avoid backward shin crouch."""
    n_frames = 60
    fps = 30.0
    base = make_neutral_skeleton_rbx()
    world = np.repeat(base[None, :, :], n_frames, axis=0)
    # Hallucinate off-screen ankles far behind knees (+Z = back in Roblox space)
    world[:, LEFT_ANKLE, 2] = 0.38
    world[:, RIGHT_ANKLE, 2] = 0.38
    world[:, LEFT_HEEL, 2] = 0.42
    world[:, RIGHT_HEEL, 2] = 0.42
    world[:, LEFT_FOOT_INDEX, 2] = 0.24
    world[:, RIGHT_FOOT_INDEX, 2] = 0.24

    # Construct 2D pixel landmarks (400 px/m scale) with rhythmic +-45 px lateral hip sway
    img = world * 400.0
    t = np.linspace(0.0, 4.0 * np.pi, n_frames, endpoint=False)
    sway_px = 45.0 * np.sin(t)
    img[:, LEFT_HIP, 0] += sway_px
    img[:, RIGHT_HIP, 0] += sway_px
    img[:, LEFT_KNEE, 0] += 0.35 * sway_px
    img[:, RIGHT_KNEE, 0] += 0.35 * sway_px

    vis = np.full((n_frames, NUM_MEDIAPIPE_LANDMARKS), 0.95, dtype=np.float64)
    for idx in (LEFT_ANKLE, RIGHT_ANKLE, LEFT_HEEL, RIGHT_HEEL, LEFT_FOOT_INDEX, RIGHT_FOOT_INDEX):
        vis[:, idx] = 0.10

    pose_seq = PoseSequence(
        world_landmarks_rbx=world,
        visibility=vis,
        fps=fps,
        valid_frame_mask=np.ones((n_frames,), dtype=bool),
        coverage_ratio=1.0,
        mean_core_visibility=0.78,
        image_landmarks_rbx=img,
    )
    anim = retarget_pose_to_r15(pose_seq, smooth_window=9, loop_blend_sec=0.5, sharpness=0.8)

    assert anim.hip_offset_x is not None
    sway_ptp_studs = float(np.ptp(anim.hip_offset_x))
    assert sway_ptp_studs > 0.35
    assert float(np.max(np.abs(anim.hip_offset_x))) <= MAX_HIP_BOUNCE_STUDS + 1e-9

    # Grounded recovery prevents hallucinated ankles from bending shins > 35 deg backward
    identity = np.broadcast_to(np.array([0.0, 0.0, 0.0, 1.0]), (n_frames, 4))
    l_shin_deg = quat_angle_degrees(anim.local_quats["LeftLowerLeg"], identity)
    r_shin_deg = quat_angle_degrees(anim.local_quats["RightLowerLeg"], identity)
    assert float(np.max(l_shin_deg)) < 35.0
    assert float(np.max(r_shin_deg)) < 35.0


def test_adaptive_sharpness_preserves_peaks_while_reducing_jitter() -> None:
    """Velocity-adaptive sharpness preserves sharp accent peaks while reducing noise."""
    n_frames = 90
    fps = 30.0
    t = np.arange(n_frames, dtype=np.float64) / fps
    # Crisp Gaussian accent hit centered at t = 1.5s reaching 80 deg
    angles_deg = 80.0 * np.exp(-0.5 * ((t - 1.5) / 0.10) ** 2)
    quats = Rotation.from_euler("x", angles_deg[:, None], degrees=True).as_quat()

    soft = smooth_quaternions(quats, window=15, sharpness=0.0, fps=fps)
    sharp = smooth_quaternions(quats, window=15, sharpness=0.9, fps=fps)

    identity = np.broadcast_to(np.array([0.0, 0.0, 0.0, 1.0]), (n_frames, 4))
    soft_peak = float(np.max(quat_angle_degrees(soft, identity)))
    sharp_peak = float(np.max(quat_angle_degrees(sharp, identity)))
    assert sharp_peak > soft_peak + 3.0

    # Still significantly reduces high-frequency jitter on noisy trajectories
    noisy = build_dance_pose_sequence(n_frames=60, fps=15.0, noise_std=0.025, seed=11)
    raw_anim = retarget_pose_to_r15(noisy, smooth_window=0, loop_blend_sec=0.0, sharpness=0.0)
    sharp_anim = retarget_pose_to_r15(noisy, smooth_window=9, loop_blend_sec=0.0, sharpness=0.8)
    raw_j = quat_angle_degrees(
        raw_anim.local_quats["RightUpperArm"][:-1],
        raw_anim.local_quats["RightUpperArm"][1:],
    )
    sharp_j = quat_angle_degrees(
        sharp_anim.local_quats["RightUpperArm"][:-1],
        sharp_anim.local_quats["RightUpperArm"][1:],
    )
    assert float(np.mean(sharp_j)) < float(np.mean(raw_j)) * 0.75


def test_crossed_arm_never_locks_in_180_deg_axial_twist() -> None:
    """Sweeping forearm across the chest and back must never lock upper/lower arm at 180 deg."""
    n_frames = 60
    base = make_neutral_skeleton_rbx()
    seq = np.repeat(base[None, :, :], n_frames, axis=0)
    # Pulse across chest (-X, +Y, -Z) during frames 10..45, then return to neutral
    phase = np.zeros((n_frames,), dtype=np.float64)
    phase[10:45] = np.sin(np.linspace(0.0, np.pi, 35))

    for i, a in enumerate(phase):
        sh = seq[i, RIGHT_SHOULDER]
        ua_dir = np.array([0.15 * a, -1.0 + 0.2 * a, -0.25 * a], dtype=np.float64)
        ua_dir /= np.linalg.norm(ua_dir)
        seq[i, RIGHT_ELBOW] = sh + 0.28 * ua_dir

        la_dir = np.array([-0.95 * a, -(1.0 - 1.35 * a), -0.35 * a], dtype=np.float64)
        la_dir /= np.linalg.norm(la_dir)
        seq[i, RIGHT_WRIST] = seq[i, RIGHT_ELBOW] + 0.26 * la_dir

    pose_seq = PoseSequence(
        world_landmarks_rbx=seq,
        visibility=np.full((n_frames, NUM_MEDIAPIPE_LANDMARKS), 0.95),
        fps=30.0,
        valid_frame_mask=np.ones((n_frames,), dtype=bool),
        coverage_ratio=1.0,
        mean_core_visibility=0.95,
    )
    anim = retarget_pose_to_r15(pose_seq, smooth_window=0, loop_blend_sec=0.0, sharpness=0.0)
    identity = np.broadcast_to(np.array([0.0, 0.0, 0.0, 1.0]), (n_frames, 4))

    r_ua_deg = quat_angle_degrees(anim.local_quats["RightUpperArm"], identity)
    r_la_deg = quat_angle_degrees(anim.local_quats["RightLowerArm"], identity)
    assert float(np.max(r_ua_deg)) < 110.0
    assert float(r_ua_deg[-1]) < 5.0
    assert float(r_la_deg[-1]) < 5.0


def test_camera_pitch_alignment_and_visible_high_knee_kick_preserved() -> None:
    """Downward camera tilt is de-tilted and motion-blurred kicks (vis=0.52) stay un-damped."""
    n_frames = 45
    base = make_neutral_skeleton_rbx()
    # Apply a 12-degree downward camera tilt (ankles pushed +Z behind hips)
    tilt = Rotation.from_euler("x", -12.0, degrees=True).as_matrix()
    tilted_base = base @ tilt.T
    seq = np.repeat(tilted_base[None, :, :], n_frames, axis=0)

    # Mid-clip high left-leg knee curl (70 deg shin bend) with motion-blurred vis=0.52
    vis = np.full((n_frames, NUM_MEDIAPIPE_LANDMARKS), 0.95, dtype=np.float64)
    for i in range(15, 28):
        local = base.copy()
        local[LEFT_KNEE] = local[LEFT_HIP] + np.array([0.0, -0.40, -0.20])
        local[LEFT_ANKLE] = local[LEFT_KNEE] + np.array([0.0, -0.15, 0.42])
        seq[i] = local @ tilt.T
        vis[i, LEFT_ANKLE] = 0.52

    pose_seq = PoseSequence(
        world_landmarks_rbx=seq,
        visibility=vis,
        fps=30.0,
        valid_frame_mask=np.ones((n_frames,), dtype=bool),
        coverage_ratio=1.0,
        mean_core_visibility=0.92,
    )
    anim = retarget_pose_to_r15(pose_seq, smooth_window=5, loop_blend_sec=0.2, sharpness=0.7)
    identity = np.broadcast_to(np.array([0.0, 0.0, 0.0, 1.0]), (n_frames, 4))

    # Standing right leg should remain nearly vertical (< 5 deg) after gravity de-tilt
    r_ul_med = float(np.median(quat_angle_degrees(anim.local_quats["RightUpperLeg"], identity)))
    r_ll_med = float(np.median(quat_angle_degrees(anim.local_quats["RightLowerLeg"], identity)))
    assert r_ul_med < 5.0
    assert r_ll_med < 5.0

    # High left-leg kick with vis=0.52 must NOT be pulled down to the floor (> 55 deg bend kept)
    l_ll_peak = float(np.max(quat_angle_degrees(anim.local_quats["LeftLowerLeg"], identity)))
    assert l_ll_peak > 55.0
