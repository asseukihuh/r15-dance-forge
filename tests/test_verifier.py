"""Offline unit tests for R15 FK verification and visual comparison contact sheets."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from conftest import make_neutral_skeleton_rbx
from r15_dance_forge.pose import (
    LEFT_ANKLE,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NUM_MEDIAPIPE_LANDMARKS,
    RIGHT_ANKLE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    PoseSequence,
)
from r15_dance_forge.retarget import RetargetedAnimation, retarget_pose_to_r15
from r15_dance_forge.validator import validate_animation
from r15_dance_forge.verifier import (
    compute_r15_fk_positions,
    render_verification_sheet,
    verify_video_alignment,
)


def _build_full_body_kick_dance(n_frames: int = 60, fps: float = 30.0) -> PoseSequence:
    base = make_neutral_skeleton_rbx()
    seq = np.repeat(base[None, :, :], n_frames, axis=0)
    t = np.arange(n_frames, dtype=np.float64) / fps

    for i, ti in enumerate(t):
        arm_a = 0.85 * np.sin(2.0 * np.pi * 0.7 * ti)
        leg_a = 0.70 * max(0.0, np.sin(2.0 * np.pi * 0.8 * ti))

        r_sh = seq[i, RIGHT_SHOULDER]
        r_ua = np.array([np.sin(arm_a), -np.cos(arm_a), -0.15], dtype=np.float64)
        r_ua /= np.linalg.norm(r_ua)
        seq[i, RIGHT_ELBOW] = r_sh + 0.28 * r_ua
        seq[i, RIGHT_WRIST] = seq[i, RIGHT_ELBOW] + 0.26 * r_ua

        l_sh = seq[i, LEFT_SHOULDER]
        l_ua = np.array([-np.sin(arm_a), -np.cos(arm_a), -0.15], dtype=np.float64)
        l_ua /= np.linalg.norm(l_ua)
        seq[i, LEFT_ELBOW] = l_sh + 0.28 * l_ua
        seq[i, LEFT_WRIST] = seq[i, LEFT_ELBOW] + 0.26 * l_ua

        # Left leg side+front kick and knee bend
        l_hip = seq[i, LEFT_HIP]
        l_thigh = np.array([-0.55 * np.sin(leg_a), -np.cos(leg_a), -0.55 * np.sin(leg_a)])
        l_thigh /= np.linalg.norm(l_thigh)
        seq[i, LEFT_KNEE] = l_hip + 0.45 * l_thigh
        l_shin = np.array([-0.25 * np.sin(leg_a), -np.cos(0.4 * leg_a), 0.75 * np.sin(leg_a)])
        l_shin /= np.linalg.norm(l_shin)
        seq[i, LEFT_ANKLE] = seq[i, LEFT_KNEE] + 0.45 * l_shin

        # Right leg rhythmic counter-step
        r_hip = seq[i, RIGHT_HIP]
        r_step = 0.45 * max(0.0, -np.sin(2.0 * np.pi * 0.8 * ti))
        r_thigh = np.array([0.45 * np.sin(r_step), -np.cos(r_step), -0.35 * np.sin(r_step)])
        r_thigh /= np.linalg.norm(r_thigh)
        seq[i, RIGHT_KNEE] = r_hip + 0.45 * r_thigh
        seq[i, RIGHT_ANKLE] = seq[i, RIGHT_KNEE] + 0.45 * np.array([0.0, -1.0, 0.0])

    # Build matching image-space pixels (Roblox sign: -px, -py) centered in 320x480
    img = np.zeros_like(seq)
    img[:, :, 0] = -160.0 + seq[:, :, 0] * 220.0
    img[:, :, 1] = -240.0 + seq[:, :, 1] * 220.0
    img[:, :, 2] = seq[:, :, 2] * 220.0

    return PoseSequence(
        world_landmarks_rbx=seq,
        visibility=np.full((n_frames, NUM_MEDIAPIPE_LANDMARKS), 0.96, dtype=np.float64),
        fps=fps,
        valid_frame_mask=np.ones((n_frames,), dtype=bool),
        coverage_ratio=1.0,
        mean_core_visibility=0.96,
        image_landmarks_rbx=img,
        frame_size=(320, 480),
    )


def test_compute_r15_fk_neutral_pose_symmetry(neutral_pose_sequence: PoseSequence) -> None:
    anim = retarget_pose_to_r15(neutral_pose_sequence, smooth_window=5, loop_blend_sec=0.2)
    fk = compute_r15_fk_positions(anim)

    assert fk["Head"][0, 1] > fk["Waist"][0, 1] > fk["Root"][0, 1]
    assert fk["LeftShoulder"][0, 1] > fk["LeftElbow"][0, 1] > fk["LeftWrist"][0, 1]
    assert fk["LeftHip"][0, 1] > fk["LeftKnee"][0, 1] > fk["LeftAnkle"][0, 1]
    assert fk["LeftWrist"][0, 0] == pytest.approx(-fk["RightWrist"][0, 0], abs=1e-4)
    assert fk["LeftAnkle"][0, 0] == pytest.approx(-fk["RightAnkle"][0, 0], abs=1e-4)


def test_verify_video_alignment_passes_faithful_full_body_dance() -> None:
    pose_seq = _build_full_body_kick_dance()
    anim = retarget_pose_to_r15(pose_seq, smooth_window=5, loop_blend_sec=0.3, sharpness=0.7)

    fidelity = verify_video_alignment(pose_seq, anim, loop_blend_sec=0.3)
    assert fidelity.overall_status == "PASS"
    assert fidelity.upper_body_err_deg < 10.0
    assert fidelity.lower_body_err_deg < 10.0
    assert fidelity.leg_peak_deg > 25.0

    val_report = validate_animation(anim, current_loop_blend=0.3, pose_seq=pose_seq)
    assert val_report.fidelity is not None
    check_names = {c.name for c in val_report.checks}
    assert {"Upper-Body Video Match", "Lower-Body Video Match", "Full-Body Motion Activity"} <= (
        check_names
    )


def test_verify_video_alignment_fails_when_legs_are_frozen() -> None:
    pose_seq = _build_full_body_kick_dance()
    anim = retarget_pose_to_r15(pose_seq, smooth_window=5, loop_blend_sec=0.3, sharpness=0.7)

    # Freeze all leg quaternions to identity while video has active kicks
    frozen_quats = {k: v.copy() for k, v in anim.local_quats.items()}
    n_frames = len(anim.timestamps)
    identity = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64), (n_frames, 1))
    for leg_j in ("LeftUpperLeg", "LeftLowerLeg", "RightUpperLeg", "RightLowerLeg"):
        frozen_quats[leg_j] = identity.copy()

    frozen_anim = RetargetedAnimation(
        fps=anim.fps,
        timestamps=anim.timestamps,
        local_quats=frozen_quats,
        hip_bounce_y=anim.hip_bounce_y,
        hip_offset_x=anim.hip_offset_x,
        hip_offset_z=anim.hip_offset_z,
    )
    fidelity = verify_video_alignment(pose_seq, frozen_anim, loop_blend_sec=0.3)
    assert fidelity.overall_status == "FAIL"
    act_check = next(c for c in fidelity.checks if c.name == "Full-Body Motion Activity")
    assert act_check.status == "FAIL"


def test_render_verification_sheet_writes_valid_png(tmp_path: Path) -> None:
    pose_seq = _build_full_body_kick_dance(n_frames=36, fps=30.0)
    anim = retarget_pose_to_r15(pose_seq, smooth_window=5, loop_blend_sec=0.2)
    fidelity = verify_video_alignment(pose_seq, anim, loop_blend_sec=0.2)

    vid_path = tmp_path / "clip.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(vid_path), fourcc, 30.0, (320, 480))
    assert writer.isOpened()
    try:
        for i in range(36):
            frame = np.full((480, 320, 3), (30 + i * 2, 40, 55), dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()

    sheet_path = tmp_path / "TestDance_verify.png"
    out = render_verification_sheet(
        vid_path,
        pose_seq,
        anim,
        fidelity,
        sheet_path,
        emote_name="TestDance",
        count=6,
        loop_blend_sec=0.2,
    )
    assert out == sheet_path and sheet_path.is_file()
    img = cv2.imread(str(sheet_path))
    assert img is not None
    assert img.shape[0] > 600 and img.shape[1] > 1200
