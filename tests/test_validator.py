"""Offline unit tests for pre-flight Roblox Marketplace emote validator."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from r15_dance_forge.pose import PoseSequence
from r15_dance_forge.retarget import RetargetedAnimation, retarget_pose_to_r15
from r15_dance_forge.validator import validate_animation


def test_validator_passes_clean_looped_dance(dance_pose_sequence: PoseSequence) -> None:
    anim = retarget_pose_to_r15(dance_pose_sequence, smooth_window=7, loop_blend_sec=0.6)
    report = validate_animation(anim)

    assert report.overall_status == "PASS"
    assert report.duration_sec <= 9.6
    assert report.loop_seam_deg < 1.0
    assert report.suggestions == []


def test_validator_fails_on_excessive_duration(dance_pose_sequence: PoseSequence) -> None:
    anim = retarget_pose_to_r15(dance_pose_sequence, smooth_window=7, loop_blend_sec=0.6)
    long_anim = RetargetedAnimation(
        fps=anim.fps,
        timestamps=np.linspace(0.0, 11.2, len(anim.timestamps)),
        local_quats=anim.local_quats,
        hip_bounce_y=anim.hip_bounce_y,
    )
    report = validate_animation(long_anim)
    assert report.overall_status == "FAIL"
    assert any("--duration 9.6" in tip for tip in report.suggestions)


def test_validator_warns_and_suggests_smooth_on_angular_jump(
    dance_pose_sequence: PoseSequence,
) -> None:
    anim = retarget_pose_to_r15(dance_pose_sequence, smooth_window=7, loop_blend_sec=0.6)
    quats = {k: v.copy() for k, v in anim.local_quats.items()}
    # Inject a 50-degree sudden twist jump on RightUpperArm at frame 20
    spike = Rotation.from_euler("z", 50.0, degrees=True)
    base_rot = Rotation.from_quat(quats["RightUpperArm"][19])
    quats["RightUpperArm"][20] = (base_rot * spike).as_quat()

    spiky_anim = RetargetedAnimation(
        fps=anim.fps,
        timestamps=anim.timestamps,
        local_quats=quats,
        hip_bounce_y=anim.hip_bounce_y,
    )
    report = validate_animation(spiky_anim, current_smooth=7)
    assert report.overall_status == "WARN"
    assert report.worst_jump_joint == "RightUpperArm"
    assert report.max_angular_jump_deg > 35.0
    assert any("--smooth 11" in tip for tip in report.suggestions)


def test_validator_flags_unblended_loop_seam(dance_pose_sequence: PoseSequence) -> None:
    unblended = retarget_pose_to_r15(dance_pose_sequence, smooth_window=7, loop_blend_sec=0.0)
    report = validate_animation(unblended, current_loop_blend=0.0)

    seam_check = next(c for c in report.checks if c.name == "Loop-Seam Pose Delta")
    assert seam_check.status in ("WARN", "FAIL")
    assert any("--loop-blend" in tip for tip in report.suggestions)
