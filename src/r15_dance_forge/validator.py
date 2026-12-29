"""Pre-flight Roblox Marketplace emote validator and tuning advisor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from r15_dance_forge.pose import PoseSequence
from r15_dance_forge.retarget import RetargetedAnimation
from r15_dance_forge.verifier import FidelityReport, verify_video_alignment

StatusLevel = Literal["PASS", "WARN", "FAIL"]

MAX_DURATION_PASS_SEC: float = 9.6
MAX_DURATION_FAIL_SEC: float = 10.0

MAX_ROOT_OFFSET_PASS_STUDS: float = 1.5
MAX_ROOT_OFFSET_FAIL_STUDS: float = 2.5

MAX_ANGULAR_JUMP_PASS_DEG: float = 35.0
MAX_ANGULAR_JUMP_FAIL_DEG: float = 65.0

MAX_LOOP_SEAM_PASS_DEG: float = 8.0
MAX_LOOP_SEAM_FAIL_DEG: float = 20.0


@dataclass(frozen=True)
class ValidationCheck:
    """Outcome of a single pre-flight Marketplace emote constraint check."""

    name: str
    status: StatusLevel
    measured: str
    threshold: str
    detail: str


@dataclass(frozen=True)
class ValidationReport:
    """Structured pre-flight validation summary with concrete CLI tuning suggestions."""

    overall_status: StatusLevel
    checks: list[ValidationCheck]
    suggestions: list[str]
    duration_sec: float
    max_root_offset_studs: float
    max_angular_jump_deg: float
    worst_jump_joint: str
    loop_seam_deg: float
    fidelity: FidelityReport | None = None


def quat_angle_degrees(q_a: np.ndarray, q_b: np.ndarray) -> np.ndarray:
    """Compute geodesic angular distance in degrees between scalar-last unit quaternions."""
    a = np.asarray(q_a, dtype=np.float64)
    b = np.asarray(q_b, dtype=np.float64)
    a_norm = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-8)
    b_norm = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-8)
    dots = np.clip(np.abs(np.sum(a_norm * b_norm, axis=-1)), 0.0, 1.0)
    return np.degrees(2.0 * np.arccos(dots))


def _next_odd_window(current_smooth: int, minimum: int = 11) -> int:
    target = max(minimum, int(current_smooth) + 4)
    return target if target % 2 == 1 else target + 1


def validate_animation(
    anim: RetargetedAnimation,
    *,
    current_smooth: int = 7,
    current_loop_blend: float = 0.6,
    pose_seq: PoseSequence | None = None,
) -> ValidationReport:
    """Validate a solved R15 animation against Roblox Marketplace Emote guidelines."""
    checks: list[ValidationCheck] = []
    suggestions: list[str] = []

    # 1. Total duration (<= 10.0s hard Marketplace limit)
    duration_sec = float(anim.timestamps[-1]) if len(anim.timestamps) > 0 else 0.0
    if duration_sec > MAX_DURATION_FAIL_SEC:
        dur_status: StatusLevel = "FAIL"
        dur_detail = "Exceeds Roblox's 10.0s Marketplace Emote duration cap."
        suggestions.append("Re-run with `--duration 9.6` to stay safely within the 10s limit.")
    elif duration_sec > MAX_DURATION_PASS_SEC:
        dur_status = "WARN"
        dur_detail = "Close to the 10.0s cap; slight timing overhead may risk rejection."
        suggestions.append("Consider trimming with `--duration 9.6` for comfortable headroom.")
    else:
        dur_status = "PASS"
        dur_detail = "Within safe Marketplace duration budget."

    checks.append(
        ValidationCheck(
            name="Total Duration",
            status=dur_status,
            measured=f"{duration_sec:.2f}s",
            threshold=f"<= {MAX_DURATION_FAIL_SEC:.1f}s (target <= {MAX_DURATION_PASS_SEC:.1f}s)",
            detail=dur_detail,
        )
    )

    # 2. Max root offset (studs) across 3D hip translation (X, Y, Z)
    hip_x = (
        anim.hip_offset_x
        if anim.hip_offset_x is not None
        else np.zeros_like(anim.hip_bounce_y)
    )
    hip_z = (
        anim.hip_offset_z
        if anim.hip_offset_z is not None
        else np.zeros_like(anim.hip_bounce_y)
    )
    root_mag = np.sqrt(hip_x**2 + anim.hip_bounce_y**2 + hip_z**2)
    max_root_offset = float(np.max(root_mag)) if len(root_mag) else 0.0
    if max_root_offset > MAX_ROOT_OFFSET_FAIL_STUDS:
        root_status: StatusLevel = "FAIL"
        root_detail = "Excessive root translation risks Marketplace bounds rejection."
        suggestions.append("Keep camera steady and full feet visible to reduce root drift.")
    elif max_root_offset > MAX_ROOT_OFFSET_PASS_STUDS:
        root_status = "WARN"
        root_detail = "Noticeable hip travel; inspect feet grounding in Studio."
        suggestions.append("Preview in Studio to ensure feet stay grounded during peak sway.")
    else:
        root_status = "PASS"
        root_detail = "Root stays tightly grounded within Marketplace bounds."

    checks.append(
        ValidationCheck(
            name="Max Root Offset",
            status=root_status,
            measured=f"{max_root_offset:.2f} studs",
            threshold=f"<= {MAX_ROOT_OFFSET_PASS_STUDS:.1f} studs",
            detail=root_detail,
        )
    )

    # 3. Max frame-to-frame joint angular velocity / jump (degrees)
    max_jump_deg = 0.0
    worst_joint = "None"
    worst_frame = 0
    for joint_name, quats in anim.local_quats.items():
        if len(quats) < 2:
            continue
        deltas = quat_angle_degrees(quats[:-1], quats[1:])
        idx = int(np.argmax(deltas))
        peak = float(deltas[idx])
        if peak > max_jump_deg:
            max_jump_deg = peak
            worst_joint = joint_name
            worst_frame = idx + 1

    if max_jump_deg > MAX_ANGULAR_JUMP_FAIL_DEG:
        jump_status: StatusLevel = "FAIL"
        jump_detail = f"Severe snap on {worst_joint} at frame {worst_frame}."
        suggested_smooth = _next_odd_window(current_smooth, minimum=11)
        suggestions.append(
            f"Re-run with `--smooth {suggested_smooth}` (or `--fps 24`) to tame sharp joint snaps."
        )
    elif max_jump_deg > MAX_ANGULAR_JUMP_PASS_DEG:
        jump_status = "WARN"
        jump_detail = f"Fast rotation on {worst_joint} at frame {worst_frame}."
        suggested_smooth = _next_odd_window(current_smooth, minimum=11)
        suggestions.append(
            f"Re-run with `--smooth {suggested_smooth}` to smooth angular jumps above "
            f"{MAX_ANGULAR_JUMP_PASS_DEG:.0f} deg."
        )
    else:
        jump_status = "PASS"
        jump_detail = f"Smooth motion across all joints (peak: {worst_joint})."

    checks.append(
        ValidationCheck(
            name="Max Joint Angular Jump",
            status=jump_status,
            measured=f"{max_jump_deg:.1f} deg ({worst_joint})",
            threshold=f"<= {MAX_ANGULAR_JUMP_PASS_DEG:.0f} deg/frame",
            detail=jump_detail,
        )
    )

    # 4. Loop-seam pose delta (final frame vs frame 0)
    loop_seam_deg = 0.0
    worst_seam_joint = "None"
    for joint_name, quats in anim.local_quats.items():
        if len(quats) < 2:
            continue
        seam = float(quat_angle_degrees(quats[-1], quats[0]))
        if seam > loop_seam_deg:
            loop_seam_deg = seam
            worst_seam_joint = joint_name

    if loop_seam_deg > MAX_LOOP_SEAM_FAIL_DEG:
        seam_status: StatusLevel = "FAIL"
        seam_detail = f"Visible loop pop on {worst_seam_joint} between end and frame 1."
        suggested_blend = max(0.8, round(current_loop_blend + 0.4, 1))
        suggestions.append(
            f"Increase loop cross-fade with `--loop-blend {suggested_blend:.1f}`."
        )
    elif loop_seam_deg > MAX_LOOP_SEAM_PASS_DEG:
        seam_status = "WARN"
        seam_detail = f"Minor loop discontinuity on {worst_seam_joint}."
        suggested_blend = max(0.8, round(current_loop_blend + 0.3, 1))
        suggestions.append(
            f"Try `--loop-blend {suggested_blend:.1f}` for a tighter loop seam."
        )
    else:
        seam_status = "PASS"
        seam_detail = "Seamless end-to-start loop convergence."

    checks.append(
        ValidationCheck(
            name="Loop-Seam Pose Delta",
            status=seam_status,
            measured=f"{loop_seam_deg:.1f} deg",
            threshold=f"<= {MAX_LOOP_SEAM_PASS_DEG:.0f} deg",
            detail=seam_detail,
        )
    )

    fidelity: FidelityReport | None = None
    if pose_seq is not None:
        fidelity = verify_video_alignment(pose_seq, anim, loop_blend_sec=current_loop_blend)
        for item in fidelity.checks:
            checks.append(
                ValidationCheck(
                    name=item.name,
                    status=item.status,
                    measured=item.measured,
                    threshold=item.threshold,
                    detail=item.detail,
                )
            )
        suggestions.extend(fidelity.suggestions)

    statuses = {c.status for c in checks}
    if "FAIL" in statuses:
        overall: StatusLevel = "FAIL"
    elif "WARN" in statuses:
        overall = "WARN"
    else:
        overall = "PASS"

    return ValidationReport(
        overall_status=overall,
        checks=checks,
        suggestions=suggestions,
        duration_sec=duration_sec,
        max_root_offset_studs=max_root_offset,
        max_angular_jump_deg=max_jump_deg,
        worst_jump_joint=worst_joint,
        loop_seam_deg=loop_seam_deg,
        fidelity=fidelity,
    )
