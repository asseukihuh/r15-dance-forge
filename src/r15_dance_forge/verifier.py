"""Video-vs-R15 forward kinematics verification and visual side-by-side contact sheet."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation

from r15_dance_forge.pose import (
    LEFT_ANKLE,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    POSE_CONNECTIONS,
    RIGHT_ANKLE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    PoseSequence,
)
from r15_dance_forge.retarget import RetargetedAnimation, _detrend_lateral

FidelityStatus = Literal["PASS", "WARN", "FAIL"]

UPPER_ANGLE_PASS_DEG: float = 18.0
UPPER_ANGLE_FAIL_DEG: float = 28.0
LOWER_ANGLE_PASS_DEG: float = 18.0
LOWER_ANGLE_FAIL_DEG: float = 28.0

_UPPER_BONE_PAIRS: tuple[tuple[int, int, str, str], ...] = (
    (LEFT_SHOULDER, LEFT_ELBOW, "LeftShoulder", "LeftElbow"),
    (LEFT_ELBOW, LEFT_WRIST, "LeftElbow", "LeftWrist"),
    (RIGHT_SHOULDER, RIGHT_ELBOW, "RightShoulder", "RightElbow"),
    (RIGHT_ELBOW, RIGHT_WRIST, "RightElbow", "RightWrist"),
)

_LOWER_BONE_PAIRS: tuple[tuple[int, int, str, str], ...] = (
    (LEFT_HIP, LEFT_KNEE, "LeftHip", "LeftKnee"),
    (LEFT_KNEE, LEFT_ANKLE, "LeftKnee", "LeftAnkle"),
    (RIGHT_HIP, RIGHT_KNEE, "RightHip", "RightKnee"),
    (RIGHT_KNEE, RIGHT_ANKLE, "RightKnee", "RightAnkle"),
)

_UPPER_LEG_PAIRS: tuple[tuple[int, int, str, str], ...] = (
    (LEFT_HIP, LEFT_KNEE, "LeftHip", "LeftKnee"),
    (RIGHT_HIP, RIGHT_KNEE, "RightHip", "RightKnee"),
)

_LEFT_MP_INDICES: frozenset[int] = frozenset(
    {LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST, LEFT_HIP, LEFT_KNEE, LEFT_ANKLE, 17, 19, 21, 29, 31}
)
_RIGHT_MP_INDICES: frozenset[int] = frozenset(
    {
        RIGHT_SHOULDER,
        RIGHT_ELBOW,
        RIGHT_WRIST,
        RIGHT_HIP,
        RIGHT_KNEE,
        RIGHT_ANKLE,
        18,
        20,
        22,
        30,
        32,
    }
)


@dataclass(frozen=True)
class FidelityCheckItem:
    """Single quantitative video-vs-R15 alignment check."""

    name: str
    status: FidelityStatus
    measured: str
    threshold: str
    detail: str


@dataclass(frozen=True)
class FidelityReport:
    """Quantitative comparison between tracked video pose and solved R15 FK animation."""

    overall_status: FidelityStatus
    upper_body_err_deg: float
    lower_body_err_deg: float
    hip_sway_corr: float | None
    arm_peak_deg: float
    torso_peak_deg: float
    leg_peak_deg: float
    video_leg_rom_deg: float
    per_frame_err_deg: np.ndarray
    checks: list[FidelityCheckItem]
    suggestions: list[str]


def _rot_mats(quats: np.ndarray) -> np.ndarray:
    arr = np.asarray(quats, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    arr = arr / np.maximum(norms, 1e-8)
    return Rotation.from_quat(arr).as_matrix()


def _apply_offset(rot_mats: np.ndarray, offset: tuple[float, float, float]) -> np.ndarray:
    vec = np.asarray(offset, dtype=np.float64)
    return np.einsum("nij,j->ni", rot_mats, vec)


def _quat_dev_deg(quats: np.ndarray) -> np.ndarray:
    arr = np.asarray(quats, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    arr = arr / np.maximum(norms, 1e-8)
    w = np.clip(np.abs(arr[:, 3]), 0.0, 1.0)
    return np.degrees(2.0 * np.arccos(w))


def compute_r15_fk_positions(anim: RetargetedAnimation) -> dict[str, np.ndarray]:
    """Compute canonical Roblox R15 world joint positions (studs, HRP-local) for every frame."""
    n_frames = len(anim.timestamps)
    hip_x = (
        anim.hip_offset_x
        if anim.hip_offset_x is not None
        else np.zeros((n_frames,), dtype=np.float64)
    )
    hip_y = np.asarray(anim.hip_bounce_y, dtype=np.float64)
    hip_z = (
        anim.hip_offset_z
        if anim.hip_offset_z is not None
        else np.zeros((n_frames,), dtype=np.float64)
    )

    r_lt = _rot_mats(anim.local_quats["LowerTorso"])
    r_ut = r_lt @ _rot_mats(anim.local_quats["UpperTorso"])
    r_head = r_ut @ _rot_mats(anim.local_quats["Head"])

    r_lua = r_ut @ _rot_mats(anim.local_quats["LeftUpperArm"])
    r_lla = r_lua @ _rot_mats(anim.local_quats["LeftLowerArm"])
    r_lh = r_lla @ _rot_mats(anim.local_quats["LeftHand"])

    r_rua = r_ut @ _rot_mats(anim.local_quats["RightUpperArm"])
    r_rla = r_rua @ _rot_mats(anim.local_quats["RightLowerArm"])
    r_rh = r_rla @ _rot_mats(anim.local_quats["RightHand"])

    r_lul = r_lt @ _rot_mats(anim.local_quats["LeftUpperLeg"])
    r_lll = r_lul @ _rot_mats(anim.local_quats["LeftLowerLeg"])
    r_lf = r_lll @ _rot_mats(anim.local_quats["LeftFoot"])

    r_rul = r_lt @ _rot_mats(anim.local_quats["RightUpperLeg"])
    r_rll = r_rul @ _rot_mats(anim.local_quats["RightLowerLeg"])
    r_rf = r_rll @ _rot_mats(anim.local_quats["RightFoot"])

    # Exact canonical R15 AnimationConstraint offsets (studs) measured from Studio Workspace.Rig
    root = np.column_stack((hip_x, -1.000 + hip_y, hip_z))
    waist = root + _apply_offset(r_lt, (0.0, 0.401, 0.0))
    neck = waist + _apply_offset(r_ut, (0.0, 1.698, 0.0))
    head = neck + _apply_offset(r_head, (0.0, 0.576, 0.0))

    l_sh_pivot = waist + _apply_offset(r_ut, (-0.972, 1.446, 0.0))
    l_sh = l_sh_pivot + _apply_offset(r_lua, (-0.501, 0.0, 0.0))
    l_el = l_sh + _apply_offset(r_lua, (0.0, -0.774, 0.0))
    l_wr = l_el + _apply_offset(r_lla, (0.0, -0.807, 0.0))
    l_ha = l_wr + _apply_offset(r_lh, (0.0, -0.264, 0.0))

    r_sh_pivot = waist + _apply_offset(r_ut, (0.972, 1.446, 0.0))
    r_sh = r_sh_pivot + _apply_offset(r_rua, (0.501, 0.0, 0.0))
    r_el = r_sh + _apply_offset(r_rua, (0.0, -0.774, 0.0))
    r_wr = r_el + _apply_offset(r_rla, (0.0, -0.807, 0.0))
    r_ha = r_wr + _apply_offset(r_rh, (0.0, -0.264, 0.0))

    l_hip = root + _apply_offset(r_lt, (-0.498, 0.0, 0.0))
    l_kn = l_hip + _apply_offset(r_lul, (0.0, -0.921, 0.0))
    l_an = l_kn + _apply_offset(r_lll, (0.0, -1.009, 0.0))
    l_ft = l_an + _apply_offset(r_lf, (0.0, -0.106, -0.450))

    r_hip = root + _apply_offset(r_lt, (0.498, 0.0, 0.0))
    r_kn = r_hip + _apply_offset(r_rul, (0.0, -0.921, 0.0))
    r_an = r_kn + _apply_offset(r_rll, (0.0, -1.009, 0.0))
    r_ft = r_an + _apply_offset(r_rf, (0.0, -0.106, -0.450))

    return {
        "Root": root,
        "Waist": waist,
        "Neck": neck,
        "Head": head,
        "LeftShoulderPivot": l_sh_pivot,
        "LeftShoulder": l_sh,
        "LeftElbow": l_el,
        "LeftWrist": l_wr,
        "LeftHand": l_ha,
        "RightShoulderPivot": r_sh_pivot,
        "RightShoulder": r_sh,
        "RightElbow": r_el,
        "RightWrist": r_wr,
        "RightHand": r_ha,
        "LeftHip": l_hip,
        "LeftKnee": l_kn,
        "LeftAnkle": l_an,
        "LeftFoot": l_ft,
        "RightHip": r_hip,
        "RightKnee": r_kn,
        "RightAnkle": r_an,
        "RightFoot": r_ft,
    }


def _segment_2d_angle_errors(
    ref_xy: np.ndarray,
    vis: np.ndarray,
    fk: dict[str, np.ndarray],
    pairs: tuple[tuple[int, int, str, str], ...],
    core_end: int,
) -> tuple[float, np.ndarray]:
    """Compute visibility-weighted mean 2D frontal bone angle error (deg) and per-frame mean."""
    n_frames = len(ref_xy)
    frame_err_sum = np.zeros((n_frames,), dtype=np.float64)
    frame_w_sum = np.zeros((n_frames,), dtype=np.float64)
    core_err_sum = 0.0
    core_w_sum = 0.0

    for mp_a, mp_b, fk_a, fk_b in pairs:
        v_vid = ref_xy[:, mp_b, :2] - ref_xy[:, mp_a, :2]
        v_fk = fk[fk_b][:, :2] - fk[fk_a][:, :2]

        vid_len = np.linalg.norm(v_vid, axis=-1)
        fk_len = np.linalg.norm(v_fk, axis=-1)
        vid_p75 = float(np.percentile(vid_len[:core_end], 75))
        fk_p75 = float(np.percentile(fk_len[:core_end], 75))

        if vid_p75 < 1e-6 or fk_p75 < 1e-6:
            continue

        pair_vis = np.minimum(vis[:, mp_a], vis[:, mp_b])
        valid = (pair_vis >= 0.50) & (vid_len >= 0.30 * vid_p75) & (fk_len >= 0.30 * fk_p75)
        if not np.any(valid):
            continue

        u_vid = v_vid / np.maximum(vid_len[:, None], 1e-8)
        u_fk = v_fk / np.maximum(fk_len[:, None], 1e-8)
        dots = np.clip(np.sum(u_vid * u_fk, axis=-1), -1.0, 1.0)
        errs = np.degrees(np.arccos(dots))

        weights = np.where(valid, pair_vis, 0.0)
        frame_err_sum += errs * weights
        frame_w_sum += weights

        core_err_sum += float(np.sum(errs[:core_end] * weights[:core_end]))
        core_w_sum += float(np.sum(weights[:core_end]))

    per_frame = np.where(frame_w_sum > 1e-6, frame_err_sum / np.maximum(frame_w_sum, 1e-6), 0.0)
    mean_err = (core_err_sum / core_w_sum) if core_w_sum > 1e-6 else 0.0
    return float(mean_err), per_frame


def _compute_video_leg_rom_deg(pose_seq: PoseSequence, core_end: int) -> float:
    """Estimate peak-to-peak 3D leg bone angular motion (deg) on visible core frames."""
    pts = pose_seq.world_landmarks_rbx[:core_end]
    vis = pose_seq.visibility[:core_end]
    down = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    best_rom = 0.0

    for a_idx, b_idx in (
        (LEFT_HIP, LEFT_KNEE),
        (LEFT_KNEE, LEFT_ANKLE),
        (RIGHT_HIP, RIGHT_KNEE),
        (RIGHT_KNEE, RIGHT_ANKLE),
    ):
        v_pair = np.minimum(vis[:, a_idx], vis[:, b_idx])
        mask = v_pair >= 0.50
        if int(np.sum(mask)) < 4:
            continue
        vec = pts[mask, b_idx] - pts[mask, a_idx]
        norms = np.linalg.norm(vec, axis=-1)
        ok = norms > 1e-4
        if int(np.sum(ok)) < 4:
            continue
        unit = vec[ok] / norms[ok, None]
        ang = np.degrees(np.arccos(np.clip(unit @ down, -1.0, 1.0)))
        rom = float(np.percentile(ang, 95) - np.percentile(ang, 5))
        if rom > best_rom:
            best_rom = rom
    return best_rom


def verify_video_alignment(
    pose_seq: PoseSequence,
    anim: RetargetedAnimation,
    *,
    loop_blend_sec: float = 0.6,
) -> FidelityReport:
    """Verify solved R15 FK animation against tracked input video landmarks."""
    n_frames = min(len(pose_seq.world_landmarks_rbx), len(anim.timestamps))
    blend_frames = max(2, int(round(loop_blend_sec * anim.fps))) if loop_blend_sec > 0.0 else 0
    core_end = max(2, n_frames - blend_frames)

    fk = compute_r15_fk_positions(anim)
    ref_xy = (
        pose_seq.image_landmarks_rbx[:n_frames, :, :2]
        if pose_seq.image_landmarks_rbx is not None
        else pose_seq.world_landmarks_rbx[:n_frames, :, :2]
    )
    vis = pose_seq.visibility[:n_frames]

    upper_err, upper_pf = _segment_2d_angle_errors(ref_xy, vis, fk, _UPPER_BONE_PAIRS, core_end)

    ank_vis_pair = 0.5 * (vis[:core_end, LEFT_ANKLE] + vis[:core_end, RIGHT_ANKLE])
    clip_ank_vis = float(np.median(ank_vis_pair))
    legs_cropped = clip_ank_vis < 0.50
    lower_pairs = _UPPER_LEG_PAIRS if legs_cropped else _LOWER_BONE_PAIRS
    lower_err, lower_pf = _segment_2d_angle_errors(ref_xy, vis, fk, lower_pairs, core_end)

    per_frame_err = 0.5 * (upper_pf + lower_pf)

    # Regional 3D joint angular activity (p95 deviation from neutral across core frames)
    arm_peak = max(
        float(np.percentile(_quat_dev_deg(anim.local_quats[j][:core_end]), 95))
        for j in ("LeftUpperArm", "LeftLowerArm", "RightUpperArm", "RightLowerArm")
    )
    torso_peak = max(
        float(np.percentile(_quat_dev_deg(anim.local_quats[j][:core_end]), 95))
        for j in ("LowerTorso", "UpperTorso")
    )
    leg_peak = max(
        float(np.percentile(_quat_dev_deg(anim.local_quats[j][:core_end]), 95))
        for j in ("LeftUpperLeg", "LeftLowerLeg", "RightUpperLeg", "RightLowerLeg")
    )
    video_leg_rom = _compute_video_leg_rom_deg(pose_seq, core_end)

    checks: list[FidelityCheckItem] = []
    suggestions: list[str] = []

    # 1. Upper-Body Video Match
    if upper_err > UPPER_ANGLE_FAIL_DEG:
        up_status: FidelityStatus = "FAIL"
        up_detail = "Arms diverge noticeably from input video; inspect _verify.png."
        suggestions.append(
            "Inspect output/<name>_verify.png and try lower `--smooth` or a brighter clip."
        )
    elif upper_err > UPPER_ANGLE_PASS_DEG:
        up_status = "WARN"
        up_detail = "Moderate frontal arm difference (often caused by heavy smoothing)."
        suggestions.append("Try `--sharpness 0.8` or lower `--smooth` if arm hits look softened.")
    else:
        up_status = "PASS"
        up_detail = "R15 upper-body arms track video limb angles closely."

    checks.append(
        FidelityCheckItem(
            name="Upper-Body Video Match",
            status=up_status,
            measured=f"{upper_err:.1f} deg err",
            threshold=f"<= {UPPER_ANGLE_PASS_DEG:.0f} deg",
            detail=up_detail,
        )
    )

    # 2. Lower-Body Video Match
    if legs_cropped:
        low_status: FidelityStatus = "PASS" if lower_err <= LOWER_ANGLE_FAIL_DEG else "WARN"
        low_detail = "Ankles cropped off-screen; grounded thighs match visible upper legs."
    elif lower_err > LOWER_ANGLE_FAIL_DEG:
        low_status = "FAIL"
        low_detail = "Legs diverge from video footwork; inspect _verify.png."
        suggestions.append("Inspect output/<name>_verify.png to verify lower-body tracking.")
    elif lower_err > LOWER_ANGLE_PASS_DEG:
        low_status = "WARN"
        low_detail = "Minor lower-limb angle deviation on fast footwork."
    else:
        low_status = "PASS"
        low_detail = "R15 thighs and shins track full-body video leg motion accurately."

    checks.append(
        FidelityCheckItem(
            name="Lower-Body Video Match",
            status=low_status,
            measured=f"{lower_err:.1f} deg err",
            threshold=f"<= {LOWER_ANGLE_PASS_DEG:.0f} deg",
            detail=low_detail,
        )
    )

    # 3. Full-Body Motion Activity (catches "only hands tracked / frozen legs" regressions)
    if not legs_cropped and video_leg_rom >= 12.0 and leg_peak < 15.0:
        act_status: FidelityStatus = "FAIL"
        act_detail = (
            f"Legs appear under-animated ({leg_peak:.0f} deg vs {video_leg_rom:.0f} deg video ROM)."
        )
        suggestions.append("Ensure full legs stay visible and unobstructed during retargeting.")
    elif not legs_cropped and video_leg_rom >= 20.0 and leg_peak < 22.0:
        act_status = "WARN"
        act_detail = f"Leg motion is damped relative to video ({video_leg_rom:.0f} deg ROM)."
    else:
        act_status = "PASS"
        act_detail = "Full-body articulation captured across arms, torso, and legs."

    checks.append(
        FidelityCheckItem(
            name="Full-Body Motion Activity",
            status=act_status,
            measured=f"Arms {arm_peak:.0f}d | Torso {torso_peak:.0f}d | Legs {leg_peak:.0f}d",
            threshold="Active full-body ROM",
            detail=act_detail,
        )
    )

    # 4. Lateral Hip Sway Tracking (only scored when visible lateral hip travel exists)
    hip_sway_corr: float | None = None
    if pose_seq.image_landmarks_rbx is not None and anim.hip_offset_x is not None and core_end >= 6:
        im_core = pose_seq.image_landmarks_rbx[:core_end]
        mid_hip_x = 0.5 * (im_core[:, LEFT_HIP, 0] + im_core[:, RIGHT_HIP, 0])
        mid_sh_xy = 0.5 * (im_core[:, LEFT_SHOULDER, :2] + im_core[:, RIGHT_SHOULDER, :2])
        mid_hip_xy = 0.5 * (im_core[:, LEFT_HIP, :2] + im_core[:, RIGHT_HIP, :2])
        med_torso = float(np.median(np.linalg.norm(mid_sh_xy - mid_hip_xy, axis=-1)))
        vid_sway = _detrend_lateral(mid_hip_x, anim.fps)
        r15_sway = anim.hip_offset_x[:core_end]

        if (
            med_torso > 1e-3
            and float(np.std(vid_sway)) > 0.015 * med_torso
            and float(np.ptp(r15_sway)) > 0.15
        ):
            r_val = float(np.corrcoef(vid_sway, r15_sway)[0, 1])
            if np.isfinite(r_val):
                hip_sway_corr = r_val
                if r_val < 0.35:
                    sway_status: FidelityStatus = "FAIL"
                    sway_detail = "R15 lateral hip sway is out of phase with video."
                elif r_val < 0.65:
                    sway_status = "WARN"
                    sway_detail = "Partial lateral hip sway correlation with video."
                else:
                    sway_status = "PASS"
                    sway_detail = "R15 pelvis sway tracks video weight shifts cleanly."
                checks.append(
                    FidelityCheckItem(
                        name="Hip Sway Tracking",
                        status=sway_status,
                        measured=f"r = {r_val:.2f}",
                        threshold=">= 0.65",
                        detail=sway_detail,
                    )
                )

    statuses = {c.status for c in checks}
    overall: FidelityStatus = (
        "FAIL" if "FAIL" in statuses else ("WARN" if "WARN" in statuses else "PASS")
    )

    return FidelityReport(
        overall_status=overall,
        upper_body_err_deg=upper_err,
        lower_body_err_deg=lower_err,
        hip_sway_corr=hip_sway_corr,
        arm_peak_deg=arm_peak,
        torso_peak_deg=torso_peak,
        leg_peak_deg=leg_peak,
        video_leg_rom_deg=video_leg_rom,
        per_frame_err_deg=per_frame_err,
        checks=checks,
        suggestions=suggestions,
    )


def select_verification_keyframes(
    pose_seq: PoseSequence,
    anim: RetargetedAnimation,
    *,
    count: int = 6,
    loop_blend_sec: float = 0.6,
) -> list[int]:
    """Select well-spaced choreographic peak frames across the active core animation."""
    n_frames = min(len(pose_seq.world_landmarks_rbx), len(anim.timestamps))
    blend_frames = max(2, int(round(loop_blend_sec * anim.fps))) if loop_blend_sec > 0.0 else 0
    core_end = max(2, n_frames - blend_frames)
    k = max(1, min(int(count), core_end))
    if core_end <= k:
        return list(range(core_end))

    min_gap = max(1, core_end // (k * 2))
    chosen: list[int] = []

    def _try_add(idx: int) -> None:
        idx = int(np.clip(idx, 0, core_end - 1))
        if all(abs(idx - prev) >= min_gap for prev in chosen):
            chosen.append(idx)

    pts = pose_seq.world_landmarks_rbx[:core_end]
    # 1. Peak leg/knee lift (highest knee flexion or ankle lift)
    l_leg_bend = _quat_dev_deg(anim.local_quats["LeftLowerLeg"][:core_end])
    r_leg_bend = _quat_dev_deg(anim.local_quats["RightLowerLeg"][:core_end])
    _try_add(int(np.argmax(np.maximum(l_leg_bend, r_leg_bend))))

    # 2. Peak overhead arm raise (highest wrist Y)
    max_wrist_y = np.maximum(pts[:, LEFT_WRIST, 1], pts[:, RIGHT_WRIST, 1])
    _try_add(int(np.argmax(max_wrist_y)))

    # 3. Widest arm spread (max wrist-to-wrist X span)
    arm_span = np.abs(pts[:, RIGHT_WRIST, 0] - pts[:, LEFT_WRIST, 0])
    _try_add(int(np.argmax(arm_span)))

    # 4. Peak lateral hip sway
    if anim.hip_offset_x is not None:
        _try_add(int(np.argmax(np.abs(anim.hip_offset_x[:core_end]))))

    # Fill remaining slots with evenly spaced anchors
    anchors = np.linspace(int(0.08 * core_end), int(0.88 * (core_end - 1)), num=k * 2, dtype=int)
    for anc in anchors:
        if len(chosen) >= k:
            break
        _try_add(int(anc))

    # Fallback if min_gap was too tight
    if len(chosen) < k:
        for anc in np.linspace(0, core_end - 1, num=k, dtype=int):
            if int(anc) not in chosen:
                chosen.append(int(anc))
            if len(chosen) >= k:
                break

    return sorted(chosen[:k])


def _render_video_tile(
    frame_bgr: np.ndarray,
    pose_seq: PoseSequence,
    frame_idx: int,
    tile_w: int,
    tile_h: int,
    timestamp_sec: float,
) -> np.ndarray:
    """Crop cleanly around the tracked dancer and draw color-coded 2D skeleton overlay."""
    import cv2

    h, w = frame_bgr.shape[:2]
    canvas = frame_bgr.copy()
    im = pose_seq.image_landmarks_rbx
    vis = pose_seq.visibility[frame_idx]

    x0, y0, x1, y1 = 0, 0, w, h
    if im is not None:
        px = -im[frame_idx, :, 0]
        py = -im[frame_idx, :, 1]
        valid_j = vis >= 0.25
        if np.any(valid_j):
            min_x, max_x = float(np.min(px[valid_j])), float(np.max(px[valid_j]))
            min_y, max_y = float(np.min(py[valid_j])), float(np.max(py[valid_j]))
            box_h = max(80.0, (max_y - min_y) * 1.32)
            box_w = max(box_h * (tile_w / float(tile_h)), (max_x - min_x) * 1.45)
            cx = 0.5 * (min_x + max_x)
            cy = 0.5 * (min_y + max_y)
            x0 = int(np.clip(round(cx - 0.5 * box_w), 0, max(0, w - 2)))
            x1 = int(np.clip(round(cx + 0.5 * box_w), x0 + 2, w))
            y0 = int(np.clip(round(cy - 0.5 * box_h), 0, max(0, h - 2)))
            y1 = int(np.clip(round(cy + 0.5 * box_h), y0 + 2, h))

        # Draw tracked skeleton on full frame before cropping for crisp line placement
        for a, b in POSE_CONNECTIONS:
            if min(vis[a], vis[b]) < 0.25:
                continue
            pt_a = (int(round(px[a])), int(round(py[a])))
            pt_b = (int(round(px[b])), int(round(py[b])))
            if a in _LEFT_MP_INDICES and b in _LEFT_MP_INDICES:
                color = (255, 220, 60)  # Left = Cyan (BGR)
            elif a in _RIGHT_MP_INDICES and b in _RIGHT_MP_INDICES:
                color = (60, 165, 255)  # Right = Orange (BGR)
            else:
                color = (120, 245, 140)  # Core/Torso = Mint
            cv2.line(canvas, pt_a, pt_b, color, 3, cv2.LINE_AA)

        for j in range(len(px)):
            if vis[j] < 0.25:
                continue
            color = (
                (255, 220, 60)
                if j in _LEFT_MP_INDICES
                else ((60, 165, 255) if j in _RIGHT_MP_INDICES else (240, 245, 250))
            )
            cv2.circle(canvas, (int(round(px[j])), int(round(py[j]))), 4, color, -1, cv2.LINE_AA)

    crop = canvas[y0:y1, x0:x1]
    crop_h, crop_w = crop.shape[:2]
    scale = min(tile_w / float(max(crop_w, 1)), tile_h / float(max(crop_h, 1)))
    new_w = max(1, int(round(crop_w * scale)))
    new_h = max(1, int(round(crop_h * scale)))
    resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

    tile = np.full((tile_h, tile_w, 3), (18, 20, 26), dtype=np.uint8)
    ox = (tile_w - new_w) // 2
    oy = (tile_h - new_h) // 2
    tile[oy : oy + new_h, ox : ox + new_w] = resized

    cv2.rectangle(tile, (0, 0), (tile_w, 26), (14, 16, 22), -1)
    cv2.putText(
        tile,
        f"VIDEO t={timestamp_sec:.2f}s (f{frame_idx})",
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (235, 240, 248),
        1,
        cv2.LINE_AA,
    )
    return tile


def _render_r15_tile(
    fk: dict[str, np.ndarray],
    frame_idx: int,
    tile_w: int,
    tile_h: int,
    frame_err_deg: float,
) -> np.ndarray:
    """Render front-view 3D-projected Roblox R15 mannequin for a single frame."""
    import cv2

    tile = np.full((tile_h, tile_w, 3), (22, 25, 34), dtype=np.uint8)

    # Subtle studio grid and ground line (Y = -3.19 studs = rest foot bottom)
    scale = tile_h / 7.2
    cx = tile_w * 0.5
    cy = tile_h * 0.45

    def _proj(pt3: np.ndarray) -> tuple[int, int]:
        # Front camera looking from -Z toward +Z: -rbx_x maps to screen +X (matches video!)
        persp = 1.0 / (1.0 + 0.045 * float(pt3[2]))
        sx = int(round(cx - float(pt3[0]) * scale * persp))
        sy = int(round(cy - float(pt3[1]) * scale * persp))
        return sx, sy

    floor_y = int(round(cy - (-3.19) * scale))
    for gy in range(36, tile_h, 36):
        cv2.line(tile, (0, gy), (tile_w, gy), (32, 36, 48), 1)
    for gx in range(36, tile_w, 36):
        cv2.line(tile, (gx, 0), (gx, tile_h), (32, 36, 48), 1)
    if 0 <= floor_y < tile_h:
        cv2.line(tile, (8, floor_y), (tile_w - 8, floor_y), (70, 140, 210), 2)

    pts2d = {k: _proj(v[frame_idx]) for k, v in fk.items()}

    # Draw R15 torso quadrilateral
    torso_poly = np.array(
        [
            pts2d["LeftShoulderPivot"],
            pts2d["RightShoulderPivot"],
            pts2d["RightHip"],
            pts2d["LeftHip"],
        ],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(tile, torso_poly, (62, 74, 96), cv2.LINE_AA)
    cv2.polylines(tile, [torso_poly], True, (215, 225, 240), 2, cv2.LINE_AA)

    # Spine & head
    cv2.line(tile, pts2d["Root"], pts2d["Waist"], (220, 230, 245), 3, cv2.LINE_AA)
    cv2.line(tile, pts2d["Waist"], pts2d["Neck"], (220, 230, 245), 3, cv2.LINE_AA)
    cv2.line(tile, pts2d["Neck"], pts2d["Head"], (220, 230, 245), 3, cv2.LINE_AA)
    cv2.circle(tile, pts2d["Head"], int(round(0.42 * scale)), (225, 232, 245), 2, cv2.LINE_AA)

    # Limb segments: Left = Cyan (BGR), Right = Orange (BGR)
    left_color = (255, 220, 60)
    right_color = (60, 165, 255)
    foot_tint_l = (255, 245, 140)
    foot_tint_r = (120, 200, 255)

    segments: list[tuple[str, str, tuple[int, int, int], int]] = [
        ("LeftShoulderPivot", "LeftShoulder", left_color, 4),
        ("LeftShoulder", "LeftElbow", left_color, 6),
        ("LeftElbow", "LeftWrist", left_color, 5),
        ("LeftWrist", "LeftHand", foot_tint_l, 4),
        ("RightShoulderPivot", "RightShoulder", right_color, 4),
        ("RightShoulder", "RightElbow", right_color, 6),
        ("RightElbow", "RightWrist", right_color, 5),
        ("RightWrist", "RightHand", foot_tint_r, 4),
        ("LeftHip", "LeftKnee", left_color, 7),
        ("LeftKnee", "LeftAnkle", left_color, 6),
        ("LeftAnkle", "LeftFoot", foot_tint_l, 5),
        ("RightHip", "RightKnee", right_color, 7),
        ("RightKnee", "RightAnkle", right_color, 6),
        ("RightAnkle", "RightFoot", foot_tint_r, 5),
    ]
    for a, b, col, thick in segments:
        cv2.line(tile, pts2d[a], pts2d[b], col, thick, cv2.LINE_AA)

    for j_name in (
        "Root",
        "Waist",
        "LeftShoulder",
        "LeftElbow",
        "LeftWrist",
        "RightShoulder",
        "RightElbow",
        "RightWrist",
        "LeftHip",
        "LeftKnee",
        "LeftAnkle",
        "RightHip",
        "RightKnee",
        "RightAnkle",
    ):
        cv2.circle(tile, pts2d[j_name], 4, (245, 248, 255), -1, cv2.LINE_AA)

    # Bottom status label
    cv2.rectangle(tile, (0, tile_h - 26), (tile_w, tile_h), (14, 16, 22), -1)
    err_col = (80, 235, 130) if frame_err_deg <= 18.0 else (60, 200, 255)
    cv2.putText(
        tile,
        f"R15 FK | err={frame_err_deg:.1f} deg",
        (8, tile_h - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        err_col,
        1,
        cv2.LINE_AA,
    )
    return tile


def render_verification_sheet(
    video_path: Path,
    pose_seq: PoseSequence,
    anim: RetargetedAnimation,
    report: FidelityReport,
    output_path: Path,
    *,
    emote_name: str = "Emote",
    count: int = 6,
    loop_blend_sec: float = 0.6,
) -> Path:
    """Render a side-by-side 2xK contact sheet comparing video frames vs solved R15 FK poses."""
    import cv2

    key_indices = select_verification_keyframes(
        pose_seq, anim, count=count, loop_blend_sec=loop_blend_sec
    )
    needed = set(key_indices)
    sampled_frames: dict[int, np.ndarray] = {}

    cap = cv2.VideoCapture(str(video_path))
    if cap.isOpened():
        try:
            idx = 0
            max_idx = max(key_indices) if key_indices else 0
            while idx <= max_idx:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx in needed:
                    sampled_frames[idx] = frame
                idx += 1
        finally:
            cap.release()

    fk = compute_r15_fk_positions(anim)
    tile_w, tile_h = 240, 340
    pad = 6
    header_h = 64
    cols = len(key_indices)

    sheet_w = cols * tile_w + (cols + 1) * pad
    sheet_h = header_h + 2 * tile_h + 3 * pad
    sheet = np.full((sheet_h, sheet_w, 3), (12, 14, 18), dtype=np.uint8)

    # Header bar
    status_color = (
        (80, 230, 120)
        if report.overall_status == "PASS"
        else ((60, 210, 255) if report.overall_status == "WARN" else (70, 80, 245))
    )
    cv2.putText(
        sheet,
        f"{emote_name} | Video-vs-R15 Verification: {report.overall_status}",
        (14, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        status_color,
        2,
        cv2.LINE_AA,
    )
    sway_str = f" | Sway r={report.hip_sway_corr:.2f}" if report.hip_sway_corr is not None else ""
    subline = (
        f"Upper err={report.upper_body_err_deg:.1f} deg | Lower err={report.lower_body_err_deg:.1f}"
        f" deg{sway_str} | ROM Arms {report.arm_peak_deg:.0f}d / Torso {report.torso_peak_deg:.0f}d"
        f" / Legs {report.leg_peak_deg:.0f}d | Cyan=Left, Orange=Right"
    )
    cv2.putText(
        sheet,
        subline,
        (14, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (210, 218, 232),
        1,
        cv2.LINE_AA,
    )

    fallback_frame = np.full((tile_h, tile_w, 3), (30, 32, 40), dtype=np.uint8)
    for col, f_idx in enumerate(key_indices):
        x = pad + col * (tile_w + pad)
        y_top = header_h + pad
        y_bot = header_h + tile_h + 2 * pad

        raw_frame = sampled_frames.get(f_idx, fallback_frame)
        t_sec = float(anim.timestamps[f_idx]) if f_idx < len(anim.timestamps) else 0.0
        err_val = (
            float(report.per_frame_err_deg[f_idx])
            if f_idx < len(report.per_frame_err_deg)
            else 0.0
        )

        top_tile = _render_video_tile(raw_frame, pose_seq, f_idx, tile_w, tile_h, t_sec)
        bot_tile = _render_r15_tile(fk, f_idx, tile_w, tile_h, err_val)

        sheet[y_top : y_top + tile_h, x : x + tile_w] = top_tile
        sheet[y_bot : y_bot + tile_h, x : x + tile_w] = bot_tile

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), sheet)
    return output_path
