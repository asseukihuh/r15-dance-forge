"""R15 15-joint solver with polar basis, grounded legs, adaptive sharpness, and loop blending."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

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
    LEFT_WRIST,
    NOSE,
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
    RIGHT_WRIST,
    PoseSequence,
)

R15_JOINT_NAMES: tuple[str, ...] = (
    "LowerTorso",
    "UpperTorso",
    "Head",
    "LeftUpperArm",
    "LeftLowerArm",
    "LeftHand",
    "RightUpperArm",
    "RightLowerArm",
    "RightHand",
    "LeftUpperLeg",
    "LeftLowerLeg",
    "LeftFoot",
    "RightUpperLeg",
    "RightLowerLeg",
    "RightFoot",
)

METERS_TO_STUDS: float = 3.4
MAX_HIP_BOUNCE_STUDS: float = 1.2

_UNIT_X = np.array([1.0, 0.0, 0.0], dtype=np.float64)
_UNIT_Y = np.array([0.0, 1.0, 0.0], dtype=np.float64)
_UNIT_Z = np.array([0.0, 0.0, 1.0], dtype=np.float64)


@dataclass
class RetargetedAnimation:
    """Solved R15 local joint quaternions (qx, qy, qz, qw) and grounded 3D hip motion."""

    fps: float
    timestamps: np.ndarray  # (N,) float64 seconds
    local_quats: dict[str, np.ndarray]  # joint -> (N, 4) float64 scalar-last unit quaternions
    hip_bounce_y: np.ndarray  # (N,) float64 studs on LowerTorso Y
    hip_offset_x: np.ndarray | None = None  # (N,) float64 studs on LowerTorso X
    hip_offset_z: np.ndarray | None = None  # (N,) float64 studs on LowerTorso Z

    def __post_init__(self) -> None:
        if self.hip_offset_x is None:
            self.hip_offset_x = np.zeros_like(self.hip_bounce_y, dtype=np.float64)
        else:
            self.hip_offset_x = np.asarray(self.hip_offset_x, dtype=np.float64)

        if self.hip_offset_z is None:
            self.hip_offset_z = np.zeros_like(self.hip_bounce_y, dtype=np.float64)
        else:
            self.hip_offset_z = np.asarray(self.hip_offset_z, dtype=np.float64)


def _safe_normalize(vec: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8 or not np.isfinite(norm):
        return fallback.copy()
    return vec / norm


def _orthonormal_torso_basis(right_vec: np.ndarray, up_vec: np.ndarray) -> np.ndarray:
    """Build a right-handed 3x3 rotation matrix [X_right | Y_up | Z_back] in Roblox rig space."""
    y_col = _safe_normalize(up_vec, _UNIT_Y)
    z_raw = np.cross(right_vec, y_col)
    z_col = _safe_normalize(z_raw, _UNIT_Z)
    if abs(float(np.dot(z_col, y_col))) > 0.99:
        alt = _UNIT_X if abs(float(np.dot(_UNIT_X, y_col))) < 0.9 else _UNIT_Z
        z_col = _safe_normalize(np.cross(alt, y_col), _UNIT_Z)
    x_col = _safe_normalize(np.cross(y_col, z_col), _UNIT_X)
    z_col = np.cross(x_col, y_col)
    return np.column_stack((x_col, y_col, z_col))


def _orthonormal_polar_basis(
    right_vec: np.ndarray,
    up_vec: np.ndarray,
    *,
    right_weight: float = 0.7,
    up_weight: float = 0.3,
) -> np.ndarray:
    """Closed-form weighted polar basis preserving frontal bar roll (hips/shoulders/head)."""
    x_raw = _safe_normalize(right_vec, _UNIT_X)
    y_raw = _safe_normalize(up_vec, _UNIT_Y)
    z_raw = np.cross(x_raw, y_raw)
    z_norm = float(np.linalg.norm(z_raw))
    if z_norm < 1e-6 or not np.isfinite(z_norm):
        return _orthonormal_torso_basis(right_vec, up_vec)

    z_col = z_raw / z_norm
    x_from_up = _safe_normalize(np.cross(y_raw, z_col), x_raw)
    x_col = _safe_normalize(right_weight * x_raw + up_weight * x_from_up, _UNIT_X)
    y_col = _safe_normalize(np.cross(z_col, x_col), _UNIT_Y)
    z_col = np.cross(x_col, y_col)
    return np.column_stack((x_col, y_col, z_col))


def _transport_vector_shortest_arc(
    prev_axis: np.ndarray,
    curr_axis: np.ndarray,
    vec: np.ndarray,
) -> np.ndarray:
    """Parallel-transport a vector along the shortest arc from prev_axis to curr_axis."""
    cos_theta = float(np.clip(np.dot(prev_axis, curr_axis), -1.0, 1.0))
    if cos_theta > 0.999999:
        return vec.copy()
    if cos_theta < -0.999999:
        # 180-degree reversal: keep vec unchanged when orthogonal to prev_axis
        return vec.copy()

    rot_axis = np.cross(prev_axis, curr_axis)
    sin_theta = float(np.linalg.norm(rot_axis))
    if sin_theta < 1e-8:
        return vec.copy()
    k = rot_axis / sin_theta
    return (
        vec * cos_theta
        + np.cross(k, vec) * sin_theta
        + k * (float(np.dot(k, vec)) * (1.0 - cos_theta))
    )


def _solve_limb_chain_world(
    bone_dirs: np.ndarray,
    parent_mats: np.ndarray,
) -> np.ndarray:
    """Solve world rotation matrices (N, 3, 3) for a limb with -Y rest direction.

    Uses parallel-transport Z-axis continuity coupled with a non-inverting
    parent-swing zero-twist tether that fades out only near the straight-overhead
    pole, preventing both overhead twist flips and 180-degree axial twist locks.
    """
    n_frames = len(bone_dirs)
    mats = np.empty((n_frames, 3, 3), dtype=np.float64)

    prev_y = _UNIT_Y.copy()
    prev_z = _UNIT_Z.copy()

    for t in range(n_frames):
        parent_y = _safe_normalize(parent_mats[t, :, 1], _UNIT_Y)
        parent_z = _safe_normalize(parent_mats[t, :, 2], _UNIT_Z)
        y_col = _safe_normalize(-bone_dirs[t], parent_y)
        cos_parent = float(np.clip(np.dot(parent_y, y_col), -1.0, 1.0))

        if cos_parent > -0.999:
            z_zero = _transport_vector_shortest_arc(parent_y, y_col, parent_z)
            z_zero = _safe_normalize(z_zero - float(np.dot(z_zero, y_col)) * y_col, parent_z)
        else:
            alt = _UNIT_Z if abs(float(np.dot(_UNIT_Z, y_col))) < 0.9 else _UNIT_X
            z_zero = _safe_normalize(alt - float(np.dot(alt, y_col)) * y_col, _UNIT_Z)

        if t == 0:
            z_cand = z_zero
        else:
            z_transport = _transport_vector_shortest_arc(prev_y, y_col, prev_z)
            z_cand = _safe_normalize(
                z_transport - float(np.dot(z_transport, y_col)) * y_col,
                prev_z,
            )
            # Non-inverting anatomical zero-twist tether (fades near straight-overhead pole)
            tether_w = 0.35 * float(np.clip((cos_parent + 0.85) / 0.35, 0.0, 1.0))
            if tether_w > 1e-4:
                z_cand = _safe_normalize((1.0 - tether_w) * z_cand + tether_w * z_zero, z_zero)

        z_col = _safe_normalize(z_cand - float(np.dot(z_cand, y_col)) * y_col, _UNIT_Z)
        if abs(float(np.dot(z_col, y_col))) > 0.99:
            alt = _UNIT_Z if abs(float(np.dot(_UNIT_Z, y_col))) < 0.9 else _UNIT_X
            z_col = _safe_normalize(alt - float(np.dot(alt, y_col)) * y_col, _UNIT_Z)

        x_col = _safe_normalize(np.cross(y_col, z_col), _UNIT_X)
        z_col = np.cross(x_col, y_col)

        mats[t] = np.column_stack((x_col, y_col, z_col))
        prev_y = y_col
        prev_z = z_col

    return mats


def _solve_foot_world(
    heel: np.ndarray,
    foot_index: np.ndarray,
    lower_leg_mats: np.ndarray,
    lower_torso_z: np.ndarray,
    foot_vis: np.ndarray,
) -> np.ndarray:
    """Solve world rotation matrices (N, 3, 3) for R15 foot (+Y up, -Z toes forward).

    Blends smoothly between tracked heel-to-toe orientation when visible and a flat
    floor-planted orientation aligned with pelvis yaw when feet are cropped off-screen.
    """
    n_frames = len(heel)
    mats = np.empty((n_frames, 3, 3), dtype=np.float64)

    for t in range(n_frames):
        w_ft = float(np.clip((foot_vis[t] - 0.35) / 0.35, 0.0, 1.0))
        z_tracked = _safe_normalize(heel[t] - foot_index[t], lower_torso_z[t])
        torso_z_floor = np.array([lower_torso_z[t, 0], 0.0, lower_torso_z[t, 2]], dtype=np.float64)
        z_planted = _safe_normalize(torso_z_floor, _UNIT_Z)

        z_back = _safe_normalize(w_ft * z_tracked + (1.0 - w_ft) * z_planted, z_planted)
        shin_up = lower_leg_mats[t, :, 1]
        up_tracked = _safe_normalize(0.5 * shin_up + 0.5 * _UNIT_Y, _UNIT_Y)
        up_hint = _safe_normalize(w_ft * up_tracked + (1.0 - w_ft) * _UNIT_Y, _UNIT_Y)

        x_col = _safe_normalize(np.cross(up_hint, z_back), _UNIT_X)
        y_col = _safe_normalize(np.cross(z_back, x_col), _UNIT_Y)
        z_col = np.cross(x_col, y_col)
        mats[t] = np.column_stack((x_col, y_col, z_col))

    return mats


def _enforce_quat_continuity(quats: np.ndarray) -> np.ndarray:
    """Normalize quaternions and flip signs so consecutive frames stay in one hemisphere."""
    out = np.asarray(quats, dtype=np.float64).copy()
    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    norms = np.where(norms < 1e-8, 1.0, norms)
    out /= norms

    for t in range(1, len(out)):
        if float(np.dot(out[t], out[t - 1])) < 0.0:
            out[t] = -out[t]
    return out


def _matrices_to_continuous_quats(mats: np.ndarray) -> np.ndarray:
    """Convert (N, 3, 3) rotation matrices to continuous unit (qx, qy, qz, qw) quaternions."""
    quats = Rotation.from_matrix(mats).as_quat()
    return _enforce_quat_continuity(quats)


def _scale_and_clamp_local_quats(
    quats: np.ndarray,
    *,
    gain: float | np.ndarray = 1.0,
    max_angle_deg: float = 180.0,
) -> np.ndarray:
    """Scale local quaternion deviation from identity and clamp to max_angle_deg."""
    cont = _enforce_quat_continuity(quats)
    rotvecs = Rotation.from_quat(cont).as_rotvec()
    if np.ndim(gain) == 0:
        scaled = rotvecs * float(gain)
    else:
        scaled = rotvecs * np.asarray(gain, dtype=np.float64)[:, None]

    max_rad = float(np.radians(max_angle_deg))
    angles = np.linalg.norm(scaled, axis=-1, keepdims=True)
    clamp_scale = np.where(angles > max_rad, max_rad / np.maximum(angles, 1e-8), 1.0)
    clamped = scaled * clamp_scale
    return _enforce_quat_continuity(Rotation.from_rotvec(clamped).as_quat())


def _quat_angular_speed_deg_s(quats: np.ndarray, fps: float) -> np.ndarray:
    """Estimate smoothed angular speed (deg/s) on a unit quaternion trajectory."""
    n_frames = len(quats)
    if n_frames < 2:
        return np.zeros((n_frames,), dtype=np.float64)

    dots = np.clip(np.abs(np.sum(quats[:-1] * quats[1:], axis=-1)), 0.0, 1.0)
    step_deg = np.degrees(2.0 * np.arccos(dots)) * float(fps)

    speed = np.empty((n_frames,), dtype=np.float64)
    speed[0] = step_deg[0]
    speed[-1] = step_deg[-1]
    if n_frames > 2:
        speed[1:-1] = 0.5 * (step_deg[:-1] + step_deg[1:])

    if n_frames >= 3:
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
        padded = np.pad(speed, 1, mode="edge")
        speed = np.convolve(padded, kernel, mode="valid")
    return speed


def smooth_quaternions(
    quats: np.ndarray,
    window: int,
    polyorder: int = 2,
    *,
    sharpness: float = 0.0,
    fps: float = 15.0,
) -> np.ndarray:
    """Apply zero-phase Savitzky-Golay smoothing with optional velocity-adaptive sharpness."""
    cont = _enforce_quat_continuity(quats)
    n_frames = len(cont)
    if window <= 1 or n_frames < 3:
        return cont

    eff_win = min(int(window), n_frames)
    if eff_win % 2 == 0:
        eff_win -= 1
    if eff_win <= polyorder:
        return cont

    q_slow = _enforce_quat_continuity(
        savgol_filter(
            cont,
            window_length=eff_win,
            polyorder=polyorder,
            axis=0,
            mode="interp",
        )
    )

    if sharpness <= 1e-3 or eff_win < 7:
        return q_slow

    sharp_win = max(5, (eff_win // 2) | 1)
    if sharp_win >= eff_win or sharp_win > n_frames:
        return q_slow

    sharp_poly = min(3, sharp_win - 1)
    q_fast = _enforce_quat_continuity(
        savgol_filter(
            cont,
            window_length=sharp_win,
            polyorder=sharp_poly,
            axis=0,
            mode="interp",
        )
    )
    # Align q_fast per-frame sign to q_slow before linear quaternion blend
    flip = np.sum(q_fast * q_slow, axis=-1) < 0.0
    q_fast[flip] = -q_fast[flip]

    omega = _quat_angular_speed_deg_s(q_slow, fps=fps)
    blend_cap = float(np.clip(sharpness, 0.0, 1.0))
    alpha = blend_cap * np.clip((omega - 35.0) / 140.0, 0.0, 1.0)
    blended = (1.0 - alpha[:, None]) * q_slow + alpha[:, None] * q_fast
    return _enforce_quat_continuity(blended)


def _smooth_scalar_series(
    values: np.ndarray,
    window: int,
    polyorder: int = 2,
    *,
    sharpness: float = 0.0,
    fps: float = 15.0,
) -> np.ndarray:
    """Apply zero-phase Savitzky-Golay smoothing with optional velocity-adaptive sharpness."""
    arr = np.asarray(values, dtype=np.float64).copy()
    n_frames = len(arr)
    if window <= 1 or n_frames < 3:
        return arr

    eff_win = min(int(window), n_frames)
    if eff_win % 2 == 0:
        eff_win -= 1
    if eff_win <= polyorder:
        return arr

    s_slow = savgol_filter(arr, window_length=eff_win, polyorder=polyorder, mode="interp")
    if sharpness <= 1e-3 or eff_win < 7:
        return s_slow

    sharp_win = max(5, (eff_win // 2) | 1)
    if sharp_win >= eff_win or sharp_win > n_frames:
        return s_slow

    sharp_poly = min(3, sharp_win - 1)
    s_fast = savgol_filter(arr, window_length=sharp_win, polyorder=sharp_poly, mode="interp")

    vel = np.abs(np.gradient(s_slow)) * float(fps)
    blend_cap = float(np.clip(sharpness, 0.0, 1.0))
    alpha = blend_cap * np.clip((vel - 0.25) / 1.0, 0.0, 1.0)
    return (1.0 - alpha) * s_slow + alpha * s_fast


def slerp_quat(
    q0: np.ndarray,
    q1: np.ndarray,
    t: float,
    *,
    shortest_path: bool = True,
) -> np.ndarray:
    """Spherical linear interpolation between two scalar-last unit quaternions."""
    a = np.asarray(q0, dtype=np.float64)
    b = np.asarray(q1, dtype=np.float64)
    a = a / max(float(np.linalg.norm(a)), 1e-8)
    b = b / max(float(np.linalg.norm(b)), 1e-8)

    dot = float(np.dot(a, b))
    if shortest_path and dot < 0.0:
        b = -b
        dot = -dot

    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        res = (1.0 - t) * a + t * b
        return res / max(float(np.linalg.norm(res)), 1e-8)
    if dot < -0.9995:
        basis = np.eye(4, dtype=np.float64)
        idx = int(np.argmin(np.abs(a)))
        ortho = basis[idx] - float(np.dot(basis[idx], a)) * a
        ortho /= max(float(np.linalg.norm(ortho)), 1e-8)
        angle = t * np.pi
        return np.cos(angle) * a + np.sin(angle) * ortho

    theta = float(np.arccos(dot))
    sin_theta = float(np.sin(theta))
    w0 = float(np.sin((1.0 - t) * theta)) / sin_theta
    w1 = float(np.sin(t * theta)) / sin_theta
    res = w0 * a + w1 * b
    return res / max(float(np.linalg.norm(res)), 1e-8)


def blend_loop_quaternions(quats: np.ndarray, blend_frames: int) -> np.ndarray:
    """Cross-fade tail frames smoothly into frame 0 using cubic smoothstep SLERP.

    Fixes target's S^3 hemisphere once across the entire tail window so trajectories
    crossing 180 deg from frame 0 never flip to the opposite arc mid-blend.
    """
    out = _enforce_quat_continuity(quats)
    n_frames = len(out)
    if blend_frames <= 0 or n_frames < 2:
        return out

    k_count = min(int(blend_frames), max(1, n_frames // 2))
    start_idx = n_frames - k_count
    target = out[0].copy()

    tail_ref = np.mean(out[start_idx:], axis=0)
    if float(np.linalg.norm(tail_ref)) < 1e-6:
        tail_ref = out[start_idx]
    if float(np.dot(tail_ref, target)) < 0.0:
        target = -target

    for k in range(k_count):
        idx = start_idx + k
        u = float(k + 1) / float(k_count)
        alpha = u * u * (3.0 - 2.0 * u)
        out[idx] = slerp_quat(out[idx], target, alpha, shortest_path=False)

    return _enforce_quat_continuity(out)


def _blend_loop_scalar(values: np.ndarray, blend_frames: int) -> np.ndarray:
    """Cross-fade a 1D scalar series tail smoothly into frame 0 using smoothstep."""
    out = np.asarray(values, dtype=np.float64).copy()
    n_frames = len(out)
    if blend_frames <= 0 or n_frames < 2:
        return out

    k_count = min(int(blend_frames), max(1, n_frames // 2))
    target = float(out[0])

    for k in range(k_count):
        idx = n_frames - k_count + k
        u = float(k + 1) / float(k_count)
        alpha = u * u * (3.0 - 2.0 * u)
        out[idx] = (1.0 - alpha) * out[idx] + alpha * target

    return out


def _detrend_lateral(series: np.ndarray, fps: float) -> np.ndarray:
    """Center a lateral series around median and attenuate slow multi-second camera drift."""
    centered = np.asarray(series, dtype=np.float64) - float(np.median(series))
    n_frames = len(centered)
    if n_frames > int(3.0 * fps):
        base_win = min(n_frames, int(round(4.0 * fps)))
        if base_win % 2 == 0:
            base_win -= 1
        if base_win >= 5:
            trend = savgol_filter(centered, window_length=base_win, polyorder=1, mode="interp")
            centered = centered - 0.5 * trend
    return centered


def _align_world_to_gravity(raw_pts: np.ndarray, vis: np.ndarray) -> np.ndarray:
    """Remove downward smartphone camera pitch so grounded stance ankles sit under hips."""
    clip_ank_vis = float(np.median(0.5 * (vis[:, LEFT_ANKLE] + vis[:, RIGHT_ANKLE])))
    if clip_ank_vis < 0.50:
        return raw_pts.copy()

    dy_list: list[float] = []
    dz_list: list[float] = []
    n_frames = len(raw_pts)

    for t in range(n_frames):
        mid_hip = 0.5 * (raw_pts[t, LEFT_HIP] + raw_pts[t, RIGHT_HIP])
        l_y = float(raw_pts[t, LEFT_ANKLE, 1])
        r_y = float(raw_pts[t, RIGHT_ANKLE, 1])
        stance_idx = LEFT_ANKLE if l_y <= r_y else RIGHT_ANKLE
        if vis[t, stance_idx] < 0.50:
            continue
        an = raw_pts[t, stance_idx]
        dy = float(mid_hip[1] - an[1])
        if dy > 0.45:
            dy_list.append(dy)
            dz_list.append(float(an[2] - mid_hip[2]))

    if len(dy_list) < 3:
        return raw_pts.copy()

    pitch_rad = float(np.arctan2(float(np.median(dz_list)), float(np.median(dy_list))))
    if abs(pitch_rad) < 0.03:
        return raw_pts.copy()

    pitch_rad = float(np.clip(pitch_rad, -0.35, 0.35))
    cos_p = float(np.cos(pitch_rad))
    sin_p = float(np.sin(pitch_rad))

    mid_hips = 0.5 * (raw_pts[:, LEFT_HIP] + raw_pts[:, RIGHT_HIP])
    rel = raw_pts - mid_hips[:, None, :]
    out_rel = rel.copy()
    out_rel[..., 1] = rel[..., 1] * cos_p - rel[..., 2] * sin_p
    out_rel[..., 2] = rel[..., 1] * sin_p + rel[..., 2] * cos_p
    return mid_hips[:, None, :] + out_rel


def _recover_grounded_legs(
    l_hip: np.ndarray,
    r_hip: np.ndarray,
    l_kn: np.ndarray,
    r_kn: np.ndarray,
    l_an: np.ndarray,
    r_an: np.ndarray,
    vis: np.ndarray,
    hip_x_m: np.ndarray,
    hip_y_m: np.ndarray,
    hip_z_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Blend low-visibility off-screen ankles/knees toward grounded floor-planted leg kinematics."""
    n_frames = len(l_hip)
    eff_l_kn = l_kn.copy()
    eff_r_kn = r_kn.copy()
    eff_l_an = l_an.copy()
    eff_r_an = r_an.copy()

    med_l_thigh = float(np.median(np.linalg.norm(l_kn - l_hip, axis=-1)))
    med_r_thigh = float(np.median(np.linalg.norm(r_kn - r_hip, axis=-1)))
    med_l_shin = float(np.median(np.linalg.norm(l_an - l_kn, axis=-1)))
    med_r_shin = float(np.median(np.linalg.norm(r_an - r_kn, axis=-1)))

    l_thigh = float(np.clip(0.5 * (med_l_thigh + med_r_thigh), 0.32, 0.52))
    l_shin = float(np.clip(0.5 * (med_l_shin + med_r_shin), 0.32, 0.52))
    hip_hw = max(0.09, 0.5 * float(np.median(np.linalg.norm(r_hip - l_hip, axis=-1))))
    leg_h = 0.990 * (l_thigh + l_shin)
    half_leg = 0.5 * (l_thigh + l_shin)

    clip_ank_vis = float(np.median(0.5 * (vis[:, LEFT_ANKLE] + vis[:, RIGHT_ANKLE])))
    if clip_ank_vis >= 0.55:
        vis_floor, vis_span = 0.12, 0.18
    else:
        vis_floor, vis_span = 0.35, 0.35

    sides = (
        (-1.0, l_hip, l_kn, l_an, LEFT_ANKLE, eff_l_kn, eff_l_an),
        (1.0, r_hip, r_kn, r_an, RIGHT_ANKLE, eff_r_kn, eff_r_an),
    )

    for side_sign, hip_arr, kn_arr, an_arr, an_idx, out_kn, out_an in sides:
        for t in range(n_frames):
            w_an = float(np.clip((vis[t, an_idx] - vis_floor) / vis_span, 0.0, 1.0))
            if w_an >= 1.0:
                continue

            unload = float(np.clip(-side_sign * hip_x_m[t] / 0.10, 0.0, 1.0))
            planted_an = np.array(
                [
                    side_sign * hip_hw - hip_x_m[t],
                    -leg_h - hip_y_m[t] + 0.022 * unload,
                    -hip_z_m[t],
                ],
                dtype=np.float64,
            )
            eff_an = w_an * an_arr[t] + (1.0 - w_an) * planted_an
            out_an[t] = eff_an

            ha = eff_an - hip_arr[t]
            dist = float(np.linalg.norm(ha))
            d = float(np.clip(dist, 0.78 * (l_thigh + l_shin), 0.997 * (l_thigh + l_shin)))
            mid = 0.5 * (hip_arr[t] + eff_an)
            sag = float(np.sqrt(max(0.0, half_leg * half_leg - (0.5 * d) ** 2)))
            sag = float(np.clip(sag, 0.015, 0.18))

            grounded_kn = np.array(
                [
                    0.50 * kn_arr[t, 0] + 0.50 * mid[0],
                    mid[1],
                    mid[2] - sag,
                ],
                dtype=np.float64,
            )
            out_kn[t] = w_an * kn_arr[t] + (1.0 - w_an) * grounded_kn

    return eff_l_kn, eff_r_kn, eff_l_an, eff_r_an


def retarget_pose_to_r15(
    pose_seq: PoseSequence,
    *,
    smooth_window: int = 7,
    loop_blend_sec: float = 0.6,
    sharpness: float = 0.65,
) -> RetargetedAnimation:
    """Convert a 3D Roblox-coordinate PoseSequence into smoothed, looping 15-joint R15 curves."""
    n_frames = len(pose_seq.world_landmarks_rbx)
    if n_frames < 2:
        raise ValueError(f"PoseSequence must contain at least 2 frames, got {n_frames}")

    fps = float(pose_seq.fps)
    timestamps = np.arange(n_frames, dtype=np.float64) / fps
    vis = np.asarray(pose_seq.visibility, dtype=np.float64)
    raw_pts = _align_world_to_gravity(pose_seq.world_landmarks_rbx, vis)
    pts = raw_pts.copy()

    # 0. Optional 2D-assisted metric frontal fusion & 3D root translation estimation
    img = pose_seq.image_landmarks_rbx
    has_img = img is not None and img.shape == raw_pts.shape
    hip_x_m = np.zeros((n_frames,), dtype=np.float64)
    hip_y_2d_m = np.zeros((n_frames,), dtype=np.float64)

    if has_img and img is not None:
        mid_hip_w = 0.5 * (raw_pts[:, LEFT_HIP] + raw_pts[:, RIGHT_HIP])
        mid_sh_w = 0.5 * (raw_pts[:, LEFT_SHOULDER] + raw_pts[:, RIGHT_SHOULDER])
        mid_hip_img_xy = 0.5 * (img[:, LEFT_HIP, :2] + img[:, RIGHT_HIP, :2])
        mid_sh_img_xy = 0.5 * (img[:, LEFT_SHOULDER, :2] + img[:, RIGHT_SHOULDER, :2])

        med_spine_m = float(np.median(np.linalg.norm(mid_sh_w - mid_hip_w, axis=-1)))
        med_spine_px = float(np.median(np.linalg.norm(mid_sh_img_xy - mid_hip_img_xy, axis=-1)))
        px_to_m = (med_spine_m / med_spine_px) if med_spine_px > 1e-3 else 0.0

        if px_to_m > 0.0:
            img_rel_xy_m = (img[:, :, :2] - mid_hip_img_xy[:, None, :]) * px_to_m
            w_2d = 0.70 * np.clip((vis - 0.45) / 0.45, 0.0, 1.0)
            pts[:, :, :2] = (1.0 - w_2d[..., None]) * raw_pts[:, :, :2] + w_2d[..., None] * (
                img_rel_xy_m
            )

            raw_hip_x_m = mid_hip_img_xy[:, 0] * px_to_m
            rel_iso_x_m = (mid_hip_img_xy[:, 0] - mid_sh_img_xy[:, 0]) * px_to_m
            hip_x_m = 1.15 * _detrend_lateral(raw_hip_x_m, fps) + 0.50 * _detrend_lateral(
                rel_iso_x_m, fps
            )
            hip_y_2d_m = _detrend_lateral(mid_hip_img_xy[:, 1] * px_to_m, fps)

    l_hip = pts[:, LEFT_HIP]
    r_hip = pts[:, RIGHT_HIP]
    l_sh = pts[:, LEFT_SHOULDER]
    r_sh = pts[:, RIGHT_SHOULDER]
    l_el = pts[:, LEFT_ELBOW]
    r_el = pts[:, RIGHT_ELBOW]
    l_wr = pts[:, LEFT_WRIST]
    r_wr = pts[:, RIGHT_WRIST]
    l_idx = pts[:, LEFT_INDEX]
    r_idx = pts[:, RIGHT_INDEX]
    l_pky = pts[:, LEFT_PINKY]
    r_pky = pts[:, RIGHT_PINKY]
    l_kn = pts[:, LEFT_KNEE]
    r_kn = pts[:, RIGHT_KNEE]
    l_an = pts[:, LEFT_ANKLE]
    r_an = pts[:, RIGHT_ANKLE]
    l_he = pts[:, LEFT_HEEL]
    r_he = pts[:, RIGHT_HEEL]
    l_fi = pts[:, LEFT_FOOT_INDEX]
    r_fi = pts[:, RIGHT_FOOT_INDEX]
    l_ear = pts[:, LEFT_EAR]
    r_ear = pts[:, RIGHT_EAR]
    nose = pts[:, NOSE]

    mid_hip = 0.5 * (l_hip + r_hip)
    mid_sh = 0.5 * (l_sh + r_sh)
    mid_ear = 0.5 * (l_ear + r_ear)
    spine = mid_sh - mid_hip

    # Grounded vertical bounce & subtle fore-aft hip groove (in meters)
    lowest_foot_y = np.minimum.reduce([l_an[:, 1], r_an[:, 1], l_he[:, 1], r_he[:, 1]])
    hip_height_3d_m = mid_hip[:, 1] - lowest_foot_y
    hip_y_3d_m = hip_height_3d_m - float(np.median(hip_height_3d_m))

    if has_img:
        mean_ankle_vis = float(np.mean(0.5 * (vis[:, LEFT_ANKLE] + vis[:, RIGHT_ANKLE])))
        w_foot = float(np.clip((mean_ankle_vis - 0.35) / 0.35, 0.0, 1.0))
        w_3d = 0.55 * w_foot
        hip_y_m = w_3d * hip_y_3d_m + (1.0 - w_3d) * hip_y_2d_m
    else:
        hip_y_m = hip_y_3d_m

    hip_z_m = -0.18 * (spine[:, 2] - float(np.median(spine[:, 2])))

    # Grounded leg recovery for cropped/low-visibility ankles
    eff_l_kn, eff_r_kn, eff_l_an, eff_r_an = _recover_grounded_legs(
        l_hip, r_hip, l_kn, r_kn, l_an, r_an, vis, hip_x_m, hip_y_m, hip_z_m
    )

    # 1. Solve world rotation matrices for pelvis, ribcage, and head via weighted polar basis
    r_lower_torso = np.empty((n_frames, 3, 3), dtype=np.float64)
    r_upper_torso = np.empty((n_frames, 3, 3), dtype=np.float64)
    r_head = np.empty((n_frames, 3, 3), dtype=np.float64)

    for t in range(n_frames):
        spine_u = _safe_normalize(spine[t], _UNIT_Y)
        pelvis_up = _safe_normalize(0.30 * spine_u + 0.70 * _UNIT_Y, _UNIT_Y)
        r_lower_torso[t] = _orthonormal_polar_basis(
            r_hip[t] - l_hip[t],
            pelvis_up,
            right_weight=0.85,
            up_weight=0.15,
        )
        r_upper_torso[t] = _orthonormal_polar_basis(
            r_sh[t] - l_sh[t],
            spine_u,
            right_weight=0.65,
            up_weight=0.35,
        )

        ear_right = r_ear[t] - l_ear[t]
        head_back = mid_ear[t] - nose[t]
        face_up = np.cross(head_back, ear_right)
        neck_up = mid_ear[t] - mid_sh[t]
        head_up = _safe_normalize(
            0.6 * _safe_normalize(face_up, _UNIT_Y) + 0.4 * _safe_normalize(neck_up, _UNIT_Y),
            _UNIT_Y,
        )
        r_head[t] = _orthonormal_polar_basis(
            ear_right,
            head_up,
            right_weight=0.65,
            up_weight=0.35,
        )

    # 2. Solve world rotation matrices for limbs, hands, and feet
    l_ua_dir = l_el - l_sh
    l_la_dir = l_wr - l_el
    r_ua_dir = r_el - r_sh
    r_la_dir = r_wr - r_el
    l_ul_dir = eff_l_kn - l_hip
    l_ll_dir = eff_l_an - eff_l_kn
    r_ul_dir = eff_r_kn - r_hip
    r_ll_dir = eff_r_an - eff_r_kn

    # Hand directions fall back to forearm direction when finger span is degenerate
    l_hand_raw = 0.5 * (l_idx + l_pky) - l_wr
    l_hand_norm = np.linalg.norm(l_hand_raw, axis=-1, keepdims=True)
    l_hand_dir = np.where((l_hand_norm >= 0.02) & (l_hand_norm <= 0.30), l_hand_raw, l_la_dir)

    r_hand_raw = 0.5 * (r_idx + r_pky) - r_wr
    r_hand_norm = np.linalg.norm(r_hand_raw, axis=-1, keepdims=True)
    r_hand_dir = np.where((r_hand_norm >= 0.02) & (r_hand_norm <= 0.30), r_hand_raw, r_la_dir)

    lower_torso_z = r_lower_torso[:, :, 2]

    r_l_upper_arm = _solve_limb_chain_world(l_ua_dir, r_upper_torso)
    r_l_lower_arm = _solve_limb_chain_world(l_la_dir, r_l_upper_arm)
    r_l_hand = _solve_limb_chain_world(l_hand_dir, r_l_lower_arm)

    r_r_upper_arm = _solve_limb_chain_world(r_ua_dir, r_upper_torso)
    r_r_lower_arm = _solve_limb_chain_world(r_la_dir, r_r_upper_arm)
    r_r_hand = _solve_limb_chain_world(r_hand_dir, r_r_lower_arm)

    r_l_upper_leg = _solve_limb_chain_world(l_ul_dir, r_lower_torso)
    r_l_lower_leg = _solve_limb_chain_world(l_ll_dir, r_l_upper_leg)
    l_foot_vis = np.minimum.reduce([vis[:, LEFT_ANKLE], vis[:, LEFT_HEEL], vis[:, LEFT_FOOT_INDEX]])
    r_l_foot = _solve_foot_world(l_he, l_fi, r_l_lower_leg, lower_torso_z, l_foot_vis)

    r_r_upper_leg = _solve_limb_chain_world(r_ul_dir, r_lower_torso)
    r_r_lower_leg = _solve_limb_chain_world(r_ll_dir, r_r_upper_leg)
    r_foot_vis = np.minimum.reduce(
        [vis[:, RIGHT_ANKLE], vis[:, RIGHT_HEEL], vis[:, RIGHT_FOOT_INDEX]]
    )
    r_r_foot = _solve_foot_world(r_he, r_fi, r_r_lower_leg, lower_torso_z, r_foot_vis)

    # 3. Compute parent-relative local rotation matrices: R_local = R_parent^T @ R_child
    local_mats: dict[str, np.ndarray] = {
        "LowerTorso": r_lower_torso,
        "UpperTorso": np.einsum("nji,njk->nik", r_lower_torso, r_upper_torso),
        "Head": np.einsum("nji,njk->nik", r_upper_torso, r_head),
        "LeftUpperArm": np.einsum("nji,njk->nik", r_upper_torso, r_l_upper_arm),
        "LeftLowerArm": np.einsum("nji,njk->nik", r_l_upper_arm, r_l_lower_arm),
        "LeftHand": np.einsum("nji,njk->nik", r_l_lower_arm, r_l_hand),
        "RightUpperArm": np.einsum("nji,njk->nik", r_upper_torso, r_r_upper_arm),
        "RightLowerArm": np.einsum("nji,njk->nik", r_r_upper_arm, r_r_lower_arm),
        "RightHand": np.einsum("nji,njk->nik", r_r_lower_arm, r_r_hand),
        "LeftUpperLeg": np.einsum("nji,njk->nik", r_lower_torso, r_l_upper_leg),
        "LeftLowerLeg": np.einsum("nji,njk->nik", r_l_upper_leg, r_l_lower_leg),
        "LeftFoot": np.einsum("nji,njk->nik", r_l_lower_leg, r_l_foot),
        "RightUpperLeg": np.einsum("nji,njk->nik", r_lower_torso, r_r_upper_leg),
        "RightLowerLeg": np.einsum("nji,njk->nik", r_r_upper_leg, r_r_lower_leg),
        "RightFoot": np.einsum("nji,njk->nik", r_r_lower_leg, r_r_foot),
    }

    blend_frames = max(2, int(round(loop_blend_sec * fps))) if loop_blend_sec > 0.0 else 0
    l_hand_vis = np.minimum(vis[:, LEFT_INDEX], vis[:, LEFT_PINKY])
    r_hand_vis = np.minimum(vis[:, RIGHT_INDEX], vis[:, RIGHT_PINKY])
    l_hand_gate = np.clip((l_hand_vis - 0.35) / 0.35, 0.0, 1.0)
    r_hand_gate = np.clip((r_hand_vis - 0.35) / 0.35, 0.0, 1.0)
    torso_gain = 1.0 + 0.25 * float(np.clip(sharpness, 0.0, 1.5)) if has_img else 1.0

    local_quats: dict[str, np.ndarray] = {}
    for joint_name in R15_JOINT_NAMES:
        raw_q = _matrices_to_continuous_quats(local_mats[joint_name])
        if joint_name == "LeftHand":
            raw_q = _scale_and_clamp_local_quats(raw_q, gain=l_hand_gate, max_angle_deg=55.0)
        elif joint_name == "RightHand":
            raw_q = _scale_and_clamp_local_quats(raw_q, gain=r_hand_gate, max_angle_deg=55.0)
        elif joint_name in ("LowerTorso", "UpperTorso", "Head") and torso_gain > 1.001:
            raw_q = _scale_and_clamp_local_quats(raw_q, gain=torso_gain, max_angle_deg=55.0)

        smoothed_q = smooth_quaternions(
            raw_q,
            window=smooth_window,
            sharpness=sharpness,
            fps=fps,
        )
        looped_q = blend_loop_quaternions(smoothed_q, blend_frames=blend_frames)
        local_quats[joint_name] = looped_q

    # 4. Smooth, loop-blend, and safely clamp 3D root offset (studs)
    hip_x = _smooth_scalar_series(
        hip_x_m * METERS_TO_STUDS, window=smooth_window, sharpness=sharpness, fps=fps
    )
    hip_y = _smooth_scalar_series(
        hip_y_m * METERS_TO_STUDS, window=smooth_window, sharpness=sharpness, fps=fps
    )
    hip_z = _smooth_scalar_series(
        hip_z_m * METERS_TO_STUDS, window=smooth_window, sharpness=sharpness, fps=fps
    )

    hip_x = _blend_loop_scalar(hip_x, blend_frames=blend_frames)
    hip_y = _blend_loop_scalar(hip_y, blend_frames=blend_frames)
    hip_z = _blend_loop_scalar(hip_z, blend_frames=blend_frames)

    root_mag = np.sqrt(hip_x * hip_x + hip_y * hip_y + hip_z * hip_z)
    clamp_scale = np.where(
        root_mag > MAX_HIP_BOUNCE_STUDS,
        MAX_HIP_BOUNCE_STUDS / np.maximum(root_mag, 1e-8),
        1.0,
    )
    hip_x *= clamp_scale
    hip_y *= clamp_scale
    hip_z *= clamp_scale

    return RetargetedAnimation(
        fps=fps,
        timestamps=timestamps,
        local_quats=local_quats,
        hip_bounce_y=hip_y,
        hip_offset_x=hip_x,
        hip_offset_z=hip_z,
    )
