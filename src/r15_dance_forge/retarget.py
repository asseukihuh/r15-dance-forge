"""R15 joint solver with parallel-transport continuity, SavGol smoothing, and loop blending."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

from r15_dance_forge.pose import (
    LEFT_ANKLE,
    LEFT_EAR,
    LEFT_ELBOW,
    LEFT_HEEL,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_ANKLE,
    RIGHT_EAR,
    RIGHT_ELBOW,
    RIGHT_HEEL,
    RIGHT_HIP,
    RIGHT_KNEE,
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
    "RightUpperArm",
    "RightLowerArm",
    "LeftUpperLeg",
    "LeftLowerLeg",
    "RightUpperLeg",
    "RightLowerLeg",
)

METERS_TO_STUDS: float = 3.4
MAX_HIP_BOUNCE_STUDS: float = 1.2

_UNIT_X = np.array([1.0, 0.0, 0.0], dtype=np.float64)
_UNIT_Y = np.array([0.0, 1.0, 0.0], dtype=np.float64)
_UNIT_Z = np.array([0.0, 0.0, 1.0], dtype=np.float64)


@dataclass
class RetargetedAnimation:
    """Solved R15 local joint quaternions (qx, qy, qz, qw) and grounded hip bounce."""

    fps: float
    timestamps: np.ndarray  # (N,) float64 seconds
    local_quats: dict[str, np.ndarray]  # joint -> (N, 4) float64 scalar-last unit quaternions
    hip_bounce_y: np.ndarray  # (N,) float64 studs on LowerTorso Y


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
    ref_z_dirs: np.ndarray,
    hinge_normals: np.ndarray | None = None,
    hinge_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Solve world rotation matrices (N, 3, 3) for a limb with -Y rest direction.

    Uses parallel-transport Z-axis continuity across frames so straight-limb
    singularities never trigger 180-degree twist flips.
    """
    n_frames = len(bone_dirs)
    mats = np.empty((n_frames, 3, 3), dtype=np.float64)

    prev_y = _UNIT_Y.copy()
    prev_z = _UNIT_Z.copy()

    for t in range(n_frames):
        y_col = _safe_normalize(-bone_dirs[t], _UNIT_Y)
        ref_z = _safe_normalize(ref_z_dirs[t], _UNIT_Z)
        ref_z_proj = ref_z - float(np.dot(ref_z, y_col)) * y_col
        ref_z_proj_norm = float(np.linalg.norm(ref_z_proj))

        if t == 0:
            if ref_z_proj_norm > 1e-4:
                z_cand = ref_z_proj / ref_z_proj_norm
            else:
                alt = _UNIT_Z if abs(float(np.dot(_UNIT_Z, y_col))) < 0.9 else _UNIT_X
                z_cand = _safe_normalize(alt - float(np.dot(alt, y_col)) * y_col, _UNIT_Z)
        else:
            z_transport = _transport_vector_shortest_arc(prev_y, y_col, prev_z)
            z_transport = z_transport - float(np.dot(z_transport, y_col)) * y_col
            z_cand = _safe_normalize(z_transport, prev_z)

            # Soft hemisphere-aligned hinge stabilization when the limb is clearly bent
            if hinge_normals is not None and hinge_weights is not None:
                w = float(np.clip(hinge_weights[t], 0.0, 0.25))
                if w > 1e-4:
                    h_proj = hinge_normals[t] - float(np.dot(hinge_normals[t], y_col)) * y_col
                    h_norm = float(np.linalg.norm(h_proj))
                    if h_norm > 1e-4:
                        h_unit = h_proj / h_norm
                        if float(np.dot(h_unit, z_cand)) < 0.0:
                            h_unit = -h_unit
                        z_cand = _safe_normalize((1.0 - w) * z_cand + w * h_unit, z_cand)

            # Gentle drift tether toward parent +Z without ever inverting hemisphere
            if ref_z_proj_norm > 0.2:
                ref_unit = ref_z_proj / ref_z_proj_norm
                if float(np.dot(ref_unit, z_cand)) < 0.0:
                    ref_unit = -ref_unit
                z_cand = _safe_normalize(0.95 * z_cand + 0.05 * ref_unit, z_cand)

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


def smooth_quaternions(quats: np.ndarray, window: int, polyorder: int = 2) -> np.ndarray:
    """Apply Savitzky-Golay smoothing to continuous quaternion trajectories."""
    cont = _enforce_quat_continuity(quats)
    n_frames = len(cont)
    if window <= 1 or n_frames < 3:
        return cont

    eff_win = min(int(window), n_frames)
    if eff_win % 2 == 0:
        eff_win -= 1
    if eff_win <= polyorder:
        return cont

    smoothed = savgol_filter(
        cont,
        window_length=eff_win,
        polyorder=polyorder,
        axis=0,
        mode="interp",
    )
    return _enforce_quat_continuity(smoothed)


def _smooth_scalar_series(values: np.ndarray, window: int, polyorder: int = 2) -> np.ndarray:
    """Apply Savitzky-Golay smoothing to a 1D scalar series."""
    arr = np.asarray(values, dtype=np.float64).copy()
    n_frames = len(arr)
    if window <= 1 or n_frames < 3:
        return arr

    eff_win = min(int(window), n_frames)
    if eff_win % 2 == 0:
        eff_win -= 1
    if eff_win <= polyorder:
        return arr

    return savgol_filter(arr, window_length=eff_win, polyorder=polyorder, mode="interp")


def slerp_quat(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation between two scalar-last unit quaternions."""
    a = np.asarray(q0, dtype=np.float64)
    b = np.asarray(q1, dtype=np.float64)
    a = a / max(float(np.linalg.norm(a)), 1e-8)
    b = b / max(float(np.linalg.norm(b)), 1e-8)

    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot

    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        res = (1.0 - t) * a + t * b
        return res / max(float(np.linalg.norm(res)), 1e-8)

    theta = float(np.arccos(dot))
    sin_theta = float(np.sin(theta))
    w0 = float(np.sin((1.0 - t) * theta)) / sin_theta
    w1 = float(np.sin(t * theta)) / sin_theta
    res = w0 * a + w1 * b
    return res / max(float(np.linalg.norm(res)), 1e-8)


def blend_loop_quaternions(quats: np.ndarray, blend_frames: int) -> np.ndarray:
    """Cross-fade tail frames smoothly into frame 0 using cubic smoothstep SLERP."""
    out = _enforce_quat_continuity(quats)
    n_frames = len(out)
    if blend_frames <= 0 or n_frames < 2:
        return out

    k_count = min(int(blend_frames), max(1, n_frames // 2))
    target = out[0].copy()

    for k in range(k_count):
        idx = n_frames - k_count + k
        u = float(k + 1) / float(k_count)
        alpha = u * u * (3.0 - 2.0 * u)
        out[idx] = slerp_quat(out[idx], target, alpha)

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


def _compute_hinge_cues(
    upper_dirs: np.ndarray,
    lower_dirs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract limb bend plane normals and confidence weights for elbow/knee stabilization."""
    n_frames = len(upper_dirs)
    normals = np.zeros((n_frames, 3), dtype=np.float64)
    weights = np.zeros((n_frames,), dtype=np.float64)

    for t in range(n_frames):
        u = _safe_normalize(upper_dirs[t], -_UNIT_Y)
        v = _safe_normalize(lower_dirs[t], -_UNIT_Y)
        cross_uv = np.cross(u, v)
        sin_bend = float(np.linalg.norm(cross_uv))
        if sin_bend > 0.25:
            # Plane normal is cross(u, v); in-plane bend direction is cross(u, plane_normal)
            plane_normal = cross_uv / sin_bend
            in_plane_z = np.cross(u, plane_normal)
            normals[t] = _safe_normalize(in_plane_z, _UNIT_Z)
            weights[t] = min(0.18, (sin_bend - 0.25) * 0.25)
    return normals, weights


def retarget_pose_to_r15(
    pose_seq: PoseSequence,
    *,
    smooth_window: int = 7,
    loop_blend_sec: float = 0.6,
) -> RetargetedAnimation:
    """Convert a 3D Roblox-coordinate PoseSequence into smoothed, looping R15 joint curves."""
    pts = pose_seq.world_landmarks_rbx
    n_frames = len(pts)
    if n_frames < 2:
        raise ValueError(f"PoseSequence must contain at least 2 frames, got {n_frames}")

    fps = float(pose_seq.fps)
    timestamps = np.arange(n_frames, dtype=np.float64) / fps

    l_hip = pts[:, LEFT_HIP]
    r_hip = pts[:, RIGHT_HIP]
    l_sh = pts[:, LEFT_SHOULDER]
    r_sh = pts[:, RIGHT_SHOULDER]
    l_el = pts[:, LEFT_ELBOW]
    r_el = pts[:, RIGHT_ELBOW]
    l_wr = pts[:, LEFT_WRIST]
    r_wr = pts[:, RIGHT_WRIST]
    l_kn = pts[:, LEFT_KNEE]
    r_kn = pts[:, RIGHT_KNEE]
    l_an = pts[:, LEFT_ANKLE]
    r_an = pts[:, RIGHT_ANKLE]
    l_he = pts[:, LEFT_HEEL]
    r_he = pts[:, RIGHT_HEEL]
    l_ear = pts[:, LEFT_EAR]
    r_ear = pts[:, RIGHT_EAR]
    nose = pts[:, NOSE]

    mid_hip = 0.5 * (l_hip + r_hip)
    mid_sh = 0.5 * (l_sh + r_sh)
    mid_ear = 0.5 * (l_ear + r_ear)
    spine = mid_sh - mid_hip

    # 1. Solve world rotation matrices for torso and head
    r_lower_torso = np.empty((n_frames, 3, 3), dtype=np.float64)
    r_upper_torso = np.empty((n_frames, 3, 3), dtype=np.float64)
    r_head = np.empty((n_frames, 3, 3), dtype=np.float64)

    for t in range(n_frames):
        spine_u = _safe_normalize(spine[t], _UNIT_Y)
        pelvis_up = _safe_normalize(0.65 * spine_u + 0.35 * _UNIT_Y, _UNIT_Y)
        r_lower_torso[t] = _orthonormal_torso_basis(r_hip[t] - l_hip[t], pelvis_up)
        r_upper_torso[t] = _orthonormal_torso_basis(r_sh[t] - l_sh[t], spine_u)

        ear_right = r_ear[t] - l_ear[t]
        head_back = mid_ear[t] - nose[t]
        face_up = np.cross(head_back, ear_right)
        neck_up = mid_ear[t] - mid_sh[t]
        head_up = _safe_normalize(
            0.6 * _safe_normalize(face_up, _UNIT_Y) + 0.4 * _safe_normalize(neck_up, _UNIT_Y),
            _UNIT_Y,
        )
        r_head[t] = _orthonormal_torso_basis(ear_right, head_up)

    # 2. Solve world rotation matrices for all 8 limb segments with parallel-transport Z continuity
    l_ua_dir = l_el - l_sh
    l_la_dir = l_wr - l_el
    r_ua_dir = r_el - r_sh
    r_la_dir = r_wr - r_el
    l_ul_dir = l_kn - l_hip
    l_ll_dir = l_an - l_kn
    r_ul_dir = r_kn - r_hip
    r_ll_dir = r_an - r_kn

    l_arm_hinge_n, l_arm_hinge_w = _compute_hinge_cues(l_ua_dir, l_la_dir)
    r_arm_hinge_n, r_arm_hinge_w = _compute_hinge_cues(r_ua_dir, r_la_dir)
    l_leg_hinge_n, l_leg_hinge_w = _compute_hinge_cues(l_ul_dir, l_ll_dir)
    r_leg_hinge_n, r_leg_hinge_w = _compute_hinge_cues(r_ul_dir, r_ll_dir)

    upper_torso_z = r_upper_torso[:, :, 2]
    lower_torso_z = r_lower_torso[:, :, 2]

    r_l_upper_arm = _solve_limb_chain_world(l_ua_dir, upper_torso_z, l_arm_hinge_n, l_arm_hinge_w)
    r_l_lower_arm = _solve_limb_chain_world(
        l_la_dir, r_l_upper_arm[:, :, 2], l_arm_hinge_n, l_arm_hinge_w
    )
    r_r_upper_arm = _solve_limb_chain_world(r_ua_dir, upper_torso_z, r_arm_hinge_n, r_arm_hinge_w)
    r_r_lower_arm = _solve_limb_chain_world(
        r_la_dir, r_r_upper_arm[:, :, 2], r_arm_hinge_n, r_arm_hinge_w
    )
    r_l_upper_leg = _solve_limb_chain_world(l_ul_dir, lower_torso_z, l_leg_hinge_n, l_leg_hinge_w)
    r_l_lower_leg = _solve_limb_chain_world(
        l_ll_dir, r_l_upper_leg[:, :, 2], l_leg_hinge_n, l_leg_hinge_w
    )
    r_r_upper_leg = _solve_limb_chain_world(r_ul_dir, lower_torso_z, r_leg_hinge_n, r_leg_hinge_w)
    r_r_lower_leg = _solve_limb_chain_world(
        r_ll_dir, r_r_upper_leg[:, :, 2], r_leg_hinge_n, r_leg_hinge_w
    )

    # 3. Compute parent-relative local rotation matrices: R_local = R_parent^T @ R_child
    local_mats: dict[str, np.ndarray] = {
        "LowerTorso": r_lower_torso,
        "UpperTorso": np.einsum("nji,njk->nik", r_lower_torso, r_upper_torso),
        "Head": np.einsum("nji,njk->nik", r_upper_torso, r_head),
        "LeftUpperArm": np.einsum("nji,njk->nik", r_upper_torso, r_l_upper_arm),
        "LeftLowerArm": np.einsum("nji,njk->nik", r_l_upper_arm, r_l_lower_arm),
        "RightUpperArm": np.einsum("nji,njk->nik", r_upper_torso, r_r_upper_arm),
        "RightLowerArm": np.einsum("nji,njk->nik", r_r_upper_arm, r_r_lower_arm),
        "LeftUpperLeg": np.einsum("nji,njk->nik", r_lower_torso, r_l_upper_leg),
        "LeftLowerLeg": np.einsum("nji,njk->nik", r_l_upper_leg, r_l_lower_leg),
        "RightUpperLeg": np.einsum("nji,njk->nik", r_lower_torso, r_r_upper_leg),
        "RightLowerLeg": np.einsum("nji,njk->nik", r_r_upper_leg, r_r_lower_leg),
    }

    blend_frames = max(2, int(round(loop_blend_sec * fps))) if loop_blend_sec > 0.0 else 0

    local_quats: dict[str, np.ndarray] = {}
    for joint_name in R15_JOINT_NAMES:
        raw_q = _matrices_to_continuous_quats(local_mats[joint_name])
        smoothed_q = smooth_quaternions(raw_q, window=smooth_window)
        looped_q = blend_loop_quaternions(smoothed_q, blend_frames=blend_frames)
        local_quats[joint_name] = looped_q

    # 4. Grounded vertical hip bounce clamped safely to prevent floating feet or root drift
    lowest_foot_y = np.minimum.reduce([l_an[:, 1], r_an[:, 1], l_he[:, 1], r_he[:, 1]])
    hip_height_m = mid_hip[:, 1] - lowest_foot_y
    neutral_hip_m = float(np.median(hip_height_m))
    hip_bounce = (hip_height_m - neutral_hip_m) * METERS_TO_STUDS
    hip_bounce = _smooth_scalar_series(hip_bounce, window=smooth_window)
    hip_bounce = _blend_loop_scalar(hip_bounce, blend_frames=blend_frames)
    hip_bounce = np.clip(hip_bounce, -MAX_HIP_BOUNCE_STUDS, MAX_HIP_BOUNCE_STUDS)

    return RetargetedAnimation(
        fps=fps,
        timestamps=timestamps,
        local_quats=local_quats,
        hip_bounce_y=hip_bounce,
    )
