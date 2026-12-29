"""Local 3D pose extraction powered by MediaPipe PoseLandmarker and Hugging Face."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download, try_to_load_from_cache

MODEL_REGISTRY: dict[str, tuple[str, str]] = {
    "heavy": ("litert-community/MediaPipe-PoseLandmarker-Heavy", "pose_landmarker_heavy.task"),
    "full": ("litert-community/MediaPipe-PoseLandmarker-Full", "pose_landmarker_full.task"),
}

NUM_MEDIAPIPE_LANDMARKS = 33

# MediaPipe 33-landmark indices used across retargeting and debug visualization
NOSE = 0
LEFT_EAR = 7
RIGHT_EAR = 8
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_PINKY = 17
RIGHT_PINKY = 18
LEFT_INDEX = 19
RIGHT_INDEX = 20
LEFT_THUMB = 21
RIGHT_THUMB = 22
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28
LEFT_HEEL = 29
RIGHT_HEEL = 30
LEFT_FOOT_INDEX = 31
RIGHT_FOOT_INDEX = 32

CORE_LANDMARK_INDICES: tuple[int, ...] = (
    LEFT_SHOULDER,
    RIGHT_SHOULDER,
    LEFT_ELBOW,
    RIGHT_ELBOW,
    LEFT_WRIST,
    RIGHT_WRIST,
    LEFT_HIP,
    RIGHT_HIP,
    LEFT_KNEE,
    RIGHT_KNEE,
    LEFT_ANKLE,
    RIGHT_ANKLE,
)

POSE_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (LEFT_EAR, NOSE),
    (RIGHT_EAR, NOSE),
    (LEFT_SHOULDER, RIGHT_SHOULDER),
    (LEFT_SHOULDER, LEFT_ELBOW),
    (LEFT_ELBOW, LEFT_WRIST),
    (LEFT_WRIST, LEFT_INDEX),
    (LEFT_WRIST, LEFT_PINKY),
    (LEFT_INDEX, LEFT_PINKY),
    (RIGHT_SHOULDER, RIGHT_ELBOW),
    (RIGHT_ELBOW, RIGHT_WRIST),
    (RIGHT_WRIST, RIGHT_INDEX),
    (RIGHT_WRIST, RIGHT_PINKY),
    (RIGHT_INDEX, RIGHT_PINKY),
    (LEFT_SHOULDER, LEFT_HIP),
    (RIGHT_SHOULDER, RIGHT_HIP),
    (LEFT_HIP, RIGHT_HIP),
    (LEFT_HIP, LEFT_KNEE),
    (LEFT_KNEE, LEFT_ANKLE),
    (LEFT_ANKLE, LEFT_HEEL),
    (LEFT_ANKLE, LEFT_FOOT_INDEX),
    (RIGHT_HIP, RIGHT_KNEE),
    (RIGHT_KNEE, RIGHT_ANKLE),
    (RIGHT_ANKLE, RIGHT_HEEL),
    (RIGHT_ANKLE, RIGHT_FOOT_INDEX),
)


class PoseTrackingError(RuntimeError):
    """Raised when pose tracking fails or falls below minimum quality thresholds."""


@dataclass
class PoseSequence:
    """Extracted 3D pose landmarks in Roblox rig coordinates."""

    world_landmarks_rbx: np.ndarray  # (N, 33, 3) float64, meters, +X right, +Y up, -Z forward
    visibility: np.ndarray  # (N, 33) float64 in [0, 1]
    fps: float
    valid_frame_mask: np.ndarray  # (N,) bool before interpolation
    coverage_ratio: float
    mean_core_visibility: float
    image_landmarks_rbx: np.ndarray | None = None  # (N, 33, 3) px-scaled in Roblox axes
    frame_size: tuple[int, int] | None = None  # (width, height) pixels of source frames


def mediapipe_to_roblox_coords(mp_xyz: np.ndarray) -> np.ndarray:
    """Convert MediaPipe world landmarks into right-handed Roblox rig space.

    MediaPipe world space (hip-centered, meters):
      +X = dancer's left (image right), +Y = down, +Z = away from camera
    Roblox rig space (right-handed, det = +1):
      +X = character-right, +Y = up, -Z = character-forward (+Z = back)
    """
    arr = np.asarray(mp_xyz, dtype=np.float64)
    if arr.shape[-1] != 3:
        raise ValueError(f"Expected last dimension of size 3, got shape {arr.shape}")
    rbx = np.empty_like(arr, dtype=np.float64)
    rbx[..., 0] = -arr[..., 0]
    rbx[..., 1] = -arr[..., 1]
    rbx[..., 2] = arr[..., 2]
    return rbx


_LIMB_STRETCH_CHAINS: tuple[tuple[int, int, tuple[int, ...]], ...] = (
    (LEFT_SHOULDER, LEFT_ELBOW, (LEFT_ELBOW, LEFT_WRIST, LEFT_INDEX, LEFT_PINKY, LEFT_THUMB)),
    (LEFT_ELBOW, LEFT_WRIST, (LEFT_WRIST, LEFT_INDEX, LEFT_PINKY, LEFT_THUMB)),
    (
        RIGHT_SHOULDER,
        RIGHT_ELBOW,
        (RIGHT_ELBOW, RIGHT_WRIST, RIGHT_INDEX, RIGHT_PINKY, RIGHT_THUMB),
    ),
    (RIGHT_ELBOW, RIGHT_WRIST, (RIGHT_WRIST, RIGHT_INDEX, RIGHT_PINKY, RIGHT_THUMB)),
    (LEFT_HIP, LEFT_KNEE, (LEFT_KNEE, LEFT_ANKLE, LEFT_HEEL, LEFT_FOOT_INDEX)),
    (LEFT_KNEE, LEFT_ANKLE, (LEFT_ANKLE, LEFT_HEEL, LEFT_FOOT_INDEX)),
    (RIGHT_HIP, RIGHT_KNEE, (RIGHT_KNEE, RIGHT_ANKLE, RIGHT_HEEL, RIGHT_FOOT_INDEX)),
    (RIGHT_KNEE, RIGHT_ANKLE, (RIGHT_ANKLE, RIGHT_HEEL, RIGHT_FOOT_INDEX)),
)

_ARM_REACH_CHAINS: tuple[tuple[int, int, tuple[int, ...]], ...] = (
    (
        LEFT_SHOULDER,
        LEFT_WRIST,
        (LEFT_ELBOW, LEFT_WRIST, LEFT_INDEX, LEFT_PINKY, LEFT_THUMB),
    ),
    (
        RIGHT_SHOULDER,
        RIGHT_WRIST,
        (RIGHT_ELBOW, RIGHT_WRIST, RIGHT_INDEX, RIGHT_PINKY, RIGHT_THUMB),
    ),
)


def _interp_joint_subset(
    world_arr: np.ndarray,
    img_arr: np.ndarray,
    vis_arr: np.ndarray,
    valid_idx: np.ndarray,
    bad_local: np.ndarray,
    affected_joints: tuple[int, ...],
) -> None:
    """Linearly interpolate a subset of joints across flagged valid frames in place."""
    n_valid = len(valid_idx)
    n_bad = int(np.sum(bad_local))
    if n_bad == 0 or n_bad >= max(1, int(0.25 * n_valid)) or (n_valid - n_bad) < 2:
        return

    good_frames = valid_idx[~bad_local].astype(np.float64)
    target_frames = valid_idx.astype(np.float64)
    good_idx = valid_idx[~bad_local]

    for j in affected_joints:
        for axis in range(3):
            world_arr[valid_idx, j, axis] = np.interp(
                target_frames, good_frames, world_arr[good_idx, j, axis]
            )
            img_arr[valid_idx, j, axis] = np.interp(
                target_frames, good_frames, img_arr[good_idx, j, axis]
            )
        vis_arr[valid_idx, j] = np.interp(target_frames, good_frames, vis_arr[good_idx, j])


def filter_pose_outliers(
    world_rbx: np.ndarray,
    img_rbx: np.ndarray | None,
    visibility: np.ndarray,
    valid_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
    """Reject transient multi-dancer swaps and impossible distal limb-snap spikes."""
    out_world = np.asarray(world_rbx, dtype=np.float64).copy()
    out_vis = np.asarray(visibility, dtype=np.float64).copy()
    out_mask = np.asarray(valid_mask, dtype=bool).copy()
    if img_rbx is None:
        return out_world, None, out_vis, out_mask

    out_img = np.asarray(img_rbx, dtype=np.float64).copy()
    valid_idx = np.flatnonzero(out_mask)
    if len(valid_idx) < 5:
        return out_world, out_img, out_vis, out_mask

    # 1. Whole-body transient dancer-swap guard via 2D torso centroid continuity
    mid_hip = 0.5 * (out_img[:, LEFT_HIP, :2] + out_img[:, RIGHT_HIP, :2])
    mid_sh = 0.5 * (out_img[:, LEFT_SHOULDER, :2] + out_img[:, RIGHT_SHOULDER, :2])
    torso_center = 0.5 * (mid_hip + mid_sh)
    med_torso = float(np.median(np.linalg.norm(mid_sh[valid_idx] - mid_hip[valid_idx], axis=-1)))

    if med_torso > 1e-3:
        jump_thresh = 1.45 * med_torso
        init_count = min(5, len(valid_idx))
        prev_c = np.median(torso_center[valid_idx[:init_count]], axis=0)
        pending_jump: list[int] = []

        for frame_i in valid_idx:
            dist = float(np.linalg.norm(torso_center[frame_i] - prev_c))
            if dist > jump_thresh:
                pending_jump.append(int(frame_i))
                if len(pending_jump) >= 8:
                    # Sustained travel (8+ valid frames): adopt new position
                    prev_c = torso_center[frame_i].copy()
                    pending_jump.clear()
            else:
                if pending_jump:
                    for bad_i in pending_jump:
                        out_mask[bad_i] = False
                    pending_jump.clear()
                prev_c = torso_center[frame_i].copy()

        if pending_jump and len(pending_jump) < 8:
            for bad_i in pending_jump:
                out_mask[bad_i] = False

    valid_idx = np.flatnonzero(out_mask)
    if len(valid_idx) < 5:
        return out_world, out_img, out_vis, out_mask

    # 2. Distal limb-stretch outlier guard (catches overlapping neighbor-arm snaps)
    for parent_idx, child_idx, affected in _LIMB_STRETCH_CHAINS:
        seg_len = np.linalg.norm(
            out_img[valid_idx, child_idx, :2] - out_img[valid_idx, parent_idx, :2],
            axis=-1,
        )
        med_len = float(np.percentile(seg_len, 50))
        p75_len = float(np.percentile(seg_len, 75))
        if med_len > 1e-3:
            max_len = max(1.75 * med_len, 1.45 * p75_len)
            _interp_joint_subset(
                out_world, out_img, out_vis, valid_idx, seg_len > max_len, affected
            )

    # 3. Total shoulder-to-wrist reach guard against neighbor wrist cross-snaps
    med_sh_w = float(
        np.median(
            np.linalg.norm(
                out_img[valid_idx, RIGHT_SHOULDER, :2] - out_img[valid_idx, LEFT_SHOULDER, :2],
                axis=-1,
            )
        )
    )
    if med_sh_w > 1e-3:
        max_reach = 2.05 * med_sh_w
        for sh_idx, wr_idx, affected in _ARM_REACH_CHAINS:
            reach = np.linalg.norm(
                out_img[valid_idx, wr_idx, :2] - out_img[valid_idx, sh_idx, :2],
                axis=-1,
            )
            _interp_joint_subset(
                out_world, out_img, out_vis, valid_idx, reach > max_reach, affected
            )

    return out_world, out_img, out_vis, out_mask


def interpolate_missing_frames(
    landmarks: np.ndarray,
    visibility: np.ndarray,
    valid_mask: np.ndarray,
    *,
    min_coverage: float = 0.5,
    min_visibility: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Interpolate internal tracking drops and carry forward/back boundary drops.

    Raises PoseTrackingError if frame coverage or mean core visibility is too low.
    """
    lm = np.asarray(landmarks, dtype=np.float64)
    vis = np.asarray(visibility, dtype=np.float64)
    mask = np.asarray(valid_mask, dtype=bool)

    n_frames = len(mask)
    if n_frames == 0:
        raise PoseTrackingError("No video frames were decoded from the input clip.")

    valid_indices = np.flatnonzero(mask)
    coverage = float(len(valid_indices) / n_frames)
    if len(valid_indices) == 0 or coverage < min_coverage:
        raise PoseTrackingError(
            f"Pose tracking coverage is too low ({coverage * 100:.1f}% valid frames, "
            f"minimum required is {min_coverage * 100:.0f}%). "
            "Use a well-lit clip with a single full-body dancer clearly visible."
        )

    interp_lm = lm.copy()
    interp_vis = vis.copy()

    if len(valid_indices) < n_frames:
        all_indices = np.arange(n_frames, dtype=np.float64)
        valid_x = valid_indices.astype(np.float64)

        for joint_idx in range(lm.shape[1]):
            for axis in range(3):
                interp_lm[:, joint_idx, axis] = np.interp(
                    all_indices, valid_x, lm[valid_indices, joint_idx, axis]
                )
            interp_vis[:, joint_idx] = np.interp(
                all_indices, valid_x, vis[valid_indices, joint_idx]
            )

    mean_core_vis = float(np.mean(interp_vis[:, CORE_LANDMARK_INDICES]))
    if mean_core_vis < min_visibility:
        raise PoseTrackingError(
            f"Average core-joint visibility is too low ({mean_core_vis:.2f}, "
            f"minimum required is {min_visibility:.2f}). "
            "Ensure arms, torso, and legs stay unobstructed in frame."
        )

    return interp_lm, interp_vis, coverage, mean_core_vis


def _resolve_model_spec(variant: str) -> tuple[str, str]:
    key = variant.lower().strip()
    if key not in MODEL_REGISTRY:
        valid = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"Unknown model variant '{variant}'. Expected one of: {valid}")
    return MODEL_REGISTRY[key]


def ensure_pose_model(variant: str = "heavy") -> Path:
    """Download (if needed) and return the cached MediaPipe PoseLandmarker .task path."""
    repo_id, filename = _resolve_model_spec(variant)
    downloaded = hf_hub_download(repo_id=repo_id, filename=filename)
    return Path(downloaded)


def is_pose_model_cached(variant: str) -> Path | None:
    """Return local cached path for a PoseLandmarker variant, or None if not cached."""
    repo_id, filename = _resolve_model_spec(variant)
    cached = try_to_load_from_cache(repo_id=repo_id, filename=filename)
    if isinstance(cached, str) and Path(cached).is_file():
        return Path(cached)
    return None


def _draw_debug_overlay(
    frame_bgr: np.ndarray,
    landmarks_2d: list[object] | None,
    *,
    frame_idx: int,
    detected: bool,
    core_vis: float,
) -> np.ndarray:
    """Render tracked 2D skeleton and confidence HUD onto a BGR video frame."""
    import cv2

    canvas = frame_bgr.copy()
    height, width = canvas.shape[:2]

    if detected and landmarks_2d is not None and len(landmarks_2d) >= NUM_MEDIAPIPE_LANDMARKS:
        points: list[tuple[int, int, float]] = []
        for lm in landmarks_2d:
            px = int(np.clip(round(float(lm.x) * width), 0, width - 1))
            py = int(np.clip(round(float(lm.y) * height), 0, height - 1))
            vis = float(getattr(lm, "visibility", 1.0))
            points.append((px, py, vis))

        for start_idx, end_idx in POSE_CONNECTIONS:
            x1, y1, v1 = points[start_idx]
            x2, y2, v2 = points[end_idx]
            if min(v1, v2) >= 0.25:
                cv2.line(canvas, (x1, y1), (x2, y2), (0, 230, 180), 2, cv2.LINE_AA)

        for px, py, vis in points:
            color = (60, 255, 100) if vis >= 0.6 else (0, 180, 255)
            cv2.circle(canvas, (px, py), 4, color, -1, cv2.LINE_AA)

    status_label = f"TRACKED | vis={core_vis:.2f}" if detected else "DROPPED (interpolated)"
    status_color = (80, 255, 120) if detected else (60, 90, 255)
    cv2.rectangle(canvas, (8, 8), (305, 58), (15, 15, 20), -1)
    cv2.putText(
        canvas,
        f"r15-dance-forge | frame {frame_idx:03d}",
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        status_label,
        (16, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        status_color,
        1,
        cv2.LINE_AA,
    )
    return canvas


def extract_pose_sequence(
    video_path: Path,
    *,
    fps: float,
    model_variant: str = "heavy",
    debug_video_path: Path | None = None,
    min_coverage: float = 0.5,
    min_visibility: float = 0.35,
) -> PoseSequence:
    """Run MediaPipe PoseLandmarker in VIDEO mode and transform world landmarks to Roblox space."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    model_path = ensure_pose_model(model_variant)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise PoseTrackingError(
            f"Could not open normalized video for pose extraction: {video_path}"
        )

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if debug_video_path is not None:
        debug_video_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(debug_video_path), fourcc, float(fps), (width, height))

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    raw_world: list[np.ndarray] = []
    raw_img: list[np.ndarray] = []
    raw_vis: list[np.ndarray] = []
    valid_flags: list[bool] = []

    try:
        with vision.PoseLandmarker.create_from_options(options) as landmarker:
            frame_idx = 0
            prev_ts_ms = -1
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break

                ts_ms = int(round(frame_idx * 1000.0 / fps))
                if ts_ms <= prev_ts_ms:
                    ts_ms = prev_ts_ms + 1
                prev_ts_ms = ts_ms

                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(mp_image, ts_ms)

                frame_xyz = np.zeros((NUM_MEDIAPIPE_LANDMARKS, 3), dtype=np.float64)
                frame_img = np.zeros((NUM_MEDIAPIPE_LANDMARKS, 3), dtype=np.float64)
                frame_v = np.zeros((NUM_MEDIAPIPE_LANDMARKS,), dtype=np.float64)
                detected = bool(
                    result.pose_world_landmarks
                    and len(result.pose_world_landmarks[0]) >= NUM_MEDIAPIPE_LANDMARKS
                )

                if detected:
                    world_lms = result.pose_world_landmarks[0][:NUM_MEDIAPIPE_LANDMARKS]
                    for i, lm in enumerate(world_lms):
                        frame_xyz[i, 0] = float(lm.x)
                        frame_xyz[i, 1] = float(lm.y)
                        frame_xyz[i, 2] = float(lm.z)
                        frame_v[i] = float(getattr(lm, "visibility", 1.0))

                    if (
                        result.pose_landmarks
                        and len(result.pose_landmarks[0]) >= NUM_MEDIAPIPE_LANDMARKS
                    ):
                        img_lms = result.pose_landmarks[0][:NUM_MEDIAPIPE_LANDMARKS]
                        img_w = float(max(width, 1))
                        img_h = float(max(height, 1))
                        for i, lm in enumerate(img_lms):
                            frame_img[i, 0] = float(lm.x) * img_w
                            frame_img[i, 1] = float(lm.y) * img_h
                            frame_img[i, 2] = float(lm.z) * img_w

                raw_world.append(frame_xyz)
                raw_img.append(frame_img)
                raw_vis.append(frame_v)
                valid_flags.append(detected)

                if writer is not None:
                    lm_2d = (
                        result.pose_landmarks[0]
                        if detected and result.pose_landmarks
                        else None
                    )
                    core_vis = (
                        float(np.mean(frame_v[list(CORE_LANDMARK_INDICES)]))
                        if detected
                        else 0.0
                    )
                    overlay = _draw_debug_overlay(
                        frame_bgr,
                        lm_2d,
                        frame_idx=frame_idx,
                        detected=detected,
                        core_vis=core_vis,
                    )
                    writer.write(overlay)

                frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if not raw_world:
        raise PoseTrackingError(f"Video contained 0 readable frames: {video_path}")

    mp_world_arr = np.stack(raw_world, axis=0)
    mp_img_arr = np.stack(raw_img, axis=0)
    vis_arr = np.stack(raw_vis, axis=0)
    mask_arr = np.asarray(valid_flags, dtype=bool)

    rbx_world_arr = mediapipe_to_roblox_coords(mp_world_arr)
    rbx_img_arr = mediapipe_to_roblox_coords(mp_img_arr)
    rbx_world_arr, cleaned_img_arr, vis_arr, mask_arr = filter_pose_outliers(
        rbx_world_arr, rbx_img_arr, vis_arr, mask_arr
    )
    assert cleaned_img_arr is not None
    rbx_img_arr = cleaned_img_arr

    interp_rbx, interp_vis, coverage, mean_vis = interpolate_missing_frames(
        rbx_world_arr,
        vis_arr,
        mask_arr,
        min_coverage=min_coverage,
        min_visibility=min_visibility,
    )

    valid_indices = np.flatnonzero(mask_arr)
    if len(valid_indices) < len(mask_arr):
        all_indices = np.arange(len(mask_arr), dtype=np.float64)
        valid_x = valid_indices.astype(np.float64)
        interp_img = rbx_img_arr.copy()
        for joint_idx in range(rbx_img_arr.shape[1]):
            for axis in range(3):
                interp_img[:, joint_idx, axis] = np.interp(
                    all_indices, valid_x, rbx_img_arr[valid_indices, joint_idx, axis]
                )
    else:
        interp_img = rbx_img_arr

    return PoseSequence(
        world_landmarks_rbx=interp_rbx,
        visibility=interp_vis,
        fps=float(fps),
        valid_frame_mask=mask_arr,
        coverage_ratio=coverage,
        mean_core_visibility=mean_vis,
        image_landmarks_rbx=interp_img,
        frame_size=(width, height),
    )
