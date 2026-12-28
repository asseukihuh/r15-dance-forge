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
    (RIGHT_SHOULDER, RIGHT_ELBOW),
    (RIGHT_ELBOW, RIGHT_WRIST),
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

                raw_world.append(frame_xyz)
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
    vis_arr = np.stack(raw_vis, axis=0)
    mask_arr = np.asarray(valid_flags, dtype=bool)

    rbx_world_arr = mediapipe_to_roblox_coords(mp_world_arr)
    interp_rbx, interp_vis, coverage, mean_vis = interpolate_missing_frames(
        rbx_world_arr,
        vis_arr,
        mask_arr,
        min_coverage=min_coverage,
        min_visibility=min_visibility,
    )

    return PoseSequence(
        world_landmarks_rbx=interp_rbx,
        visibility=interp_vis,
        fps=float(fps),
        valid_frame_mask=mask_arr,
        coverage_ratio=coverage,
        mean_core_visibility=mean_vis,
    )
