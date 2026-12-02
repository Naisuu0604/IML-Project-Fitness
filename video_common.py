"""Shared webcam pose extraction for the live activity-classification demo."""

from pathlib import Path

import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "pose_landmarker_lite.task"
WINDOW_FRAMES = 30
FEATURE_COUNT = 33 * 3 * 4

POSE_CONNECTIONS = (
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (27, 29), (29, 31),
    (27, 31), (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
    (0, 11), (0, 12), (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
)


def create_pose_landmarker():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Pose model not found at {MODEL_PATH}. Run: python3 download_pose_model.py"
        )
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def detect_pose(detector, frame, timestamp_ms):
    rgb = frame[:, :, ::-1].copy()
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect_for_video(image, timestamp_ms)
    if not result.pose_world_landmarks:
        return result, None

    landmarks = result.pose_world_landmarks[0]
    points = np.array([[point.x, point.y, point.z] for point in landmarks], dtype=np.float32)

    # Center on the hips and scale by torso length to reduce dependence on position and distance.
    hip_center = (points[23] + points[24]) / 2.0
    shoulder_center = (points[11] + points[12]) / 2.0
    torso_length = float(np.linalg.norm(shoulder_center - hip_center))
    if torso_length < 1e-5:
        return result, None
    normalized = (points - hip_center) / torso_length
    return result, normalized


def summarize_window(frames):
    """Summarize a sequence of normalized poses into one fixed-size model input."""
    poses = np.asarray(frames, dtype=np.float32)
    if poses.shape != (WINDOW_FRAMES, 33, 3):
        raise ValueError(f"Expected {(WINDOW_FRAMES, 33, 3)} pose values, got {poses.shape}")
    mean_pose = poses.mean(axis=0)
    pose_variation = poses.std(axis=0)
    pose_range = poses.max(axis=0) - poses.min(axis=0)
    mean_motion = np.abs(np.diff(poses, axis=0)).mean(axis=0)
    return np.concatenate(
        [mean_pose.ravel(), pose_variation.ravel(), pose_range.ravel(), mean_motion.ravel()]
    )


def draw_pose(frame, result):
    if not result.pose_landmarks:
        return
    height, width = frame.shape[:2]
    points = result.pose_landmarks[0]
    image = Image.fromarray(frame[:, :, ::-1])
    draw = ImageDraw.Draw(image)
    for start, end in POSE_CONNECTIONS:
        a, b = points[start], points[end]
        if a.visibility > 0.35 and b.visibility > 0.35:
            p1 = (int(a.x * width), int(a.y * height))
            p2 = (int(b.x * width), int(b.y * height))
            draw.line((p1, p2), fill=(80, 220, 120), width=3)
    for point in points:
        if point.visibility > 0.35:
            x, y = int(point.x * width), int(point.y * height)
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(255, 80, 30))
    frame[:, :, :] = np.asarray(image)[:, :, ::-1]
