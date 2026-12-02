"""SignBridge AI — MediaPipe Tasks Landmark Extraction.

Extracts upper-body pose landmarks and hand landmarks from video frames
using Google MediaPipe Tasks Vision (HandLandmarker & PoseLandmarker).
"""

import os
import urllib.request
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

# Suppress MediaPipe C++ log noise
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import mediapipe as mp

try:
    from .processor import NUM_HAND_POINTS, POSE_INDICES, build_frame_features
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from processor import NUM_HAND_POINTS, POSE_INDICES, build_frame_features

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent.parent / "models" / "mediapipe"

MEDIAPIPE_MODEL_URLS = {
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task"
    ),
    "pose_landmarker_full.task": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_full/float16/1/pose_landmarker_full.task"
    ),
}

MIN_HAND_CONFIDENCE = 0.7
MIN_POSE_CONFIDENCE = 0.7


def ensure_mediapipe_models(model_dir: Path = DEFAULT_MODEL_DIR) -> Dict[str, Path]:
    """Download official MediaPipe Tasks .task model files if not already cached locally."""
    model_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for filename, url in MEDIAPIPE_MODEL_URLS.items():
        dest = model_dir / filename
        if not dest.exists():
            print(f"[MediaPipe Setup] Downloading {filename} from Google Storage...")
            temp_dest = dest.with_suffix(".part")
            urllib.request.urlretrieve(url, temp_dest)
            temp_dest.replace(dest)
            print(f"[MediaPipe Setup] Cached {filename} ({dest.stat().st_size / (1024**2):.1f} MB)")
        paths[filename] = dest
    return paths


def assign_hands(
    hand_landmarks_list, handedness_list
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Map detected hands to left and right slots based on MediaPipe's handedness category.

    Args:
        hand_landmarks_list: List of landmark lists for detected hands.
        handedness_list: List of classification lists for detected hands.

    Returns:
        (left_hand, right_hand) where each is an (21, 2) float32 array or None.
    """
    left_hand = None
    right_hand = None

    for landmarks, handedness in zip(hand_landmarks_list, handedness_list):
        coords = np.array([[lm.x, lm.y] for lm in landmarks], dtype=np.float32)
        if coords.shape[0] != NUM_HAND_POINTS:
            continue

        label = handedness[0].category_name if handedness else "Right"
        if label == "Left":
            left_hand = coords
        else:
            right_hand = coords

    return left_hand, right_hand


class LandmarkExtractor:
    """Streaming video landmark extractor using MediaPipe Tasks Vision."""

    def __init__(self, model_dir: Path = DEFAULT_MODEL_DIR):
        paths = ensure_mediapipe_models(model_dir)

        vision = mp.tasks.vision
        base_options = mp.tasks.BaseOptions
        running_mode = vision.RunningMode.VIDEO

        # Initialize Hand Landmarker
        hand_opts = vision.HandLandmarkerOptions(
            base_options=base_options(model_asset_path=str(paths["hand_landmarker.task"])),
            running_mode=running_mode,
            num_hands=2,
            min_hand_detection_confidence=MIN_HAND_CONFIDENCE,
        )
        self.hand_landmarker = vision.HandLandmarker.create_from_options(hand_opts)

        # Initialize Pose Landmarker
        pose_opts = vision.PoseLandmarkerOptions(
            base_options=base_options(model_asset_path=str(paths["pose_landmarker_full.task"])),
            running_mode=running_mode,
            min_pose_detection_confidence=MIN_POSE_CONFIDENCE,
        )
        self.pose_landmarker = vision.PoseLandmarker.create_from_options(pose_opts)

        self._last_timestamp_ms = -1

    def detect(
        self, frame_bgr: np.ndarray, timestamp_ms: int
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """Detect raw landmarks for one BGR frame at given timestamp.

        Returns:
            (pose_12, left_hand_21, right_hand_21) as (N, 2) arrays or None.
        """
        # Timestamps passed to MediaPipe Tasks must strictly increase
        timestamp_ms = max(int(timestamp_ms), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms

        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb_frame),
        )

        hand_result = self.hand_landmarker.detect_for_video(mp_image, timestamp_ms)
        pose_result = self.pose_landmarker.detect_for_video(mp_image, timestamp_ms)

        # Extract 12 upper-body pose landmarks
        pose_coords = None
        if pose_result.pose_landmarks:
            raw_pose = pose_result.pose_landmarks[0]
            pose_coords = np.array(
                [[raw_pose[idx].x, raw_pose[idx].y] for idx in POSE_INDICES],
                dtype=np.float32,
            )

        # Extract left and right hands
        left_hand, right_hand = assign_hands(
            hand_result.hand_landmarks, hand_result.handedness
        )

        return pose_coords, left_hand, right_hand

    def extract_features(self, frame_bgr: np.ndarray, timestamp_ms: int) -> np.ndarray:
        """Process a frame and return its normalized 108-D feature vector."""
        pose, left, right = self.detect(frame_bgr, timestamp_ms)
        return build_frame_features(pose, left, right)

    def close(self):
        """Release underlying MediaPipe native resources."""
        if hasattr(self, "hand_landmarker") and self.hand_landmarker is not None:
            try:
                self.hand_landmarker.close()
            except BaseException:
                pass
            self.hand_landmarker = None
        if hasattr(self, "pose_landmarker") and self.pose_landmarker is not None:
            try:
                self.pose_landmarker.close()
            except BaseException:
                pass
            self.pose_landmarker = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
