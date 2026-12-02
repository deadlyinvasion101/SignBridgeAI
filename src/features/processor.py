"""SignBridge AI — Feature Normalization & Temporal Sequence Resampling.

Converts raw 2D landmark coordinates into standardized 108-dimensional feature
vectors and resamples variable-length temporal sequences to a uniform length.

Layout per frame (108 dimensions):
    [ Pose 11..22 (12 x 2 = 24) | Left Hand (21 x 2 = 42) | Right Hand (21 x 2 = 42) ]

Each detected body part is min-max scaled independently into [-1, 1] on the
X and Y axes. If a part is not detected in a frame, its coordinates stay 0.0.
"""

import numpy as np
from typing import Optional, Union

# MediaPipe Pose upper-body landmark indices (12 points)
# 11: left shoulder, 12: right shoulder
# 13: left elbow,    14: right elbow
# 15: left wrist,    16: right wrist
# 17: left pinky,    18: right pinky
# 19: left index,    20: right index
# 21: left thumb,    22: right thumb
POSE_INDICES = list(range(11, 23))
NUM_POSE_POINTS = len(POSE_INDICES)  # 12
NUM_HAND_POINTS = 21                 # MediaPipe Hand standard
FEATURE_DIM = (NUM_POSE_POINTS + 2 * NUM_HAND_POINTS) * 2  # 108
DEFAULT_SEQ_LEN = 64


def normalize_part(points: Optional[np.ndarray]) -> np.ndarray:
    """Scale an (N, 2) landmark coordinate array to [-1, 1] per axis independently.

    If points is None or all coordinates are zero (part not detected),
    returns an all-zero (N, 2) array unchanged.
    """
    if points is None:
        return np.zeros((0, 2), dtype=np.float32)

    pts = np.asarray(points, dtype=np.float32).copy()
    if pts.size == 0 or not np.any(pts):
        return np.zeros_like(pts, dtype=np.float32)

    for axis in (0, 1):  # 0: X, 1: Y
        axis_vals = pts[:, axis]
        lo = float(np.min(axis_vals))
        hi = float(np.max(axis_vals))
        if hi > lo:
            pts[:, axis] = 2.0 * (axis_vals - lo) / (hi - lo) - 1.0
        else:
            # All points have identical coordinate on this axis
            pts[:, axis] = 0.0

    return pts


def build_frame_features(
    pose: Optional[np.ndarray] = None,
    left_hand: Optional[np.ndarray] = None,
    right_hand: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build the normalized 108-dimensional feature vector for a single frame.

    Args:
        pose: (12, 2) upper-body pose landmarks or None.
        left_hand: (21, 2) left hand landmarks or None.
        right_hand: (21, 2) right hand landmarks or None.

    Returns:
        Float32 NumPy array of shape (108,).
    """
    pose_arr = (
        normalize_part(pose)
        if pose is not None and len(pose) == NUM_POSE_POINTS
        else np.zeros((NUM_POSE_POINTS, 2), dtype=np.float32)
    )
    left_arr = (
        normalize_part(left_hand)
        if left_hand is not None and len(left_hand) == NUM_HAND_POINTS
        else np.zeros((NUM_HAND_POINTS, 2), dtype=np.float32)
    )
    right_arr = (
        normalize_part(right_hand)
        if right_hand is not None and len(right_hand) == NUM_HAND_POINTS
        else np.zeros((NUM_HAND_POINTS, 2), dtype=np.float32)
    )

    feature_vec = np.concatenate([
        pose_arr.ravel(),
        left_arr.ravel(),
        right_arr.ravel(),
    ]).astype(np.float32)

    assert feature_vec.shape[0] == FEATURE_DIM, f"Expected {FEATURE_DIM} features, got {feature_vec.shape[0]}"
    return feature_vec


def resample_sequence(frames: Union[np.ndarray, list], target_len: int = DEFAULT_SEQ_LEN) -> np.ndarray:
    """Resample a temporal sequence of shape (T, D) to exactly (target_len, D).

    - If T == target_len: returns frames unchanged.
    - If T > target_len (longer video): uniformly downsamples across time.
    - If T < target_len (shorter video): linearly interpolates between adjacent frames.

    Args:
        frames: Array-like of shape (T, D).
        target_len: Target number of time steps (default: 64).

    Returns:
        NumPy float32 array of shape (target_len, D).
    """
    arr = np.asarray(frames, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array of shape (T, D), got ndim={arr.ndim}")
    num_frames, feature_dim = arr.shape

    if num_frames == 0:
        raise ValueError("Cannot resample an empty sequence (T=0)")
    if num_frames == target_len:
        return arr
    if num_frames > target_len:
        # Uniform subsampling
        indices = np.linspace(0, num_frames - 1, target_len).astype(int)
        return arr[indices]

    # Linear interpolation for shorter sequences
    positions = np.linspace(0, num_frames - 1, target_len)
    output = np.empty((target_len, feature_dim), dtype=np.float32)

    for k, pos in enumerate(positions):
        idx = int(pos)
        if idx >= num_frames - 1:
            output[k] = arr[-1]
            continue
        alpha = pos - idx
        output[k] = arr[idx] * (1.0 - alpha) + arr[idx + 1] * alpha

    return output
