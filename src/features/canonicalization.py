"""SignBridge AI — Hand Landmark Canonicalization Pipeline (Experimental - Step 2A).

Provides robust, deterministic hand-landmark canonicalization designed to
minimize sensitivity to:
- Hand translation within the video/camera frame
- Hand scale / physical size and camera distance
- Hand in-plane roll and 3D orientation tilt
- Inter-signer positioning variations

EXPERIMENTAL STATUS:
- Designed for Phase 2 Alphanumeric Recognition (A-Z, 1-10).
- Fully decoupled from production inference pipelines.
- Preserves the exact 126-D coordinate + 2-D mask (128-D total) feature representation.
- Fully compatible with AlphabetMLP input requirements.
- Does NOT alter baseline models, checkpoints, or active webcam runtime.

Coordinate Conventions:
- Follows MediaPipe Hand Landmarker: x (right), y (down), z (depth, negative toward camera).
- Landmarks 0..20:
  0: Wrist (anatomical origin)
  1..4: Thumb (CMC, MCP, IP, TIP)
  5..8: Index finger (MCP, PIP, DIP, TIP)
  9..12: Middle finger (MCP, PIP, DIP, TIP)
  13..16: Ring finger (MCP, PIP, DIP, TIP)
  17..20: Pinky finger (MCP, PIP, DIP, TIP)
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import numpy as np

# Landmark indices constants
WRIST_INDEX = 0
THUMB_CMC_INDEX = 1
THUMB_MCP_INDEX = 2
THUMB_IP_INDEX = 3
THUMB_TIP_INDEX = 4

INDEX_MCP_INDEX = 5
INDEX_PIP_INDEX = 6
INDEX_DIP_INDEX = 7
INDEX_TIP_INDEX = 8

MIDDLE_MCP_INDEX = 9
MIDDLE_PIP_INDEX = 10
MIDDLE_DIP_INDEX = 11
MIDDLE_TIP_INDEX = 12

RING_MCP_INDEX = 13
RING_PIP_INDEX = 14
RING_DIP_INDEX = 15
RING_TIP_INDEX = 16

PINKY_MCP_INDEX = 17
PINKY_PIP_INDEX = 18
PINKY_DIP_INDEX = 19
PINKY_TIP_INDEX = 20

NUM_HAND_LANDMARKS = 21
COORDS_PER_LANDMARK = 3
SINGLE_HAND_DIM = NUM_HAND_LANDMARKS * COORDS_PER_LANDMARK  # 63
DUAL_HAND_DIM = SINGLE_HAND_DIM * 2  # 126
PRESENCE_MASK_DIM = 2
TOTAL_FEATURE_DIM = DUAL_HAND_DIM + PRESENCE_MASK_DIM  # 128


@dataclass
class CanonicalizationConfig:
    """Configuration options for hand landmark canonicalization."""

    orientation_mode: Literal["in_plane_2d", "full_3d", "none"] = "in_plane_2d"
    scale_mode: Literal["robust_palm", "wrist_middle_mcp", "none"] = "robust_palm"
    target_palm_angle_rad: float = -math.pi / 2.0  # Upward in image space (-Y direction)
    min_scale_epsilon: float = 1e-4
    ensure_wrist_at_origin: bool = True
    sanitize_nan_inf: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to dictionary."""
        return {
            "orientation_mode": self.orientation_mode,
            "scale_mode": self.scale_mode,
            "target_palm_angle_rad": self.target_palm_angle_rad,
            "min_scale_epsilon": self.min_scale_epsilon,
            "ensure_wrist_at_origin": self.ensure_wrist_at_origin,
            "sanitize_nan_inf": self.sanitize_nan_inf,
        }


# ==============================================================================
# 1. SCALE ESTIMATION
# ==============================================================================

def compute_robust_palm_scale(
    landmarks_xyz: np.ndarray,
    epsilon: float = 1e-4,
) -> float:
    """Compute a robust scale measurement derived from rigid palm landmarks.

    Rather than relying on a single landmark pair (such as wrist to middle MCP)
    or variable fingertip extensions, this computes a composite scale from:
    1. Primary longitudinal span: ||p_middle_mcp - p_wrist||_2
    2. Transverse palm width: ||p_pinky_mcp - p_index_mcp||_2
    3. Metacarpal arch perimeter average across all 4 finger bases

    Composite formula:
        s = 0.5 * (d_longitudinal + d_transverse)

    Layered fallbacks prevent zero-division on degenerate or missing landmarks.

    Args:
        landmarks_xyz: (21, 3) float array of translated landmarks (wrist at origin).
        epsilon: Minimum scale threshold before triggering fallbacks.

    Returns:
        Positive float scale factor.
    """
    wrist = landmarks_xyz[WRIST_INDEX]
    middle_mcp = landmarks_xyz[MIDDLE_MCP_INDEX]
    index_mcp = landmarks_xyz[INDEX_MCP_INDEX]
    pinky_mcp = landmarks_xyz[PINKY_MCP_INDEX]

    d_long = float(np.linalg.norm(middle_mcp - wrist))
    d_trans = float(np.linalg.norm(pinky_mcp - index_mcp))

    composite_scale = 0.5 * (d_long + d_trans)

    if composite_scale >= epsilon:
        return composite_scale

    # Fallback 1: Longitudinal distance alone
    if d_long >= epsilon:
        return d_long

    # Fallback 2: Transverse distance alone
    if d_trans >= epsilon:
        return d_trans

    # Fallback 3: Index MCP alone
    d_index = float(np.linalg.norm(index_mcp - wrist))
    if d_index >= epsilon:
        return d_index

    # Fallback 4: Average MCP distance
    all_mcps = landmarks_xyz[[INDEX_MCP_INDEX, MIDDLE_MCP_INDEX, RING_MCP_INDEX, PINKY_MCP_INDEX]]
    mcp_avg = float(np.mean(np.linalg.norm(all_mcps - wrist, axis=1)))
    if mcp_avg >= epsilon:
        return mcp_avg

    # Final absolute fallback for degenerate/zero landmarks
    return 1.0


# ==============================================================================
# 2. ORIENTATION & ROTATION ALIGNMENT
# ==============================================================================

def compute_palm_rotation_2d(
    landmarks_xyz: np.ndarray,
    target_angle: float = -math.pi / 2.0,
    epsilon: float = 1e-4,
) -> float:
    """Compute in-plane roll rotation angle (Delta theta) to align the palm vertically.

    Computes the 2D direction of the palm longitudinal axis (wrist -> middle MCP)
    in the image plane (X-Y). In MediaPipe image coordinates, -Y points towards
    the top of the image (target_angle = -pi/2).

    Delta theta = target_angle - atan2(v_y, v_x)

    Args:
        landmarks_xyz: (21, 3) float array of hand coordinates.
        target_angle: Desired angle in radians (default -pi/2 = upright).
        epsilon: Degeneracy threshold for vector length.

    Returns:
        Delta theta in radians to be applied to all landmarks.
    """
    v_long = landmarks_xyz[MIDDLE_MCP_INDEX] - landmarks_xyz[WRIST_INDEX]
    vx, vy = float(v_long[0]), float(v_long[1])
    norm_2d = math.hypot(vx, vy)

    # Fallback to Index MCP if middle MCP is collinear/collapsed
    if norm_2d < epsilon:
        v_index = landmarks_xyz[INDEX_MCP_INDEX] - landmarks_xyz[WRIST_INDEX]
        vx, vy = float(v_index[0]), float(v_index[1])
        norm_2d = math.hypot(vx, vy)

    # If still degenerate, return zero rotation (identity)
    if norm_2d < epsilon:
        return 0.0

    current_angle = math.atan2(vy, vx)
    delta_theta = target_angle - current_angle

    # Wrap to [-pi, pi]
    delta_theta = (delta_theta + math.pi) % (2.0 * math.pi) - math.pi
    return delta_theta


def apply_in_plane_rotation(
    landmarks_xyz: np.ndarray,
    delta_theta: float,
) -> np.ndarray:
    """Apply 2D in-plane rotation around Z axis, preserving Z coordinates intact.

    R_2D = [[cos(theta), -sin(theta)],
            [sin(theta),  cos(theta)]]

    Args:
        landmarks_xyz: (21, 3) float array of hand coordinates.
        delta_theta: Rotation angle in radians.

    Returns:
        Rotated (21, 3) float32 array.
    """
    if abs(delta_theta) < 1e-7:
        return landmarks_xyz.copy().astype(np.float32)

    cos_t = math.cos(delta_theta)
    sin_t = math.sin(delta_theta)

    rotated = landmarks_xyz.copy()
    x = landmarks_xyz[:, 0]
    y = landmarks_xyz[:, 1]

    rotated[:, 0] = cos_t * x - sin_t * y
    rotated[:, 1] = sin_t * x + cos_t * y
    # Z coordinate remains completely unaltered

    return rotated.astype(np.float32)


def compute_full_3d_palm_frame(
    landmarks_xyz: np.ndarray,
    epsilon: float = 1e-4,
) -> np.ndarray:
    """Compute 3D orthonormal palm reference frame [u_x, u_y, u_z].

    Axes definition:
    - u_y (longitudinal): unit vector from Wrist (0) to Middle MCP (9)
    - v_trans: vector from Index MCP (5) to Pinky MCP (17)
    - u_z (normal): unit vector of (u_y x v_trans)
    - u_x (lateral): unit vector of (u_y x u_z)

    Transformation matrix R = [u_x, u_y, u_z]^T (rotates hand into canonical frame).

    Args:
        landmarks_xyz: (21, 3) float array.
        epsilon: Collinearity and near-zero threshold.

    Returns:
        (3, 3) orthonormal rotation matrix. Returns I_3 on degeneracy.
    """
    wrist = landmarks_xyz[WRIST_INDEX]
    middle_mcp = landmarks_xyz[MIDDLE_MCP_INDEX]
    index_mcp = landmarks_xyz[INDEX_MCP_INDEX]
    pinky_mcp = landmarks_xyz[PINKY_MCP_INDEX]

    # 1. Longitudinal axis (u_y)
    v_long = middle_mcp - wrist
    norm_long = np.linalg.norm(v_long)
    if norm_long < epsilon:
        return np.eye(3, dtype=np.float32)
    u_y = v_long / norm_long

    # 2. Transverse vector
    v_trans = pinky_mcp - index_mcp
    norm_trans = np.linalg.norm(v_trans)
    if norm_trans < epsilon:
        return np.eye(3, dtype=np.float32)

    # 3. Palm normal axis (u_z)
    v_norm = np.cross(u_y, v_trans)
    norm_z = np.linalg.norm(v_norm)
    if norm_z < epsilon:
        return np.eye(3, dtype=np.float32)
    u_z = v_norm / norm_z

    # 4. Orthogonal lateral axis (u_x)
    u_x = np.cross(u_y, u_z)
    norm_x = np.linalg.norm(u_x)
    if norm_x < epsilon:
        return np.eye(3, dtype=np.float32)
    u_x = u_x / norm_x

    # Orthonormal rotation matrix: rows are unit basis vectors
    R = np.vstack([u_x, u_y, u_z]).astype(np.float32)
    return R


# ==============================================================================
# 3. SINGLE-HAND CANONICALIZATION ENGINE
# ==============================================================================

def canonicalize_hand_landmarks(
    landmarks_xyz: np.ndarray,
    config: Optional[CanonicalizationConfig] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Canonicalize a single hand (21 landmarks x 3 coordinates).

    Steps:
    1. Input validation & NaN/Inf sanitization
    2. Translation normalization (Wrist at origin [0, 0, 0])
    3. Scale normalization (Robust palm composite scale)
    4. Orientation alignment (2D in-plane roll, 3D frame, or none)
    5. Final origin reinforcement (p_wrist = [0, 0, 0])

    Args:
        landmarks_xyz: (21, 3) float array of hand coordinates.
        config: Optional CanonicalizationConfig. Defaults to in_plane_2d.

    Returns:
        Tuple of:
        - (21, 3) float32 canonicalized landmarks
        - Metadata dictionary detailing applied transformation parameters
    """
    cfg = config if config is not None else CanonicalizationConfig()

    arr = np.asarray(landmarks_xyz, dtype=np.float32)
    if arr.shape != (NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK):
        raise ValueError(
            f"Expected landmark shape ({NUM_HAND_LANDMARKS}, {COORDS_PER_LANDMARK}), got {arr.shape}"
        )

    # Sanitize NaN/Inf
    has_nan_inf = bool(np.isnan(arr).any() or np.isinf(arr).any())
    if has_nan_inf:
        if cfg.sanitize_nan_inf:
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            raise ValueError("Input landmarks contain NaN or Inf values.")

    # Check for degenerate all-zero input (e.g. missing hand)
    if float(np.sum(np.abs(arr))) < 1e-7:
        meta = {
            "scale": 0.0,
            "original_wrist": [0.0, 0.0, 0.0],
            "rotation_applied_deg": 0.0,
            "orientation_mode": cfg.orientation_mode,
            "is_degenerate": True,
        }
        return np.zeros((NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK), dtype=np.float32), meta

    # Step A: Translation Normalization (computed in float64 for precision)
    arr64 = arr.astype(np.float64)
    original_wrist = arr[WRIST_INDEX].copy()
    translated = arr64 - arr64[WRIST_INDEX]

    # Step B: Scale Normalization
    if cfg.scale_mode == "robust_palm":
        scale = compute_robust_palm_scale(translated, epsilon=cfg.min_scale_epsilon)
    elif cfg.scale_mode == "wrist_middle_mcp":
        d_m = float(np.linalg.norm(translated[MIDDLE_MCP_INDEX]))
        scale = d_m if d_m >= cfg.min_scale_epsilon else 1.0
    else:
        scale = 1.0

    scaled = translated / scale

    # Step C: Orientation Normalization
    rotation_deg = 0.0
    if cfg.orientation_mode == "in_plane_2d":
        delta_theta = compute_palm_rotation_2d(
            scaled,
            target_angle=cfg.target_palm_angle_rad,
            epsilon=cfg.min_scale_epsilon,
        )
        canonicalized = apply_in_plane_rotation(scaled.astype(np.float32), delta_theta).astype(np.float64)
        rotation_deg = math.degrees(delta_theta)
    elif cfg.orientation_mode == "full_3d":
        R_3d = compute_full_3d_palm_frame(scaled, epsilon=cfg.min_scale_epsilon)
        canonicalized = scaled @ R_3d.T
    else:
        canonicalized = scaled

    # Step D: Strict Origin Reinforcement
    if cfg.ensure_wrist_at_origin:
        canonicalized[WRIST_INDEX] = 0.0

    meta = {
        "scale": scale,
        "original_wrist": [float(c) for c in original_wrist],
        "rotation_applied_deg": round(rotation_deg, 3),
        "orientation_mode": cfg.orientation_mode,
        "scale_mode": cfg.scale_mode,
        "is_degenerate": False,
    }

    return canonicalized.astype(np.float32), meta


# ==============================================================================
# 4. DUAL-HAND (126-D & 128-D) PIPELINE ADAPTERS
# ==============================================================================

def canonicalize_dual_hand_features(
    features_126: np.ndarray,
    presence_mask: np.ndarray,
    config: Optional[CanonicalizationConfig] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Canonicalize dual-hand 126-D feature vector preserving left/right isolation.

    Input layout:
    - features_126[0:63]: Left hand landmarks (21 x 3)
    - features_126[63:126]: Right hand landmarks (21 x 3)
    - presence_mask: [left_present, right_present]

    Behavior:
    - Active hands are independently canonicalized in their local palm frames.
    - Missing hands (mask < 0.5 or zero coordinates) remain strictly 0.0.
    - No NaNs or Infs generated.
    - Output preserves exact (126,) shape and matches original channel layout.

    Args:
        features_126: (126,) float array.
        presence_mask: (2,) float array [left_present, right_present].
        config: CanonicalizationConfig.

    Returns:
        Tuple of (canonicalized_126, presence_mask, metadata_dict).
    """
    f_arr = np.asarray(features_126, dtype=np.float32)
    m_arr = np.asarray(presence_mask, dtype=np.float32)

    if f_arr.shape != (DUAL_HAND_DIM,):
        raise ValueError(f"Expected dual-hand shape ({DUAL_HAND_DIM},), got {f_arr.shape}")
    if m_arr.shape != (PRESENCE_MASK_DIM,):
        raise ValueError(f"Expected presence mask shape ({PRESENCE_MASK_DIM},), got {m_arr.shape}")

    out_feat = np.zeros(DUAL_HAND_DIM, dtype=np.float32)
    meta: Dict[str, Any] = {"left": None, "right": None}

    # Left hand (0..62)
    if m_arr[0] >= 0.5:
        left_raw = f_arr[0:SINGLE_HAND_DIM].reshape(NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK)
        if float(np.sum(np.abs(left_raw))) >= 1e-7:
            left_canon, left_meta = canonicalize_hand_landmarks(left_raw, config)
            out_feat[0:SINGLE_HAND_DIM] = left_canon.flatten()
            meta["left"] = left_meta

    # Right hand (63..125)
    if m_arr[1] >= 0.5:
        right_raw = f_arr[SINGLE_HAND_DIM:DUAL_HAND_DIM].reshape(NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK)
        if float(np.sum(np.abs(right_raw))) >= 1e-7:
            right_canon, right_meta = canonicalize_hand_landmarks(right_raw, config)
            out_feat[SINGLE_HAND_DIM:DUAL_HAND_DIM] = right_canon.flatten()
            meta["right"] = right_meta

    return out_feat, m_arr.copy(), meta


def canonicalize_128d_vector(
    vector_128: np.ndarray,
    config: Optional[CanonicalizationConfig] = None,
) -> np.ndarray:
    """Canonicalize a combined (128,) model-ready feature vector.

    Extracts:
    - features_126 = vector_128[0:126]
    - presence_mask = vector_128[126:128]

    Transforms features and reconstructs canonical (128,) vector.
    """
    arr = np.asarray(vector_128, dtype=np.float32)
    if arr.shape != (TOTAL_FEATURE_DIM,):
        raise ValueError(f"Expected combined shape ({TOTAL_FEATURE_DIM},), got {arr.shape}")

    feat_126 = arr[0:DUAL_HAND_DIM]
    mask = arr[DUAL_HAND_DIM:TOTAL_FEATURE_DIM]

    canon_feat, _, _ = canonicalize_dual_hand_features(feat_126, mask, config)
    return np.concatenate([canon_feat, mask], axis=0).astype(np.float32)


def canonicalize_feature_batch(
    features_batch: np.ndarray,
    masks_batch: np.ndarray,
    config: Optional[CanonicalizationConfig] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Batch-process multiple feature frames for training or dataset pipelines.

    Args:
        features_batch: (N, 126) float array.
        masks_batch: (N, 2) float array.
        config: CanonicalizationConfig.

    Returns:
        Tuple of (N, 126) canonicalized features and (N, 2) masks.
    """
    N = features_batch.shape[0]
    out_features = np.zeros_like(features_batch, dtype=np.float32)

    for i in range(N):
        canon_f, _, _ = canonicalize_dual_hand_features(
            features_batch[i], masks_batch[i], config
        )
        out_features[i] = canon_f

    return out_features, masks_batch.copy()


# ==============================================================================
# 5. SYNTHETIC BENCHMARK & INVARIANCE VERIFICATION UTILITIES
# ==============================================================================

def create_synthetic_hand(
    pose_type: Literal["open_palm", "fist", "pointing", "two_fingers"] = "open_palm",
    scale: float = 1.0,
    translation: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    roll_deg: float = 0.0,
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
) -> np.ndarray:
    """Generate an anatomically structured synthetic 21-landmark hand for invariance tests.

    Coordinates are defined in standard image space:
    - Wrist is at base.
    - Fingers point in -Y direction (upwards).
    - Landmarks follow standard MediaPipe kinematic chain:
      MCP -> PIP -> DIP -> TIP for all 5 digits.

    Args:
        pose_type: Anatomical hand posture.
        scale: Multiplicative scale factor.
        translation: (dx, dy, dz) shift.
        roll_deg: In-plane rotation around Z axis in degrees.
        pitch_deg: Out-of-plane rotation around X axis.
        yaw_deg: Out-of-plane rotation around Y axis.

    Returns:
        (21, 3) float32 array of synthetic landmarks.
    """
    hand = np.zeros((NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK), dtype=np.float32)

    # 0: Wrist
    hand[WRIST_INDEX] = [0.0, 0.0, 0.0]

    # Metacarpal baseline positions (palm arch)
    # 1: Thumb CMC
    hand[THUMB_CMC_INDEX] = [-0.08, -0.06, 0.0]
    # 5: Index MCP
    hand[INDEX_MCP_INDEX] = [-0.06, -0.22, 0.0]
    # 9: Middle MCP
    hand[MIDDLE_MCP_INDEX] = [0.0, -0.25, 0.0]
    # 13: Ring MCP
    hand[RING_MCP_INDEX] = [0.05, -0.22, 0.0]
    # 17: Pinky MCP
    hand[PINKY_MCP_INDEX] = [0.09, -0.19, 0.0]

    # Digit articulations based on pose_type
    if pose_type == "open_palm":
        # All fingers extended straight upwards
        # Thumb: extended outwards
        hand[THUMB_MCP_INDEX] = [-0.13, -0.12, -0.02]
        hand[THUMB_IP_INDEX] = [-0.17, -0.17, -0.03]
        hand[THUMB_TIP_INDEX] = [-0.20, -0.22, -0.04]

        # Index
        hand[INDEX_PIP_INDEX] = [-0.065, -0.31, 0.0]
        hand[INDEX_DIP_INDEX] = [-0.07, -0.37, 0.0]
        hand[INDEX_TIP_INDEX] = [-0.075, -0.43, 0.0]

        # Middle
        hand[MIDDLE_PIP_INDEX] = [0.0, -0.35, 0.0]
        hand[MIDDLE_DIP_INDEX] = [0.0, -0.42, 0.0]
        hand[MIDDLE_TIP_INDEX] = [0.0, -0.48, 0.0]

        # Ring
        hand[RING_PIP_INDEX] = [0.055, -0.32, 0.0]
        hand[RING_DIP_INDEX] = [0.06, -0.38, 0.0]
        hand[RING_TIP_INDEX] = [0.065, -0.44, 0.0]

        # Pinky
        hand[PINKY_PIP_INDEX] = [0.095, -0.27, 0.0]
        hand[PINKY_DIP_INDEX] = [0.10, -0.32, 0.0]
        hand[PINKY_TIP_INDEX] = [0.105, -0.37, 0.0]

    elif pose_type == "fist":
        # All fingers curled tightly into the palm (positive Z is towards palm)
        # Thumb tucked over fingers
        hand[THUMB_MCP_INDEX] = [-0.10, -0.10, 0.02]
        hand[THUMB_IP_INDEX] = [-0.06, -0.14, 0.04]
        hand[THUMB_TIP_INDEX] = [-0.02, -0.16, 0.05]

        # Index curled
        hand[INDEX_PIP_INDEX] = [-0.06, -0.26, 0.04]
        hand[INDEX_DIP_INDEX] = [-0.06, -0.23, 0.06]
        hand[INDEX_TIP_INDEX] = [-0.05, -0.20, 0.05]

        # Middle curled
        hand[MIDDLE_PIP_INDEX] = [0.0, -0.29, 0.04]
        hand[MIDDLE_DIP_INDEX] = [0.0, -0.26, 0.06]
        hand[MIDDLE_TIP_INDEX] = [0.0, -0.23, 0.05]

        # Ring curled
        hand[RING_PIP_INDEX] = [0.05, -0.26, 0.04]
        hand[RING_DIP_INDEX] = [0.05, -0.23, 0.06]
        hand[RING_TIP_INDEX] = [0.05, -0.20, 0.05]

        # Pinky curled
        hand[PINKY_PIP_INDEX] = [0.09, -0.23, 0.04]
        hand[PINKY_DIP_INDEX] = [0.09, -0.20, 0.06]
        hand[PINKY_TIP_INDEX] = [0.08, -0.17, 0.05]

    elif pose_type == "pointing":
        # Index extended, others curled (like digit 1 or letter D)
        # Thumb curled
        hand[THUMB_MCP_INDEX] = [-0.10, -0.10, 0.02]
        hand[THUMB_IP_INDEX] = [-0.06, -0.14, 0.04]
        hand[THUMB_TIP_INDEX] = [-0.02, -0.16, 0.05]

        # Index extended
        hand[INDEX_PIP_INDEX] = [-0.065, -0.31, 0.0]
        hand[INDEX_DIP_INDEX] = [-0.07, -0.37, 0.0]
        hand[INDEX_TIP_INDEX] = [-0.075, -0.43, 0.0]

        # Middle curled
        hand[MIDDLE_PIP_INDEX] = [0.0, -0.29, 0.04]
        hand[MIDDLE_DIP_INDEX] = [0.0, -0.26, 0.06]
        hand[MIDDLE_TIP_INDEX] = [0.0, -0.23, 0.05]

        # Ring curled
        hand[RING_PIP_INDEX] = [0.05, -0.26, 0.04]
        hand[RING_DIP_INDEX] = [0.05, -0.23, 0.06]
        hand[RING_TIP_INDEX] = [0.05, -0.20, 0.05]

        # Pinky curled
        hand[PINKY_PIP_INDEX] = [0.09, -0.23, 0.04]
        hand[PINKY_DIP_INDEX] = [0.09, -0.20, 0.06]
        hand[PINKY_TIP_INDEX] = [0.08, -0.17, 0.05]

    elif pose_type == "two_fingers":
        # Index and Middle extended (like digit 2 or letter V)
        hand[THUMB_MCP_INDEX] = [-0.10, -0.10, 0.02]
        hand[THUMB_IP_INDEX] = [-0.06, -0.14, 0.04]
        hand[THUMB_TIP_INDEX] = [-0.02, -0.16, 0.05]

        # Index extended
        hand[INDEX_PIP_INDEX] = [-0.065, -0.31, 0.0]
        hand[INDEX_DIP_INDEX] = [-0.07, -0.37, 0.0]
        hand[INDEX_TIP_INDEX] = [-0.075, -0.43, 0.0]

        # Middle extended
        hand[MIDDLE_PIP_INDEX] = [0.0, -0.35, 0.0]
        hand[MIDDLE_DIP_INDEX] = [0.0, -0.42, 0.0]
        hand[MIDDLE_TIP_INDEX] = [0.0, -0.48, 0.0]

        # Ring curled
        hand[RING_PIP_INDEX] = [0.05, -0.26, 0.04]
        hand[RING_DIP_INDEX] = [0.05, -0.23, 0.06]
        hand[RING_TIP_INDEX] = [0.05, -0.20, 0.05]

        # Pinky curled
        hand[PINKY_PIP_INDEX] = [0.09, -0.23, 0.04]
        hand[PINKY_DIP_INDEX] = [0.09, -0.20, 0.06]
        hand[PINKY_TIP_INDEX] = [0.08, -0.17, 0.05]

    # Apply scaling
    scaled = hand * scale

    # Apply 3D Euler rotations (Roll, Pitch, Yaw)
    rad_roll = math.radians(roll_deg)
    rad_pitch = math.radians(pitch_deg)
    rad_yaw = math.radians(yaw_deg)

    # Rz (Roll in image plane)
    Rz = np.array([
        [math.cos(rad_roll), -math.sin(rad_roll), 0.0],
        [math.sin(rad_roll),  math.cos(rad_roll), 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)

    # Rx (Pitch)
    Rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, math.cos(rad_pitch), -math.sin(rad_pitch)],
        [0.0, math.sin(rad_pitch),  math.cos(rad_pitch)],
    ], dtype=np.float32)

    # Ry (Yaw)
    Ry = np.array([
        [math.cos(rad_yaw), 0.0, math.sin(rad_yaw)],
        [0.0, 1.0, 0.0],
        [-math.sin(rad_yaw), 0.0, math.cos(rad_yaw)],
    ], dtype=np.float32)

    R_total = Rz @ Ry @ Rx
    rotated = (scaled @ R_total.T).astype(np.float32)

    # Apply translation
    translated = rotated + np.array(translation, dtype=np.float32)
    return translated.astype(np.float32)


def compute_relative_finger_distance_matrix(landmarks_xyz: np.ndarray) -> np.ndarray:
    """Compute (21, 21) Euclidean distance matrix between all pairs of landmarks.

    This matrix is inherently rigid-body invariant: translation and rotation
    leave inter-point distances identical. Scale changes scale all distances uniformly.
    """
    diff = landmarks_xyz[:, np.newaxis, :] - landmarks_xyz[np.newaxis, :, :]
    return np.linalg.norm(diff, axis=-1)


def compute_normalized_shape_correlation(hand1: np.ndarray, hand2: np.ndarray) -> float:
    """Compute Pearson correlation of scale-normalized pairwise distance matrices.

    A value of 1.0 indicates exact geometric shape congruence regardless of
    initial translation, scale, or rotation.
    """
    d1 = compute_relative_finger_distance_matrix(hand1)
    d2 = compute_relative_finger_distance_matrix(hand2)

    s1 = d1 / (np.mean(d1) + 1e-8)
    s2 = d2 / (np.mean(d2) + 1e-8)

    v1 = s1.flatten()
    v2 = s2.flatten()

    c = np.corrcoef(v1, v2)[0, 1]
    return float(c)
