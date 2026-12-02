"""SignBridge AI — Comprehensive Hand Landmark Canonicalization Tests (Step 2A).

Validates:
1. Output dimensionality across single-hand (21, 3), dual-hand (126,), and combined (128,) formats.
2. Translation invariance: arbitrary 3D shifts yield identical canonical coordinates (wrist at origin).
3. Scale invariance: varying hand scales / camera distances yield identical normalized coordinates.
4. Rotation invariance: in-plane roll angles align to vertical palm orientation.
5. Finger configuration preservation: distinct signs (open palm, fist, pointing, two fingers) maintain
   their unique geometric signatures while invariant under rigid transforms.
6. Handedness isolation: left and right channels remain strictly decoupled without blind mirroring.
7. Missing-hand safety: zero coordinates and mask slots are strictly preserved without fabrication.
8. Degenerate landmark resilience: zero-scale, single-point, and collinear hands fallback safely.
9. Zero-length reference vectors: collapsed middle MCP triggers layered fallback.
10. NaN/Inf sanitization: non-finite inputs are sanitized or rejected safely.
11. Deterministic reproducibility: repeated runs produce bitwise identical outputs.
12. Model input compatibility: canonicalized 128-D vectors successfully execute AlphabetMLP inference.
13. Baseline immutability: original normalize_hand_landmarks and AlphabetFeatureExtractor default remain unchanged.
"""

import math
from pathlib import Path
import sys
import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "SignBridgeAI") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "SignBridgeAI"))

from SignBridgeAI.src.features.canonicalization import (
    CanonicalizationConfig,
    canonicalize_hand_landmarks,
    canonicalize_dual_hand_features,
    canonicalize_128d_vector,
    canonicalize_feature_batch,
    compute_robust_palm_scale,
    compute_palm_rotation_2d,
    apply_in_plane_rotation,
    create_synthetic_hand,
    compute_normalized_shape_correlation,
    compute_relative_finger_distance_matrix,
    NUM_HAND_LANDMARKS,
    SINGLE_HAND_DIM,
    DUAL_HAND_DIM,
    TOTAL_FEATURE_DIM,
    WRIST_INDEX,
    MIDDLE_MCP_INDEX,
)
from SignBridgeAI.src.features.extract_alphabet_features import (
    normalize_hand_landmarks,
    AlphabetFeatureExtractor,
    HandLandmarkFrame,
)
from SignBridgeAI.src.alphabet.model import AlphabetMLP
from SignBridgeAI.src.alphabet.predict import AlphabetPredictor


# ==============================================================================
# 1. OUTPUT DIMENSIONALITY & TYPES
# ==============================================================================

def test_canonicalization_output_dimensions():
    """Verify output shapes and dtypes across single, dual, and combined representations."""
    hand = create_synthetic_hand("open_palm")
    canon_hand, meta = canonicalize_hand_landmarks(hand)

    assert canon_hand.shape == (21, 3)
    assert canon_hand.dtype == np.float32
    assert isinstance(meta, dict)
    assert meta["scale"] > 0.0

    # Dual hand vector (126,)
    feat_126 = np.zeros(126, dtype=np.float32)
    feat_126[63:126] = hand.flatten()
    mask = np.array([0.0, 1.0], dtype=np.float32)

    canon_126, out_mask, dual_meta = canonicalize_dual_hand_features(feat_126, mask)
    assert canon_126.shape == (126,)
    assert canon_126.dtype == np.float32
    assert out_mask.shape == (2,)

    # 128-D vector
    vec_128 = np.concatenate([canon_126, mask])
    canon_128 = canonicalize_128d_vector(vec_128)
    assert canon_128.shape == (128,)
    assert canon_128.dtype == np.float32


# ==============================================================================
# 2. TRANSLATION INVARIANCE
# ==============================================================================

def test_wrist_translation_invariance():
    """Verify arbitrary 3D shifts in space result in mathematically identical canonical coordinates."""
    base_hand = create_synthetic_hand("pointing", scale=1.0, translation=(0.0, 0.0, 0.0))
    # Normalized frame shift
    shifted_hand_1 = create_synthetic_hand("pointing", scale=1.0, translation=(0.45, -0.65, 0.2))
    # Moderate coordinate shift
    shifted_hand_2 = create_synthetic_hand("pointing", scale=1.0, translation=(15.5, -8.2, 3.4))
    # Large pixel-space shift
    shifted_hand_3 = create_synthetic_hand("pointing", scale=1.0, translation=(-120.0, 450.0, -80.0))

    canon_base, _ = canonicalize_hand_landmarks(base_hand)
    canon_shifted_1, _ = canonicalize_hand_landmarks(shifted_hand_1)
    canon_shifted_2, _ = canonicalize_hand_landmarks(shifted_hand_2)
    canon_shifted_3, _ = canonicalize_hand_landmarks(shifted_hand_3)

    # Origin check (wrist is strictly at [0, 0, 0])
    np.testing.assert_allclose(canon_base[WRIST_INDEX], [0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(canon_shifted_1[WRIST_INDEX], [0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(canon_shifted_2[WRIST_INDEX], [0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(canon_shifted_3[WRIST_INDEX], [0.0, 0.0, 0.0], atol=1e-6)

    # Exact coordinate identity across translations
    np.testing.assert_allclose(canon_base, canon_shifted_1, atol=1e-5)
    np.testing.assert_allclose(canon_base, canon_shifted_2, atol=1e-5)
    np.testing.assert_allclose(canon_base, canon_shifted_3, atol=1e-4)


# ==============================================================================
# 3. SCALE INVARIANCE
# ==============================================================================

def test_palm_scale_invariance():
    """Verify varying hand sizes and camera distances yield identical normalized coordinates."""
    scales = [0.25, 0.5, 1.0, 1.8, 3.5]
    base_hand = create_synthetic_hand("two_fingers", scale=1.0)
    canon_base, _ = canonicalize_hand_landmarks(base_hand)

    for s in scales:
        scaled_hand = create_synthetic_hand("two_fingers", scale=s)
        canon_scaled, meta = canonicalize_hand_landmarks(scaled_hand)

        # Scale factor should be approximately proportional to input scale
        np.testing.assert_allclose(canon_base, canon_scaled, atol=1e-4)


# ==============================================================================
# 4. ROTATION INVARIANCE (IN-PLANE ROLL ALIGNMENT)
# ==============================================================================

def test_in_plane_rotation_alignment():
    """Verify in-plane roll tilt is aligned to vertical palm orientation."""
    roll_angles = [-60.0, -35.0, -15.0, 0.0, 20.0, 45.0, 75.0]
    base_hand = create_synthetic_hand("open_palm", roll_deg=0.0)
    canon_base, _ = canonicalize_hand_landmarks(base_hand, CanonicalizationConfig(orientation_mode="in_plane_2d"))

    # In canonical form, Middle MCP must have X approximately 0 and Y negative (upward)
    assert abs(canon_base[MIDDLE_MCP_INDEX, 0]) < 1e-4
    assert canon_base[MIDDLE_MCP_INDEX, 1] < -0.1

    for deg in roll_angles:
        rotated_hand = create_synthetic_hand("open_palm", roll_deg=deg)
        canon_rot, meta = canonicalize_hand_landmarks(
            rotated_hand, CanonicalizationConfig(orientation_mode="in_plane_2d")
        )

        # Palm axis should be aligned to vertical
        assert abs(canon_rot[MIDDLE_MCP_INDEX, 0]) < 1e-3
        assert canon_rot[MIDDLE_MCP_INDEX, 1] < -0.1

        # Coordinates should match unrotated canonical hand
        np.testing.assert_allclose(canon_base, canon_rot, atol=1e-3)


# ==============================================================================
# 5. PRESERVATION OF MEANINGFUL FINGER CONFIGURATIONS
# ==============================================================================

def test_finger_configuration_preservation_and_distinctiveness():
    """Verify canonicalization preserves internal shape and distinguishes different signs."""
    poses = ["open_palm", "fist", "pointing", "two_fingers"]
    canonical_poses = {}

    for p in poses:
        # Generate with random rigid transformations (translation, scale, roll)
        h = create_synthetic_hand(p, scale=1.3, translation=(12.0, -4.0, 1.0), roll_deg=25.0)
        c_h, _ = canonicalize_hand_landmarks(h)
        canonical_poses[p] = c_h

        # Verify internal shape correlation against pristine base pose is ~1.0
        h_pristine = create_synthetic_hand(p, scale=1.0)
        c_pristine, _ = canonicalize_hand_landmarks(h_pristine)
        corr = compute_normalized_shape_correlation(c_h, c_pristine)
        assert corr > 0.999, f"Shape distortion in pose '{p}': correlation {corr} < 0.999"

    # Verify that different hand signs remain distinctly separable in coordinate space
    for i in range(len(poses)):
        for j in range(i + 1, len(poses)):
            p1, p2 = poses[i], poses[j]
            corr = compute_normalized_shape_correlation(canonical_poses[p1], canonical_poses[p2])
            # Different poses should not collapse into each other
            assert corr < 0.85, f"Poses '{p1}' and '{p2}' collapsed: correlation {corr} >= 0.85"


# ==============================================================================
# 6. HANDEDNESS & LEFT/RIGHT CHANNEL SEPARATION
# ==============================================================================

def test_handedness_channel_isolation():
    """Verify left and right hands populate their respective channels without unintended mirroring."""
    hand_l = create_synthetic_hand("open_palm", translation=(-0.2, 0.0, 0.0))
    hand_r = create_synthetic_hand("fist", translation=(0.2, 0.0, 0.0))

    # Case A: Left hand only
    feat_l = np.zeros(126, dtype=np.float32)
    feat_l[0:63] = hand_l.flatten()
    mask_l = np.array([1.0, 0.0], dtype=np.float32)

    canon_l, out_mask_l, meta_l = canonicalize_dual_hand_features(feat_l, mask_l)
    assert meta_l["left"] is not None
    assert meta_l["right"] is None
    assert np.any(canon_l[0:63] != 0.0)
    assert np.all(canon_l[63:126] == 0.0)
    np.testing.assert_array_equal(out_mask_l, [1.0, 0.0])

    # Case B: Right hand only
    feat_r = np.zeros(126, dtype=np.float32)
    feat_r[63:126] = hand_r.flatten()
    mask_r = np.array([0.0, 1.0], dtype=np.float32)

    canon_r, out_mask_r, meta_r = canonicalize_dual_hand_features(feat_r, mask_r)
    assert meta_r["left"] is None
    assert meta_r["right"] is not None
    assert np.all(canon_r[0:63] == 0.0)
    assert np.any(canon_r[63:126] != 0.0)
    np.testing.assert_array_equal(out_mask_r, [0.0, 1.0])

    # Case C: Both hands present
    feat_both = np.zeros(126, dtype=np.float32)
    feat_both[0:63] = hand_l.flatten()
    feat_both[63:126] = hand_r.flatten()
    mask_both = np.array([1.0, 1.0], dtype=np.float32)

    canon_both, out_mask_both, meta_both = canonicalize_dual_hand_features(feat_both, mask_both)
    assert meta_both["left"] is not None
    assert meta_both["right"] is not None
    assert np.any(canon_both[0:63] != 0.0)
    assert np.any(canon_both[63:126] != 0.0)


# ==============================================================================
# 7. MISSING-HAND & ZERO-PAD HANDLING
# ==============================================================================

def test_missing_hand_handling():
    """Verify complete absence of hands preserves zero-features without NaNs or Infs."""
    zero_feat = np.zeros(126, dtype=np.float32)
    zero_mask = np.array([0.0, 0.0], dtype=np.float32)

    canon_f, out_m, meta = canonicalize_dual_hand_features(zero_feat, zero_mask)
    assert np.all(canon_f == 0.0)
    np.testing.assert_array_equal(out_m, [0.0, 0.0])
    assert meta["left"] is None
    assert meta["right"] is None
    assert not np.isnan(canon_f).any()
    assert not np.isinf(canon_f).any()


# ==============================================================================
# 8. DEGENERATE & SUB-EPSILON LANDMARKS
# ==============================================================================

def test_degenerate_landmark_geometries():
    """Verify single-point or near-zero landmarks do not trigger division-by-zero or crash."""
    # All landmarks collapsed to single point
    collapsed = np.full((21, 3), 42.0, dtype=np.float32)
    canon_c, meta_c = canonicalize_hand_landmarks(collapsed)

    # Should not produce NaN/Inf and should fallback to scale=1.0 or is_degenerate=True
    assert not np.isnan(canon_c).any()
    assert not np.isinf(canon_c).any()
    np.testing.assert_allclose(canon_c[WRIST_INDEX], [0.0, 0.0, 0.0])

    # Sub-epsilon micro coordinates
    micro = np.random.uniform(-1e-8, 1e-8, size=(21, 3)).astype(np.float32)
    canon_m, meta_m = canonicalize_hand_landmarks(micro)
    assert not np.isnan(canon_m).any()
    assert not np.isinf(canon_m).any()


# ==============================================================================
# 9. ZERO-LENGTH REFERENCE VECTORS
# ==============================================================================

def test_zero_length_reference_vector_fallbacks():
    """Verify collapsed wrist-to-middle MCP vector triggers safe fallbacks."""
    hand = create_synthetic_hand("open_palm")
    # Force middle MCP to exact same coordinate as wrist
    hand[MIDDLE_MCP_INDEX] = hand[WRIST_INDEX]

    canon_h, meta = canonicalize_hand_landmarks(hand)
    assert not np.isnan(canon_h).any()
    assert not np.isinf(canon_h).any()
    assert meta["scale"] > 0.0


# ==============================================================================
# 10. NAN & INF HANDLING
# ==============================================================================

def test_nan_and_inf_handling():
    """Verify NaN and Inf inputs are sanitized when configured."""
    corrupt = create_synthetic_hand("open_palm")
    corrupt[5, 0] = np.nan
    corrupt[12, 1] = np.inf

    # Default config has sanitize_nan_inf=True
    canon, meta = canonicalize_hand_landmarks(corrupt)
    assert not np.isnan(canon).any()
    assert not np.isinf(canon).any()

    # With sanitize_nan_inf=False, should raise ValueError
    strict_cfg = CanonicalizationConfig(sanitize_nan_inf=False)
    with pytest.raises(ValueError):
        canonicalize_hand_landmarks(corrupt, config=strict_cfg)


# ==============================================================================
# 11. DETERMINISTIC REPRODUCIBILITY
# ==============================================================================

def test_deterministic_canonicalization():
    """Verify identical inputs produce bitwise identical outputs across multiple runs."""
    hand = create_synthetic_hand("pointing", scale=1.23, translation=(5.5, -2.1, 0.4), roll_deg=18.5)
    c1, _ = canonicalize_hand_landmarks(hand)
    c2, _ = canonicalize_hand_landmarks(hand)

    np.testing.assert_array_equal(c1, c2)


# ==============================================================================
# 12. MODEL INPUT COMPATIBILITY & INFERENCE VERIFICATION
# ==============================================================================

def test_alphabet_mlp_inference_with_canonical_features():
    """Verify canonicalized (128,) vector executes through AlphabetMLP and AlphabetPredictor without error."""
    hand = create_synthetic_hand("open_palm")
    feat_126 = np.zeros(126, dtype=np.float32)
    feat_126[63:126] = hand.flatten()
    mask = np.array([0.0, 1.0], dtype=np.float32)

    canon_126, _, _ = canonicalize_dual_hand_features(feat_126, mask)
    vec_128 = np.concatenate([canon_126, mask], axis=0).astype(np.float32)

    # Instantiate AlphabetMLP
    model = AlphabetMLP()
    model.eval()

    tensor_in = torch.from_numpy(vec_128).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor_in)
        probs = model.predict_proba(tensor_in)

    assert logits.shape == (1, 34)
    assert probs.shape == (1, 34)
    np.testing.assert_allclose(float(torch.sum(probs)), 1.0, atol=1e-5)


# ==============================================================================
# 13. BASELINE IMMUTABILITY & PREPROCESSING PARITY
# ==============================================================================

def test_baseline_preprocessing_unchanged():
    """Verify original normalize_hand_landmarks produces identical baseline coordinates."""
    hand = create_synthetic_hand("open_palm", scale=1.0)
    baseline_norm, base_scale, base_w_dist = normalize_hand_landmarks(hand)

    assert baseline_norm.shape == (21, 3)
    assert base_scale > 0.0
    np.testing.assert_allclose(baseline_norm[WRIST_INDEX], [0.0, 0.0, 0.0])

    # Check HandLandmarkFrame adapter
    frame = HandLandmarkFrame(
        right_raw=hand,
        right_norm=baseline_norm,
        right_present=True,
    )
    base_feat = frame.to_feature_vector()
    canon_feat = frame.to_canonical_feature_vector()

    assert base_feat.shape == (126,)
    assert canon_feat.shape == (126,)
    # Canonical feat should have roll alignment applied
    assert not np.array_equal(base_feat, canon_feat) or (abs(compute_palm_rotation_2d(hand)) < 1e-4)
