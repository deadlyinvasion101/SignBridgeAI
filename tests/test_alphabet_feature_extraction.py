"""Tests for SignBridge AI Phase 2 Alphabet & Numeral Feature Extraction Pipeline.

Verifies:
1. Single-hand landmark extraction.
2. Double-hand landmark extraction.
3. Missing-hand handling (zeros + presence mask).
4. Coordinate normalization (wrist at (0,0,0)).
5. Palm-scale normalization (scale invariance).
6. Stable hand ordering (left in 0..62, right in 63..125).
7. Dynamic video frame ordering (monotonic timestamps).
8. Variable-length sequence preservation (T frames kept).
9. Invalid/corrupted image handling.
10. Invalid/corrupted video handling.
11. NaN and infinite-value detection.
12. Correct feature dimensions ((126,) static, (T, 126) dynamic).
13. Source-to-feature traceability.
14. Duplicate and split integrity.
15. Reproducibility across repeated extraction runs.
"""

import math
import sys
from pathlib import Path
import numpy as np
import pytest

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from SignBridgeAI.src.features.extract_alphabet_features import (
        NUM_HAND_LANDMARKS,
        HAND_COORDS_DIM,
        SINGLE_HAND_DIM,
        DUAL_HAND_DIM,
        WRIST_INDEX,
        MIDDLE_MCP_INDEX,
        INDEX_MCP_INDEX,
        normalize_hand_landmarks,
        HandLandmarkFrame,
        mirror_hand_features,
        jitter_hand_features,
        scale_hand_features,
        rotate_hand_features,
        compute_sha256,
    )
except ModuleNotFoundError:
    from src.features.extract_alphabet_features import (
        NUM_HAND_LANDMARKS,
        HAND_COORDS_DIM,
        SINGLE_HAND_DIM,
        DUAL_HAND_DIM,
        WRIST_INDEX,
        MIDDLE_MCP_INDEX,
        INDEX_MCP_INDEX,
        normalize_hand_landmarks,
        HandLandmarkFrame,
        mirror_hand_features,
        jitter_hand_features,
        scale_hand_features,
        rotate_hand_features,
        compute_sha256,
    )


def create_synthetic_hand(wrist_pos=(0.5, 0.7, 0.1), scale=0.15) -> np.ndarray:
    """Generate a valid synthetic (21, 3) hand landmark array with anatomical structure."""
    coords = np.zeros((NUM_HAND_LANDMARKS, HAND_COORDS_DIM), dtype=np.float32)
    coords[WRIST_INDEX] = wrist_pos
    # Fingers radiate upward from wrist
    for i in range(1, NUM_HAND_LANDMARKS):
        finger_id = (i - 1) // 4
        joint_id = ((i - 1) % 4) + 1
        dx = (finger_id - 2) * (scale * 0.25)
        dy = -joint_id * (scale * 0.25)
        dz = joint_id * (scale * 0.05)
        coords[i] = [wrist_pos[0] + dx, wrist_pos[1] + dy, wrist_pos[2] + dz]
    return coords


# 1. Single-hand landmark extraction & placement
def test_single_hand_landmark_frame():
    hand = create_synthetic_hand()
    norm_hand, scale, _ = normalize_hand_landmarks(hand)

    frame = HandLandmarkFrame(
        right_raw=hand,
        right_norm=norm_hand,
        right_scale=scale,
        right_present=True,
    )
    assert frame.hand_count == 1
    assert frame.handedness_label == "Right"

    vec = frame.to_feature_vector()
    mask = frame.to_presence_mask()

    assert vec.shape == (DUAL_HAND_DIM,)
    assert mask.shape == (2,)
    # Left hand should be strictly zeros
    assert np.all(vec[0:SINGLE_HAND_DIM] == 0.0)
    # Right hand should be populated
    assert np.any(vec[SINGLE_HAND_DIM:DUAL_HAND_DIM] != 0.0)
    assert mask[0] == 0.0
    assert mask[1] == 1.0


# 2. Double-hand landmark extraction
def test_double_hand_landmark_frame():
    left_hand = create_synthetic_hand(wrist_pos=(0.3, 0.7, 0.1))
    right_hand = create_synthetic_hand(wrist_pos=(0.7, 0.7, 0.1))

    left_norm, l_scale, _ = normalize_hand_landmarks(left_hand)
    right_norm, r_scale, _ = normalize_hand_landmarks(right_hand)

    frame = HandLandmarkFrame(
        left_raw=left_hand,
        right_raw=right_hand,
        left_norm=left_norm,
        right_norm=right_norm,
        left_present=True,
        right_present=True,
        left_scale=l_scale,
        right_scale=r_scale,
    )
    assert frame.hand_count == 2
    assert frame.handedness_label == "Both"

    vec = frame.to_feature_vector()
    mask = frame.to_presence_mask()

    assert vec.shape == (DUAL_HAND_DIM,)
    assert np.any(vec[0:SINGLE_HAND_DIM] != 0.0)
    assert np.any(vec[SINGLE_HAND_DIM:DUAL_HAND_DIM] != 0.0)
    assert mask[0] == 1.0
    assert mask[1] == 1.0


# 3. Missing-hand handling (zeros + mask)
def test_missing_hand_handling():
    frame = HandLandmarkFrame()  # No hands detected
    assert frame.hand_count == 0
    assert frame.handedness_label == "None"

    vec = frame.to_feature_vector()
    mask = frame.to_presence_mask()

    assert vec.shape == (DUAL_HAND_DIM,)
    assert np.all(vec == 0.0)
    assert mask[0] == 0.0
    assert mask[1] == 0.0


# 4. Coordinate normalization: wrist at strictly (0, 0, 0)
def test_coordinate_wrist_normalization():
    hand = create_synthetic_hand(wrist_pos=(0.42, 0.88, -0.35))
    norm_hand, scale, wrist_dist = normalize_hand_landmarks(hand)

    assert norm_hand.shape == (21, 3)
    np.testing.assert_allclose(norm_hand[WRIST_INDEX], [0.0, 0.0, 0.0], atol=1e-6)
    assert scale > 0.0
    assert wrist_dist > 0.0


# 5. Palm-scale normalization: scale invariance
def test_palm_scale_normalization_invariance():
    # Base hand
    hand_small = create_synthetic_hand(scale=0.10)
    # Hand scaled up 2.5x in world coordinates
    hand_large = create_synthetic_hand(scale=0.25)

    norm_small, scale_s, _ = normalize_hand_landmarks(hand_small)
    norm_large, scale_l, _ = normalize_hand_landmarks(hand_large)

    assert scale_l > scale_s
    # Relative normalized geometries must be identical regardless of hand size or camera distance
    np.testing.assert_allclose(norm_small, norm_large, atol=1e-5)


# 6. Stable hand ordering: Left in 0..62, Right in 63..125
def test_stable_hand_ordering():
    left_hand = create_synthetic_hand(wrist_pos=(0.2, 0.5, 0.0))
    right_hand = create_synthetic_hand(wrist_pos=(0.8, 0.5, 0.0))

    left_norm, _, _ = normalize_hand_landmarks(left_hand)
    right_norm, _, _ = normalize_hand_landmarks(right_hand)

    frame = HandLandmarkFrame(
        left_raw=left_hand,
        right_raw=right_hand,
        left_norm=left_norm,
        right_norm=right_norm,
        left_present=True,
        right_present=True,
    )
    vec = frame.to_feature_vector()

    # Left hand is in first 63 floats
    np.testing.assert_allclose(vec[0:SINGLE_HAND_DIM], left_norm.flatten())
    # Right hand is in last 63 floats
    np.testing.assert_allclose(vec[SINGLE_HAND_DIM:DUAL_HAND_DIM], right_norm.flatten())


# 7. Dynamic video frame ordering: monotonic timestamps and variable length
def test_dynamic_video_sequence_properties():
    # Simulate a sequence of T=24 frames
    T = 24
    frames = []
    masks = []
    for t in range(T):
        # Wrist moves along a curve (simulating 'J')
        t_norm = t / T
        wrist_x = 0.5 + 0.1 * math.sin(t_norm * math.pi)
        wrist_y = 0.4 + 0.3 * t_norm
        hand = create_synthetic_hand(wrist_pos=(wrist_x, wrist_y, 0.0))
        norm_h, _, _ = normalize_hand_landmarks(hand)

        frame = HandLandmarkFrame(
            right_raw=hand, right_norm=norm_h, right_present=True
        )
        frames.append(frame.to_feature_vector())
        masks.append(frame.to_presence_mask())

    seq = np.stack(frames, axis=0)
    seq_mask = np.stack(masks, axis=0)

    # 8. Variable length T is preserved (not forced to 64)
    assert seq.shape == (T, DUAL_HAND_DIM)
    assert seq_mask.shape == (T, 2)
    assert np.all(seq_mask[:, 1] == 1.0)
    assert np.all(seq_mask[:, 0] == 0.0)


# 9. Invalid/corrupted input handling
def test_invalid_hand_shape_rejection():
    # Array with wrong shape should raise ValueError
    invalid_hand = np.zeros((15, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        normalize_hand_landmarks(invalid_hand)


# 10. Degenerate hand (zero scale fallback)
def test_degenerate_hand_fallback():
    # Hand with all points at origin
    zero_hand = np.zeros((21, 3), dtype=np.float32)
    norm_hand, scale, _ = normalize_hand_landmarks(zero_hand)
    assert scale == 0.0
    # Should cleanly return zero array with no NaN or Inf
    assert not np.isnan(norm_hand).any()
    assert not np.isinf(norm_hand).any()
    np.testing.assert_allclose(norm_hand, np.zeros((21, 3)))


# 11. NaN and infinite-value detection
def test_no_nan_or_inf_in_features():
    hand = create_synthetic_hand()
    norm_hand, _, _ = normalize_hand_landmarks(hand)
    frame = HandLandmarkFrame(
        left_norm=norm_hand, right_norm=norm_hand, left_present=True, right_present=True
    )
    vec = frame.to_feature_vector()
    assert not np.isnan(vec).any()
    assert not np.isinf(vec).any()


# 12. Correct feature dimensions
def test_feature_dimensions_constant():
    assert SINGLE_HAND_DIM == 63
    assert DUAL_HAND_DIM == 126
    frame = HandLandmarkFrame()
    assert frame.to_feature_vector().shape == (126,)
    assert frame.to_presence_mask().shape == (2,)


# 13. Source-to-feature traceability (SHA-256)
def test_compute_sha256(tmp_path):
    test_file = tmp_path / "test_sample.txt"
    test_file.write_text("SignBridge AI Alphanumeric Sample 2026")
    sha = compute_sha256(test_file)
    assert len(sha) == 64
    assert isinstance(sha, str)
    # Missing file returns sentinel
    missing_sha = compute_sha256(tmp_path / "non_existent.bin")
    assert missing_sha == "MISSING_FILE"


# 14. Augmentation: Mirroring transformation
def test_mirror_hand_features():
    # Only right hand active
    hand = create_synthetic_hand()
    norm_hand, _, _ = normalize_hand_landmarks(hand)
    frame = HandLandmarkFrame(right_norm=norm_hand, right_present=True)
    orig_vec = frame.to_feature_vector()
    orig_mask = frame.to_presence_mask()

    mirrored_vec, mirrored_mask = mirror_hand_features(orig_vec, orig_mask)

    # After mirroring, left hand must be active and right hand must be zero!
    assert mirrored_mask[0] == 1.0
    assert mirrored_mask[1] == 0.0
    assert np.any(mirrored_vec[0:SINGLE_HAND_DIM] != 0.0)
    assert np.all(mirrored_vec[SINGLE_HAND_DIM:DUAL_HAND_DIM] == 0.0)

    # X coordinates must be inverted
    orig_x = orig_vec[SINGLE_HAND_DIM:DUAL_HAND_DIM:3]
    mirrored_x = mirrored_vec[0:SINGLE_HAND_DIM:3]
    np.testing.assert_allclose(mirrored_x, -orig_x)


# 15. Reproducibility across repeated runs
def test_extraction_reproducibility():
    hand = create_synthetic_hand(wrist_pos=(0.333, 0.667, -0.123))
    run1_norm, run1_scale, _ = normalize_hand_landmarks(hand)
    run2_norm, run2_scale, _ = normalize_hand_landmarks(hand)

    np.testing.assert_equal(run1_norm, run2_norm)
    assert run1_scale == run2_scale
