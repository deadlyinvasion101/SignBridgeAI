"""Unit tests for SignBridge AI Feature Preprocessing and Extraction.

Validates:
1. Part normalization to [-1, 1] range and handling of zero/missing parts.
2. 108-D frame feature vector construction.
3. Temporal resampling to fixed 64-frame sequences.
"""

import sys
from pathlib import Path
import numpy as np
import pytest

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from SignBridgeAI.src.features.processor import (
    FEATURE_DIM,
    NUM_HAND_POINTS,
    NUM_POSE_POINTS,
    build_frame_features,
    normalize_part,
    resample_sequence,
)


def test_normalize_part_bounding():
    """Verify points are scaled to [-1, 1] across both axes."""
    pts = np.array([
        [10.0, 50.0],
        [30.0, 150.0],
        [20.0, 100.0],
    ], dtype=np.float32)

    norm = normalize_part(pts)
    assert norm.shape == (3, 2)
    assert np.isclose(norm[:, 0].min(), -1.0)
    assert np.isclose(norm[:, 0].max(), 1.0)
    assert np.isclose(norm[:, 1].min(), -1.0)
    assert np.isclose(norm[:, 1].max(), 1.0)


def test_normalize_part_missing_or_zeros():
    """Missing or undetected landmarks must remain all zeros."""
    assert normalize_part(None).shape == (0, 2)

    zeros = np.zeros((21, 2), dtype=np.float32)
    norm = normalize_part(zeros)
    assert np.all(norm == 0.0)


def test_build_frame_features_dimension():
    """Frame feature vector must be exactly 108 floats."""
    pose = np.random.uniform(0, 100, (NUM_POSE_POINTS, 2)).astype(np.float32)
    lh = np.random.uniform(0, 100, (NUM_HAND_POINTS, 2)).astype(np.float32)
    rh = np.random.uniform(0, 100, (NUM_HAND_POINTS, 2)).astype(np.float32)

    feat = build_frame_features(pose, lh, rh)
    assert feat.shape == (FEATURE_DIM,)
    assert feat.dtype == np.float32
    assert FEATURE_DIM == 108


def test_build_frame_features_partial_detection():
    """If left hand is missing, its 42 values must be zeros while pose/rh are populated."""
    pose = np.ones((NUM_POSE_POINTS, 2), dtype=np.float32) * 50.0
    rh = np.random.uniform(10, 90, (NUM_HAND_POINTS, 2)).astype(np.float32)

    feat = build_frame_features(pose, left_hand=None, right_hand=rh)
    assert feat.shape == (108,)
    # Pose: 0..24, LH: 24..66, RH: 66..108
    lh_features = feat[24:66]
    assert np.all(lh_features == 0.0)


def test_resample_sequence_expansion_and_compression():
    """Resampling must always return shape (64, 108)."""
    # Test short sequence (compression / expansion: 30 -> 64)
    short_seq = np.random.randn(30, FEATURE_DIM).astype(np.float32)
    res_short = resample_sequence(short_seq, target_len=64)
    assert res_short.shape == (64, FEATURE_DIM)

    # Test long sequence (downsampling: 100 -> 64)
    long_seq = np.random.randn(100, FEATURE_DIM).astype(np.float32)
    res_long = resample_sequence(long_seq, target_len=64)
    assert res_long.shape == (64, FEATURE_DIM)

    # Test identical length (64 -> 64)
    exact_seq = np.random.randn(64, FEATURE_DIM).astype(np.float32)
    res_exact = resample_sequence(exact_seq, target_len=64)
    assert res_exact.shape == (64, FEATURE_DIM)
