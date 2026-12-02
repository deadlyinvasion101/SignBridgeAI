"""Unit tests for TemporalDebouncer.

Validates:
1. Stability across consecutive inference windows.
2. Rejection of fluctuating predictions.
3. Rejection of low-confidence predictions.
4. Top-1 vs Top-2 margin thresholding.
5. Duplicate suppression for sustained/held gestures.
6. Re-arming after neutral cooldown to allow repeated identical signs.
7. Hard buffer reset.
8. Invalid / malformed frame input handling.
"""

import sys
from pathlib import Path
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from SignBridgeAI.src.inference.debouncer import TemporalDebouncer


def test_debouncer_stable_repeated_predictions():
    """Verify that k consecutive identical predictions trigger a confirmation."""
    debouncer = TemporalDebouncer(
        window_size=20,
        min_frames=5,
        step_interval=1,
        confidence_thresh=0.70,
        margin_thresh=0.20,
        stability_count=3,
    )

    # Feed dummy frames
    for _ in range(5):
        debouncer.add_frame_features(np.zeros(108, dtype=np.float32))

    top3 = [("Hello", 0.90), ("Good Morning", 0.05), ("Alright", 0.02)]

    # 1st prediction: Waiting
    s1 = debouncer.update_prediction("Hello", 0.90, top3)
    assert s1.status == "Waiting for stable sign"
    assert not s1.is_new_confirmation

    # 2nd prediction: Waiting
    s2 = debouncer.update_prediction("Hello", 0.92, top3)
    assert s2.status == "Waiting for stable sign"
    assert not s2.is_new_confirmation

    # 3rd prediction: Confirmed!
    s3 = debouncer.update_prediction("Hello", 0.91, top3)
    assert s3.status == "Confirmed"
    assert s3.confirmed_label == "Hello"
    assert s3.is_new_confirmation


def test_debouncer_fluctuating_predictions_rejected():
    """Alternating predictions must never be confirmed."""
    debouncer = TemporalDebouncer(stability_count=3, confidence_thresh=0.70)

    for label in ["Hello", "Thank you", "Hello", "Thank you"]:
        top3 = [(label, 0.85), ("Other", 0.10)]
        state = debouncer.update_prediction(label, 0.85, top3)
        assert state.status == "Waiting for stable sign"
        assert not state.is_new_confirmation


def test_debouncer_low_confidence_rejected():
    """Predictions below threshold must be rejected."""
    debouncer = TemporalDebouncer(confidence_thresh=0.80, stability_count=2)
    top3 = [("Happy", 0.65), ("Bad", 0.20)]

    for _ in range(5):
        state = debouncer.update_prediction("Happy", 0.65, top3)
        assert state.status == "Waiting for stable sign"
        assert not state.is_new_confirmation


def test_debouncer_margin_threshold_rejected():
    """Predictions with ambiguous margin (Top-1 ~ Top-2) must be rejected."""
    debouncer = TemporalDebouncer(
        confidence_thresh=0.50, margin_thresh=0.20, stability_count=2
    )
    # High confidence but tiny margin (0.51 - 0.47 = 0.04 < 0.20)
    top3 = [("Father", 0.51), ("Mother", 0.47)]

    for _ in range(5):
        state = debouncer.update_prediction("Father", 0.51, top3)
        assert state.status == "Waiting for stable sign"
        assert not state.is_new_confirmation


def test_debouncer_duplicate_suppression():
    """A held gesture must only trigger is_new_confirmation once."""
    debouncer = TemporalDebouncer(stability_count=2, confidence_thresh=0.70)
    top3 = [("Cold", 0.95), ("Hot", 0.02)]

    # Reach confirmation
    debouncer.update_prediction("Cold", 0.95, top3)
    s2 = debouncer.update_prediction("Cold", 0.95, top3)
    assert s2.is_new_confirmation
    assert s2.status == "Confirmed"

    # Continued holding: should NOT re-trigger is_new_confirmation
    s3 = debouncer.update_prediction("Cold", 0.95, top3)
    assert not s3.is_new_confirmation
    assert "Held" in s3.status


def test_debouncer_rearming_after_neutral():
    """After returning to neutral rest, the same sign can be confirmed again."""
    debouncer = TemporalDebouncer(
        stability_count=2, confidence_thresh=0.70, neutral_cooldown_frames=3
    )
    top3_cold = [("Cold", 0.95), ("Hot", 0.02)]
    top3_neutral = [("Uncertain", 0.30), ("Other", 0.25)]

    # 1. Confirm "Cold"
    debouncer.update_prediction("Cold", 0.95, top3_cold)
    s_first = debouncer.update_prediction("Cold", 0.95, top3_cold)
    assert s_first.is_new_confirmation

    # 2. Drop into neutral for 3+ frames
    for _ in range(4):
        debouncer.update_prediction("Uncertain", 0.30, top3_neutral)

    # 3. Sign "Cold" again: must confirm again!
    debouncer.update_prediction("Cold", 0.95, top3_cold)
    s_second = debouncer.update_prediction("Cold", 0.95, top3_cold)
    assert s_second.is_new_confirmation
    assert s_second.confirmed_label == "Cold"


def test_debouncer_reset():
    """Verify reset clears all buffers and counters."""
    debouncer = TemporalDebouncer()
    for _ in range(15):
        debouncer.add_frame_features(np.zeros(108, dtype=np.float32))
    debouncer.update_prediction("Hello", 0.99, [("Hello", 0.99)])

    debouncer.reset()
    assert len(debouncer.feature_buffer) == 0
    assert debouncer.frame_counter == 0
    assert debouncer.last_confirmed_sign is None
    assert debouncer.current_state.status == "Buffering..."


def test_debouncer_invalid_frame():
    """Malformed or None frame features must be safely ignored without throwing."""
    debouncer = TemporalDebouncer()
    assert not debouncer.add_frame_features(None)
    assert not debouncer.add_frame_features(np.zeros(50, dtype=np.float32))  # Wrong dim
    assert len(debouncer.feature_buffer) == 0
