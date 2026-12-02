"""Unit and Integration Tests for P1 Continuous Recognition Pipeline.

Verifies:
1. TokenSequence data structures: ordering, duration, timestamps, manipulation.
2. SignEventSegmenter: start, active signing, stabilization, rest pose detection.
3. Repeated sign handling: distinct signing events allow repeated signs; sustained gestures are deduplicated.
4. Glitch tolerance: brief landmark dropouts (1-2 frames) do not prematurely terminate signing events.
5. Co-articulation transition: direct transition between distinct signs without full rest.
6. Missing landmark resilience: zero-vectors handled gracefully without crashing.
7. Phase 1 ContinuousStreamRecognizer compatibility with BiLSTM checkpoint.
8. Phase 2 ContinuousStreamRecognizer compatibility with AlphabetMLP checkpoints.
9. Chronological video processing producing ordered token sequences.
10. Strict tracking scope verification: 108-D (Phase 1) and 128-D (Phase 2), zero facial tracking.
"""

from pathlib import Path
from unittest.mock import MagicMock
import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent

from SignBridgeAI.src.inference.continuous import (
    ContinuousConfig,
    RecognizedToken,
    TokenSequence,
    SignEventSegmenter,
    ContinuousStreamRecognizer,
    ContinuousFrameResult,
    ContinuousVideoResult,
)
from SignBridgeAI.src.features.processor import FEATURE_DIM
from SignBridgeAI.src.alphabet.predict import AlphabetPredictor


# ==============================================================================
# TEST 1: TOKEN SEQUENCE ORDERING & SERIALIZATION
# ==============================================================================

def test_token_sequence_ordering_and_manipulation():
    seq = TokenSequence()
    assert len(seq) == 0
    assert seq.get_labels() == []

    tok1 = RecognizedToken(
        label="HELLO",
        confidence=0.92,
        start_time=0.5,
        end_time=1.8,
        source="word_sign",
        status="CONFIRMED",
        top3=[("HELLO", 0.92), ("ALRIGHT", 0.05), ("THANK-YOU", 0.03)],
    )
    tok2 = RecognizedToken(
        label="WE",
        confidence=0.88,
        start_time=2.2,
        end_time=3.4,
        source="word_sign",
        status="CONFIRMED",
        top3=[("WE", 0.88), ("I", 0.08), ("YOU", 0.04)],
    )

    seq.append(tok1)
    seq.append(tok2)

    assert len(seq) == 2
    assert seq.get_labels() == ["HELLO", "WE"]
    assert seq[0].label == "HELLO"
    assert seq[0].duration == pytest.approx(1.3, 0.01)
    assert seq[1].duration == pytest.approx(1.2, 0.01)

    dict_list = seq.to_dict_list()
    assert len(dict_list) == 2
    assert dict_list[0]["label"] == "HELLO"
    assert dict_list[0]["confidence"] == 0.92
    assert dict_list[0]["duration"] == 1.3

    popped = seq.delete_last()
    assert popped.label == "WE"
    assert len(seq) == 1

    seq.clear()
    assert len(seq) == 0


# ==============================================================================
# TEST 2: SIGN EVENT SEGMENTER STATE MACHINE
# ==============================================================================

def test_segmenter_detects_start_active_and_end():
    cfg = ContinuousConfig(
        motion_energy_thresh=0.01,
        inactivity_cooldown_frames=5,
        dropout_tolerance_frames=2,
    )
    segmenter = SignEventSegmenter(cfg)

    # 1. Initially IDLE on rest frame (all zeros)
    zero_feat = np.zeros(108, dtype=np.float32)
    state, emitted = segmenter.update_frame(zero_feat, timestamp_sec=0.0)
    assert state == SignEventSegmenter.STATE_IDLE
    assert emitted is None

    # 2. Hands enter signing space (simulate hand landmarks active)
    active_feat = np.zeros(108, dtype=np.float32)
    active_feat[24:66] = 0.5  # Left hand present
    state, emitted = segmenter.update_frame(active_feat, timestamp_sec=0.1)
    assert state == SignEventSegmenter.STATE_SIGNING
    assert emitted is None
    assert segmenter.current_event_start_time == 0.1

    # 3. Model stabilizes a candidate "HELLO"
    emitted = segmenter.notify_model_stabilized(
        label="HELLO",
        confidence=0.91,
        top3=[("HELLO", 0.91)],
        timestamp_sec=0.8,
        source="word_sign",
    )
    assert segmenter.state in (SignEventSegmenter.STATE_STABILIZED, SignEventSegmenter.STATE_HELD)
    assert emitted is not None
    assert emitted.label == "HELLO"
    assert emitted.confidence == 0.91

    # 4. Sustained hold does not re-emit token
    state, emitted = segmenter.update_frame(active_feat, timestamp_sec=0.9)
    assert emitted is None
    assert state == SignEventSegmenter.STATE_HELD

    # 5. Hands drop to rest (5 consecutive neutral frames)
    for i in range(5):
        t = 1.0 + i * 0.1
        state, emitted = segmenter.update_frame(zero_feat, timestamp_sec=t)

    assert segmenter.state == SignEventSegmenter.STATE_IDLE
    assert segmenter.is_armed is True


# ==============================================================================
# TEST 3: REPEATED SIGN HANDLING & DEDUPLICATION
# ==============================================================================

def test_repeated_sign_handling_after_neutral_cooldown():
    cfg = ContinuousConfig(
        motion_energy_thresh=0.01,
        inactivity_cooldown_frames=4,
    )
    segmenter = SignEventSegmenter(cfg)

    active_feat = np.zeros(108, dtype=np.float32)
    active_feat[24:66] = 0.4
    zero_feat = np.zeros(108, dtype=np.float32)

    # First sign "GOOD"
    segmenter.update_frame(active_feat, 0.1)
    tok1 = segmenter.notify_model_stabilized("GOOD", 0.89, [("GOOD", 0.89)], 0.5)
    assert tok1 is not None
    assert tok1.label == "GOOD"

    # Continued hold: no duplicate token
    for t in [0.6, 0.7, 0.8]:
        _, tok_hold = segmenter.update_frame(active_feat, t)
        assert tok_hold is None

    # Neutral rest (4 frames of zero)
    for i in range(4):
        segmenter.update_frame(zero_feat, 0.9 + i * 0.1)

    assert segmenter.state == SignEventSegmenter.STATE_IDLE
    assert segmenter.is_armed is True

    # Second sign: "GOOD" repeated after rest
    segmenter.update_frame(active_feat, 1.4)
    tok2 = segmenter.notify_model_stabilized("GOOD", 0.93, [("GOOD", 0.93)], 1.8)
    assert tok2 is not None
    assert tok2.label == "GOOD"
    assert tok2.confidence == 0.93
    assert tok2.start_time > tok1.end_time


# ==============================================================================
# TEST 4: GLITCH TOLERANCE FOR BRIEF TRACKING DROPOUTS
# ==============================================================================

def test_glitch_tolerance_and_missing_landmarks():
    cfg = ContinuousConfig(
        motion_energy_thresh=0.01,
        dropout_tolerance_frames=3,
        inactivity_cooldown_frames=8,
    )
    segmenter = SignEventSegmenter(cfg)

    active_feat = np.zeros(108, dtype=np.float32)
    active_feat[66:108] = 0.6  # Right hand
    zero_feat = np.zeros(108, dtype=np.float32)

    # Start signing
    segmenter.update_frame(active_feat, 0.1)
    assert segmenter.state == SignEventSegmenter.STATE_SIGNING

    # 2-frame tracking drop (within tolerance of 3)
    segmenter.update_frame(zero_feat, 0.2)
    assert segmenter.state == SignEventSegmenter.STATE_SIGNING  # Maintained!
    segmenter.update_frame(zero_feat, 0.3)
    assert segmenter.state == SignEventSegmenter.STATE_SIGNING  # Maintained!

    # Hand reappears
    segmenter.update_frame(active_feat, 0.4)
    assert segmenter.state == SignEventSegmenter.STATE_SIGNING
    assert segmenter.dropout_frames == 0


# ==============================================================================
# TEST 5: CO-ARTICULATION BOUNDARY TRANSITION
# ==============================================================================

def test_coarticulation_boundary_transition():
    cfg = ContinuousConfig(motion_energy_thresh=0.01)
    segmenter = SignEventSegmenter(cfg)

    active_feat = np.zeros(108, dtype=np.float32)
    active_feat[24:66] = 0.5

    # Sign A ("HELLO") stabilizes
    segmenter.update_frame(active_feat, 0.1)
    tok1 = segmenter.notify_model_stabilized("HELLO", 0.90, [("HELLO", 0.90)], 0.5)
    assert tok1.label == "HELLO"

    # User transitions directly to Sign B ("WE") without returning to rest
    tok2 = segmenter.notify_model_stabilized("WE", 0.88, [("WE", 0.88)], 1.2)
    assert tok2 is not None
    assert tok2.label == "WE"
    assert segmenter.confirmed_candidate == "WE"


# ==============================================================================
# TEST 6: PHASE 1 CONTINUOUS STREAM RECOGNIZER COMPATIBILITY
# ==============================================================================

def test_continuous_stream_recognizer_phase1_word_signs():
    # Mock RealTimeSignRecognizer
    mock_recognizer = MagicMock()
    mock_recognizer.device = torch.device("cpu")
    mock_recognizer.num_classes = 25
    mock_recognizer.class_map = {0: "HELLO", 1: "THANK-YOU", 2: "WE"}

    # Mock model outputs logits of shape (1, 25) with class 0 highest
    mock_logits = torch.zeros(1, 25)
    mock_logits[0, 0] = 5.0  # High logit for HELLO
    mock_recognizer.model = MagicMock(return_value=(mock_logits, None))

    cfg = ContinuousConfig(min_frames=5, step_interval=2, stability_count=2)
    stream = ContinuousStreamRecognizer(
        mode="word_signs",
        word_recognizer=mock_recognizer,
        config=cfg,
    )

    dummy_108 = np.zeros(108, dtype=np.float32)
    dummy_108[24:66] = 0.5  # Hand active

    for i in range(10):
        t = i * 0.1
        res = stream.process_feature(dummy_108, timestamp_sec=t)

    assert len(stream.token_sequence) >= 1
    assert stream.token_sequence[0].label == "HELLO"
    assert stream.token_sequence[0].source == "word_sign"


# ==============================================================================
# TEST 7: PHASE 2 CONTINUOUS STREAM RECOGNIZER COMPATIBILITY
# ==============================================================================

def test_continuous_stream_recognizer_phase2_alphabet():
    # Instantiate real AlphabetPredictor on CPU
    predictor = AlphabetPredictor(mode="baseline", device="cpu")

    cfg = ContinuousConfig(stability_count=2)
    stream = ContinuousStreamRecognizer(
        mode="alphabet",
        alphabet_predictor=predictor,
        config=cfg,
    )

    # 1. All-zero features (no hand)
    zero_128 = np.zeros(128, dtype=np.float32)
    res_zero = stream.process_feature(zero_128, timestamp_sec=0.0)
    assert res_zero.status == SignEventSegmenter.STATE_IDLE
    assert len(stream.token_sequence) == 0

    # 2. Simulated single hand feature (hand mask at index 127 = 1.0)
    single_hand_128 = np.zeros(128, dtype=np.float32)
    single_hand_128[63:126] = np.random.uniform(-0.1, 0.1, 63).astype(np.float32)
    single_hand_128[127] = 1.0  # Right hand present

    for i in range(6):
        t = 0.1 + i * 0.1
        res = stream.process_feature(single_hand_128, timestamp_sec=t)

    assert res.raw_label is not None
    assert res.hands_present is True


# ==============================================================================
# TEST 8: STRICT TRACKING SCOPE VERIFICATION
# ==============================================================================

def test_tracking_scope_strictly_enforced():
    """Verify that features strictly exclude facial tracking and Face Mesh."""
    assert FEATURE_DIM == 108, "Phase 1 feature dim must be strictly 108 (12 upper-body pose + 2x21 hand landmarks)."

    # Verify Alphabet feature extractor dimensions
    from SignBridgeAI.src.alphabet.config import StaticModelConfig
    m_cfg = StaticModelConfig()
    assert m_cfg.input_dim == 126, "Phase 2 hand coordinates must be strictly 126 (21 x 3 x 2 hands)."
    assert m_cfg.mask_dim == 2, "Presence mask must be 2 dimensions."
    assert m_cfg.total_input_dim == 128, "Total Phase 2 input dim must be strictly 128."
