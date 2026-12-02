"""Comprehensive automated unit and regression tests for Phase 2 Step 4:
Guarded Alphabet Inference Engine, Numeral Label Semantics, and Live Translate Integration.
"""

import hashlib
from pathlib import Path
import sys
import numpy as np
import pytest
import torch

_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parent
_WORKSPACE_ROOT = _PROJECT_ROOT.parent

for _p in [str(_WORKSPACE_ROOT), str(_PROJECT_ROOT)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from SignBridgeAI.src.alphabet.labels import (
    STATIC_CLASSES,
    DYNAMIC_CLASSES,
    NUM_STATIC_CLASSES,
    label_to_static_index,
    static_index_to_label,
    is_static_class,
    is_dynamic_class,
    is_unsupported_class,
    get_unsupported_reason,
    canonicalize_label,
)
from SignBridgeAI.src.alphabet.predict import (
    AlphabetPredictor,
    AlphabetConsensusFilter,
    CharacterAccumulator,
    PredictionResult,
    DynamicPredictionResult,
)


# ==============================================================================
# TEST 1: CORRECT 10 VS 0 LABEL MAPPING (PART 2)
# ==============================================================================
def test_correct_10_vs_0_label_mapping():
    """Verify that source label 10 maps to '10' and index 0, never digit 0."""
    # Index 0 in the checkpoint output layer corresponds to number 10
    assert static_index_to_label(0) == "10"
    assert label_to_static_index("10") == 0

    # Aliases
    assert canonicalize_label("10") == "10"
    assert canonicalize_label("ten") == "10"
    assert canonicalize_label("TEN") == "10"

    # Digits 1-9 retain indices 1-9
    for i in range(1, 10):
        digit_str = str(i)
        assert static_index_to_label(i) == digit_str
        assert label_to_static_index(digit_str) == i


# ==============================================================================
# TEST 2: UNSUPPORTED DIGIT-ZERO RESPONSE (PART 2)
# ==============================================================================
def test_unsupported_digit_zero_response():
    """Verify that digit 0 is explicitly marked as unsupported with clear justification."""
    assert is_unsupported_class("0") is True
    assert is_unsupported_class("zero") is True
    assert is_static_class("0") is False

    reason = get_unsupported_reason("0")
    assert "unsupported" in reason.lower()
    assert "1 through 10" in reason or "1-10" in reason

    with pytest.raises(KeyError) as exc_info:
        label_to_static_index("0")
    assert "unsupported" in str(exc_info.value).lower()


# ==============================================================================
# TEST 3: NO-HAND INPUT SUPPRESSION (GUARD A)
# ==============================================================================
def test_no_hand_input_suppression():
    """Verify that presence_mask.sum() == 0 returns explicit NO_HAND without invoking MLP."""
    predictor = AlphabetPredictor(device="cpu")

    zero_feat = np.zeros(126, dtype=np.float32)
    zero_mask = np.array([0.0, 0.0], dtype=np.float32)

    res = predictor.predict_static(zero_feat, zero_mask)
    assert res.status == "NO_HAND"
    assert res.label is None
    assert res.score == 0.0
    assert res.is_valid is False
    assert res.is_confident is False
    assert len(res.top3) == 0


# ==============================================================================
# TEST 4: INVALID FEATURE DIMENSIONS (GUARD B)
# ==============================================================================
def test_invalid_feature_dimensions():
    """Verify that dimension mismatches are cleanly rejected without throwing exceptions."""
    predictor = AlphabetPredictor(device="cpu")

    # Wrong feature dimension
    wrong_feat = np.zeros(108, dtype=np.float32)
    res_wrong = predictor.predict_static(wrong_feat, np.array([0.0, 1.0], dtype=np.float32))
    assert res_wrong.status == "INVALID_INPUT"
    assert res_wrong.is_valid is False

    # Wrong mask dimension
    valid_feat = np.random.randn(126).astype(np.float32)
    wrong_mask = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    res_mask = predictor.predict_static(valid_feat, wrong_mask)
    assert res_mask.status == "INVALID_INPUT"
    assert res_mask.is_valid is False


# ==============================================================================
# TEST 5: NAN AND INF REJECTION (GUARD B)
# ==============================================================================
def test_nan_inf_rejection():
    """Verify that NaN or infinite values in features or mask are rejected."""
    predictor = AlphabetPredictor(device="cpu")

    nan_feat = np.random.randn(126).astype(np.float32)
    nan_feat[10] = np.nan
    res_nan = predictor.predict_static(nan_feat, np.array([0.0, 1.0], dtype=np.float32))
    assert res_nan.status == "INVALID_INPUT"
    assert "nan" in res_nan.reason.lower()

    inf_feat = np.random.randn(126).astype(np.float32)
    inf_feat[20] = np.inf
    res_inf = predictor.predict_static(inf_feat, np.array([0.0, 1.0], dtype=np.float32))
    assert res_inf.status == "INVALID_INPUT"
    assert "infinite" in res_inf.reason.lower()


# ==============================================================================
# TEST 6: LOW-SCORE REJECTION (GUARD C)
# ==============================================================================
def test_low_score_rejection():
    """Verify that predictions below the configurable threshold are marked LOW_CONFIDENCE."""
    predictor = AlphabetPredictor(device="cpu")

    dummy_feat = np.random.uniform(-0.2, 0.2, 126).astype(np.float32)
    dummy_mask = np.array([0.0, 1.0], dtype=np.float32)

    # Force threshold higher than any possible single score
    res_low = predictor.predict_static(dummy_feat, dummy_mask, threshold=0.999)
    assert res_low.is_valid is True
    assert res_low.is_confident is False
    assert res_low.status == "LOW_CONFIDENCE"
    assert "below threshold" in res_low.reason.lower()


# ==============================================================================
# TEST 7: TOP-3 CANDIDATE ORDERING (GUARD D)
# ==============================================================================
def test_top3_candidate_ordering():
    """Verify that Top-3 candidate predictions are returned in descending score order."""
    predictor = AlphabetPredictor(device="cpu")

    dummy_feat = np.random.uniform(-0.2, 0.2, 126).astype(np.float32)
    dummy_mask = np.array([0.0, 1.0], dtype=np.float32)

    res = predictor.predict_static(dummy_feat, dummy_mask, top_k=3)
    assert len(res.top3) == 3
    assert res.top3[0][1] >= res.top3[1][1] >= res.top3[2][1]
    for lbl, sc in res.top3:
        assert lbl in STATIC_CLASSES
        assert 0.0 <= sc <= 1.0


# ==============================================================================
# TEST 8: FIVE-FRAME CONSENSUS WINDOW (GUARD E)
# ==============================================================================
def test_five_frame_consensus():
    """Verify that a 5-frame sliding window buffers predictions and reports stabilizing."""
    filt = AlphabetConsensusFilter(window_size=5, agreement_threshold=4)

    res_a = PredictionResult(status="SUCCESS", label="B", score=0.82, is_valid=True, is_confident=True)

    # 1 to 3 frames should not trigger consensus
    for _ in range(3):
        cand, sc, status = filt.update(res_a)
        assert cand is None
        assert status == "STABILIZING"


# ==============================================================================
# TEST 9: FOUR-OUT-OF-FIVE ACCEPTANCE (GUARD E)
# ==============================================================================
def test_four_out_of_five_acceptance():
    """Verify that 4 matching predictions in the 5-frame window triggers STABLE status."""
    filt = AlphabetConsensusFilter(window_size=5, agreement_threshold=4)

    res_a = PredictionResult(status="SUCCESS", label="C", score=0.85, is_valid=True, is_confident=True)
    res_b = PredictionResult(status="SUCCESS", label="D", score=0.70, is_valid=True, is_confident=True)

    # 3 frames of C + 1 frame of D + 1 frame of C = 4 C's out of 5!
    filt.update(res_a)
    filt.update(res_a)
    filt.update(res_a)
    filt.update(res_b)
    cand, sc, status = filt.update(res_a)

    assert cand == "C"
    assert status == "STABLE"
    assert sc > 0.80


# ==============================================================================
# TEST 10: REJECTED PREDICTION HANDLING (GUARD E)
# ==============================================================================
def test_rejected_prediction_handling():
    """Verify that NO_HAND and INVALID_INPUT frames do not pollute consensus window."""
    filt = AlphabetConsensusFilter(window_size=5, agreement_threshold=4)

    res_nohand = PredictionResult(status="NO_HAND", label=None, is_valid=False)

    cand, sc, status = filt.update(res_nohand)
    assert cand is None
    assert status == "STANDBY"
    assert len(filt.window) == 0


# ==============================================================================
# TEST 11: SUSTAINED-POSE DUPLICATE SUPPRESSION (GUARD F)
# ==============================================================================
def test_sustained_pose_duplicate_suppression():
    """Verify that a sustained pose is locked after commitment and does not repeat."""
    filt = AlphabetConsensusFilter(window_size=5, agreement_threshold=4)

    res_a = PredictionResult(status="SUCCESS", label="F", score=0.90, is_valid=True, is_confident=True)

    # Drive to stable
    for _ in range(4):
        filt.update(res_a)

    # Commit character
    filt.commit_character("F")

    # Additional frames of the exact same pose must be LOCKED
    cand, sc, status = filt.update(res_a)
    assert cand == "F"
    assert status == "LOCKED"


# ==============================================================================
# TEST 12: REPEATED-LETTER ENTRY (GUARD F)
# ==============================================================================
def test_repeated_letter_entry():
    """Verify that withdrawing hand / neutral state re-arms filter to allow entering 'LL' or 'EE'."""
    filt = AlphabetConsensusFilter(window_size=5, agreement_threshold=4, neutral_cooldown_frames=2)

    res_l = PredictionResult(status="SUCCESS", label="L", score=0.88, is_valid=True, is_confident=True)
    res_none = PredictionResult(status="NO_HAND", is_valid=False)

    # 1. Propose and commit first 'L'
    for _ in range(4):
        filt.update(res_l)
    filt.commit_character("L")

    # Sustained is locked
    _, _, st = filt.update(res_l)
    assert st == "LOCKED"

    # 2. User relaxes hand (neutral cooldown)
    filt.update(res_none)
    filt.update(res_none)
    assert filt.is_armed is True

    # 3. User signs second 'L' -> Should be accepted as STABLE!
    cand = None
    for _ in range(4):
        cand, _, st = filt.update(res_l)
    assert cand == "L"
    assert st == "STABLE"


# ==============================================================================
# TEST 13: CHARACTER ACCUMULATOR OPERATIONS (PART 7)
# ==============================================================================
def test_character_accumulator_operations():
    """Verify that character accumulator correctly appends, spaces, backspaces, and clears."""
    predictor = AlphabetPredictor(device="cpu")
    acc = CharacterAccumulator(predictor)

    # Add characters
    acc.add_character("H")
    acc.add_character("I")
    assert acc.text == "HI"

    # Space
    acc.add_space()
    assert acc.text == "HI "

    # Append word
    acc.add_character("10")
    assert acc.text == "HI 10"

    # Backspace
    acc.backspace()
    assert acc.text == "HI 1"

    # Clear
    acc.reset_text()
    assert acc.text == ""
    assert len(acc.history) == 0


# ==============================================================================
# TEST 14: LIVE TRANSLATE VIDEO PROCESSOR & DUAL MODE SWITCHING (PART 6)
# ==============================================================================
def test_mode_switching_and_processor():
    """Verify that LiveTranslateVideoProcessor supports both Phase 1 and Phase 2 without collision."""
    from SignBridgeAI.app.views.live_translate import LiveTranslateVideoProcessor, ThreadSafeAlphabetState

    alpha_state = ThreadSafeAlphabetState()
    shared_cfg = {"mode": "alphabet", "threshold": 0.50}

    processor = LiveTranslateVideoProcessor(
        recognizer_instance=None,
        debouncer_instance=None,
        state_container=None,
        alphabet_extractor=None,
        alphabet_accumulator=None,
        alphabet_state=alpha_state,
        shared_config=shared_cfg,
    )

    assert processor.shared_config["mode"] == "alphabet"

    # Switch to word signs
    shared_cfg["mode"] = "word_signs"
    assert processor.shared_config["mode"] == "word_signs"


# ==============================================================================
# TEST 15: DYNAMIC J/Z MANUAL CONFIRMATION SAFETY (PART 5)
# ==============================================================================
def test_dynamic_jz_manual_confirmation():
    """Verify that dynamic trajectory matches require explicit confirmation and never auto-append."""
    predictor = AlphabetPredictor(device="cpu")
    acc = CharacterAccumulator(predictor)

    dummy_seq = np.random.randn(30, 126).astype(np.float32)
    res = predictor.predict_dynamic(dummy_seq)

    assert res.is_experimental is True
    assert res.requires_confirmation is True

    # Confirm manually
    success_j = acc.confirm_dynamic_candidate("J", score=res.score)
    assert success_j is True
    assert acc.text == "J"

    success_z = acc.confirm_dynamic_candidate("Z", score=res.score)
    assert success_z is True
    assert acc.text == "JZ"


# ==============================================================================
# TEST 16: PHASE 1 WORD-MODE REGRESSION PROTECTION (PART 9)
# ==============================================================================
def test_phase1_word_mode_regression():
    """Verify that Phase 1 model checkpoints and vocabulary remain 100% untouched."""
    ckpt_path = _PROJECT_ROOT / "checkpoints" / "best.pt"
    if not ckpt_path.exists():
        ckpt_path = _PROJECT_ROOT / "checkpoints" / "bilstm_best.pt"

    assert ckpt_path.exists(), f"Phase 1 checkpoint missing at {ckpt_path}"

    # Verify SHA-256 integrity
    hasher = hashlib.sha256()
    with open(ckpt_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    chk_hash = hasher.hexdigest().upper()

    expected_hash = "A34DD82261FF0B1076AE03118A13A951F4DE647679326113E5EC69D5193AE721"
    assert chk_hash == expected_hash, f"Phase 1 checkpoint corrupted! Hash {chk_hash} != {expected_hash}"

    # Verify Phase 1 vocabulary file
    vocab_csv = _PROJECT_ROOT / "configs" / "vocabulary.csv"
    assert vocab_csv.exists()
    import pandas as pd
    vdf = pd.read_csv(vocab_csv)
    assert len(vdf) == 25, f"Phase 1 vocabulary corrupted! Expected 25 classes, got {len(vdf)}"


# ==============================================================================
# TEST 17: WEBCAM CONTROLS - PAUSE AND RESUME (REQUIREMENT 4)
# ==============================================================================
def test_webcam_pause_and_resume_controls():
    """Verify that CharacterAccumulator and webcam processor support pause and resume."""
    predictor = AlphabetPredictor(device="cpu")
    acc = CharacterAccumulator(predictor)

    # Initial state
    assert acc.is_paused is False

    dummy_feat = np.random.uniform(-0.2, 0.2, 126).astype(np.float32)
    dummy_mask = np.array([0.0, 1.0], dtype=np.float32)

    # Normal frame processing
    snap1 = acc.process_frame(dummy_feat, dummy_mask)
    assert snap1["status"] != "PAUSED"

    # Pause inference
    acc.pause()
    assert acc.is_paused is True
    snap_paused = acc.process_frame(dummy_feat, dummy_mask)
    assert snap_paused["status"] == "PAUSED"
    assert snap_paused["candidate"] is None
    assert snap_paused["score"] == 0.0
    assert "paused" in snap_paused["reason"].lower()

    # Resume inference
    acc.resume()
    assert acc.is_paused is False
    snap_resumed = acc.process_frame(dummy_feat, dummy_mask)
    assert snap_resumed["status"] != "PAUSED"
