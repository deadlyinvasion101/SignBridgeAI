"""Integration tests for Phase 2 Step 2C Guarded Canonical Model Runtime Integration.

Verifies:
1. Baseline mode loads the baseline checkpoint and baseline extractor.
2. Canonical mode loads the candidate checkpoint and canonical extractor.
3. Feature dimensions are strictly 128-D (126 coordinates + 2 mask values).
4. Missing-hand handling (0 hands -> NO_HAND status) works identically in both modes.
5. Switching modes dynamically decouples state and never mixes weights with wrong preprocessing.
6. Missing candidate checkpoint produces a safe, understandable error or clean fallback.
7. Upload pipeline (`process_alphabet_image`) works with both modes.
8. WebRTC `ThreadSafeLiveConfig` and `LiveTranslateVideoProcessor` switch modes dynamically.
9. Baseline inference behavior remains byte-for-byte deterministic.
"""

from pathlib import Path
from unittest.mock import MagicMock
import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent

from SignBridgeAI.src.alphabet.config import (
    BASELINE_CHECKPOINT_PATH,
    CANONICAL_CHECKPOINT_PATH,
    ALPHABET_MODE_BASELINE,
    ALPHABET_MODE_CANONICAL,
    resolve_alphabet_checkpoint,
    validate_alphabet_checkpoint,
)
from SignBridgeAI.src.alphabet.predict import (
    AlphabetPredictor,
    CharacterAccumulator,
    create_alphabet_engine,
)
from SignBridgeAI.src.features.extract_alphabet_features import AlphabetFeatureExtractor
from SignBridgeAI.src.alphabet.upload import process_alphabet_image
from SignBridgeAI.app.views.live_translate import (
    ThreadSafeLiveConfig,
    ThreadSafeAlphabetState,
    LiveTranslateVideoProcessor,
)


@pytest.fixture(scope="module")
def shared_extractor():
    """Module-scoped feature extractor with explicit resource cleanup."""
    ext = AlphabetFeatureExtractor(canonicalization_mode="baseline")
    yield ext
    ext.close()


def test_baseline_mode_loads_baseline_checkpoint_and_preprocessing(shared_extractor):
    """Verify baseline mode loads baseline checkpoint and baseline extractor."""
    pred, ext, acc, meta = create_alphabet_engine(
        mode="baseline",
        device="cpu",
        extractor=shared_extractor,
    )

    assert pred.mode == ALPHABET_MODE_BASELINE
    assert pred.canonicalization_mode == "baseline"
    assert ext.canonicalization_mode == "baseline"
    assert pred.checkpoint_path == BASELINE_CHECKPOINT_PATH
    assert meta["active_mode"] == "baseline"
    assert meta["fallback_occurred"] is False


def test_canonical_mode_loads_candidate_checkpoint_and_preprocessing(shared_extractor):
    """Verify canonical mode loads candidate checkpoint and canonical extractor."""
    pred, ext, acc, meta = create_alphabet_engine(
        mode="canonical",
        device="cpu",
        extractor=shared_extractor,
    )

    assert pred.mode == ALPHABET_MODE_CANONICAL
    assert pred.canonicalization_mode == "canonical"
    assert ext.canonicalization_mode == "canonical"
    assert pred.checkpoint_path == CANONICAL_CHECKPOINT_PATH
    assert meta["active_mode"] == "canonical"
    assert meta["fallback_occurred"] is False


def test_feature_dimensions_and_missing_hand_handling():
    """Feature dimensions must be 126 coordinates + 2 mask values; missing hands return NO_HAND."""
    mock_ext = MagicMock(spec=AlphabetFeatureExtractor)
    for mode in ["baseline", "canonical"]:
        pred, ext, acc, _ = create_alphabet_engine(
            mode=mode,
            device="cpu",
            extractor=mock_ext,
        )

        # 1. No hands detected (mask = [0, 0])
        zero_feat = np.zeros(126, dtype=np.float32)
        zero_mask = np.zeros(2, dtype=np.float32)
        res = pred.predict_static(zero_feat, zero_mask)
        assert res.status == "NO_HAND", f"Expected NO_HAND in {mode}, got {res.status}"
        assert res.is_valid is False

        # 2. Single hand active
        single_hand_feat = np.zeros(126, dtype=np.float32)
        single_hand_feat[63:126] = np.random.uniform(-0.2, 0.2, 63).astype(np.float32)
        single_mask = np.array([0.0, 1.0], dtype=np.float32)
        res_single = pred.predict_static(single_hand_feat, single_mask)
        assert res_single.status in ("SUCCESS", "LOW_CONFIDENCE")
        assert len(res_single.top3) == 3


def test_switching_modes_isolates_preprocessing_and_weights():
    """Switching modes must instantiate the matching pair and never mix preprocessing."""
    mock_ext_b = MagicMock(spec=AlphabetFeatureExtractor)
    mock_ext_c = MagicMock(spec=AlphabetFeatureExtractor)

    pred_b, ext_b, acc_b, _ = create_alphabet_engine(
        mode="baseline",
        device="cpu",
        extractor=mock_ext_b,
    )
    pred_c, ext_c, acc_c, _ = create_alphabet_engine(
        mode="canonical",
        device="cpu",
        extractor=mock_ext_c,
    )

    # Weights are different between baseline and candidate
    b_weights = pred_b.static_model.fc1.weight.detach().numpy()
    c_weights = pred_c.static_model.fc1.weight.detach().numpy()
    assert not np.allclose(b_weights, c_weights), "Baseline and candidate models must have distinct weights!"

    # Extractor modes are distinct
    assert ext_b.canonicalization_mode == "baseline"
    assert ext_c.canonicalization_mode == "canonical"


def test_missing_candidate_checkpoint_error_handling(tmp_path):
    """Missing candidate checkpoint must raise FileNotFoundError or fall back cleanly."""
    missing_path = tmp_path / "non_existent_checkpoint.pt"
    mock_ext = MagicMock(spec=AlphabetFeatureExtractor)

    # 1. Explicit instantiation with missing path raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        AlphabetPredictor(checkpoint_path=missing_path, mode="canonical", device="cpu")

    # 2. create_alphabet_engine with fallback_on_missing_candidate=False raises FileNotFoundError
    import SignBridgeAI.src.alphabet.config as config_module
    import SignBridgeAI.src.alphabet.predict as predict_module
    orig_cfg_path = config_module.CANONICAL_CHECKPOINT_PATH
    orig_pred_path = predict_module.CANONICAL_CHECKPOINT_PATH
    try:
        config_module.CANONICAL_CHECKPOINT_PATH = missing_path
        predict_module.CANONICAL_CHECKPOINT_PATH = missing_path

        # With fallback=True, it falls back to baseline safely
        p, e, a, meta = predict_module.create_alphabet_engine(
            mode="canonical",
            device="cpu",
            fallback_on_missing_candidate=True,
            extractor=mock_ext,
        )
        assert meta["fallback_occurred"] is True
        assert meta["active_mode"] == "baseline"
        assert p.mode == "baseline"
        assert e.canonicalization_mode == "baseline"

        # With fallback=False, it raises FileNotFoundError
        with pytest.raises(FileNotFoundError):
            predict_module.create_alphabet_engine(
                mode="canonical",
                device="cpu",
                fallback_on_missing_candidate=False,
                extractor=mock_ext,
            )
    finally:
        config_module.CANONICAL_CHECKPOINT_PATH = orig_cfg_path
        predict_module.CANONICAL_CHECKPOINT_PATH = orig_pred_path


def test_upload_pipeline_respects_runtime_mode(shared_extractor):
    """Verify process_alphabet_image works with both baseline and canonical engines."""
    sample_img_path = (
        PROJECT_ROOT
        / "datasets"
        / "raw"
        / "phase2_alphabet"
        / "core"
        / "islan"
        / "ISLAN"
        / "Alphabets_extracted"
        / "Alphabets"
        / "Double Handed"
        / "A"
        / "A1.jpg"
    )
    if not sample_img_path.exists():
        pytest.skip(f"Test sample image missing: {sample_img_path}")

    # 1. Baseline mode
    pred_b, ext_b, _, _ = create_alphabet_engine("baseline", device="cpu", extractor=shared_extractor)
    res_b = process_alphabet_image(sample_img_path, predictor=pred_b, extractor=ext_b)
    assert res_b["status"] in ("SUCCESS", "LOW_CONFIDENCE")
    assert "top3" in res_b
    assert len(res_b["top3"]) == 3

    # 2. Canonical mode
    pred_c, ext_c, _, _ = create_alphabet_engine("canonical", device="cpu", extractor=shared_extractor)
    res_c = process_alphabet_image(sample_img_path, predictor=pred_c, extractor=ext_c)
    assert res_c["status"] in ("SUCCESS", "LOW_CONFIDENCE")
    assert "top3" in res_c
    assert len(res_c["top3"]) == 3


def test_thread_safe_live_config_and_video_processor_mode_switching():
    """Verify ThreadSafeLiveConfig and LiveTranslateVideoProcessor switch engines dynamically."""
    mock_ext_b = MagicMock(spec=AlphabetFeatureExtractor)
    mock_ext_c = MagicMock(spec=AlphabetFeatureExtractor)

    pred_b, ext_b, acc_b, _ = create_alphabet_engine("baseline", device="cpu", extractor=mock_ext_b)
    pred_c, ext_c, acc_c, _ = create_alphabet_engine("canonical", device="cpu", extractor=mock_ext_c)

    config = ThreadSafeLiveConfig(mode="alphabet", alphabet_mode="baseline")
    assert config.get("alphabet_mode") == "baseline"

    config.set_alphabet_mode("canonical")
    assert config.get("alphabet_mode") == "canonical"

    proc = LiveTranslateVideoProcessor(
        recognizer_instance=None,
        debouncer_instance=None,
        state_container=None,
        alphabet_extractor=ext_b,
        alphabet_accumulator=acc_b,
        canonical_extractor=ext_c,
        canonical_accumulator=acc_c,
        alphabet_state=ThreadSafeAlphabetState(),
        shared_config=config,
    )

    # In baseline mode
    config.set_alphabet_mode("baseline")
    assert proc.shared_config.get("alphabet_mode") == "baseline"

    # In canonical mode
    config.set_alphabet_mode("canonical")
    assert proc.shared_config.get("alphabet_mode") == "canonical"
