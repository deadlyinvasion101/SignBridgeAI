"""Tests for Continuous ISL-to-English Translation Pipeline.

Verifies:
1. Configuration dimensions and landmark scopes (hands + upper body only, face excluded).
2. Feature extraction from .pose and live landmarks.
3. WordLevelTokenizer encoding/decoding consistency.
4. Zero-leakage source-video disjoint split guarantee.
5. Model forward pass and autoregressive translation inference.
6. Metric calculations (BLEU, ROUGE-L, chrF).
7. End-to-end predictor interface.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

from SignBridgeAI.src.continuous_translation import (
    ContinuousFeatureExtractor,
    ContinuousISLDownloader,
    ContinuousSignDataset,
    ContinuousSignToEnglishModel,
    ContinuousSignTranslator,
    ContinuousTranslationConfig,
    ContinuousTranslationEvaluator,
    WordTokenizer,
    collate_continuous_signs,
)
from SignBridgeAI.src.continuous_translation.model import ContinuousSignEncoder


@pytest.fixture
def config():
    return ContinuousTranslationConfig()


def test_continuous_translation_config_and_landmark_scope(config):
    """Verify tracking scope strictly covers hands and upper-body while excluding face and nose."""
    assert config.num_pose_landmarks == 8
    assert config.num_left_hand_landmarks == 21
    assert config.num_right_hand_landmarks == 21
    # 8 + 21 + 21 = 50 landmarks * 3 coords = 150 spatial dims
    assert config.raw_spatial_feature_dim == 150
    # With velocity deltas = 300 dims
    assert config.input_feature_dim == 300

    # Verify no nose (0) and no facial landmark index (33..500) is included
    extractor = ContinuousFeatureExtractor(config)
    assert 0 not in extractor.selected_indices, "Nose landmark (0) must be strictly excluded!"
    for idx in extractor.selected_indices:
        assert not (33 <= idx < 501), f"Facial mesh landmark {idx} must be strictly excluded!"


def test_word_tokenizer_encode_decode():
    """Verify tokenizer encodes sentences and accurately reconstructs them."""
    texts = [
        "Hello, how are you today?",
        "One day Akbar drew a line.",
        "Make it shorter.",
    ]
    tok = WordTokenizer(max_vocab_size=100)
    tok.build_vocab(texts)

    assert len(tok) >= 4  # special tokens + words
    assert tok.word2idx[WordTokenizer.PAD_TOKEN] == WordTokenizer.PAD_ID
    assert tok.word2idx[WordTokenizer.SOS_TOKEN] == WordTokenizer.SOS_ID
    assert tok.word2idx[WordTokenizer.EOS_TOKEN] == WordTokenizer.EOS_ID

    encoded = tok.encode("Hello how are you")
    assert encoded[0] == WordTokenizer.SOS_ID
    assert encoded[-1] == WordTokenizer.EOS_ID

    decoded = tok.decode(encoded, remove_special_tokens=True)
    assert "hello" in decoded.lower()


def test_feature_extractor_from_landmarks(config):
    """Verify feature extractor converts frame-level landmarks into spatial + velocity features."""
    extractor = ContinuousFeatureExtractor(config)

    # Mock single frame with 33 pose, 21 left hand, 21 right hand points
    mock_pose = [{"x": float(i) * 0.01, "y": float(i) * 0.02, "z": 0.0} for i in range(33)]
    mock_lh = [{"x": float(i) * 0.01, "y": float(i) * 0.02, "z": 0.0} for i in range(21)]
    mock_rh = [{"x": float(i) * 0.01, "y": float(i) * 0.02, "z": 0.0} for i in range(21)]

    feats_f1, spatial_f1 = extractor.extract_from_live_landmarks(
        pose_landmarks=mock_pose,
        left_hand_landmarks=mock_lh,
        right_hand_landmarks=mock_rh,
        prev_spatial=None,
    )

    assert feats_f1.shape == (300,)
    # For first frame, velocity delta should be zero
    np.testing.assert_allclose(feats_f1[150:], np.zeros(150, dtype=np.float32))

    # Second frame with slight shift
    mock_pose_f2 = [{"x": p["x"] + 0.05, "y": p["y"] + 0.05, "z": 0.0} for p in mock_pose]
    feats_f2, _ = extractor.extract_from_live_landmarks(
        pose_landmarks=mock_pose_f2,
        left_hand_landmarks=mock_lh,
        right_hand_landmarks=mock_rh,
        prev_spatial=spatial_f1,
    )
    assert feats_f2.shape == (300,)
    # Second frame velocity should reflect the delta
    assert not np.allclose(feats_f2[150:], 0.0)


def test_leakage_free_split_guarantee(config):
    """Verify zero overlap between source videos across train, dev, and test in subset manifest."""
    manifest_path = config.dataset_dir / "manifest_subset.csv"
    if not manifest_path.exists():
        pytest.skip("Manifest subset not yet generated.")

    df = pd.read_csv(manifest_path)
    train_vids = set(df[df["split"] == "train"]["video_ref"])
    dev_vids = set(df[df["split"] == "dev"]["video_ref"])
    test_vids = set(df[df["split"] == "test"]["video_ref"])

    assert len(train_vids.intersection(dev_vids)) == 0, "Train and Dev share source videos!"
    assert len(train_vids.intersection(test_vids)) == 0, "Train and Test share source videos!"
    assert len(dev_vids.intersection(test_vids)) == 0, "Dev and Test share source videos!"


def test_continuous_model_forward_and_translate_shapes(config):
    """Verify model forward pass dimensions and autoregressive decoding."""
    vocab_size = 50
    model = ContinuousSignToEnglishModel(vocab_size=vocab_size, config=config)
    model.eval()

    batch_size = 2
    time_steps = 15
    target_len = 6

    dummy_features = torch.randn(batch_size, time_steps, config.input_feature_dim)
    dummy_targets = torch.randint(0, vocab_size, (batch_size, target_len))
    dummy_mask = torch.ones(batch_size, time_steps, dtype=torch.bool)

    # Forward pass
    logits = model(dummy_features, dummy_targets, feature_mask=dummy_mask, teacher_forcing_ratio=0.5)
    assert logits.shape == (batch_size, target_len, vocab_size)

    # Autoregressive translation inference
    single_feat = dummy_features[0]
    pred_ids = model.translate(single_feat, max_length=10, sos_id=1, eos_id=2)
    assert isinstance(pred_ids, list)
    for pid in pred_ids:
        assert 0 <= pid < vocab_size


def test_evaluation_metrics_calculation(config):
    """Verify BLEU, ROUGE-L, and chrF calculation logic."""
    evaluator = ContinuousTranslationEvaluator(config)
    preds = ["make this line shorter", "hello how are you"]
    refs = ["make this line shorter", "hello how are you"]

    metrics = evaluator.calculate_metrics(preds, refs)
    assert metrics["sample_count"] == 2
    # Exact match should yield high scores
    assert metrics["bleu1"] > 90.0
    assert metrics["rougeL"] > 90.0
    assert metrics["chrf"] > 90.0


def test_continuous_sign_translator_loads_and_runs(config):
    """Verify ContinuousSignTranslator predictor loads trained checkpoint and performs inference."""
    translator = ContinuousSignTranslator(config=config)
    if not translator.is_loaded:
        pytest.skip("Continuous translation checkpoint not trained yet.")

    dummy_feats = np.random.randn(30, config.input_feature_dim).astype(np.float32)
    result = translator.translate_feature_sequence(dummy_feats)
    assert isinstance(result, str)
    assert len(result) > 0


def test_sentencepiece_tokenizer_integration(config):
    """Verify SentencePieceTokenizer loads and encodes/decodes with exact roundtrip."""
    from SignBridgeAI.src.continuous_translation.dataset import SentencePieceTokenizer
    spm_path = config.checkpoint_dir / "spm_bpe_5k.model"
    if not spm_path.exists():
        pytest.skip("SentencePiece model not found.")

    tok = SentencePieceTokenizer(spm_path)
    assert len(tok) == 2000
    assert tok.PAD_ID == 0
    assert tok.SOS_ID == 1
    assert tok.EOS_ID == 2
    assert tok.UNK_ID == 3

    encoded = tok.encode("The boy was playing cricket near the park.")
    assert encoded[0] == tok.SOS_ID
    assert encoded[-1] == tok.EOS_ID
    decoded = tok.decode(encoded, remove_special_tokens=True)
    assert decoded.strip() == "The boy was playing cricket near the park."


def test_grounding_diagnostic_report_integrity(config):
    """Verify the visual-to-text grounding failure diagnostic report exists and contains required metrics."""
    import json
    report_path = config.project_root / "logs" / "grounding_failure_probe_report.json"
    assert report_path.exists(), "Grounding diagnostic report not found!"

    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert "input_sensitivity" in data
    assert "encoder_representation" in data
    assert "step_diagnostics_sample1" in data
    assert "ablations" in data
    assert "weight_norms" in data
    assert len(data["input_sensitivity"]["sample_comparisons"]) == 20


def test_continuous_encoder_batch_invariance(config):
    """Verify that a sample produces equivalent encoder outputs whether evaluated solo or alongside longer padded samples."""
    encoder = ContinuousSignEncoder(
        input_dim=config.input_feature_dim,
        d_model=config.d_model,
        hidden_dim=config.encoder_hidden_dim,
        num_layers=config.n_encoder_layers,
    )
    encoder.eval()

    torch.manual_seed(42)
    t_short = 12
    t_long = 35

    # Short sample evaluated alone
    x_short = torch.randn(1, t_short, config.input_feature_dim)
    mask_short = torch.ones(1, t_short, dtype=torch.bool)

    # Long sample
    x_long = torch.randn(1, t_long, config.input_feature_dim)
    mask_long = torch.ones(1, t_long, dtype=torch.bool)

    # Batched evaluation where short sample is padded to t_long
    x_batch = torch.zeros(2, t_long, config.input_feature_dim)
    x_batch[0, :t_short] = x_short[0]
    x_batch[1, :t_long] = x_long[0]

    mask_batch = torch.zeros(2, t_long, dtype=torch.bool)
    mask_batch[0, :t_short] = True
    mask_batch[1, :t_long] = True

    with torch.no_grad():
        out_solo, h_solo = encoder(x_short, mask=mask_short)
        out_batch, h_batch = encoder(x_batch, mask=mask_batch)

    # Output on valid frames of the short sample must match within numerical precision
    diff_out = (out_solo[0, :t_short] - out_batch[0, :t_short]).abs().max().item()
    diff_h = (h_solo[0] - h_batch[0]).abs().max().item()

    assert diff_out < 1e-4, f"Encoder output batch invariance violated! Max diff: {diff_out}"
    assert diff_h < 1e-4, f"Encoder dec_init_hidden batch invariance violated! Max diff: {diff_h}"

    # Padded frames in batch must be strictly zero
    pad_out_norm = out_batch[0, t_short:].abs().max().item()
    assert pad_out_norm == 0.0, f"Padded frames leaked non-zero values into outputs! Max val: {pad_out_norm}"

