"""Unit and regression tests for Phase 2 Step 2B Canonical Candidate Model & Dataset.

Verifies:
1. Candidate checkpoint exists and loads cleanly into AlphabetMLP.
2. Candidate model produces valid (34,) output distributions.
3. Canonical dataset manifest loads with strict split counts (232 train, 58 val, 48 test).
4. Feature shapes are strictly 128-D with 0 NaNs and 0 Infs.
5. Evaluation metrics artifact exists and records valid metrics.
6. Training history artifact exists and records recorded epochs.
7. Baseline checkpoints (Phase 1 BiLSTM & Phase 2 Baseline MLP) remain untouched.
8. Live Translate production view remains pinned to the baseline model.
"""

import json
from pathlib import Path
import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent

from SignBridgeAI.src.alphabet.config import StaticModelConfig
from SignBridgeAI.src.alphabet.model import AlphabetMLP
from SignBridgeAI.src.alphabet.dataset import AlphabetStaticDataset
from SignBridgeAI.src.alphabet.labels import NUM_STATIC_CLASSES, STATIC_CLASSES


@pytest.fixture
def candidate_checkpoint_path():
    return PROJECT_ROOT / "checkpoints" / "phase2_alphabet" / "canonical_v2" / "best_alphabet_mlp.pt"


@pytest.fixture
def candidate_metrics_path():
    return PROJECT_ROOT / "checkpoints" / "phase2_alphabet" / "canonical_v2" / "evaluation_metrics.json"


@pytest.fixture
def candidate_history_path():
    return PROJECT_ROOT / "checkpoints" / "phase2_alphabet" / "canonical_v2" / "training_history.json"


@pytest.fixture
def canonical_manifest_path():
    return PROJECT_ROOT / "datasets" / "metadata" / "manifest_alphabet_canonical.csv"


def test_candidate_checkpoint_exists_and_loads(candidate_checkpoint_path):
    """Candidate model checkpoint must exist and load into AlphabetMLP."""
    assert candidate_checkpoint_path.exists(), f"Candidate checkpoint missing: {candidate_checkpoint_path}"
    ckpt = torch.load(candidate_checkpoint_path, map_location="cpu", weights_only=False)

    assert "model_state_dict" in ckpt
    assert "model_config" in ckpt
    assert "epoch" in ckpt
    assert "best_val_loss" in ckpt

    cfg = StaticModelConfig.from_dict(ckpt["model_config"])
    assert cfg.num_classes == NUM_STATIC_CLASSES

    model = AlphabetMLP(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Forward pass test
    dummy_input = torch.randn(2, 128)
    with torch.no_grad():
        logits = model(dummy_input)
        probs = torch.softmax(logits, dim=-1)

    assert logits.shape == (2, NUM_STATIC_CLASSES)
    assert probs.shape == (2, NUM_STATIC_CLASSES)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(2), atol=1e-5)


def test_canonical_dataset_splits_and_shapes(canonical_manifest_path):
    """Canonical dataset must strictly match split contracts with zero NaNs/Infs."""
    assert canonical_manifest_path.exists(), f"Canonical manifest missing: {canonical_manifest_path}"

    train_ds = AlphabetStaticDataset(manifest_path=canonical_manifest_path, split="train", aug_config=None)
    val_ds = AlphabetStaticDataset(manifest_path=canonical_manifest_path, split="validation", aug_config=None)
    test_ds = AlphabetStaticDataset(manifest_path=canonical_manifest_path, split="test", aug_config=None)

    assert len(train_ds) == 232, f"Expected 232 train samples, got {len(train_ds)}"
    assert len(val_ds) == 58, f"Expected 58 val samples, got {len(val_ds)}"
    assert len(test_ds) == 48, f"Expected 48 test samples, got {len(test_ds)}"

    # Check a sample from each split
    for name, ds in [("train", train_ds), ("val", val_ds), ("test", test_ds)]:
        sample = ds[0]
        assert "input" in sample
        assert "label_idx" in sample
        assert "canonical_label" in sample
        feat = sample["input"].numpy()
        assert feat.shape == (128,), f"Shape mismatch in {name}: {feat.shape}"
        assert not np.isnan(feat).any(), f"NaN found in {name} sample 0"
        assert not np.isinf(feat).any(), f"Inf found in {name} sample 0"


def test_candidate_evaluation_metrics_artifact(candidate_metrics_path):
    """Candidate evaluation artifact must record valid metrics and superior accuracy."""
    assert candidate_metrics_path.exists(), f"Evaluation metrics artifact missing: {candidate_metrics_path}"

    with open(candidate_metrics_path, "r") as f:
        metrics = json.load(f)

    assert "static_evaluation" in metrics
    static_eval = metrics["static_evaluation"]
    assert "held_out_test_signer6" in static_eval

    test_metrics = static_eval["held_out_test_signer6"]
    assert test_metrics["total_samples"] == 48
    assert test_metrics["num_classes_in_split"] == 24

    # The candidate model must achieve > 85% Top-1 accuracy on Signer 6
    assert test_metrics["top1_accuracy"] >= 0.85, f"Top-1 accuracy too low: {test_metrics['top1_accuracy']}"
    assert test_metrics["top3_accuracy"] >= 0.95, f"Top-3 accuracy too low: {test_metrics['top3_accuracy']}"
    assert test_metrics["macro_f1"] >= 0.80, f"Macro F1 too low: {test_metrics['macro_f1']}"


def test_candidate_training_history_artifact(candidate_history_path):
    """Training history must contain recorded epochs and valid loss/acc."""
    assert candidate_history_path.exists(), f"Training history missing: {candidate_history_path}"

    with open(candidate_history_path, "r") as f:
        hist = json.load(f)

    assert "best_epoch" in hist
    assert "best_val_loss" in hist
    assert "best_val_acc" in hist
    assert "history" in hist
    assert len(hist["history"]) == hist["total_epochs_trained"]
    assert hist["total_epochs_trained"] > 0
    assert hist["best_epoch"] <= hist["total_epochs_trained"]


def test_baseline_checkpoints_immutability():
    """Baseline checkpoints must remain untouched and intact."""
    # 1. Phase 2 Baseline Checkpoint
    base_p2_ckpt = PROJECT_ROOT / "checkpoints" / "phase2_alphabet" / "best_alphabet_mlp.pt"
    assert base_p2_ckpt.exists(), "Phase 2 baseline checkpoint was deleted or moved!"
    ckpt = torch.load(base_p2_ckpt, map_location="cpu", weights_only=False)
    assert ckpt["epoch"] == 66, f"Baseline epoch modified: {ckpt.get('epoch')} != 66"

    # 2. Phase 2 Baseline Metrics
    base_p2_metrics = PROJECT_ROOT / "checkpoints" / "phase2_alphabet" / "evaluation_metrics.json"
    assert base_p2_metrics.exists(), "Phase 2 baseline evaluation_metrics.json missing!"
    with open(base_p2_metrics, "r") as f:
        b_metrics = json.load(f)
    assert b_metrics["static_evaluation"]["held_out_test_signer6"]["top1_accuracy"] == 0.5833

    # 3. Phase 1 Checkpoint
    p1_ckpt = PROJECT_ROOT / "checkpoints" / "best.pt"
    assert p1_ckpt.exists(), "Phase 1 best.pt checkpoint was deleted or moved!"


def test_live_translate_remains_on_baseline():
    """Production live_translate view must stay pinned to baseline checkpoint."""
    live_translate_file = PROJECT_ROOT / "app" / "views" / "live_translate.py"
    assert live_translate_file.exists()
    content = live_translate_file.read_text(encoding="utf-8")

    # It should reference the baseline best_alphabet_mlp.pt, NOT canonical_v2
    assert "canonical_v2" not in content, "live_translate.py must not be switched to experimental candidate!"
    assert "best_alphabet_mlp.pt" in content, "live_translate.py must reference baseline checkpoint"
