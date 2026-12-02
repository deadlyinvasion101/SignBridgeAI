"""Unit tests for Phase 2 ISL Alphanumeric Recognition Models & Pipelines."""

import sys
from pathlib import Path
import numpy as np
import pytest
import torch

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
PROJECT_ROOT = Path(__file__).resolve().parent.parent
for p in [str(WORKSPACE_ROOT), str(PROJECT_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from SignBridgeAI.src.alphabet.labels import (
        STATIC_CLASSES,
        DYNAMIC_CLASSES,
        NUM_STATIC_CLASSES,
        NUM_DYNAMIC_CLASSES,
        label_to_static_index,
        static_index_to_label,
        label_to_dynamic_index,
        dynamic_index_to_label,
        is_static_class,
        is_dynamic_class,
        is_unsupported_class,
        canonicalize_label,
    )
    from SignBridgeAI.src.alphabet.config import (
        StaticModelConfig,
        StaticTrainConfig,
        AugmentationConfig,
        DEFAULT_CHECKPOINT_DIR,
    )
    from SignBridgeAI.src.alphabet.dataset import (
        AlphabetStaticDataset,
        apply_training_augmentation,
    )
    from SignBridgeAI.src.alphabet.model import AlphabetMLP, LinearBaselineClassifier
    from SignBridgeAI.src.alphabet.dynamic_baseline import (
        DynamicTrajectoryClassifier,
        dynamic_time_warping_distance,
    )
    from SignBridgeAI.src.alphabet.predict import AlphabetPredictor
except ModuleNotFoundError:
    from src.alphabet.labels import (
        STATIC_CLASSES,
        DYNAMIC_CLASSES,
        NUM_STATIC_CLASSES,
        NUM_DYNAMIC_CLASSES,
        label_to_static_index,
        static_index_to_label,
        label_to_dynamic_index,
        dynamic_index_to_label,
        is_static_class,
        is_dynamic_class,
        canonicalize_label,
    )
    from src.alphabet.config import (
        StaticModelConfig,
        StaticTrainConfig,
        AugmentationConfig,
        DEFAULT_CHECKPOINT_DIR,
    )
    from src.alphabet.dataset import (
        AlphabetStaticDataset,
        apply_training_augmentation,
    )
    from src.alphabet.model import AlphabetMLP, LinearBaselineClassifier
    from src.alphabet.dynamic_baseline import (
        DynamicTrajectoryClassifier,
        dynamic_time_warping_distance,
    )
    from src.alphabet.predict import AlphabetPredictor


# 1. Label Mapping Tests
def test_static_and_dynamic_label_mappings():
    assert len(STATIC_CLASSES) == 34
    assert len(DYNAMIC_CLASSES) == 2
    assert "J" in DYNAMIC_CLASSES and "J" not in STATIC_CLASSES
    assert "Z" in DYNAMIC_CLASSES and "Z" not in STATIC_CLASSES

    # Numerals 1-10 (with index 0 representing number 10)
    for num in ["10", "1", "2", "3", "4", "5", "6", "7", "8", "9"]:
        assert num in STATIC_CLASSES
        idx = label_to_static_index(num)
        assert static_index_to_label(idx) == num

    # Alphabet A-Y excluding J
    for letter in ["A", "B", "C", "D", "E", "F", "G", "H", "I", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y"]:
        assert letter in STATIC_CLASSES
        idx = label_to_static_index(letter)
        assert static_index_to_label(idx) == letter

    # Numeral 10 is canonicalized to '10' and maps to index 0
    assert canonicalize_label("10") == "10"
    assert canonicalize_label("ten") == "10"
    assert label_to_static_index("10") == 0
    assert static_index_to_label(0) == "10"

    # Digit 0 is explicitly unsupported in Phase 2
    assert is_unsupported_class("0") is True
    assert is_static_class("0") is False
    with pytest.raises(KeyError):
        label_to_static_index("0")

    # Dynamic rejection in static classifier
    with pytest.raises(KeyError):
        label_to_static_index("J")
    with pytest.raises(KeyError):
        label_to_static_index("Z")


# 2. Dataset Loading and Split Isolation
def test_dataset_loading_and_split_isolation():
    train_ds = AlphabetStaticDataset(split="train")
    val_ds = AlphabetStaticDataset(split="validation")
    test_ds = AlphabetStaticDataset(split="test")

    assert len(train_ds) == 232
    assert len(val_ds) == 58
    assert len(test_ds) == 48

    # Signer isolation checks
    train_signers = set(item["signer_id"] for item in train_ds.samples)
    val_signers = set(item["signer_id"] for item in val_ds.samples)
    test_signers = set(item["signer_id"] for item in test_ds.samples)

    assert train_signers == {"Signer_1", "Signer_2", "Signer_3", "Signer_4"}
    assert val_signers == {"Signer_5"}
    assert test_signers == {"Signer_6"}

    # Zero signer overlap
    assert len(train_signers.intersection(val_signers)) == 0
    assert len(train_signers.intersection(test_signers)) == 0
    assert len(val_signers.intersection(test_signers)) == 0

    # Verify complete absence of VIIT
    for ds in [train_ds, val_ds, test_ds]:
        for s in ds.samples:
            assert s["original_dataset"] == "ISLAN"


# 3. Presence Mask and Input Dimensions
def test_dataset_item_dimensions_and_mask():
    ds = AlphabetStaticDataset(split="train")
    item = ds[0]

    assert item["input"].shape == (128,)
    assert item["feature"].shape == (126,)
    assert item["mask"].shape == (2,)
    assert isinstance(item["label_idx"].item(), int)
    assert 0 <= item["label_idx"].item() < 34

    # Combined input is strictly [feature (126), mask (2)]
    np.testing.assert_allclose(item["input"][:126], item["feature"])
    np.testing.assert_allclose(item["input"][126:], item["mask"])


# 4. Augmentation: Train-Only vs Val/Test Prohibition
def test_augmentation_train_vs_eval_isolation():
    aug_cfg = AugmentationConfig(
        enable_jitter=True,
        jitter_std=0.05,
        enable_scaling=True,
        scale_range=(0.8, 1.2),
        enable_rotation=True,
        max_rotation_deg=45.0,
    )

    feat = np.ones((126,), dtype=np.float32)
    mask = np.array([0.0, 1.0], dtype=np.float32)
    feat[63:66] = 0.0  # Wrist at origin

    aug_feat, aug_mask = apply_training_augmentation(feat, mask, aug_cfg)
    assert aug_feat.shape == (126,)
    assert np.all(aug_feat[63:66] == 0.0)  # Wrist preserved at origin
    np.testing.assert_allclose(aug_mask, mask)

    # Validation and test datasets MUST NOT augment
    val_ds = AlphabetStaticDataset(split="validation")
    assert val_ds.aug_config is None
    sample_a = val_ds[0]["input"]
    sample_b = val_ds[0]["input"]
    np.testing.assert_allclose(sample_a, sample_b)  # Perfectly deterministic


# 5. Model Architecture & Forward Pass
def test_alphabet_mlp_forward_and_probabilities():
    config = StaticModelConfig(input_dim=126, mask_dim=2, num_classes=34)
    model = AlphabetMLP(config)

    assert model.total_parameters < 50000  # Lightweight constraint
    assert model.total_parameters == model.trainable_parameters

    batch_x = torch.randn(4, 128)
    logits = model(batch_x)
    assert logits.shape == (4, 34)

    probs = model.predict_proba(batch_x)
    assert probs.shape == (4, 34)
    np.testing.assert_allclose(probs.sum(dim=-1).detach().numpy(), np.ones(4), atol=1e-5)

    top3 = model.predict_top_k(batch_x, k=3)
    assert len(top3) == 4
    for b in range(4):
        assert len(top3[b]) == 3
        # Confidences sorted descending
        assert top3[b][0][1] >= top3[b][1][1] >= top3[b][2][1]


# 6. Scikit-Learn Linear Baseline
def test_linear_baseline_classifier():
    X = np.random.randn(20, 128).astype(np.float32)
    y = np.random.randint(0, 34, size=20)

    clf = LinearBaselineClassifier(model_type="logistic_regression", C=1.0)
    clf.fit(X, y)
    preds = clf.predict(X)
    assert preds.shape == (20,)
    probs = clf.predict_proba(X)
    assert probs.shape == (20, len(np.unique(y)))


# 7. Dynamic Time Warping (DTW) Sequence Classifier
def test_dynamic_dtw_distance_and_classifier():
    # Sequence of length 10 vs length 15
    seq_a = np.random.randn(10, 126).astype(np.float32)
    seq_b = np.random.randn(15, 126).astype(np.float32)

    dist, path = dynamic_time_warping_distance(seq_a, seq_b)
    assert dist >= 0.0
    assert len(path) >= 15
    assert path[0] == (0, 0)
    assert path[-1] == (9, 14)

    # Identical sequence has zero distance
    self_dist, _ = dynamic_time_warping_distance(seq_a, seq_a)
    assert self_dist == pytest.approx(0.0, abs=1e-5)

    # DTW Classifier
    classifier = DynamicTrajectoryClassifier()
    classifier.fit_from_manifest(split="train")
    assert len(classifier.templates) == 8  # 4 J + 4 Z in train

    pred, conf, details = classifier.predict(seq_a)
    assert pred in ["J", "Z"]
    assert 0.0 <= conf <= 1.0
    assert "min_distance" in details


# 8. Predictor Integration & Checkpoint Loading
def test_alphabet_predictor():
    ckpt_path = DEFAULT_CHECKPOINT_DIR / "best_alphabet_mlp.pt"
    assert ckpt_path.exists(), f"Checkpoint missing at: {ckpt_path}"

    predictor = AlphabetPredictor(checkpoint_path=ckpt_path, device="cpu")
    dummy_feat = np.random.uniform(-0.5, 0.5, (126,)).astype(np.float32)
    dummy_mask = np.array([0.0, 1.0], dtype=np.float32)

    preds = predictor.predict_static(dummy_feat, dummy_mask, top_k=3)
    assert len(preds) == 3
    for lbl, conf in preds:
        assert lbl in STATIC_CLASSES
        assert 0.0 <= conf <= 1.0

    # Dynamic video prediction
    dummy_seq = np.random.randn(30, 126).astype(np.float32)
    dyn_pred, dyn_conf, _ = predictor.predict_dynamic(dummy_seq)
    assert dyn_pred in ["J", "Z"]
    assert 0.0 <= dyn_conf <= 1.0
