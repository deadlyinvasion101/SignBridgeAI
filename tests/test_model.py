"""Unit tests for SignBridge AI Datasets, Augmentations, and Neural Architectures."""

import sys
from pathlib import Path
import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from SignBridgeAI.src.data.dataset import SignSequenceDataset, create_dataloaders
from SignBridgeAI.src.features.augment import CoordinateAugmentor
from SignBridgeAI.src.models import BiLSTMAttention, GRUBaseline, build_model


def test_coordinate_augmentor():
    augmentor = CoordinateAugmentor(random_state=42)
    sample = np.random.uniform(-0.8, 0.8, (64, 108)).astype(np.float32)

    aug = augmentor(sample)
    assert aug.shape == (64, 108)
    assert aug.dtype == np.float32
    assert aug.min() >= -1.0
    assert aug.max() <= 1.0


def test_bilstm_attention_forward():
    model = BiLSTMAttention(
        input_size=108,
        hidden_size=64,
        num_layers=2,
        num_classes=25,
        dropout=0.2,
    )
    x = torch.randn(4, 64, 108)
    logits, attn = model(x, return_attention=True)

    assert logits.shape == (4, 25)
    assert attn.shape == (4, 64, 1)

    # Attention weights must sum to 1.0 across time steps
    attn_sums = attn.squeeze(-1).sum(dim=1)
    assert torch.allclose(attn_sums, torch.ones(4), atol=1e-5)


def test_gru_baseline_forward():
    model = GRUBaseline(
        input_size=108,
        hidden_size=64,
        num_layers=1,
        num_classes=25,
    )
    x = torch.randn(4, 64, 108)
    logits, _ = model(x)
    assert logits.shape == (4, 25)


def test_build_model_factory():
    cfg = {
        "model": {
            "architecture": "bilstm_attention",
            "input_size": 108,
            "hidden_size": 128,
            "num_layers": 2,
            "num_classes": 25,
        }
    }
    model = build_model(cfg)
    assert isinstance(model, BiLSTMAttention)


def test_dataset_loading_real_files():
    manifest_path = PROJECT_ROOT / "SignBridgeAI" / "datasets" / "metadata" / "manifest_features.csv"
    processed_dir = PROJECT_ROOT / "SignBridgeAI" / "datasets" / "processed" / "pilot25"

    if not manifest_path.exists():
        pytest.skip("manifest_features.csv does not exist yet")

    train_ds = SignSequenceDataset(manifest_path, processed_dir, split="train", augment=True)
    val_ds = SignSequenceDataset(manifest_path, processed_dir, split="val", augment=False)
    test_ds = SignSequenceDataset(manifest_path, processed_dir, split="test", augment=False)

    assert len(train_ds) == 358
    assert len(val_ds) == 45
    assert len(test_ds) == 95

    x, y = train_ds[0]
    assert x.shape == (64, 108)
    assert 0 <= y.item() < 25
