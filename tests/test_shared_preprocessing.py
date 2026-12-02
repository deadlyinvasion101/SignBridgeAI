"""Unit tests proving numerical and tensor parity across shared preprocessing."""

import sys
from pathlib import Path
import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from SignBridgeAI.src.features.processor import (
    FEATURE_DIM,
    build_frame_features,
    normalize_part,
    resample_sequence,
)
from SignBridgeAI.src.inference.predict import RealTimeSignRecognizer


@pytest.fixture(scope="module")
def recognizer():
    ckpt_path = PROJECT_ROOT / "SignBridgeAI" / "checkpoints" / "best.pt"
    cfg_path = PROJECT_ROOT / "SignBridgeAI" / "configs" / "pilot25.yaml"
    rec = RealTimeSignRecognizer(
        checkpoint_path=ckpt_path,
        config_path=cfg_path,
        device="cpu",
    )
    try:
        yield rec
    finally:
        rec.close()


def test_shared_feature_pipeline_numerical_identity(recognizer):
    """Verifies that frame-by-frame webcam extraction and batch sequence extraction

    use the exact same mathematical tensor conventions and produce identical logits.
    """
    # Create deterministic synthetic sequence of frames
    np.random.seed(42)
    fake_sequence = np.random.uniform(-0.9, 0.9, (45, FEATURE_DIM)).astype(np.float32)

    # Path A: Resample directly (as in batch video upload)
    resampled_upload = resample_sequence(fake_sequence, target_len=64)

    # Path B: Stream frame-by-frame into buffer (as in webcam debouncer)
    from SignBridgeAI.src.inference.debouncer import TemporalDebouncer
    debouncer = TemporalDebouncer(window_size=50, min_frames=10)
    for row in fake_sequence:
        debouncer.add_frame_features(row)
    resampled_webcam = debouncer.get_resampled_sequence(target_len=64)

    # Both paths must yield identical (64, 108) feature arrays
    assert resampled_upload.shape == (64, 108)
    assert resampled_webcam.shape == (64, 108)
    assert np.allclose(resampled_upload, resampled_webcam, atol=1e-5)

    # Both paths must yield identical model logits
    t_upload = torch.from_numpy(resampled_upload).unsqueeze(0)
    t_webcam = torch.from_numpy(resampled_webcam).unsqueeze(0)

    with torch.inference_mode():
        logits_upload, _ = recognizer.model(t_upload)
        logits_webcam, _ = recognizer.model(t_webcam)

    assert torch.allclose(logits_upload, logits_webcam, atol=1e-5)
