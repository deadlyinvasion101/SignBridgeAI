"""Unit tests for Video Upload processing pipeline."""

import sys
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from SignBridgeAI.src.inference.predict import RealTimeSignRecognizer, process_video_file


@pytest.fixture(scope="module")
def recognizer():
    ckpt_path = PROJECT_ROOT / "SignBridgeAI" / "checkpoints" / "best.pt"
    cfg_path = PROJECT_ROOT / "SignBridgeAI" / "configs" / "pilot25.yaml"
    rec = RealTimeSignRecognizer(
        checkpoint_path=ckpt_path,
        config_path=cfg_path,
        device="cpu",  # Use CPU for deterministic lightweight testing
    )
    yield rec
    rec.close()


def test_process_video_file_hello(recognizer):
    """Verify end-to-end processing of a real test video clip."""
    video_path = PROJECT_ROOT / "SignBridgeAI" / "datasets" / "raw" / "Greetings" / "48. Hello" / "MVI_0029.MOV"
    if not video_path.exists():
        pytest.skip(f"Test video missing: {video_path}")

    result = process_video_file(video_path, recognizer, target_fps=15.0)

    assert result["label"] == "Hello"
    assert result["confidence"] > 0.80
    assert len(result["top3"]) == 3
    assert result["top3"][0][0] == "Hello"
    assert result["feature_tensor_shape"] == [64, 108]
    assert result["duration_sec"] > 0.0
    assert result["total_frames"] > 0
    assert result["latency_ms"] > 0.0


def test_process_video_file_nonexistent(recognizer):
    """Non-existent video must raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        process_video_file(Path("non_existent_clip_123.mp4"), recognizer)


def test_process_video_file_empty(tmp_path, recognizer):
    """Empty or corrupted 0-byte video file must raise ValueError."""
    empty_file = tmp_path / "empty_corrupt.mp4"
    empty_file.write_bytes(b"")

    with pytest.raises(ValueError):
        process_video_file(empty_file, recognizer)
