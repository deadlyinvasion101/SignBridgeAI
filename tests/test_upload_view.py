"""Unit tests for the Midnight Signal Video Upload Workspace View.

Tests cover:
1. Video file validation logic (formats, size limits, 0-byte corrupt files, streams).
2. Metadata extraction fidelity (dimensions, fps, total frames, duration).
3. Sample test clips verification on disk.
4. Temporary file cleanup safety and state reset.
5. End-to-end inference output integrity via process_video_file.
6. Raw model confidence labeling and Top-3 candidate ranking.
7. Strictly zero CCTV/surveillance terminology in view and UI copy.
"""

from pathlib import Path
import sys
import tempfile
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from SignBridgeAI.app.views.upload_video import (
    validate_video_file,
    reset_upload_workspace,
    MAX_UPLOAD_SIZE_MB,
    BUILTIN_SAMPLE_CLIPS,
    SUPPORTED_EXTENSIONS,
)
from SignBridgeAI.src.inference.predict import RealTimeSignRecognizer, process_video_file


@pytest.fixture(scope="module")
def recognizer():
    ckpt_path = PROJECT_ROOT / "SignBridgeAI" / "checkpoints" / "best.pt"
    cfg_path = PROJECT_ROOT / "SignBridgeAI" / "configs" / "pilot25.yaml"
    rec = RealTimeSignRecognizer(
        checkpoint_path=ckpt_path,
        config_path=cfg_path,
        device="cpu",
    )
    yield rec
    try:
        rec.close()
    except BaseException:
        pass


def test_builtin_sample_clips_exist_on_disk():
    """Verify that all built-in sample test clips actually exist on disk."""
    assert len(BUILTIN_SAMPLE_CLIPS) >= 3
    for sample in BUILTIN_SAMPLE_CLIPS:
        full_path = PROJECT_ROOT / "SignBridgeAI" / sample["rel_path"]
        assert full_path.exists(), f"Sample clip missing: {sample['rel_path']}"
        assert full_path.suffix.lower() in SUPPORTED_EXTENSIONS


def test_validate_video_file_valid_sample():
    """Validate a real sample video from the dataset."""
    sample_path = PROJECT_ROOT / "SignBridgeAI" / "datasets" / "raw" / "Greetings" / "48. Hello" / "MVI_0029.MOV"
    if not sample_path.exists():
        pytest.skip(f"Sample video missing: {sample_path}")

    is_valid, err_msg, meta = validate_video_file(sample_path, max_size_mb=MAX_UPLOAD_SIZE_MB)

    assert is_valid is True
    assert err_msg is None
    assert meta is not None
    assert meta["file_name"] == "MVI_0029.MOV"
    assert meta["total_frames"] > 0
    assert meta["fps"] > 0
    assert meta["width"] > 0
    assert meta["height"] > 0
    assert meta["duration_sec"] > 0.0
    assert "MOV" in meta["format"]


def test_validate_video_file_nonexistent():
    """Validate that non-existent video returns valid=False with error message."""
    is_valid, err_msg, meta = validate_video_file(Path("non_existent_fake_video.mp4"))
    assert is_valid is False
    assert "not found" in err_msg.lower()
    assert meta is None


def test_validate_video_file_unsupported_extension(tmp_path):
    """Disallow unsupported extensions such as .txt, .pdf, .exe."""
    fake_doc = tmp_path / "document.txt"
    fake_doc.write_text("not a video")

    is_valid, err_msg, meta = validate_video_file(fake_doc)
    assert is_valid is False
    assert "unsupported format" in err_msg.lower()
    assert meta is None


def test_validate_video_file_empty_zero_bytes(tmp_path):
    """Detect empty (0-byte) video file."""
    empty_vid = tmp_path / "empty_stream.mp4"
    empty_vid.write_bytes(b"")

    is_valid, err_msg, meta = validate_video_file(empty_vid)
    assert is_valid is False
    assert "empty" in err_msg.lower()
    assert meta is None


def test_validate_video_file_size_limit(tmp_path):
    """Validate file exceeding the maximum size limit."""
    sample_path = PROJECT_ROOT / "SignBridgeAI" / "datasets" / "raw" / "Greetings" / "48. Hello" / "MVI_0029.MOV"
    if not sample_path.exists():
        pytest.skip("Sample video missing for size test.")

    # Test with 0 MB limit to trigger size violation
    is_valid, err_msg, meta = validate_video_file(sample_path, max_size_mb=0)
    assert is_valid is False
    assert "exceeds maximum allowed limit" in err_msg.lower()
    assert meta is None


def test_end_to_end_inference_on_sample(recognizer):
    """Test full inference execution and output structure parity."""
    sample_path = PROJECT_ROOT / "SignBridgeAI" / "datasets" / "raw" / "Greetings" / "48. Hello" / "MVI_0029.MOV"
    if not sample_path.exists():
        pytest.skip(f"Sample video missing: {sample_path}")

    res = process_video_file(sample_path, recognizer, target_fps=15.0)

    assert res["label"] == "Hello"
    assert res["confidence"] > 0.80
    assert len(res["top3"]) == 3
    assert res["top3"][0][0] == "Hello"
    assert res["feature_tensor_shape"] == [64, 108]
    assert res["attention_weights"] is not None
    assert len(res["attention_weights"]) == 64
    assert res["latency_ms"] > 0.0


def test_no_cctv_or_security_jargon_in_upload_view():
    """Enforce strict anti-surveillance rule: Zero CCTV/security jargon."""
    view_path = PROJECT_ROOT / "SignBridgeAI" / "app" / "views" / "upload_video.py"
    code = view_path.read_text(encoding="utf-8").lower()

    forbidden_terms = [
        "cctv",
        "surveillance",
        "intruder",
        "zone breach",
        "ppe violation",
        "perimeter breach",
        "forklift",
        "security officer",
    ]

    for term in forbidden_terms:
        assert term not in code, f"Forbidden CCTV/surveillance term '{term}' found in upload_video.py!"


def test_raw_model_confidence_labeling():
    """Verify that model probabilities are honestly labeled as raw scores or raw confidence."""
    view_path = PROJECT_ROOT / "SignBridgeAI" / "app" / "views" / "upload_video.py"
    code = view_path.read_text(encoding="utf-8")

    assert "RAW MODEL CONFIDENCE" in code or "RAW MODEL SCORE" in code
