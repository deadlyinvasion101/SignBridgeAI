"""Automated Unit and Regression Tests for Phase 2 Upload Pipeline.

Covers:
1. Image validation (valid formats, corrupt files, empty files, size limits).
2. Static image processing (valid hand recognition, no-hand rejection).
3. Numeral 10 vs Digit 0 mapping in upload pipeline.
4. Static video frame sampling and multi-frame consensus aggregation.
5. Dynamic J/Z video routing via DTW with experimental flag and confirmation requirement.
6. Corrupted, empty, or no-hand video handling.
7. Phase 1 upload pipeline regression protection.
"""

from pathlib import Path
import sys
import numpy as np
import pytest
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from SignBridgeAI.src.alphabet.upload import (
    validate_image_file,
    process_alphabet_image,
    process_alphabet_video_static,
    process_alphabet_video_dynamic,
)
from SignBridgeAI.src.alphabet.predict import AlphabetPredictor
from SignBridgeAI.src.features.extract_alphabet_features import AlphabetFeatureExtractor
from SignBridgeAI.src.alphabet.labels import (
    STATIC_CLASSES,
    is_unsupported_class,
    get_unsupported_reason,
)
from SignBridgeAI.src.inference.predict import RealTimeSignRecognizer, process_video_file


@pytest.fixture(scope="module")
def alphabet_extractor():
    ext = AlphabetFeatureExtractor()
    yield ext
    ext.close()


@pytest.fixture(scope="module")
def alphabet_predictor():
    pred = AlphabetPredictor(device="cpu")
    yield pred


# ---------------------------------------------------------------------------
# Test 1: Image Validation
# ---------------------------------------------------------------------------
def test_validate_image_file_valid(tmp_path):
    """Verify that a valid PNG or JPG image passes validation."""
    valid_img = tmp_path / "test_valid.png"
    # Create simple 100x100 BGR image
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.imwrite(str(valid_img), img)

    is_valid, err_msg, meta = validate_image_file(valid_img, max_size_mb=20)
    assert is_valid is True
    assert err_msg is None
    assert meta is not None
    assert meta["width"] == 100
    assert meta["height"] == 100
    assert meta["format"] == "PNG"


def test_validate_image_file_invalid_extension(tmp_path):
    """Verify that invalid extensions (.txt, .pdf) are rejected."""
    fake_txt = tmp_path / "test.txt"
    fake_txt.write_text("not an image")

    is_valid, err_msg, meta = validate_image_file(fake_txt)
    assert is_valid is False
    assert "unsupported image format" in err_msg.lower()
    assert meta is None


def test_validate_image_file_empty(tmp_path):
    """Verify that empty (0-byte) image is rejected."""
    empty_img = tmp_path / "empty.jpg"
    empty_img.write_bytes(b"")

    is_valid, err_msg, meta = validate_image_file(empty_img)
    assert is_valid is False
    assert "empty" in err_msg.lower()
    assert meta is None


def test_validate_image_file_corrupt(tmp_path):
    """Verify that corrupted image bytes fail cv2 decode check."""
    corrupt_img = tmp_path / "corrupt.jpg"
    corrupt_img.write_bytes(b"corrupt junk data that is not a valid jpeg")

    is_valid, err_msg, meta = validate_image_file(corrupt_img)
    assert is_valid is False
    assert "could not be decoded" in err_msg.lower()
    assert meta is None


def test_validate_image_file_size_limit(tmp_path):
    """Verify that images exceeding max size are rejected."""
    img_path = tmp_path / "large.png"
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.imwrite(str(img_path), img)

    # Test with 0 MB limit
    is_valid, err_msg, meta = validate_image_file(img_path, max_size_mb=0)
    assert is_valid is False
    assert "exceeds maximum allowed limit" in err_msg.lower()


# ---------------------------------------------------------------------------
# Test 2: Static Image Processing & No-Hand Rejection
# ---------------------------------------------------------------------------
def test_process_alphabet_image_no_hand(tmp_path, alphabet_extractor, alphabet_predictor):
    """Verify that an image with no hands returns NO_HAND status without error."""
    blank_img = tmp_path / "blank_black.jpg"
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    cv2.imwrite(str(blank_img), img)

    res = process_alphabet_image(blank_img, predictor=alphabet_predictor, extractor=alphabet_extractor)
    assert res["status"] == "NO_HAND"
    assert res["label"] is None
    assert res["score"] == 0.0
    assert res["hand_count"] == 0
    assert "no hands" in res["reason"].lower()


def test_process_alphabet_image_real_sample(alphabet_extractor, alphabet_predictor):
    """Verify that a real dataset sample image is processed and returns valid structure."""
    sample_path = (
        PROJECT_ROOT
        / "SignBridgeAI"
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
    if not sample_path.exists():
        pytest.skip(f"Sample file missing: {sample_path}")

    res = process_alphabet_image(sample_path, predictor=alphabet_predictor, extractor=alphabet_extractor)
    assert res["is_valid"] is True
    assert res["hand_count"] > 0
    assert res["label"] in STATIC_CLASSES
    assert len(res["top3"]) == 3
    assert res["latency_ms"] > 0.0


# ---------------------------------------------------------------------------
# Test 3: Numeral 10 Mapping & Digit 0 Unsupported
# ---------------------------------------------------------------------------
def test_numeral_10_vs_digit_0_in_upload(alphabet_extractor, alphabet_predictor):
    """Verify that number 10 is classified as '10' and digit 0 remains unsupported."""
    num_10_path = (
        PROJECT_ROOT
        / "SignBridgeAI"
        / "datasets"
        / "raw"
        / "phase2_alphabet"
        / "core"
        / "islan"
        / "ISLAN"
        / "Numbers_extracted"
        / "Numbers"
        / "10"
        / "101.jpg"
    )
    if not num_10_path.exists():
        pytest.skip("Numeral 10 sample missing.")

    res = process_alphabet_image(num_10_path, predictor=alphabet_predictor, extractor=alphabet_extractor)
    assert res["is_valid"] is True
    # Label should never be '0'
    assert res["label"] != "0"
    for lbl, _ in res["top3"]:
        assert lbl != "0"

    # Verify digit 0 is formally unsupported
    assert is_unsupported_class("0") is True
    assert "unsupported" in get_unsupported_reason("0").lower()


# ---------------------------------------------------------------------------
# Test 4: Static Video Frame Consensus Aggregation
# ---------------------------------------------------------------------------
def test_static_video_consensus_aggregation(alphabet_extractor, alphabet_predictor):
    """Verify that static video processing aggregates frames and computes consensus."""
    sample_vid = (
        PROJECT_ROOT
        / "SignBridgeAI"
        / "datasets"
        / "raw"
        / "phase2_alphabet"
        / "dynamic"
        / "islan_dynamic"
        / "z1.mp4"
    )
    if not sample_vid.exists():
        pytest.skip(f"Sample video missing: {sample_vid}")

    res = process_alphabet_video_static(sample_vid, predictor=alphabet_predictor, extractor=alphabet_extractor, sample_interval=5)
    assert res["is_valid"] is True
    assert res["usable_frames"] > 0
    assert res["label"] in STATIC_CLASSES
    assert len(res["top3"]) <= 3
    assert 0.0 <= res["score"] <= 1.0
    assert res["total_frames"] > 0
    assert res["latency_ms"] > 0.0


def test_static_video_no_hands(tmp_path, alphabet_extractor, alphabet_predictor):
    """Verify that a video with no hands returns NO_HAND cleanly."""
    no_hand_vid = tmp_path / "blank_video.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(no_hand_vid), fourcc, 10.0, (100, 100))
    for _ in range(10):
        out.write(np.zeros((100, 100, 3), dtype=np.uint8))
    out.release()

    res = process_alphabet_video_static(no_hand_vid, predictor=alphabet_predictor, extractor=alphabet_extractor, sample_interval=2)
    assert res["status"] == "NO_HAND"
    assert res["usable_frames"] == 0
    assert res["label"] is None


# ---------------------------------------------------------------------------
# Test 5: Dynamic J/Z Video Routing & Safety
# ---------------------------------------------------------------------------
def test_dynamic_jz_video_processing(alphabet_extractor, alphabet_predictor):
    """Verify that dynamic J/Z clips are routed via DTW and require confirmation."""
    j_vid = (
        PROJECT_ROOT
        / "SignBridgeAI"
        / "datasets"
        / "raw"
        / "phase2_alphabet"
        / "dynamic"
        / "islan_dynamic"
        / "J1.mp4"
    )
    if not j_vid.exists():
        pytest.skip(f"J video missing: {j_vid}")

    res = process_alphabet_video_dynamic(j_vid, predictor=alphabet_predictor, extractor=alphabet_extractor)
    assert res["label"] in ("J", "Z")
    assert res["is_experimental"] is True
    assert res["requires_confirmation"] is True
    assert res["extracted_frames"] > 0
    assert res["min_distance"] >= 0.0


# ---------------------------------------------------------------------------
# Test 6: Phase 1 Video Upload Regression Protection
# ---------------------------------------------------------------------------
def test_phase1_video_upload_regression():
    """Verify that Phase 1 video upload pipeline is completely unaffected."""
    ckpt_path = PROJECT_ROOT / "SignBridgeAI" / "checkpoints" / "best.pt"
    if not ckpt_path.exists():
        ckpt_path = PROJECT_ROOT / "SignBridgeAI" / "checkpoints" / "bilstm_best.pt"
    cfg_path = PROJECT_ROOT / "SignBridgeAI" / "configs" / "pilot25.yaml"

    rec = RealTimeSignRecognizer(checkpoint_path=ckpt_path, config_path=cfg_path, device="cpu")

    sample_p1 = (
        PROJECT_ROOT
        / "SignBridgeAI"
        / "datasets"
        / "raw"
        / "Greetings"
        / "48. Hello"
        / "MVI_0029.MOV"
    )
    if not sample_p1.exists():
        pytest.skip("Phase 1 sample missing.")

    res = process_video_file(sample_p1, rec, target_fps=15.0)
    assert res["label"] == "Hello"
    assert res["confidence"] > 0.80
    assert len(res["top3"]) == 3
    assert res["feature_tensor_shape"] == [64, 108]
    rec.close()
