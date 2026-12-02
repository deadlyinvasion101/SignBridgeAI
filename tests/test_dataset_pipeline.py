"""SignBridge AI — Dataset Pipeline, Vocabulary & Manifest Unit Tests.

Validates:
1. Vocabulary schema, non-empty reasons, and sample counts.
2. OpenCV video stream inspection on real files.
3. Robust handling of missing, empty (zero-byte), and corrupt video files.
4. Non-destructive downloader behavior and integrity checks.
5. Generated dataset report JSON and setup report Markdown.
"""

import csv
import json
from pathlib import Path

import pandas as pd
import pytest

from SignBridgeAI.src.data.download_dataset import (
    check_file_integrity,
    load_target_vocabulary,
)
from SignBridgeAI.src.data.inspect_dataset import (
    compute_fast_checksum,
    inspect_video_stream,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "datasets" / "raw"
METADATA_DIR = REPO_ROOT / "datasets" / "metadata"
CONFIGS_DIR = REPO_ROOT / "configs"
DOCS_DIR = REPO_ROOT / "docs"


def test_vocabulary_csv_schema_and_values():
    """Verify configs/vocabulary.csv conforms strictly to specified schema and verified values."""
    vocab_path = CONFIGS_DIR / "vocabulary.csv"
    assert vocab_path.exists(), f"Missing {vocab_path}"

    df = pd.read_csv(vocab_path)
    expected_cols = ["class_id", "sign_label", "available_samples", "selected", "selection_reason"]
    assert list(df.columns) == expected_cols, f"Column mismatch: {list(df.columns)}"

    assert len(df) == 25, f"Expected 25 pilot classes, found {len(df)}"
    assert list(df["class_id"]) == list(range(25)), "class_id must be strictly sequential 0..24"

    # All classes must have verified non-zero samples
    assert (df["available_samples"] > 0).all(), "available_samples must be positive"
    assert df["available_samples"].sum() == 498, f"Total samples must sum to 498, got {df['available_samples'].sum()}"

    # All classes selected and have non-trivial reasons
    assert (df["selected"] == True).all()  # noqa: E712
    assert (df["selection_reason"].str.len() > 15).all(), "selection_reason must provide clear rationale"


def test_inspect_video_stream_real_file():
    """Verify video inspection on a physical raw dataset file."""
    sample_file = RAW_DIR / "Adjectives" / "3. happy" / "MVI_5183.MOV"
    if not sample_file.exists():
        pytest.skip("Sample video file not available in test environment")

    info = inspect_video_stream(sample_file)
    assert info["exists"] is True
    assert info["status"] == "VALID"
    assert info["width"] == 1920
    assert info["height"] == 1080
    assert info["fps"] > 20.0
    assert info["duration_sec"] > 1.0
    assert info["frame_count"] > 30

    chksum, size_bytes = compute_fast_checksum(sample_file)
    assert len(chksum) == 16
    assert size_bytes > 1024 * 1024  # > 1MB


def test_inspect_video_stream_corrupt_and_missing(tmp_path):
    """Verify inspector gracefully handles missing, empty, and corrupt files without throwing unhandled exceptions."""
    # 1. Non-existent file
    missing = tmp_path / "nonexistent.mov"
    info_missing = inspect_video_stream(missing)
    assert info_missing["status"] == "MISSING"

    # 2. Zero-byte file
    zero_file = tmp_path / "zero.mov"
    zero_file.write_bytes(b"")
    info_zero = inspect_video_stream(zero_file)
    assert info_zero["status"] == "CORRUPT_ZERO_BYTES"

    # 3. Corrupt/Text file disguised as MOV
    corrupt_file = tmp_path / "corrupt.mov"
    corrupt_file.write_bytes(b"THIS IS NOT A VALID VIDEO CONTAINER PAYLOAD")
    info_corrupt = inspect_video_stream(corrupt_file)
    assert info_corrupt["status"] == "CORRUPT_UNREADABLE"

    # 4. Fast checksum handles empty file safely
    chksum_empty, sz_empty = compute_fast_checksum(zero_file)
    assert sz_empty == 0
    assert len(chksum_empty) == 16


def test_downloader_vocabulary_loader():
    """Verify downloader parses vocabulary.csv correctly."""
    vocab_path = CONFIGS_DIR / "vocabulary.csv"
    items = load_target_vocabulary(vocab_path)
    assert len(items) == 25
    assert items[0]["class_id"] == 0
    assert items[0]["sign_label"] == "Hello"
    assert items[0]["available_samples"] == 21


def test_downloader_check_file_integrity(tmp_path):
    """Verify downloader integrity checks detect valid containers vs invalid files."""
    valid_stub = tmp_path / "stub.mov"
    # Create fake QuickTime header with 'ftyp'
    valid_stub.write_bytes(b"\x00\x00\x00\x14ftypqt  \x00\x00\x00\x00qt  " + b"\x00" * 2000)
    is_ok, reason = check_file_integrity(valid_stub)
    assert is_ok is True

    # Empty file
    empty_stub = tmp_path / "empty.mov"
    empty_stub.write_bytes(b"")
    is_ok_empty, reason_empty = check_file_integrity(empty_stub)
    assert is_ok_empty is False
    assert "Zero-byte" in reason_empty


def test_dataset_report_json_and_markdown_exist():
    """Verify dataset_report.json and dataset_setup_report.md exist and contain expected metrics."""
    report_json_path = METADATA_DIR / "dataset_report.json"
    assert report_json_path.exists(), f"Missing {report_json_path}"

    with open(report_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    summary = data.get("summary", {})
    assert summary.get("total_files") == 498
    assert summary.get("total_classes") == 25
    assert summary.get("valid_files") == 498
    assert summary.get("corrupt_files") == 0
    assert summary.get("total_size_gb") > 5.0
    assert summary.get("splits_distribution", {}).get("train") == 358
    assert summary.get("splits_distribution", {}).get("val") == 45
    assert summary.get("splits_distribution", {}).get("test") == 95

    report_md_path = DOCS_DIR / "dataset_setup_report.md"
    assert report_md_path.exists(), f"Missing {report_md_path}"
    content = report_md_path.read_text(encoding="utf-8")
    assert "SignBridge AI — Dataset Setup & Inspection Report" in content
    assert "Executive Summary" in content
    assert "498" in content
