"""Unit tests for SignBridge AI data ingestion and split management."""

import sys
from pathlib import Path

# Add project root and src to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pytest
from src.data.download import normalize_path, load_target_classes
from src.data.splits import match_video_to_class, load_config_signs
from src.data.verify_dataset import inspect_video_file


def test_normalize_path():
    assert normalize_path("Greetings/48. Hello") == "greetings/48. hello"
    assert normalize_path("Days_and_Time\\73. Today") == "days and time/73. today"
    assert normalize_path("People//61. Father/") == "people/61. father"


def test_load_target_classes_yaml():
    config_path = Path(__file__).resolve().parent.parent / "configs" / "pilot25.yaml"
    targets = load_target_classes(config_path)
    assert len(targets) == 25
    assert targets[0]["gloss"] == "HELLO"
    assert targets[0]["category"] == "Greetings"
    assert targets[-1]["gloss"] == "POLICE"
    assert targets[-1]["category"] == "Jobs"


def test_load_target_classes_csv():
    config_path = Path(__file__).resolve().parent.parent / "configs" / "vocabulary_proposal.csv"
    targets = load_target_classes(config_path)
    assert len(targets) == 25
    assert targets[0]["gloss"] == "HELLO"
    assert targets[4]["gloss"] == "GOOD-MORNING"


def test_match_video_to_class():
    config_path = Path(__file__).resolve().parent.parent / "configs" / "pilot25.yaml"
    signs = load_config_signs(config_path)
    raw_dir = Path("/mock/datasets/raw")

    # Simulate path matching
    mock_file = raw_dir / "Greetings" / "48. Hello" / "MVI_0001.MOV"
    matched = match_video_to_class(mock_file, raw_dir, signs)
    assert matched is not None
    assert matched["gloss"] == "HELLO"

    mock_invalid = raw_dir / "Unrelated" / "999. None" / "clip.MOV"
    assert match_video_to_class(mock_invalid, raw_dir, signs) is None


def test_inspect_video_file_nonexistent():
    res = inspect_video_file(Path("nonexistent_video_path.mov"))
    assert res["exists"] is False
    assert res["is_readable"] is False
    assert "does not exist" in res["error"]
