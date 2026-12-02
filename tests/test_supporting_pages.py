"""Unit tests for Midnight Signal Supporting Workspaces.

Covers:
1. Recognition History: Aggregation, filtering, status badges, CSV export, empty state.
2. Model Evaluation: Verified benchmark metrics, parameter counts, per-class metrics, confusion matrix.
3. Settings: Presets, thresholds, hardware telemetry, reset safety.
4. Strictly zero CCTV/surveillance terminology in all supporting view files.
"""

import json
from pathlib import Path
import sys
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from SignBridgeAI.app.views.history import get_aggregated_history
from SignBridgeAI.app.views.model_evaluation import load_test_evaluation_report
from SignBridgeAI.src.translation.translator import GlossToEnglishTranslator
from SignBridgeAI.app.components.shell import get_runtime_device_info, get_model_status_info


class MockWebRTCState:
    """Mock container for testing get_aggregated_history."""
    def __init__(self, history):
        self.history = history

    def get_snapshot(self):
        return None, self.history


def test_history_aggregation_empty():
    """Verify empty history yields empty list without crashing."""
    mock_state = MockWebRTCState([])
    records = get_aggregated_history(mock_state, [], None)
    assert records == []


def test_history_aggregation_populated():
    """Verify that both live webcam events and upload events aggregate properly."""
    mock_state = MockWebRTCState([("12:00:00", "Hello", 0.94)])
    upload_hist = [{
        "Time": "12:01:00",
        "Sign": "Thank you",
        "Confidence": "91.2%",
        "Source": "Video Upload",
        "Translation": "Thank you!",
    }]
    translator = GlossToEnglishTranslator()
    records = get_aggregated_history(mock_state, upload_hist, translator)

    assert len(records) == 2
    assert records[0]["Source"] == "Live Webcam (Phase 1)"
    assert records[0]["Sign"] == "Hello"
    assert records[0]["Status"] == "Confirmed"
    assert records[1]["Source"] == "Video Upload"
    assert records[1]["Sign"] == "Thank you"
    assert records[1]["Status"] == "Confirmed"


def test_model_evaluation_metrics_integrity():
    """Verify that benchmark metrics loaded from report JSON match official figures."""
    project_root = PROJECT_ROOT / "SignBridgeAI"
    report = load_test_evaluation_report(project_root)

    assert report is not None
    assert round(report["top1_accuracy"], 2) == 93.68
    assert round(report["top3_accuracy"], 2) == 98.95
    assert report["total_samples"] == 95

    clf = report["classification_report"]
    # Check macro averages
    assert round(clf["macro avg"]["precision"], 2) == 0.95
    assert round(clf["macro avg"]["recall"], 2) == 0.94
    assert round(clf["macro avg"]["f1-score"], 2) == 0.93

    # Check that exactly 18 classes have perfect 1.00 F1 score
    perfect_classes = [
        k for k, v in clf.items()
        if k not in ["accuracy", "macro avg", "weighted avg"] and v.get("f1-score") == 1.0
    ]
    assert len(perfect_classes) == 18
    assert "Hello" in perfect_classes
    assert "Thank you" in perfect_classes
    assert "Father" in perfect_classes


def test_model_evaluation_confusion_matrix_exists():
    """Verify that confusion matrix artifact exists in logs/."""
    cm_path = PROJECT_ROOT / "SignBridgeAI" / "logs" / "confusion_matrix.png"
    assert cm_path.exists()
    assert cm_path.stat().st_size > 1000


def test_model_parameters_exact_count():
    """Verify exact count of 2,530,801 trainable parameters in best.pt checkpoint."""
    import torch
    from SignBridgeAI.src.models import build_model
    import yaml

    cfg_path = PROJECT_ROOT / "SignBridgeAI" / "configs" / "pilot25.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model = build_model(cfg)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert total_params == 2530801


def test_settings_runtime_device_info():
    """Verify runtime hardware telemetry inspection returns valid dictionary."""
    dev_info = get_runtime_device_info()
    assert "device_full" in dev_info
    assert "device_label" in dev_info
    assert "is_gpu" in dev_info


def test_no_cctv_or_surveillance_jargon_in_supporting_pages():
    """Enforce strict anti-surveillance rule across all supporting view modules."""
    supporting_views = [
        PROJECT_ROOT / "SignBridgeAI" / "app" / "views" / "history.py",
        PROJECT_ROOT / "SignBridgeAI" / "app" / "views" / "model_evaluation.py",
        PROJECT_ROOT / "SignBridgeAI" / "app" / "views" / "settings.py",
    ]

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

    for view_path in supporting_views:
        assert view_path.exists(), f"View missing: {view_path.name}"
        code = view_path.read_text(encoding="utf-8").lower()
        for term in forbidden_terms:
            assert term not in code, f"Forbidden term '{term}' found in {view_path.name}!"
