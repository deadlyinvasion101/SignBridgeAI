"""SignBridge AI — Model Evaluation Dual-Mode Integration Tests.

Validates:
1. Phase 1 evaluation report loading and benchmark metrics (93.68% Top-1, 95 samples).
2. Phase 2 evaluation artifacts dynamic loading (`evaluation_metrics.json`, `training_history.json`).
3. Sourcing of actual artifact values (Top-1 58.33%, Top-3 87.50%, Macro F1 0.49, Signer 6).
4. Confusion matrix data integrity (24x24, 24 labels matching held-out test split).
5. Training history progression (80 epochs, best epoch 66, loss and accuracy metrics).
6. Dynamic J/Z trajectory DTW evaluation metrics (Signer 5 val 100%, Signer 6 test 50%).
7. Graceful handling of missing and malformed evaluation artifacts.
8. Render execution of both Phase 1 and Phase 2 evaluation views without crashing.
9. Evaluation mode switching and state preservation.
"""

import json
from pathlib import Path
import sys
from unittest.mock import MagicMock, patch
import pytest
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from SignBridgeAI.app.views.model_evaluation import (
    load_test_evaluation_report,
    load_phase2_evaluation_artifacts,
    render_model_evaluation_page,
    _render_phase1_evaluation,
    _render_phase2_evaluation,
)


# ==============================================================================
# PHASE 1 ARTIFACT LOADING & METRICS
# ==============================================================================
def test_phase1_evaluation_report_loading():
    """Verify Phase 1 evaluation report loads from disk and matches official benchmark figures."""
    project_root = PROJECT_ROOT / "SignBridgeAI"
    report = load_test_evaluation_report(project_root)

    assert report is not None, "Failed to load Phase 1 evaluation report."
    assert round(report["top1_accuracy"], 2) == 93.68
    assert round(report["top3_accuracy"], 2) == 98.95
    assert report["total_samples"] == 95

    clf = report["classification_report"]
    assert round(clf["macro avg"]["precision"], 2) == 0.95
    assert round(clf["macro avg"]["recall"], 2) == 0.94
    assert round(clf["macro avg"]["f1-score"], 2) == 0.93


# ==============================================================================
# PHASE 2 ARTIFACT LOADING & METRICS SOURCING
# ==============================================================================
def test_phase2_evaluation_artifacts_loading():
    """Verify Phase 2 evaluation artifacts dynamically load without error."""
    project_root = PROJECT_ROOT / "SignBridgeAI"
    metrics_data, history_data = load_phase2_evaluation_artifacts(project_root)

    assert metrics_data is not None, "Failed to load Phase 2 evaluation_metrics.json"
    assert history_data is not None, "Failed to load Phase 2 training_history.json"
    assert "static_evaluation" in metrics_data
    assert "dynamic_evaluation" in metrics_data
    assert "history" in history_data


def test_phase2_metric_values_sourced_from_artifacts():
    """Verify that Phase 2 metrics are sourced directly from evaluation_metrics.json."""
    project_root = PROJECT_ROOT / "SignBridgeAI"
    metrics_data, _ = load_phase2_evaluation_artifacts(project_root)

    assert metrics_data is not None
    test_eval = metrics_data["static_evaluation"]["held_out_test_signer6"]

    # Official held-out test metrics on Signer 6
    assert round(test_eval["top1_accuracy"] * 100, 2) == 58.33
    assert round(test_eval["top3_accuracy"] * 100, 2) == 87.50
    assert round(test_eval["macro_f1"], 4) == 0.4861
    assert test_eval["total_samples"] == 48
    assert test_eval["num_classes_in_split"] == 24
    assert metrics_data["checkpoint_epoch"] == 66


def test_phase2_confusion_matrix_data_integrity():
    """Verify Phase 2 24x24 confusion matrix matches held-out test class labels."""
    project_root = PROJECT_ROOT / "SignBridgeAI"
    metrics_data, _ = load_phase2_evaluation_artifacts(project_root)

    assert metrics_data is not None
    test_eval = metrics_data["static_evaluation"]["held_out_test_signer6"]

    cm = test_eval["confusion_matrix"]
    labels = test_eval["confusion_matrix_labels"]

    assert len(cm) == 24
    assert len(labels) == 24
    assert all(len(row) == 24 for row in cm)
    # Verify labels are the 24 static letters A-Y (excluding J and Z)
    assert "A" in labels
    assert "B" in labels
    assert "Y" in labels
    assert "J" not in labels
    assert "Z" not in labels
    assert "0" not in labels


def test_phase2_training_history_integrity():
    """Verify Phase 2 training curves source actual recorded epochs from training_history.json."""
    project_root = PROJECT_ROOT / "SignBridgeAI"
    _, history_data = load_phase2_evaluation_artifacts(project_root)

    assert history_data is not None
    hist = history_data["history"]

    assert len(hist) == 80, f"Expected 80 recorded epochs, found {len(hist)}"
    assert history_data["best_epoch"] == 66
    assert round(history_data["best_val_loss"], 4) == 1.7289
    assert round(history_data["best_val_acc"], 4) == 0.7069

    # Verify first and last epoch structure
    for key in ["epoch", "train_loss", "train_acc", "val_loss", "val_top1_acc", "val_top3_acc"]:
        assert key in hist[0]
        assert key in hist[-1]


def test_phase2_dynamic_jz_evaluation_metrics():
    """Verify Phase 2 dynamic J and Z DTW trajectory evaluation results."""
    project_root = PROJECT_ROOT / "SignBridgeAI"
    metrics_data, _ = load_phase2_evaluation_artifacts(project_root)

    assert metrics_data is not None
    dyn_eval = metrics_data["dynamic_evaluation"]

    # Validation (Signer 5): 2/2 correct (100%)
    val_dyn = dyn_eval["validation_signer5"]
    assert val_dyn["total_samples"] == 2
    assert val_dyn["correct_predictions"] == 2
    assert val_dyn["accuracy"] == 1.0

    # Held-out test (Signer 6): 1/2 correct (50%)
    test_dyn = dyn_eval["held_out_test_signer6"]
    assert test_dyn["total_samples"] == 2
    assert test_dyn["correct_predictions"] == 1
    assert test_dyn["accuracy"] == 0.5
    assert "exploratory_warning" in test_dyn


# ==============================================================================
# MISSING & MALFORMED ARTIFACT RESILIENCE
# ==============================================================================
def test_missing_phase2_artifacts_handling(tmp_path):
    """Verify load_phase2_evaluation_artifacts returns (None, None) gracefully if files are missing."""
    empty_root = tmp_path / "empty_project"
    empty_root.mkdir()

    metrics_data, history_data = load_phase2_evaluation_artifacts(empty_root)
    assert metrics_data is None
    assert history_data is None


def test_malformed_phase2_artifacts_handling(tmp_path):
    """Verify corrupt JSON files return None without unhandled exception."""
    corrupt_root = tmp_path / "corrupt_project"
    ckpt_dir = corrupt_root / "checkpoints" / "phase2_alphabet"
    ckpt_dir.mkdir(parents=True)

    # Write invalid JSON
    (ckpt_dir / "evaluation_metrics.json").write_text("{invalid_json: true", encoding="utf-8")
    (ckpt_dir / "training_history.json").write_text("not json at all", encoding="utf-8")

    metrics_data, history_data = load_phase2_evaluation_artifacts(corrupt_root)
    assert metrics_data is None
    assert history_data is None


# ==============================================================================
# UI RENDERING & MODE SWITCHING
# ==============================================================================
def mock_columns(spec, **kwargs):
    """Dynamic columns mock supporting both integer counts and ratio lists."""
    n = spec if isinstance(spec, int) else len(spec)
    return [MagicMock() for _ in range(n)]


def test_render_model_evaluation_page_phase1_mode():
    """Verify render_model_evaluation_page renders Phase 1 mode without error."""
    st.session_state["eval_mode"] = "word_signs"
    ckpt_path = PROJECT_ROOT / "SignBridgeAI" / "checkpoints" / "best.pt"

    with patch("streamlit.radio", return_value="Word Signs (Phase 1)"), \
         patch("streamlit.columns", side_effect=mock_columns), \
         patch("streamlit.tabs", return_value=[MagicMock() for _ in range(4)]), \
         patch("streamlit.expander", return_value=MagicMock()), \
         patch("streamlit.write"), \
         patch("streamlit.divider"), \
         patch("streamlit.dataframe"), \
         patch("streamlit.image"), \
         patch("streamlit.selectbox", return_value="Hello"):
        render_model_evaluation_page(ckpt_path)

    assert st.session_state["eval_mode"] == "word_signs"


def test_render_model_evaluation_page_phase2_mode():
    """Verify render_model_evaluation_page renders Phase 2 mode without error."""
    st.session_state["eval_mode"] = "alphabet"
    ckpt_path = PROJECT_ROOT / "SignBridgeAI" / "checkpoints" / "best.pt"

    with patch("streamlit.radio", return_value="Alphabet & Numerals (Phase 2)"), \
         patch("streamlit.columns", side_effect=mock_columns), \
         patch("streamlit.tabs", return_value=[MagicMock() for _ in range(4)]), \
         patch("streamlit.expander", return_value=MagicMock()), \
         patch("streamlit.write"), \
         patch("streamlit.divider"), \
         patch("streamlit.dataframe"), \
         patch("streamlit.pyplot"), \
         patch("streamlit.bar_chart"), \
         patch("streamlit.line_chart"), \
         patch("streamlit.selectbox", return_value="A"):
        render_model_evaluation_page(ckpt_path)

    assert st.session_state["eval_mode"] == "alphabet"


def test_mode_switching_state_toggle():
    """Verify toggling between evaluation modes updates session state correctly."""
    st.session_state["eval_mode"] = "word_signs"
    ckpt_path = PROJECT_ROOT / "SignBridgeAI" / "checkpoints" / "best.pt"

    # Simulate user selecting Alphabet & Numerals (Phase 2)
    with patch("streamlit.radio", return_value="Alphabet & Numerals (Phase 2)"), \
         patch("streamlit.rerun") as mock_rerun:
        render_model_evaluation_page(ckpt_path)
        assert st.session_state["eval_mode"] == "alphabet"
        mock_rerun.assert_called_once()
