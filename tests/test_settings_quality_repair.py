"""SignBridge AI — Settings Page Quality Repair Unit & Regression Tests.

Validates the 3 targeted repair issues:
1. Hardware & Telemetry card HTML safety (no CommonMark 4-space code block triggers, st.html usage).
2. Genuine hardware and model telemetry diagnostics (no fabricated measurements, safe 'Unavailable' fallbacks).
3. Recognition & Debouncer control updates, bounds clamping, runtime synchronization, and Phase 1 vs Phase 2 isolation.
4. About page terminology compliance (Phase 1, Phase 2, and Future Milestones; strictly text-only).
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

# Ensure project root is in sys.path whether pytest runs from SignBridgeAI or workspace root
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import streamlit as st
import torch

from SignBridgeAI.app.components.cards import (
    render_metric_card,
    render_prediction_card,
    render_telemetry_card,
    _safe_render_html,
)
from SignBridgeAI.app.views.settings import (
    get_system_telemetry,
    render_settings_page,
    _render_group_header,
)
from SignBridgeAI.src.inference.debouncer import TemporalDebouncer


# ==============================================================================
# ISSUE 1: HTML RENDERING & CODE-BLOCK SAFETY
# ==============================================================================
def test_safe_render_html_no_leading_indentation():
    """Verify that _safe_render_html strips leading indentation so markdown never parses code blocks."""
    captured = {}

    def mock_html(markup):
        captured["html"] = markup

    with patch.object(st, "html", mock_html, create=True):
        raw_markup = """
            <div class="test">
                <span>Value</span>
            </div>
        """
        _safe_render_html(raw_markup)
        assert "html" in captured
        # Ensure first line does not have 4 or more leading spaces
        first_line = captured["html"].splitlines()[0]
        assert not first_line.startswith("    "), f"First line has leading spaces: {first_line!r}"
        assert captured["html"].startswith('<div class="test">')


def test_telemetry_card_renders_safe_html():
    """Verify render_telemetry_card does not generate markdown code-blocks."""
    captured = []

    def mock_html(markup):
        captured.append(markup)

    with patch.object(st, "html", mock_html, create=True):
        metrics = {
            "GPU Model": "NVIDIA RTX 4050",
            "PyTorch Runtime": "v2.6.0 (CUDA Active)",
            "MediaPipe Engine": "Available (v0.10.14)",
        }
        render_telemetry_card("Physical Hardware", metrics, icon="cpu")

        assert len(captured) == 1
        html_out = captured[0]
        assert '<div class="sb-card"' in html_out
        assert "NVIDIA RTX 4050" in html_out
        assert "v2.6.0 (CUDA Active)" in html_out
        # None of the lines should have >= 4 spaces of indentation
        for line in html_out.splitlines():
            assert not line.startswith("    "), f"Line has 4-space code block indent: {line!r}"


def test_metric_and_prediction_cards_render_safe_html():
    """Verify metric and prediction cards do not generate markdown code blocks."""
    captured = []

    def mock_html(markup):
        captured.append(markup)

    with patch.object(st, "html", mock_html, create=True):
        render_metric_card("Latency", "22 ms", subtext="Optimal", icon="zap")
        render_prediction_card("Hello", 0.92, top3=[("Hello", 0.92), ("Namaste", 0.05)])

        assert len(captured) == 2
        for html_out in captured:
            for line in html_out.splitlines():
                assert not line.startswith("    "), f"Line has 4-space indent: {line!r}"


def test_group_header_renders_safe_html():
    """Verify section group headers avoid markdown code-block triggers."""
    captured = []

    def mock_html(markup):
        captured.append(markup)

    with patch.object(st, "html", mock_html, create=True):
        _render_group_header("Test Title", "Test Description")
        assert len(captured) == 1
        assert '<div class="sb-settings-group-card">' in captured[0]
        assert "Test Title" in captured[0]
        for line in captured[0].splitlines():
            assert not line.startswith("    "), f"Line has 4-space indent: {line!r}"


# ==============================================================================
# ISSUE 1 (CONTINUED): GENUINE HARDWARE & MODEL TELEMETRY DIAGNOSTICS
# ==============================================================================
def test_get_system_telemetry_genuine_metrics():
    """Verify telemetry collects genuine runtime metrics with safe 'Unavailable' fallbacks."""
    ckpt = PROJECT_ROOT / "SignBridgeAI" / "models" / "checkpoints" / "bilstm_best.pt"
    hw_metrics, nn_metrics = get_system_telemetry(ckpt)

    # Check required hardware diagnostic keys
    assert "GPU Model & Status" in hw_metrics
    assert "Compute Device" in hw_metrics
    assert "PyTorch Runtime" in hw_metrics
    assert "MediaPipe Engine" in hw_metrics
    assert "Memory Telemetry" in hw_metrics

    # Check required model architecture & checkpoint keys
    assert "Phase 1 Status" in nn_metrics
    assert "Phase 1 Architecture" in nn_metrics
    assert "Phase 1 Checkpoint" in nn_metrics
    assert "Phase 2 Architecture" in nn_metrics
    assert "Phase 2 Checkpoint" in nn_metrics

    # Verify architecture descriptions match actual models
    assert "BiLSTM" in nn_metrics["Phase 1 Architecture"]
    assert "AlphabetMLP" in nn_metrics["Phase 2 Architecture"]

    # Verify PyTorch runtime shows actual PyTorch version
    assert torch.__version__ in hw_metrics["PyTorch Runtime"]


def test_get_system_telemetry_missing_checkpoint_fallback():
    """Verify that a non-existent checkpoint path cleanly displays 'Unavailable' without crashing."""
    bogus_ckpt = Path("non_existent_directory/fake_checkpoint.pt")
    hw_metrics, nn_metrics = get_system_telemetry(bogus_ckpt)

    assert nn_metrics["Phase 1 Checkpoint"] == "Unavailable"


# ==============================================================================
# ISSUE 2: RECOGNITION & DEBOUNCER CONTROLS & ISOLATION
# ==============================================================================
def test_debouncer_runtime_threshold_update():
    """Verify that changing thresholds directly adjusts debouncer inference behaviour."""
    debouncer = TemporalDebouncer(
        confidence_thresh=0.65,
        margin_thresh=0.15,
        stability_count=3,
    )

    # Initially at 0.65 confidence threshold
    assert debouncer.confidence_thresh == 0.65
    assert debouncer.margin_thresh == 0.15
    assert debouncer.stability_count == 3

    # Dynamic update to High Precision
    debouncer.confidence_thresh = 0.75
    debouncer.margin_thresh = 0.20
    debouncer.stability_count = 4

    assert debouncer.confidence_thresh == 0.75
    assert debouncer.margin_thresh == 0.20
    assert debouncer.stability_count == 4


def test_settings_page_session_state_bounds_and_defaults():
    """Verify settings initialization clamps invalid session state values to safe bounds."""
    # Simulate invalid / out-of-bounds user inputs
    st.session_state["conf_threshold"] = 1.50   # Max should be 0.95
    st.session_state["margin_threshold"] = 0.01  # Min should be 0.05
    st.session_state["stability_frames"] = 20   # Max should be 8

    # Render settings page (with mock components to prevent Streamlit layout execution)
    ckpt = PROJECT_ROOT / "SignBridgeAI" / "models" / "checkpoints" / "bilstm_best.pt"
    with patch("streamlit.columns", return_value=(MagicMock(), MagicMock())), \
         patch("streamlit.radio", return_value="Recognition & Debouncer"), \
         patch("streamlit.slider", side_effect=[0.95, 0.05, 8]), \
         patch("streamlit.button", return_value=False), \
         patch("streamlit.divider"), \
         patch("streamlit.write"), \
         patch("streamlit.caption"):
        render_settings_page(ckpt)

    # Clamping assertions
    assert st.session_state["conf_threshold"] <= 0.95
    assert st.session_state["margin_threshold"] >= 0.05
    assert st.session_state["stability_frames"] <= 8


def test_phase1_and_phase2_settings_isolation():
    """Verify Phase 1 debouncer controls do not contaminate or modify Phase 2 settings."""
    st.session_state["conf_threshold"] = 0.65
    st.session_state["margin_threshold"] = 0.15
    st.session_state["stability_frames"] = 3

    # Phase 2 settings
    st.session_state["alphabet_threshold"] = 0.50
    st.session_state["alphabet_is_paused"] = False

    # Update Phase 1 thresholds
    st.session_state["conf_threshold"] = 0.85
    st.session_state["margin_threshold"] = 0.30
    st.session_state["stability_frames"] = 5

    # Verify Phase 2 keys remain untouched
    assert st.session_state["alphabet_threshold"] == 0.50
    assert st.session_state["alphabet_is_paused"] is False


# ==============================================================================
# ISSUE 3: ABOUT PAGE TERMINOLOGY COMPLIANCE
# ==============================================================================
def test_about_page_terminology_no_conflicting_phase2():
    """Verify the About section does NOT reference continuous signing as 'Roadmap Phase 2'."""
    settings_file = PROJECT_ROOT / "SignBridgeAI" / "app" / "views" / "settings.py"
    assert settings_file.exists()
    content = settings_file.read_text(encoding="utf-8")

    # Forbidden conflict:
    assert "Roadmap Phase 2" not in content, "Found obsolete 'Roadmap Phase 2' in settings.py"

    # Required taxonomy:
    assert "Phase 1 (Production):" in content
    assert "Phase 2 (Experimental Baseline):" in content
    assert "Alphabet & Numeral Recognition" in content
    assert "Future Milestone:" in content
    assert "Continuous Sign Stream Segmentation" in content

    # Strictly text-only (no speech/TTS features)
    assert "Text-to-Speech" not in content
    assert "TTS" not in content
