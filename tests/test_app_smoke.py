"""Smoke tests for Streamlit application components."""

import sys
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def test_app_imports_cleanly():
    """Verify all application dependencies and core modules import without error."""
    import streamlit
    import streamlit_webrtc
    from SignBridgeAI.src.inference.debouncer import TemporalDebouncer
    from SignBridgeAI.src.inference.predict import RealTimeSignRecognizer, process_video_file
    from SignBridgeAI.src.translation.translator import GlossToEnglishTranslator


def test_model_loading_and_parameter_count():
    """Verify that cached model loading succeeds and reports the exact parameter count."""
    from SignBridgeAI.app.app import load_sign_recognizer

    recognizer, total_params = load_sign_recognizer()
    assert recognizer is not None
    # Verified exact parameter count of bilstm_best.pt
    assert total_params == 2530801
    assert recognizer.model is not None
    assert len(recognizer.class_map) == 25
