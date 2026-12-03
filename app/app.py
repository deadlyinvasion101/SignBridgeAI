"""SignBridge AI — Production Streamlit Web Application.

Indian Sign Language Recognition & Translation Dashboard.
Midnight Signal Official Application Shell & Navigation.

Workspaces:
1. Overview: System status, performance metrics, and 25-sign vocabulary matrix.
2. Live Translate: Real-time webcam streaming via WebRTC with thread-safe debouncing.
3. Upload Video: Isolated sign clip upload (.mp4 / .mov) with attention weight visualization.
4. Recognition History: Full session recognition log with search, filters, and CSV export.
5. Model Evaluation: Offline 25-class held-out test benchmarks, curves, and confusion matrix.
6. Settings: Sensitivity presets, custom thresholds, hardware diagnostics, and reset.

Run command:
    streamlit run SignBridgeAI/app/app.py
"""

import html
import io
import os
from pathlib import Path
import importlib.util
import queue
import sys
import tempfile
import threading
import time
import types
from typing import Dict, List, Optional, Tuple

import av
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
import yaml

# Ensure project root and SignBridgeAI package alias resolve cleanly regardless of clone directory name
_app_dir = Path(__file__).resolve().parent
_project_root = _app_dir.parent
_workspace_root = _project_root.parent
for _p in [str(_app_dir), str(_project_root), str(_workspace_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

if importlib.util.find_spec("SignBridgeAI") is None and "SignBridgeAI" not in sys.modules:
    _pkg = types.ModuleType("SignBridgeAI")
    _pkg.__path__ = [str(_project_root)]
    _pkg.__file__ = str(_project_root / "__init__.py")
    sys.modules["SignBridgeAI"] = _pkg

from SignBridgeAI.src.inference.debouncer import DebouncerState, TemporalDebouncer
from SignBridgeAI.src.inference.predict import RealTimeSignRecognizer, process_video_file
from SignBridgeAI.src.models import build_model
from SignBridgeAI.src.translation.translator import GlossToEnglishTranslator
from SignBridgeAI.app.components import (
    inject_design_system,
    render_sidebar,
    render_top_header,
    render_metric_card,
    render_prediction_card,
    render_empty_state,
    render_alert,
    render_status_badge,
    render_live_announcer,
    render_telemetry_card,
    render_search_input,
    get_lucide_svg,
    get_runtime_device_info,
    get_model_status_info,
    ROUTES,
)
from SignBridgeAI.app.views import (
    render_overview_page,
    render_live_translate_page,
    render_upload_video_page,
    render_history_page,
    render_model_evaluation_page,
    render_settings_page,
)

# ---------------------------------------------------------------------------
# Streamlit Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SignBridge AI — ISL Recognition & Translation",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Styling (Midnight Signal Official Design System)
# ---------------------------------------------------------------------------
inject_design_system()


# ---------------------------------------------------------------------------
# Thread-Safe Shared State Container for WebRTC Inference
# ---------------------------------------------------------------------------
from SignBridgeAI.app.views.live_translate import (
    ThreadSafeSignState,
    ThreadSafeAlphabetState,
    ThreadSafeLiveConfig,
)


# ---------------------------------------------------------------------------
# Cached Model & Resource Loading
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading SignBridge AI Neural Engine...")
def load_sign_recognizer():
    """Load and cache the canonical RealTimeSignRecognizer instance."""
    config_path = _project_root / "configs" / "pilot25.yaml"
    ckpt_path = _project_root / "checkpoints" / "best.pt"
    if not ckpt_path.exists():
        ckpt_path = _project_root / "checkpoints" / "bilstm_best.pt"

    if not config_path.exists() or not ckpt_path.exists():
        return None, f"Missing model config or checkpoint ({ckpt_path})"

    try:
        recognizer = RealTimeSignRecognizer(
            checkpoint_path=ckpt_path,
            config_path=config_path,
            confidence_thresh=0.65,
        )
        total_params = sum(p.numel() for p in recognizer.model.parameters())
        return recognizer, total_params
    except Exception as e:
        return None, str(e)


@st.cache_resource
def load_translator():
    """Load lightweight translation engine."""
    return GlossToEnglishTranslator()


# ---------------------------------------------------------------------------
# Session State Initialization & Navigation Routing
# ---------------------------------------------------------------------------
if "active_route" not in st.session_state:
    st.session_state.active_route = "overview"

if "conf_threshold" not in st.session_state:
    st.session_state.conf_threshold = 0.65

if "margin_threshold" not in st.session_state:
    st.session_state.margin_threshold = 0.15

if "stability_frames" not in st.session_state:
    st.session_state.stability_frames = 3

if "sensitivity_preset" not in st.session_state:
    st.session_state.sensitivity_preset = "Balanced (Recommended)"

if "webrtc_state" not in st.session_state:
    st.session_state.webrtc_state = ThreadSafeSignState()

if "alphabet_shared_state" not in st.session_state:
    st.session_state.alphabet_shared_state = ThreadSafeAlphabetState()

if "camera_flip_horizontal" not in st.session_state:
    st.session_state.camera_flip_horizontal = True

if "show_landmark_hud" not in st.session_state:
    st.session_state.show_landmark_hud = True

if "live_shared_config" not in st.session_state:
    st.session_state.live_shared_config = ThreadSafeLiveConfig(
        mode="word_signs",
        threshold=0.50,
        is_paused=False,
        camera_flip_horizontal=st.session_state.camera_flip_horizontal,
        show_landmark_hud=st.session_state.show_landmark_hud,
    )

st.session_state.alphabet_shared_config = st.session_state.live_shared_config

if "uploaded_history" not in st.session_state:
    st.session_state.uploaded_history = []  # List of (timestamp, sign, confidence, translation)

if "latest_confirmed_sign" not in st.session_state:
    st.session_state.latest_confirmed_sign = None

recognizer, model_meta = load_sign_recognizer()
translator = load_translator()
checkpoint_path = _project_root / "checkpoints" / "best.pt"
if not checkpoint_path.exists():
    checkpoint_path = _project_root / "checkpoints" / "bilstm_best.pt"

# Render Reusable Midnight Signal Sidebar & Top Header
active_route = render_sidebar(st.session_state.active_route, checkpoint_path)
render_top_header(active_route, checkpoint_path)

conf_threshold = st.session_state.conf_threshold
margin_threshold = st.session_state.margin_threshold
stability_frames = st.session_state.stability_frames


# ===========================================================================
# ROUTE 1: OVERVIEW & SYSTEM DASHBOARD
# ===========================================================================
if active_route == "overview":
    total_params = model_meta if isinstance(model_meta, int) else 2530801
    render_overview_page(checkpoint_path, recognizer, total_params, translator)


# ===========================================================================
# ROUTE 2: LIVE WEBCAM TRANSLATE (WebRTC + Temporal Debouncing)
# ===========================================================================
elif active_route == "live_translate":
    render_live_translate_page(recognizer, translator)


# ===========================================================================
# ROUTE 3: UPLOAD VIDEO CLIP
# ===========================================================================
elif active_route == "upload_video":
    render_upload_video_page(recognizer, translator)


# ===========================================================================
# ROUTE 4: RECOGNITION HISTORY & EXPORTS
# ===========================================================================
elif active_route == "history":
    render_history_page(
        st.session_state.webrtc_state,
        translator,
        alphabet_state=st.session_state.alphabet_shared_state,
    )


# ===========================================================================
# ROUTE 5: MODEL EVALUATION & BENCHMARKS
# ===========================================================================
elif active_route == "model_evaluation":
    render_model_evaluation_page(checkpoint_path)


# ===========================================================================
# ROUTE 6: SETTINGS & RUNTIME DIAGNOSTICS
# ===========================================================================
elif active_route == "settings":
    render_settings_page(checkpoint_path)
