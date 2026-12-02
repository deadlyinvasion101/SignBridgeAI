"""P12.18 Midnight Signal 2.0 — P0 Functional Corrections & Accessibility Regression Suite."""

from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import av
import numpy as np
import pandas as pd
import pytest

from SignBridgeAI.app.components.tokens import (
    CANVAS,
    DANGER_BG,
    PRIMARY_CYAN,
    SECONDARY_INDIGO,
    SECONDARY_INDIGO_TEXT,
    SIDEBAR,
    SURFACE,
    SURFACE_ELEVATED,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    load_stylesheet,
)
from SignBridgeAI.app.views.history import get_aggregated_history, render_history_page
from SignBridgeAI.app.views.live_translate import (
    LiveTranslateVideoProcessor,
    ThreadSafeAlphabetState,
    ThreadSafeLiveConfig,
    ThreadSafeSignState,
    load_supported_vocabulary_df,
    maybe_announce_alphabet_event,
)
from SignBridgeAI.app.views.model_evaluation import (
    build_phase2_class_breakdown_df,
    sort_phase2_class_breakdown_df,
)
from SignBridgeAI.app.views.settings import _sync_runtime_debouncer_config, render_settings_page
from SignBridgeAI.app.views.upload_video import (
    MAX_IMAGE_SIZE_MB,
    MAX_VIDEO_SIZE_MB,
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_VIDEO_EXTENSIONS,
    build_phase2_upload_tokens,
    validate_video_file,
)
from SignBridgeAI.src.alphabet.upload import validate_image_file
from SignBridgeAI.src.inference.debouncer import TemporalDebouncer


# ---------------------------------------------------------------------------
# WCAG 2.2 Relative Luminance Helpers
# ---------------------------------------------------------------------------

def _hex_to_rgb(hex_color: str):
    h = hex_color.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def _relative_luminance(hex_color: str) -> float:
    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (_lin(v) for v in _hex_to_rgb(hex_color))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast_ratio(fg: str, bg: str) -> float:
    l1 = _relative_luminance(fg)
    l2 = _relative_luminance(bg)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


class _AttrDict(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value


class _DummyCtx:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def _make_mock_streamlit(session_state=None, radio_returns=None, button_returns=None):
    st_mock = MagicMock()
    st_mock.session_state = _AttrDict(session_state or {})
    st_mock.columns.side_effect = lambda spec, **kw: [_DummyCtx() for _ in range(spec if isinstance(spec, int) else len(spec))]
    st_mock.expander.return_value = _DummyCtx()
    st_mock.tabs.side_effect = lambda labels: [_DummyCtx() for _ in labels]
    st_mock.spinner.return_value = _DummyCtx()
    st_mock.radio.side_effect = (lambda label, options, **kw: (radio_returns or {}).get(label, options[0]))
    st_mock.selectbox.side_effect = (lambda label, options, **kw: options[0])
    st_mock.slider.side_effect = (lambda label, *a, **kw: kw.get("value", a[0] if a else 0.5))
    st_mock.toggle.side_effect = (lambda label, *a, **kw: kw.get("value", False))
    st_mock.text_input.return_value = ""
    if button_returns is not None:
        st_mock.button.side_effect = lambda label, *a, **kw: button_returns.get(label, False)
    else:
        st_mock.button.return_value = False
    return st_mock


# ---------------------------------------------------------------------------
# 1. Accessibility Tokens & Stylesheet Contrast Tests
# ---------------------------------------------------------------------------

def test_wcag_aa_accessibility_tokens_and_css():
    """Verify updated Midnight Signal tokens & CSS meet WCAG 2.2 AA contrast thresholds."""
    assert _contrast_ratio(TEXT_MUTED, SURFACE) >= 4.5
    assert _contrast_ratio(TEXT_MUTED, SURFACE_ELEVATED) >= 4.5
    assert _contrast_ratio(TEXT_MUTED, CANVAS) >= 4.5
    assert _contrast_ratio(TEXT_MUTED, SIDEBAR) >= 4.5
    assert _contrast_ratio(SECONDARY_INDIGO_TEXT, SURFACE) >= 4.5
    assert _contrast_ratio(SECONDARY_INDIGO_TEXT, CANVAS) >= 4.5
    assert _contrast_ratio("#FFFFFF", DANGER_BG) >= 4.5
    assert _contrast_ratio("#7E8CA4", "#111829") >= 4.5
    assert _contrast_ratio(TEXT_SECONDARY, SURFACE) >= 4.5
    assert _contrast_ratio(TEXT_PRIMARY, SURFACE) >= 4.5
    assert _contrast_ratio(PRIMARY_CYAN, SURFACE) >= 4.5

    css = load_stylesheet()
    for token_name in (
        "--sb-secondary-text:",
        "--sb-danger-bg:",
        "--sb-font-sans:",
        "--sb-font-mono:",
        "--sb-duration-fast:",
    ):
        assert token_name in css

    assert "opacity: 0.4" not in css
    assert "#75839A" not in css


# ---------------------------------------------------------------------------
# 2. History Crash Fix, Unified Phase 1+2 Aggregation & Full Purge
# ---------------------------------------------------------------------------

def test_history_empty_render_does_not_crash(monkeypatch):
    """Empty History page must render empty state cleanly without TypeError."""
    import SignBridgeAI.app.views.history as history_mod

    mock_st = _make_mock_streamlit()
    monkeypatch.setattr(history_mod, "st", mock_st)

    called = {}

    def _capture_empty(**kwargs):
        called.update(kwargs)

    monkeypatch.setattr(history_mod, "render_empty_state", _capture_empty)

    render_history_page(None, None)
    assert called.get("title") == "No Recognition History Recorded"
    assert "description" in called
    assert "message" not in called


def test_history_aggregates_phase1_phase2_and_uploads_without_fake_scores():
    """History unifies Phase 1 live, Phase 2 completed/active buffer, and uploads honestly."""
    sign_state = ThreadSafeSignState()
    sign_state.update(
        SimpleNamespace(
            status="Confirmed",
            confirmed_label="Hello",
            confidence=0.92,
            is_new_confirmation=True,
            top3=[("Hello", 0.92)],
        )
    )

    alpha_state = ThreadSafeAlphabetState()
    alpha_state.add_committed_token("H", score=0.91, source="Manual Commit")
    alpha_state.add_committed_token("I", score=0.89, source="Manual Commit", allow_repeat_override=True)
    alpha_state.finish_word()
    alpha_state.add_committed_token("A", score=0.0, source="Manual Top-3 (#1)", allow_repeat_override=True)

    # Zero-confidence completed word should report "Manual" instead of fabricated 0.85
    alpha_no_score = ThreadSafeAlphabetState()
    alpha_no_score.add_committed_token("O", score=0.0, source="Dynamic DTW")
    alpha_no_score.add_committed_token("K", score=0.0, source="Dynamic DTW")
    alpha_no_score.finish_word()

    uploads = [
        {
            "Time": "12:00:00",
            "Source": "Video Upload",
            "Sign": "Hello",
            "Confidence": "95.0%",
            "Translation": "Hello.",
        },
        {
            "Time": "12:01:00",
            "Source": "Image Upload",
            "Sign": "J",
            "Confidence": "DTW Match",
            "Translation": "Character 'J'",
        },
    ]

    records = get_aggregated_history(sign_state, uploads, None, alphabet_state=alpha_state)
    sources = {r["Source"] for r in records}
    assert "Live Webcam (Phase 1)" in sources
    assert "Live Fingerspelling (Phase 2)" in sources
    assert "Video Upload" in sources
    assert any(r["Sign"] == "HI" and r["Status"] == "Completed Word" for r in records)
    assert any(r["Sign"] == "A" and r["Status"] == "Active Buffer" for r in records)
    dtw_row = next(r for r in records if r["Sign"] == "J")
    assert dtw_row["Status"] == "Manual / Experimental"
    assert dtw_row["RawScore"] is None

    manual_records = get_aggregated_history(None, [], None, alphabet_state=alpha_no_score)
    assert len(manual_records) == 1
    assert manual_records[0]["Confidence"] == "Manual"
    assert manual_records[0]["RawScore"] is None
    assert "85.0" not in str(manual_records[0]["Confidence"])


def test_history_clear_purges_all_sources(monkeypatch):
    """Confirming Clear Session History empties Phase 1, Phase 2, and upload state."""
    import SignBridgeAI.app.views.history as history_mod

    sign_state = ThreadSafeSignState()
    sign_state.update(
        SimpleNamespace(
            status="Confirmed",
            confirmed_label="Thanks",
            confidence=0.88,
            is_new_confirmation=True,
            top3=[("Thanks", 0.88)],
        )
    )

    alpha_state = ThreadSafeAlphabetState()
    alpha_state.add_committed_token("A", score=0.90, source="Manual Commit")
    alpha_state.finish_word()

    uploads = [{"time": "10:00:00", "source": "Video Upload", "sign": "Help", "confidence": 0.80, "status": "Confirmed", "translation": "Help."}]

    mock_st = _make_mock_streamlit(
        session_state={
            "confirm_clear_history": True,
            "alphabet_constructed_text": "A",
            "alphabet_history": [{"char": "A"}],
            "uploaded_history": uploads,
            "latest_confirmed_sign": "Thanks",
        },
        button_returns={"Yes, Clear All Records": True},
    )
    monkeypatch.setattr(history_mod, "st", mock_st)
    monkeypatch.setattr(history_mod, "render_alert", lambda *a, **kw: None)
    monkeypatch.setattr(history_mod, "render_metric_card", lambda *a, **kw: None)
    monkeypatch.setattr(history_mod, "render_search_input", lambda *a, **kw: "")

    render_history_page(sign_state, None, alphabet_state=alpha_state)

    _, p1_hist = sign_state.get_snapshot()
    assert p1_hist == []
    assert alpha_state.get_snapshot()["completed_words"] == []
    assert alpha_state.get_snapshot()["buffer_tokens"] == []
    assert uploads == []
    assert mock_st.session_state["alphabet_constructed_text"] == ""
    assert mock_st.session_state["alphabet_history"] == []
    assert mock_st.session_state["confirm_clear_history"] is False
    mock_st.rerun.assert_called()


# ---------------------------------------------------------------------------
# 3. Settings Control Integrity, Mirror/HUD Config Sync & Purge
# ---------------------------------------------------------------------------

def test_settings_syncs_mirror_and_hud_config(monkeypatch):
    """_sync_runtime_debouncer_config pushes thresholds + camera display flags."""
    import SignBridgeAI.app.views.settings as settings_mod

    cfg = ThreadSafeLiveConfig(camera_flip_horizontal=False, show_landmark_hud=True)
    mock_st = _make_mock_streamlit(
        session_state={
            "conf_threshold": 0.75,
            "margin_threshold": 0.20,
            "stability_frames": 4,
            "camera_flip_horizontal": True,
            "show_landmark_hud": False,
            "live_shared_config": cfg,
        }
    )
    monkeypatch.setattr(settings_mod, "st", mock_st)

    _sync_runtime_debouncer_config()
    snap = cfg.get_config()
    assert snap["conf_threshold"] == 0.75
    assert snap["margin_threshold"] == 0.20
    assert snap["stability_frames"] == 4
    assert snap["camera_flip_horizontal"] is True
    assert snap["show_landmark_hud"] is False


def test_settings_no_decorative_density_and_honest_about(monkeypatch, tmp_path):
    """Settings removes decorative density control, keeps Phase 2 honest, and purges safely."""
    import SignBridgeAI.app.views.settings as settings_mod

    src = Path("SignBridgeAI/app/views/settings.py").read_text(encoding="utf-8")
    assert "Interface Density" not in src
    assert "standardized Comfortable layout density" in src
    assert "Fixed optimal rate of 15.0 FPS" not in src
    assert "Phase 2 (Experimental Baseline):" in src

    alpha_state = ThreadSafeAlphabetState()
    alpha_state.add_committed_token("B", score=0.95, source="Manual Commit")
    alpha_state.finish_word()
    sign_state = ThreadSafeSignState()
    sign_state.update(
        SimpleNamespace(
            status="Confirmed",
            confirmed_label="Yes",
            confidence=0.91,
            is_new_confirmation=True,
            top3=[("Yes", 0.91)],
        )
    )

    mock_st = _make_mock_streamlit(
        session_state={
            "confirm_purge_settings": True,
            "webrtc_state": sign_state,
            "alphabet_shared_state": alpha_state,
            "uploaded_history": [{"sign": "Hello"}],
            "alphabet_constructed_text": "B",
            "alphabet_history": [{"char": "B"}],
        },
        radio_returns={"Settings Section": "Data & Privacy"},
        button_returns={"Yes, Purge Session Records": True},
    )
    monkeypatch.setattr(settings_mod, "st", mock_st)
    monkeypatch.setattr(settings_mod, "render_alert", lambda *a, **kw: None)

    ckpt = tmp_path / "best.pt"
    ckpt.write_bytes(b"ckpt-sentinel")
    render_settings_page(ckpt)

    assert ckpt.exists() and ckpt.read_bytes() == b"ckpt-sentinel"
    assert alpha_state.get_snapshot()["completed_words"] == []
    assert sign_state.get_snapshot()[1] == []
    assert mock_st.session_state["uploaded_history"] == []


# ---------------------------------------------------------------------------
# 4. Live Translate Mirror-Post-Inference, HUD Toggle, Announcer & Vocab Cache
# ---------------------------------------------------------------------------

def test_live_processor_mirrors_post_inference_and_respects_hud_toggle():
    """Mirror flips display frame AFTER extractor runs; HUD toggle hides overlay."""
    captured_inputs = []

    class DummyExtractor:
        def extract_features(self, img, timestamp_ms):
            captured_inputs.append(img.copy())
            return np.zeros(144, dtype=np.float32)

    draw_calls = []

    class DummyRecognizer:
        extractor = DummyExtractor()
        device = "cpu"
        num_classes = 2
        class_map = {0: "Hello", 1: "Thanks"}

        def draw_hud(self, img, **kw):
            draw_calls.append(kw)
            return img

    debouncer = TemporalDebouncer(confidence_thresh=0.65, margin_thresh=0.15, stability_count=3)
    sign_state = ThreadSafeSignState()
    cfg = ThreadSafeLiveConfig(mode="word_signs", camera_flip_horizontal=True, show_landmark_hud=False)

    proc = LiveTranslateVideoProcessor(
        recognizer_instance=DummyRecognizer(),
        debouncer_instance=debouncer,
        state_container=sign_state,
        shared_config=cfg,
    )

    # Bright left half, dark right half
    asym = np.zeros((32, 64, 3), dtype=np.uint8)
    asym[:, :32, :] = 200
    in_frame = av.VideoFrame.from_ndarray(asym, format="bgr24")

    out_frame = proc.recv(in_frame)
    out_img = out_frame.to_ndarray(format="bgr24")

    assert len(captured_inputs) == 1
    assert captured_inputs[0][:, :32].mean() > 150
    assert captured_inputs[0][:, 32:].mean() < 10
    assert out_img[:, :32].mean() < 10
    assert out_img[:, 32:].mean() > 150
    assert len(draw_calls) == 0

    cfg.update(show_landmark_hud=True, camera_flip_horizontal=False)
    out_frame2 = proc.recv(av.VideoFrame.from_ndarray(asym, format="bgr24"))
    out_img2 = out_frame2.to_ndarray(format="bgr24")
    assert len(draw_calls) == 1
    assert out_img2[:, :32].mean() > 150


def test_live_processor_phase2_mirror_and_hud_toggle():
    """Phase 2 processor keeps landmark extraction unflipped while flipping output display."""
    seen_frames = []

    class DummyAlphaExtractor:
        def extract_from_image(self, img):
            seen_frames.append(img.copy())
            return np.zeros(128, dtype=np.float32), np.array([1.0, 0.0]), {"hand_count": 1}

    class DummyAlphaAcc:
        enable_auto_commit = False
        consensus_filter = MagicMock()

        def resume(self):
            pass

        def pause(self):
            pass

        def process_frame(self, **kw):
            return {"status": "COLLECTING", "raw_candidate": "A", "top3": [("A", 0.9)], "hand_detected": True}

    cfg = ThreadSafeLiveConfig(mode="alphabet", camera_flip_horizontal=True, show_landmark_hud=False)
    alpha_state = ThreadSafeAlphabetState()
    proc = LiveTranslateVideoProcessor(
        recognizer_instance=None,
        debouncer_instance=None,
        state_container=ThreadSafeSignState(),
        alphabet_extractor=DummyAlphaExtractor(),
        alphabet_accumulator=DummyAlphaAcc(),
        alphabet_state=alpha_state,
        shared_config=cfg,
    )
    proc._draw_alphabet_hud = MagicMock(side_effect=lambda img, *a: img)

    asym = np.zeros((32, 64, 3), dtype=np.uint8)
    asym[:, :32, :] = 220
    out_img = proc.recv(av.VideoFrame.from_ndarray(asym, format="bgr24")).to_ndarray(format="bgr24")

    assert seen_frames[0][:, :32].mean() > 180
    assert out_img[:, :32].mean() < 10
    assert out_img[:, 32:].mean() > 180
    proc._draw_alphabet_hud.assert_not_called()


def test_phase2_discrete_announcer_and_cached_vocab():
    """Discrete announcer only fires on state/commit transitions; cached vocab loads 25 signs."""
    msg, tracker = maybe_announce_alphabet_event({"status": "NO_HAND", "history": [], "completed_word_records": []})
    assert msg is None

    msg, tracker = maybe_announce_alphabet_event(
        {"status": "STABLE", "stabilized_candidate": "A", "history": [], "completed_word_records": []},
        tracker,
    )
    assert msg == "Stable candidate A ready to add."

    msg2, tracker = maybe_announce_alphabet_event(
        {"status": "STABLE", "stabilized_candidate": "A", "history": [], "completed_word_records": []},
        tracker,
    )
    assert msg2 is None

    msg3, tracker = maybe_announce_alphabet_event(
        {"status": "COMMITTED", "stabilized_candidate": "A", "history": [{"char": "A"}], "completed_word_records": []},
        tracker,
    )
    assert msg3 == "Added character A."

    msg4, tracker = maybe_announce_alphabet_event(
        {
            "status": "NO_HAND",
            "history": [{"char": "A"}],
            "completed_word_records": [{"raw_word": "A"}],
        },
        tracker,
    )
    assert msg4 == "Completed word A."

    df_vocab = load_supported_vocabulary_df("SignBridgeAI/configs/vocabulary.csv")
    assert len(df_vocab) == 25
    assert "sign_label" in df_vocab.columns


# ---------------------------------------------------------------------------
# 5. Upload Video Spec Alignment, Single Dropzone & None Guard
# ---------------------------------------------------------------------------

def test_upload_spec_single_dropzone_and_none_guard(tmp_path):
    """Upload view aligns limits (20MB image/50MB video), drops duplicate box, blocks None labels."""
    src = Path("SignBridgeAI/app/views/upload_video.py").read_text(encoding="utf-8")
    assert "sb-upload-dropzone-card" not in src
    assert MAX_IMAGE_SIZE_MB == 20
    assert MAX_VIDEO_SIZE_MB == 50
    assert set(SUPPORTED_IMAGE_EXTENSIONS) == {".png", ".jpg", ".jpeg"}
    assert set(SUPPORTED_VIDEO_EXTENSIONS) == {".mp4", ".mov"}

    bad_vid = tmp_path / "sample.avi"
    bad_vid.write_bytes(b"0" * 100)
    ok, err, _ = validate_video_file(bad_vid, MAX_VIDEO_SIZE_MB)
    assert not ok and "MP4 or MOV" in err

    empty_img = tmp_path / "empty.png"
    empty_img.write_bytes(b"")
    ok_img, err_img, _ = validate_image_file(empty_img, MAX_IMAGE_SIZE_MB)
    assert not ok_img and err_img

    no_hand_res = build_phase2_upload_tokens(
        {"status": "NO_HAND", "label": None, "score": 0.0, "top3": []},
        translator=None,
        staged_type="image",
    )
    assert no_hand_res["tokens"] == []
    assert no_hand_res["translation"] == ""
    assert "None" not in no_hand_res["translation"]


# ---------------------------------------------------------------------------
# 6. Model Evaluation Numeric Column Types & Sorting
# ---------------------------------------------------------------------------

def test_model_evaluation_numeric_sorting_no_mixed_strings():
    """Phase 2 class breakdown keeps metric columns purely numeric with NaN for untested numerals."""
    test_eval = {
        "per_class": {
            "A": {"precision": 1.0, "recall": 1.0, "f1_score": 1.0, "support": 2},
            "B": {"precision": 0.5, "recall": 0.5, "f1_score": 0.5, "support": 2},
            "Z": {"precision": 0.0, "recall": 0.0, "f1_score": 0.0, "support": 2},
        }
    }
    val_eval = {
        "per_class": {
            "A": {"f1_score": 1.0},
            "B": {"f1_score": 0.8},
            "Z": {"f1_score": 0.0},
            "1": {"f1_score": 0.9},
        }
    }
    dyn_test = {"results": [{"ground_truth": "J", "correct": True}, {"ground_truth": "Z", "correct": False}]}

    df = build_phase2_class_breakdown_df(test_eval, val_eval, dyn_test)
    assert "Evaluation Method" in df.columns
    for col in ("Test Precision", "Test Recall", "Test F1-Score"):
        assert pd.api.types.is_numeric_dtype(df[col])

    low_sorted = sort_phase2_class_breakdown_df(df, "Lowest F1 First")
    valid_scores = low_sorted["Test F1-Score"].dropna().tolist()
    assert valid_scores == sorted(valid_scores)
    assert low_sorted["Test F1-Score"].iloc[-1] is np.nan or pd.isna(low_sorted["Test F1-Score"].iloc[-1])

    high_sorted = sort_phase2_class_breakdown_df(df, "Highest F1 First")
    valid_desc = high_sorted["Test F1-Score"].dropna().tolist()
    assert valid_desc == sorted(valid_desc, reverse=True)
    assert pd.isna(high_sorted["Test F1-Score"].iloc[-1])


def test_render_live_announcer_accepts_politeness(monkeypatch):
    """render_live_announcer supports default and explicit politeness values without TypeError."""
    import SignBridgeAI.app.components.feedback as feedback_mod

    rendered: list[str] = []
    mock_st = SimpleNamespace(markdown=lambda markup, unsafe_allow_html=False: rendered.append(markup))
    monkeypatch.setattr(feedback_mod, "st", mock_st)

    feedback_mod.render_live_announcer("Alright")
    feedback_mod.render_live_announcer("Added character A.", politeness="polite")
    feedback_mod.render_live_announcer("Urgent alert", politeness="assertive")
    feedback_mod.render_live_announcer("Invalid fallback", politeness="invalid")
    feedback_mod.render_live_announcer(None, politeness="polite")

    assert len(rendered) == 4
    assert 'aria-live="polite"' in rendered[0]
    assert 'aria-live="polite"' in rendered[1] and "Added character A." in rendered[1]
    assert 'aria-live="assertive"' in rendered[2]
    assert 'aria-live="polite"' in rendered[3]
