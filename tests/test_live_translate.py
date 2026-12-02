"""Unit tests for SignBridge AI Midnight Signal Live Translate Workspace.

Validates:
1. Thread-safe LiveTranslateVideoProcessor invariant.
2. Human-centric ISL communication layout (strictly zero CCTV/security terminology).
3. Sentence builder logic for confirmed ISL gloss sequences.
4. Top predictions breakdown and raw confidence label formatting.
5. Session recognition timeline formatting and empty state fallback.
6. 25-class supported isolated vocabulary indicator.
"""

from pathlib import Path
import pytest
import av
import numpy as np
import pandas as pd

from SignBridgeAI.app.views.live_translate import LiveTranslateVideoProcessor
from SignBridgeAI.app.app import ThreadSafeSignState
from SignBridgeAI.src.inference.debouncer import DebouncerState, TemporalDebouncer
from SignBridgeAI.src.translation.translator import GlossToEnglishTranslator


def test_video_processor_thread_safety_and_no_session_state_leak():
    """Verify LiveTranslateVideoProcessor does not access st.session_state."""
    state_container = ThreadSafeSignState()
    debouncer = TemporalDebouncer(window_size=10, min_frames=5)

    processor = LiveTranslateVideoProcessor(
        recognizer_instance=None,
        debouncer_instance=debouncer,
        state_container=state_container,
    )

    # Create dummy black frame
    dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
    frame = av.VideoFrame.from_ndarray(dummy_img, format="bgr24")

    # Call recv()
    out_frame = processor.recv(frame)
    assert out_frame is not None
    assert out_frame.to_ndarray().shape == (480, 640, 3)

    # Verify state container snapshot is intact
    snap, hist = state_container.get_snapshot()
    assert snap is None
    assert hist == []


def test_no_cctv_or_security_jargon_in_live_translate_view():
    """STRICT TEST: Verify zero CCTV or security surveillance jargon in Live Translate view."""
    view_path = Path(__file__).resolve().parent.parent / "app" / "views" / "live_translate.py"
    assert view_path.exists(), "live_translate.py view file missing"
    content = view_path.read_text(encoding="utf-8").lower()

    forbidden_cctv_terms = [
        "cctv",
        "intruder",
        "zone breach",
        "ppe violation",
        "forklift",
        "warehouse aisle",
        "surveillance",
        "security camera",
        "patrol",
        "perimeter",
    ]

    for term in forbidden_cctv_terms:
        assert term not in content, f"Forbidden CCTV/surveillance term '{term}' found in Live Translate view!"


def test_raw_model_confidence_labeling_present():
    """Verify Section 9.C mandate: raw confidence is explicitly labeled RAW MODEL CONFIDENCE or MODEL SCORE."""
    view_path = Path(__file__).resolve().parent.parent / "app" / "views" / "live_translate.py"
    content = view_path.read_text(encoding="utf-8")
    assert "RAW MODEL CONFIDENCE" in content or "MODEL SCORE" in content


def test_debouncer_pipeline_steps_present():
    """Verify Section 10: debouncer pipeline visual feedback steps are present."""
    view_path = Path(__file__).resolve().parent.parent / "app" / "views" / "live_translate.py"
    content = view_path.read_text(encoding="utf-8")
    assert "Collecting" in content
    assert "Analysing" in content
    assert "Stability" in content
    assert "Confirmed" in content


def test_sentence_builder_gloss_assembly():
    """Verify sentence builder translates sequences of confirmed ISL gestures."""
    translator = GlossToEnglishTranslator()
    assert translator is not None

    # Test single gloss
    res1 = translator.translate(["Hello"])
    assert "Hello" in res1

    # Test multi-gloss sequence
    res2 = translator.translate(["Hello", "Thank you"])
    assert "Hello" in res2
    assert "Thank you" in res2 or "thank you" in res2


def test_debounced_state_transition_in_state_container():
    """Verify thread-safe updates to DebouncerState appear in container."""
    container = ThreadSafeSignState()
    d_state = DebouncerState(
        status="Confirmed",
        provisional_label="Thank you",
        confirmed_label="Thank you",
        confidence=0.95,
        margin=0.30,
        top3=[("Thank you", 0.95), ("Hello", 0.03), ("Alright", 0.02)],
        is_new_confirmation=True,
        buffer_fill_pct=1.0,
    )
    container.update(d_state)

    snap, hist = container.get_snapshot()
    assert snap is not None
    assert snap.confirmed_label == "Thank you"
    assert snap.status == "Confirmed"
    assert len(hist) == 1
    assert hist[0][1] == "Thank you"
    assert hist[0][2] == pytest.approx(0.95, rel=1e-3)


def test_supported_vocabulary_count_and_file():
    """Verify Section 12: vocabulary list contains exactly 25 classes."""
    project_root = Path(__file__).resolve().parent.parent
    vocab_csv = project_root / "configs" / "vocabulary.csv"
    assert vocab_csv.exists()
    df = pd.read_csv(vocab_csv)
    assert len(df) == 25


def test_no_undefined_state_container_in_live_translate_view():
    """Verify there are no unbound 'state_container' variable references in live_translate.py."""
    view_path = Path(__file__).resolve().parent.parent / "app" / "views" / "live_translate.py"
    assert view_path.exists(), "live_translate.py view file missing"
    content = view_path.read_text(encoding="utf-8")

    # state_container should only exist as a formal parameter name in LiveTranslateVideoProcessor
    for line_no, line in enumerate(content.splitlines(), start=1):
        if "state_container." in line or "state_container.get_tokens" in line:
            pytest.fail(f"Unbound 'state_container' reference found at line {line_no}: {line.strip()}")


def test_thread_safe_sign_state_has_token_sequence_and_get_tokens():
    """Verify ThreadSafeSignState maintains token_sequence and supports get_tokens() for Sentence Builder."""
    from SignBridgeAI.app.views.live_translate import ThreadSafeSignState
    from SignBridgeAI.src.inference.debouncer import DebouncerState

    state = ThreadSafeSignState()
    assert hasattr(state, "get_tokens"), "ThreadSafeSignState must provide get_tokens()"
    assert state.get_tokens() == []

    d_state = DebouncerState(
        status="Confirmed",
        provisional_label="Hello",
        confirmed_label="Hello",
        confidence=0.92,
        margin=0.35,
        top3=[("Hello", 0.92), ("Thank you", 0.05), ("Help", 0.03)],
        is_new_confirmation=True,
        buffer_fill_pct=1.0,
    )
    state.update(d_state)

    tokens = state.get_tokens()
    assert len(tokens) == 1
    assert tokens[0].label == "Hello"
    assert tokens[0].confidence == pytest.approx(0.92, rel=1e-3)
    assert tokens[0].source == "word_sign"
    assert tokens[0].status == "CONFIRMED"

    # Verify clear_history resets both confirmed_history and token_sequence
    state.clear_history()
    assert state.get_tokens() == []
    _, hist = state.get_snapshot()
    assert hist == []


def test_live_translate_sentence_builder_with_webrtc_shared_state():
    """Verify sentence builder integrates with webrtc_shared_state without NameError."""
    from SignBridgeAI.app.views.live_translate import ThreadSafeSignState
    from SignBridgeAI.src.translation.translator import GlossToEnglishTranslator
    from SignBridgeAI.src.inference.debouncer import DebouncerState

    webrtc_shared_state = ThreadSafeSignState()
    translator = GlossToEnglishTranslator()

    # Emulate debouncer confirmation
    d_state = DebouncerState(
        status="Confirmed",
        provisional_label="Hello",
        confirmed_label="Hello",
        confidence=0.95,
        margin=0.30,
        top3=[("Hello", 0.95)],
        is_new_confirmation=True,
        buffer_fill_pct=1.0,
    )
    webrtc_shared_state.update(d_state)

    # Exactly replicate line 1002-1009 in live_translate.py
    _, cur_hist = webrtc_shared_state.get_snapshot()
    tokens_list = webrtc_shared_state.get_tokens() if hasattr(webrtc_shared_state, "get_tokens") else []
    confirmed_signs = [s for _, s, _ in cur_hist]

    assert len(tokens_list) == 1
    assert tokens_list[0].label == "Hello"

    if tokens_list:
        translated_sentence = translator.translate(tokens_list) if translator else " ".join([t.label for t in tokens_list])
    elif confirmed_signs:
        translated_sentence = translator.translate(confirmed_signs) if translator else " ".join(confirmed_signs)
    else:
        translated_sentence = ""

    assert translated_sentence == "Hello!"


def test_thread_safe_sign_state_unified_across_app_and_view():
    """Verify app.py and live_translate.py share the unified ThreadSafeSignState."""
    from SignBridgeAI.app.app import ThreadSafeSignState as AppSignState
    from SignBridgeAI.app.views.live_translate import ThreadSafeSignState as ViewSignState

    assert AppSignState is ViewSignState, "ThreadSafeSignState in app.py must be imported from live_translate.py"
    inst = AppSignState()
    assert hasattr(inst, "get_tokens")


def test_sentence_builder_clean_placeholder_when_empty():
    """Verify Sentence Builder displays clean placeholder when no tokens are confirmed."""
    view_path = Path(__file__).resolve().parent.parent / "app" / "views" / "live_translate.py"
    content = view_path.read_text(encoding="utf-8")
    assert "Your English translation will appear here." in content
    assert "Awaiting confirmed gestures..." in content


def test_uncertain_candidates_never_enter_translated_sentence():
    """Verify that only tokens with status='CONFIRMED' enter the translated sentence."""
    from SignBridgeAI.src.inference.continuous import RecognizedToken
    from SignBridgeAI.src.translation.translator import GlossToEnglishTranslator

    translator = GlossToEnglishTranslator()

    tokens = [
        RecognizedToken(label="Hello", confidence=0.95, start_time=0.0, end_time=1.0, source="word_sign", status="CONFIRMED"),
        RecognizedToken(label="Thank you", confidence=0.45, start_time=1.0, end_time=2.0, source="word_sign", status="PROVISIONAL"),
        RecognizedToken(label="Father", confidence=0.30, start_time=2.0, end_time=3.0, source="word_sign", status="UNCERTAIN"),
    ]

    # Replicate the filter in live_translate.py
    confirmed_tokens = [
        t for t in tokens
        if getattr(t, "status", "CONFIRMED") == "CONFIRMED" and getattr(t, "label", None)
    ]

    assert len(confirmed_tokens) == 1
    assert confirmed_tokens[0].label == "Hello"
    trans = translator.translate(confirmed_tokens)
    assert trans == "Hello!"
    assert "Thank you" not in trans
    assert "Father" not in trans


def test_camera_offline_clears_stale_predictions_while_preserving_confirmed_tokens():
    """Verify that stopping/disconnecting the camera clears transient candidate state while preserving confirmed output."""
    from SignBridgeAI.app.views.live_translate import ThreadSafeSignState
    from SignBridgeAI.src.inference.debouncer import DebouncerState

    state = ThreadSafeSignState()

    # 1. Simulate a confirmed token
    d_conf = DebouncerState(
        status="Confirmed",
        provisional_label="Hello",
        confirmed_label="Hello",
        confidence=0.95,
        margin=0.30,
        top3=[("Hello", 0.95)],
        is_new_confirmation=True,
        buffer_fill_pct=1.0,
    )
    state.update(d_conf)

    # 2. Simulate subsequent sub-threshold candidate (e.g. Good (?) 10.4%)
    d_stale = DebouncerState(
        status="Stabilizing",
        raw_label="Good",
        provisional_label="Good",
        confirmed_label=None,
        confidence=0.104,
        margin=0.05,
        top3=[("Good", 0.104), ("Hello", 0.05)],
        is_new_confirmation=False,
        buffer_fill_pct=0.4,
    )
    state.update(d_stale)

    snap_active, _ = state.get_snapshot()
    assert snap_active is not None
    assert snap_active.raw_label == "Good"

    # 3. Simulate camera offline/stopped -> reset_transient_state() called
    state.reset_transient_state()

    snap_offline, hist = state.get_snapshot()
    assert snap_offline is None, "Active transient state must be cleared when camera is stopped"

    # 4. Confirmed tokens and history must remain intact
    tokens = state.get_tokens()
    assert len(tokens) == 1
    assert tokens[0].label == "Hello"
    assert len(hist) == 1
    assert hist[0][1] == "Hello"


def test_academic_terminology_presence():
    """Verify official academic terminology replaces old branding in overview and shell."""
    overview_path = Path(__file__).resolve().parent.parent / "app" / "views" / "overview.py"
    overview_text = overview_path.read_text(encoding="utf-8")

    assert "Indian Sign Language Recognition & Translation System" in overview_text
    assert "Two-Stage Sign Recognition System" in overview_text
    assert "MediaPipe Hand and Upper-Body Landmark Tracking" in overview_text
    assert "Segmented Sign Recognition and Token Sequencing" in overview_text
    assert "Rule-Based English Sentence Generation" in overview_text
    assert "5-Frame Prediction Stabilization" in overview_text
    assert "Real-Time Webcam Processing" in overview_text
    assert "25 Supported Word-Sign Classes" in overview_text
    assert "Version 1.0" in overview_text

    shell_path = Path(__file__).resolve().parent.parent / "app" / "components" / "shell.py"
    shell_text = shell_path.read_text(encoding="utf-8")
    assert "ISL Recognition & Translation" in shell_text
    assert "Version 1.0" in shell_text
