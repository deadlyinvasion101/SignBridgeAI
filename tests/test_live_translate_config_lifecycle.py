"""Unit and integration tests for Live Translate configuration lifecycle and thread safety.

Regression tests ensuring:
1. Fresh sessions initialize ThreadSafeLiveConfig and alphabet_shared_config cleanly.
2. ThreadSafeLiveConfig prevents data races across concurrent read/write threads.
3. LiveTranslateVideoProcessor processes frames safely with ThreadSafeLiveConfig.
4. LiveTranslateVideoProcessor has ZERO dependencies on st.session_state in worker threads.
5. Mode switching between Word Signs (Phase 1) and Alphabet (Phase 2) is robust.
6. Graceful degradation when Phase 2 models or extractors are unavailable.
7. Full backward-compatibility for legacy dictionary-like access on ThreadSafeLiveConfig.
8. Complete preservation and isolation of Phase 1 word-sign recognition.
"""

import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import av
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from SignBridgeAI.app.views.live_translate import (
    LiveTranslateVideoProcessor,
    ThreadSafeAlphabetState,
    ThreadSafeLiveConfig,
)


# -----------------------------------------------------------------------------
# Test 1: Fresh session initialization
# -----------------------------------------------------------------------------
def test_fresh_session_initialization():
    """Verify that ThreadSafeLiveConfig initializes with correct default values."""
    config = ThreadSafeLiveConfig()
    assert config.get("mode") == "word_signs"
    assert config.get("threshold") == 0.50
    assert config.get("is_paused") is False

    snapshot = config.get_config()
    assert snapshot["mode"] == "word_signs"
    assert snapshot["threshold"] == 0.50
    assert snapshot["is_paused"] is False


# -----------------------------------------------------------------------------
# Test 2: Thread safety under concurrent reads and writes
# -----------------------------------------------------------------------------
def test_thread_safe_live_config_concurrency():
    """Verify ThreadSafeLiveConfig operates concurrently without race conditions."""
    config = ThreadSafeLiveConfig(mode="word_signs", threshold=0.50)
    stop_event = threading.Event()
    errors = []

    def writer():
        modes = ["word_signs", "alphabet"]
        idx = 0
        while not stop_event.is_set():
            try:
                mode = modes[idx % 2]
                config.set_mode(mode)
                config.set_threshold(0.40 + (idx % 30) * 0.01)
                config.set_paused(idx % 5 == 0)
                idx += 1
                time.sleep(0.001)
            except Exception as e:
                errors.append(e)

    def reader():
        while not stop_event.is_set():
            try:
                snap = config.get_config()
                assert snap["mode"] in ("word_signs", "alphabet")
                assert 0.35 <= snap["threshold"] <= 0.75
                assert isinstance(snap["is_paused"], bool)
                time.sleep(0.001)
            except Exception as e:
                errors.append(e)

    threads = [
        threading.Thread(target=writer),
        threading.Thread(target=reader),
        threading.Thread(target=reader),
    ]

    for t in threads:
        t.start()

    time.sleep(0.2)
    stop_event.set()

    for t in threads:
        t.join(timeout=1.0)

    assert len(errors) == 0, f"Concurrent access produced errors: {errors}"


# -----------------------------------------------------------------------------
# Test 3: Video processor execution with ThreadSafeLiveConfig
# -----------------------------------------------------------------------------
def test_video_processor_with_thread_safe_config():
    """Verify LiveTranslateVideoProcessor processes frames using ThreadSafeLiveConfig."""
    config = ThreadSafeLiveConfig(mode="alphabet", threshold=0.60)
    state = ThreadSafeAlphabetState()

    mock_extractor = MagicMock()
    mock_extractor.extract_from_image.return_value = (
        np.zeros((63,), dtype=np.float32),
        np.ones((21,), dtype=bool),
        {"num_hands": 1},
    )

    mock_accumulator = MagicMock()
    mock_accumulator.process_frame.return_value = {
        "status": "STABLE",
        "candidate": "A",
        "score": 0.95,
        "top3": [("A", 0.95), ("B", 0.03), ("C", 0.01)],
        "is_armed": True,
        "is_confident": True,
        "reason": None,
    }

    processor = LiveTranslateVideoProcessor(
        recognizer_instance=None,
        debouncer_instance=None,
        state_container=None,
        alphabet_extractor=mock_extractor,
        alphabet_accumulator=mock_accumulator,
        alphabet_state=state,
        shared_config=config,
    )

    fake_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
    frame = av.VideoFrame.from_ndarray(fake_bgr, format="bgr24")

    out_frame = processor.recv(frame)
    assert out_frame is not None
    out_bgr = out_frame.to_ndarray(format="bgr24")
    assert out_bgr.shape == (480, 640, 3)

    # Verify state was updated
    snap = state.get_snapshot()
    assert snap["candidate"] == "A"
    assert snap["status"] == "STABLE"


# -----------------------------------------------------------------------------
# Test 4: Video processor has ZERO st.session_state dependency in worker thread
# -----------------------------------------------------------------------------
def test_video_processor_no_session_state_dependency():
    """Verify LiveTranslateVideoProcessor never queries st.session_state during recv()."""
    config = ThreadSafeLiveConfig(mode="word_signs")
    processor = LiveTranslateVideoProcessor(
        recognizer_instance=None,
        debouncer_instance=None,
        state_container=None,
        shared_config=config,
    )

    fake_bgr = np.zeros((240, 320, 3), dtype=np.uint8)
    frame = av.VideoFrame.from_ndarray(fake_bgr, format="bgr24")

    worker_error = []

    def background_worker():
        try:
            # In a background worker thread, Streamlit script run context is absent.
            with patch("streamlit.session_state", side_effect=AttributeError("st.session_state unavailable")):
                for _ in range(5):
                    processor.recv(frame)
        except Exception as e:
            worker_error.append(e)

    thread = threading.Thread(target=background_worker)
    thread.start()
    thread.join(timeout=2.0)

    assert len(worker_error) == 0, f"Worker crashed accessing st.session_state: {worker_error}"


# -----------------------------------------------------------------------------
# Test 5: Mode switching lifecycle
# -----------------------------------------------------------------------------
def test_mode_switching_lifecycle():
    """Verify live switching between 'word_signs' and 'alphabet' modes."""
    config = ThreadSafeLiveConfig(mode="word_signs")
    assert config.get("mode") == "word_signs"

    config.set_mode("alphabet")
    assert config.get("mode") == "alphabet"

    config.set_mode("word_signs")
    assert config.get("mode") == "word_signs"


# -----------------------------------------------------------------------------
# Test 6: Graceful degradation when Phase 2 models/extractors are missing
# -----------------------------------------------------------------------------
def test_missing_phase2_model_graceful_degradation():
    """Verify processor handles missing Phase 2 extractor/accumulator gracefully."""
    config = ThreadSafeLiveConfig(mode="alphabet")
    processor = LiveTranslateVideoProcessor(
        recognizer_instance=None,
        debouncer_instance=None,
        state_container=None,
        alphabet_extractor=None,
        alphabet_accumulator=None,
        alphabet_state=None,
        shared_config=config,
    )

    fake_bgr = np.zeros((240, 320, 3), dtype=np.uint8)
    frame = av.VideoFrame.from_ndarray(fake_bgr, format="bgr24")

    # Must process without throwing unhandled exceptions
    out_frame = processor.recv(frame)
    assert out_frame is not None
    out_bgr = out_frame.to_ndarray(format="bgr24")
    assert out_bgr.shape == (240, 320, 3)


# -----------------------------------------------------------------------------
# Test 7: Dictionary-like backward compatibility
# -----------------------------------------------------------------------------
def test_dict_backward_compatibility():
    """Verify ThreadSafeLiveConfig supports dict subscripting, assignments, and membership."""
    config = ThreadSafeLiveConfig(mode="word_signs", threshold=0.50, is_paused=False)

    # Subscript access
    assert config["mode"] == "word_signs"
    assert config["threshold"] == 0.50
    assert config["is_paused"] is False

    # Subscript assignment
    config["mode"] = "alphabet"
    assert config["mode"] == "alphabet"
    assert config.get("mode") == "alphabet"

    # Membership operator
    assert "mode" in config
    assert "non_existent_key" not in config

    # Representation string
    assert "ThreadSafeLiveConfig" in repr(config)


# -----------------------------------------------------------------------------
# Test 8: Complete Phase 1 Word Signs isolation
# -----------------------------------------------------------------------------
def test_phase1_word_signs_isolation():
    """Verify Phase 1 word-signs processing branch executes unaffected by Phase 2."""
    config = ThreadSafeLiveConfig(mode="word_signs")
    mock_recognizer = MagicMock()
    mock_debouncer = MagicMock()
    mock_state = MagicMock()

    mock_recognizer.extractor.extract_features.return_value = np.zeros((108,), dtype=np.float32)
    mock_debouncer.add_frame_features.return_value = False
    mock_debouncer.current_state.confirmed_label = "HELLO"
    mock_debouncer.current_state.provisional_label = "HELLO"
    mock_debouncer.current_state.confidence = 0.92
    mock_debouncer.current_state.top3 = [("HELLO", 0.92)]
    mock_recognizer.draw_hud.side_effect = lambda img, **kwargs: img

    processor = LiveTranslateVideoProcessor(
        recognizer_instance=mock_recognizer,
        debouncer_instance=mock_debouncer,
        state_container=mock_state,
        alphabet_extractor=None,
        alphabet_accumulator=None,
        alphabet_state=None,
        shared_config=config,
    )

    fake_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
    frame = av.VideoFrame.from_ndarray(fake_bgr, format="bgr24")

    out_frame = processor.recv(frame)
    assert out_frame is not None
    assert mock_recognizer.extractor.extract_features.called
    assert mock_debouncer.add_frame_features.called
