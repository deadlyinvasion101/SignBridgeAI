"""Unit tests for WebRTC video frame callback and thread-safe streaming state."""

import sys
from pathlib import Path
import av
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from SignBridgeAI.src.inference.debouncer import TemporalDebouncer
from SignBridgeAI.src.inference.predict import RealTimeSignRecognizer


@pytest.fixture(scope="module")
def recognizer():
    ckpt_path = PROJECT_ROOT / "SignBridgeAI" / "checkpoints" / "best.pt"
    cfg_path = PROJECT_ROOT / "SignBridgeAI" / "configs" / "pilot25.yaml"
    rec = RealTimeSignRecognizer(
        checkpoint_path=ckpt_path,
        config_path=cfg_path,
        device="cpu",
    )
    yield rec
    rec.close()


def test_webrtc_frame_processing_callback(recognizer):
    """Verifies that an incoming video frame can be processed by the WebRTC callback logic."""
    debouncer = TemporalDebouncer(window_size=20, min_frames=5, step_interval=1)

    class DummyState:
        def __init__(self):
            self.updated = False
        def update(self, s):
            self.updated = True

    state = DummyState()

    # Create dummy black 640x480 video frame
    frame_arr = np.zeros((480, 640, 3), dtype=np.uint8)
    video_frame = av.VideoFrame.from_ndarray(frame_arr, format="bgr24")

    # Simulate callback execution
    img = video_frame.to_ndarray(format="bgr24")
    assert img.shape == (480, 640, 3)

    # Extract features on dummy frame
    feat = recognizer.extractor.extract_features(img, timestamp_ms=0)
    assert feat.shape == (108,)

    # Feed debouncer
    should_infer = debouncer.add_frame_features(feat)
    assert not should_infer  # less than 5 frames

    # Feed 5 frames to trigger buffer
    for i in range(1, 6):
        should_infer = debouncer.add_frame_features(feat)

    assert should_infer
    seq = debouncer.get_resampled_sequence(target_len=64)
    assert seq.shape == (64, 108)
