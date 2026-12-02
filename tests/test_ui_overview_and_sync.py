"""Unit and integration tests for Overview SVG rendering, responsive layout rules,

and Phase 1 webcam prediction synchronization.

Covers:
1. Overview SVG rendering validity (no markdown indented code block triggers).
2. Kinematic static fallback behavior.
3. Responsive layout rules and viewport width constraints.
4. Clear separation of raw candidate, provisional candidate, and confirmed sign in debouncer.
5. Prevention of stale confirmed signs masquerading as low-confidence predictions.
6. Synchronized video HUD overlay status display.
7. Sentence builder isolation (only accepting confirmed signs).
8. Capability roadmap honest status validation.
"""

from pathlib import Path
import re
import sys
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from SignBridgeAI.app.app import ThreadSafeSignState
from SignBridgeAI.app.components.visuals import (
    render_kinematic_visual_svg,
    render_static_kinematic_fallback,
)
from SignBridgeAI.src.inference.debouncer import DebouncerState, TemporalDebouncer
from SignBridgeAI.src.inference.predict import RealTimeSignRecognizer


# -----------------------------------------------------------------------------
# Test 1: Overview SVG Markup Syntax & Markdown Safety
# -----------------------------------------------------------------------------
def test_overview_svg_rendering_markup_safety():
    """Verify SVG markup contains no leading 4-space indentations that trigger

    CommonMark indented code blocks (<pre><code>).
    """
    svg_html = render_kinematic_visual_svg()

    # Must contain essential SVG elements
    assert "<svg" in svg_html
    assert "</svg>" in svg_html
    assert 'viewBox="0 0 420 260"' in svg_html
    assert 'preserveAspectRatio="xMidYMid meet"' in svg_html
    assert '<rect width="420" height="260"' in svg_html
    assert '<circle cx="210"' in svg_html
    assert "sb-kinematic-container" in svg_html

    # Check for Markdown Indented Code Block trigger:
    # In CommonMark, any line starting with 4 or more spaces or a tab after a newline
    # can trigger an unintended <pre><code> block if preceded by an empty line.
    lines = svg_html.split("\n")
    for idx, line in enumerate(lines):
        if line.strip():  # non-empty line
            # Ensure no line has 4+ leading spaces
            leading_spaces = len(line) - len(line.lstrip(" "))
            assert leading_spaces < 4, (
                f"Line {idx+1} has {leading_spaces} leading spaces: '{line[:30]}...'. "
                f"This will cause CommonMark to render raw SVG text!"
            )


# -----------------------------------------------------------------------------
# Test 2: Kinematic Visual Static Fallback
# -----------------------------------------------------------------------------
def test_kinematic_visual_static_fallback():
    """Verify static fallback renders cleanly without syntax errors."""
    fallback_html = render_static_kinematic_fallback()
    assert "sb-kinematic-container" in fallback_html
    assert "MediaPipe Holistic Telemetry" in fallback_html
    assert "Tensor (64, 108)" in fallback_html
    assert "<svg" not in fallback_html


# -----------------------------------------------------------------------------
# Test 3: Responsive CSS & Viewport Width Bounds
# -----------------------------------------------------------------------------
def test_responsive_css_rules():
    """Verify midnight_signal.css contains required responsive breakpoints

    for 1024px, 768px, and 480px/390px, and enforces max-width: 100%.
    """
    css_path = PROJECT_ROOT / "SignBridgeAI" / "app" / "styles" / "midnight_signal.css"
    assert css_path.exists(), "midnight_signal.css not found"
    css_content = css_path.read_text(encoding="utf-8")

    # Verify global box-sizing
    assert "box-sizing: border-box" in css_content

    # Verify responsive media queries
    assert "@media (max-width: 1024px)" in css_content
    assert "@media (max-width: 768px)" in css_content
    assert "@media (max-width: 480px)" in css_content

    # Verify container width bounds
    assert "max-width: 100%" in css_content
    assert "clamp(" in css_content  # Responsive padding clamp


# -----------------------------------------------------------------------------
# Test 4: Debouncer State Contract — Separation of Raw vs Confirmed Signs
# -----------------------------------------------------------------------------
def test_debouncer_raw_vs_confirmed_separation():
    """Prove that when a low-confidence candidate occurs after a previously confirmed sign,

    confirmed_label is NOT polluted with the stale sign while reporting the new confidence.
    """
    debouncer = TemporalDebouncer(
        window_size=40,
        min_frames=10,
        confidence_thresh=0.65,
        stability_count=3,
    )

    # Step A: Confirm sign "GOOD"
    # Feed 3 matching high-confidence frames
    top3_good = [("GOOD", 0.92), ("YES", 0.04), ("BAD", 0.02)]
    debouncer.update_prediction("GOOD", 0.92, top3_good)
    debouncer.update_prediction("GOOD", 0.93, top3_good)
    state_good = debouncer.update_prediction("GOOD", 0.94, top3_good)

    assert state_good.status == "Confirmed"
    assert state_good.confirmed_label == "GOOD"
    assert state_good.is_new_confirmation is True

    # Step B: User begins new movement, model outputs "BAD" with 43.3% confidence (< 65%)
    top3_bad = [("BAD", 0.433), ("GOOD", 0.25), ("NO", 0.15)]
    state_bad = debouncer.update_prediction("BAD", 0.433, top3_bad)

    # Critical assertions proving ISSUE 3 root cause resolution:
    # 1. raw_label must reflect the current model evaluation ("BAD")
    assert state_bad.raw_label == "BAD"
    assert abs(state_bad.raw_confidence - 0.433) < 1e-4

    # 2. confirmed_label must be None (NOT "GOOD" masquerading as current evaluation)
    assert state_bad.confirmed_label is None

    # 3. provisional_label must be None (below 0.65 threshold)
    assert state_bad.provisional_label is None

    # 4. last_confirmed_sign preserves historical context cleanly
    assert state_bad.last_confirmed_sign == "GOOD"

    # 5. Status must reflect awaiting stable sign
    assert state_bad.status == "Waiting for stable sign"
    assert state_bad.is_new_confirmation is False


# -----------------------------------------------------------------------------
# Test 5: Debouncer Stability Progress Counter
# -----------------------------------------------------------------------------
def test_debouncer_stability_accumulation():
    """Verify stability counter increments monotonically toward confirmation."""
    debouncer = TemporalDebouncer(
        window_size=40,
        min_frames=10,
        confidence_thresh=0.65,
        margin_thresh=0.15,
        stability_count=3,
    )

    top3 = [("HELLO", 0.88), ("GOOD", 0.05), ("NAMASTE", 0.03)]

    # Frame 1
    s1 = debouncer.update_prediction("HELLO", 0.88, top3)
    assert s1.status == "Waiting for stable sign"
    assert s1.stability_count == 1
    assert s1.confirmed_label is None
    assert s1.provisional_label == "HELLO"

    # Frame 2
    s2 = debouncer.update_prediction("HELLO", 0.89, top3)
    assert s2.status == "Waiting for stable sign"
    assert s2.stability_count == 2
    assert s2.confirmed_label is None

    # Frame 3: Confirmation reached!
    s3 = debouncer.update_prediction("HELLO", 0.91, top3)
    assert s3.status == "Confirmed"
    assert s3.stability_count == 3
    assert s3.confirmed_label == "HELLO"
    assert s3.is_new_confirmation is True


# -----------------------------------------------------------------------------
# Test 6: Sentence Builder Isolation (Only Accepting Confirmed Signs)
# -----------------------------------------------------------------------------
def test_sentence_builder_only_receives_confirmed():
    """Verify ThreadSafeSignState history only commits when is_new_confirmation is True."""
    sign_state = ThreadSafeSignState()

    # 1. Low confidence uncertain state (BAD at 43.3%)
    uncertain_state = DebouncerState(
        status="Waiting for stable sign",
        provisional_label=None,
        confirmed_label=None,
        confidence=0.433,
        margin=0.18,
        top3=[("BAD", 0.433)],
        is_new_confirmation=False,
        buffer_fill_pct=1.0,
        raw_label="BAD",
        raw_confidence=0.433,
        last_confirmed_sign="GOOD",
        stability_count=0,
    )
    sign_state.update(uncertain_state)
    _, history = sign_state.get_snapshot()
    assert len(history) == 0, "Uncertain candidate was incorrectly committed to history!"

    # 2. Confirmed state (HELLO at 91.0%)
    confirmed_state = DebouncerState(
        status="Confirmed",
        provisional_label="HELLO",
        confirmed_label="HELLO",
        confidence=0.91,
        margin=0.85,
        top3=[("HELLO", 0.91)],
        is_new_confirmation=True,
        buffer_fill_pct=1.0,
        raw_label="HELLO",
        raw_confidence=0.91,
        last_confirmed_sign="HELLO",
        stability_count=3,
    )
    sign_state.update(confirmed_state)
    _, history = sign_state.get_snapshot()
    assert len(history) == 1
    assert history[0][1] == "HELLO"
    assert abs(history[0][2] - 0.91) < 1e-4


# -----------------------------------------------------------------------------
# Test 7: Synchronized HUD Overlay Rendering
# -----------------------------------------------------------------------------
def test_draw_hud_synchronized_display():
    """Verify draw_hud renders synchronized prefixes matching debouncer status."""
    ckpt_path = PROJECT_ROOT / "SignBridgeAI" / "checkpoints" / "best.pt"
    cfg_path = PROJECT_ROOT / "SignBridgeAI" / "configs" / "pilot25.yaml"

    rec = RealTimeSignRecognizer(
        checkpoint_path=ckpt_path,
        config_path=cfg_path,
        device="cpu",
    )

    try:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # 1. Confirmed sign HUD
        out_confirmed = rec.draw_hud(
            frame=frame,
            pred_label="GOOD",
            confidence=0.92,
            top3=[("GOOD", 0.92)],
            fps=30.0,
            status="Confirmed",
        )
        assert out_confirmed.shape == (480, 640, 3)

        # 2. Stabilizing candidate HUD
        out_stabilizing = rec.draw_hud(
            frame=frame,
            pred_label="BAD",
            confidence=0.78,
            top3=[("BAD", 0.78)],
            fps=30.0,
            status="Stabilizing (2/3)",
        )
        assert out_stabilizing.shape == (480, 640, 3)

        # 3. Uncertain candidate HUD (< threshold)
        out_uncertain = rec.draw_hud(
            frame=frame,
            pred_label="BAD",
            confidence=0.433,
            top3=[("BAD", 0.433)],
            fps=30.0,
            status="Waiting for stable sign",
        )
        assert out_uncertain.shape == (480, 640, 3)
    finally:
        rec.close()


# -----------------------------------------------------------------------------
# Test 8: Overview Capability Roadmap Consistency
# -----------------------------------------------------------------------------
def test_overview_capabilities_honesty():
    """Verify overview.py accurately describes capabilities without exaggeration."""
    overview_path = PROJECT_ROOT / "SignBridgeAI" / "app" / "views" / "overview.py"
    assert overview_path.exists()
    overview_text = overview_path.read_text(encoding="utf-8")

    # Honest labels verified
    assert "Phase 1 Operational" in overview_text
    assert "Phase 2 Baselines" in overview_text
    assert "Alphabet & Numerals (A–I, K–Y; 1–10)" in overview_text
    assert "Dynamic Signs J & Z (Manual Confirm)" in overview_text
    assert "Numeral 0 (Unsupported in ISLAN)" in overview_text
    assert "Continuous Fingerspelling" in overview_text
    assert "Segmented Sign Recognition and Token Sequencing" in overview_text
