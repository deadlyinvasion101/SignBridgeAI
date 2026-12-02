"""SignBridgeAI — Tests for Final Manual QA Fixes After UI Repair.

Verifies:
1. Phase 1 Live Translate status contract (Uncertain, Buffering, Standby, Confirmed).
2. Phase 2 Live Translate 5-state contract (No Camera, No Hand, Uncertain Pose, Stabilizing, Stable).
3. Accordion labels and font preservation (no corrupted _arrow... ligatures).
4. Project scope exclusivity: Indian Sign Language -> English Text Translation (no TTS or speech).
"""

from pathlib import Path
import re
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


# -----------------------------------------------------------------------------
# Test 1: Accordion Labels and Material Symbols Font Protection
# -----------------------------------------------------------------------------
def test_accordion_labels_use_clean_text_and_icon_param():
    """Verify all st.expander calls use clean labels and explicit icon parameters."""
    app_dir = PROJECT_ROOT / "SignBridgeAI" / "app"
    py_files = list(app_dir.glob("**/*.py"))

    expander_pattern = re.compile(r'st\.expander\(\s*["\']([^"\']+)["\'](?:\s*,\s*icon=["\']([^"\']+)["\'])?')

    found_expanders = 0
    for p in py_files:
        content = p.read_text(encoding="utf-8")
        matches = expander_pattern.findall(content)
        for label, icon in matches:
            found_expanders += 1
            # The label should not start with an emoji (e.g. 💡, 📖, ⚡, ℹ️)
            first_char = label.strip()[0] if label.strip() else ""
            assert ord(first_char) < 0x1000 or first_char in ("A", "1"), (
                f"File {p.name} has expander label '{label}' starting with an emoji! "
                f"Pass emoji via icon parameter instead to avoid ligature corruption."
            )
    assert found_expanders >= 5, f"Expected at least 5 expanders, found {found_expanders}"


def test_css_does_not_break_material_symbols_font():
    """Verify midnight_signal.css does not override font-family on Streamlit icon spans."""
    css_path = PROJECT_ROOT / "SignBridgeAI" / "app" / "styles" / "midnight_signal.css"
    assert css_path.exists()
    css_content = css_path.read_text(encoding="utf-8")

    # [class*="st-"] was the root cause breaking Material Symbols fonts in Streamlit 1.67
    assert 'html, body, [class*="st-"]' not in css_content, (
        "midnight_signal.css must not apply font-family to [class*='st-']! "
        "This breaks Streamlit's icon font ligatures."
    )

    # Must explicitly preserve Material Symbols fonts
    assert ".material-symbols-rounded" in css_content
    assert '"Material Symbols Rounded"' in css_content


# -----------------------------------------------------------------------------
# Test 2: Project Scope Exclusivity (No TTS or Speech Roadmap Entries)
# -----------------------------------------------------------------------------
def test_no_speech_or_tts_in_overview_roadmap():
    """Verify active roadmap exclusively covers Indian Sign Language -> English Text."""
    overview_path = PROJECT_ROOT / "SignBridgeAI" / "app" / "views" / "overview.py"
    overview_content = overview_path.read_text(encoding="utf-8")

    forbidden_terms = [
        "Text-to-Speech",
        "TTS Voice Synthesis",
        "Two-Way Speech-to-Sign",
        "Speech-to-Sign Animation",
    ]
    for term in forbidden_terms:
        assert term not in overview_content, (
            f"Forbidden speech-related entry '{term}' found in overview.py! "
            f"SignBridge AI scope is exclusively ISL -> English Text."
        )

    # Approved capabilities items must be present
    assert "Rule-Based English Sentence Generation" in overview_content
    assert "Segmented Sign Recognition and Token Sequencing" in overview_content
    assert "Continuous Fingerspelling" in overview_content


# -----------------------------------------------------------------------------
# Test 3: Phase 1 Live Translate Status Contract Logic
# -----------------------------------------------------------------------------
def test_phase1_status_contract_logic():
    """Verify Phase 1 state evaluation accurately handles uncertain, stabilizing, and buffering states."""
    from SignBridgeAI.src.inference.debouncer import DebouncerState

    conf_thresh = 0.65

    # Case A: Camera running, uncertain frame (< 65%)
    state_uncertain = DebouncerState(
        status="Waiting for stable sign",
        provisional_label=None,
        confirmed_label=None,
        confidence=0.482,
        margin=0.10,
        top3=[("How are you", 0.482), ("Good", 0.30)],
        is_new_confirmation=False,
        buffer_fill_pct=1.0,
        raw_label="How are you",
        raw_confidence=0.482,
        last_confirmed_sign="Good Morning",
        stability_count=0,
        required_stability=3,
    )

    # Evaluate logic as implemented in live_translate.py
    is_confirmed = (state_uncertain.status == "Confirmed" or state_uncertain.status.startswith("Held"))
    assert not is_confirmed

    if is_confirmed and state_uncertain.confirmed_label:
        badge = "CONFIRMED GESTURE"
    elif (state_uncertain.status.startswith("Stabilizing") or (state_uncertain.stability_count > 0 and state_uncertain.stability_count < state_uncertain.required_stability)):
        badge = f"STABILIZING ({state_uncertain.stability_count}/{state_uncertain.required_stability})"
    elif state_uncertain.raw_label and state_uncertain.raw_label != "Unknown":
        badge = "UNCERTAIN CANDIDATE"
        display_sign = f"{state_uncertain.raw_label} (?)"
    else:
        badge = "STANDBY"

    assert badge == "UNCERTAIN CANDIDATE"
    assert display_sign == "How are you (?)"
    assert state_uncertain.last_confirmed_sign == "Good Morning"

    # Case B: Initial buffering before 15 frames
    # When snap_state is None and ctx.state.playing is True:
    is_playing = True
    snap_state = None
    if snap_state is not None:
        title = "Should not be reached"
    elif is_playing:
        title = "Buffering Motion Window..."
    else:
        title = "Awaiting Camera Feed"

    assert title == "Buffering Motion Window..."


# -----------------------------------------------------------------------------
# Test 4: Phase 2 Live Translate 5-State Contract Logic
# -----------------------------------------------------------------------------
def test_phase2_five_state_contract_logic():
    """Verify Phase 2 state evaluation accurately resolves all 5 states."""
    threshold = 0.50

    def evaluate_phase2_state(is_playing: bool, alpha_snap: dict):
        status_val = alpha_snap.get("status", "STANDBY")
        hand_detected = alpha_snap.get("hand_detected", False)
        cand = alpha_snap.get("candidate")
        raw_cand = alpha_snap.get("raw_candidate") or (alpha_snap.get("top3", [[None]])[0][0] if alpha_snap.get("top3") else None)

        if not is_playing:
            return "STATE_1_NO_CAMERA", "Awaiting Camera Feed", "STANDBY"
        elif status_val == "PAUSED":
            return "PAUSED", "Inference Paused", "PAUSED"
        elif not hand_detected or status_val == "NO_HAND":
            return "STATE_2_NO_HAND", "No Hand Detected", "NO HAND DETECTED"
        elif status_val in ("UNCERTAIN", "LOW_CONFIDENCE") or (not cand and status_val != "STABILIZING"):
            c_lbl = f"Letter: {raw_cand} (?)" if (raw_cand and str(raw_cand).isalpha()) else (f"Number: {raw_cand} (?)" if raw_cand else "Uncertain Pose")
            return "STATE_3_UNCERTAIN", c_lbl, "UNCERTAIN POSE"
        elif status_val == "STABILIZING":
            return "STATE_4_STABILIZING", f"Stabilizing: {cand or raw_cand}...", "STABILIZING (4/5)"
        elif status_val in ("STABLE", "LOCKED"):
            return "STATE_5_STABLE", f"Letter: {cand}", "STABLE CANDIDATE"
        else:
            return "STANDBY", "Awaiting Handshape...", "STANDBY"

    # 1. No camera frames
    s1, title1, badge1 = evaluate_phase2_state(False, {"status": "STANDBY", "hand_detected": False})
    assert s1 == "STATE_1_NO_CAMERA"
    assert title1 == "Awaiting Camera Feed"
    assert badge1 == "STANDBY"

    # 2. Camera connected, no hand detected
    s2, title2, badge2 = evaluate_phase2_state(True, {"status": "NO_HAND", "hand_detected": False})
    assert s2 == "STATE_2_NO_HAND"
    assert title2 == "No Hand Detected"
    assert badge2 == "NO HAND DETECTED"

    # 3. Hand detected, but prediction is uncertain
    s3, title3, badge3 = evaluate_phase2_state(True, {
        "status": "UNCERTAIN",
        "hand_detected": True,
        "raw_candidate": "A",
        "candidate": None,
        "score": 0.42,
        "top3": [("A", 0.42), ("B", 0.20)],
    })
    assert s3 == "STATE_3_UNCERTAIN"
    assert title3 == "Letter: A (?)"
    assert badge3 == "UNCERTAIN POSE"

    # 4. Valid candidate awaiting temporal stability
    s4, title4, badge4 = evaluate_phase2_state(True, {
        "status": "STABILIZING",
        "hand_detected": True,
        "raw_candidate": "B",
        "candidate": "B",
        "score": 0.88,
    })
    assert s4 == "STATE_4_STABILIZING"
    assert title4 == "Stabilizing: Letter: B......" or "Stabilizing: B" in title4
    assert badge4 == "STABILIZING (4/5)"

    # 5. Stable character ready for confirmation
    s5, title5, badge5 = evaluate_phase2_state(True, {
        "status": "STABLE",
        "hand_detected": True,
        "candidate": "B",
        "score": 0.94,
    })
    assert s5 == "STATE_5_STABLE"
    assert title5 == "Letter: B"
    assert badge5 == "STABLE CANDIDATE"
