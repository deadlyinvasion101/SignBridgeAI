"""Focused automated tests for P12.16 Phase 2 Fingerspelling Session Workflow."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock
import numpy as np
import pytest

from SignBridgeAI.app.views.live_translate import (
    LiveTranslateVideoProcessor,
    ThreadSafeAlphabetState,
    ThreadSafeLiveConfig,
)
from SignBridgeAI.src.alphabet.predict import (
    AlphabetPredictor,
    CharacterAccumulator,
    PredictionResult,
)
from SignBridgeAI.src.alphabet.session import (
    FingerspellingSessionManager,
    suggest_word_corrections,
)
from SignBridgeAI.src.translation.translator import GlossToEnglishTranslator


def _pred(label: str, score: float = 0.90, confident: bool = True) -> PredictionResult:
    return PredictionResult(
        status="SUCCESS" if confident else "LOW_CONFIDENCE",
        label=label,
        score=score,
        top3=[(label, score), ("A", 0.05), ("B", 0.03)],
        is_valid=True,
        is_confident=confident,
        reason=None if confident else f"Model score {score:.3f} below threshold 0.50.",
    )


def _no_hand() -> PredictionResult:
    return PredictionResult(
        status="NO_HAND",
        label=None,
        score=0.0,
        top3=[],
        is_valid=False,
        is_confident=False,
        reason="No hands detected in frame.",
    )


def _drive_stable(sess: FingerspellingSessionManager, char: str, score: float = 0.90, frames: int = 4) -> dict:
    snap = {}
    for _ in range(frames):
        snap = sess.process_prediction(_pred(char, score=score, confident=True))
    return snap


def test_stable_character_commitment_and_distinct_statuses() -> None:
    """Verify UNSTABLE -> STABLE -> COMMITTED lifecycle and explicit user commitment."""
    sess = FingerspellingSessionManager()

    # Frames 1-3 remain UNSTABLE (cannot commit yet)
    for _ in range(3):
        snap = sess.process_prediction(_pred("B", 0.91))
        assert snap["workflow_status"] == "UNSTABLE"
        assert snap["can_commit"] is False
        assert sess.commit_candidate() is False

    # Frame 4 hits 4/5 agreement -> STABLE
    snap4 = sess.process_prediction(_pred("B", 0.91))
    assert snap4["workflow_status"] == "STABLE"
    assert snap4["candidate"] == "B"
    assert snap4["can_commit"] is True

    # Explicit user commit succeeds -> transitions to COMMITTED
    assert sess.commit_candidate() is True
    assert sess.raw_buffer_str == "B"
    assert sess.workflow_status == "COMMITTED"
    assert sess.get_snapshot()["can_commit"] is False


def test_uncertain_candidate_rejection() -> None:
    """Uncertain, low-confidence, invalid, and no-hand frames must never commit."""
    sess = FingerspellingSessionManager()

    for _ in range(5):
        snap = sess.process_prediction(_pred("K", score=0.35, confident=False))
        assert snap["workflow_status"] == "UNCERTAIN"
        assert snap["can_commit"] is False
        assert sess.commit_candidate() is False

    bad = PredictionResult(status="INVALID_INPUT", label=None, is_valid=False, is_confident=False)
    snap_bad = sess.process_prediction(bad)
    assert snap_bad["workflow_status"] == "NO_HAND"
    assert sess.commit_candidate() is False
    assert sess.raw_buffer_str == ""


def test_held_pose_duplicate_prevention() -> None:
    """Holding an identical pose after commit locks against accidental duplicate commits."""
    sess = FingerspellingSessionManager()
    _drive_stable(sess, "O", score=0.92)
    assert sess.commit_candidate() is True
    assert sess.raw_buffer_str == "O"

    # Holding "O" for 10 more frames stays COMMITTED/LOCKED and refuses duplicate commit
    for _ in range(10):
        snap = sess.process_prediction(_pred("O", score=0.93))
        assert snap["workflow_status"] == "COMMITTED"
        assert snap["status"] == "LOCKED"
        assert snap["can_commit"] is False
        assert sess.commit_candidate() is False

    assert sess.raw_buffer_str == "O"


def test_repeated_consecutive_characters_book_letter_happy() -> None:
    """Support consecutive identical letters via neutral re-arm OR explicit re-arm + new char switch."""
    # Path 1: Physical neutral release re-arms consecutive 'O' in BOOK
    sess = FingerspellingSessionManager(neutral_cooldown_frames=2)
    _drive_stable(sess, "B")
    assert sess.commit_candidate() is True

    # Switching directly from B to O works cleanly without manual re-arm
    snap_o1 = _drive_stable(sess, "O", frames=5)
    assert snap_o1["workflow_status"] == "STABLE"
    assert sess.commit_candidate() is True
    assert sess.raw_buffer_str == "BO"

    # Release hand (2 neutral NO_HAND frames) then sign second O
    sess.process_prediction(_no_hand())
    sess.process_prediction(_no_hand())
    assert sess.consensus_filter.is_armed is True
    snap_o2 = _drive_stable(sess, "O")
    assert snap_o2["workflow_status"] == "STABLE"
    assert sess.commit_candidate() is True

    _drive_stable(sess, "K", frames=5)
    assert sess.commit_candidate() is True
    assert sess.raw_buffer_str == "BOOK"

    # Path 2: Explicit Re-arm button allows deliberate double letter without hand removal (HAPPY)
    sess2 = FingerspellingSessionManager()
    for ch in ("H", "A", "P"):
        _drive_stable(sess2, ch, frames=5)
        assert sess2.commit_candidate() is True
    assert sess2.commit_candidate() is False  # Held P is locked

    sess2.rearm_repeat()
    _drive_stable(sess2, "P", frames=4)
    assert sess2.commit_candidate() is True
    _drive_stable(sess2, "Y", frames=5)
    assert sess2.commit_candidate() is True
    assert sess2.raw_buffer_str == "HAPPY"

    # Path 3: LETTER
    sess2.finish_word()
    for idx, ch in enumerate(("L", "E", "T", "T", "E", "R")):
        if idx > 0 and ch == "T" and sess2.buffer_tokens[-1]["char"] == "T":
            sess2.rearm_repeat()
        _drive_stable(sess2, ch, frames=5)
        assert sess2.commit_candidate() is True
    assert sess2.raw_buffer_str == "LETTER"


def test_undo_deletion_and_atomic_numeral_10() -> None:
    """Verify Delete removes atomic tokens (including '10') and multi-step Undo reverses edits."""
    sess = FingerspellingSessionManager()
    _drive_stable(sess, "H")
    assert sess.commit_candidate() is True
    _drive_stable(sess, "I", frames=5)
    assert sess.commit_candidate() is True
    _drive_stable(sess, "10", frames=5)
    assert sess.commit_candidate() is True
    assert sess.get_snapshot()["buffer_tokens"] == ["H", "I", "10"]

    # Delete removes entire '10' token rather than turning '10' into '1'
    assert sess.delete_last_character() is True
    assert sess.get_snapshot()["buffer_tokens"] == ["H", "I"]

    # Undo restores '10'
    assert sess.undo() is True
    assert sess.get_snapshot()["buffer_tokens"] == ["H", "I", "10"]

    # Delete '10' again, finish word, then undo word finalization back into active buffer
    assert sess.delete_last_character() is True
    assert sess.finish_word() == "HI"
    assert sess.raw_buffer_str == ""
    assert sess.raw_completed_words == ["HI"]

    assert sess.undo() is True
    assert sess.raw_buffer_str == "HI"
    assert sess.raw_completed_words == []


def test_space_finish_word_and_clear_with_undo() -> None:
    """Verify Space, Finish Word separation, Clear reset, and Clear recovery via Undo."""
    sess = FingerspellingSessionManager()
    for ch in ("G", "O"):
        _drive_stable(sess, ch, frames=5)
        assert sess.commit_candidate() is True

    # Space commits "GO" and inserts space boundary
    assert sess.add_space() is True
    assert sess.raw_buffer_str == ""
    assert sess.raw_completed_words == ["GO"]
    assert sess.raw_completed_text == "GO "

    for ch in ("N", "O", "W"):
        _drive_stable(sess, ch, frames=5)
        assert sess.commit_candidate() is True
    assert sess.raw_buffer_str == "NOW"
    assert sess.raw_completed_words == ["GO"]  # Active buffer still strictly separate!

    assert sess.finish_word() == "NOW"
    assert sess.raw_buffer_str == ""
    assert sess.raw_completed_words == ["GO", "NOW"]
    assert sess.raw_completed_text == "GO NOW"

    # Clear wipes active & completed buffers while preserving undo rescue
    sess.clear()
    assert sess.raw_buffer_str == ""
    assert sess.raw_completed_words == []
    assert sess.undo() is True
    assert sess.raw_completed_words == ["GO", "NOW"]


def test_tracking_loss_during_commitment_preserves_buffer() -> None:
    """Temporary NO_HAND tracking loss must never corrupt active buffer or emit spurious spaces."""
    sess = FingerspellingSessionManager()
    _drive_stable(sess, "B")
    assert sess.commit_candidate() is True
    _drive_stable(sess, "O", frames=5)
    assert sess.commit_candidate() is True

    # Simulate 20 frames of temporary camera occlusion / NO_HAND tracking drop
    for _ in range(20):
        snap = sess.process_prediction(_no_hand())
        assert snap["workflow_status"] == "NO_HAND"

    assert sess.raw_buffer_str == "BO"
    assert sess.raw_completed_words == []
    assert sess.commit_candidate() is False

    # Same contract in CharacterAccumulator when auto-commit is OFF
    acc = CharacterAccumulator(predictor=MagicMock(spec=AlphabetPredictor))
    acc.enable_auto_commit = False
    acc.add_character("H")
    acc.add_character("I")
    acc.predictor.predict_static.return_value = _no_hand()
    for _ in range(15):
        snap_acc = acc.process_frame(np.zeros(126, dtype=np.float32), np.zeros(2, dtype=np.float32))
        assert snap_acc["word_completed"] is None
    assert acc.text == "HI"
    assert acc.word_decoder.current_word_str == "HI"


def test_optional_dictionary_correction_keeps_raw_and_glosses_separate() -> None:
    """Dictionary suggestions must be optional, user-confirmed, and never alter raw chars or Phase 1 glosses."""
    sess = FingerspellingSessionManager()
    for ch in ("B", "O", "K"):
        _drive_stable(sess, ch, frames=5)
        sess.commit_candidate()
    sess.finish_word()

    assert sess.raw_completed_words == ["BOK"]
    sugg = sess.get_active_suggestions()
    words = [s["word"] for s in sugg["suggestions"]]
    assert "BOOK" in words
    # Nothing rewritten automatically!
    assert sess.confirmed_corrected_text == "BOK"

    # Numerals do not receive spurious English word rewrites
    assert suggest_word_corrections("10")["suggestions"] == []

    # User explicitly confirms BOOK while raw BOK stays intact
    assert sess.apply_word_correction("BOOK") is True
    snap = sess.get_snapshot()
    assert snap["completed_text"] == "BOK"
    assert snap["corrected_completed_text"] == "BOOK"

    # Phase 1 gloss translation remains unaffected
    translator = GlossToEnglishTranslator()
    assert translator.translate(["Thank you"]) == "Thank you."


def test_thread_safe_alphabet_state_consistency_and_transient_reset() -> None:
    """ThreadSafeAlphabetState preserves buffers across offline resets and syncs with WebRTC processor."""
    state = ThreadSafeAlphabetState()

    # Drive B into STABLE state via update() snapshots
    for _ in range(4):
        state.update(
            {
                "status": "STABLE",
                "candidate": "B",
                "raw_candidate": "B",
                "score": 0.91,
                "top3": [("B", 0.91), ("D", 0.05), ("A", 0.04)],
                "is_armed": True,
                "is_confident": True,
                "hand_detected": True,
            }
        )
    assert state.commit_stable_candidate() is True
    assert state.get_snapshot()["buffer_text"] == "B"

    # Camera stop / transient reset clears live candidate WITHOUT wiping buffer
    state.reset_transient_state()
    snap_offline = state.get_snapshot()
    assert snap_offline["candidate"] is None
    assert snap_offline["buffer_text"] == "B"

    # Finish word & verify separate buffer vs completed words
    assert state.finish_word() == "B"
    snap_done = state.get_snapshot()
    assert snap_done["buffer_text"] == ""
    assert snap_done["completed_words"] == ["B"]

    # Video processor consumes pending filter op without accessing st.session_state
    cfg = ThreadSafeLiveConfig(mode="alphabet", alphabet_mode="baseline")
    proc = LiveTranslateVideoProcessor(
        recognizer_instance=None,
        debouncer_instance=None,
        state_container=None,
        alphabet_state=state,
        shared_config=cfg,
    )
    assert proc.alphabet_state.consume_pending_filter_op() == ("rearm", None)
