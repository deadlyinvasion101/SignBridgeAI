"""SignBridge AI — Phase 2 Fingerspelling Session Workflow & State Manager (P12.16).

Provides an explicit, user-controlled character-to-word fingerspelling workflow:
- Clear distinction between STANDBY/NO_HAND, UNCERTAIN, UNSTABLE, STABLE, and COMMITTED.
- Strict uncertainty gate preventing low-confidence candidates from silent commitment.
- Hold-duplicate prevention combined with physical neutral re-arm AND explicit user re-arm
  so consecutive identical letters (e.g., BOOK, LETTER, HAPPY) are cleanly supported.
- Tracking-loss resilience: temporary NO_HAND / tracking drop never corrupts the buffer.
- Atomic token buffer vs separated finalized completed words, full multi-step Undo stack,
  Delete Character, Space, Finish Word, and Clear controls.
- Optional, strictly user-confirmed dictionary correction keeping raw characters separate.
"""

from __future__ import annotations

import copy
from difflib import SequenceMatcher
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .predict import AlphabetConsensusFilter, PredictionResult


# Offline everyday English / ISL-context dictionary for optional user-confirmed suggestions.
# Strictly opt-in: never applied automatically, never rewrites Phase 1 glosses.
DEFAULT_FINGERSPELLING_LEXICON: Tuple[str, ...] = (
    "ABOUT", "AFTER", "AGAIN", "ALL", "ALWAYS", "AM", "AND", "ANGRY", "APPLE", "ARE",
    "AT", "BACK", "BALL", "BALLOON", "BANK", "BECAUSE", "BED", "BEFORE", "BELL", "BEST",
    "BETTER", "BIG", "BOOK", "BOOKS", "BOTTLE", "BOX", "BOY", "BREAD", "BROTHER", "BUS",
    "BUY", "CALL", "CALENDAR", "CAMPUS", "CAR", "CARE", "CAT", "CHAIR", "CHECK", "CLASS",
    "CLASSROOM", "CLEAN", "COFFEE", "COLD", "COLLEGE", "COME", "COMPUTER", "COOK", "COOL",
    "DAY", "DEAF", "DINNER", "DOCTOR", "DOG", "DOOR", "DRINK", "EAT", "EIGHT", "EMAIL",
    "ENGLISH", "EVENING", "EVERY", "EXAM", "EXCUSE", "FAMILY", "FAST", "FATHER", "FEEL",
    "FEVER", "FINE", "FINISH", "FIVE", "FOOD", "FOOT", "FOUR", "FREE", "FRIEND", "FROM",
    "FRUIT", "FULL", "GIRL", "GIVE", "GLASS", "GO", "GOOD", "GRANDFATHER", "GRANDMOTHER",
    "GREEN", "HAPPY", "HAVE", "HEAD", "HEADACHE", "HEAR", "HELLO", "HELP", "HER", "HERE",
    "HIM", "HOME", "HOPE", "HOSPITAL", "HOT", "HOUSE", "HOW", "HUNGRY", "INDIA", "INDIAN",
    "INSIDE", "KEEP", "KEY", "KIND", "KITCHEN", "KNOW", "LAST", "LATE", "LEARN", "LEFT",
    "LESS", "LETTER", "LETTERS", "LIBRARY", "LIGHT", "LIKE", "LISTEN", "LIVE", "LOOK",
    "LOVE", "LUNCH", "MAN", "MANY", "MEDICINE", "MEET", "MEETING", "MILK", "MINUTE",
    "MONDAY", "MONEY", "MOON", "MORE", "MORNING", "MOTHER", "NAME", "NEAR", "NEED",
    "NEWS", "NEXT", "NICE", "NIGHT", "NINE", "NO", "NOT", "NOTES", "NOW", "NUMBER",
    "OFFICE", "OKAY", "ONE", "OPEN", "ORANGE", "OUTSIDE", "PAPER", "PARENTS", "PASS",
    "PEN", "PEOPLE", "PHONE", "PLACE", "PLANT", "PLEASE", "POUR", "PROBLEM", "PROJECT",
    "QUIET", "RAIN", "READ", "READY", "REPEAT", "REST", "RICE", "RIGHT", "ROOM", "RUN",
    "SAD", "SATURDAY", "SCHOOL", "SEE", "SEVEN", "SHARE", "SHE", "SIGN", "SIGNAL",
    "SISTER", "SIT", "SIX", "SLEEP", "SLOW", "SMALL", "SOON", "SORRY", "SPEAK", "SPELL",
    "START", "STATION", "STOP", "STORE", "STRAIGHT", "STREET", "STUDY", "SUCCESS",
    "SUGAR", "SUNDAY", "SURE", "TABLE", "TAKE", "TEA", "TEACHER", "TEN", "TEST",
    "THANK", "THANKS", "THAT", "THE", "THEIR", "THERE", "THEY", "THINK", "THIS",
    "THREE", "TIME", "TIRED", "TODAY", "TOMORROW", "TOOL", "TRAIN", "TREE", "TROUBLE",
    "TRUTH", "TWO", "UNDERSTAND", "UNIVERSITY", "VERY", "WAIT", "WAKE", "WALK", "WANT",
    "WATER", "WAY", "WEEK", "WELCOME", "WELL", "WHAT", "WHEN", "WHERE", "WHO", "WHY",
    "WINDOW", "WOMAN", "WORD", "WORDS", "WORK", "WORRY", "WRITE", "YEAR", "YELLOW",
    "YES", "YESTERDAY", "YOU", "YOUR",
)


def _edit_distance(a: str, b: str) -> int:
    """Compute unweighted Levenshtein distance between two uppercase strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def suggest_word_corrections(
    raw_word: str,
    *,
    lexicon: Iterable[str] = DEFAULT_FINGERSPELLING_LEXICON,
    max_suggestions: int = 3,
    max_edit_distance: int = 2,
) -> Dict[str, Any]:
    """Return optional ranked dictionary suggestions for a fingerspelled string.

    Purely advisory: never alters raw characters automatically.
    Numerals (e.g. '10', '2026') or strings containing digits return no word rewrites.
    """
    cleaned = str(raw_word or "").strip().upper()
    if len(cleaned) < 2 or not cleaned.isalpha():
        return {
            "raw_word": cleaned,
            "is_exact_match": False,
            "suggestions": [],
        }

    vocab = sorted({str(w).strip().upper() for w in lexicon if str(w).strip()})
    if cleaned in vocab:
        return {
            "raw_word": cleaned,
            "is_exact_match": True,
            "suggestions": [],
        }

    scored: List[Tuple[float, int, str]] = []
    allowed_dist = max(1, min(max_edit_distance, max(1, len(cleaned) // 2)))
    for cand in vocab:
        if abs(len(cand) - len(cleaned)) > allowed_dist:
            continue
        dist = _edit_distance(cleaned, cand)
        if dist <= allowed_dist:
            ratio = SequenceMatcher(None, cleaned, cand).ratio()
            # Higher score is better: prioritize fewer edits, then similarity ratio
            rank_score = ratio - (0.15 * dist)
            scored.append((rank_score, -dist, cand))

    scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    suggestions = [
        {"word": cand, "distance": -neg_dist, "similarity": round(SequenceMatcher(None, cleaned, cand).ratio(), 3)}
        for _, neg_dist, cand in scored[:max_suggestions]
    ]
    return {
        "raw_word": cleaned,
        "is_exact_match": False,
        "suggestions": suggestions,
    }


class FingerspellingSessionManager:
    """Thread-safe session state machine for Phase 2 fingerspelling-to-word construction.

    Manages:
    - Live frame consensus tracking (STANDBY / UNCERTAIN / UNSTABLE / STABLE / COMMITTED)
    - Explicit character commitment with held-pose duplicate lock & re-arm support
    - Tracking-loss buffer protection (NO_HAND never wipes or corrupts accumulated tokens)
    - Active character buffer separated from finalized completed words
    - Multi-step Undo stack across Commit, Delete, Space, Finish Word, Clear, and Correction
    - Optional user-confirmed dictionary correction with raw preservation
    """

    def __init__(
        self,
        *,
        window_size: int = 5,
        agreement_threshold: int = 4,
        neutral_cooldown_frames: int = 2,
        lexicon: Iterable[str] = DEFAULT_FINGERSPELLING_LEXICON,
    ):
        self.lock = threading.RLock()
        self.consensus_filter = AlphabetConsensusFilter(
            window_size=window_size,
            agreement_threshold=agreement_threshold,
            neutral_cooldown_frames=neutral_cooldown_frames,
        )
        self.lexicon: Tuple[str, ...] = tuple(sorted({str(w).strip().upper() for w in lexicon if str(w).strip()}))

        # Recognition state
        self.workflow_status: str = "STANDBY"   # STANDBY | NO_HAND | UNCERTAIN | UNSTABLE | STABLE | COMMITTED | PAUSED
        self.filter_status: str = "STANDBY"     # Compatible filter label: STANDBY | NO_HAND | UNCERTAIN | STABILIZING | STABLE | LOCKED | PAUSED
        self.current_candidate: Optional[str] = None
        self.raw_candidate: Optional[str] = None
        self.current_score: float = 0.0
        self.current_is_confident: bool = False
        self.hand_detected: bool = False
        self.top3: List[Tuple[str, float]] = []
        self.reason: Optional[str] = None
        self.is_paused: bool = False
        self.last_frame_time: float = 0.0

        # Active character buffer vs completed words (strictly separated)
        self.buffer_tokens: List[Dict[str, Any]] = []
        self.completed_words: List[Dict[str, Any]] = []
        self.trailing_space: bool = False
        self.history: List[Dict[str, Any]] = []
        self._undo_stack: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Internal Snapshot / Undo Helpers
    # ------------------------------------------------------------------

    def _capture_edit_state(self) -> Dict[str, Any]:
        return {
            "buffer_tokens": copy.deepcopy(self.buffer_tokens),
            "completed_words": copy.deepcopy(self.completed_words),
            "trailing_space": self.trailing_space,
            "history": copy.deepcopy(self.history),
            "is_armed": self.consensus_filter.is_armed,
            "locked_char": self.consensus_filter.locked_char,
        }

    def _push_undo_snapshot(self) -> None:
        self._undo_stack.append(self._capture_edit_state())
        if len(self._undo_stack) > 100:
            self._undo_stack.pop(0)

    def _restore_edit_state(self, state: Dict[str, Any]) -> None:
        self.buffer_tokens = copy.deepcopy(state["buffer_tokens"])
        self.completed_words = copy.deepcopy(state["completed_words"])
        self.trailing_space = bool(state["trailing_space"])
        self.history = copy.deepcopy(state["history"])
        self.consensus_filter.is_armed = bool(state["is_armed"])
        self.consensus_filter.locked_char = state["locked_char"]
        self._refresh_lock_status_after_edit()

    def _refresh_lock_status_after_edit(self) -> None:
        """Keep workflow_status coherent immediately after a UI edit or re-arm."""
        if self.is_paused:
            self.workflow_status = "PAUSED"
            self.filter_status = "PAUSED"
            return
        if not self.consensus_filter.is_armed and self.current_candidate == self.consensus_filter.locked_char and self.current_candidate is not None:
            self.workflow_status = "COMMITTED"
            self.filter_status = "LOCKED"
        elif self.consensus_filter.is_armed and self.consensus_filter.last_stable_candidate is not None and self.current_is_confident:
            self.current_candidate = self.consensus_filter.last_stable_candidate
            self.workflow_status = "STABLE"
            self.filter_status = "STABLE"

    # ------------------------------------------------------------------
    # Recognition Frame Update & State Mapping
    # ------------------------------------------------------------------

    def process_prediction(self, pred_res: PredictionResult) -> Dict[str, Any]:
        """Ingest one static PredictionResult and update recognition telemetry without touching committed text."""
        with self.lock:
            now = time.time()
            self.last_frame_time = now

            if self.is_paused:
                self.workflow_status = "PAUSED"
                self.filter_status = "PAUSED"
                self.current_candidate = None
                self.raw_candidate = None
                self.current_score = 0.0
                self.current_is_confident = False
                self.top3 = []
                self.reason = "Inference paused by user."
                return self.get_snapshot()

            cand, avg_score, filt_status = self.consensus_filter.update(pred_res)
            self.hand_detected = bool(pred_res.is_valid and pred_res.status not in ("NO_HAND", "INVALID_INPUT"))
            self.raw_candidate = pred_res.label if pred_res.is_valid else None
            self.top3 = list(pred_res.top3)
            self.reason = pred_res.reason

            if not pred_res.is_valid or pred_res.status in ("NO_HAND", "INVALID_INPUT"):
                # Temporary tracking loss: preserve buffer & completed words completely untouched!
                self.current_candidate = None
                self.current_score = 0.0
                self.current_is_confident = False
                self.filter_status = "NO_HAND" if pred_res.status == "NO_HAND" else "STANDBY"
                self.workflow_status = "NO_HAND"
            elif filt_status == "UNCERTAIN" or not pred_res.is_confident:
                self.current_candidate = None
                self.current_score = float(pred_res.score)
                self.current_is_confident = False
                self.filter_status = "UNCERTAIN"
                self.workflow_status = "UNCERTAIN"
            elif filt_status == "STABILIZING":
                self.current_candidate = self.raw_candidate
                self.current_score = float(pred_res.score)
                self.current_is_confident = bool(pred_res.is_confident)
                self.filter_status = "STABILIZING"
                self.workflow_status = "UNSTABLE"
            elif filt_status == "STABLE":
                self.current_candidate = cand
                self.current_score = float(avg_score)
                self.current_is_confident = True
                self.filter_status = "STABLE"
                self.workflow_status = "STABLE"
            elif filt_status == "LOCKED":
                self.current_candidate = cand
                self.current_score = float(avg_score)
                self.current_is_confident = True
                self.filter_status = "LOCKED"
                self.workflow_status = "COMMITTED"
            else:
                self.current_candidate = None
                self.current_score = 0.0
                self.current_is_confident = False
                self.filter_status = filt_status
                self.workflow_status = "STANDBY"

            return self.get_snapshot()

    def sync_external_frame_snapshot(self, snap: MappingLike) -> None:
        """Synchronize live frame telemetry from an external CharacterAccumulator/WebRTC snapshot."""
        with self.lock:
            self.last_frame_time = time.time()
            raw_status = str(snap.get("status", "STANDBY")).upper()
            inferred_hand = raw_status not in ("NO_HAND", "STANDBY", "OFFLINE", "INVALID_INPUT", "PAUSED")
            self.hand_detected = bool(snap.get("hand_detected", inferred_hand)) or inferred_hand
            self.raw_candidate = snap.get("raw_candidate")
            self.top3 = list(snap.get("top3", []))
            self.reason = snap.get("reason")
            self.current_is_confident = bool(snap.get("is_confident", False))

            if self.is_paused or raw_status == "PAUSED":
                self.workflow_status = "PAUSED"
                self.filter_status = "PAUSED"
                self.current_candidate = None
                self.current_score = 0.0
                return

            if not self.hand_detected or raw_status in ("NO_HAND", "STANDBY", "INVALID_INPUT"):
                self.workflow_status = "NO_HAND" if raw_status == "NO_HAND" else "STANDBY"
                self.filter_status = raw_status
                self.current_candidate = None
                self.current_score = 0.0
                # Propagate neutral re-arm when hand is absent
                if not snap.get("is_armed", True):
                    self.consensus_filter.is_armed = False
                else:
                    self.consensus_filter.is_armed = True
                    self.consensus_filter.locked_char = None
                return

            self.current_score = float(snap.get("score", 0.0))
            if raw_status in ("UNCERTAIN", "LOW_CONFIDENCE"):
                self.workflow_status = "UNCERTAIN"
                self.filter_status = "UNCERTAIN"
                self.current_candidate = None
            elif raw_status == "STABILIZING":
                self.workflow_status = "UNSTABLE"
                self.filter_status = "STABILIZING"
                self.current_candidate = snap.get("raw_candidate")
            elif raw_status == "LOCKED":
                self.workflow_status = "COMMITTED"
                self.filter_status = "LOCKED"
                self.current_candidate = snap.get("candidate")
            elif raw_status == "STABLE":
                cand = snap.get("candidate")
                # Respect local session lock if UI already committed this held candidate before WebRTC ticked
                if not self.consensus_filter.is_armed and cand == self.consensus_filter.locked_char:
                    self.workflow_status = "COMMITTED"
                    self.filter_status = "LOCKED"
                else:
                    self.workflow_status = "STABLE"
                    self.filter_status = "STABLE"
                self.current_candidate = cand
            else:
                self.workflow_status = "STANDBY"
                self.filter_status = raw_status
                self.current_candidate = snap.get("candidate")

    # ------------------------------------------------------------------
    # Explicit Character Commitment & Re-arm Controls
    # ------------------------------------------------------------------

    def commit_candidate(self) -> bool:
        """Commit the currently STABLE candidate character into the active character buffer.

        Strictly rejects UNCERTAIN, UNSTABLE, NO_HAND, PAUSED, or already-COMMITTED (held) poses.
        """
        with self.lock:
            if self.is_paused:
                return False
            if self.workflow_status != "STABLE":
                return False
            if not self.current_candidate or not self.current_is_confident:
                return False

            char = str(self.current_candidate).strip()
            if not char:
                return False

            return self._append_token_locked(
                char=char,
                score=self.current_score,
                source="Consensus Voter",
            )

    def commit_manual_character(
        self,
        char: str,
        *,
        score: float = 1.0,
        source: str = "Manual Selection",
        allow_repeat_override: bool = False,
    ) -> bool:
        """Explicit user-confirmed character addition (e.g., Top-3 manual selection or Dynamic J/Z).

        Requires non-empty character; never runs passively. Respects hold lock unless
        allow_repeat_override=True.
        """
        with self.lock:
            cleaned = str(char or "").strip()
            if not cleaned:
                return False
            if not allow_repeat_override and not self.consensus_filter.is_armed and cleaned == self.consensus_filter.locked_char:
                return False
            return self._append_token_locked(char=cleaned, score=float(score), source=source)

    def _append_token_locked(self, *, char: str, score: float, source: str) -> bool:
        self._push_undo_snapshot()
        now = time.time()
        self.trailing_space = False
        self.buffer_tokens.append(
            {
                "char": char,
                "score": round(float(score), 4),
                "source": source,
                "timestamp": now,
            }
        )
        # Lock same held pose until hand leaves or user clicks Re-arm / changes character
        self.consensus_filter.commit_character(char)
        self.workflow_status = "COMMITTED"
        self.filter_status = "LOCKED"

        self.history.append(
            {
                "time": time.strftime("%H:%M:%S"),
                "char": char,
                "score": f"{float(score) * 100:.1f}%" if source != "Dynamic DTW" else "Experimental DTW",
                "source": source,
                "buffer": self.raw_buffer_str,
                "completed_words": self.raw_completed_text,
            }
        )
        return True

    def rearm_repeat(self) -> None:
        """Explicitly re-arm the session so the same held pose can be deliberately committed again."""
        with self.lock:
            self.consensus_filter.is_armed = True
            self.consensus_filter.locked_char = None
            if not self.is_paused and self.workflow_status == "COMMITTED" and self.current_candidate and self.current_is_confident:
                self.workflow_status = "STABLE"
                self.filter_status = "STABLE"

    def set_paused(self, paused: bool) -> None:
        with self.lock:
            self.is_paused = bool(paused)
            if self.is_paused:
                self.workflow_status = "PAUSED"
                self.filter_status = "PAUSED"
            else:
                self.workflow_status = "STANDBY"
                self.filter_status = "STANDBY"

    # ------------------------------------------------------------------
    # Word Builder Editing Controls
    # ------------------------------------------------------------------

    def delete_last_character(self) -> bool:
        """Delete the last committed character token from the active buffer (or trailing space if buffer empty)."""
        with self.lock:
            if self.buffer_tokens:
                self._push_undo_snapshot()
                self.buffer_tokens.pop()
                self.consensus_filter.is_armed = True
                self.consensus_filter.locked_char = None
                self._refresh_lock_status_after_edit()
                return True
            if self.trailing_space:
                self._push_undo_snapshot()
                self.trailing_space = False
                return True
            return False

    def finish_word(self) -> Optional[str]:
        """Finalize the active character buffer into Completed Words and reset buffer cleanly."""
        with self.lock:
            if not self.buffer_tokens:
                return None
            self._push_undo_snapshot()
            raw_word = self.raw_buffer_str
            avg_conf = sum(t["score"] for t in self.buffer_tokens) / max(1, len(self.buffer_tokens))
            self.completed_words.append(
                {
                    "raw_word": raw_word,
                    "tokens": copy.deepcopy(self.buffer_tokens),
                    "avg_confidence": round(avg_conf, 4),
                    "timestamp": time.time(),
                    "confirmed_correction": None,
                }
            )
            self.buffer_tokens.clear()
            self.trailing_space = False
            # Re-arm cleanly for next word
            self.consensus_filter.is_armed = True
            self.consensus_filter.locked_char = None
            self.consensus_filter.window.clear()
            self._refresh_lock_status_after_edit()
            return raw_word

    def add_space(self) -> bool:
        """Commit active buffer (if non-empty) as a word and mark a space boundary."""
        with self.lock:
            if self.buffer_tokens:
                self._push_undo_snapshot()
                raw_word = self.raw_buffer_str
                avg_conf = sum(t["score"] for t in self.buffer_tokens) / max(1, len(self.buffer_tokens))
                self.completed_words.append(
                    {
                        "raw_word": raw_word,
                        "tokens": copy.deepcopy(self.buffer_tokens),
                        "avg_confidence": round(avg_conf, 4),
                        "timestamp": time.time(),
                        "confirmed_correction": None,
                    }
                )
                self.buffer_tokens.clear()
                self.trailing_space = True
                self.consensus_filter.is_armed = True
                self.consensus_filter.locked_char = None
                self.consensus_filter.window.clear()
                self._refresh_lock_status_after_edit()
                return True
            if self.completed_words and not self.trailing_space:
                self._push_undo_snapshot()
                self.trailing_space = True
                return True
            return False

    def apply_word_correction(self, suggestion: str, *, word_index: Optional[int] = None) -> bool:
        """Apply an optional user-confirmed correction to a completed word while preserving raw_word."""
        with self.lock:
            cleaned = str(suggestion or "").strip().upper()
            if not cleaned or not self.completed_words:
                return False
            idx = (len(self.completed_words) - 1) if word_index is None else int(word_index)
            if idx < 0 or idx >= len(self.completed_words):
                return False
            self._push_undo_snapshot()
            self.completed_words[idx]["confirmed_correction"] = cleaned
            return True

    def undo(self) -> bool:
        """Revert the most recent buffer/word/clear action cleanly."""
        with self.lock:
            if not self._undo_stack:
                return False
            prev = self._undo_stack.pop()
            self._restore_edit_state(prev)
            return True

    def clear(self) -> bool:
        """Clear active character buffer, completed words, and live lock (undoable)."""
        with self.lock:
            had_content = bool(self.buffer_tokens or self.completed_words or self.trailing_space or self.history)
            if had_content:
                self._push_undo_snapshot()
            self.buffer_tokens.clear()
            self.completed_words.clear()
            self.trailing_space = False
            self.history.clear()
            self.consensus_filter.reset()
            if self.workflow_status == "COMMITTED":
                self.workflow_status = "STANDBY"
                self.filter_status = "STANDBY"
            return True

    # ------------------------------------------------------------------
    # Properties & Snapshots
    # ------------------------------------------------------------------

    @property
    def raw_buffer_str(self) -> str:
        with self.lock:
            return "".join(t["char"] for t in self.buffer_tokens)

    @property
    def raw_completed_words(self) -> List[str]:
        with self.lock:
            return [w["raw_word"] for w in self.completed_words]

    @property
    def raw_completed_text(self) -> str:
        with self.lock:
            base = " ".join(w["raw_word"] for w in self.completed_words)
            if self.trailing_space and base:
                return base + " "
            return base

    @property
    def confirmed_corrected_text(self) -> str:
        with self.lock:
            words = [w["confirmed_correction"] or w["raw_word"] for w in self.completed_words]
            base = " ".join(words)
            if self.trailing_space and base:
                return base + " "
            return base

    @property
    def can_undo(self) -> bool:
        with self.lock:
            return len(self._undo_stack) > 0

    def get_active_suggestions(self) -> Dict[str, Any]:
        """Return optional suggestions for the last completed word (or active buffer if not empty)."""
        with self.lock:
            if self.completed_words and self.completed_words[-1]["confirmed_correction"] is None and not self.buffer_tokens:
                target = self.completed_words[-1]["raw_word"]
                target_kind = "completed_word"
            elif self.buffer_tokens:
                target = self.raw_buffer_str
                target_kind = "active_buffer"
            else:
                target = ""
                target_kind = "none"
            res = suggest_word_corrections(target, lexicon=self.lexicon)
            res["target_kind"] = target_kind
            return res

    def get_snapshot(self) -> Dict[str, Any]:
        with self.lock:
            raw_buf = self.raw_buffer_str
            raw_words = [w["raw_word"] for w in self.completed_words]
            raw_completed = self.raw_completed_text
            raw_full = " ".join(raw_words + ([raw_buf] if raw_buf else []))
            corrected_full = " ".join(
                [w["confirmed_correction"] or w["raw_word"] for w in self.completed_words]
                + ([raw_buf] if raw_buf else [])
            )
            return {
                "workflow_status": self.workflow_status,
                "status": self.filter_status,
                "candidate": self.current_candidate,
                "raw_candidate": self.raw_candidate,
                "score": round(self.current_score, 4),
                "is_confident": self.current_is_confident,
                "hand_detected": self.hand_detected,
                "is_armed": self.consensus_filter.is_armed,
                "locked_char": self.consensus_filter.locked_char,
                "top3": list(self.top3),
                "reason": self.reason,
                "buffer_tokens": [t["char"] for t in self.buffer_tokens],
                "buffer_text": raw_buf,
                "completed_words": list(raw_words),
                "completed_word_records": copy.deepcopy(self.completed_words),
                "completed_text": raw_completed,
                "corrected_completed_text": self.confirmed_corrected_text,
                "raw_full_text": raw_full,
                "corrected_full_text": corrected_full,
                "trailing_space": self.trailing_space,
                "can_undo": len(self._undo_stack) > 0,
                "can_commit": (
                    not self.is_paused
                    and self.workflow_status == "STABLE"
                    and bool(self.current_candidate)
                    and self.current_is_confident
                ),
                "history": copy.deepcopy(self.history),
            }


# Type alias helper without importing typing.Mapping at runtime overhead
MappingLike = Dict[str, Any]
