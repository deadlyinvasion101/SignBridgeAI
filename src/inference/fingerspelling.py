"""SignBridge AI — Fingerspelling Word Decoder Subsystem.

Implements the P2 modular fingerspelling decoding capability:
1. Continuous Letter Accumulation: Aggregates stable alphanumeric predictions into words.
2. Repeated Letter Handling: Distinguishes sustained poses from legitimate repeated letters
   (e.g., 'BOOK', 'HELLO') using temporal separation, neutral rests, or motion energy bounces.
3. Pause/Neutral Word Segmentation: Detects natural pauses between words to automatically
   commit completed words as standardized RecognizedTokens.
4. Correction and Editing: Supports backspacing individual letters or committed words,
   manual word committing, and clearing buffers.
5. Strictly decoupled from Phase 1 word-sign recognition. Hands & upper body only; zero facial tracking.
"""

from dataclasses import dataclass, field
import threading
import time
from typing import Any, Dict, List, Optional, Tuple, Union

from SignBridgeAI.src.inference.continuous import RecognizedToken, TokenSequence


@dataclass
class FingerspellingConfig:
    """Configuration for fingerspelling sequence decoding and word segmentation."""
    min_confidence: float = 0.50          # Minimum Top-1 confidence for letter acceptance
    min_margin: float = 0.05              # Top-1 vs Top-2 probability margin
    word_pause_frames: int = 10           # Neutral/rest frames to declare word completion
    word_pause_sec: float = 0.85          # Wall-clock seconds of rest to finalize word
    repeat_rearm_neutral_frames: int = 2  # Rest frames required to re-arm duplicate letters
    repeat_rearm_energy: float = 0.010    # Motion velocity pulse required to re-arm duplicate letters
    min_word_length: int = 1              # Minimum letters to form a valid word
    max_word_length: int = 30             # Maximum letters before forced word commit
    auto_capitalize: bool = True          # Ensure consistent casing in output


@dataclass
class LetterEvent:
    """Individual recognized letter within an active fingerspelled word."""
    letter: str
    confidence: float
    start_time: float
    end_time: float
    source: str = "alphabet"
    top3: List[Tuple[str, float]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "letter": self.letter,
            "confidence": round(float(self.confidence), 4),
            "start_time": round(float(self.start_time), 3),
            "end_time": round(float(self.end_time), 3),
            "source": self.source,
            "top3": [(lbl, round(float(sc), 4)) for lbl, sc in self.top3],
        }


class FingerspellingWordDecoder:
    """Accumulates continuous alphabet tokens into words and sentences.

    Maintains separation between the active forming word (letter sequence)
    and finalized words (emitted as RecognizedTokens).
    """

    def __init__(self, config: Optional[FingerspellingConfig] = None):
        self.cfg = config or FingerspellingConfig()
        self.lock = threading.RLock()

        # Active letter sequence for the word currently being spelled
        self.current_letters: List[LetterEvent] = []

        # Chronological list of completed word tokens
        self.committed_words: List[RecognizedToken] = []

        # Duplicate suppression and re-arming state
        self.last_committed_letter: Optional[str] = None
        self.is_armed_for_repeat: bool = True
        self.neutral_frames: int = 0
        self.last_letter_time: float = 0.0
        self.last_motion_energy: float = 0.0

    # -----------------------------------------------------------------------
    # Letter Accumulation & Duplicate Gating
    # -----------------------------------------------------------------------

    def add_letter(
        self,
        letter: str,
        confidence: float,
        start_time: float,
        end_time: float,
        top3: Optional[List[Tuple[str, float]]] = None,
        source: str = "alphabet",
    ) -> Optional[LetterEvent]:
        """Add a candidate letter to the currently forming word with duplicate gating.

        Returns:
            LetterEvent if the letter was accepted and appended; None if rejected.
        """
        with self.lock:
            cleaned = str(letter).strip()
            if not cleaned:
                return None

            if self.cfg.auto_capitalize:
                cleaned = cleaned.upper()

            conf = float(confidence)
            if conf < self.cfg.min_confidence:
                return None

            # Sustained pose duplicate check:
            # If the candidate is the exact same as the last committed letter,
            # require an explicit re-arm (motion bounce or neutral pause).
            if cleaned == self.last_committed_letter and not self.is_armed_for_repeat:
                return None

            evt = LetterEvent(
                letter=cleaned,
                confidence=conf,
                start_time=float(start_time),
                end_time=float(end_time),
                source=source,
                top3=list(top3 or []),
            )

            self.current_letters.append(evt)
            self.last_committed_letter = cleaned
            self.is_armed_for_repeat = False  # Disarm until motion or neutral occurs
            self.neutral_frames = 0
            self.last_letter_time = float(end_time)

            # Auto-commit if word length exceeds maximum safeguard
            if len(self.current_letters) >= self.cfg.max_word_length:
                self._commit_word_locked(timestamp_sec=end_time)

            return evt

    def update_motion_and_presence(
        self,
        hands_present: bool,
        motion_energy: float,
        timestamp_sec: float,
    ) -> Optional[RecognizedToken]:
        """Update motion telemetry to handle duplicate letter re-arming and word pauses.

        Returns:
            RecognizedToken if a word completed on this frame; None otherwise.
        """
        with self.lock:
            energy = float(motion_energy)
            t_sec = float(timestamp_sec)
            self.last_motion_energy = energy

            # Case A: Neutral / rest pose or no hands present
            if not hands_present or energy < 0.006:
                self.neutral_frames += 1

                # Sub-case A1: Re-arm duplicate letters after brief neutral pause
                if self.neutral_frames >= self.cfg.repeat_rearm_neutral_frames:
                    self.is_armed_for_repeat = True

                # Sub-case A2: Word boundary detection on sustained pause
                pause_time_elapsed = (
                    (t_sec - self.last_letter_time >= self.cfg.word_pause_sec)
                    if self.last_letter_time > 0
                    else False
                )
                if (
                    (self.neutral_frames >= self.cfg.word_pause_frames or pause_time_elapsed)
                    and len(self.current_letters) >= self.cfg.min_word_length
                ):
                    return self._commit_word_locked(timestamp_sec=t_sec)

            # Case B: Hands present and active
            else:
                self.neutral_frames = 0
                # Motion bounce in ISL fingerspelling:
                # Signer pulses or shifts hand laterally to indicate repeated letter (e.g. LL, OO)
                if energy >= self.cfg.repeat_rearm_energy:
                    self.is_armed_for_repeat = True

            return None

    def process_token(self, token: RecognizedToken) -> Optional[RecognizedToken]:
        """Convenience method to ingest a continuous RecognizedToken.

        If the token represents an alphabet character or numeral, appends it
        to the active word.
        """
        if token.source in ("alphabet", "numeral", "dynamic_letter"):
            self.add_letter(
                letter=token.label,
                confidence=token.confidence,
                start_time=token.start_time,
                end_time=token.end_time,
                top3=token.top3,
                source=token.source,
            )
        return None

    # -----------------------------------------------------------------------
    # Word Commitment & Boundary Logic
    # -----------------------------------------------------------------------

    def commit_word(self, timestamp_sec: Optional[float] = None) -> Optional[RecognizedToken]:
        """Manually or externally commit the currently forming word into a RecognizedToken."""
        with self.lock:
            return self._commit_word_locked(timestamp_sec=timestamp_sec)

    def _commit_word_locked(self, timestamp_sec: Optional[float] = None) -> Optional[RecognizedToken]:
        """Internal helper to finalize the current word buffer into a word token."""
        if not self.current_letters:
            return None

        word_str = "".join([le.letter for le in self.current_letters])
        if self.cfg.auto_capitalize:
            word_str = word_str.upper()

        avg_confidence = float(
            sum(le.confidence for le in self.current_letters) / len(self.current_letters)
        )
        t_start = self.current_letters[0].start_time
        t_end = timestamp_sec if timestamp_sec is not None else self.current_letters[-1].end_time

        word_tok = RecognizedToken(
            label=word_str,
            confidence=avg_confidence,
            start_time=t_start,
            end_time=max(t_start, float(t_end)),
            source="fingerspelled_word",
            status="CONFIRMED",
            metadata={
                "letter_count": len(self.current_letters),
                "letters": [le.letter for le in self.current_letters],
                "confidences": [round(le.confidence, 4) for le in self.current_letters],
            },
        )

        self.committed_words.append(word_tok)
        self.current_letters.clear()
        self.last_committed_letter = None
        self.is_armed_for_repeat = True
        self.neutral_frames = 0

        return word_tok

    # -----------------------------------------------------------------------
    # Editing & Correction Operations
    # -----------------------------------------------------------------------

    def backspace(self) -> Dict[str, Any]:
        """Delete the last letter; if current word is empty, delete the last committed word."""
        with self.lock:
            if self.current_letters:
                removed = self.current_letters.pop()
                self.last_committed_letter = (
                    self.current_letters[-1].letter if self.current_letters else None
                )
                self.is_armed_for_repeat = True
                return {
                    "action": "removed_letter",
                    "removed": removed.letter,
                    "current_word": self.current_word_str,
                    "full_text": self.full_text,
                }
            elif self.committed_words:
                removed_word = self.committed_words.pop()
                return {
                    "action": "removed_word",
                    "removed": removed_word.label,
                    "current_word": "",
                    "full_text": self.full_text,
                }
            return {
                "action": "noop",
                "removed": None,
                "current_word": "",
                "full_text": "",
            }

    def clear_current_word(self) -> None:
        """Clear the uncommitted word in progress without wiping committed words."""
        with self.lock:
            self.current_letters.clear()
            self.last_committed_letter = None
            self.is_armed_for_repeat = True
            self.neutral_frames = 0

    def clear_all(self) -> None:
        """Clear all active letters and committed words."""
        with self.lock:
            self.current_letters.clear()
            self.committed_words.clear()
            self.last_committed_letter = None
            self.is_armed_for_repeat = True
            self.neutral_frames = 0

    # -----------------------------------------------------------------------
    # Accessors & Snapshots
    # -----------------------------------------------------------------------

    @property
    def current_word_str(self) -> str:
        with self.lock:
            return "".join([le.letter for le in self.current_letters])

    @property
    def committed_words_list(self) -> List[str]:
        with self.lock:
            return [w.label for w in self.committed_words]

    @property
    def full_text(self) -> str:
        with self.lock:
            words = [w.label for w in self.committed_words]
            curr = "".join([le.letter for le in self.current_letters])
            if curr:
                words.append(curr)
            return " ".join(words)

    def get_snapshot(self) -> Dict[str, Any]:
        with self.lock:
            curr = "".join([le.letter for le in self.current_letters])
            words = [w.label for w in self.committed_words]
            full = " ".join(words + ([curr] if curr else []))
            return {
                "current_word": curr,
                "current_letters": [le.to_dict() for le in self.current_letters],
                "letter_count": len(self.current_letters),
                "committed_words": words,
                "full_text": full,
                "is_armed_for_repeat": self.is_armed_for_repeat,
                "last_letter": self.last_committed_letter,
                "neutral_frames": self.neutral_frames,
            }
