"""Unit and integration test suite for SignBridge AI Fingerspelling Word Decoder (P2).

Verifies:
1. Sequential letter accumulation into words.
2. Handling repeated letters (e.g. HELLO, BOOK) via neutral pause or motion pulse re-arming.
3. Automatic word boundary detection on neutral/rest pause.
4. Rejection of low-confidence or invalid letters.
5. Backspace, deletion, and buffer clearance.
6. Integration with CharacterAccumulator and ContinuousStreamRecognizer.
7. Strict independence of Phase 1 word-sign recognition.
"""

import time
import numpy as np
import pytest
import torch

from SignBridgeAI.src.inference.fingerspelling import (
    FingerspellingConfig,
    LetterEvent,
    FingerspellingWordDecoder,
)
from SignBridgeAI.src.inference.continuous import (
    ContinuousConfig,
    RecognizedToken,
    TokenSequence,
    ContinuousStreamRecognizer,
)
from SignBridgeAI.src.alphabet.predict import (
    AlphabetPredictor,
    CharacterAccumulator,
    PredictionResult,
)


class TestFingerspellingWordDecoder:
    """Core unit tests for FingerspellingWordDecoder logic."""

    def test_letter_accumulation_into_word(self):
        """Sequential letters accumulate into an active word."""
        decoder = FingerspellingWordDecoder()

        evt1 = decoder.add_letter("H", confidence=0.85, start_time=0.0, end_time=0.5)
        evt2 = decoder.add_letter("E", confidence=0.90, start_time=0.6, end_time=1.0)
        evt3 = decoder.add_letter("L", confidence=0.88, start_time=1.1, end_time=1.5)
        evt4 = decoder.add_letter("P", confidence=0.92, start_time=1.6, end_time=2.0)

        assert evt1 is not None and evt1.letter == "H"
        assert evt2 is not None and evt2.letter == "E"
        assert evt3 is not None and evt3.letter == "L"
        assert evt4 is not None and evt4.letter == "P"

        assert decoder.current_word_str == "HELP"
        assert len(decoder.current_letters) == 4
        assert decoder.committed_words_list == []
        assert decoder.full_text == "HELP"

    def test_duplicate_letter_handling_hello(self):
        """Repeated letters ('L' in HELLO) are sustained-pose suppressed, then accepted after neutral dip."""
        decoder = FingerspellingWordDecoder(
            FingerspellingConfig(repeat_rearm_neutral_frames=2)
        )

        # 'H', 'E', 'L'
        decoder.add_letter("H", 0.9, 0.0, 0.5)
        decoder.add_letter("E", 0.9, 0.6, 1.0)
        decoder.add_letter("L", 0.9, 1.1, 1.5)
        assert decoder.current_word_str == "HEL"

        # Immediate repeat of 'L' without motion/rest is suppressed
        dup_attempt = decoder.add_letter("L", 0.9, 1.6, 1.8)
        assert dup_attempt is None, "Immediate repeat should be rejected as a sustained pose."
        assert decoder.current_word_str == "HEL"

        # Neutral dip (2 frames of rest)
        decoder.update_motion_and_presence(hands_present=False, motion_energy=0.0, timestamp_sec=1.9)
        decoder.update_motion_and_presence(hands_present=False, motion_energy=0.0, timestamp_sec=2.0)

        # Now second 'L' must be accepted
        evt_l2 = decoder.add_letter("L", 0.91, 2.1, 2.5)
        assert evt_l2 is not None and evt_l2.letter == "L"
        assert decoder.current_word_str == "HELL"

        # Add 'O'
        decoder.add_letter("O", 0.95, 2.6, 3.0)
        assert decoder.current_word_str == "HELLO"

    def test_duplicate_letter_handling_book_via_motion_bounce(self):
        """Repeated letters ('O' in BOOK) re-arm via motion bounce/pulse in active signing space."""
        decoder = FingerspellingWordDecoder(
            FingerspellingConfig(repeat_rearm_energy=0.010)
        )

        decoder.add_letter("B", 0.88, 0.0, 0.5)
        decoder.add_letter("O", 0.89, 0.6, 1.0)
        assert decoder.current_word_str == "BO"

        # Immediate repeat suppressed
        assert decoder.add_letter("O", 0.89, 1.1, 1.3) is None

        # Signer bounces/pulses hand laterally (motion energy pulse)
        decoder.update_motion_and_presence(hands_present=True, motion_energy=0.015, timestamp_sec=1.4)

        # Second 'O' accepted
        evt_o2 = decoder.add_letter("O", 0.92, 1.5, 1.9)
        assert evt_o2 is not None and evt_o2.letter == "O"
        assert decoder.current_word_str == "BOO"

        # Finish with 'K'
        decoder.add_letter("K", 0.90, 2.0, 2.4)
        assert decoder.current_word_str == "BOOK"

    def test_pause_segmentation_commits_word(self):
        """Sustained pause (word_pause_frames) automatically commits the completed word."""
        decoder = FingerspellingWordDecoder(
            FingerspellingConfig(word_pause_frames=5, word_pause_sec=0.5)
        )

        decoder.add_letter("C", 0.85, 0.0, 0.3)
        decoder.add_letter("A", 0.90, 0.4, 0.7)
        decoder.add_letter("T", 0.88, 0.8, 1.1)
        assert decoder.current_word_str == "CAT"

        # 4 frames of rest - not yet finalized
        for i in range(4):
            word_tok = decoder.update_motion_and_presence(
                hands_present=False, motion_energy=0.0, timestamp_sec=1.2 + i * 0.1
            )
            assert word_tok is None

        # 5th frame of rest - triggers word completion!
        word_tok = decoder.update_motion_and_presence(
            hands_present=False, motion_energy=0.0, timestamp_sec=1.7
        )
        assert word_tok is not None
        assert word_tok.label == "CAT"
        assert word_tok.source == "fingerspelled_word"
        assert word_tok.status == "CONFIRMED"
        assert word_tok.start_time == 0.0
        assert word_tok.end_time == 1.7
        assert np.isclose(word_tok.confidence, (0.85 + 0.90 + 0.88) / 3, atol=1e-3)

        # Active letters should be cleared, committed words updated
        assert decoder.current_word_str == ""
        assert decoder.committed_words_list == ["CAT"]
        assert decoder.full_text == "CAT"

    def test_low_confidence_letter_rejection(self):
        """Letters below min_confidence threshold are rejected without corrupting sequence."""
        decoder = FingerspellingWordDecoder(FingerspellingConfig(min_confidence=0.60))

        accepted = decoder.add_letter("A", confidence=0.75, start_time=0.0, end_time=0.5)
        assert accepted is not None

        rejected = decoder.add_letter("B", confidence=0.45, start_time=0.6, end_time=1.0)
        assert rejected is None

        assert decoder.current_word_str == "A"

    def test_backspace_and_correction(self):
        """Backspace removes last letter, or last committed word if active word is empty."""
        decoder = FingerspellingWordDecoder()

        decoder.add_letter("H", 0.9, 0.0, 0.5)
        decoder.add_letter("E", 0.9, 0.6, 1.0)
        decoder.add_letter("X", 0.9, 1.1, 1.5)  # Typo
        assert decoder.current_word_str == "HEX"

        # Backspace removes 'X'
        res = decoder.backspace()
        assert res["action"] == "removed_letter"
        assert res["removed"] == "X"
        assert decoder.current_word_str == "HE"

        # Add correct letter 'L' and commit
        decoder.add_letter("L", 0.9, 1.6, 2.0)
        word1 = decoder.commit_word(timestamp_sec=2.1)
        assert word1 is not None and word1.label == "HEL"
        assert decoder.committed_words_list == ["HEL"]

        # Backspace now removes the committed word
        res2 = decoder.backspace()
        assert res2["action"] == "removed_word"
        assert res2["removed"] == "HEL"
        assert decoder.committed_words_list == []
        assert decoder.full_text == ""

    def test_clear_operations(self):
        """Clear current word vs clear all."""
        decoder = FingerspellingWordDecoder()
        decoder.add_letter("A", 0.9, 0.0, 0.5)
        decoder.commit_word(0.6)
        decoder.add_letter("B", 0.9, 0.7, 1.0)

        assert decoder.current_word_str == "B"
        assert decoder.committed_words_list == ["A"]

        # Clear current word only
        decoder.clear_current_word()
        assert decoder.current_word_str == ""
        assert decoder.committed_words_list == ["A"]

        # Clear all
        decoder.clear_all()
        assert decoder.current_word_str == ""
        assert decoder.committed_words_list == []
        assert decoder.full_text == ""


class TestFingerspellingIntegration:
    """Integration tests with CharacterAccumulator and ContinuousStreamRecognizer."""

    def test_character_accumulator_with_word_decoder(self):
        """CharacterAccumulator updates its internal word_decoder and detects word boundaries."""
        accumulator = CharacterAccumulator(predictor=object())

        accumulator.add_character("B", score=0.90)
        accumulator.add_character("O", score=0.88)
        accumulator.add_character("O", score=0.89)
        accumulator.add_character("K", score=0.91)

        assert accumulator.word_decoder.current_word_str == "BOOK"

        # Add space triggers word commit in word_decoder
        accumulator.add_space()
        assert accumulator.word_decoder.committed_words_list == ["BOOK"]
        assert accumulator.word_decoder.current_word_str == ""

    def test_continuous_stream_recognizer_alphabet_mode(self):
        """ContinuousStreamRecognizer in alphabet mode accumulates letters and emits fingerspelled words."""
        recognizer = ContinuousStreamRecognizer(mode="alphabet")

        # Mock an emitted letter token
        tok_c = RecognizedToken(
            label="C",
            confidence=0.90,
            start_time=0.0,
            end_time=0.5,
            source="alphabet",
            status="CONFIRMED",
        )
        tok_a = RecognizedToken(
            label="A",
            confidence=0.88,
            start_time=0.6,
            end_time=1.0,
            source="alphabet",
            status="CONFIRMED",
        )
        tok_r = RecognizedToken(
            label="R",
            confidence=0.92,
            start_time=1.1,
            end_time=1.5,
            source="alphabet",
            status="CONFIRMED",
        )

        recognizer.token_sequence.append(tok_c)
        recognizer.fingerspelling_decoder.process_token(tok_c)
        recognizer.token_sequence.append(tok_a)
        recognizer.fingerspelling_decoder.process_token(tok_a)
        recognizer.token_sequence.append(tok_r)
        recognizer.fingerspelling_decoder.process_token(tok_r)

        assert recognizer.fingerspelling_decoder.current_word_str == "CAR"

        # Trigger word boundary commit via pause
        word_tok = recognizer.fingerspelling_decoder.commit_word(timestamp_sec=2.0)
        assert word_tok is not None
        assert word_tok.label == "CAR"
        assert word_tok.source == "fingerspelled_word"

    def test_word_signs_mode_independence(self):
        """Word signs mode (Phase 1) remains completely isolated and does not mutate fingerspelling state."""
        recognizer = ContinuousStreamRecognizer(mode="word_signs")

        tok_ws = RecognizedToken(
            label="HELLO",
            confidence=0.95,
            start_time=0.0,
            end_time=1.5,
            source="word_sign",
            status="CONFIRMED",
        )
        recognizer.token_sequence.append(tok_ws)

        # Fingerspelling decoder should not ingest word_sign tokens
        recognizer.fingerspelling_decoder.process_token(tok_ws)
        assert recognizer.fingerspelling_decoder.current_word_str == ""
        assert recognizer.fingerspelling_decoder.committed_words_list == []
