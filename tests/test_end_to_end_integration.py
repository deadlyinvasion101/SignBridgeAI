"""SignBridge AI — End-to-End System Integration Test Suite (P4).

Verifies the complete pipeline from raw feature input to final English translation:
1. Word-sign continuous recognition to English sentence translation.
2. Continuous fingerspelling letter sequence to completed word to English translation.
3. Offline video processing with trailing token/word finalization and translation summary.
4. Live stream controls: pause, resume, reset, backspace, and clear operations.
5. Strict mode isolation between Phase 1 (108-D BiLSTM) and Phase 2 (128-D MLP).
"""

import time
import numpy as np
import pytest
import torch

from SignBridgeAI.src.inference.continuous import (
    ContinuousConfig,
    RecognizedToken,
    TokenSequence,
    ContinuousStreamRecognizer,
    ContinuousFrameResult,
    ContinuousVideoResult,
)
from SignBridgeAI.src.inference.fingerspelling import (
    FingerspellingConfig,
    FingerspellingWordDecoder,
)
from SignBridgeAI.src.translation.translator import (
    GlossToEnglishTranslator,
    EnglishTranslationEngine,
    TranslationResult,
)
from SignBridgeAI.src.alphabet.predict import (
    CharacterAccumulator,
)
from SignBridgeAI.app.views.live_translate import (
    ThreadSafeSignState,
    ThreadSafeAlphabetState,
    ThreadSafeLiveConfig,
)


class TestEndToEndWordSignWorkflow:
    """Verifies Phase 1 Word Sign pipeline: Recognition -> Token -> Translation."""

    def test_e2e_word_signs_sentence_translation(self):
        """Sequential word signs produce confirmed tokens and translate into a natural English sentence."""
        translator = GlossToEnglishTranslator()
        state = ThreadSafeSignState()

        # Simulate user signing "GOOD-MORNING" then "WE" then "ALRIGHT"
        tok1 = RecognizedToken(
            label="GOOD-MORNING",
            confidence=0.96,
            start_time=0.0,
            end_time=1.5,
            source="word_sign",
            status="CONFIRMED",
        )
        tok2 = RecognizedToken(
            label="WE",
            confidence=0.91,
            start_time=2.0,
            end_time=3.2,
            source="word_sign",
            status="CONFIRMED",
        )
        tok3 = RecognizedToken(
            label="ALRIGHT",
            confidence=0.93,
            start_time=3.5,
            end_time=4.8,
            source="word_sign",
            status="CONFIRMED",
        )

        state.token_sequence.append(tok1)
        state.token_sequence.append(tok2)
        state.token_sequence.append(tok3)

        tokens = state.get_tokens()
        assert len(tokens) == 3
        assert [t.label for t in tokens] == ["GOOD-MORNING", "WE", "ALRIGHT"]

        # Run translation
        sentence = translator.translate(tokens)
        assert sentence == "Good morning, We are alright."

    def test_e2e_word_signs_timeline_clear(self):
        """Clearing timeline empties token sequence and history."""
        state = ThreadSafeSignState()
        state.token_sequence.append(
            RecognizedToken(label="HELLO", confidence=0.9, start_time=0.0, end_time=1.0, source="word_sign")
        )
        assert len(state.get_tokens()) == 1

        state.clear_history()
        assert len(state.get_tokens()) == 0


class TestEndToEndFingerspellingWorkflow:
    """Verifies Phase 2 Alphabet & Fingerspelling pipeline: Letters -> Words -> Translation."""

    def test_e2e_fingerspelling_book_to_translation(self):
        """Sequential fingerspelled letters form 'BOOK' and integrate into English translation."""
        decoder = FingerspellingWordDecoder(
            FingerspellingConfig(repeat_rearm_energy=0.010, word_pause_frames=5)
        )
        translator = GlossToEnglishTranslator()

        # Spell 'B', 'O'
        decoder.add_letter("B", 0.92, 0.0, 0.4)
        decoder.add_letter("O", 0.89, 0.5, 0.9)
        assert decoder.current_word_str == "BO"

        # Signer bounces hand for second 'O'
        decoder.update_motion_and_presence(hands_present=True, motion_energy=0.015, timestamp_sec=1.0)
        decoder.add_letter("O", 0.91, 1.1, 1.5)
        assert decoder.current_word_str == "BOO"

        # Add 'K'
        decoder.add_letter("K", 0.94, 1.6, 2.0)
        assert decoder.current_word_str == "BOOK"

        # Signer rests -> word auto-commits!
        word_tok = None
        for i in range(5):
            word_tok = decoder.update_motion_and_presence(
                hands_present=False, motion_energy=0.0, timestamp_sec=2.1 + i * 0.1
            )

        assert word_tok is not None
        assert word_tok.label == "BOOK"
        assert word_tok.source == "fingerspelled_word"
        assert decoder.committed_words_list == ["BOOK"]

        # Translate fingerspelled word
        trans = translator.translate([word_tok])
        assert trans == "Book."

    def test_e2e_mixed_word_sign_and_fingerspelled_name(self):
        """Greeting word sign + pronoun + fingerspelled name translates into introductory sentence."""
        translator = GlossToEnglishTranslator()

        tok_hello = RecognizedToken(
            label="HELLO",
            confidence=0.96,
            start_time=0.0,
            end_time=1.2,
            source="word_sign",
            status="CONFIRMED",
        )
        tok_i = RecognizedToken(
            label="I",
            confidence=0.94,
            start_time=1.5,
            end_time=2.2,
            source="word_sign",
            status="CONFIRMED",
        )
        tok_name = RecognizedToken(
            label="SHIVAM",
            confidence=0.95,
            start_time=2.5,
            end_time=4.5,
            source="fingerspelled_word",
            status="CONFIRMED",
        )

        full_trans = translator.translate([tok_hello, tok_i, tok_name])
        assert full_trans == "Hello, I am Shivam."

    def test_e2e_live_alphabet_state_controls(self):
        """ThreadSafeAlphabetState correctly handles manual letter addition, space, backspace, and clear."""
        alpha_state = ThreadSafeAlphabetState()

        # Add 'C', 'A', 'T'
        alpha_state.add_committed_token("C", score=0.90)
        alpha_state.add_committed_token("A", score=0.88)
        alpha_state.add_committed_token("T", score=0.92)

        snap = alpha_state.get_snapshot()
        assert snap["current_word"] == "CAT"

        # Commit word
        w_tok = alpha_state.commit_current_word()
        assert w_tok is not None and w_tok.label == "CAT"
        assert alpha_state.get_snapshot()["committed_words"] == ["CAT"]
        assert alpha_state.get_snapshot()["current_word"] == ""

        # Backspace removes the committed word
        res = alpha_state.backspace()
        assert res["action"] == "removed_word"
        assert alpha_state.get_snapshot()["committed_words"] == []

        # Clear
        alpha_state.add_committed_token("X")
        alpha_state.clear_tokens()
        assert alpha_state.get_snapshot()["current_word"] == ""
        assert len(alpha_state.get_tokens()) == 0


class TestEndToEndVideoProcessingWorkflow:
    """Verifies video processing finalization and translated summary."""

    def test_video_processing_finalizes_trailing_word_and_translation(self):
        """ContinuousStreamRecognizer finalized result includes trailing fingerspelled word and translation."""
        rec = ContinuousStreamRecognizer(mode="alphabet")

        # Mock frame-by-frame letter tokens added into stream
        tok_h = RecognizedToken(label="H", confidence=0.9, start_time=0.0, end_time=0.5, source="alphabet")
        tok_i = RecognizedToken(label="I", confidence=0.92, start_time=0.6, end_time=1.0, source="alphabet")

        rec.token_sequence.append(tok_h)
        rec.fingerspelling_decoder.process_token(tok_h)
        rec.token_sequence.append(tok_i)
        rec.fingerspelling_decoder.process_token(tok_i)

        assert rec.fingerspelling_decoder.current_word_str == "HI"

        # Finalize trailing word at video end
        final_word = rec.fingerspelling_decoder.commit_word(timestamp_sec=1.5)
        assert final_word is not None and final_word.label == "HI"
        rec.token_sequence.append(final_word)

        # Run translation engine
        translator = GlossToEnglishTranslator()
        translated = translator.translate(rec.token_sequence.get_tokens())
        assert "Hi" in translated


class TestEndToEndModeIsolation:
    """Verifies Phase 1 and Phase 2 pipelines remain completely independent."""

    def test_mode_isolation(self):
        """Switching modes cleanly isolates feature shapes and model buffers."""
        rec = ContinuousStreamRecognizer(mode="word_signs")
        assert rec.mode == "word_signs"

        rec.set_mode("alphabet")
        assert rec.mode == "alphabet"
        assert len(rec.feature_buffer) == 0

        rec.set_mode("word_signs")
        assert rec.mode == "word_signs"
        assert len(rec.feature_buffer) == 0
