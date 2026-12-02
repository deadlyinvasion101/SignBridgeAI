"""Unit and integration test suite for Gloss-to-English Translation Engine (P3).

Verifies:
1. Single gloss and greeting translations.
2. Copula, adjective, profession, and locative preposition expansion.
3. Support for RecognizedToken objects and TokenSequence containers.
4. Exact preservation of fingerspelled words and proper nouns.
5. Numeral quantification and pluralization (e.g. 'I have 2 sisters.').
6. Temporal pause-based sentence segmentation.
7. Rejection of uncertain / low-confidence tokens without hallucinating.
8. 100% offline rule operation without requiring an API key or internet.
"""

import sys
from pathlib import Path
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from SignBridgeAI.src.translation.translator import (
    GlossToEnglishTranslator,
    EnglishTranslationEngine,
    TranslationResult,
)
from SignBridgeAI.src.inference.continuous import (
    RecognizedToken,
    TokenSequence,
)


def test_single_gloss_translation():
    translator = GlossToEnglishTranslator(groq_api_key=None)

    assert translator.translate(["HELLO"]) == "Hello!"
    assert translator.translate(["THANK-YOU"]) == "Thank you!"
    assert translator.translate(["HOW-ARE-YOU"]) == "How are you?"
    assert translator.translate(["GOOD-MORNING"]) == "Good morning!"
    assert translator.translate(["ALRIGHT"]) == "Alright."


def test_copula_and_adjective_expansion():
    translator = GlossToEnglishTranslator(groq_api_key=None)

    assert translator.translate(["GOOD-MORNING", "WE", "ALRIGHT"]) == "Good morning, We are alright."
    assert translator.translate(["HE", "HAPPY"]) == "He is happy."
    assert translator.translate(["SHE", "COLD"]) == "She is cold."
    assert translator.translate(["MOTHER", "HAPPY"]) == "Mother is happy."
    assert translator.translate(["I", "HAPPY"]) == "I am happy."
    assert translator.translate(["YOU", "GOOD"]) == "You are good."


def test_profession_and_place_expansion():
    translator = GlossToEnglishTranslator(groq_api_key=None)

    assert translator.translate(["FATHER", "DOCTOR"]) == "Father is a doctor."
    assert translator.translate(["I", "TEACHER", "SCHOOL"]) == "I am a teacher at school."
    assert translator.translate(["HE", "DOCTOR", "HOSPITAL"]) == "He is a doctor at the hospital."
    assert translator.translate(["FATHER", "HOUSE"]) == "Father is at home."
    assert translator.translate(["WE", "SCHOOL"]) == "We are at school."


def test_empty_or_whitespace_input():
    translator = GlossToEnglishTranslator(groq_api_key=None)

    assert translator.translate([]) == ""
    assert translator.translate("") == ""
    assert translator.translate("   ") == ""
    assert translator.translate(None) == ""


def test_recognized_token_support():
    """Translator cleanly accepts RecognizedToken objects."""
    translator = GlossToEnglishTranslator(groq_api_key=None)

    tok1 = RecognizedToken(label="HELLO", confidence=0.95, start_time=0.0, end_time=0.5, source="word_sign")
    tok2 = RecognizedToken(label="WE", confidence=0.90, start_time=0.6, end_time=1.0, source="word_sign")
    tok3 = RecognizedToken(label="ALRIGHT", confidence=0.92, start_time=1.1, end_time=1.5, source="word_sign")

    translated = translator.translate([tok1, tok2, tok3])
    assert translated == "Hello, We are alright."


def test_fingerspelled_words_preservation():
    """Fingerspelled words and proper nouns are preserved exactly."""
    translator = GlossToEnglishTranslator(groq_api_key=None)

    tok_greet = RecognizedToken(label="HELLO", confidence=0.95, start_time=0.0, end_time=0.5, source="word_sign")
    tok_i = RecognizedToken(label="I", confidence=0.92, start_time=0.6, end_time=1.0, source="word_sign")
    tok_name = RecognizedToken(
        label="SHIVAM",
        confidence=0.96,
        start_time=1.1,
        end_time=2.0,
        source="fingerspelled_word",
    )

    sentence = translator.translate([tok_greet, tok_i, tok_name])
    assert sentence == "Hello, I am Shivam."

    # Direct identity with fingerspelled word
    tok_he = RecognizedToken(label="HE", confidence=0.90, start_time=0.0, end_time=0.5, source="word_sign")
    tok_john = RecognizedToken(label="JOHN", confidence=0.95, start_time=0.6, end_time=1.5, source="fingerspelled_word")
    assert translator.translate([tok_he, tok_john]) == "He is John."

    # Fingerspelled noun + state
    tok_book = RecognizedToken(label="BOOK", confidence=0.94, start_time=0.0, end_time=0.8, source="fingerspelled_word")
    tok_good = RecognizedToken(label="GOOD", confidence=0.90, start_time=0.9, end_time=1.4, source="word_sign")
    assert translator.translate([tok_book, tok_good]) == "The book is good."


def test_numeral_and_noun_quantification():
    """Numerals with following nouns are properly quantified and pluralized."""
    translator = GlossToEnglishTranslator(groq_api_key=None)

    # 2 SISTER -> "2 sisters."
    tok_num = RecognizedToken(label="2", confidence=0.92, start_time=0.0, end_time=0.5, source="numeral")
    tok_noun = RecognizedToken(label="SISTER", confidence=0.88, start_time=0.6, end_time=1.0, source="word_sign")
    assert translator.translate([tok_num, tok_noun]) == "2 sisters."

    # I + 2 + SISTER -> "I have 2 sisters."
    tok_i = RecognizedToken(label="I", confidence=0.95, start_time=0.0, end_time=0.4, source="word_sign")
    tok_num2 = RecognizedToken(label="2", confidence=0.92, start_time=0.5, end_time=0.9, source="numeral")
    tok_bro = RecognizedToken(label="BROTHER", confidence=0.90, start_time=1.0, end_time=1.5, source="word_sign")
    assert translator.translate([tok_i, tok_num2, tok_bro]) == "I have 2 brothers."

    # SHE + 1 + SISTER -> "She has 1 sister."
    tok_she = RecognizedToken(label="SHE", confidence=0.90, start_time=0.0, end_time=0.4, source="word_sign")
    tok_one = RecognizedToken(label="1", confidence=0.95, start_time=0.5, end_time=0.9, source="numeral")
    tok_sis = RecognizedToken(label="SISTER", confidence=0.92, start_time=1.0, end_time=1.4, source="word_sign")
    assert translator.translate([tok_she, tok_one, tok_sis]) == "She has 1 sister."


def test_sentence_pause_segmentation():
    """Temporal gaps between tokens split into multiple sentences."""
    translator = GlossToEnglishTranslator(groq_api_key=None, sentence_pause_sec=1.5)

    # Sentence 1: HELLO (0.0s - 0.5s)
    tok1 = RecognizedToken(label="HELLO", confidence=0.95, start_time=0.0, end_time=0.5, source="word_sign")
    # Pause of 2.0s (from 0.5s to 2.5s >= 1.5s pause)
    # Sentence 2: HOW-ARE-YOU (2.5s - 3.2s)
    tok2 = RecognizedToken(label="HOW-ARE-YOU", confidence=0.90, start_time=2.5, end_time=3.2, source="word_sign")

    res = translator.translate_detailed([tok1, tok2])
    assert len(res.sentences) == 2
    assert res.sentences[0] == "Hello!"
    assert res.sentences[1] == "How are you?"
    assert res.text == "Hello! How are you?"


def test_uncertain_low_confidence_token_rejection():
    """Tokens with low confidence or status LOW_CONFIDENCE are dropped to prevent hallucination."""
    translator = GlossToEnglishTranslator(groq_api_key=None, min_token_confidence=0.50)

    tok1 = RecognizedToken(label="I", confidence=0.90, start_time=0.0, end_time=0.5, source="word_sign")
    tok_bad = RecognizedToken(
        label="HOSPITAL",
        confidence=0.25,  # Below threshold
        start_time=0.6,
        end_time=1.0,
        source="word_sign",
        status="LOW_CONFIDENCE",
    )
    tok2 = RecognizedToken(label="HAPPY", confidence=0.92, start_time=1.1, end_time=1.5, source="word_sign")

    # tok_bad is rejected, leaving "I HAPPY" -> "I am happy."
    translated = translator.translate([tok1, tok_bad, tok2])
    assert translated == "I am happy."


def test_token_sequence_container():
    """TokenSequence container is directly translatable."""
    translator = GlossToEnglishTranslator(groq_api_key=None)

    seq = TokenSequence()
    seq.append(RecognizedToken(label="GOOD-MORNING", confidence=0.95, start_time=0.0, end_time=0.6, source="word_sign"))
    seq.append(RecognizedToken(label="WE", confidence=0.90, start_time=0.7, end_time=1.1, source="word_sign"))
    seq.append(RecognizedToken(label="ALRIGHT", confidence=0.89, start_time=1.2, end_time=1.6, source="word_sign"))

    assert translator.translate(seq) == "Good morning, We are alright."


def test_detailed_translation_result():
    """Detailed result returns sentences, token count, and confidence metadata."""
    engine = EnglishTranslationEngine(groq_api_key=None)

    tokens = [
        RecognizedToken(label="FATHER", confidence=0.88, start_time=0.0, end_time=0.5, source="word_sign"),
        RecognizedToken(label="DOCTOR", confidence=0.92, start_time=0.6, end_time=1.1, source="word_sign"),
    ]

    res = engine.translate_detailed(tokens)
    assert isinstance(res, TranslationResult)
    assert res.text == "Father is a doctor."
    assert res.sentences == ["Father is a doctor."]
    assert res.token_count == 2
    assert res.used_llm is False
    assert np.isclose(res.confidence, (0.88 + 0.92) / 2, atol=1e-3)
