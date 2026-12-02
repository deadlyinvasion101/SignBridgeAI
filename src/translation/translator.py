"""SignBridge AI — Gloss-to-English Translation Engine (Phase 3).

Translates sequences of recognized Indian Sign Language (ISL) glosses, numerals,
and completed fingerspelled words into fluent, grammatically natural English sentences.

Indian Sign Language (ISL) uses topic-comment / SOV structure and omits copula
verbs (e.g., 'is', 'are', 'am'), articles ('a', 'the'), and prepositions.
This module reconstructs natural English using:
1. Smart Offline Heuristic Grammar Engine (Zero-latency, 100% offline, zero API dependency).
2. Exact Preservation of Fingerspelled Entities (names, proper nouns, arbitrary spelled words).
3. Temporal Sentence Boundary Segmentation (pause-based sentence splitting).
4. Confidence Gating (avoids hallucinating words on uncertain / low-confidence tokens).
5. Optional LLM Translation (Groq / Llama 3) when GROQ_API_KEY is configured in .env.
"""

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import urllib.request
import urllib.error

# Load environment variables from .env if present
_env_path = Path(__file__).resolve().parent.parent.parent / ".env"
if _env_path.exists():
    try:
        from dotenv import load_dotenv
        load_dotenv(_env_path)
    except ImportError:
        pass


@dataclass
class TranslationResult:
    """Standardized translation output container."""
    text: str                                   # Full joined translated English text
    sentences: List[str]                        # Individual translated sentences
    token_count: int                            # Number of valid tokens translated
    used_llm: bool = False                      # True if translated via external LLM
    confidence: float = 1.0                     # Average confidence of input tokens
    details: Dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return self.text


class GlossToEnglishTranslator:
    """Translates ISL glosses, numerals, and fingerspelled words into English sentences."""

    DEFAULT_SENTENCE_PAUSE_SEC: float = 1.8     # Pause duration declaring a sentence break
    DEFAULT_MIN_CONFIDENCE: float = 0.40         # Drop tokens below this threshold

    def __init__(
        self,
        groq_api_key: Optional[str] = None,
        model: str = "llama-3.1-8b-instant",
        sentence_pause_sec: float = DEFAULT_SENTENCE_PAUSE_SEC,
        min_token_confidence: float = DEFAULT_MIN_CONFIDENCE,
    ):
        self.groq_api_key = groq_api_key or os.getenv("GROQ_API_KEY", "").strip()
        self.model = model
        self.sentence_pause_sec = float(sentence_pause_sec)
        self.min_confidence = float(min_token_confidence)

    def translate(self, tokens: Union[List[Any], Any, str]) -> str:
        """Translate a sequence of tokens into a single natural English string.

        Accepts:
            - List of RecognizedToken objects
            - TokenSequence container
            - List of string glosses / words
            - Single space-separated gloss string
        """
        result = self.translate_detailed(tokens)
        return result.text

    def translate_detailed(self, tokens: Union[List[Any], Any, str]) -> TranslationResult:
        """Translate tokens returning a comprehensive TranslationResult container."""
        # 1. Normalize and extract sentence segments based on temporal pauses
        segments = self._extract_segments(tokens)
        if not segments:
            return TranslationResult(text="", sentences=[], token_count=0)

        all_sentences: List[str] = []
        total_tokens = sum(len(seg) for seg in segments)
        conf_sum = 0.0
        used_llm_flag = False

        for seg in segments:
            for item in seg:
                conf_sum += float(item.get("confidence", 1.0))

            sent_text, used_llm = self._translate_segment(seg)
            if sent_text:
                all_sentences.append(sent_text)
                if used_llm:
                    used_llm_flag = True

        avg_conf = (conf_sum / max(1, total_tokens)) if total_tokens > 0 else 1.0
        joined_text = " ".join(all_sentences).strip()

        return TranslationResult(
            text=joined_text,
            sentences=all_sentences,
            token_count=total_tokens,
            used_llm=used_llm_flag,
            confidence=round(avg_conf, 4),
            details={"segment_count": len(segments)},
        )

    # -----------------------------------------------------------------------
    # Token Normalization & Pause Segmentation
    # -----------------------------------------------------------------------

    def _extract_segments(self, raw_input: Any) -> List[List[Dict[str, Any]]]:
        """Convert heterogeneous input into pause-delimited sentence segments."""
        if raw_input is None:
            return []

        # Handle TokenSequence container
        if hasattr(raw_input, "get_tokens"):
            raw_items = raw_input.get_tokens()
        elif isinstance(raw_input, str):
            # Split string by space or punctuation
            raw_str = raw_input.strip()
            if not raw_str:
                return []
            raw_items = [s.strip() for s in re.split(r"\s+", raw_str) if s.strip()]
        elif isinstance(raw_input, (list, tuple)):
            raw_items = list(raw_input)
        else:
            raw_items = [raw_input]

        if not raw_items:
            return []

        # Convert each item into standardized dict
        standardized_tokens: List[Dict[str, Any]] = []
        for item in raw_items:
            if hasattr(item, "label"):  # RecognizedToken
                lbl = str(item.label).strip()
                conf = float(getattr(item, "confidence", 1.0))
                src = str(getattr(item, "source", "word_sign")).lower()
                status = str(getattr(item, "status", "CONFIRMED")).upper()
                s_time = float(getattr(item, "start_time", 0.0))
                e_time = float(getattr(item, "end_time", 0.0))

                # Guard: Avoid inventing words when recognition is uncertain
                if status == "LOW_CONFIDENCE" or conf < self.min_confidence:
                    continue

                if lbl:
                    standardized_tokens.append({
                        "label": lbl,
                        "source": src,
                        "confidence": conf,
                        "start_time": s_time,
                        "end_time": e_time,
                        "is_fingerspelled": (src == "fingerspelled_word"),
                    })
            elif isinstance(item, tuple) and len(item) >= 2 and isinstance(item[1], str):
                # (timestamp, label, conf) from history
                lbl = str(item[1]).strip()
                conf = float(item[2]) if len(item) >= 3 else 1.0
                if lbl:
                    standardized_tokens.append({
                        "label": lbl,
                        "source": "word_sign",
                        "confidence": conf,
                        "start_time": 0.0,
                        "end_time": 0.0,
                        "is_fingerspelled": False,
                    })
            else:
                lbl = str(item).strip()
                if lbl:
                    standardized_tokens.append({
                        "label": lbl,
                        "source": "word_sign",
                        "confidence": 1.0,
                        "start_time": 0.0,
                        "end_time": 0.0,
                        "is_fingerspelled": False,
                    })

        if not standardized_tokens:
            return []

        # Split into segments based on sentence pause
        segments: List[List[Dict[str, Any]]] = []
        current_segment: List[Dict[str, Any]] = []

        for i, tok in enumerate(standardized_tokens):
            if current_segment and tok.get("start_time", 0.0) > 0:
                prev_end = current_segment[-1].get("end_time", 0.0)
                curr_start = tok.get("start_time", 0.0)
                # If gap exceeds sentence_pause_sec, break into new sentence
                if prev_end > 0 and (curr_start - prev_end >= self.sentence_pause_sec):
                    segments.append(current_segment)
                    current_segment = []

            current_segment.append(tok)

        if current_segment:
            segments.append(current_segment)

        return segments

    # -----------------------------------------------------------------------
    # Segment Translation Execution
    # -----------------------------------------------------------------------

    def _translate_segment(self, segment: List[Dict[str, Any]]) -> Tuple[str, bool]:
        """Translate a single sentence segment."""
        if not segment:
            return "", False

        # 1. Attempt Groq LLM if configured
        if self.groq_api_key:
            try:
                llm_out = self._translate_with_groq(segment)
                if llm_out:
                    return llm_out, True
            except Exception:
                pass  # Fallback directly to offline rules

        # 2. Offline Linguistic Rule Engine (100% offline, guaranteed instant)
        rule_out = self._translate_offline_rules(segment)
        return rule_out, False

    def _translate_with_groq(self, segment: List[Dict[str, Any]]) -> Optional[str]:
        """Query Groq cloud API for Llama 3 translation."""
        gloss_tokens = []
        for item in segment:
            lbl = item["label"]
            if item.get("is_fingerspelled"):
                gloss_tokens.append(f"[Fingerspelled: {lbl}]")
            else:
                gloss_tokens.append(lbl.upper())

        gloss_str = " ".join(gloss_tokens)
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.groq_api_key}",
            "Content-Type": "application/json",
            "User-Agent": "SignBridgeAI/1.0",
        }
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an expert Indian Sign Language (ISL) translator. "
                        "Translate the given sequence of ISL signs and fingerspelled words into a single, natural, "
                        "grammatically correct English sentence. Preserve correctly fingerspelled words and names exactly. "
                        "Do not add explanations, notes, or quotes. Return only the final English sentence."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Translate these ISL sign events to English: {gloss_str}",
                },
            ],
            "temperature": 0.2,
            "max_tokens": 60,
        }

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        with urllib.request.urlopen(req, timeout=4) as response:
            res_data = json.loads(response.read().decode("utf-8"))
            sentence = res_data["choices"][0]["message"]["content"].strip()
            sentence = sentence.strip('"').strip("'")
            return sentence

    # -----------------------------------------------------------------------
    # Offline Linguistic Grammar Engine (100% Offline)
    # -----------------------------------------------------------------------

    def _translate_offline_rules(self, segment: List[Dict[str, Any]]) -> str:
        """Deterministic ISL-to-English grammar reconstructor."""
        # Canonical vocabulary dictionary (Phase 1 25 classes + numerals)
        canonical: Dict[str, str] = {
            # Greetings
            "HELLO": "Hello",
            "THANK-YOU": "Thank you",
            "THANK_YOU": "Thank you",
            "HOW-ARE-YOU": "How are you",
            "HOW_ARE_YOU": "How are you",
            "ALRIGHT": "alright",
            "GOOD-MORNING": "Good morning",
            "GOOD_MORNING": "Good morning",
            # Pronouns
            "I": "I",
            "YOU": "you",
            "HE": "he",
            "SHE": "she",
            "WE": "we",
            # People
            "FATHER": "Father",
            "MOTHER": "Mother",
            "BROTHER": "brother",
            "SISTER": "sister",
            # Adjectives & States
            "HAPPY": "happy",
            "GOOD": "good",
            "BAD": "bad",
            "HOT": "hot",
            "COLD": "cold",
            # Places
            "HOUSE": "house",
            "SCHOOL": "school",
            "HOSPITAL": "hospital",
            # Jobs / Professions
            "TEACHER": "teacher",
            "DOCTOR": "doctor",
            "POLICE": "police officer",
            # Numerals
            "1": "one",
            "2": "two",
            "3": "three",
            "4": "four",
            "5": "five",
            "6": "six",
            "7": "seven",
            "8": "eight",
            "9": "nine",
            "10": "ten",
        }

        pronoun_copula = {
            "I": "am",
            "YOU": "are",
            "HE": "is",
            "SHE": "is",
            "WE": "are",
        }

        adjectives = {"HAPPY", "GOOD", "BAD", "HOT", "COLD", "ALRIGHT"}
        professions = {"TEACHER", "DOCTOR", "POLICE"}
        places = {"HOUSE", "SCHOOL", "HOSPITAL"}
        people = {"FATHER", "MOTHER", "BROTHER", "SISTER"}

        # Extract normalized labels and metadata
        tokens = [item["label"].replace("_", "-").upper() for item in segment]
        items = segment[:]

        # Helper to format token text nicely
        def format_word(idx: int) -> str:
            it = items[idx]
            raw = it["label"]
            # Preserve fingerspelled words exactly
            if it.get("is_fingerspelled"):
                if raw.isupper() and len(raw) > 1:
                    return raw.capitalize()
                return raw
            key = raw.replace("_", "-").upper()
            return canonical.get(key, raw)

        # -------------------------------------------------------------------
        # Rule Case 1: Single Token
        # -------------------------------------------------------------------
        if len(tokens) == 1:
            w = tokens[0]
            if items[0].get("is_fingerspelled"):
                spelled = items[0]["label"]
                # Capitalize nicely if all uppercase
                val = spelled.capitalize() if spelled.isupper() else spelled
                return f"{val}."

            if w in ("HELLO", "THANK-YOU", "GOOD-MORNING"):
                return f"{canonical.get(w, w.capitalize())}!"
            if w == "HOW-ARE-YOU":
                return "How are you?"
            if w == "ALRIGHT":
                return "Alright."
            return f"{canonical.get(w, w.capitalize())}."

        # -------------------------------------------------------------------
        # Rule Case 2: Greeting Prefix Handler
        # -------------------------------------------------------------------
        greeting_prefix = ""
        if tokens[0] in ("HELLO", "GOOD-MORNING", "THANK-YOU"):
            g = tokens.pop(0)
            items.pop(0)
            greeting_prefix = f"{canonical.get(g, g.capitalize())}, "

        if not tokens:
            return greeting_prefix.rstrip(", ") + "!"

        # -------------------------------------------------------------------
        # Rule Case 3: Identity / Introduction (e.g. "I SHIVAM", "HE JOHN")
        # -------------------------------------------------------------------
        if len(tokens) == 2 and tokens[0] in pronoun_copula:
            subj = tokens[0]
            second_item = items[1]
            if second_item.get("is_fingerspelled") or tokens[1] not in adjectives | professions | places:
                name_val = second_item["label"].capitalize() if second_item["label"].isupper() else second_item["label"]
                s_out = f"{subj.capitalize()} {pronoun_copula[subj]} {name_val}"
                full = (greeting_prefix + s_out).strip()
                return full[0].upper() + full[1:] + "."

        # -------------------------------------------------------------------
        # Rule Case 4: Subject + Adjective / State (e.g. "WE ALRIGHT", "HE HAPPY")
        # -------------------------------------------------------------------
        if len(tokens) == 2:
            subj, obj = tokens[0], tokens[1]

            # Pronoun + Adjective
            if subj in pronoun_copula and obj in adjectives:
                s_out = f"{subj.capitalize()} {pronoun_copula[subj]} {canonical.get(obj, obj.lower())}"
                full = (greeting_prefix + s_out).strip()
                return full[0].upper() + full[1:] + "."

            # Person + Adjective
            if subj in people and obj in adjectives:
                s_out = f"{canonical.get(subj, subj.capitalize())} is {canonical.get(obj, obj.lower())}"
                full = (greeting_prefix + s_out).strip()
                return full[0].upper() + full[1:] + "."

            # Fingerspelled Noun + Adjective (e.g. "BOOK GOOD" -> "The book is good.")
            if items[0].get("is_fingerspelled") and obj in adjectives:
                noun = items[0]["label"].lower()
                s_out = f"The {noun} is {canonical.get(obj, obj.lower())}"
                full = (greeting_prefix + s_out).strip()
                return full[0].upper() + full[1:] + "."

            # Subject + Profession
            if subj in pronoun_copula and obj in professions:
                s_out = f"{subj.capitalize()} {pronoun_copula[subj]} a {canonical.get(obj, obj.lower())}"
                full = (greeting_prefix + s_out).strip()
                return full[0].upper() + full[1:] + "."

            if subj in people and obj in professions:
                s_out = f"{canonical.get(subj, subj.capitalize())} is a {canonical.get(obj, obj.lower())}"
                full = (greeting_prefix + s_out).strip()
                return full[0].upper() + full[1:] + "."

            # Subject + Place
            if subj in people and obj in places:
                prep = "at home" if obj == "HOUSE" else ("at school" if obj == "SCHOOL" else f"at the {canonical.get(obj, obj.lower())}")
                s_out = f"{canonical.get(subj, subj.capitalize())} is {prep}"
                full = (greeting_prefix + s_out).strip()
                return full[0].upper() + full[1:] + "."

            if subj in pronoun_copula and obj in places:
                prep = "at home" if obj == "HOUSE" else ("at school" if obj == "SCHOOL" else f"at the {canonical.get(obj, obj.lower())}")
                s_out = f"{subj.capitalize()} {pronoun_copula[subj]} {prep}"
                full = (greeting_prefix + s_out).strip()
                return full[0].upper() + full[1:] + "."

            # Numeral + Noun (e.g. "2 SISTER" -> "2 sisters")
            if (subj.isdigit() or subj == "10") and (obj in people or obj in places):
                num_val = int(subj) if subj.isdigit() else 10
                base_noun = canonical.get(obj, obj.lower()).lower()
                noun_str = (base_noun + "s") if num_val > 1 else base_noun
                s_out = f"{num_val} {noun_str}"
                full = (greeting_prefix + s_out).strip()
                return full[0].upper() + full[1:] + "."

        # -------------------------------------------------------------------
        # Rule Case 5: 3-Token Patterns
        # -------------------------------------------------------------------
        if len(tokens) == 3:
            s1, s2, s3 = tokens[0], tokens[1], tokens[2]

            # Subject + Profession + Place (e.g. "I TEACHER SCHOOL")
            if s1 in pronoun_copula and s2 in professions and s3 in places:
                place_prep = "at school" if s3 == "SCHOOL" else f"at the {canonical.get(s3, s3.lower())}"
                s_out = f"{s1.capitalize()} {pronoun_copula[s1]} a {canonical.get(s2, s2.lower())} {place_prep}"
                full = (greeting_prefix + s_out).strip()
                return full[0].upper() + full[1:] + "."

            # Subject + Numeral + Noun (e.g. "I 2 SISTER" -> "I have 2 sisters.")
            if s1 in ("I", "YOU", "WE", "HE", "SHE") and (s2.isdigit() or s2 == "10") and (s3 in people or s3 in places):
                num_val = int(s2) if s2.isdigit() else 10
                verb = "has" if s1 in ("HE", "SHE") else "have"
                base_noun = canonical.get(s3, s3.lower()).lower()
                noun_str = (base_noun + "s") if num_val > 1 else base_noun
                s_out = f"{s1.capitalize()} {verb} {num_val} {noun_str}"
                full = (greeting_prefix + s_out).strip()
                return full[0].upper() + full[1:] + "."

        # -------------------------------------------------------------------
        # Rule Case 6: General Fallback Assembly
        # -------------------------------------------------------------------
        sentence_parts = []
        for i, item in enumerate(items):
            raw = item["label"]
            if item.get("is_fingerspelled"):
                part = raw.capitalize() if raw.isupper() and len(raw) > 1 else raw
            else:
                key = raw.replace("_", "-").upper()
                part = canonical.get(key, raw.capitalize() if i == 0 else raw.lower())
            sentence_parts.append(part)

        raw_sentence = greeting_prefix + " ".join(sentence_parts)
        cleaned = re.sub(r"\s+", " ", raw_sentence).strip()
        if not cleaned.endswith((".", "?", "!")):
            cleaned += "."

        return cleaned[0].upper() + cleaned[1:] if cleaned else ""

    def translate_continuous_pose(self, pose_file_or_features: Any) -> str:
        """Translate a continuous ISL landmark sequence or .pose file using the trained sequence-to-sequence model."""
        try:
            from SignBridgeAI.src.continuous_translation.predict import ContinuousSignTranslator
            translator = ContinuousSignTranslator()
            if not translator.is_loaded:
                return "Continuous translation model not initialized."
            if isinstance(pose_file_or_features, (str, Path)):
                return translator.translate_pose_file(pose_file_or_features)
            elif isinstance(pose_file_or_features, (list, tuple)):
                return translator.translate_landmarks_stream(list(pose_file_or_features))
            else:
                return translator.translate_feature_sequence(pose_file_or_features)
        except Exception as e:
            return f"Continuous translation error: {e}"


# Alias for explicit naming
EnglishTranslationEngine = GlossToEnglishTranslator
