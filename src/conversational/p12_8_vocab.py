"""SignBridge AI — Phase 12.8 Gloss Canonicalization & Clean CTC Vocabulary.

Enforces Section 7 requirements:
- Explicit, auditable alias map for verified spelling/formatting variants (no blind
  edit-distance merging; raw annotations preserved alongside canonical glosses).
- Training-only vocabulary fitting with blank_id = 0 and consistent lexical IDs 1..V.
- Zero fictitious <UNK> training targets or dummy <PAD> classifier logits.
- Strict separation of OOV tracking for evaluation vs. in-vocab CTC loss filtering.
"""

from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union


GLOSS_CANONICALIZATION_AUDIT: Dict[str, Dict[str, object]] = {
    "CONGRATULATIIONS": {
        "canonical": ["CONGRATULATIONS"],
        "action": "replaced",
        "rationale": "Spelling typo with doubled 'I' in CSLTR ('congratulations').",
    },
    "COFFE": {
        "canonical": ["COFFEE"],
        "action": "replaced",
        "rationale": "Dropped trailing 'E' in ISLVT SR 44 ('i love black coffee'); aligns with COFFEE in SR 32 & SR 37.",
    },
    "MARRAIGE": {
        "canonical": ["MARRIAGE"],
        "action": "replaced",
        "rationale": "Letter transposition typo in ISLVT SR 7 ('Marriage is today').",
    },
    "SEPERATE": {
        "canonical": ["SEPARATE"],
        "action": "replaced",
        "rationale": "Spelling typo ('seperate' -> 'SEPARATE') in ISLVT SR 15.",
    },
    "TOPINGS": {
        "canonical": ["TOPPINGS"],
        "action": "replaced",
        "rationale": "Missing 'P' in ISLVT SR 47 ('cheese toppings are good').",
    },
    "FURNAC": {
        "canonical": ["FURNACE"],
        "action": "replaced",
        "rationale": "Truncated word ('furnac') in ISLVT SR 29 ('temperature near furnace is hot').",
    },
    "APET": {
        "canonical": ["PET"],
        "action": "replaced",
        "rationale": "ISLVT SR 69 ('Cat is apet animal'): 'a pet' merged by typo; ISLVT omits article 'a' across corpus (cf. SR 70 'dog pet animal').",
    },
    "DONOT": {
        "canonical": ["DO", "NOT"],
        "action": "split",
        "rationale": "CSLTR missing space in 4 sentences ('DONOT ABUSE HIM', etc.); unifies with 'DO NOT' in 6 other CSLTR sentences. Verified all 27 clips remain CTC-feasible.",
    },
    "COLLEGESCHOOL": {
        "canonical": ["COLLEGE", "SCHOOL"],
        "action": "split",
        "rationale": "Folder-name space omission caused fallback English string; official ISL Corpus sign glosses.csv row 92 specifies 'WHICH COLLEGE SCHOOL YOU FROM'.",
    },
    "EYESCOLOR": {
        "canonical": ["EYES", "COLOR"],
        "action": "split",
        "rationale": "ISLVT SR 43 missing space ('Black eyes'); unifies COLOR token with ISLVT SR 40, 41, 51.",
    },
    "(AGE)": {
        "canonical": ["AGE"],
        "action": "normalized_markup",
        "rationale": "CSLTR 'I (AGE)': stripped annotation placeholder parentheses.",
    },
    "XXXXXXXX": {
        "canonical": ["NAME_PLACEHOLDER"],
        "action": "replaced",
        "rationale": "CSLTR 'MY NAME XXXXXXXX': readable de-identified slot token; distinct from 'NAME' so no adjacent repeat is created.",
    },
    "VITAMIN-MINERAL": {
        "canonical": ["VITAMIN_MINERAL"],
        "action": "normalized_punctuation",
        "rationale": "ISLVT SR 46: standardized hyphenated compound to alphanumeric/underscore gloss symbol.",
    },
    "GRANDMOTHER": {
        "canonical": ["GRANDMOTHER"],
        "action": "retained_inspected",
        "rationale": "Inspected alongside 'GRAND MOTHER' (SR 11/13); preserved without auto-merging because 1-sign vs 2-sign realization was not visually verified.",
    },
    "DISAPPOINTED": {
        "canonical": ["DISAPPOINTED"],
        "action": "retained_inspected",
        "rationale": "Inspected spelling variant candidate; standard English spelling is valid.",
    },
    "PAISA": {
        "canonical": ["PAISA"],
        "action": "retained_inspected",
        "rationale": "Inspected out-of-English word; valid Indian currency unit signed in ISLVT SR 67.",
    },
}

SEQUENCE_ANNOTATION_OVERRIDES: Dict[str, Dict[str, str]] = {
    "WHICH COLLEGESCHOOL ARE YOU FROM": {
        "canonical_gloss": "WHICH COLLEGE SCHOOL YOU FROM",
        "rationale": (
            "Resolved space-omission mismatch on folder 'which collegeschool are you from' "
            "against official ISL Corpus sign glosses.csv ('WHICH COLLEGE SCHOOL YOU FROM')."
        ),
    }
}


def strip_raw_gloss_tokens(gloss_str: str) -> List[str]:
    """Tokenize raw gloss string by stripping boundary punctuation and uppercasing."""
    if gloss_str is None:
        return []
    text = str(gloss_str).strip()
    if not text or text.lower() == "nan":
        return []
    tokens: List[str] = []
    for tok in text.split():
        cleaned = tok.strip(".,?!:;\"'").upper()
        if cleaned:
            tokens.append(cleaned)
    return tokens


def canonicalize_gloss(gloss_str: str) -> Tuple[str, List[str], List[Dict[str, object]]]:
    """Convert raw gloss annotation to canonical gloss string and token list.

    Returns:
        canonical_gloss: Space-joined canonical gloss string.
        canonical_tokens: List of canonical uppercase gloss tokens.
        changes: Auditable list of transformations applied to this sequence.
    """
    raw_clean_tokens = strip_raw_gloss_tokens(gloss_str)
    raw_joined = " ".join(raw_clean_tokens)
    changes: List[Dict[str, object]] = []

    if raw_joined in SEQUENCE_ANNOTATION_OVERRIDES:
        override = SEQUENCE_ANNOTATION_OVERRIDES[raw_joined]
        canon_tokens = override["canonical_gloss"].split()
        changes.append({
            "type": "sequence_override",
            "raw": raw_joined,
            "canonical": override["canonical_gloss"],
            "rationale": override["rationale"],
        })
        return override["canonical_gloss"], canon_tokens, changes

    canon_tokens: List[str] = []
    for tok in raw_clean_tokens:
        entry = GLOSS_CANONICALIZATION_AUDIT.get(tok)
        if entry is not None and entry["action"] != "retained_inspected":
            mapped = list(entry["canonical"])
            canon_tokens.extend(mapped)
            changes.append({
                "type": "token_alias",
                "raw": tok,
                "canonical": " ".join(mapped),
                "action": entry["action"],
                "rationale": entry["rationale"],
            })
        else:
            canon_tokens.append(tok)

    return " ".join(canon_tokens), canon_tokens, changes


class StageACleanGlossVocab:
    """Clean training-only CTC gloss vocabulary without <UNK> target collisions.

    - index 0: <BLANK>
    - indices 1..V: strictly unique canonical lexical tokens observed in training split.
    """

    def __init__(self, train_tokens: Iterable[str]):
        self.blank_token = "<BLANK>"
        unique_lexical = sorted(
            {str(t).strip().upper() for t in train_tokens if str(t).strip() and str(t).strip() != self.blank_token}
        )
        self.itos: List[str] = [self.blank_token] + unique_lexical
        self.stoi: Dict[str, int] = {tok: idx for idx, tok in enumerate(self.itos)}

    @property
    def blank_id(self) -> int:
        return 0

    @property
    def pad_id(self) -> int:
        return -1

    @property
    def unk_id(self) -> int:
        return -1

    @property
    def sos_id(self) -> int:
        return -1

    @property
    def eos_id(self) -> int:
        return -1

    @property
    def lexical_tokens(self) -> List[str]:
        return self.itos[1:]

    def __len__(self) -> int:
        return len(self.itos)

    @staticmethod
    def _to_tokens(gloss_or_tokens: Union[str, Sequence[str]]) -> List[str]:
        if isinstance(gloss_or_tokens, str):
            return strip_raw_gloss_tokens(gloss_or_tokens)
        return [str(t).strip().upper() for t in gloss_or_tokens if str(t).strip()]

    def encode_strict(self, gloss_or_tokens: Union[str, Sequence[str]]) -> List[int]:
        """Encode in-vocabulary tokens; raises KeyError if any OOV token is encountered."""
        tokens = self._to_tokens(gloss_or_tokens)
        ids: List[int] = []
        for tok in tokens:
            if tok not in self.stoi or tok == self.blank_token:
                raise KeyError(f"OOV or invalid CTC target token encountered: {tok!r}")
            ids.append(self.stoi[tok])
        return ids

    def audit_oov(self, gloss_or_tokens: Union[str, Sequence[str]]) -> Dict[str, object]:
        """Inspect a token sequence against training vocabulary without mutating targets."""
        tokens = self._to_tokens(gloss_or_tokens)
        oov_tokens = [tok for tok in tokens if tok not in self.stoi or tok == self.blank_token]
        in_vocab_tokens = [tok for tok in tokens if tok in self.stoi and tok != self.blank_token]
        return {
            "tokens": tokens,
            "oov_tokens": oov_tokens,
            "oov_count": len(oov_tokens),
            "in_vocab_count": len(in_vocab_tokens),
            "has_oov": len(oov_tokens) > 0,
            "all_in_vocab": len(oov_tokens) == 0 and len(tokens) > 0,
        }

    def decode(self, token_ids: Sequence[int], remove_special: bool = True) -> str:
        """Decode sequence of predicted IDs back into canonical gloss string."""
        words: List[str] = []
        for idx in token_ids:
            if remove_special and idx == self.blank_id:
                continue
            if 0 <= idx < len(self.itos):
                words.append(self.itos[idx])
        return " ".join(words)

    def to_dict(self) -> Dict[str, object]:
        return {
            "blank_token": self.blank_token,
            "blank_id": self.blank_id,
            "has_unk_token": False,
            "vocab_size": len(self.itos),
            "num_lexical_tokens": len(self.itos) - 1,
            "tokens": self.itos,
            "stoi": self.stoi,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "StageACleanGlossVocab":
        vocab = cls([])
        vocab.itos = list(payload["tokens"])  # type: ignore[arg-type]
        vocab.stoi = {tok: idx for idx, tok in enumerate(vocab.itos)}
        return vocab
