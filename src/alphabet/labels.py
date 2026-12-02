"""Label management and canonical index mapping for Phase 2 ISL Alphanumeric Recognition.

CRITICAL NUMERAL SEMANTICS (Phase 2, Step 4 Correction):
- Source ISLAN dataset contains numbers 1 through 10, NOT 0 through 9.
- Label '10' is a dual-hand sign for the number TEN (10 fingers extended).
- Model output logit 0 corresponds to number 10.
- Digit 0 is explicitly marked as UNSUPPORTED because zero-sign captures are not in the dataset.
- Never alias '10' to '0'.

Defines:
- 34 Static classes:
    - 10 Numerals: '10', '1', '2', '3', '4', '5', '6', '7', '8', '9'
    - 24 Static Letters: 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I',
                         'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S',
                         'T', 'U', 'V', 'W', 'X', 'Y'
- 2 Dynamic classes:
    - 'J' and 'Z' (trajectory-based dynamic gestures; strictly excluded from static classifier)
- Unsupported classes:
    - '0' (zero-digit gesture uncollected)
"""

from typing import Dict, List, Optional, Tuple, Set

# ---------------------------------------------------------------------------
# Canonical Class Definitions
# ---------------------------------------------------------------------------

# 34 Static Classes:
# Index 0 is '10' (dual-hand sign for 10), followed by '1'-'9', followed by 'A'-'Y' excluding J and Z
STATIC_NUMERAL_CLASSES: Tuple[str, ...] = (
    "10", "1", "2", "3", "4", "5", "6", "7", "8", "9"
)

STATIC_ALPHABET_CLASSES: Tuple[str, ...] = (
    "A", "B", "C", "D", "E", "F", "G", "H", "I",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y"
)

STATIC_CLASSES: Tuple[str, ...] = STATIC_NUMERAL_CLASSES + STATIC_ALPHABET_CLASSES
NUM_STATIC_CLASSES: int = len(STATIC_CLASSES)  # 34

# 2 Dynamic Classes (J and Z)
DYNAMIC_CLASSES: Tuple[str, ...] = ("J", "Z")
NUM_DYNAMIC_CLASSES: int = len(DYNAMIC_CLASSES)  # 2

# Unsupported Classes (explicitly tracked to prevent false predictions)
UNSUPPORTED_CLASSES: Tuple[str, ...] = ("0", "ZERO")

# Complete Alphanumeric Universe
ALL_PHASE2_CLASSES: Tuple[str, ...] = STATIC_CLASSES + DYNAMIC_CLASSES
NUM_TOTAL_PHASE2_CLASSES: int = len(ALL_PHASE2_CLASSES)  # 36

# ---------------------------------------------------------------------------
# Index Mappings
# ---------------------------------------------------------------------------

STATIC_LABEL_TO_IDX: Dict[str, int] = {label: idx for idx, label in enumerate(STATIC_CLASSES)}
STATIC_IDX_TO_LABEL: Dict[int, str] = {idx: label for idx, label in enumerate(STATIC_CLASSES)}

DYNAMIC_LABEL_TO_IDX: Dict[str, int] = {label: idx for idx, label in enumerate(DYNAMIC_CLASSES)}
DYNAMIC_IDX_TO_LABEL: Dict[int, str] = {idx: label for idx, label in enumerate(DYNAMIC_CLASSES)}

# Alias dictionary: map string variations to canonical representation
LABEL_ALIASES: Dict[str, str] = {
    "10": "10",
    "ten": "10",
    "TEN": "10",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "zero": "0",
    "ZERO": "0",
}


def canonicalize_label(label: str) -> str:
    """Normalize raw label string to canonical label representation.

    Handles:
    - Trimming and uppercase conversion ('a' -> 'A')
    - Numeral string canonicalization ('ten' -> '10')
    """
    cleaned = str(label).strip()
    if cleaned in LABEL_ALIASES:
        return LABEL_ALIASES[cleaned]
    # Check upper
    cleaned_upper = cleaned.upper()
    if cleaned_upper in LABEL_ALIASES:
        return LABEL_ALIASES[cleaned_upper]
    return cleaned_upper


def is_unsupported_class(label: str) -> bool:
    """Check if label corresponds to an explicitly unsupported class (such as digit 0)."""
    canon = canonicalize_label(label)
    return canon in ("0", "ZERO")


def get_unsupported_reason(label: str) -> str:
    """Return clear explanation for why a class is unsupported."""
    canon = canonicalize_label(label)
    if canon in ("0", "ZERO"):
        return (
            "Digit '0' is currently unsupported: The Indian Sign Language dataset "
            "contains numbers 1 through 10; genuine single-hand zero gestures are not yet acquired."
        )
    return f"Class '{label}' is not supported in Phase 2."


def get_static_classes() -> List[str]:
    """Return ordered list of the 34 canonical static classes."""
    return list(STATIC_CLASSES)


def get_dynamic_classes() -> List[str]:
    """Return ordered list of the 2 canonical dynamic classes ('J', 'Z')."""
    return list(DYNAMIC_CLASSES)


def is_static_class(label: str) -> bool:
    """Check if label corresponds to one of the 34 static alphanumeric classes."""
    canon = canonicalize_label(label)
    return canon in STATIC_LABEL_TO_IDX


def is_dynamic_class(label: str) -> bool:
    """Check if label corresponds to one of the 2 dynamic classes ('J', 'Z')."""
    canon = canonicalize_label(label)
    return canon in DYNAMIC_LABEL_TO_IDX


def label_to_static_index(label: str) -> int:
    """Convert label to 0-based static class index in range [0, 33].

    Raises:
        KeyError: If label is not one of the 34 static classes.
    """
    canon = canonicalize_label(label)
    if is_unsupported_class(canon):
        raise KeyError(
            f"Label '{label}' is unsupported: {get_unsupported_reason(canon)}"
        )
    if canon not in STATIC_LABEL_TO_IDX:
        if canon in DYNAMIC_LABEL_TO_IDX:
            raise KeyError(
                f"Label '{label}' is a dynamic gesture ({canon}) and cannot be indexed by the static classifier."
            )
        raise KeyError(f"Unknown static label '{label}' (canonical: '{canon}')")
    return STATIC_LABEL_TO_IDX[canon]


def static_index_to_label(index: int) -> str:
    """Convert 0-based static class index to canonical label string."""
    if index not in STATIC_IDX_TO_LABEL:
        raise IndexError(f"Static index {index} out of range [0, {NUM_STATIC_CLASSES - 1}]")
    return STATIC_IDX_TO_LABEL[index]


def label_to_dynamic_index(label: str) -> int:
    """Convert label to 0-based dynamic class index (0 for 'J', 1 for 'Z')."""
    canon = canonicalize_label(label)
    if canon not in DYNAMIC_LABEL_TO_IDX:
        raise KeyError(f"Label '{label}' is not a dynamic class ('J' or 'Z').")
    return DYNAMIC_LABEL_TO_IDX[canon]


def dynamic_index_to_label(index: int) -> str:
    """Convert 0-based dynamic index to canonical label string."""
    if index not in DYNAMIC_IDX_TO_LABEL:
        raise IndexError(f"Dynamic index {index} out of range [0, {NUM_DYNAMIC_CLASSES - 1}]")
    return DYNAMIC_IDX_TO_LABEL[index]
