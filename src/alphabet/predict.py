"""High-level guarded inference engine for Phase 2 ISL Alphanumeric Recognition.

Implements strict defensive inference guards (Phase 2, Step 4):
- Guard A: No-hand input suppression (presence_mask.sum() == 0 returns NO_HAND, never calls MLP).
- Guard B: Feature validation (rejects NaN, Inf, invalid dimensions, corrupted masks).
- Guard C: Uncalibrated score handling (labeled as model score, configurable threshold, default tau=0.50).
- Guard D: Top-3 candidate ranking for user-guided selection.
- Guard E: Temporal consensus filter (4-out-of-5 agreement over 5-frame sliding window).
- Guard F: Sustained-pose duplicate suppression with neutral-state re-arm mechanism.
- Guard G: Dynamic J/Z safety (treated as experimental suggestions, requiring manual confirmation).
"""

from collections import deque
from dataclasses import dataclass, field
import html
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple, Any, Union

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parent.parent
_WORKSPACE_ROOT = _PROJECT_ROOT.parent

for _p in [str(_WORKSPACE_ROOT), str(_PROJECT_ROOT), str(_HERE.parent)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from .config import (
        DEFAULT_CHECKPOINT_DIR,
        StaticModelConfig,
        PROJECT_ROOT,
        BASELINE_CHECKPOINT_PATH,
        CANONICAL_CHECKPOINT_PATH,
        ALPHABET_MODE_BASELINE,
        ALPHABET_MODE_CANONICAL,
        SUPPORTED_ALPHABET_MODES,
        DEFAULT_ALPHABET_MODE,
        get_alphabet_runtime_mode,
        resolve_alphabet_checkpoint,
        validate_alphabet_checkpoint,
    )
    from .labels import (
        STATIC_CLASSES,
        static_index_to_label,
        is_unsupported_class,
        get_unsupported_reason,
    )
    from .model import AlphabetMLP
    from .dynamic_baseline import DynamicTrajectoryClassifier
except (ImportError, ValueError):
    try:
        from src.alphabet.config import (
            DEFAULT_CHECKPOINT_DIR,
            StaticModelConfig,
            PROJECT_ROOT,
            BASELINE_CHECKPOINT_PATH,
            CANONICAL_CHECKPOINT_PATH,
            ALPHABET_MODE_BASELINE,
            ALPHABET_MODE_CANONICAL,
            SUPPORTED_ALPHABET_MODES,
            DEFAULT_ALPHABET_MODE,
            get_alphabet_runtime_mode,
            resolve_alphabet_checkpoint,
            validate_alphabet_checkpoint,
        )
        from src.alphabet.labels import (
            STATIC_CLASSES,
            static_index_to_label,
            is_unsupported_class,
            get_unsupported_reason,
        )
        from src.alphabet.model import AlphabetMLP
        from src.alphabet.dynamic_baseline import DynamicTrajectoryClassifier
    except (ImportError, ValueError):
        from SignBridgeAI.src.alphabet.config import (
            DEFAULT_CHECKPOINT_DIR,
            StaticModelConfig,
            PROJECT_ROOT,
            BASELINE_CHECKPOINT_PATH,
            CANONICAL_CHECKPOINT_PATH,
            ALPHABET_MODE_BASELINE,
            ALPHABET_MODE_CANONICAL,
            SUPPORTED_ALPHABET_MODES,
            DEFAULT_ALPHABET_MODE,
            get_alphabet_runtime_mode,
            resolve_alphabet_checkpoint,
            validate_alphabet_checkpoint,
        )
        from SignBridgeAI.src.alphabet.labels import (
            STATIC_CLASSES,
            static_index_to_label,
            is_unsupported_class,
            get_unsupported_reason,
        )
        from SignBridgeAI.src.alphabet.model import AlphabetMLP
        from SignBridgeAI.src.alphabet.dynamic_baseline import DynamicTrajectoryClassifier


# ---------------------------------------------------------------------------
# Data Containers
# ---------------------------------------------------------------------------

@dataclass
class PredictionResult:
    """Standardized result container for a single static frame prediction."""

    status: str  # "SUCCESS", "NO_HAND", "INVALID_INPUT", "LOW_CONFIDENCE"
    label: Optional[str] = None
    score: float = 0.0  # Heuristic uncalibrated model score in [0.0, 1.0]
    top3: List[Tuple[str, float]] = field(default_factory=list)
    is_valid: bool = False
    is_confident: bool = False
    reason: Optional[str] = None

    def __len__(self) -> int:
        return len(self.top3)

    def __iter__(self):
        return iter(self.top3)

    def __getitem__(self, idx: int) -> Tuple[str, float]:
        return self.top3[idx]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "label": self.label,
            "score": round(self.score, 4),
            "top3": [(lbl, round(sc, 4)) for lbl, sc in self.top3],
            "is_valid": self.is_valid,
            "is_confident": self.is_confident,
            "reason": self.reason,
        }


@dataclass
class DynamicPredictionResult:
    """Standardized result container for an experimental dynamic trajectory match."""

    status: str  # "SUCCESS", "INVALID_INPUT", "LOW_CONFIDENCE"
    label: Optional[str] = None
    score: float = 0.0
    min_distance: float = 0.0
    matched_signer: Optional[str] = None
    all_distances: List[Dict[str, Any]] = field(default_factory=list)
    is_experimental: bool = True
    requires_confirmation: bool = True
    reason: Optional[str] = None

    def __iter__(self):
        details = {
            "min_distance": self.min_distance,
            "matched_template_signer": self.matched_signer,
            "all_distances": self.all_distances,
            "is_experimental": self.is_experimental,
        }
        return iter((self.label, self.score, details))

    def __getitem__(self, idx: int):
        details = {
            "min_distance": self.min_distance,
            "matched_template_signer": self.matched_signer,
            "all_distances": self.all_distances,
            "is_experimental": self.is_experimental,
        }
        return (self.label, self.score, details)[idx]

    def __len__(self) -> int:
        return 3


# ---------------------------------------------------------------------------
# Defensive Alphabet Inference Engine
# ---------------------------------------------------------------------------

class AlphabetPredictor:
    """Hardened inference engine for Phase 2 Static (A-I, K-Y, 1-10) and Dynamic (J, Z) ISL recognition."""

    DEFAULT_THRESHOLD: float = 0.50  # Heuristic operating threshold (uncalibrated)

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        default_threshold: float = DEFAULT_THRESHOLD,
        device: Optional[str] = None,
        mode: Optional[str] = None,
    ):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.default_threshold = float(default_threshold)

        # 1. Resolve Mode
        if mode is not None:
            norm_mode = str(mode).strip().lower()
            if norm_mode not in SUPPORTED_ALPHABET_MODES:
                raise ValueError(
                    f"Unsupported alphabet mode '{mode}'. Must be one of {SUPPORTED_ALPHABET_MODES}."
                )
            self.mode = norm_mode
        elif checkpoint_path is not None:
            # Infer mode from checkpoint path
            path_str = str(checkpoint_path).lower().replace("\\", "/")
            if "canonical" in path_str:
                self.mode = ALPHABET_MODE_CANONICAL
            else:
                self.mode = ALPHABET_MODE_BASELINE
        else:
            self.mode = get_alphabet_runtime_mode()

        # 2. Resolve Checkpoint Path
        if checkpoint_path is not None:
            self.checkpoint_path = Path(checkpoint_path)
        else:
            self.checkpoint_path = resolve_alphabet_checkpoint(self.mode)

        self.canonicalization_mode = (
            "canonical" if self.mode == ALPHABET_MODE_CANONICAL else "baseline"
        )

        self.static_model: Optional[AlphabetMLP] = None
        self.dynamic_classifier: Optional[DynamicTrajectoryClassifier] = None

        self._load_static_model()
        self._init_dynamic_classifier()

    def _load_static_model(self):
        if not self.checkpoint_path.exists():
            if self.mode == ALPHABET_MODE_CANONICAL:
                raise FileNotFoundError(
                    f"Candidate canonical checkpoint not found at: {self.checkpoint_path}. "
                    "Ensure Step 2B training has completed before selecting canonical mode."
                )
            raise FileNotFoundError(f"Static model checkpoint not found: {self.checkpoint_path}")

        valid, err = validate_alphabet_checkpoint(self.checkpoint_path)
        if not valid:
            raise ValueError(f"Incompatible or corrupted checkpoint at {self.checkpoint_path}: {err}")

        ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        cfg_dict = ckpt.get("model_config", {})
        config = StaticModelConfig.from_dict(cfg_dict)
        self.static_model = AlphabetMLP(config).to(self.device)
        self.static_model.load_state_dict(ckpt["model_state_dict"])
        self.static_model.eval()

    def _init_dynamic_classifier(self):
        self.dynamic_classifier = DynamicTrajectoryClassifier()
        try:
            self.dynamic_classifier.fit_from_manifest(split="train")
        except Exception:
            self.dynamic_classifier = None

    @torch.no_grad()
    def predict_static(
        self,
        features: Union[np.ndarray, List[float]],
        presence_mask: Optional[Union[np.ndarray, List[float]]] = None,
        threshold: Optional[float] = None,
        top_k: int = 3,
    ) -> PredictionResult:
        """Predict static alphanumeric label for a single frame with defensive guards.

        Guards:
        1. No-hand rejection: If presence_mask is [0, 0], immediately return NO_HAND.
        2. Feature validation: Reject NaN, Inf, dimension mismatch, or impossible values.
        3. Model score handling: Returns heuristic model scores with configurable thresholding.
        4. Correct label semantics: Index 0 is mapped to '10', never '0'.

        Args:
            features: 126-D float32 normalized landmark coordinates.
            presence_mask: Optional 2-D float32 array [left_present, right_present].
            threshold: Minimum score threshold (defaults to self.default_threshold = 0.50).
            top_k: Number of candidate predictions to return.

        Returns:
            PredictionResult dataclass.
        """
        thresh = float(threshold if threshold is not None else self.default_threshold)

        # -------------------------------------------------------------------
        # Guard 1: Input Type and Shape Validation
        # -------------------------------------------------------------------
        try:
            feat_arr = np.asarray(features, dtype=np.float32)
        except Exception as e:
            return PredictionResult(
                status="INVALID_INPUT",
                reason=f"Failed to convert features to numpy array: {e}",
            )

        if feat_arr.shape != (126,):
            return PredictionResult(
                status="INVALID_INPUT",
                reason=f"Invalid feature dimensions: expected (126,), got {feat_arr.shape}",
            )

        # -------------------------------------------------------------------
        # Guard 2: NaN and Inf Rejection
        # -------------------------------------------------------------------
        if np.isnan(feat_arr).any() or np.isinf(feat_arr).any():
            return PredictionResult(
                status="INVALID_INPUT",
                reason="Input features contain NaN or infinite values.",
            )

        # -------------------------------------------------------------------
        # Guard 3: Presence Mask Validation & No-Hand Rejection
        # -------------------------------------------------------------------
        if presence_mask is None:
            # Infer from active coordinates
            left_active = 1.0 if np.any(feat_arr[0:63] != 0.0) else 0.0
            right_active = 1.0 if np.any(feat_arr[63:126] != 0.0) else 0.0
            mask_arr = np.array([left_active, right_active], dtype=np.float32)
        else:
            try:
                mask_arr = np.asarray(presence_mask, dtype=np.float32)
            except Exception as e:
                return PredictionResult(
                    status="INVALID_INPUT",
                    reason=f"Failed to convert presence mask: {e}",
                )
            if mask_arr.shape != (2,):
                return PredictionResult(
                    status="INVALID_INPUT",
                    reason=f"Invalid presence mask shape: expected (2,), got {mask_arr.shape}",
                )
            if np.isnan(mask_arr).any() or np.isinf(mask_arr).any():
                return PredictionResult(
                    status="INVALID_INPUT",
                    reason="Presence mask contains NaN or infinite values.",
                )

        # STRICT NO-HAND CHECK: Never invoke classifier if no hands are detected!
        if mask_arr[0] < 0.5 and mask_arr[1] < 0.5:
            return PredictionResult(
                status="NO_HAND",
                label=None,
                score=0.0,
                top3=[],
                is_valid=False,
                is_confident=False,
                reason="No hands detected in frame.",
            )

        # Also reject if mask indicates hands present but all coordinates are identically zero
        if float(np.sum(np.abs(feat_arr))) < 1e-6:
            return PredictionResult(
                status="NO_HAND",
                label=None,
                score=0.0,
                top3=[],
                is_valid=False,
                is_confident=False,
                reason="Feature coordinates are zero despite presence mask.",
            )

        # -------------------------------------------------------------------
        # Inference Execution
        # -------------------------------------------------------------------
        if self.static_model is None:
            return PredictionResult(
                status="INVALID_INPUT",
                reason="Static model weights are not loaded.",
            )

        combined = np.concatenate([feat_arr, mask_arr], axis=0)  # Shape: (128,)
        tensor_in = torch.from_numpy(combined).unsqueeze(0).to(self.device)

        probs = self.static_model.predict_proba(tensor_in)[0]
        k_val = min(top_k, probs.size(0))
        top_probs, top_indices = torch.topk(probs, k=k_val)

        top3: List[Tuple[str, float]] = []
        for i in range(top_indices.size(0)):
            idx = int(top_indices[i].item())
            sc = float(top_probs[i].item())
            lbl = static_index_to_label(idx)
            top3.append((lbl, sc))

        top_label = top3[0][0]
        top_score = top3[0][1]

        # -------------------------------------------------------------------
        # Guard 4: Threshold Gating
        # -------------------------------------------------------------------
        is_confident = (top_score >= thresh)
        status = "SUCCESS" if is_confident else "LOW_CONFIDENCE"
        reason = None if is_confident else f"Model score {top_score:.3f} below threshold {thresh:.2f}."

        return PredictionResult(
            status=status,
            label=top_label,
            score=top_score,
            top3=top3,
            is_valid=True,
            is_confident=is_confident,
            reason=reason,
        )

    def predict_dynamic(
        self,
        sequence: Union[np.ndarray, List[List[float]]],
    ) -> DynamicPredictionResult:
        """Classify dynamic sequence ('J' or 'Z') using DTW template matching."""
        if self.dynamic_classifier is None:
            return DynamicPredictionResult(
                status="INVALID_INPUT",
                reason="Dynamic DTW classifier is not initialized.",
            )

        try:
            seq_arr = np.asarray(sequence, dtype=np.float32)
        except Exception as e:
            return DynamicPredictionResult(
                status="INVALID_INPUT",
                reason=f"Failed to convert sequence: {e}",
            )

        if seq_arr.ndim != 2 or seq_arr.shape[1] != 126:
            return DynamicPredictionResult(
                status="INVALID_INPUT",
                reason=f"Expected shape (T, 126), got {seq_arr.shape}",
            )

        if seq_arr.shape[0] < 3:
            return DynamicPredictionResult(
                status="INVALID_INPUT",
                reason=f"Sequence too short for DTW: length {seq_arr.shape[0]} < 3 frames.",
            )

        if np.isnan(seq_arr).any() or np.isinf(seq_arr).any():
            return DynamicPredictionResult(
                status="INVALID_INPUT",
                reason="Dynamic sequence contains NaN or infinite coordinates.",
            )

        best_lbl, conf, details = self.dynamic_classifier.predict(seq_arr)
        return DynamicPredictionResult(
            status="SUCCESS",
            label=best_lbl,
            score=conf,
            min_distance=details.get("min_distance", 0.0),
            matched_signer=details.get("matched_template_signer"),
            all_distances=details.get("all_distances", []),
            is_experimental=True,
            requires_confirmation=True,
        )


# ---------------------------------------------------------------------------
# Temporal Consensus Filter (Part 4.E)
# ---------------------------------------------------------------------------

class AlphabetConsensusFilter:
    """Sliding-window temporal consensus voter for static alphabet recognition.

    Rules:
    - 5-frame sliding window of valid predictions.
    - Requires at least 4 out of 5 matching predictions to propose a stable character.
    - Sustained-pose duplicate suppression: holds the character without duplicate commits.
    - Re-arm mechanism: requires hand withdrawal/neutral state before the same character can be proposed again.
    - Allows repeated letters (e.g., 'LL', 'EE') after a re-arm event.
    - Rejected or NO_HAND frames do NOT count toward valid character agreement.
    """

    def __init__(
        self,
        window_size: int = 5,
        agreement_threshold: int = 4,
        neutral_cooldown_frames: int = 2,
    ):
        self.window_size = int(window_size)
        self.agreement_threshold = int(agreement_threshold)
        self.neutral_cooldown = int(neutral_cooldown_frames)

        self.window: deque = deque(maxlen=self.window_size)
        self.is_armed: bool = True
        self.locked_char: Optional[str] = None
        self.neutral_frame_count: int = 0
        self.last_stable_candidate: Optional[str] = None
        self.last_stable_score: float = 0.0

    def reset(self):
        """Reset internal history and re-arm the filter."""
        self.window.clear()
        self.is_armed = True
        self.locked_char = None
        self.neutral_frame_count = 0
        self.last_stable_candidate = None
        self.last_stable_score = 0.0

    def update(self, result: PredictionResult) -> Tuple[Optional[str], float, str]:
        """Update filter with a new frame prediction.

        Returns:
            Tuple of (proposed_character, average_score, state_status)
            where state_status is one of:
            - "STANDBY": No hand in view
            - "UNCERTAIN": Hand in view but low score / unstable
            - "STABILIZING": Candidate forming in window (e.g., 2/5 or 3/5)
            - "STABLE": 4/5 agreement reached, candidate ready
            - "LOCKED": Sustained pose held after commitment (preventing duplicate spams)
        """
        # Case 1: No hand or invalid input -> Triggers neutral re-arm progression
        if not result.is_valid or result.status in ("NO_HAND", "INVALID_INPUT"):
            self.neutral_frame_count += 1
            # Do NOT inject into agreement window
            if self.neutral_frame_count >= self.neutral_cooldown:
                self.is_armed = True
                self.locked_char = None
                self.window.clear()
            self.last_stable_candidate = None
            self.last_stable_score = 0.0
            return None, 0.0, "STANDBY"

        # Case 2: Low confidence frame
        if not result.is_confident or result.label is None:
            self.neutral_frame_count += 1
            if self.neutral_frame_count >= self.neutral_cooldown:
                self.is_armed = True
                self.locked_char = None
            # Append None to window to degrade stale consensus
            self.window.append(None)
            self.last_stable_candidate = None
            self.last_stable_score = 0.0
            return None, 0.0, "UNCERTAIN"

        # Case 3: Valid, confident prediction
        self.neutral_frame_count = 0
        self.window.append((result.label, result.score))

        # Check frequency of each character in window
        counts: Dict[str, int] = {}
        score_sums: Dict[str, float] = {}
        for entry in self.window:
            if entry is not None:
                lbl, sc = entry
                counts[lbl] = counts.get(lbl, 0) + 1
                score_sums[lbl] = score_sums.get(lbl, 0.0) + sc

        # Find dominant character
        dominant_char = None
        dominant_count = 0
        for lbl, count in counts.items():
            if count > dominant_count:
                dominant_count = count
                dominant_char = lbl

        # Check if 4 out of 5 agreement reached
        if dominant_char is not None and dominant_count >= self.agreement_threshold:
            avg_score = score_sums[dominant_char] / dominant_count

            # Sustained pose check
            if not self.is_armed and dominant_char == self.locked_char:
                return dominant_char, avg_score, "LOCKED"

            self.last_stable_candidate = dominant_char
            self.last_stable_score = avg_score
            return dominant_char, avg_score, "STABLE"

        # Candidate is stabilizing
        self.last_stable_candidate = None
        self.last_stable_score = 0.0
        return None, 0.0, "STABILIZING"

    def commit_character(self, character: str):
        """Mark character as committed, locking sustained duplicates until re-armed."""
        self.locked_char = character
        self.is_armed = False


# ---------------------------------------------------------------------------
# Character Accumulator (Part 7)
# ---------------------------------------------------------------------------

class CharacterAccumulator:
    """Manages constructed fingerspelled text, edits, and manual confirmations."""

    def __init__(self, predictor: Optional[AlphabetPredictor] = None):
        self.predictor = predictor if predictor is not None else AlphabetPredictor()
        self.consensus_filter = AlphabetConsensusFilter()

        # Phase 2 Fingerspelling Word Decoder
        from SignBridgeAI.src.inference.fingerspelling import FingerspellingWordDecoder
        self.word_decoder = FingerspellingWordDecoder()

        self.text: str = ""
        self.history: List[Dict[str, Any]] = []
        self.is_paused: bool = False

        # Current live state
        self.current_candidate: Optional[str] = None
        self.current_score: float = 0.0
        self.top3_suggestions: List[Tuple[str, float]] = []
        self.status: str = "STANDBY"
        self.reason: Optional[str] = None

        # Continuous auto-commit dwell settings
        self.enable_auto_commit: bool = False
        self.dwell_frames_required: int = 10
        self.dwell_counter: int = 0

    def pause(self):
        """Pause frame processing without clearing text buffer."""
        self.is_paused = True

    def resume(self):
        """Resume frame processing."""
        self.is_paused = False

    def reset_text(self):
        """Clear all constructed text and history."""
        self.text = ""
        self.history.clear()
        self.consensus_filter.reset()
        self.word_decoder.clear_all()
        self.current_candidate = None
        self.current_score = 0.0
        self.top3_suggestions = []
        self.status = "STANDBY"
        self.reason = None

    def add_character(self, char: str, score: float = 1.0, source: str = "manual"):
        """Append character to the constructed text buffer."""
        cleaned = str(char).strip()
        if not cleaned:
            return

        self.text += cleaned
        self.consensus_filter.commit_character(cleaned)
        t_now = time.time()
        if source == "manual":
            self.word_decoder.is_armed_for_repeat = True
        self.word_decoder.add_letter(
            cleaned,
            confidence=float(score),
            start_time=max(0.0, t_now - 0.5),
            end_time=t_now,
            source=source,
        )

        self.history.append({
            "timestamp": time.strftime("%H:%M:%S"),
            "character": cleaned,
            "score": round(float(score), 4),
            "source": source,
            "resulting_text": self.text,
        })

    def add_space(self):
        """Append space between words."""
        if self.text and not self.text.endswith(" "):
            self.text += " "
            self.consensus_filter.reset()
            self.word_decoder.commit_word()

    def backspace(self):
        """Delete last character."""
        if self.text:
            self.text = self.text[:-1]
            self.consensus_filter.reset()
            self.word_decoder.backspace()

    def confirm_current_candidate(self) -> bool:
        """Confirm the current STABLE character candidate into text buffer."""
        if (
            self.current_candidate
            and self.status == "STABLE"
            and self.consensus_filter.is_armed
        ):
            self.add_character(
                self.current_candidate,
                score=self.current_score,
                source="live_consensus",
            )
            return True
        return False

    def rearm_repeat(self):
        """Explicitly re-arm consensus lock so a repeated character can be committed deliberately."""
        self.consensus_filter.is_armed = True
        self.consensus_filter.locked_char = None

    def confirm_dynamic_candidate(self, char: str, score: float = 1.0) -> bool:
        """Confirm an experimental dynamic J/Z suggestion into text buffer."""
        if char in ("J", "Z"):
            self.add_character(char, score=score, source="dynamic_dtw_manual")
            return True
        return False

    def process_frame(
        self,
        features: Union[np.ndarray, List[float]],
        presence_mask: Optional[Union[np.ndarray, List[float]]] = None,
        threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Process a single incoming frame and update live candidate state.

        Returns state snapshot dictionary for UI rendering.
        """
        if self.is_paused:
            self.status = "PAUSED"
            self.current_candidate = None
            self.current_score = 0.0
            self.top3_suggestions = []
            return {
                "status": "PAUSED",
                "candidate": None,
                "score": 0.0,
                "top3": [],
                "text": self.text,
                "is_armed": self.consensus_filter.is_armed,
                "is_confident": False,
                "reason": "Inference is paused by user.",
            }

        pred_res = self.predictor.predict_static(
            features=features,
            presence_mask=presence_mask,
            threshold=threshold,
        )

        cand, sc, filter_status = self.consensus_filter.update(pred_res)

        # Continuous auto-commit on dwell/hold
        auto_committed = False
        if self.enable_auto_commit and filter_status == "STABLE" and cand:
            self.dwell_counter += 1
            if self.dwell_counter >= self.dwell_frames_required and self.consensus_filter.is_armed:
                self.confirm_current_candidate()
                auto_committed = True
                self.dwell_counter = 0
        elif filter_status != "STABLE":
            self.dwell_counter = 0

        # Update pause segmentation in word decoder ONLY when hands-free auto-commit is active;
        # in explicit user-control mode, temporary tracking loss must never alter the buffer.
        t_now = time.time()
        word_tok = None
        if self.enable_auto_commit:
            word_tok = self.word_decoder.update_motion_and_presence(
                hands_present=pred_res.is_valid,
                motion_energy=(0.02 if pred_res.is_valid else 0.0),
                timestamp_sec=t_now,
            )
            if word_tok is not None:
                if self.text and not self.text.endswith(" "):
                    self.text += " "

        self.current_candidate = cand
        self.current_score = sc if cand else (pred_res.score if pred_res.is_valid else 0.0)
        self.top3_suggestions = pred_res.top3
        self.status = filter_status if pred_res.is_valid else pred_res.status
        self.reason = pred_res.reason

        return {
            "status": self.status,
            "candidate": self.current_candidate,
            "raw_candidate": pred_res.label if pred_res.is_valid else None,
            "hand_detected": pred_res.is_valid,
            "score": round(self.current_score, 4),
            "top3": [(lbl, round(s, 4)) for lbl, s in self.top3_suggestions],
            "text": self.text,
            "is_armed": self.consensus_filter.is_armed,
            "is_confident": pred_res.is_confident,
            "reason": self.reason,
            "auto_committed": auto_committed,
            "current_word": self.word_decoder.current_word_str,
            "committed_words": self.word_decoder.committed_words_list,
            "word_completed": word_tok.label if word_tok else None,
        }


# ---------------------------------------------------------------------------
# Coupled Alphabet Engine Factory (Step 2C Guarded Runtime Integration)
# ---------------------------------------------------------------------------

def create_alphabet_engine(
    mode: Optional[str] = None,
    default_threshold: float = AlphabetPredictor.DEFAULT_THRESHOLD,
    device: Optional[str] = None,
    fallback_on_missing_candidate: bool = True,
    extractor: Optional[Any] = None,
) -> Tuple[AlphabetPredictor, Any, CharacterAccumulator, Dict[str, Any]]:
    """Safe, coupled factory that constructs a matched (Predictor, Extractor, Accumulator) triad.

    Guarantees that the feature extractor always matches the model checkpoint:
    - Mode 'baseline': baseline feature extractor + baseline checkpoint
    - Mode 'canonical': canonical feature extractor + candidate checkpoint
    Never mixes baseline preprocessing with canonical weights or vice versa.

    Args:
        mode: Runtime mode ('baseline' or 'canonical'). Defaults to environment or 'baseline'.
        default_threshold: Confidence threshold for predictions.
        device: Torch device string (optional).
        fallback_on_missing_candidate: If True, falls back safely to baseline if candidate is missing.
        extractor: Optional existing AlphabetFeatureExtractor instance to reuse.

    Returns:
        Tuple of (predictor, extractor, accumulator, metadata_dict).
    """
    from SignBridgeAI.src.features.extract_alphabet_features import AlphabetFeatureExtractor

    target_mode = (mode or get_alphabet_runtime_mode()).strip().lower()
    if target_mode not in SUPPORTED_ALPHABET_MODES:
        target_mode = DEFAULT_ALPHABET_MODE

    meta: Dict[str, Any] = {
        "requested_mode": target_mode,
        "active_mode": target_mode,
        "fallback_occurred": False,
        "warning": None,
    }

    try:
        predictor = AlphabetPredictor(
            mode=target_mode,
            default_threshold=default_threshold,
            device=device,
        )
        if extractor is not None:
            extractor.canonicalization_mode = predictor.canonicalization_mode
        else:
            extractor = AlphabetFeatureExtractor(
                canonicalization_mode=predictor.canonicalization_mode,
            )
    except FileNotFoundError as e:
        if target_mode == ALPHABET_MODE_CANONICAL and fallback_on_missing_candidate:
            meta["active_mode"] = ALPHABET_MODE_BASELINE
            meta["fallback_occurred"] = True
            meta["warning"] = (
                f"Candidate canonical checkpoint not found ({e}). "
                "Fell back safely to baseline mode."
            )
            predictor = AlphabetPredictor(
                mode=ALPHABET_MODE_BASELINE,
                default_threshold=default_threshold,
                device=device,
            )
            if extractor is not None:
                extractor.canonicalization_mode = "baseline"
            else:
                extractor = AlphabetFeatureExtractor(
                    canonicalization_mode="baseline",
                )
        else:
            raise

    accumulator = CharacterAccumulator(predictor)
    meta["checkpoint_path"] = str(predictor.checkpoint_path)
    meta["canonicalization_mode"] = predictor.canonicalization_mode

    return predictor, extractor, accumulator, meta

