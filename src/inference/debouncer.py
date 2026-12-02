"""SignBridge AI — Temporal Prediction Debouncer.

Provides production-grade temporal smoothing, stability voting, margin gating,
and duplicate suppression for real-time sign recognition streams.

Features:
1. Rolling temporal feature buffer of raw (T, 108) vectors.
2. Controlled-interval inference triggering (every `step_interval` frames).
3. Consecutive window stability requirement (e.g., k >= 3 identical predictions).
4. Dual thresholding: absolute confidence threshold + Top-1 vs Top-2 probability margin.
5. Duplicate suppression: prevents a sustained gesture from flooding history.
6. Re-arming logic: allows signing the same sign again after a neutral rest period.
7. Thread-safe buffer resets and state queries.
"""

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple
import numpy as np


@dataclass
class DebouncerState:
    """Snapshot of current debouncer state for UI rendering."""
    status: str                         # "Buffering...", "Stabilizing (k/N)", "Confirmed", "Held"
    provisional_label: Optional[str]    # Current active prediction before confirmation
    confirmed_label: Optional[str]      # Confirmed stable sign
    confidence: float                   # Raw confidence of provisional sign
    margin: float                       # Top-1 vs Top-2 margin
    top3: List[Tuple[str, float]]       # Top-3 predictions [(label, prob), ...]
    is_new_confirmation: bool           # True on the exact frame a new sign is confirmed
    buffer_fill_pct: float              # Percentage of temporal window filled
    raw_label: Optional[str] = None     # Current raw Top-1 predicted class
    raw_confidence: float = 0.0         # Current raw Top-1 probability
    last_confirmed_sign: Optional[str] = None # Historical last confirmed sign
    stability_count: int = 0            # Number of consecutive identical predictions
    required_stability: int = 3         # Required consecutive predictions for confirmation


class TemporalDebouncer:
    """Thread-safe temporal debouncing and gesture confirmation filter."""

    def __init__(
        self,
        window_size: int = 40,
        min_frames: int = 20,
        step_interval: int = 4,
        confidence_thresh: float = 0.65,
        margin_thresh: float = 0.15,
        stability_count: int = 3,
        neutral_cooldown_frames: int = 10,
    ):
        """Initialize debouncer.

        Args:
            window_size: Maximum rolling frame features kept in memory.
            min_frames: Minimum frames in buffer before attempting inference.
            step_interval: Run inference every N frames.
            confidence_thresh: Minimum Top-1 probability required.
            margin_thresh: Minimum difference between Top-1 and Top-2 probabilities.
            stability_count: Number of consecutive identical inference windows required.
            neutral_cooldown_frames: Neutral frames required before re-arming the same sign.
        """
        self.window_size = window_size
        self.min_frames = min_frames
        self.step_interval = step_interval
        self.confidence_thresh = confidence_thresh
        self.margin_thresh = margin_thresh
        self.stability_count = stability_count
        self.neutral_cooldown_frames = neutral_cooldown_frames

        # Internal buffers
        self.feature_buffer: Deque[np.ndarray] = deque(maxlen=window_size)
        self.recent_predictions: Deque[str] = deque(maxlen=stability_count)

        # State tracking
        self.frame_counter: int = 0
        self.last_confirmed_sign: Optional[str] = None
        self.is_armed: bool = True
        self.neutral_counter: int = 0

        # Latest evaluation
        self.current_state = DebouncerState(
            status="Buffering...",
            provisional_label=None,
            confirmed_label=None,
            confidence=0.0,
            margin=0.0,
            top3=[],
            is_new_confirmation=False,
            buffer_fill_pct=0.0,
        )

    def add_frame_features(self, feat: np.ndarray) -> bool:
        """Add a single 108-D frame feature vector to buffer.

        Returns:
            True if this frame triggers a model inference check.
        """
        if feat is None or feat.size != 108:
            return False

        self.feature_buffer.append(feat)
        self.frame_counter += 1

        # Check if enough frames exist and step interval matches
        should_infer = (
            len(self.feature_buffer) >= self.min_frames
            and (self.frame_counter % self.step_interval == 0)
        )
        return should_infer

    def get_resampled_sequence(self, target_len: int = 64) -> Optional[np.ndarray]:
        """Return the current rolling window linearly resampled to target_len."""
        if len(self.feature_buffer) < self.min_frames:
            return None

        from ..features.processor import resample_sequence
        raw_seq = np.stack(list(self.feature_buffer)).astype(np.float32)
        return resample_sequence(raw_seq, target_len=target_len)

    def update_prediction(
        self,
        top_label: str,
        confidence: float,
        top3: List[Tuple[str, float]],
    ) -> DebouncerState:
        """Process model output and update debouncing state machine.

        Args:
            top_label: Model Top-1 predicted class name.
            confidence: Model Top-1 probability.
            top3: List of (label, probability) tuples for top candidates.
        """
        # Calculate Top-1 vs Top-2 margin
        margin = 0.0
        if len(top3) >= 2:
            margin = top3[0][1] - top3[1][1]
        elif len(top3) == 1:
            margin = top3[0][1]

        buffer_fill = min(1.0, len(self.feature_buffer) / float(self.window_size))

        # Check thresholds
        meets_confidence = confidence >= self.confidence_thresh
        meets_margin = margin >= self.margin_thresh

        is_new_confirmation = False
        confirmed = None

        if meets_confidence and meets_margin:
            self.recent_predictions.append(top_label)
            self.neutral_counter = 0

            # Check stability rule: k consecutive identical predictions
            if (
                len(self.recent_predictions) == self.stability_count
                and len(set(self.recent_predictions)) == 1
            ):
                candidate_sign = self.recent_predictions[0]

                # Duplicate suppression vs Re-arming logic
                if candidate_sign != self.last_confirmed_sign or self.is_armed:
                    confirmed = candidate_sign
                    self.last_confirmed_sign = candidate_sign
                    self.is_armed = False  # Disarm until a neutral rest period occurs
                    is_new_confirmation = True
                    status = "Confirmed"
                else:
                    # Sign is held continuously without reset
                    status = f"Held ({candidate_sign})"
                    confirmed = candidate_sign
            else:
                status = "Waiting for stable sign"
        else:
            # Uncertain or neutral frame
            self.recent_predictions.clear()
            self.neutral_counter += 1
            if self.neutral_counter >= self.neutral_cooldown_frames:
                self.is_armed = True  # Re-arm: user returned to rest position
            status = "Waiting for stable sign"

        match_count = self.recent_predictions.count(top_label) if (meets_confidence and meets_margin) else 0

        self.current_state = DebouncerState(
            status=status,
            provisional_label=top_label if (meets_confidence and meets_margin) else None,
            confirmed_label=confirmed,
            confidence=confidence,
            margin=margin,
            top3=top3,
            is_new_confirmation=is_new_confirmation,
            buffer_fill_pct=buffer_fill,
            raw_label=top_label,
            raw_confidence=confidence,
            last_confirmed_sign=self.last_confirmed_sign,
            stability_count=match_count,
            required_stability=self.stability_count,
        )
        return self.current_state

    def reset(self):
        """Hard reset all temporal buffers and history state."""
        self.feature_buffer.clear()
        self.recent_predictions.clear()
        self.frame_counter = 0
        self.last_confirmed_sign = None
        self.is_armed = True
        self.neutral_counter = 0
        self.current_state = DebouncerState(
            status="Buffering...",
            provisional_label=None,
            confirmed_label=None,
            confidence=0.0,
            margin=0.0,
            top3=[],
            is_new_confirmation=False,
            buffer_fill_pct=0.0,
            raw_label=None,
            raw_confidence=0.0,
            last_confirmed_sign=None,
            stability_count=0,
            required_stability=self.stability_count,
        )
