"""SignBridge AI — Continuous Recognition & Temporal Segmentation Subsystem.

Implements the P1 modular continuous recognition pipeline:
1. Temporal Buffering: Bounded rolling window of ordered frame features with monotonic timestamps.
2. Sign Start / End Segmentation: Physically grounded event detection using hand presence,
   movement energy (wrist/hand velocity), rest pose detection, and dropout glitch tolerance.
3. Prediction Stabilization: Consecutive window voting, confidence/margin gating,
   and duplicate suppression with re-arming for legitimate repeated signs.
4. Stable Recognized-Token Sequence: Standardized RecognizedToken data structures and TokenSequence
   accumulator acting as the clean interface for future fingerspelling decoders and translation.
5. Unified Webcam & Upload Processing: Identical segmentation and inference logic across both input streams.

Tracking Scope: Strictly hands (21 landmarks x 2) and upper-body pose (shoulders, elbows, wrists).
No facial tracking, no Face Mesh.
"""

from collections import deque
from dataclasses import dataclass, field, asdict
from pathlib import Path
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from SignBridgeAI.src.features.processor import FEATURE_DIM, resample_sequence
from SignBridgeAI.src.alphabet.labels import (
    is_static_class,
    is_dynamic_class,
    canonicalize_label,
)


# ==============================================================================
# 1. CONFIGURATION & TOKEN DATA STRUCTURES
# ==============================================================================

@dataclass
class ContinuousConfig:
    """Configuration for temporal buffering, prediction stabilization, and segmentation."""
    # Temporal Buffering
    window_size: int = 40               # Maximum rolling frames in buffer
    min_frames: int = 20                # Minimum frames before attempting sequence inference
    step_interval: int = 4              # Inference evaluation stride (every N frames)
    seq_len: int = 64                   # Sequence length expected by BiLSTM model

    # Stabilization & Gating
    confidence_thresh: float = 0.65     # Minimum Top-1 confidence required
    margin_thresh: float = 0.15         # Minimum Top-1 vs Top-2 probability margin
    stability_count: int = 3            # Consecutive window evaluations required for confirmation

    # Sign Segmentation & Motion Energy
    motion_energy_thresh: float = 0.012 # L2 velocity threshold distinguishing motion from rest
    inactivity_cooldown_frames: int = 8 # Consecutive neutral frames to declare sign end
    dropout_tolerance_frames: int = 3   # Brief tracking glitch frames tolerated without splitting sign
    auto_commit_dwell_frames: int = 12  # Consecutive stable frames to auto-commit alphabet signs


@dataclass
class RecognizedToken:
    """Discrete, standardized sign recognition event produced by the continuous pipeline."""
    label: str
    confidence: float
    start_time: float                   # In seconds from stream or video start
    end_time: float                     # In seconds from stream or video start
    source: str                         # "word_sign" | "alphabet" | "numeral" | "dynamic_letter"
    status: str = "CONFIRMED"           # "CONFIRMED" | "PROVISIONAL" | "HELD"
    top3: List[Tuple[str, float]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return max(0.0, self.end_time - self.start_time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "confidence": round(float(self.confidence), 4),
            "start_time": round(float(self.start_time), 3),
            "end_time": round(float(self.end_time), 3),
            "duration": round(float(self.duration), 3),
            "source": self.source,
            "status": self.status,
            "top3": [(lbl, round(float(sc), 4)) for lbl, sc in self.top3],
            "metadata": self.metadata,
        }


class TokenSequence:
    """Thread-safe, chronologically ordered sequence of recognized sign tokens."""

    def __init__(self):
        self._tokens: List[RecognizedToken] = []
        self._lock = threading.Lock()

    def append(self, token: RecognizedToken) -> None:
        with self._lock:
            self._tokens.append(token)

    def get_tokens(self) -> List[RecognizedToken]:
        with self._lock:
            return list(self._tokens)

    def get_labels(self) -> List[str]:
        with self._lock:
            return [t.label for t in self._tokens]

    def delete_last(self) -> Optional[RecognizedToken]:
        with self._lock:
            if self._tokens:
                return self._tokens.pop()
            return None

    def clear(self) -> None:
        with self._lock:
            self._tokens.clear()

    def to_dict_list(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [t.to_dict() for t in self._tokens]

    def __len__(self) -> int:
        with self._lock:
            return len(self._tokens)

    def __getitem__(self, idx: int) -> RecognizedToken:
        with self._lock:
            return self._tokens[idx]

    def __repr__(self) -> str:
        with self._lock:
            labels = " -> ".join([t.label for t in self._tokens])
            return f"TokenSequence([{labels}])"


# ==============================================================================
# 2. SIGN EVENT SEGMENTER & MOTION DETECTOR
# ==============================================================================

class SignEventSegmenter:
    """State machine detecting the start, active execution, and end of signing events.

    Uses hand presence, wrist/hand motion velocity, upper-body pose context,
    and dropout tolerance to cleanly segment continuous gestures.
    """

    STATE_IDLE = "IDLE"           # Hands at rest / neutral pose
    STATE_SIGNING = "SIGNING"     # Hands active in signing space, motion developing
    STATE_STABILIZED = "STABILIZED" # Prediction confirmed stable by model
    STATE_HELD = "HELD"           # Pose sustained continuously without reset
    STATE_COOLDOWN = "COOLDOWN"   # Transitioning towards rest or next sign

    def __init__(self, config: Optional[ContinuousConfig] = None):
        self.cfg = config or ContinuousConfig()

        self.state: str = self.STATE_IDLE
        self.current_event_start_time: float = 0.0
        self.last_active_time: float = 0.0
        self.neutral_frames: int = 0
        self.dropout_frames: int = 0

        # Motion tracking
        self.prev_feature: Optional[np.ndarray] = None
        self.motion_energy: float = 0.0

        # Confirmation & duplicate gating
        self.confirmed_candidate: Optional[str] = None
        self.confirmed_confidence: float = 0.0
        self.confirmed_top3: List[Tuple[str, float]] = []
        self.last_emitted_sign: Optional[str] = None
        self.is_armed: bool = True

    def compute_motion_energy(self, current_feat: np.ndarray) -> Tuple[bool, float]:
        """Compute motion energy and hand presence from feature vector.

        Supports both 108-D (Phase 1) and 128-D (Phase 2) layouts.
        """
        if current_feat is None:
            return False, 0.0

        feat = np.asarray(current_feat, dtype=np.float32)

        # Check hand presence
        if feat.size == 108:
            # 108-D layout: [Pose: 0..23 | Left Hand: 24..65 | Right Hand: 66..107]
            hands_present = bool(np.any(feat[24:108] != 0.0))
            active_slice = feat[24:108]
        elif feat.size == 128:
            # 128-D layout: [Left Hand: 0..62 | Right Hand: 63..125 | Mask: 126..127]
            hands_present = bool(feat[126] > 0.5 or feat[127] > 0.5)
            active_slice = feat[0:126]
        else:
            hands_present = bool(np.any(feat != 0.0))
            active_slice = feat

        # Compute velocity (mean absolute difference on active landmarks)
        energy = 0.0
        if self.prev_feature is not None and self.prev_feature.shape == feat.shape:
            prev_slice = (
                self.prev_feature[24:108] if feat.size == 108
                else (self.prev_feature[0:126] if feat.size == 128 else self.prev_feature)
            )
            energy = float(np.mean(np.abs(active_slice - prev_slice)))

        self.prev_feature = feat.copy()
        self.motion_energy = energy
        return hands_present, energy

    def update_frame(
        self,
        feat: np.ndarray,
        timestamp_sec: float,
    ) -> Tuple[str, Optional[RecognizedToken]]:
        """Update segmentation state machine for a single incoming frame.

        Returns:
            Tuple of (current_state, newly_emitted_token_or_None).
        """
        hands_present, energy = self.compute_motion_energy(feat)
        emitted_token: Optional[RecognizedToken] = None

        is_moving_or_active = hands_present and (energy >= self.cfg.motion_energy_thresh or self.state == self.STATE_SIGNING)

        # -------------------------------------------------------------------
        # 1. State: IDLE / REST
        # -------------------------------------------------------------------
        if self.state == self.STATE_IDLE:
            if hands_present:
                self.state = self.STATE_SIGNING
                self.current_event_start_time = timestamp_sec
                self.last_active_time = timestamp_sec
                self.neutral_frames = 0
                self.dropout_frames = 0

        # -------------------------------------------------------------------
        # 2. State: SIGNING
        # -------------------------------------------------------------------
        elif self.state == self.STATE_SIGNING:
            if hands_present:
                self.last_active_time = timestamp_sec
                self.dropout_frames = 0
            else:
                self.dropout_frames += 1
                # If hands absent beyond dropout tolerance, transition back to idle
                if self.dropout_frames > self.cfg.dropout_tolerance_frames:
                    self.state = self.STATE_IDLE
                    self.neutral_frames = 0

        # -------------------------------------------------------------------
        # 3. State: STABILIZED or HELD
        # -------------------------------------------------------------------
        elif self.state in (self.STATE_STABILIZED, self.STATE_HELD):
            if not hands_present or energy < (self.cfg.motion_energy_thresh * 0.5):
                self.neutral_frames += 1
                # Check if neutral rest period marks the completion of the signing event
                if self.neutral_frames >= self.cfg.inactivity_cooldown_frames:
                    # Finalize and emit token if armed
                    if self.is_armed and self.confirmed_candidate:
                        emitted_token = RecognizedToken(
                            label=self.confirmed_candidate,
                            confidence=self.confirmed_confidence,
                            start_time=self.current_event_start_time,
                            end_time=self.last_active_time,
                            source="word_sign" if feat.size == 108 else "alphabet",
                            status="CONFIRMED",
                            top3=self.confirmed_top3,
                        )
                        self.last_emitted_sign = self.confirmed_candidate
                        self.is_armed = False

                    self.state = self.STATE_IDLE
                    self.confirmed_candidate = None
                    self.neutral_frames = 0
                    self.is_armed = True
            else:
                self.last_active_time = timestamp_sec
                self.neutral_frames = 0

        # -------------------------------------------------------------------
        # Re-arming logic: allow signing the same sign again after a rest period
        # -------------------------------------------------------------------
        if not hands_present:
            self.neutral_frames += 1
            if self.neutral_frames >= self.cfg.inactivity_cooldown_frames:
                self.is_armed = True
                self.state = self.STATE_IDLE

        return self.state, emitted_token

    def notify_model_stabilized(
        self,
        label: str,
        confidence: float,
        top3: List[Tuple[str, float]],
        timestamp_sec: float,
        source: str = "word_sign",
    ) -> Optional[RecognizedToken]:
        """Notify segmenter that the model has confirmed a stable prediction candidate."""
        emitted_token: Optional[RecognizedToken] = None

        # Case A: Brand new sign distinct from the currently confirmed sign
        if self.confirmed_candidate is not None and label != self.confirmed_candidate:
            # If previous candidate was not yet emitted, emit it
            if self.is_armed and self.confirmed_candidate and self.confirmed_candidate != self.last_emitted_sign:
                emitted_token = RecognizedToken(
                    label=self.confirmed_candidate,
                    confidence=self.confirmed_confidence,
                    start_time=self.current_event_start_time,
                    end_time=timestamp_sec,
                    source=source,
                    status="CONFIRMED",
                    top3=self.confirmed_top3,
                )
                self.last_emitted_sign = self.confirmed_candidate

            # Begin and emit the new sign
            self.current_event_start_time = timestamp_sec
            self.confirmed_candidate = label
            self.confirmed_confidence = confidence
            self.confirmed_top3 = top3
            self.last_active_time = timestamp_sec
            self.state = self.STATE_HELD
            self.is_armed = False

            new_token = RecognizedToken(
                label=label,
                confidence=confidence,
                start_time=timestamp_sec,
                end_time=timestamp_sec,
                source=source,
                status="CONFIRMED",
                top3=top3,
            )
            self.last_emitted_sign = label
            return new_token

        # Case B: First stabilization of a sign
        self.confirmed_candidate = label
        self.confirmed_confidence = confidence
        self.confirmed_top3 = top3
        self.last_active_time = timestamp_sec

        if self.is_armed and (label != self.last_emitted_sign or self.state == self.STATE_SIGNING):
            # Emit token on first stable confirmation
            emitted_token = RecognizedToken(
                label=label,
                confidence=confidence,
                start_time=self.current_event_start_time,
                end_time=timestamp_sec,
                source=source,
                status="CONFIRMED",
                top3=top3,
            )
            self.last_emitted_sign = label
            self.is_armed = False
            self.state = self.STATE_HELD
        else:
            self.state = self.STATE_HELD

        return emitted_token

    def reset(self) -> None:
        """Reset segmenter to initial neutral state."""
        self.state = self.STATE_IDLE
        self.current_event_start_time = 0.0
        self.last_active_time = 0.0
        self.neutral_frames = 0
        self.dropout_frames = 0
        self.prev_feature = None
        self.motion_energy = 0.0
        self.confirmed_candidate = None
        self.confirmed_confidence = 0.0
        self.confirmed_top3.clear()
        self.last_emitted_sign = None
        self.is_armed = True


# ==============================================================================
# 3. CONTINUOUS STREAM RECOGNIZER
# ==============================================================================

@dataclass
class ContinuousFrameResult:
    """Evaluation snapshot for a single video frame."""
    status: str                         # "IDLE", "SIGNING", "STABILIZING", "CONFIRMED", "HELD"
    active_token: Optional[RecognizedToken] # Current active or candidate token
    emitted_token: Optional[RecognizedToken]# Token emitted on this frame (if any)
    confidence: float
    margin: float
    top3: List[Tuple[str, float]]
    motion_energy: float
    hands_present: bool
    buffer_fill_pct: float
    all_tokens: List[RecognizedToken]
    raw_label: Optional[str] = None
    raw_confidence: float = 0.0
    current_word: str = ""
    full_text: str = ""
    committed_words: List[str] = field(default_factory=list)


@dataclass
class ContinuousVideoResult:
    """Complete summary of a continuous video analysis."""
    tokens: List[RecognizedToken]
    total_frames: int
    duration_sec: float
    fps: float
    summary_text: str
    metadata: Dict[str, Any]
    translated_text: str = ""


class ContinuousStreamRecognizer:
    """Unified continuous sign recognition engine for live webcam and uploaded video.

    Operates in either 'word_signs' mode (Phase 1 BiLSTM + Attention on 108-D)
    or 'alphabet' mode (Phase 2 AlphabetMLP on 128-D).
    """

    def __init__(
        self,
        mode: str = "word_signs",
        word_recognizer: Optional[Any] = None,
        alphabet_predictor: Optional[Any] = None,
        alphabet_extractor: Optional[Any] = None,
        config: Optional[ContinuousConfig] = None,
    ):
        self.mode = mode.strip().lower()
        self.cfg = config or ContinuousConfig()

        self.word_recognizer = word_recognizer
        self.alphabet_predictor = alphabet_predictor
        self.alphabet_extractor = alphabet_extractor

        # Internal state
        self.segmenter = SignEventSegmenter(self.cfg)
        self.token_sequence = TokenSequence()

        # Phase 2 Fingerspelling Word Decoder
        from SignBridgeAI.src.inference.fingerspelling import FingerspellingWordDecoder
        self.fingerspelling_decoder = FingerspellingWordDecoder()

        # Rolling temporal buffer: deque of (timestamp_sec, feature_vector)
        self.feature_buffer: Deque[Tuple[float, np.ndarray]] = deque(maxlen=self.cfg.window_size)
        self.recent_predictions: Deque[str] = deque(maxlen=self.cfg.stability_count)

        self.frame_counter: int = 0
        self.start_wall_time: float = time.time()

    def set_mode(self, mode: str) -> None:
        """Switch recognition mode ('word_signs' or 'alphabet')."""
        norm_mode = mode.strip().lower()
        if norm_mode != self.mode:
            self.mode = norm_mode
            self.reset()

    def reset(self) -> None:
        """Reset temporal buffers and state without wiping the token sequence."""
        self.feature_buffer.clear()
        self.recent_predictions.clear()
        self.segmenter.reset()
        self.fingerspelling_decoder.clear_current_word()
        self.frame_counter = 0

    def clear_sequence(self) -> None:
        """Clear both temporal buffers and token sequence."""
        self.reset()
        self.token_sequence.clear()
        self.fingerspelling_decoder.clear_all()

    def process_feature(
        self,
        feature_vector: np.ndarray,
        timestamp_sec: Optional[float] = None,
        presence_mask: Optional[np.ndarray] = None,
    ) -> ContinuousFrameResult:
        """Core frame processing logic receiving pre-extracted features.

        Enables testing and stream processing with zero MediaPipe C++ overhead.
        """
        if timestamp_sec is None:
            timestamp_sec = time.time() - self.start_wall_time

        self.frame_counter += 1
        t_sec = float(timestamp_sec)

        # 1. Update Segmenter state
        seg_state, seg_emitted = self.segmenter.update_frame(feature_vector, t_sec)

        # 2. Append to temporal buffer
        self.feature_buffer.append((t_sec, feature_vector.astype(np.float32)))

        emitted_token: Optional[RecognizedToken] = seg_emitted
        active_token: Optional[RecognizedToken] = None
        raw_label: Optional[str] = None
        raw_conf: float = 0.0
        top3: List[Tuple[str, float]] = []
        margin: float = 0.0

        # -------------------------------------------------------------------
        # BRANCH A: WORD SIGNS (PHASE 1 - BiLSTM + Attention)
        # -------------------------------------------------------------------
        if self.mode == "word_signs" and self.word_recognizer is not None:
            buffer_len = len(self.feature_buffer)
            should_infer = (
                buffer_len >= self.cfg.min_frames
                and (self.frame_counter % self.cfg.step_interval == 0)
            )

            if should_infer:
                # Resample rolling window features to model's fixed target length (64)
                raw_feats = np.stack([feat for _, feat in self.feature_buffer]).astype(np.float32)
                resampled = resample_sequence(raw_feats, target_len=self.cfg.seq_len)

                tensor_in = (
                    torch.from_numpy(resampled)
                    .unsqueeze(0)
                    .to(self.word_recognizer.device)
                )

                with torch.inference_mode():
                    logits, _ = self.word_recognizer.model(tensor_in, return_attention=False)
                    probs = F.softmax(logits, dim=-1).squeeze(0)

                top_p, top_i = torch.max(probs, dim=-1)
                raw_label = self.word_recognizer.class_map.get(int(top_i.item()), "Unknown")
                raw_conf = float(top_p.item())

                topk_p, topk_i = torch.topk(probs, min(3, self.word_recognizer.num_classes))
                top3 = [
                    (self.word_recognizer.class_map.get(int(i), f"Class {i}"), float(p))
                    for p, i in zip(topk_p, topk_i)
                ]
                margin = (top3[0][1] - top3[1][1]) if len(top3) >= 2 else top3[0][1]

                # Check thresholds
                meets_conf = raw_conf >= self.cfg.confidence_thresh
                meets_margin = margin >= self.cfg.margin_thresh

                if meets_conf and meets_margin:
                    self.recent_predictions.append(raw_label)
                    # Stability rule: k consecutive identical predictions
                    if (
                        len(self.recent_predictions) == self.cfg.stability_count
                        and len(set(self.recent_predictions)) == 1
                    ):
                        new_tok = self.segmenter.notify_model_stabilized(
                            label=raw_label,
                            confidence=raw_conf,
                            top3=top3,
                            timestamp_sec=t_sec,
                            source="word_sign",
                        )
                        if new_tok is not None:
                            emitted_token = new_tok
                            self.token_sequence.append(emitted_token)
                else:
                    self.recent_predictions.clear()

        # -------------------------------------------------------------------
        # BRANCH B: ALPHABET & NUMERALS (PHASE 2 - AlphabetMLP)
        # -------------------------------------------------------------------
        elif self.mode == "alphabet" and self.alphabet_predictor is not None:
            # Phase 2 AlphabetMLP accepts single-frame 128-D vector
            feat_126 = feature_vector[:126]
            mask_2 = presence_mask if presence_mask is not None else feature_vector[126:128]

            res = self.alphabet_predictor.predict_static(feat_126, mask_2)
            if res.is_valid and res.label:
                raw_label = res.label
                raw_conf = res.score
                top3 = res.top3
                margin = (top3[0][1] - top3[1][1]) if len(top3) >= 2 else top3[0][1]

                if res.is_confident:
                    self.recent_predictions.append(raw_label)
                    if (
                        len(self.recent_predictions) == self.cfg.stability_count
                        and len(set(self.recent_predictions)) == 1
                    ):
                        source_type = "numeral" if raw_label.isdigit() or raw_label == "10" else "alphabet"
                        new_tok = self.segmenter.notify_model_stabilized(
                            label=raw_label,
                            confidence=raw_conf,
                            top3=top3,
                            timestamp_sec=t_sec,
                            source=source_type,
                        )
                        if new_tok is not None:
                            emitted_token = new_tok
                            self.token_sequence.append(emitted_token)
                else:
                    self.recent_predictions.clear()

        # Check for segmenter-emitted token on rest completion
        if emitted_token is not None and emitted_token not in self.token_sequence.get_tokens():
            self.token_sequence.append(emitted_token)

        # Update Fingerspelling Word Decoder when in alphabet mode
        if self.mode in ("alphabet", "fingerspelling"):
            if emitted_token is not None and emitted_token.source in ("alphabet", "numeral", "dynamic_letter"):
                self.fingerspelling_decoder.process_token(emitted_token)

            hands_present_flag = bool(
                self.segmenter.motion_energy > 0 or self.segmenter.state != SignEventSegmenter.STATE_IDLE
            )
            word_tok = self.fingerspelling_decoder.update_motion_and_presence(
                hands_present=hands_present_flag,
                motion_energy=self.segmenter.motion_energy,
                timestamp_sec=t_sec,
            )
            if word_tok is not None and word_tok not in self.token_sequence.get_tokens():
                self.token_sequence.append(word_tok)
                emitted_token = word_tok

        # Active candidate representation
        if self.segmenter.confirmed_candidate:
            active_token = RecognizedToken(
                label=self.segmenter.confirmed_candidate,
                confidence=self.segmenter.confirmed_confidence,
                start_time=self.segmenter.current_event_start_time,
                end_time=t_sec,
                source="word_sign" if self.mode == "word_signs" else "alphabet",
                status="STABILIZED" if self.segmenter.state == SignEventSegmenter.STATE_STABILIZED else "HELD",
                top3=self.segmenter.confirmed_top3,
            )

        buffer_fill = min(1.0, len(self.feature_buffer) / float(self.cfg.window_size))

        return ContinuousFrameResult(
            status=self.segmenter.state,
            active_token=active_token,
            emitted_token=emitted_token,
            confidence=raw_conf,
            margin=margin,
            top3=top3,
            motion_energy=self.segmenter.motion_energy,
            hands_present=bool(self.segmenter.motion_energy > 0 or self.segmenter.state != SignEventSegmenter.STATE_IDLE),
            buffer_fill_pct=buffer_fill,
            all_tokens=self.token_sequence.get_tokens(),
            raw_label=raw_label,
            raw_confidence=raw_conf,
            current_word=self.fingerspelling_decoder.current_word_str if self.mode in ("alphabet", "fingerspelling") else "",
            full_text=self.fingerspelling_decoder.full_text if self.mode in ("alphabet", "fingerspelling") else "",
            committed_words=self.fingerspelling_decoder.committed_words_list if self.mode in ("alphabet", "fingerspelling") else [],
        )

    def process_video(
        self,
        video_path: Union[str, Path],
        target_fps: float = 15.0,
        progress_callback: Optional[Callable[[float], None]] = None,
    ) -> ContinuousVideoResult:
        """Process an uploaded video file continuously in chronological order.

        Uses the exact same continuous buffering, segmentation, and stabilization
        logic as live webcam streaming to produce an ordered sequence of tokens.
        """
        vpath = Path(video_path)
        if not vpath.exists():
            raise FileNotFoundError(f"Video file not found: {vpath}")

        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise ValueError(f"Failed to open video file: {vpath}")

        src_fps = float(cap.get(cv2.CAP_PROP_FPS))
        if src_fps <= 0 or np.isnan(src_fps):
            src_fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_sec = total_frames / max(src_fps, 1.0)

        # Sampling step to match target_fps
        frame_step = max(1.0, src_fps / target_fps)

        self.clear_sequence()

        current_frame = 0
        next_sample = 0.0

        try:
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                if current_frame >= next_sample:
                    next_sample += frame_step
                    t_sec = current_frame / src_fps
                    timestamp_ms = int(t_sec * 1000.0)

                    # Extract landmarks according to active mode
                    if self.mode == "word_signs" and self.word_recognizer is not None:
                        feat = self.word_recognizer.extractor.extract_features(frame, timestamp_ms)
                        self.process_feature(feat, timestamp_sec=t_sec)
                    elif self.mode == "alphabet" and self.alphabet_extractor is not None:
                        feat, mask, _ = self.alphabet_extractor.extract_from_image(frame)
                        feat_128 = np.concatenate([feat, mask])
                        self.process_feature(feat_128, timestamp_sec=t_sec, presence_mask=mask)

                    if progress_callback and total_frames > 0:
                        progress_callback(min(0.98, current_frame / float(total_frames)))

                current_frame += 1
        finally:
            cap.release()

        # Check for any remaining stabilized sign at video end
        if self.segmenter.confirmed_candidate and self.segmenter.is_armed:
            end_t = duration_sec
            final_token = RecognizedToken(
                label=self.segmenter.confirmed_candidate,
                confidence=self.segmenter.confirmed_confidence,
                start_time=self.segmenter.current_event_start_time,
                end_time=end_t,
                source="word_sign" if self.mode == "word_signs" else "alphabet",
                status="CONFIRMED",
                top3=self.segmenter.confirmed_top3,
            )
            self.token_sequence.append(final_token)
            if self.mode in ("alphabet", "fingerspelling"):
                self.fingerspelling_decoder.process_token(final_token)

        # Finalize trailing fingerspelled word if any
        if self.mode in ("alphabet", "fingerspelling"):
            final_word = self.fingerspelling_decoder.commit_word(timestamp_sec=duration_sec)
            if final_word is not None and final_word not in self.token_sequence.get_tokens():
                self.token_sequence.append(final_word)

        tokens = self.token_sequence.get_tokens()
        from SignBridgeAI.src.translation.translator import GlossToEnglishTranslator
        translator = GlossToEnglishTranslator()
        translated_text = translator.translate(tokens) if tokens else ""

        if tokens:
            summary_parts = [f"{t.label} ({t.confidence*100:.1f}%)" for t in tokens]
            summary_text = f"Recognized {len(tokens)} event(s): " + " -> ".join(summary_parts)
            if self.mode in ("alphabet", "fingerspelling") and self.fingerspelling_decoder.committed_words_list:
                words_str = " ".join(self.fingerspelling_decoder.committed_words_list)
                summary_text += f" | Reconstructed Text: \"{words_str}\""
            if translated_text:
                summary_text += f" | English Translation: \"{translated_text}\""
        else:
            summary_text = "No stable sign events recognized in video."

        if progress_callback:
            progress_callback(1.0)

        return ContinuousVideoResult(
            tokens=tokens,
            total_frames=total_frames,
            duration_sec=round(duration_sec, 2),
            fps=round(src_fps, 2),
            summary_text=summary_text,
            metadata={
                "video_path": str(vpath),
                "token_count": len(tokens),
                "mode": self.mode,
            },
            translated_text=translated_text,
        )
