"""SignBridge AI — Midnight Signal Live Translate Workspace.

Dual-Engine Human-Centric Indian Sign Language Recognition & Translation Studio:
- Engine 1: Isolated Word Signs (Phase 1 25-class BiLSTM + Temporal Debouncing)
- Engine 2: Guarded Alphabet & Numeral Recognition (Phase 2 MLP + 5-Frame Consensus + Character Accumulator)

Design Systems & Ergonomics:
- Reference 01 (VisionGuard): Video-panel framing, rounded #26334C borders, status pill bars
- Reference 02 (Trinetra AI): Asymmetric 65/35 focal split (camera on left, AI telemetry on right)
- Reference 04 (LetsConnect): Sentence builder, gloss sequence, character accumulator
- Reference 05 (Concept Preview): Current Recognition card, Top predictions, Session Timeline
"""

import html
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import av
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch

from SignBridgeAI.app.components import (
    PRIMARY_CYAN,
    SECONDARY_INDIGO,
    STATUS_ERROR,
    STATUS_SUCCESS,
    STATUS_WARNING,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    get_lucide_svg,
    get_runtime_device_info,
    render_alert,
    render_empty_state,
    render_live_announcer,
    render_status_badge,
)
from SignBridgeAI.src.inference.debouncer import DebouncerState, TemporalDebouncer
from SignBridgeAI.src.inference.continuous import RecognizedToken, TokenSequence


# ==============================================================================
# THREAD-SAFE STATE CONTAINERS FOR WEBRTC WORKER THREAD
# ==============================================================================

class ThreadSafeLiveConfig:
    """Thread-safe configuration container for WebRTC live translation.

    Decouples background WebRTC worker thread from Streamlit session state,
    preventing AttributeError: st.session_state has no attribute 'alphabet_shared_config'.
    Thread-safe against concurrent reads from WebRTC at 30 FPS and writes from Streamlit UI reruns.
    Supports both method access (.get_config(), .set_mode(), .set_threshold(), .set_paused(), .set_alphabet_mode())
    and dict-like access (__getitem__, __setitem__, .get(), __contains__).
    """

    def __init__(
        self,
        mode: str = "word_signs",
        threshold: float = 0.50,
        is_paused: bool = False,
        alphabet_mode: str = "baseline",
        camera_flip_horizontal: bool = False,
        show_landmark_hud: bool = True,
    ):
        self.lock = threading.Lock()
        self._config: Dict[str, Any] = {
            "mode": str(mode),
            "threshold": float(threshold),
            "is_paused": bool(is_paused),
            "alphabet_mode": str(alphabet_mode),
            "camera_flip_horizontal": bool(camera_flip_horizontal),
            "show_landmark_hud": bool(show_landmark_hud),
        }

    def get_config(self) -> Dict[str, Any]:
        with self.lock:
            return dict(self._config)

    def get(self, key: str, default: Any = None) -> Any:
        with self.lock:
            return self._config.get(key, default)

    def set_mode(self, mode: str):
        with self.lock:
            self._config["mode"] = str(mode)

    def set_threshold(self, threshold: float):
        with self.lock:
            self._config["threshold"] = float(threshold)

    def set_paused(self, is_paused: bool):
        with self.lock:
            self._config["is_paused"] = bool(is_paused)

    def set_alphabet_mode(self, alphabet_mode: str):
        with self.lock:
            self._config["alphabet_mode"] = str(alphabet_mode)

    def update(self, **kwargs):
        with self.lock:
            self._config.update(kwargs)

    def __getitem__(self, key: str) -> Any:
        with self.lock:
            return self._config[key]

    def __setitem__(self, key: str, value: Any):
        with self.lock:
            self._config[key] = value

    def __contains__(self, key: str) -> bool:
        with self.lock:
            return key in self._config

    def __repr__(self) -> str:
        with self.lock:
            return f"ThreadSafeLiveConfig({self._config})"


class ThreadSafeSignState:
    """Thread-safe container for streaming WebRTC Phase 1 word sign inference state."""

    def __init__(self):
        self.lock = threading.Lock()
        self.latest_state: Optional[DebouncerState] = None
        self.confirmed_history: List[Tuple[str, str, float]] = []  # (timestamp, sign, conf)
        self.token_sequence = TokenSequence()
        self.last_frame_time: float = 0.0

    def update(self, state: DebouncerState):
        with self.lock:
            self.latest_state = state
            now = time.time()
            self.last_frame_time = now
            if state.is_new_confirmation and state.confirmed_label:
                ts = time.strftime("%H:%M:%S")
                conf_val = float(state.confidence)
                self.confirmed_history.append((ts, state.confirmed_label, conf_val))
                tok = RecognizedToken(
                    label=state.confirmed_label,
                    confidence=conf_val,
                    start_time=max(0.0, now - 1.6),
                    end_time=now,
                    source="word_sign",
                    status="CONFIRMED",
                    top3=list(state.top3),
                )
                self.token_sequence.append(tok)

    def get_snapshot(self) -> Tuple[Optional[DebouncerState], List[Tuple[str, str, float]]]:
        with self.lock:
            return self.latest_state, list(self.confirmed_history)

    def get_tokens(self) -> List[RecognizedToken]:
        return self.token_sequence.get_tokens()

    def reset_transient_state(self):
        """Clear active provisional/candidate state without touching confirmed tokens or history."""
        with self.lock:
            self.latest_state = None

    def clear_history(self):
        with self.lock:
            self.confirmed_history.clear()
            self.token_sequence.clear()


class ThreadSafeAlphabetState:
    """Thread-safe state container for streaming WebRTC Phase 2 alphabet recognition."""

    def __init__(self):
        self.lock = threading.RLock()
        self.status: str = "STANDBY"
        self.workflow_status: str = "STANDBY"
        self.candidate: Optional[str] = None
        self.raw_candidate: Optional[str] = None
        self.score: float = 0.0
        self.top3: List[Tuple[str, float]] = []
        self.is_armed: bool = True
        self.is_confident: bool = False
        self.reason: Optional[str] = None
        self.hand_detected: bool = False
        self.last_frame_time: float = 0.0
        self.token_sequence = TokenSequence()
        from SignBridgeAI.src.inference.fingerspelling import FingerspellingWordDecoder
        from SignBridgeAI.src.alphabet.session import FingerspellingSessionManager
        self.word_decoder = FingerspellingWordDecoder()
        self.session = FingerspellingSessionManager()
        self._pending_filter_op: Optional[Tuple[str, Optional[str]]] = None

    def update(self, snapshot: Dict[str, Any]):
        with self.lock:
            self.session.sync_external_frame_snapshot(snapshot)
            sess_snap = self.session.get_snapshot()

            self.status = sess_snap["status"]
            self.workflow_status = sess_snap["workflow_status"]
            self.candidate = sess_snap["candidate"]
            self.raw_candidate = sess_snap["raw_candidate"]
            self.score = float(sess_snap["score"])
            self.top3 = list(sess_snap["top3"])
            self.is_armed = bool(sess_snap["is_armed"])
            self.is_confident = bool(sess_snap["is_confident"])
            self.reason = sess_snap["reason"]
            self.hand_detected = bool(sess_snap["hand_detected"])
            now = time.time()
            self.last_frame_time = now

            if snapshot.get("auto_committed") and self.candidate:
                added = self.session.commit_manual_character(
                    self.candidate,
                    score=self.score,
                    source="Auto-Commit Dwell",
                    allow_repeat_override=True,
                )
                if added:
                    source_type = "numeral" if str(self.candidate).isdigit() or self.candidate == "10" else "alphabet"
                    tok = RecognizedToken(
                        label=self.candidate,
                        confidence=self.score,
                        start_time=max(0.0, now - 0.8),
                        end_time=now,
                        source=source_type,
                        status="CONFIRMED",
                        top3=list(self.top3),
                    )
                    self.token_sequence.append(tok)
                    self.word_decoder.is_armed_for_repeat = True
                    self.word_decoder.process_token(tok)
                    self._sync_cached_fields_from_session()

            if snapshot.get("word_completed"):
                w_lbl = snapshot["word_completed"]
                self.session.finish_word()
                w_tok = RecognizedToken(
                    label=w_lbl,
                    confidence=self.score,
                    start_time=max(0.0, now - 1.5),
                    end_time=now,
                    source="fingerspelled_word",
                    status="CONFIRMED",
                )
                self.token_sequence.append(w_tok)
                self._sync_cached_fields_from_session()

    def _sync_cached_fields_from_session(self) -> None:
        s = self.session.get_snapshot()
        self.status = s["status"]
        self.workflow_status = s["workflow_status"]
        self.candidate = s["candidate"]
        self.is_armed = bool(s["is_armed"])

    def consume_pending_filter_op(self) -> Optional[Tuple[str, Optional[str]]]:
        """Pop any UI-triggered lock/rearm/reset directive for the background accumulator."""
        with self.lock:
            op = self._pending_filter_op
            self._pending_filter_op = None
            return op

    def commit_stable_candidate(self) -> bool:
        """Explicitly commit current STABLE candidate character via user control."""
        with self.lock:
            if not self.session.commit_candidate():
                return False
            char = self.session.buffer_tokens[-1]["char"]
            sc = float(self.session.buffer_tokens[-1]["score"])
            now = time.time()
            source_type = "numeral" if char.isdigit() or char == "10" else "alphabet"
            tok = RecognizedToken(
                label=char,
                confidence=sc,
                start_time=max(0.0, now - 0.5),
                end_time=now,
                source=source_type,
                status="CONFIRMED",
                top3=list(self.top3),
            )
            self.token_sequence.append(tok)
            self.word_decoder.is_armed_for_repeat = True
            self.word_decoder.add_letter(
                letter=char,
                confidence=sc,
                start_time=max(0.0, now - 0.5),
                end_time=now,
                source=source_type,
                top3=list(self.top3),
            )
            self._pending_filter_op = ("commit", char)
            self._sync_cached_fields_from_session()
            return True

    def add_committed_token(
        self,
        label: str,
        score: float = 1.0,
        top3: Optional[List[Tuple[str, float]]] = None,
        source: str = "Manual Selection",
        allow_repeat_override: bool = True,
    ) -> bool:
        """Append a manually or externally confirmed character token."""
        with self.lock:
            if not self.session.commit_manual_character(
                str(label),
                score=float(score),
                source=source,
                allow_repeat_override=allow_repeat_override,
            ):
                return False
            now = time.time()
            source_type = "numeral" if str(label).isdigit() or str(label) == "10" else "alphabet"
            tok = RecognizedToken(
                label=str(label),
                confidence=float(score),
                start_time=max(0.0, now - 0.5),
                end_time=now,
                source=source_type,
                status="CONFIRMED",
                top3=list(top3 or []),
            )
            self.token_sequence.append(tok)
            self.word_decoder.is_armed_for_repeat = True
            self.word_decoder.add_letter(
                letter=str(label),
                confidence=float(score),
                start_time=max(0.0, now - 0.5),
                end_time=now,
                source=source_type,
                top3=list(top3 or []),
            )
            self._pending_filter_op = ("commit", str(label).strip())
            self._sync_cached_fields_from_session()
            return True

    def rearm_repeat(self) -> None:
        """Re-arm held pose lock so user can explicitly commit a repeated character."""
        with self.lock:
            self.session.rearm_repeat()
            self.word_decoder.is_armed_for_repeat = True
            self._pending_filter_op = ("rearm", None)
            self._sync_cached_fields_from_session()

    def delete_last_character(self) -> bool:
        """Delete last character token from active buffer (preserving atomic '10')."""
        with self.lock:
            ok = self.session.delete_last_character()
            if ok:
                self.word_decoder.backspace()
                self.token_sequence.delete_last()
                self._pending_filter_op = ("rearm", None)
                self._sync_cached_fields_from_session()
            return ok

    def undo(self) -> bool:
        """Undo last buffer, word, or clear action."""
        with self.lock:
            ok = self.session.undo()
            if ok:
                self._rebuild_word_decoder_from_session()
                self._pending_filter_op = ("rearm", None)
                self._sync_cached_fields_from_session()
            return ok

    def _rebuild_word_decoder_from_session(self) -> None:
        self.word_decoder.clear_all()
        now = time.time()
        for w in self.session.completed_words:
            for t in w["tokens"]:
                self.word_decoder.is_armed_for_repeat = True
                self.word_decoder.add_letter(t["char"], t["score"], now, now, source="alphabet")
            self.word_decoder.commit_word(timestamp_sec=now)
        for t in self.session.buffer_tokens:
            self.word_decoder.is_armed_for_repeat = True
            self.word_decoder.add_letter(t["char"], t["score"], now, now, source="alphabet")

    def finish_word(self) -> Optional[str]:
        """Finalize active character buffer as a completed word."""
        with self.lock:
            raw_w = self.session.finish_word()
            w_tok = self.word_decoder.commit_word(timestamp_sec=time.time())
            if w_tok:
                self.token_sequence.append(w_tok)
            self._pending_filter_op = ("rearm", None)
            self._sync_cached_fields_from_session()
            return raw_w

    def add_space(self) -> bool:
        """Commit current forming word (if any) and insert a word space boundary."""
        with self.lock:
            ok = self.session.add_space()
            w_tok = self.word_decoder.commit_word(timestamp_sec=time.time())
            if w_tok:
                self.token_sequence.append(w_tok)
            self._pending_filter_op = ("rearm", None)
            self._sync_cached_fields_from_session()
            return ok

    def commit_current_word(self) -> Optional[RecognizedToken]:
        """Manually commit the active forming word into the token sequence."""
        with self.lock:
            self.session.finish_word()
            w_tok = self.word_decoder.commit_word(timestamp_sec=time.time())
            if w_tok:
                self.token_sequence.append(w_tok)
            self._pending_filter_op = ("rearm", None)
            self._sync_cached_fields_from_session()
            return w_tok

    def apply_word_correction(self, suggestion: str, word_index: Optional[int] = None) -> bool:
        """Apply optional user-confirmed dictionary correction while preserving raw characters."""
        with self.lock:
            return self.session.apply_word_correction(suggestion, word_index=word_index)

    def backspace(self) -> Dict[str, Any]:
        """Delete last letter from active buffer or revert last action cleanly."""
        with self.lock:
            if self.session.buffer_tokens or self.session.trailing_space:
                self.session.delete_last_character()
            else:
                self.session.undo()
            res = self.word_decoder.backspace()
            self.token_sequence.delete_last()
            self._pending_filter_op = ("rearm", None)
            self._sync_cached_fields_from_session()
            return res

    def get_tokens(self) -> List[RecognizedToken]:
        return self.token_sequence.get_tokens()

    def reset_transient_state(self):
        """Reset transient live prediction fields WITHOUT altering accumulated text or completed words."""
        with self.lock:
            self.status = "STANDBY"
            self.workflow_status = "STANDBY"
            self.candidate = None
            self.raw_candidate = None
            self.score = 0.0
            self.top3 = []
            self.is_armed = True
            self.is_confident = False
            self.reason = None
            self.hand_detected = False

    def clear_tokens(self):
        with self.lock:
            self.session.clear()
            self.token_sequence.clear()
            self.word_decoder.clear_all()
            self._pending_filter_op = ("reset", None)
            self._sync_cached_fields_from_session()

    def get_snapshot(self) -> Dict[str, Any]:
        with self.lock:
            sess = self.session.get_snapshot()
            sugg = self.session.get_active_suggestions()
            return {
                "status": self.status,
                "workflow_status": self.workflow_status,
                "candidate": self.candidate,
                "raw_candidate": self.raw_candidate,
                "score": self.score,
                "top3": list(self.top3),
                "is_armed": self.is_armed,
                "is_confident": self.is_confident,
                "reason": self.reason,
                "hand_detected": self.hand_detected,
                "is_active": (time.time() - self.last_frame_time < 2.5),
                "current_word": sess["buffer_text"],
                "buffer_tokens": sess["buffer_tokens"],
                "buffer_text": sess["buffer_text"],
                "committed_words": sess["completed_words"],
                "completed_words": sess["completed_words"],
                "completed_word_records": sess["completed_word_records"],
                "completed_text": sess["completed_text"],
                "corrected_completed_text": sess["corrected_completed_text"],
                "full_text": sess["raw_full_text"],
                "corrected_full_text": sess["corrected_full_text"],
                "can_undo": sess["can_undo"],
                "can_commit": sess["can_commit"],
                "history": sess["history"],
                "suggestions": sugg,
            }


# ==============================================================================
# WEBRTC BACKGROUND VIDEO FRAME PROCESSOR (DUAL ENGINE)
# ==============================================================================

class LiveTranslateVideoProcessor:
    """Thread-safe WebRTC worker thread frame processor supporting both Phase 1 and Phase 2."""

    def __init__(
        self,
        recognizer_instance,
        debouncer_instance,
        state_container,
        alphabet_extractor=None,
        alphabet_accumulator=None,
        alphabet_state=None,
        shared_config=None,
        canonical_extractor=None,
        canonical_accumulator=None,
    ):
        self.recognizer = recognizer_instance
        self.debouncer = debouncer_instance
        self.state = state_container
        self.alphabet_extractor = alphabet_extractor
        self.alphabet_accumulator = alphabet_accumulator
        self.canonical_extractor = canonical_extractor
        self.canonical_accumulator = canonical_accumulator
        self.alphabet_state = alphabet_state
        self.shared_config = (
            shared_config
            if shared_config is not None
            else ThreadSafeLiveConfig(mode="word_signs")
        )

        self.frame_idx = 0
        self.t0 = time.time()
        self.fps = 0.0

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        self.frame_idx += 1
        timestamp_ms = int(self.frame_idx * 1000.0 / 25.0)

        # Smooth FPS calculation
        if self.frame_idx % 10 == 0:
            dt = time.time() - self.t0
            self.fps = 10.0 / dt if dt > 0 else 0.0
            self.t0 = time.time()

        # Thread-safe configuration extraction
        if isinstance(self.shared_config, ThreadSafeLiveConfig):
            cfg_dict = self.shared_config.get_config()
        elif hasattr(self.shared_config, "get"):
            cfg_dict = {
                "mode": self.shared_config.get("mode", "word_signs"),
                "threshold": self.shared_config.get("threshold", 0.50),
                "is_paused": self.shared_config.get("is_paused", False),
                "alphabet_mode": self.shared_config.get("alphabet_mode", "baseline"),
                "camera_flip_horizontal": self.shared_config.get("camera_flip_horizontal", False),
                "show_landmark_hud": self.shared_config.get("show_landmark_hud", True),
            }
        else:
            cfg_dict = {
                "mode": "word_signs",
                "threshold": 0.50,
                "is_paused": False,
                "alphabet_mode": "baseline",
                "camera_flip_horizontal": False,
                "show_landmark_hud": True,
            }

        active_mode = cfg_dict.get("mode", "word_signs")
        active_alpha_mode = cfg_dict.get("alphabet_mode", "baseline")
        thresh = float(cfg_dict.get("threshold", 0.50))
        is_paused = bool(cfg_dict.get("is_paused", False))

        # ----------------------------------------------------------------------
        # MODE 1: ALPHABET & NUMERAL RECOGNITION (PHASE 2)
        # ----------------------------------------------------------------------
        if active_mode == "alphabet":
            # Select strictly matched extractor & accumulator based on alphabet_mode
            if active_alpha_mode == "canonical" and self.canonical_extractor is not None and self.canonical_accumulator is not None:
                cur_extractor = self.canonical_extractor
                cur_accumulator = self.canonical_accumulator
            else:
                cur_extractor = self.alphabet_extractor
                cur_accumulator = self.alphabet_accumulator

            if cur_extractor is not None and cur_accumulator is not None:
                try:
                    if is_paused:
                        cur_accumulator.pause()
                    else:
                        cur_accumulator.resume()
                    cur_accumulator.enable_auto_commit = bool(cfg_dict.get("auto_commit", False))

                    if self.alphabet_state is not None and hasattr(self.alphabet_state, "consume_pending_filter_op"):
                        pending = self.alphabet_state.consume_pending_filter_op()
                        if pending is not None:
                            op_kind, op_arg = pending
                            if op_kind == "commit" and op_arg:
                                cur_accumulator.consensus_filter.commit_character(op_arg)
                            elif op_kind == "rearm":
                                cur_accumulator.rearm_repeat()
                            elif op_kind == "reset":
                                cur_accumulator.consensus_filter.reset()

                    # Extract hand landmarks using matched extractor
                    feat, mask, meta = cur_extractor.extract_from_image(img)

                    snap = cur_accumulator.process_frame(
                        features=feat,
                        presence_mask=mask,
                        threshold=thresh,
                    )
                    meta_hands = meta.get(
                        "hand_count",
                        meta.get("num_hands", 1 if snap.get("status") not in ("NO_HAND", "STANDBY", "INVALID_INPUT", "PAUSED") else 0),
                    )
                    snap["hand_detected"] = bool(meta_hands > 0 or snap.get("hand_detected", False))
                    snap["active_engine_mode"] = "canonical" if cur_extractor == self.canonical_extractor else "baseline"
                    if not snap.get("raw_candidate") and snap.get("top3"):
                        snap["raw_candidate"] = snap["top3"][0][0]

                    if self.alphabet_state is not None:
                        self.alphabet_state.update(snap)

                    if cfg_dict.get("camera_flip_horizontal", False):
                        img = cv2.flip(img, 1)

                    # Draw Phase 2 HUD overlay only when enabled
                    if cfg_dict.get("show_landmark_hud", True):
                        img = self._draw_alphabet_hud(img, snap, meta, self.fps)
                except Exception as err:
                    if cfg_dict.get("camera_flip_horizontal", False):
                        img = cv2.flip(img, 1)
                    cv2.putText(img, f"Alphabet Error: {err}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            else:
                if cfg_dict.get("camera_flip_horizontal", False):
                    img = cv2.flip(img, 1)
                cv2.putText(
                    img,
                    "Alphabet Engine Unavailable (Check Checkpoint)",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 180, 255),
                    2,
                )

        # ----------------------------------------------------------------------
        # MODE 2: ISOLATED WORD SIGNS (PHASE 1 - 100% PRESERVED)
        # ----------------------------------------------------------------------
        elif self.recognizer is not None and self.debouncer is not None:
            try:
                # Dynamic sync from shared settings configuration
                if "conf_threshold" in cfg_dict:
                    self.debouncer.confidence_thresh = float(cfg_dict["conf_threshold"])
                if "margin_threshold" in cfg_dict:
                    self.debouncer.margin_thresh = float(cfg_dict["margin_threshold"])
                if "stability_frames" in cfg_dict:
                    self.debouncer.stability_count = int(cfg_dict["stability_frames"])

                feat = self.recognizer.extractor.extract_features(img, timestamp_ms)
                should_infer = self.debouncer.add_frame_features(feat)

                if should_infer:
                    seq = self.debouncer.get_resampled_sequence(target_len=64)
                    if seq is not None:
                        tensor_in = torch.from_numpy(seq).unsqueeze(0).to(self.recognizer.device)
                        with torch.inference_mode():
                            logits, _ = self.recognizer.model(tensor_in, return_attention=False)
                            probs = torch.softmax(logits, dim=-1).squeeze(0)

                        top_p, top_i = torch.max(probs, dim=-1)
                        top_lbl = self.recognizer.class_map.get(int(top_i.item()), "Unknown")
                        topk_p, topk_i = torch.topk(probs, min(3, self.recognizer.num_classes))
                        top3 = [
                            (self.recognizer.class_map.get(int(i), f"Class {i}"), float(p))
                            for p, i in zip(topk_p, topk_i)
                        ]
                        d_state = self.debouncer.update_prediction(
                            top_label=top_lbl,
                            confidence=float(top_p.item()),
                            top3=top3,
                        )
                        self.state.update(d_state)

                cur_state = self.debouncer.current_state
                # Unambiguous prediction contract for video overlay:
                if cur_state.status == "Confirmed" or cur_state.status.startswith("Held"):
                    hud_label = cur_state.confirmed_label
                elif cur_state.status.startswith("Stabilizing"):
                    hud_label = cur_state.provisional_label or cur_state.raw_label
                elif cur_state.raw_label:
                    hud_label = cur_state.raw_label
                else:
                    hud_label = "Waiting for motion..."

                # Mirror display frame ONLY post-inference so MediaPipe handedness/pose stays canonical
                if cfg_dict.get("camera_flip_horizontal", False):
                    img = cv2.flip(img, 1)

                if cfg_dict.get("show_landmark_hud", True):
                    img = self.recognizer.draw_hud(
                        img,
                        pred_label=hud_label,
                        confidence=cur_state.confidence,
                        top3=cur_state.top3,
                        fps=self.fps,
                        status=cur_state.status,
                    )
            except Exception as err:
                if cfg_dict.get("camera_flip_horizontal", False):
                    img = cv2.flip(img, 1)
                cv2.putText(img, f"Word Sign Error: {err}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        elif cfg_dict.get("camera_flip_horizontal", False):
            img = cv2.flip(img, 1)

        return av.VideoFrame.from_ndarray(img, format="bgr24")

    def _draw_alphabet_hud(self, img: np.ndarray, snap: Dict[str, Any], meta: Dict[str, Any], fps: float) -> np.ndarray:
        """Render Midnight Signal HUD on signer video for Phase 2 alphabet mode."""
        h, w, _ = img.shape
        status = snap.get("status", "STANDBY")
        cand = snap.get("candidate")
        score = float(snap.get("score", 0.0))

        # Top Bar Background
        cv2.rectangle(img, (12, 12), (w - 12, 54), (16, 25, 42), -1)
        cv2.rectangle(img, (12, 12), (w - 12, 54), (38, 51, 76), 1)

        # Mode Pill
        cv2.putText(img, "ALPHABET MODE", (24, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 207, 56), 2)
        cv2.putText(img, f"FPS: {fps:.1f}", (180, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (155, 170, 194), 1)

        # Status text & color
        status_color = (155, 170, 194)  # Muted gray
        status_text = status
        if status == "NO_HAND":
            status_color = (101, 67, 255)  # Error red/coral (BGR)
            status_text = "NO HANDS DETECTED"
        elif status == "STABLE":
            status_color = (163, 229, 0)  # Success green (BGR)
            status_text = f"STABLE: {cand}"
        elif status == "LOCKED":
            status_color = (255, 207, 56)  # Primary cyan
            status_text = f"SUSTAINED: {cand} (RELEASE TO RE-ARM)"
        elif status == "STABILIZING":
            status_color = (0, 212, 255)  # Amber
            status_text = "STABILIZING (4/5)"
        elif status == "LOW_CONFIDENCE":
            status_color = (0, 180, 255)  # Amber
            status_text = "UNCERTAIN POSE"
        elif status == "PAUSED":
            status_color = (0, 180, 255)  # Amber
            status_text = "PAUSED (CLICK RESUME)"

        cv2.putText(img, status_text, (280, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.48, status_color, 2)

        # Bottom Left Overlay Card (if hands present)
        if status in ("STABLE", "LOCKED", "STABILIZING") and cand:
            cv2.rectangle(img, (12, h - 85), (240, h - 15), (11, 17, 30), -1)
            cv2.rectangle(img, (12, h - 85), (240, h - 15), (56, 207, 255), 1)
            cv2.putText(img, f"CANDIDATE: {cand}", (24, h - 55), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
            cv2.putText(img, f"Score: {score*100:.1f}%", (24, h - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 207, 56), 1)

        return img


# ==============================================================================
# CACHED ALPHABET ENGINE LOADER
# ==============================================================================

@st.cache_resource(show_spinner="Loading SignBridge AI Alphabet Engine...")
def load_alphabet_engine(mode: str = "baseline"):
    """Load and cache matched AlphabetPredictor, FeatureExtractor, and CharacterAccumulator."""
    from SignBridgeAI.src.alphabet.predict import create_alphabet_engine

    try:
        predictor, extractor, accumulator, meta = create_alphabet_engine(
            mode=mode,
            fallback_on_missing_candidate=True,
        )
        return extractor, accumulator, meta
    except Exception as e:
        return None, None, {"error": str(e), "active_mode": mode}


# ==============================================================================
# CACHED VOCABULARY & ACCESSIBILITY ANNOUNCER HELPERS
# ==============================================================================

@st.cache_data(show_spinner=False)
def load_supported_vocabulary_df(csv_path_str: str) -> pd.DataFrame:
    """Load the Phase 1 25-sign vocabulary CSV once per path to avoid disk I/O inside fragments."""
    return pd.read_csv(csv_path_str)


def maybe_announce_alphabet_event(
    a_snap: Dict[str, Any],
    tracker: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[str], Dict[str, Any]]:
    """Return a deduplicated ARIA live announcement string only on discrete Phase 2 events."""
    prev = dict(tracker) if tracker is not None else {}
    hist = a_snap.get("history", []) or []
    words = a_snap.get("completed_word_records", []) or []
    wf_status = str(a_snap.get("status", ""))
    cand = str(a_snap.get("stabilized_candidate") or "")

    hist_len = len(hist)
    word_len = len(words)
    announced_msg: Optional[str] = None

    if "hist_len" not in prev:
        # First observation initializes baseline without announcing historical entries
        next_state = {"hist_len": hist_len, "word_len": word_len, "status": wf_status, "cand": cand}
        return None, next_state

    if word_len > prev["word_len"]:
        w_text = str(words[-1].get("raw_word", "")).strip()
        if w_text:
            announced_msg = f"Completed word {w_text}."
    elif hist_len > prev["hist_len"]:
        c_text = str(hist[-1].get("char", "")).strip()
        if c_text:
            announced_msg = f"Added character {c_text}."
    elif wf_status == "STABLE" and cand and (prev.get("status") != "STABLE" or prev.get("cand") != cand):
        announced_msg = f"Stable candidate {cand} ready to add."

    next_state = {"hist_len": hist_len, "word_len": word_len, "status": wf_status, "cand": cand}
    return announced_msg, next_state


# ==============================================================================
# LIVE TRANSLATE WORKSPACE VIEW RENDERER
# ==============================================================================

def render_live_translate_page(recognizer, translator) -> None:
    """Render the dual-engine human-centric Live Translate Workspace."""
    # Check WebRTC library availability
    webrtc_available = False
    try:
        from streamlit_webrtc import RTCConfiguration, WebRtcMode, webrtc_streamer
        webrtc_available = True
    except ImportError:
        webrtc_available = False

    if not webrtc_available:
        render_alert(
            "Streamlit-WebRTC is not installed in this environment. "
            "You can run the native desktop camera engine with GPU acceleration via: "
            "python SignBridgeAI/src/inference/predict.py --source 0",
            level="warning",
            title="WebRTC Streaming Engine Unavailable",
        )
        return

    # Load Phase 2 Alphabet Engines (Baseline and Canonical)
    alphabet_extractor, alphabet_accumulator, base_meta = load_alphabet_engine("baseline")
    canonical_extractor, canonical_accumulator, canon_meta = load_alphabet_engine("canonical")

    # Session State Initialization (Guaranteed fallback across direct views and fresh runs)
    if "live_translate_mode" not in st.session_state:
        st.session_state.live_translate_mode = "word_signs"

    if "alphabet_runtime_mode" not in st.session_state:
        from SignBridgeAI.src.alphabet.config import get_alphabet_runtime_mode
        st.session_state.alphabet_runtime_mode = get_alphabet_runtime_mode()

    if "alphabet_shared_state" not in st.session_state:
        st.session_state.alphabet_shared_state = ThreadSafeAlphabetState()

    if "alphabet_threshold" not in st.session_state:
        st.session_state.alphabet_threshold = 0.50

    if "alphabet_is_paused" not in st.session_state:
        st.session_state.alphabet_is_paused = False

    if "live_shared_config" not in st.session_state:
        st.session_state.live_shared_config = ThreadSafeLiveConfig(
            mode=st.session_state.live_translate_mode,
            threshold=st.session_state.alphabet_threshold,
            is_paused=st.session_state.alphabet_is_paused,
            alphabet_mode=st.session_state.alphabet_runtime_mode,
            camera_flip_horizontal=bool(st.session_state.get("camera_flip_horizontal", True)),
            show_landmark_hud=bool(st.session_state.get("show_landmark_hud", True)),
        )

    # 100% backward-compatible alias
    st.session_state.alphabet_shared_config = st.session_state.live_shared_config

    if "alphabet_constructed_text" not in st.session_state:
        st.session_state.alphabet_constructed_text = ""

    if "alphabet_history" not in st.session_state:
        st.session_state.alphabet_history = []

    # ==========================================================================
    # WORKSPACE HEADER & RECOGNITION MODE SELECTOR
    # ==========================================================================
    col_hdr1, col_hdr2 = st.columns([1.2, 1.0], gap="large")

    with col_hdr1:
        st.markdown(
            """
            <div style="font-size: 20px; font-weight: 700; color: #F5F7FC; letter-spacing: 0.02em;">
                Live Translation Studio
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_hdr2:
        mode_selection = st.radio(
            "Recognition Mode",
            ["Word Signs (Phase 1)", "Alphabet & Numerals (Phase 2)"],
            index=0 if st.session_state.live_translate_mode == "word_signs" else 1,
            horizontal=True,
            key="mode_radio_selector",
            label_visibility="collapsed",
        )
        new_mode = "alphabet" if "Alphabet" in mode_selection else "word_signs"
        if new_mode != st.session_state.live_translate_mode:
            st.session_state.live_translate_mode = new_mode
            st.session_state.live_shared_config.set_mode(new_mode)
            st.session_state.alphabet_shared_config = st.session_state.live_shared_config
            st.rerun()

    # Synchronize shared config safely
    st.session_state.live_shared_config.set_mode(st.session_state.live_translate_mode)
    st.session_state.live_shared_config.set_threshold(st.session_state.alphabet_threshold)
    st.session_state.live_shared_config.set_paused(st.session_state.alphabet_is_paused)
    st.session_state.live_shared_config.set_alphabet_mode(st.session_state.alphabet_runtime_mode)
    conf_thresh = st.session_state.get("conf_threshold", 0.65)
    margin_thresh = st.session_state.get("margin_threshold", 0.15)
    stability_count = st.session_state.get("stability_frames", 3)
    st.session_state.live_shared_config.update(
        conf_threshold=conf_thresh,
        margin_threshold=margin_thresh,
        stability_frames=stability_count,
        alphabet_mode=st.session_state.alphabet_runtime_mode,
        camera_flip_horizontal=bool(st.session_state.get("camera_flip_horizontal", True)),
        show_landmark_hud=bool(st.session_state.get("show_landmark_hud", True)),
    )
    st.session_state.alphabet_shared_config = st.session_state.live_shared_config

    # Mode Context Subheader
    if st.session_state.live_translate_mode == "word_signs":
        subtext = (
            "Real-time Indian Sign Language recognition workspace. Position your upper body and hands inside the camera frame "
            "to communicate using supported 25 isolated ISL gestures."
        )
    else:
        subtext = (
            "Experimental ISL manual alphabet (A–I, K–Y) and numerals (1–10) fingerspelling studio. "
            "Hold handshape steady to stabilize candidate. Digit 0 is unsupported; Dynamic J & Z require manual confirmation."
        )

    st.markdown(
        f"""
        <div style="font-size: 13px; color: #9BAAC2; margin: 4px 0 16px 0;">
            {subtext}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Phase 2 Runtime Engine Selector Sub-bar
    if st.session_state.live_translate_mode == "alphabet":
        col_alpha_mode, col_alpha_badge = st.columns([2.0, 1.2])
        with col_alpha_mode:
            cur_alpha_idx = 0 if st.session_state.alphabet_runtime_mode == "baseline" else 1
            alpha_mode_choice = st.radio(
                "Alphabet Recognition Engine (Step 2C Runtime Flag)",
                ["Baseline (Standard Model & Preprocessing)", "Canonical v2 (Candidate Model — Unseen Signer)"],
                index=cur_alpha_idx,
                horizontal=True,
                key="live_alphabet_runtime_mode_radio",
                help="Switch between Phase 2 baseline model and Step 2B canonicalized candidate model.",
            )
            new_alpha_mode = "canonical" if "Canonical" in alpha_mode_choice else "baseline"
            if new_alpha_mode != st.session_state.alphabet_runtime_mode:
                st.session_state.alphabet_runtime_mode = new_alpha_mode
                st.session_state.live_shared_config.set_alphabet_mode(new_alpha_mode)
                st.rerun()
        with col_alpha_badge:
            is_canon = (st.session_state.alphabet_runtime_mode == "canonical")
            badge_text = "CANONICAL v2 (91.7% UNSEEN CANDIDATE)" if is_canon else "BASELINE (58.3% UNSEEN)"
            badge_class = "sb-badge-cyan" if is_canon else "sb-badge-indigo"
            st.markdown(
                f"""<div style="padding-top: 24px; text-align: right;">
                    <span class="sb-badge {badge_class}" style="font-size: 11px;">{badge_text}</span>
                </div>""",
                unsafe_allow_html=True,
            )

    # Fetch configuration thresholds
    conf_thresh = st.session_state.get("conf_threshold", 0.65)
    margin_thresh = st.session_state.get("margin_threshold", 0.15)
    stability_count = st.session_state.get("stability_frames", 3)

    debouncer = TemporalDebouncer(
        window_size=40,
        min_frames=15,
        step_interval=4,
        confidence_thresh=conf_thresh,
        margin_thresh=margin_thresh,
        stability_count=stability_count,
    )

    if "webrtc_state" not in st.session_state:
        st.session_state.webrtc_state = ThreadSafeSignState()

    webrtc_shared_state = st.session_state.webrtc_state
    snap_state, history = webrtc_shared_state.get_snapshot()

    alphabet_state = st.session_state.alphabet_shared_state
    alpha_snap = alphabet_state.get_snapshot()

    # ==========================================================================
    # ASYMMETRIC 65 / 35 FOCAL SPLIT (Trinetra & LetsConnect Composition)
    # ==========================================================================
    col_cam, col_rec = st.columns([1.35, 0.95], gap="large")

    # --------------------------------------------------------------------------
    # LEFT COLUMN: CAMERA WORKSPACE PANEL
    # --------------------------------------------------------------------------
    with col_cam:
        is_streaming = (snap_state is not None) if st.session_state.live_translate_mode == "word_signs" else alpha_snap.get("is_active", False)

        cam_dot_color = STATUS_SUCCESS if is_streaming else "#8A99B2"
        mode_label = "WORD SIGNS" if st.session_state.live_translate_mode == "word_signs" else "ALPHABET & NUMERALS"
        cam_status_text = f"LIVE CAMERA • {mode_label}" if is_streaming else f"CAMERA STANDBY • {mode_label}"

        st.markdown(
            f"""
            <div class="sb-camera-panel-header" style="border-radius: 12px 12px 0 0;">
                <span style="display: flex; align-items: center; gap: 8px;">
                    <span style="display: inline-block; width: 8px; height: 8px; border-radius: 50%; background-color: {cam_dot_color};"></span>
                    <strong style="color: #F5F7FC;">{cam_status_text}</strong>
                </span>
                <span style="color: #38CFFF; font-family: monospace; font-size: 11px;">Signer Stream</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        ice_servers: List[Dict[str, Any]] = [
            {"urls": ["stun:stun.l.google.com:19302", "stun:stun1.l.google.com:19302"]}
        ]
        turn_url = os.getenv("WEBRTC_TURN_URL", "").strip()
        if turn_url:
            turn_entry: Dict[str, Any] = {"urls": [turn_url]}
            turn_user = os.getenv("WEBRTC_TURN_USERNAME", "").strip()
            turn_cred = os.getenv("WEBRTC_TURN_CREDENTIAL", "").strip()
            if turn_user:
                turn_entry["username"] = turn_user
            if turn_cred:
                turn_entry["credential"] = turn_cred
            ice_servers.append(turn_entry)

        rtc_cfg = RTCConfiguration({"iceServers": ice_servers})

        # Capture thread-safe config reference before passing to worker factory
        live_cfg = st.session_state.live_shared_config

        # WebRTC Streamer (persists across runs)
        ctx = webrtc_streamer(
            key="signbridge-isl-streamer",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=rtc_cfg,
            video_processor_factory=lambda: LiveTranslateVideoProcessor(
                recognizer_instance=recognizer,
                debouncer_instance=debouncer,
                state_container=webrtc_shared_state,
                alphabet_extractor=alphabet_extractor,
                alphabet_accumulator=alphabet_accumulator,
                canonical_extractor=canonical_extractor,
                canonical_accumulator=canonical_accumulator,
                alphabet_state=alphabet_state,
                shared_config=live_cfg,
            ),
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )

        dev_info = get_runtime_device_info()
        engine_str = "MediaPipe Hand and Upper-Body Landmark Tracking" if st.session_state.live_translate_mode == "word_signs" else "MediaPipe Hand Landmark Tracking"
        conn_text = f"Connected (Real-Time • {engine_str})" if ctx.state.playing else "Camera Offline • Ready to Connect"

        st.markdown(
            f"""
            <div class="sb-camera-panel-footer" style="border-radius: 0 0 12px 12px; margin-bottom: 12px;">
                <span style="display: flex; align-items: center; gap: 6px;">
                    <span style="display: inline-block; width: 6px; height: 6px; border-radius: 50%; background-color: {cam_dot_color};"></span>
                    <span>{conn_text}</span>
                </span>
                <span style="color: #38CFFF; font-family: monospace; font-size: 10px;">{dev_info['device_label']}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Guidance & Controls Bar
        if not ctx.state.playing:
            st.caption("💡 Click 'START' above to activate your camera feed.")
        else:
            if st.session_state.live_translate_mode == "word_signs":
                st.caption("🟢 Word Signs active. Perform isolated signs smoothly; the debouncer will verify gesture stability.")
            else:
                st.caption("🟢 Alphabet Mode active. Present hand in frame; hold pose steady to confirm characters.")

        # Camera Framing & Lighting Guidelines Expander
        with st.expander("Signer Framing & Lighting Guidelines", icon="💡"):
            if st.session_state.live_translate_mode == "word_signs":
                st.markdown(
                    """
                    - **Distance:** Sit approximately 2–3 feet from the webcam so head, shoulders, and hands are visible.
                    - **Lighting:** Ensure frontal lighting on hands and face; avoid bright backlights or dark shadows.
                    - **Pacing:** Perform each gesture smoothly and hold for approximately 1 second to trigger the stability voter.
                    - **Scope:** This model classifies **isolated signs** (one word per gesture). Return hands to neutral between signs.
                    """
                )
            else:
                st.markdown(
                    """
                    - **Distance:** Position your hand clearly in front of the camera, approximately 1.5–2.5 feet away.
                    - **Orientation:** Hold your hand naturally facing the camera. MediaPipe tracks 21 skeletal joints.
                    - **Stability:** A 5-frame moving consensus voter requires 4 matching predictions before proposing a character.
                    - **Repeated Letters:** To enter double letters (like **LL** or **EE**), withdraw your hand or relax pose momentarily to re-arm the debouncer.
                    """
                )

    # --------------------------------------------------------------------------
    # RIGHT COLUMN: RECOGNITION & TELEMETRY PANEL
    # --------------------------------------------------------------------------
    with col_rec:
        @st.fragment(run_every="500ms" if ctx.state.playing else None)
        def render_live_recognition_panel():
            # ======================================================================
            # BRANCH A: WORD SIGNS MODE (PHASE 1 - 100% PRESERVED)
            # ======================================================================
            if st.session_state.live_translate_mode == "word_signs":
                is_playing = bool(ctx.state.playing)
                if not is_playing:
                    # Prevent stale predictions: reset transient candidate state when camera is offline or stopped
                    webrtc_shared_state.reset_transient_state()
                    cur_snap = None
                else:
                    cur_snap, _ = webrtc_shared_state.get_snapshot()

                _, cur_hist = webrtc_shared_state.get_snapshot()

                # Debouncer Pipeline Stage Visual Indicator
                step_collect = "sb-step-active" if cur_snap and cur_snap.status == "Buffering..." else ""
                step_eval = "sb-step-active" if cur_snap and ("Hold" in cur_snap.status or cur_snap.status == "Provisional") else ""
                step_confirm = "sb-step-active" if cur_snap and cur_snap.status == "Confirmed" else ""

                st.markdown(
                    f"""
                    <div class="sb-debouncer-steps">
                        <span class="sb-step-item {step_collect}">1. Collecting</span>
                        <span class="sb-step-arrow">→</span>
                        <span class="sb-step-item {step_eval}">2. Analysing</span>
                        <span class="sb-step-arrow">→</span>
                        <span class="sb-step-item {step_eval}">3. Stability</span>
                        <span class="sb-step-arrow">→</span>
                        <span class="sb-step-item {step_confirm}">4. Confirmed</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Evaluate Debouncer Snapshot for Unambiguous UI Contract
                is_confirmed = False
                display_sign = "Camera Offline" if not is_playing else "Awaiting Gesture..."
                status_badge_text = "OFFLINE" if not is_playing else "AWAITING GESTURE"
                badge_class = "sb-badge-indigo"
                sign_color = TEXT_MUTED
                caption_msg = "Camera is offline. Click 'START' above to activate live recognition." if not is_playing else "Position upper body and hands inside camera frame."
                conf_pct = 0.0

                if is_playing and cur_snap is not None:
                    is_confirmed = (cur_snap.status == "Confirmed" or cur_snap.status.startswith("Held"))
                    conf_pct = cur_snap.confidence * 100.0

                    if is_confirmed and cur_snap.confirmed_label:
                        display_sign = cur_snap.confirmed_label
                        status_badge_text = "CONFIRMED GESTURE"
                        badge_class = "sb-badge-success"
                        sign_color = STATUS_SUCCESS
                        caption_msg = "Stable gesture verified across temporal consensus window."
                    elif (cur_snap.status.startswith("Stabilizing") or (cur_snap.stability_count > 0 and cur_snap.stability_count < cur_snap.required_stability)) and (cur_snap.provisional_label or cur_snap.raw_label):
                        display_sign = cur_snap.provisional_label or cur_snap.raw_label
                        status_badge_text = f"STABILIZING ({cur_snap.stability_count}/{cur_snap.required_stability})"
                        badge_class = "sb-badge-cyan"
                        sign_color = PRIMARY_CYAN
                        caption_msg = f"Candidate stabilizing ({cur_snap.stability_count}/{cur_snap.required_stability} consecutive matching frames)..."
                    elif cur_snap.raw_label and cur_snap.raw_label != "Unknown":
                        display_sign = f"{cur_snap.raw_label} (?)"
                        status_badge_text = "UNCERTAIN CANDIDATE"
                        badge_class = "sb-badge-warning"
                        sign_color = "#E0A82E"  # Amber
                        caption_msg = f"Candidate score ({conf_pct:.1f}%) is below {conf_thresh*100:.0f}% confidence threshold. Hold steady to stabilize."
                    else:
                        display_sign = "Awaiting Gesture..."
                        status_badge_text = "AWAITING GESTURE"
                        badge_class = "sb-badge-indigo"
                        sign_color = TEXT_MUTED
                        caption_msg = "Perform an isolated sign smoothly in front of the camera."

                # Current Recognition Card Container
                st.markdown(
                    f"""
                    <div class="sb-live-recognition-card">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
                            <span style="font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #8A99B2;">
                                Current Recognition
                            </span>
                            <span class="sb-badge {badge_class}">
                                <span class="sb-badge-dot"></span>
                                {status_badge_text}
                            </span>
                        </div>
                    """,
                    unsafe_allow_html=True,
                )

                if cur_snap is not None:
                    st.markdown(
                        f"""
                        <div style="font-size: 32px; font-weight: 800; color: {sign_color}; letter-spacing: 0.02em; line-height: 1.1; margin: 4px 0 10px 0;">
                            {html.escape(display_sign)}
                        </div>
                        <div style="margin-bottom: 12px;">
                            <div style="display: flex; justify-content: space-between; font-size: 11px; color: #8A99B2; margin-bottom: 4px;">
                                <span>MODEL CONFIDENCE</span>
                                <span style="font-weight: 700; color: #F5F7FC;">{conf_pct:.1f}%</span>
                            </div>
                            <div class="sb-progress-container" style="height: 6px; margin: 0 0 6px 0;">
                                <div class="sb-progress-bar" style="width: {min(conf_pct, 100.0)}%; background-color: {sign_color};"></div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    # Show historical last confirmed sign if currently evaluating an uncertain or stabilizing gesture
                    if not is_confirmed and cur_snap.last_confirmed_sign:
                        st.markdown(
                            f"""
                            <div style="font-size: 11px; color: #9BAAC2; margin-bottom: 8px;">
                                Last Confirmed Sign: <strong style="color: #45D6A0;">{html.escape(cur_snap.last_confirmed_sign)}</strong>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    # Top Predictions Breakdown
                    if cur_snap.top3:
                        st.markdown(
                            """
                            <div style="font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: #9BAAC2; margin: 12px 0 6px 0;">
                                Top Predictions
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        for idx, (lbl, prob) in enumerate(cur_snap.top3, 1):
                            p_pct = prob * 100.0
                            st.markdown(
                                f"""
                                <div class="sb-top-prediction-row">
                                    <span><strong style="color: #F5F7FC;">{idx}. {html.escape(lbl)}</strong></span>
                                    <span style="font-family: monospace; font-size: 12px; color: #38CFFF;">{p_pct:.1f}%</span>
                                </div>
                                <div class="sb-progress-container" style="height: 3px; margin: 2px 0 8px 0;">
                                    <div class="sb-progress-bar" style="width: {p_pct}%;"></div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                    st.caption(f"ℹ️ {caption_msg}")
                    if is_confirmed and cur_snap.confirmed_label:
                        render_live_announcer(cur_snap.confirmed_label)
                else:
                    if is_playing:
                        st.markdown(
                            f"""
                            <div style="font-size: 28px; font-weight: 700; color: #9BAAC2; margin: 4px 0 10px 0;">
                                Awaiting Gesture...
                            </div>
                            <div style="margin-bottom: 12px;">
                                <div style="display: flex; justify-content: space-between; font-size: 11px; color: #8A99B2; margin-bottom: 4px;">
                                    <span>MODEL CONFIDENCE</span>
                                    <span style="font-weight: 700; color: #38CFFF;">REAL-TIME PROCESSING</span>
                                </div>
                                <div class="sb-progress-container" style="height: 6px; margin: 0 0 6px 0;">
                                    <div class="sb-progress-bar" style="width: 5%; background-color: #38CFFF;"></div>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.caption("ℹ️ Camera stream connected. Perform an isolated sign smoothly within the camera frame.")
                    else:
                        st.markdown(
                            f"""
                            <div style="font-size: 28px; font-weight: 700; color: #8A99B2; margin: 4px 0 10px 0;">
                                Camera Offline
                            </div>
                            <div style="margin-bottom: 12px;">
                                <div style="display: flex; justify-content: space-between; font-size: 11px; color: #8A99B2; margin-bottom: 4px;">
                                    <span>MODEL CONFIDENCE</span>
                                    <span style="font-weight: 700; color: #8A99B2;">--</span>
                                </div>
                                <div class="sb-progress-container" style="height: 6px; margin: 0 0 6px 0;">
                                    <div class="sb-progress-bar" style="width: 0%; background-color: #8A99B2;"></div>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.caption("ℹ️ Camera is offline or stopped. Click 'START' above to activate live recognition.")

                st.markdown("</div>", unsafe_allow_html=True)

                # Sentence Builder (Prominent & Always Visible)
                tokens_list = webrtc_shared_state.get_tokens() if hasattr(webrtc_shared_state, "get_tokens") else []
                # Guard: only strictly confirmed tokens enter the translated sentence
                confirmed_tokens = [
                    t for t in tokens_list
                    if getattr(t, "status", "CONFIRMED") == "CONFIRMED" and getattr(t, "label", None)
                ]
                confirmed_signs = [s for _, s, _ in cur_hist if s]

                if confirmed_tokens:
                    # Clean immediate duplicate bursts
                    clean_tokens = []
                    for t in confirmed_tokens:
                        if not clean_tokens or clean_tokens[-1].label != t.label or abs(t.start_time - clean_tokens[-1].end_time) > 0.4:
                            clean_tokens.append(t)
                    translated_sentence = translator.translate(clean_tokens) if translator else " ".join([t.label for t in clean_tokens])
                    gloss_labels = [t.label for t in clean_tokens]
                elif confirmed_signs:
                    clean_signs = []
                    for s in confirmed_signs:
                        if not clean_signs or clean_signs[-1] != s:
                            clean_signs.append(s)
                    translated_sentence = translator.translate(clean_signs) if translator else " ".join(clean_signs)
                    gloss_labels = clean_signs
                else:
                    translated_sentence = ""
                    gloss_labels = []

                trans_text_display = f'"{html.escape(translated_sentence)}"' if translated_sentence else '<span style="color: #8A99B2; font-weight: 400; font-style: italic;">Your English translation will appear here.</span>'
                gloss_display = html.escape(" → ".join(gloss_labels)) if gloss_labels else '<span style="color: #8A99B2; font-style: italic;">Awaiting confirmed gestures...</span>'

                st.markdown(
                    f"""
                    <div class="sb-sentence-builder-card" style="margin-top: 14px;">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                            <span style="font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #38CFFF;">
                                Sentence Builder (English Translation)
                            </span>
                            <span class="sb-badge sb-badge-indigo">
                                {len(gloss_labels)} Gestures
                            </span>
                        </div>
                        <div style="font-size: 17px; font-weight: 600; color: #F5F7FC; line-height: 1.4; margin-bottom: 8px; min-height: 28px;">
                            {trans_text_display}
                        </div>
                        <div style="font-size: 11px; color: #9BAAC2;">
                            Gloss Sequence: <span style="font-family: monospace; color: #38CFFF;">{gloss_display}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if gloss_labels:
                    col_clr_sent, _ = st.columns([1.2, 2.8])
                    with col_clr_sent:
                        if st.button("🗑️ Clear Sentence", key="clear_live_sentence_btn", use_container_width=True):
                            webrtc_shared_state.clear_history()
                            debouncer.reset()
                            st.rerun()

                # Vocabulary Accordion (cached CSV read outside fragment I/O bottleneck)
                project_root = Path(__file__).resolve().parent.parent.parent
                vocab_csv = project_root / "configs" / "vocabulary.csv"
                if vocab_csv.exists():
                    with st.expander("25 Supported Isolated Signs", icon="📖"):
                        vdf = load_supported_vocabulary_df(str(vocab_csv))
                        st.dataframe(
                            vdf[["class_id", "sign_label"]],
                            column_config={"class_id": "ID", "sign_label": "Sign Name"},
                            hide_index=True,
                            use_container_width=True,
                            height=160,
                        )

            # ======================================================================
            # BRANCH B: ALPHABET & NUMERALS MODE (PHASE 2 EXPERIMENTAL)
            # ======================================================================
            else:
                if alphabet_extractor is None or alphabet_accumulator is None:
                    render_alert(
                        "Phase 2 Alphabet & Numeral engine could not be initialized. "
                        "Please verify that the Phase 2 checkpoint ('checkpoints/best_alphabet_mlp.pt') and MediaPipe models are installed.",
                        level="warning",
                        title="Alphabet Engine Unavailable",
                    )
                elif st.session_state.alphabet_runtime_mode == "canonical" and canon_meta.get("fallback_occurred"):
                    render_alert(
                        "Candidate canonical checkpoint was unavailable. "
                        "Fell back safely to baseline mode without interruption.",
                        level="warning",
                        title="Candidate Checkpoint Fallback",
                    )

                is_playing = bool(ctx.state.playing)
                if not is_playing:
                    # Prevent stale predictions when camera is stopped or disconnected
                    alphabet_state.reset_transient_state()

                a_snap = alphabet_state.get_snapshot()

                # Consensus Pipeline Stage Visual Indicator
                wf_status = a_snap.get("workflow_status", "STANDBY")
                step_detect = "sb-step-active" if a_snap.get("hand_detected") else ""
                step_stab = "sb-step-active" if wf_status == "UNSTABLE" else ""
                step_ready = "sb-step-active" if wf_status == "STABLE" else ""
                step_commit = "sb-step-active" if wf_status == "COMMITTED" else ""

                st.markdown(
                    f"""
                    <div class="sb-debouncer-steps">
                        <span class="sb-step-item {step_detect}">1. Hand Detected</span>
                        <span class="sb-step-arrow">→</span>
                        <span class="sb-step-item {step_stab}">2. Stabilizing (4/5)</span>
                        <span class="sb-step-arrow">→</span>
                        <span class="sb-step-item {step_ready}">3. Stable Ready</span>
                        <span class="sb-step-arrow">→</span>
                        <span class="sb-step-item {step_commit}">4. Committed</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                cand = a_snap.get("candidate")
                raw_cand = a_snap.get("raw_candidate") or (a_snap.get("top3", [[None]])[0][0] if a_snap.get("top3") else None)
                score = float(a_snap.get("score", 0.0))
                score_pct = score * 100.0
                status_val = a_snap.get("status", "STANDBY")
                hand_detected = a_snap.get("hand_detected", False)

                # Explicit Phase 2 Recognition Contract: Offline / Paused / Tracking Loss / Uncertain / Unstable / Stable / Committed
                if not is_playing:
                    display_title = "Camera Offline"
                    status_badge_text = "OFFLINE"
                    badge_class = "sb-badge-indigo"
                    display_color = "#8A99B2"
                    caption_msg = "Camera is offline or stopped. Click 'START' above to resume; your character buffer is preserved."
                elif wf_status == "PAUSED" or status_val == "PAUSED":
                    display_title = "Inference Paused"
                    status_badge_text = "PAUSED"
                    badge_class = "sb-badge-warning"
                    display_color = STATUS_WARNING
                    caption_msg = "Inference paused. Click 'Resume' to continue."
                elif not hand_detected or wf_status == "NO_HAND" or status_val == "NO_HAND":
                    display_title = "No Hand Detected"
                    status_badge_text = "NO HAND (BUFFER SAFE)"
                    badge_class = "sb-badge-error"
                    display_color = "#8A99B2"
                    caption_msg = "Temporary tracking pause or no hand in view — accumulated characters are preserved."
                elif wf_status == "UNCERTAIN" or status_val in ("UNCERTAIN", "LOW_CONFIDENCE") or (not cand and status_val != "STABILIZING" and wf_status != "UNSTABLE"):
                    c_lbl = f"Letter: {raw_cand} (?)" if (raw_cand and str(raw_cand).isalpha()) else (f"Number: {raw_cand} (?)" if raw_cand else "Uncertain Pose")
                    display_title = c_lbl
                    status_badge_text = "UNCERTAIN POSE"
                    badge_class = "sb-badge-warning"
                    display_color = STATUS_WARNING
                    caption_msg = (
                        f"Uncertain candidate ({score_pct:.1f}% < {st.session_state.alphabet_threshold*100:.0f}%). "
                        "Cannot commit automatically — hold pose steady to stabilize."
                    )
                elif wf_status == "UNSTABLE" or status_val == "STABILIZING":
                    c_lbl = f"Letter: {cand or raw_cand}..." if (cand or raw_cand) and str(cand or raw_cand).isalpha() else f"Number: {cand or raw_cand}..."
                    display_title = f"Unstable: {c_lbl}"
                    status_badge_text = "UNSTABLE (4/5)"
                    badge_class = "sb-badge-cyan"
                    display_color = PRIMARY_CYAN
                    caption_msg = "Candidate forming across 5-frame consensus window. Hold steady until status turns STABLE."
                elif wf_status == "COMMITTED" or status_val == "LOCKED":
                    display_title = f"Committed: {cand}" if cand else "Committed"
                    status_badge_text = "COMMITTED (HOLD LOCKED)"
                    badge_class = "sb-badge-indigo"
                    display_color = PRIMARY_CYAN
                    caption_msg = (
                        f"'{cand}' already committed — held pose is locked against accidental duplicates. "
                        "Relax hand briefly, sign your next letter, or click 'Re-arm Repeat' for double letters (e.g., BOOK)."
                    )
                elif wf_status == "STABLE" or status_val == "STABLE":
                    display_title = f"Letter: {cand}" if cand and str(cand).isalpha() else f"Number: {cand}"
                    status_badge_text = "STABLE • READY"
                    badge_class = "sb-badge-success"
                    display_color = STATUS_SUCCESS
                    caption_msg = "Stable character verified! Click 'Add Character' below to commit it to the character buffer."
                else:
                    display_title = "Awaiting Handshape..."
                    status_badge_text = "STANDBY"
                    badge_class = "sb-badge-indigo"
                    display_color = "#9BAAC2"
                    caption_msg = "Present hand in frame; hold pose steady to propose characters."

                # Phase 2 Current Recognition Card
                st.markdown(
                    f"""
                    <div class="sb-live-recognition-card">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
                            <span style="font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #8A99B2;">
                                Alphabet Recognition (Phase 2)
                            </span>
                            <span class="sb-badge {badge_class}">
                                <span class="sb-badge-dot"></span>
                                {status_badge_text}
                            </span>
                        </div>
                        <div style="font-size: 32px; font-weight: 800; color: {display_color}; letter-spacing: 0.02em; line-height: 1.1; margin: 4px 0 10px 0;">
                            {html.escape(display_title)}
                        </div>
                        <div style="margin-bottom: 12px;">
                            <div style="display: flex; justify-content: space-between; font-size: 11px; color: #8A99B2; margin-bottom: 4px;">
                                <span>MODEL SCORE</span>
                                <span style="font-weight: 700; color: #F5F7FC;">{score_pct:.1f}%</span>
                            </div>
                            <div class="sb-progress-container" style="height: 6px; margin: 0 0 6px 0;">
                                <div class="sb-progress-bar" style="width: {min(score_pct, 100.0)}%; background-color: {display_color};"></div>
                            </div>
                        </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Top-3 Manual Suggestions (explicit user override only, never auto-committed)
                top3 = a_snap.get("top3", [])
                if top3 and is_playing and hand_detected and wf_status not in ("PAUSED", "OFFLINE"):
                    top3_title = (
                        "Top-3 Candidate Suggestions (Explicit Manual Override Only):"
                        if wf_status in ("UNCERTAIN", "UNSTABLE")
                        else "Top-3 Candidate Suggestions (Click to Add):"
                    )
                    st.markdown(
                        f"""
                        <div style="font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: #9BAAC2; margin: 8px 0 6px 0;">
                            {top3_title}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    t_cols = st.columns(3)
                    for c_idx, (t_lbl, t_sc) in enumerate(top3):
                        with t_cols[c_idx]:
                            if st.button(
                                f"{t_lbl} ({t_sc*100:.0f}%)",
                                key=f"top3_add_btn_{c_idx}_{t_lbl}",
                                help=f"Explicitly add '{t_lbl}' to character buffer",
                                use_container_width=True,
                            ):
                                alphabet_state.add_committed_token(
                                    t_lbl,
                                    score=t_sc,
                                    top3=top3,
                                    source=f"Manual Top-3 (#{c_idx+1})",
                                    allow_repeat_override=True,
                                )
                                for acc in (alphabet_accumulator, canonical_accumulator):
                                    if acc is not None:
                                        acc.consensus_filter.commit_character(t_lbl)
                                st.rerun()

                st.caption(f"ℹ️ {caption_msg}")
                st.markdown("</div>", unsafe_allow_html=True)

                # Hands-Free Auto-Commit Toggle
                auto_commit_val = st.toggle(
                    "⚡ Hands-Free Auto-Commit (Commits once per stable hold; requires neutral release for repeats)",
                    value=st.session_state.get("alphabet_auto_commit", False),
                    key="auto_commit_toggle",
                    help="When enabled, stable characters commit automatically once per pose without silent duplicates.",
                )
                if auto_commit_val != st.session_state.get("alphabet_auto_commit", False):
                    st.session_state.alphabet_auto_commit = auto_commit_val
                    st.session_state.live_shared_config.update(auto_commit=auto_commit_val)

                # Character Commit & Session Controls
                st.markdown(
                    """
                    <div style="margin: 10px 0 6px 0; font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #8A99B2;">
                        Character Commitment & Re-arm:
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                prim_cols = st.columns([1.4, 1.2, 1.0])

                with prim_cols[0]:
                    add_disabled = (not is_playing or not a_snap.get("can_commit", False) or st.session_state.alphabet_is_paused)
                    if st.button("✍️ Add Character", disabled=add_disabled, key="add_char_btn", type="primary", use_container_width=True):
                        if alphabet_state.commit_stable_candidate():
                            for acc in (alphabet_accumulator, canonical_accumulator):
                                if acc is not None and cand:
                                    acc.consensus_filter.commit_character(cand)
                            st.rerun()

                with prim_cols[1]:
                    rearm_disabled = (wf_status != "COMMITTED" and a_snap.get("is_armed", True))
                    if st.button(
                        "🔓 Re-arm Repeat",
                        disabled=rearm_disabled,
                        key="rearm_char_btn",
                        help="Unlock held pose so you can deliberately commit the same character again (e.g., BOOK, LETTER, HAPPY).",
                        use_container_width=True,
                    ):
                        alphabet_state.rearm_repeat()
                        for acc in (alphabet_accumulator, canonical_accumulator):
                            if acc is not None:
                                acc.rearm_repeat()
                        st.rerun()

                with prim_cols[2]:
                    is_p = st.session_state.alphabet_is_paused
                    btn_txt = "▶️ Resume" if is_p else "⏸️ Pause"
                    if st.button(btn_txt, key="pause_resume_btn", use_container_width=True):
                        st.session_state.alphabet_is_paused = not is_p
                        alphabet_state.session.set_paused(st.session_state.alphabet_is_paused)
                        st.session_state.live_shared_config.set_paused(st.session_state.alphabet_is_paused)
                        st.session_state.alphabet_shared_config = st.session_state.live_shared_config
                        for acc in (alphabet_accumulator, canonical_accumulator):
                            if acc is not None:
                                if st.session_state.alphabet_is_paused:
                                    acc.pause()
                                else:
                                    acc.resume()
                        st.rerun()

                st.markdown(
                    """
                    <div style="margin: 10px 0 6px 0; font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #8A99B2;">
                        Buffer & Word Controls:
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                edit_cols = st.columns(5)

                with edit_cols[0]:
                    del_disabled = not bool(a_snap.get("buffer_tokens"))
                    if st.button("⌫ Delete", disabled=del_disabled, key="backspace_char_btn", help="Delete last character from active buffer", use_container_width=True):
                        if alphabet_state.delete_last_character():
                            for acc in (alphabet_accumulator, canonical_accumulator):
                                if acc is not None:
                                    acc.rearm_repeat()
                            st.rerun()

                with edit_cols[1]:
                    undo_disabled = not bool(a_snap.get("can_undo", False))
                    if st.button("↩️ Undo", disabled=undo_disabled, key="undo_char_btn", help="Undo last buffer, word, or clear action", use_container_width=True):
                        if alphabet_state.undo():
                            for acc in (alphabet_accumulator, canonical_accumulator):
                                if acc is not None:
                                    acc.rearm_repeat()
                            st.rerun()

                with edit_cols[2]:
                    space_disabled = (not bool(a_snap.get("buffer_tokens")) and not bool(a_snap.get("completed_words")))
                    if st.button("⎵ Space", disabled=space_disabled, key="space_char_btn", help="Finalize active word and add space boundary", use_container_width=True):
                        if alphabet_state.add_space():
                            for acc in (alphabet_accumulator, canonical_accumulator):
                                if acc is not None:
                                    acc.rearm_repeat()
                            st.rerun()

                with edit_cols[3]:
                    finish_disabled = not bool(a_snap.get("buffer_tokens"))
                    if st.button("✅ Finish Word", disabled=finish_disabled, key="finish_word_btn", help="Commit current character buffer to Completed Words", use_container_width=True):
                        if alphabet_state.finish_word():
                            for acc in (alphabet_accumulator, canonical_accumulator):
                                if acc is not None:
                                    acc.rearm_repeat()
                            st.rerun()

                with edit_cols[4]:
                    clr_disabled = (not bool(a_snap.get("buffer_tokens")) and not bool(a_snap.get("completed_words")))
                    if st.button("🗑️ Clear", disabled=clr_disabled, key="clear_char_btn", help="Clear character buffer and completed words (Undoable)", use_container_width=True):
                        alphabet_state.clear_tokens()
                        for acc in (alphabet_accumulator, canonical_accumulator):
                            if acc is not None:
                                acc.reset_text()
                        st.rerun()

                # Synchronize legacy session state mirrors cleanly from authoritative session snapshot
                a_snap = alphabet_state.get_snapshot()
                st.session_state.alphabet_constructed_text = a_snap.get("full_text", "")
                st.session_state.alphabet_history = a_snap.get("history", [])

                ann_msg, next_tracker = maybe_announce_alphabet_event(
                    a_snap,
                    st.session_state.get("alphabet_announcer_state"),
                )
                st.session_state.alphabet_announcer_state = next_tracker
                if ann_msg:
                    render_live_announcer(ann_msg, politeness="polite")

                buf_tokens = a_snap.get("buffer_tokens", [])
                buf_text = a_snap.get("buffer_text", "")
                completed_records = a_snap.get("completed_word_records", [])
                raw_completed = a_snap.get("completed_text", "").strip()
                corrected_completed = a_snap.get("corrected_completed_text", "").strip()

                # Card A: Active Character Buffer (Strictly Separate from Completed Words)
                token_chips_html = "".join(
                    f'<span style="display:inline-block; background:#151D32; border:1px solid #38CFFF; color:#F5F7FC; '
                    f'border-radius:6px; padding:4px 10px; margin:2px 4px 2px 0; font-family:monospace; font-size:16px; font-weight:700;">'
                    f'{html.escape(tok)}</span>'
                    for tok in buf_tokens
                )
                buf_inner_html = (
                    token_chips_html
                    if buf_tokens
                    else '<span style="color:#8A99B2; font-weight:400; font-size:13px;">(Add stable characters to build the next word...)</span>'
                )
                st.markdown(
                    f"""
                    <div class="sb-sentence-builder-card" style="margin-top: 12px;">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                            <span style="font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #38CFFF;">
                                Active Character Buffer
                            </span>
                            <span class="sb-badge sb-badge-cyan">
                                {len(buf_tokens)} Chars
                            </span>
                        </div>
                        <div style="background:#0B111E; border:1px solid #26334C; border-radius:8px; padding:10px 12px; min-height:46px;">
                            {buf_inner_html}
                        </div>
                        <div style="font-size: 12px; color: #9BAAC2; margin-top: 6px;">
                            Raw Buffer String: <strong style="font-family:monospace; color:#F5F7FC;">{html.escape(buf_text) if buf_text else '—'}</strong>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Card B: Completed Words (Strictly Separate from Active Buffer + Optional Suggestions)
                raw_words_html = (
                    f'<span style="font-family:monospace; font-size:18px; font-weight:700; color:#45D6A0;">{html.escape(raw_completed)}</span>'
                    if raw_completed
                    else '<span style="color:#8A99B2; font-style:italic; font-size:13px;">Click Space or Finish Word to finalize a completed word here.</span>'
                )
                corr_strip_html = ""
                if corrected_completed and corrected_completed != raw_completed:
                    corr_strip_html = (
                        f'<div style="font-size:12px; color:#9BAAC2; margin-top:8px; padding-top:8px; border-top:1px solid #26334C;">'
                        f'User-Confirmed Corrected Words: <strong style="font-family:monospace; color:#38CFFF;">{html.escape(corrected_completed)}</strong>'
                        f'</div>'
                    )
                st.markdown(
                    f"""
                    <div class="sb-sentence-builder-card" style="margin-top: 10px;">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                            <span style="font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #45D6A0;">
                                Completed Words (Raw Fingerspelling)
                            </span>
                            <span class="sb-badge sb-badge-success">
                                {len(completed_records)} Words
                            </span>
                        </div>
                        <div style="background:#0B111E; border:1px solid #26334C; border-radius:8px; padding:10px 12px; min-height:42px;">
                            {raw_words_html}
                        </div>
                        {corr_strip_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Optional User-Confirmed Dictionary Suggestions (Never Applied Automatically)
                sugg_info = a_snap.get("suggestions", {})
                if completed_records and sugg_info.get("target_kind") == "completed_word" and sugg_info.get("suggestions"):
                    st.caption(
                        f"Optional dictionary suggestions for raw word '{sugg_info['raw_word']}' "
                        "(raw characters remain preserved separately):"
                    )
                    s_list = sugg_info["suggestions"]
                    s_cols = st.columns(len(s_list))
                    for s_idx, s_item in enumerate(s_list):
                        s_word = s_item["word"]
                        with s_cols[s_idx]:
                            if st.button(
                                f"Apply '{s_word}'",
                                key=f"apply_sugg_{len(completed_records)-1}_{s_word}",
                                help=f"Optional correction only; keeps raw '{sugg_info['raw_word']}' stored separately.",
                                use_container_width=True,
                            ):
                                alphabet_state.apply_word_correction(s_word)
                                st.rerun()

                # Experimental Dynamic J / Z Suggestion Panel (Part 5)
                with st.expander("Dynamic Gestures: J & Z (Experimental)", icon="⚡"):
                    st.markdown(
                        """
                        <div style="font-size: 12px; color: #9BAAC2; margin-bottom: 8px;">
                            Letters <strong>J</strong> and <strong>Z</strong> require trajectory motion.
                            They are evaluated via non-parametric Dynamic Time Warping (DTW) and require manual confirmation.
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    dyn_cols = st.columns(2)
                    with dyn_cols[0]:
                        if st.button("Confirm Letter [ J ]", key="confirm_j_btn", use_container_width=True):
                            alphabet_state.add_committed_token("J", score=1.0, source="Dynamic DTW", allow_repeat_override=True)
                            for acc in (alphabet_accumulator, canonical_accumulator):
                                if acc is not None:
                                    acc.consensus_filter.commit_character("J")
                            st.rerun()

                    with dyn_cols[1]:
                        if st.button("Confirm Letter [ Z ]", key="confirm_z_btn", use_container_width=True):
                            alphabet_state.add_committed_token("Z", score=1.0, source="Dynamic DTW", allow_repeat_override=True)
                            for acc in (alphabet_accumulator, canonical_accumulator):
                                if acc is not None:
                                    acc.consensus_filter.commit_character("Z")
                            st.rerun()

                # Coverage & Limitations Accordion
                with st.expander("Phase 2 Supported Vocabulary & Limitations", icon="📖"):
                    st.markdown(
                        """
                        - **24 Static Letters:** A, B, C, D, E, F, G, H, I, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y
                        - **10 Numbers:** 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 (Note: Number 10 is signed with both hands showing 10 fingers)
                        - ⚠️ **Digit 0: Currently Unsupported** — The source ISLAN dataset contains numbers 1–10; genuine single-hand zero gestures are not yet acquired.
                        - 🧪 **Dynamic J & Z:** Experimental DTW trajectory matching only. Requires manual confirmation.
                        """
                    )

        render_live_recognition_panel()

    # ==========================================================================
    # FULL-WIDTH BOTTOM SECTION: SESSION TIMELINE (AUTO-SYNCED WHEN STREAMING)
    # ==========================================================================
    @st.fragment(run_every="1000ms" if ctx.state.playing else None)
    def render_session_activity_timeline():
        st.write("")
        st.markdown(
            """
            <div class="sb-timeline-container">
                <div class="sb-timeline-header">
                    <div>
                        <div class="sb-section-title" style="font-size: 16px; margin: 0;">Session Activity Timeline</div>
                        <div style="font-size: 11px; color: #8A99B2; margin-top: 2px;">
                            Chronological session log • Actual recognition events only.
                        </div>
                    </div>
                </div>
            """,
            unsafe_allow_html=True,
        )

        if st.session_state.live_translate_mode == "word_signs":
            _, live_history = webrtc_shared_state.get_snapshot()
            if live_history:
                hist_records = []
                for ts, s_lbl, conf in reversed(live_history):
                    hist_records.append({
                        "Timestamp": ts,
                        "Confirmed Sign": s_lbl,
                        "Model Score": f"{conf*100:.1f}%",
                        "Input Source": "Live Webcam",
                        "English Translation": translator.translate([s_lbl]),
                    })
                df_hist = pd.DataFrame(hist_records)
                st.dataframe(df_hist, use_container_width=True, height=180)

                col_clr1, _ = st.columns([1, 4])
                with col_clr1:
                    if st.button("🗑️ Clear Live Timeline", key="clear_live_timeline_btn", type="secondary", use_container_width=True):
                        webrtc_shared_state.clear_history()
                        debouncer.reset()
                        st.rerun()
            else:
                render_empty_state(
                    title="Word Signs Timeline Empty",
                    description="No word gestures confirmed yet. Position yourself and perform isolated signs to populate your timeline.",
                    icon_name="history",
                )
        else:
            fresh_snap = alphabet_state.get_snapshot()
            alpha_hist = fresh_snap.get("history", [])
            st.session_state.alphabet_history = alpha_hist
            if alpha_hist:
                df_alpha = pd.DataFrame(reversed(alpha_hist))
                st.dataframe(
                    df_alpha,
                    column_config={
                        "time": "Time",
                        "char": "Confirmed Character",
                        "score": "Model Score",
                        "source": "Confirmation Source",
                        "buffer": "Active Buffer",
                        "completed_words": "Completed Words",
                    },
                    hide_index=True,
                    use_container_width=True,
                    height=180,
                )

                col_clr1, _ = st.columns([1, 4])
                with col_clr1:
                    if st.button("🗑️ Clear Alphabet History", key="clear_alpha_timeline_btn", type="secondary", use_container_width=True):
                        st.session_state.alphabet_history.clear()
                        st.session_state.alphabet_constructed_text = ""
                        if "alphabet_shared_state" in st.session_state:
                            st.session_state.alphabet_shared_state.clear_tokens()
                        for acc in (alphabet_accumulator, canonical_accumulator):
                            if acc is not None:
                                acc.reset_text()
                        st.rerun()
            else:
                render_empty_state(
                    title="Alphabet History Empty",
                    description="No characters have been added to the buffer yet. Hold your hand steady to propose candidates.",
                    icon_name="history",
                )

        st.markdown("</div>", unsafe_allow_html=True)

    render_session_activity_timeline()
