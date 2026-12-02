"""SignBridge AI — Unified Video & Media Upload Workspace View.

Midnight Signal Official Implementation supporting:
- Mode A: Isolated Word Signs (Phase 1 25-Class BiLSTM + Bahdanau Attention)
- Mode B: Alphabet & Numeral Recognition (Phase 2 Static MLP + Multi-Frame Consensus + Dynamic DTW)

Strictly 100% ISL human communication focus.
"""

import html
import io
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from SignBridgeAI.src.inference.predict import RealTimeSignRecognizer, process_video_file
from SignBridgeAI.src.inference.continuous import RecognizedToken, TokenSequence
from SignBridgeAI.src.translation.translator import GlossToEnglishTranslator
from SignBridgeAI.src.alphabet.upload import (
    validate_image_file,
    process_alphabet_image,
    process_alphabet_video_static,
    process_alphabet_video_dynamic,
)
from SignBridgeAI.src.alphabet.predict import AlphabetPredictor
from SignBridgeAI.src.features.extract_alphabet_features import AlphabetFeatureExtractor
from SignBridgeAI.app.components.tokens import (
    BORDER,
    PRIMARY_CYAN,
    STATUS_SUCCESS,
    STATUS_WARNING,
    STATUS_ERROR,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)
from SignBridgeAI.app.components.icons import get_lucide_svg
from SignBridgeAI.app.components.cards import render_metric_card, render_telemetry_card
from SignBridgeAI.app.components.feedback import render_alert, render_status_badge

# Configurable maximum file sizes
MAX_UPLOAD_SIZE_MB: int = 50
MAX_VIDEO_SIZE_MB: int = MAX_UPLOAD_SIZE_MB
MAX_IMAGE_SIZE_MB: int = 20
SUPPORTED_EXTENSIONS: Tuple[str, ...] = (".mp4", ".mov")
SUPPORTED_VIDEO_EXTENSIONS: Tuple[str, ...] = SUPPORTED_EXTENSIONS
SUPPORTED_IMAGE_EXTENSIONS: Tuple[str, ...] = (".png", ".jpg", ".jpeg")

# Built-in sample test clips for Phase 1 (Word Signs)
BUILTIN_SAMPLE_CLIPS = [
    {
        "label": "Hello",
        "category": "Greetings",
        "rel_path": "datasets/raw/Greetings/48. Hello/MVI_0029.MOV",
        "icon": "hand",
    },
    {
        "label": "Thank you",
        "category": "Greetings",
        "rel_path": "datasets/raw/Greetings/55. Thank you/MVI_0006.MOV",
        "icon": "heart",
    },
    {
        "label": "Happy",
        "category": "Adjectives",
        "rel_path": "datasets/raw/Adjectives/3. happy/MVI_5183.MOV",
        "icon": "smile",
    },
]

# Built-in sample test clips for Phase 2 (Alphabet & Numerals)
PHASE2_SAMPLE_ITEMS = [
    {
        "label": "Letter A",
        "category": "Static Alphabet",
        "rel_path": "datasets/raw/phase2_alphabet/core/islan/ISLAN/Alphabets_extracted/Alphabets/Double Handed/A/A1.jpg",
        "type": "image",
    },
    {
        "label": "Number 1",
        "category": "Static Numeral",
        "rel_path": "datasets/raw/phase2_alphabet/core/islan/ISLAN/Numbers_extracted/Numbers/1/11.jpg",
        "type": "image",
    },
    {
        "label": "Number 10",
        "category": "Dual-Hand Numeral",
        "rel_path": "datasets/raw/phase2_alphabet/core/islan/ISLAN/Numbers_extracted/Numbers/10/101.jpg",
        "type": "image",
    },
    {
        "label": "Dynamic J",
        "category": "Dynamic Gesture",
        "rel_path": "datasets/raw/phase2_alphabet/dynamic/islan_dynamic/J1.mp4",
        "type": "video",
    },
    {
        "label": "Dynamic Z",
        "category": "Dynamic Gesture",
        "rel_path": "datasets/raw/phase2_alphabet/dynamic/islan_dynamic/z1.mp4",
        "type": "video",
    },
]


def build_phase2_upload_tokens(
    res: Dict[str, Any],
    translator: Optional[GlossToEnglishTranslator],
    staged_type: str,
) -> Dict[str, Any]:
    """Attach canonical tokens & translation to Phase 2 upload result without fabricating None labels."""
    lbl_val = res.get("label")
    res_status = res.get("status", "UNKNOWN")
    if lbl_val and res_status not in ("NO_HAND", "INVALID_INPUT"):
        source_type = "numeral" if str(lbl_val).isdigit() or lbl_val == "10" else "alphabet"
        tok_status = "CONFIRMED" if res_status in ("SUCCESS", "CONFIRMED", "EXPERIMENTAL_DYNAMIC") else "LOW_CONFIDENCE"
        tok = RecognizedToken(
            label=str(lbl_val),
            confidence=float(res.get("score", 0.0)),
            start_time=0.0,
            end_time=float(res.get("duration_sec", 0.0) if staged_type == "video" else 0.0),
            source=source_type,
            status=tok_status,
            top3=list(res.get("top3", [])),
        )
        res["tokens"] = [tok]
        if tok_status == "CONFIRMED":
            res["translation"] = (
                translator.translate([tok]) if translator is not None else f"Character '{lbl_val}'"
            ) or f"Character '{lbl_val}'"
        else:
            res["translation"] = ""
    else:
        res["tokens"] = []
        res["translation"] = ""
    return res


@st.cache_resource(show_spinner="Loading SignBridge AI Alphabet Engine...")
def load_alphabet_upload_engine(mode: str = "baseline"):
    """Load and cache the AlphabetPredictor and AlphabetFeatureExtractor for upload inference."""
    from SignBridgeAI.src.alphabet.predict import create_alphabet_engine

    try:
        predictor, extractor, accumulator, meta = create_alphabet_engine(
            mode=mode,
            fallback_on_missing_candidate=True,
        )
        return predictor, extractor, meta
    except Exception as e:
        return None, None, {"error": str(e), "active_mode": mode}


def validate_video_file(
    file_path: Union[str, Path],
    max_size_mb: int = MAX_VIDEO_SIZE_MB,
) -> Tuple[bool, Optional[str], Optional[Dict[str, Any]]]:
    """Validate an uploaded video file container, streams, and visual metadata."""
    path = Path(file_path)
    if not path.exists():
        return False, f"Video file not found at path: {path.name}", None

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_VIDEO_EXTENSIONS:
        return (
            False,
            f"Unsupported format '{suffix}'. Please upload an MP4 or MOV video.",
            None,
        )

    file_size_bytes = path.stat().st_size
    max_bytes = max_size_mb * 1024 * 1024
    if file_size_bytes <= 0:
        return False, "Uploaded file is empty (0 bytes).", None
    if file_size_bytes > max_bytes:
        file_size_mb = file_size_bytes / (1024 * 1024)
        return (
            False,
            f"File size ({file_size_mb:.1f} MB) exceeds maximum allowed limit of {max_size_mb} MB.",
            None,
        )

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return (
            False,
            "Video container could not be opened or decoded. Codec may be corrupted or unsupported.",
            None,
        )

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        src_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 0.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
        duration_sec = total_frames / src_fps if src_fps > 0 else 0.0

        if total_frames <= 0:
            return False, "Video contains 0 readable frames.", None

        if width <= 0 or height <= 0:
            return False, "Video stream has invalid visual dimensions (0×0).", None

        ret, frame = cap.read()
        if not ret or frame is None:
            return False, "Unable to read initial frame from video stream.", None

        duration_formatted = f"{int(duration_sec // 60):02d}:{int(duration_sec % 60):02d}"
        metadata = {
            "file_name": path.name,
            "file_size_mb": round(file_size_bytes / (1024 * 1024), 2),
            "total_frames": total_frames,
            "fps": round(src_fps, 1),
            "width": width,
            "height": height,
            "resolution": f"{width} × {height}",
            "duration_sec": round(duration_sec, 2),
            "duration_formatted": duration_formatted,
            "format": suffix.upper().replace(".", ""),
        }
        return True, None, metadata

    finally:
        cap.release()


def _cleanup_temp_file():
    """Safely delete active temporary upload file from disk if present."""
    if "upload_temp_cleanup" in st.session_state and st.session_state.upload_temp_cleanup:
        temp_path = Path(st.session_state.upload_temp_cleanup)
        if temp_path.exists():
            try:
                temp_path.unlink()
            except Exception:
                pass
        st.session_state.upload_temp_cleanup = None


def reset_upload_workspace():
    """Reset all upload workspace states and clean up staged files."""
    _cleanup_temp_file()
    st.session_state.upload_staged_path = None
    st.session_state.upload_staged_meta = None
    st.session_state.upload_staged_source = None
    st.session_state.upload_staged_type = None
    st.session_state.upload_recognition_result = None
    st.session_state.upload_error_msg = None


def render_upload_video_page(
    recognizer: Optional[RealTimeSignRecognizer],
    translator: Optional[GlossToEnglishTranslator],
) -> None:
    """Render the official Midnight Signal Unified Media Upload & Recognition Workspace."""
    # Ensure session state variables are initialized
    if "upload_mode" not in st.session_state:
        st.session_state.upload_mode = "word_signs"
    if "upload_staged_path" not in st.session_state:
        st.session_state.upload_staged_path = None
    if "upload_staged_meta" not in st.session_state:
        st.session_state.upload_staged_meta = None
    if "upload_staged_source" not in st.session_state:
        st.session_state.upload_staged_source = None
    if "upload_staged_type" not in st.session_state:
        st.session_state.upload_staged_type = None  # "video" or "image"
    if "upload_dynamic_mode" not in st.session_state:
        st.session_state.upload_dynamic_mode = "static"  # "static" or "dynamic"
    if "upload_temp_cleanup" not in st.session_state:
        st.session_state.upload_temp_cleanup = None
    if "upload_recognition_result" not in st.session_state:
        st.session_state.upload_recognition_result = None
    if "upload_error_msg" not in st.session_state:
        st.session_state.upload_error_msg = None
    if "uploaded_history" not in st.session_state:
        st.session_state.uploaded_history = []
    if "latest_confirmed_sign" not in st.session_state:
        st.session_state.latest_confirmed_sign = None

    project_root = Path(__file__).resolve().parent.parent.parent

    # -----------------------------------------------------------------------
    # Workspace Header & Mode Selector
    # -----------------------------------------------------------------------
    col_hdr1, col_hdr2 = st.columns([1.2, 1.0], gap="large")

    with col_hdr1:
        st.markdown(
            """
            <div style="font-size: 11px; font-weight: 700; color: #38CFFF; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 4px;">
                SIGNBRIDGE AI / UPLOAD WORKSPACE
            </div>
            <h1 style="font-size: 26px; font-weight: 700; color: #F5F7FC; margin: 0; padding: 0;">
                Upload & Recognize
            </h1>
            """,
            unsafe_allow_html=True,
        )

    with col_hdr2:
        mode_selection = st.radio(
            "Upload Recognition Mode",
            ["Word Signs (Phase 1)", "Alphabet & Numerals (Phase 2)"],
            index=0 if st.session_state.upload_mode == "word_signs" else 1,
            horizontal=True,
            key="upload_mode_radio_selector",
            label_visibility="collapsed",
        )
        new_mode = "alphabet" if "Alphabet" in mode_selection else "word_signs"
        if new_mode != st.session_state.upload_mode:
            st.session_state.upload_mode = new_mode
            reset_upload_workspace()
            st.rerun()

    # Scope Notice based on active mode
    if st.session_state.upload_mode == "word_signs":
        render_alert(
            "This 25-class BiLSTM neural model is trained for single isolated sign gestures (INCLUDE pilot). "
            "Upload a short recording of an individual sign (.mp4 or .mov). "
            "Continuous multi-sign conversational translation is in active development for Phase 2.",
            level="info",
            title="Isolated Sign Gesture Scope (Phase 1)",
        )
    else:
        render_alert(
            "Phase 2 Manual Alphabet (A–I, K–Y) and Numerals (1–10) recognition engine. "
            "Upload a static image (.jpg, .png) or video clip (.mp4, .mov). "
            "Digit 0 is unsupported; dynamic letters J and Z are evaluated via experimental DTW trajectory matching.",
            level="info",
            title="Alphabet & Numeral Fingerspelling Scope (Phase 2)",
        )

    st.write("")

    if st.session_state.upload_error_msg:
        st.error(st.session_state.upload_error_msg)

    # -----------------------------------------------------------------------
    # SECTION A: Upload Drop-Zone & Built-in Sample Chips
    # -----------------------------------------------------------------------
    staged_path = st.session_state.upload_staged_path

    if staged_path is None:
        if st.session_state.upload_mode == "word_signs":
            allowed_types = ["mp4", "mov"]
            drop_label = "Drop an MP4 or MOV video file (Single Isolated Gesture)"
            drop_help = f"Supported formats: MP4, MOV • Max file size: {MAX_VIDEO_SIZE_MB} MB"
            spec_caption = f"Accepted: MP4 / MOV • Single Isolated Gesture • Max {MAX_VIDEO_SIZE_MB} MB"
        else:
            allowed_types = ["png", "jpg", "jpeg", "mp4", "mov"]
            drop_label = "Drop an alphabet image (PNG/JPG) or video clip (MP4/MOV)"
            drop_help = f"Supported formats: PNG/JPG (Max {MAX_IMAGE_SIZE_MB} MB), MP4/MOV (Max {MAX_VIDEO_SIZE_MB} MB)"
            spec_caption = (
                f"Accepted: PNG / JPG (Max {MAX_IMAGE_SIZE_MB} MB) • "
                f"MP4 / MOV (Max {MAX_VIDEO_SIZE_MB} MB)"
            )

        st.markdown(
            f'<div style="font-size: 12px; color: #8A99B2; margin-bottom: 6px;">{html.escape(spec_caption)}</div>',
            unsafe_allow_html=True,
        )

        uploaded_file = st.file_uploader(
            drop_label,
            type=allowed_types,
            help=drop_help,
            key="upload_file_widget",
        )

        if uploaded_file is not None:
            suffix = Path(uploaded_file.name).suffix.lower()
            is_video = suffix in SUPPORTED_VIDEO_EXTENSIONS
            is_image = suffix in SUPPORTED_IMAGE_EXTENSIONS
            max_size_bytes = (MAX_VIDEO_SIZE_MB if is_video else MAX_IMAGE_SIZE_MB) * 1024 * 1024

            if uploaded_file.size > max_size_bytes:
                st.session_state.upload_error_msg = (
                    f"File size ({uploaded_file.size / (1024*1024):.1f} MB) exceeds maximum limit."
                )
                st.rerun()
            else:
                _cleanup_temp_file()
                tfile = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
                tfile.write(uploaded_file.read())
                tfile.flush()
                tfile.close()

                temp_path = Path(tfile.name)

                if is_video:
                    is_valid, err_msg, meta = validate_video_file(temp_path, MAX_VIDEO_SIZE_MB)
                    staged_type = "video"
                elif is_image:
                    is_valid, err_msg, meta = validate_image_file(temp_path, MAX_IMAGE_SIZE_MB)
                    staged_type = "image"
                else:
                    is_valid, err_msg, meta = False, f"Unsupported file type: {suffix}", None
                    staged_type = None

                if is_valid and meta is not None:
                    meta["file_name"] = uploaded_file.name
                    st.session_state.upload_staged_path = temp_path
                    st.session_state.upload_temp_cleanup = temp_path
                    st.session_state.upload_staged_meta = meta
                    st.session_state.upload_staged_source = "upload"
                    st.session_state.upload_staged_type = staged_type
                    st.session_state.upload_recognition_result = None
                    st.session_state.upload_error_msg = None
                    st.rerun()
                else:
                    try:
                        temp_path.unlink()
                    except Exception:
                        pass
                    st.session_state.upload_error_msg = err_msg or "Failed to validate upload."
                    st.rerun()

        # Built-in Sample Chips
        st.write("")
        st.markdown(
            """
            <div style="font-size: 12px; font-weight: 600; text-transform: uppercase; color: #8A99B2; letter-spacing: 0.05em; margin-bottom: 8px;">
                Or Try Built-In Sample Test Assets
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.session_state.upload_mode == "word_signs":
            cols_samples = st.columns(len(BUILTIN_SAMPLE_CLIPS), gap="small")
            for idx, sample in enumerate(BUILTIN_SAMPLE_CLIPS):
                sample_full_path = project_root / sample["rel_path"]
                with cols_samples[idx]:
                    if st.button(f"Load '{sample['label']}'", key=f"sample_p1_{idx}", use_container_width=True):
                        if sample_full_path.exists():
                            is_valid, err_msg, meta = validate_video_file(sample_full_path, MAX_VIDEO_SIZE_MB)
                            if is_valid and meta is not None:
                                _cleanup_temp_file()
                                st.session_state.upload_staged_path = sample_full_path
                                st.session_state.upload_temp_cleanup = None
                                st.session_state.upload_staged_meta = meta
                                st.session_state.upload_staged_source = "sample"
                                st.session_state.upload_staged_type = "video"
                                st.session_state.upload_recognition_result = None
                                st.session_state.upload_error_msg = None
                                st.rerun()
                            else:
                                st.session_state.upload_error_msg = err_msg
                                st.rerun()
                        else:
                            st.session_state.upload_error_msg = f"Sample video not found on disk: {sample['rel_path']}"
                            st.rerun()
        else:
            cols_samples = st.columns(len(PHASE2_SAMPLE_ITEMS), gap="small")
            for idx, sample in enumerate(PHASE2_SAMPLE_ITEMS):
                sample_full_path = project_root / sample["rel_path"]
                with cols_samples[idx]:
                    if st.button(f"Load '{sample['label']}'", key=f"sample_p2_{idx}", use_container_width=True):
                        if sample_full_path.exists():
                            s_type = sample.get("type", "image")
                            if s_type == "video":
                                is_valid, err_msg, meta = validate_video_file(sample_full_path, MAX_VIDEO_SIZE_MB)
                            else:
                                is_valid, err_msg, meta = validate_image_file(sample_full_path, MAX_IMAGE_SIZE_MB)

                            if is_valid and meta is not None:
                                _cleanup_temp_file()
                                st.session_state.upload_staged_path = sample_full_path
                                st.session_state.upload_temp_cleanup = None
                                st.session_state.upload_staged_meta = meta
                                st.session_state.upload_staged_source = "sample"
                                st.session_state.upload_staged_type = s_type
                                st.session_state.upload_recognition_result = None
                                st.session_state.upload_error_msg = None
                                st.rerun()
                            else:
                                st.session_state.upload_error_msg = err_msg
                                st.rerun()
                        else:
                            st.session_state.upload_error_msg = f"Sample file not found on disk: {sample['rel_path']}"
                            st.rerun()

    # -----------------------------------------------------------------------
    # SECTION B: Media Staged & Validated (Preview + Metadata + Inference)
    # -----------------------------------------------------------------------
    else:
        meta = st.session_state.upload_staged_meta or {}
        staged_type = st.session_state.get("upload_staged_type", "video")
        file_name = meta.get("file_name", staged_path.name)
        resolution = meta.get("resolution", "N/A")
        file_size_mb = meta.get("file_size_mb", 0.0)
        fmt = meta.get("format", "MEDIA")

        col_left, col_right = st.columns([1.1, 1.0], gap="medium")

        # LEFT COLUMN: Media Preview & Clear Action
        with col_left:
            st.markdown(
                f"""
                <div class="sb-upload-preview-card">
                    <div class="sb-camera-panel-header">
                        <div style="display: flex; align-items: center; gap: 8px;">
                            <span class="sb-badge sb-badge-success">
                                <span class="sb-badge-dot"></span>
                                Validated {staged_type.capitalize()}
                            </span>
                            <span style="color: #F5F7FC; font-weight: 600;">{html.escape(file_name)}</span>
                        </div>
                        <span style="font-family: monospace; color: #38CFFF;">{html.escape(fmt)}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if staged_type == "image":
                st.image(str(staged_path), use_container_width=True)
            else:
                st.video(str(staged_path))

            if st.button("✕ Remove / Replace Media", type="secondary", use_container_width=True):
                reset_upload_workspace()
                st.rerun()

        # RIGHT COLUMN: Telemetry & Recognition Execution
        with col_right:
            if staged_type == "video":
                telemetry_items = {
                    "File Name": html.escape(file_name),
                    "File Size": f"{file_size_mb} MB",
                    "Video Duration": f"{meta.get('duration_sec', 0.0):.2f} s ({meta.get('duration_formatted', '00:00')})",
                    "Resolution": html.escape(resolution),
                    "Frame Rate": f"{meta.get('fps', 0.0)} FPS",
                    "Container Format": html.escape(fmt),
                }
            else:
                telemetry_items = {
                    "File Name": html.escape(file_name),
                    "File Size": f"{file_size_mb} MB",
                    "Dimensions": html.escape(resolution),
                    "Color Channels": str(meta.get("channels", 3)),
                    "Media Modality": "Static Alphanumeric Image",
                    "Image Format": html.escape(fmt),
                }

            grid_html = "".join([
                f"""
                <div class="sb-upload-meta-item">
                    <div class="sb-upload-meta-label">{k}</div>
                    <div class="sb-upload-meta-value" style="font-size: 12px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">
                        {v}
                    </div>
                </div>
                """
                for k, v in telemetry_items.items()
            ])

            st.markdown(
                f"""
                <div class="sb-upload-metadata-card">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
                        <span style="font-size: 11px; font-weight: 700; text-transform: uppercase; color: #8A99B2; letter-spacing: 0.05em;">
                            Media Telemetry & Specifications
                        </span>
                        <span class="sb-badge sb-badge-cyan">
                            <span class="sb-badge-dot"></span>
                            Ready to Process
                        </span>
                    </div>
                    <div class="sb-upload-meta-grid">
                        {grid_html}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # ===============================================================
            # BRANCH A: WORD SIGNS RECOGNITION (PHASE 1 - 100% PRESERVED)
            # ===============================================================
            if st.session_state.upload_mode == "word_signs":
                if recognizer is None:
                    st.error("Model recognizer is not initialized or checkpoints are missing.")
                else:
                    if st.button("🚀 Recognize Sign →", type="primary", use_container_width=True):
                        progress_bar = st.progress(0.1, text="Stage 1/5: Validating video streams...")

                        def on_progress(p_val: float):
                            progress_bar.progress(p_val, text=f"Processing video frames ({int(p_val*100)}%)...")

                        try:
                            res = process_video_file(
                                video_path=staged_path,
                                recognizer=recognizer,
                                target_fps=15.0,
                                progress_callback=on_progress,
                            )
                            progress_bar.progress(1.0, text="Recognition Complete!")
                            time.sleep(0.1)
                            progress_bar.empty()

                            trans_text = translator.translate([res["label"]]) if translator else res["label"]

                            tok = RecognizedToken(
                                label=res["label"],
                                confidence=float(res["confidence"]),
                                start_time=0.0,
                                end_time=float(res["duration_sec"]),
                                source="word_sign",
                                status="CONFIRMED",
                                top3=list(res.get("top3", [])),
                                metadata={
                                    "total_frames": res.get("total_frames"),
                                    "latency_ms": res.get("latency_ms"),
                                },
                            )

                            st.session_state.upload_recognition_result = {
                                "mode": "word_signs",
                                "label": res["label"],
                                "confidence": res["confidence"],
                                "top3": res["top3"],
                                "total_frames": res["total_frames"],
                                "extracted_features_count": res["extracted_features_count"],
                                "src_fps": res["src_fps"],
                                "width": res["width"],
                                "height": res["height"],
                                "duration_sec": res["duration_sec"],
                                "latency_ms": res["latency_ms"],
                                "attention_weights": res["attention_weights"],
                                "feature_tensor_shape": res["feature_tensor_shape"],
                                "translation": trans_text,
                                "tokens": [tok],
                            }

                            st.session_state.uploaded_history.append({
                                "Time": time.strftime("%H:%M:%S"),
                                "Sign": res["label"],
                                "Confidence": f"{res['confidence']*100:.1f}%",
                                "Source": "Word Sign Upload",
                                "Translation": trans_text,
                            })
                            st.session_state.latest_confirmed_sign = res["label"]
                            st.rerun()

                        except Exception as ex:
                            progress_bar.empty()
                            st.error(f"Inference failed on video: {ex}")

            # ===============================================================
            # BRANCH B: ALPHABET & NUMERAL RECOGNITION (PHASE 2)
            # ===============================================================
            else:
                default_alpha_mode = st.session_state.get("alphabet_runtime_mode", "baseline")
                cur_upload_idx = 0 if default_alpha_mode == "baseline" else 1
                upload_engine_choice = st.radio(
                    "Alphabet Preprocessing & Checkpoint Pipeline (Step 2C Runtime Flag):",
                    ["Baseline (Standard Model & Preprocessing)", "Canonical v2 (Candidate Model — Unseen Signer)"],
                    index=cur_upload_idx,
                    horizontal=True,
                    key="upload_alphabet_engine_mode",
                    help="Switch between Phase 2 baseline model and Step 2B canonicalized candidate model.",
                )
                selected_upload_mode = "canonical" if "Canonical" in upload_engine_choice else "baseline"
                alpha_pred, alpha_ext, alpha_meta = load_alphabet_upload_engine(selected_upload_mode)

                if alpha_meta and alpha_meta.get("fallback_occurred"):
                    st.warning(f"⚠️ {alpha_meta.get('warning')}")

                if alpha_pred is None or alpha_ext is None:
                    st.error("Alphabet recognition engine failed to load. Check best_alphabet_mlp.pt checkpoint.")
                else:
                    # Video-only dynamic vs static sub-selector
                    analysis_mode = "static"
                    if staged_type == "video":
                        default_dynamic = file_name.lower().startswith("j") or file_name.lower().startswith("z")
                        vid_sub_choice = st.radio(
                            "Phase 2 Temporal Analysis Mode:",
                            ["Static Pose Video (Consensus)", "Dynamic Trajectory Video (J & Z Experimental)"],
                            index=1 if default_dynamic else 0,
                            horizontal=True,
                            key="phase2_vid_analysis_radio",
                        )
                        analysis_mode = "dynamic" if "Dynamic" in vid_sub_choice else "static"

                    if st.button("🚀 Analyze Alphanumeric Handshape →", type="primary", use_container_width=True):
                        progress_bar = st.progress(0.1, text="Initializing MediaPipe HandLandmarker...")

                        def on_alpha_prog(p_val: float):
                            progress_bar.progress(p_val, text=f"Analyzing landmarks ({int(p_val*100)}%)...")

                        try:
                            if staged_type == "image":
                                res = process_alphabet_image(
                                    image_input=staged_path,
                                    predictor=alpha_pred,
                                    extractor=alpha_ext,
                                    threshold=0.50,
                                )
                                res["mode"] = "alphabet_image"
                            elif analysis_mode == "dynamic":
                                res = process_alphabet_video_dynamic(
                                    video_path=staged_path,
                                    predictor=alpha_pred,
                                    extractor=alpha_ext,
                                    progress_callback=on_alpha_prog,
                                )
                                res["mode"] = "alphabet_dynamic_video"
                            else:
                                res = process_alphabet_video_static(
                                    video_path=staged_path,
                                    predictor=alpha_pred,
                                    extractor=alpha_ext,
                                    sample_interval=2,
                                    threshold=0.50,
                                    progress_callback=on_alpha_prog,
                                )
                                res["mode"] = "alphabet_static_video"

                            res["engine_mode"] = alpha_pred.mode
                            res["canonicalization_mode"] = alpha_ext.canonicalization_mode
                            res = build_phase2_upload_tokens(res, translator, staged_type)

                            progress_bar.progress(1.0, text="Analysis Complete!")
                            time.sleep(0.1)
                            progress_bar.empty()

                            st.session_state.upload_recognition_result = res

                            # Append to history only when a valid handshape label was identified
                            if lbl_val and res_status not in ("NO_HAND", "INVALID_INPUT"):
                                st.session_state.uploaded_history.append({
                                    "Time": time.strftime("%H:%M:%S"),
                                    "Sign": str(lbl_val),
                                    "Confidence": f"{res.get('score', 0.0)*100:.1f}%",
                                    "Source": f"Alphabet ({res['mode']})",
                                    "Translation": f"Character '{lbl_val}'" if res_status != "LOW_CONFIDENCE" else f"Uncertain '{lbl_val}'",
                                })
                                st.session_state.latest_confirmed_sign = str(lbl_val)

                            st.rerun()

                        except Exception as ex:
                            progress_bar.empty()
                            st.error(f"Alphabet inference failed: {ex}")

        # -------------------------------------------------------------------
        # SECTION C: Recognition Results Display
        # -------------------------------------------------------------------
        result = st.session_state.upload_recognition_result

        if result is not None:
            st.write("")
            st.markdown(
                """
                <div style="font-size: 11px; font-weight: 700; color: #38CFFF; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 8px;">
                    RECOGNITION RESULT
                </div>
                """,
                unsafe_allow_html=True,
            )

            res_col_main, res_col_telemetry = st.columns([1.2, 1.0], gap="medium")

            # ---------------------------------------------------------------
            # CASE 1: PHASE 1 WORD SIGNS RESULT
            # ---------------------------------------------------------------
            if result.get("mode") == "word_signs":
                with res_col_main:
                    conf = float(result.get("confidence", 0.0))
                    conf_pct = conf * 100.0
                    is_high_conf = conf >= 0.65
                    badge_class = "sb-badge-success" if is_high_conf else "sb-badge-warning"
                    badge_label = "Recognition Complete" if is_high_conf else "Low Confidence"
                    border_color = STATUS_SUCCESS if is_high_conf else STATUS_WARNING

                    top3 = result.get("top3", [])
                    top3_html = ""
                    for rank, (cand_lbl, cand_prob) in enumerate(top3, 1):
                        cand_pct = float(cand_prob) * 100.0
                        top3_html += f"""
                        <div class="sb-top-prediction-row">
                            <span>
                                <strong style="color: #F5F7FC; margin-right: 6px;">#{rank}</strong>
                                <span style="color: #F5F7FC; font-weight: 600;">{html.escape(cand_lbl)}</span>
                            </span>
                            <span style="font-family: monospace; font-size: 12px; color: #38CFFF;">{cand_pct:.1f}%</span>
                        </div>
                        <div class="sb-progress-container" style="height: 4px; margin: 2px 0 8px 0;">
                            <div class="sb-progress-bar" style="width: {cand_pct}%;"></div>
                        </div>
                        """

                    st.markdown(
                        f"""
                        <div class="sb-live-recognition-card" style="border-left: 4px solid {border_color};">
                            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
                                <span style="font-size: 11px; font-weight: 700; text-transform: uppercase; color: #8A99B2; letter-spacing: 0.05em;">
                                    Isolated Word Sign Classification
                                </span>
                                <span class="sb-badge {badge_class}">
                                    <span class="sb-badge-dot"></span>
                                    {badge_label}
                                </span>
                            </div>
                            <div style="font-size: 36px; font-weight: 800; color: #38CFFF; letter-spacing: -0.02em; margin-bottom: 4px;">
                                {html.escape(result.get('label', 'Unknown'))}
                            </div>
                            <div style="font-size: 11px; font-weight: 600; text-transform: uppercase; color: #8A99B2; letter-spacing: 0.05em; margin-bottom: 12px;">
                                RAW MODEL CONFIDENCE: <span style="color: #F5F7FC; font-family: monospace;">{conf_pct:.1f}%</span>
                            </div>
                            <div style="background-color: #1B2740; border-radius: 8px; border: 1px solid #26334C; padding: 10px 14px; margin-bottom: 16px;">
                                <span style="font-size: 11px; color: #8A99B2; text-transform: uppercase; font-weight: 600; letter-spacing: 0.05em;">
                                    English Translation:
                                </span>
                                <div style="font-size: 15px; font-weight: 600; color: #F5F7FC; margin-top: 2px;">
                                    "{html.escape(result.get('translation', ''))}"
                                </div>
                            </div>
                            <div style="font-size: 11px; font-weight: 700; text-transform: uppercase; color: #8A99B2; letter-spacing: 0.05em; margin-bottom: 8px;">
                                Top-3 Candidate Distribution
                            </div>
                            {top3_html}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                with res_col_telemetry:
                    device_name = "CUDA" if recognizer and recognizer.device.type == "cuda" else "CPU"
                    render_telemetry_card(
                        title="Inference Telemetry",
                        metrics={
                            "Predicted Class": result.get("label", "N/A"),
                            "Raw Score": f"{conf_pct:.1f}%",
                            "Inference Latency": f"{result.get('latency_ms', 0.0):.1f} ms",
                            "Video Duration": f"{result.get('duration_sec', 0.0):.2f} s",
                            "Sampled Frames": f"{result.get('extracted_features_count', 0)} frames (at 15 FPS)",
                            "Feature Tensor": str(result.get("feature_tensor_shape", [64, 108])),
                            "Execution Engine": device_name,
                        },
                        icon="activity",
                    )

                attn_weights = result.get("attention_weights")
                if attn_weights is not None:
                    st.write("")
                    st.markdown(
                        """
                        <div class="sb-upload-metadata-card">
                            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                                <span style="font-size: 11px; font-weight: 700; text-transform: uppercase; color: #8A99B2; letter-spacing: 0.05em;">
                                    Bahdanau Temporal Attention Distribution (64 Normalized Frames)
                                </span>
                                <span class="sb-badge sb-badge-cyan">
                                    <span class="sb-badge-dot"></span>
                                    Attention Weights α_t
                                </span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    attn_df = pd.DataFrame({
                        "Frame Index": list(range(1, len(attn_weights) + 1)),
                        "Attention Weight": attn_weights,
                    })
                    st.line_chart(attn_df.set_index("Frame Index"), color="#38CFFF")

            # ---------------------------------------------------------------
            # CASE 2: PHASE 2 ALPHABET & NUMERAL RESULT
            # ---------------------------------------------------------------
            else:
                with res_col_main:
                    status = result.get("status", "STANDBY")
                    cand = result.get("label")
                    score = float(result.get("score", 0.0))
                    score_pct = score * 100.0

                    # Status badge styling
                    if status == "NO_HAND":
                        badge_class = "sb-badge-error"
                        badge_label = "No Hands Detected"
                        border_color = STATUS_ERROR
                        display_text = "No Hands in Frame"
                    elif status == "LOW_CONFIDENCE":
                        badge_class = "sb-badge-warning"
                        badge_label = "Uncertain Pose"
                        border_color = STATUS_WARNING
                        display_text = f"Candidate: {cand}" if cand else "Uncertain Pose"
                    elif status == "EXPERIMENTAL_DYNAMIC" or result.get("is_experimental"):
                        badge_class = "sb-badge-cyan"
                        badge_label = "Experimental DTW Match"
                        border_color = PRIMARY_CYAN
                        display_text = f"Dynamic Letter: {cand}"
                    else:
                        badge_class = "sb-badge-success"
                        badge_label = "Confirmed Handshape"
                        border_color = STATUS_SUCCESS
                        display_text = f"Letter: {cand}" if cand and cand.isalpha() else f"Number: {cand}"

                    # Top-3 ranking markup
                    top3 = result.get("top3", [])
                    top3_html = ""
                    for rank, (cand_lbl, cand_sc) in enumerate(top3, 1):
                        c_pct = float(cand_sc) * 100.0
                        top3_html += f"""
                        <div class="sb-top-prediction-row">
                            <span>
                                <strong style="color: #F5F7FC; margin-right: 6px;">#{rank}</strong>
                                <span style="color: #F5F7FC; font-weight: 600;">{html.escape(cand_lbl)}</span>
                            </span>
                            <span style="font-family: monospace; font-size: 12px; color: #38CFFF;">{c_pct:.1f}%</span>
                        </div>
                        <div class="sb-progress-container" style="height: 4px; margin: 2px 0 8px 0;">
                            <div class="sb-progress-bar" style="width: {c_pct}%;"></div>
                        </div>
                        """

                    st.markdown(
                        f"""
                        <div class="sb-live-recognition-card" style="border-left: 4px solid {border_color};">
                            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
                                <span style="font-size: 11px; font-weight: 700; text-transform: uppercase; color: #8A99B2; letter-spacing: 0.05em;">
                                    Phase 2 Alphanumeric Recognition
                                </span>
                                <span class="sb-badge {badge_class}">
                                    <span class="sb-badge-dot"></span>
                                    {badge_label}
                                </span>
                            </div>
                            <div style="font-size: 36px; font-weight: 800; color: #38CFFF; letter-spacing: -0.02em; margin-bottom: 4px;">
                                {html.escape(display_text)}
                            </div>
                            <div style="font-size: 11px; font-weight: 600; text-transform: uppercase; color: #8A99B2; letter-spacing: 0.05em; margin-bottom: 12px;">
                                HEURISTIC MODEL SCORE (UNCALIBRATED): <span style="color: #F5F7FC; font-family: monospace;">{score_pct:.1f}%</span>
                            </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    if status == "NO_HAND":
                        st.info("💡 MediaPipe detected no valid hands. Ensure hand is visible and facing the camera.")
                    elif status == "LOW_CONFIDENCE":
                        st.warning(f"⚠️ Model score is below operating threshold (50%). Candidate '{cand}' may be ambiguous.")

                    if result.get("is_experimental") and cand in ("J", "Z"):
                        st.markdown(
                            """
                            <div style="background-color: #1B2740; border-radius: 8px; border: 1px solid #26334C; padding: 10px 14px; margin: 12px 0;">
                                <span style="font-size: 11px; color: #38CFFF; text-transform: uppercase; font-weight: 700; letter-spacing: 0.05em;">
                                    ⚠️ Experimental Trajectory Warning:
                                </span>
                                <div style="font-size: 12px; color: #9BAAC2; margin-top: 4px;">
                                    Letters J and Z are classified via Dynamic Time Warping (DTW) against training templates.
                                    This non-parametric method is an exploratory baseline and requires manual confirmation.
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        if st.button(f"Confirm Dynamic Letter [{cand}]", key=f"confirm_dyn_btn_{cand}", type="primary", use_container_width=True):
                            if "alphabet_shared_state" in st.session_state:
                                st.session_state.alphabet_shared_state.add_committed_token(
                                    cand, score=score, top3=top3, source="Upload Dynamic DTW", allow_repeat_override=True
                                )
                                st.session_state.alphabet_constructed_text = st.session_state.alphabet_shared_state.get_snapshot().get("full_text", cand)
                            st.success(f"Dynamic letter '{cand}' confirmed and added to fingerspelling buffer!")
                    elif status in ("SUCCESS", "CONFIRMED") and cand:
                        if st.button(
                            f"✍️ Add '{cand}' to Fingerspelling Buffer",
                            key=f"upload_add_char_btn_{cand}",
                            type="primary",
                            use_container_width=True,
                        ):
                            if "alphabet_shared_state" not in st.session_state:
                                from SignBridgeAI.app.views.live_translate import ThreadSafeAlphabetState
                                st.session_state.alphabet_shared_state = ThreadSafeAlphabetState()
                            st.session_state.alphabet_shared_state.add_committed_token(
                                cand, score=score, top3=top3, source="Upload Phase 2", allow_repeat_override=True
                            )
                            snap_up = st.session_state.alphabet_shared_state.get_snapshot()
                            st.session_state.alphabet_constructed_text = snap_up.get("full_text", "")
                            st.success(f"Added '{cand}' to fingerspelling buffer (Raw buffer: '{snap_up.get('buffer_text', cand)}').")

                    if result.get("translation"):
                        st.markdown(
                            f"""
                            <div style="background-color: #1B2740; border-radius: 8px; border: 1px solid #26334C; padding: 10px 14px; margin-top: 12px; margin-bottom: 12px;">
                                <span style="font-size: 11px; color: #8A99B2; text-transform: uppercase; font-weight: 600; letter-spacing: 0.05em;">
                                    English Translation:
                                </span>
                                <div style="font-size: 15px; font-weight: 600; color: #F5F7FC; margin-top: 2px;">
                                    "{html.escape(result.get('translation', ''))}"
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    if top3_html:
                        st.markdown(
                            f"""
                            <div style="font-size: 11px; font-weight: 700; text-transform: uppercase; color: #8A99B2; letter-spacing: 0.05em; margin-top: 14px; margin-bottom: 8px;">
                                Top-3 Candidate Distribution
                            </div>
                            {top3_html}
                            """,
                            unsafe_allow_html=True,
                        )

                    st.markdown("</div>", unsafe_allow_html=True)

                with res_col_telemetry:
                    engine_display = f"{result.get('engine_mode', 'baseline').upper()} ({result.get('canonicalization_mode', 'baseline')})"
                    if result.get("mode") == "alphabet_image":
                        tele_metrics = {
                            "Predicted Class": result.get("label", "None"),
                            "Confidence Score": f"{score_pct:.1f}%",
                            "Engine Pipeline": engine_display,
                            "Inference Latency": f"{result.get('latency_ms', 0.0):.1f} ms",
                            "Hands Detected": str(result.get("hand_count", 0)),
                            "Handedness": str(result.get("handedness", "None")),
                            "Image Resolution": f"{result.get('image_shape', [0,0])[1]} × {result.get('image_shape', [0,0])[0]}",
                            "Model Architecture": "AlphabetMLP (21.1K Params)",
                        }
                    elif result.get("mode") == "alphabet_dynamic_video":
                        tele_metrics = {
                            "Dynamic Class": result.get("label", "None"),
                            "DTW Distance": f"{result.get('min_distance', 0.0):.4f}",
                            "Matched Signer": str(result.get("matched_signer", "None")),
                            "Sequence Length": f"{result.get('extracted_frames', 0)} frames",
                            "Detection Rate": f"{result.get('detection_rate', 0.0)*100:.1f}%",
                            "Inference Latency": f"{result.get('latency_ms', 0.0):.1f} ms",
                            "Classifier": "1-NN Dynamic Time Warping",
                        }
                    else:  # alphabet_static_video
                        tele_metrics = {
                            "Consensus Winner": result.get("label", "None"),
                            "Consensus Score": f"{score_pct:.1f}%",
                            "Engine Pipeline": engine_display,
                            "Vote Share": f"{result.get('vote_share', 0.0)*100:.1f}% ({result.get('vote_count', 0)} frames)",
                            "Usable Hand Frames": f"{result.get('usable_frames', 0)} / {result.get('sampled_frames', 0)} sampled",
                            "Total Video Frames": str(result.get("total_frames", 0)),
                            "Video Frame Rate": f"{result.get('fps', 0.0)} FPS",
                            "Processing Latency": f"{result.get('latency_ms', 0.0):.1f} ms",
                        }

                    render_telemetry_card(
                        title="Phase 2 Telemetry",
                        metrics=tele_metrics,
                        icon="activity",
                    )

            # Continuous Recognized-Token Sequence Section (P1 Interface)
            tokens = result.get("tokens", [])
            if tokens:
                st.write("")
                st.markdown(
                    """
                    <div style="font-size: 11px; font-weight: 700; color: #38CFFF; text-transform: uppercase; letter-spacing: 0.08em; margin: 12px 0 8px 0;">
                        Continuous Recognized-Token Sequence (P1 Interface)
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                tok_cols = st.columns(min(len(tokens), 4))
                for idx, tok in enumerate(tokens):
                    with tok_cols[idx % 4]:
                        if tok.source == "word_sign":
                            src_lbl = "Phase 1 Word Sign"
                        elif tok.source == "fingerspelled_word":
                            src_lbl = "Fingerspelled Word"
                        elif tok.source == "numeral":
                            src_lbl = "Phase 2 Numeral"
                        else:
                            src_lbl = "Phase 2 Alphabet"
                        badge_bg = "sb-badge-success" if tok.status == "CONFIRMED" else "sb-badge-warning"
                        st.markdown(
                            f"""
                            <div style="background: #111A2E; border: 1px solid #26334C; border-radius: 8px; padding: 12px 14px; margin-bottom: 8px;">
                                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                                    <span style="font-size: 10px; font-weight: 700; color: #8A99B2; text-transform: uppercase;">Event #{idx+1}</span>
                                    <span class="sb-badge {badge_bg}">{tok.status}</span>
                                </div>
                                <div style="font-size: 24px; font-weight: 800; color: #38CFFF;">{html.escape(tok.label)}</div>
                                <div style="font-size: 11px; color: #F5F7FC; margin-top: 2px;">
                                    Confidence: <strong style="color: #38CFFF;">{tok.confidence * 100:.1f}%</strong>
                                </div>
                                <div style="font-size: 10px; color: #9BAAC2; margin-top: 2px;">
                                    Time: [{tok.start_time:.1f}s – {tok.end_time:.1f}s] ({tok.duration:.1f}s)
                                </div>
                                <div style="font-size: 9px; color: #8A99B2; margin-top: 6px; text-transform: uppercase; letter-spacing: 0.05em;">
                                    {src_lbl}
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

            # Quick Next Actions
            st.write("")
            col_act1, col_act2 = st.columns([1, 1], gap="small")
            with col_act1:
                if st.button("🔄 Upload / Test Another Media Asset", type="primary", use_container_width=True):
                    reset_upload_workspace()
                    st.rerun()
            with col_act2:
                if st.button("📋 View in Recognition History →", type="secondary", use_container_width=True):
                    st.session_state.active_route = "history"
                    st.rerun()
