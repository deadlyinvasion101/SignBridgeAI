"""SignBridge AI — Settings & Runtime Control Center Workspace View.

Midnight Signal Official Implementation for System Configuration.
Provides segmented settings navigation across General, Camera,
Recognition Debouncing, Physical Hardware, Data & Privacy, and System Info.

Strictly 100% ISL human communication focus.
"""

import html
import textwrap
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import streamlit as st
import torch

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
from SignBridgeAI.app.components.cards import render_telemetry_card
from SignBridgeAI.app.components.feedback import render_alert, render_status_badge
from SignBridgeAI.app.components.shell import get_runtime_device_info, get_model_status_info
from SignBridgeAI.app.components.motion import render_motion_evaluation_card


def _render_group_header(title: str, desc: str) -> None:
    """Render section header avoiding 4-space markdown code block interpretation."""
    markup = f"""<div class="sb-settings-group-card">
<div class="sb-settings-group-title">{html.escape(title)}</div>
<div class="sb-settings-group-desc">{html.escape(desc)}</div>
</div>"""
    if hasattr(st, "html"):
        st.html(markup)
    else:
        st.markdown(markup, unsafe_allow_html=True)


def _sync_runtime_debouncer_config() -> None:
    """Safely synchronize active debouncer thresholds and camera display options with WebRTC runtime."""
    if "live_shared_config" in st.session_state and st.session_state.live_shared_config:
        try:
            st.session_state.live_shared_config.update(
                conf_threshold=float(st.session_state.conf_threshold),
                margin_threshold=float(st.session_state.margin_threshold),
                stability_frames=int(st.session_state.stability_frames),
                camera_flip_horizontal=bool(st.session_state.get("camera_flip_horizontal", True)),
                show_landmark_hud=bool(st.session_state.get("show_landmark_hud", True)),
            )
        except Exception:
            pass


def get_system_telemetry(checkpoint_path: Path) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Gather genuine hardware and neural network diagnostics without fabricating measurements."""
    # 1. GPU model & availability
    if torch.cuda.is_available():
        try:
            gpu_name = torch.cuda.get_device_name(0)
            gpu_avail = f"Available ({gpu_name})"
        except Exception:
            gpu_avail = "Available (CUDA Active)"
    else:
        gpu_avail = "Unavailable (CPU Mode)"

    # 2. CPU / runtime device
    dev_info = get_runtime_device_info()
    cpu_device = dev_info.get("device_full", "Host CPU Execution (CUDA Unavailable)")

    # 3. PyTorch status and version
    cuda_status = "CUDA Active" if torch.cuda.is_available() else "CUDA Disabled"
    pytorch_version = f"v{torch.__version__} ({cuda_status})"

    # 4. MediaPipe status
    try:
        import mediapipe as mp
        mp_ver = getattr(mp, "__version__", None)
        mediapipe_status = f"Available (v{mp_ver})" if mp_ver else "Available"
    except Exception:
        mediapipe_status = "Unavailable"

    # 5. Memory / VRAM status
    if torch.cuda.is_available():
        try:
            vram_mb = torch.cuda.memory_allocated(0) / (1024 ** 2)
            mem_telemetry = f"{vram_mb:.1f} MB allocated (VRAM)"
        except Exception:
            mem_telemetry = "Unavailable"
    else:
        try:
            import psutil
            mem = psutil.virtual_memory()
            mem_telemetry = f"{mem.used / (1024**3):.1f} / {mem.total / (1024**3):.1f} GB ({mem.percent}%)"
        except Exception:
            mem_telemetry = "Unavailable (CPU Mode)"

    hw_metrics = {
        "GPU Model & Status": gpu_avail,
        "Compute Device": cpu_device,
        "PyTorch Runtime": pytorch_version,
        "MediaPipe Engine": mediapipe_status,
        "Memory Telemetry": mem_telemetry,
    }

    # 6. Model & Checkpoint inspection
    model_info = get_model_status_info(checkpoint_path)

    if checkpoint_path.exists():
        p1_size_mb = checkpoint_path.stat().st_size / (1024 * 1024)
        p1_ckpt = f"Verified ({p1_size_mb:.1f} MB)"
    else:
        p1_ckpt = "Unavailable"

    p2_candidates = [
        checkpoint_path.parent / "phase2_alphabet" / "best_alphabet_mlp.pt",
        Path("SignBridgeAI/checkpoints/phase2_alphabet/best_alphabet_mlp.pt"),
        Path("checkpoints/phase2_alphabet/best_alphabet_mlp.pt"),
    ]
    p2_path = next((p for p in p2_candidates if p.exists()), None)
    if p2_path is not None and p2_path.exists():
        p2_size_mb = p2_path.stat().st_size / (1024 * 1024)
        p2_ckpt = f"Verified ({p2_size_mb:.1f} MB)"
    else:
        p2_ckpt = "Unavailable"

    nn_metrics = {
        "Phase 1 Status": model_info.get("status", "Unavailable"),
        "Phase 1 Architecture": "BiLSTM + Bahdanau Attention",
        "Phase 1 Checkpoint": p1_ckpt,
        "Phase 1 Trainable Params": "2,530,801 parameters",
        "Phase 1 Vocabulary": "25 ISL Word Signs",
        "Phase 2 Architecture": "AlphabetMLP (Residual Feed-Forward)",
        "Phase 2 Checkpoint": p2_ckpt,
        "Phase 2 Vocabulary": "34 Classes (A–Y, 1–10)",
    }

    return hw_metrics, nn_metrics


def render_settings_page(checkpoint_path: Path) -> None:
    """Render the official Midnight Signal Settings Workspace."""
    # Ensure default session state variables exist with safe bounds
    if "conf_threshold" not in st.session_state:
        st.session_state.conf_threshold = 0.65
    else:
        st.session_state.conf_threshold = max(0.40, min(0.95, float(st.session_state.conf_threshold)))

    if "margin_threshold" not in st.session_state:
        st.session_state.margin_threshold = 0.15
    else:
        st.session_state.margin_threshold = max(0.05, min(0.40, float(st.session_state.margin_threshold)))

    if "stability_frames" not in st.session_state:
        st.session_state.stability_frames = 3
    else:
        st.session_state.stability_frames = max(2, min(8, int(st.session_state.stability_frames)))

    if "sensitivity_preset" not in st.session_state:
        st.session_state.sensitivity_preset = "Balanced (Recommended)"
    if "show_landmark_hud" not in st.session_state:
        st.session_state.show_landmark_hud = True
    if "camera_flip_horizontal" not in st.session_state:
        st.session_state.camera_flip_horizontal = True
    if "confirm_purge_settings" not in st.session_state:
        st.session_state.confirm_purge_settings = False
    if "settings_active_tab" not in st.session_state:
        st.session_state.settings_active_tab = "Recognition & Debouncer"

    # Header
    header_html = """<div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 8px;">
<div>
<div style="font-size: 11px; font-weight: 700; color: #38CFFF; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 4px;">
SIGNBRIDGE AI / APPLICATION SETTINGS
</div>
<h1 style="font-size: 26px; font-weight: 700; color: #F5F7FC; margin: 0; padding: 0;">
Application Settings
</h1>
<p style="font-size: 13px; color: #9BAAC2; margin: 4px 0 0 0;">
Manage your SignBridge AI application preferences, debouncing sensitivity, and hardware diagnostics.
</p>
</div>
<div style="display: flex; align-items: center; gap: 8px;">
<span class="sb-badge sb-badge-cyan">
<span class="sb-badge-dot"></span>
System Control
</span>
</div>
</div>"""
    if hasattr(st, "html"):
        st.html(header_html)
    else:
        st.markdown(header_html, unsafe_allow_html=True)

    st.write("")

    # Two-Column Settings Layout (Matching 05-general-settings.png)
    nav_col, content_col = st.columns([1.0, 3.2], gap="large")

    settings_sections = [
        "Recognition & Debouncer",
        "Camera & Video",
        "General Preferences",
        "Hardware & Telemetry",
        "Data & Privacy",
        "About SignBridge",
    ]

    with nav_col:
        nav_header = """<div style="font-size: 11px; font-weight: 700; text-transform: uppercase; color: #8A99B2; letter-spacing: 0.05em; margin-bottom: 8px;">
Settings Navigation
</div>"""
        if hasattr(st, "html"):
            st.html(nav_header)
        else:
            st.markdown(nav_header, unsafe_allow_html=True)

        selected_section = st.radio(
            "Settings Section",
            settings_sections,
            index=settings_sections.index(st.session_state.settings_active_tab),
            label_visibility="collapsed",
            key="settings_nav_radio",
        )
        st.session_state.settings_active_tab = selected_section

    with content_col:
        # SECTION 1: Recognition & Debouncer
        if selected_section == "Recognition & Debouncer":
            _render_group_header(
                "Recognition Sensitivity & Temporal Debouncing",
                "Fine-tune real-time gesture stabilization parameters. Higher thresholds reduce false positives, while lower thresholds increase responsiveness.",
            )

            # Preset selector
            preset_options = [
                "Balanced (Recommended)",
                "High Precision (Fewer false positives)",
                "Fast Response (Quicker gestures)",
                "Custom",
            ]
            current_preset_idx = (
                preset_options.index(st.session_state.sensitivity_preset)
                if st.session_state.sensitivity_preset in preset_options
                else 0
            )

            new_preset = st.radio(
                "Sensitivity Mode Preset",
                preset_options,
                index=current_preset_idx,
                help="Presets automatically calibrate confidence, margin, and stability frame counts.",
            )

            if new_preset != st.session_state.sensitivity_preset and new_preset != "Custom":
                st.session_state.sensitivity_preset = new_preset
                if new_preset == "High Precision (Fewer false positives)":
                    st.session_state.conf_threshold = 0.75
                    st.session_state.margin_threshold = 0.20
                    st.session_state.stability_frames = 4
                elif new_preset == "Fast Response (Quicker gestures)":
                    st.session_state.conf_threshold = 0.55
                    st.session_state.margin_threshold = 0.10
                    st.session_state.stability_frames = 2
                else:  # Balanced
                    st.session_state.conf_threshold = 0.65
                    st.session_state.margin_threshold = 0.15
                    st.session_state.stability_frames = 3
                _sync_runtime_debouncer_config()
                st.rerun()

            st.divider()

            # Custom sliders
            new_conf = st.slider(
                "Minimum Softmax Confidence Threshold",
                min_value=0.40,
                max_value=0.95,
                value=float(st.session_state.conf_threshold),
                step=0.05,
                help="Minimum raw model probability required to enter the provisional candidate state.",
            )
            slider_changed = False
            if new_conf != st.session_state.conf_threshold:
                st.session_state.conf_threshold = new_conf
                slider_changed = True

            new_margin = st.slider(
                "Top-1 / Top-2 Margin Threshold",
                min_value=0.05,
                max_value=0.40,
                value=float(st.session_state.margin_threshold),
                step=0.05,
                help="Minimum probability lead the highest-ranked sign must hold over the second candidate.",
            )
            if new_margin != st.session_state.margin_threshold:
                st.session_state.margin_threshold = new_margin
                slider_changed = True

            new_stab = st.slider(
                "Temporal Stability Frame Count",
                min_value=2,
                max_value=8,
                value=int(st.session_state.stability_frames),
                step=1,
                help="Number of consecutive evaluation frames the same sign must maintain before confirmation.",
            )
            if new_stab != st.session_state.stability_frames:
                st.session_state.stability_frames = new_stab
                slider_changed = True

            if slider_changed:
                # Check if values match a known preset; otherwise mark as Custom
                if (
                    abs(st.session_state.conf_threshold - 0.75) < 1e-4
                    and abs(st.session_state.margin_threshold - 0.20) < 1e-4
                    and st.session_state.stability_frames == 4
                ):
                    st.session_state.sensitivity_preset = "High Precision (Fewer false positives)"
                elif (
                    abs(st.session_state.conf_threshold - 0.55) < 1e-4
                    and abs(st.session_state.margin_threshold - 0.10) < 1e-4
                    and st.session_state.stability_frames == 2
                ):
                    st.session_state.sensitivity_preset = "Fast Response (Quicker gestures)"
                elif (
                    abs(st.session_state.conf_threshold - 0.65) < 1e-4
                    and abs(st.session_state.margin_threshold - 0.15) < 1e-4
                    and st.session_state.stability_frames == 3
                ):
                    st.session_state.sensitivity_preset = "Balanced (Recommended)"
                else:
                    st.session_state.sensitivity_preset = "Custom"
                _sync_runtime_debouncer_config()

            st.write("")
            col_reset, _ = st.columns([1, 1])
            with col_reset:
                if st.button("Reset Thresholds to Default", type="secondary", use_container_width=True):
                    st.session_state.conf_threshold = 0.65
                    st.session_state.margin_threshold = 0.15
                    st.session_state.stability_frames = 3
                    st.session_state.sensitivity_preset = "Balanced (Recommended)"
                    _sync_runtime_debouncer_config()
                    st.success("Thresholds reset to factory default (0.65 / 0.15 / 3 frames).")
                    st.rerun()

            st.caption(
                "Note: These settings adjust real-time live webcam and upload debouncing. They do not alter offline benchmark metrics."
            )

            st.divider()
            _render_group_header(
                "Phase 2 Alphabet & Numeral Engine Mode",
                "Select between the baseline model and the Step 2B canonicalized candidate model. "
                "Feature extraction preprocessing is automatically coupled to the active model checkpoint.",
            )

            if "alphabet_runtime_mode" not in st.session_state:
                from SignBridgeAI.src.alphabet.config import get_alphabet_runtime_mode
                st.session_state.alphabet_runtime_mode = get_alphabet_runtime_mode()

            cur_alpha_idx = 0 if st.session_state.alphabet_runtime_mode == "baseline" else 1
            alpha_mode_selection = st.radio(
                "Active Alphabet Engine Pipeline",
                [
                    "Baseline (Standard Model & Wrist-Relative Features)",
                    "Canonical v2 (Candidate Model & Canonicalized Features)",
                ],
                index=cur_alpha_idx,
                help="Baseline: 58.33% Top-1 unseen signer. Canonical v2: 91.67% Top-1 unseen signer with roll alignment and robust scale normalization.",
            )

            new_alpha_mode = "canonical" if "Canonical" in alpha_mode_selection else "baseline"
            if new_alpha_mode != st.session_state.alphabet_runtime_mode:
                st.session_state.alphabet_runtime_mode = new_alpha_mode
                if "live_shared_config" in st.session_state and st.session_state.live_shared_config:
                    st.session_state.live_shared_config.set_alphabet_mode(new_alpha_mode)
                st.rerun()

            from SignBridgeAI.src.alphabet.config import (
                BASELINE_CHECKPOINT_PATH,
                CANONICAL_CHECKPOINT_PATH,
                validate_alphabet_checkpoint,
            )

            active_ckpt = CANONICAL_CHECKPOINT_PATH if new_alpha_mode == "canonical" else BASELINE_CHECKPOINT_PATH
            valid, err = validate_alphabet_checkpoint(active_ckpt)
            if valid:
                st.markdown(
                    f"""<div style="font-size: 12px; color: #38CFFF; background: #0E1A2E; border: 1px solid #1C2D4A; border-radius: 8px; padding: 10px 14px; margin-top: 8px;">
                        <strong>Active Checkpoint:</strong> <code>{active_ckpt.name}</code> ({new_alpha_mode.upper()} MODE)<br>
                        <span style="color: #8A99B2; font-size: 11px;">Path: {active_ckpt}</span>
                    </div>""",
                    unsafe_allow_html=True,
                )
            else:
                st.error(f"Selected checkpoint invalid or missing: {err}")

        # SECTION 2: Camera & Video
        elif selected_section == "Camera & Video":
            _render_group_header(
                "Video Input & Camera Feed",
                "Manage webcam display mirroring, HUD overlays, and pipeline specifications.",
            )

            flip_val = st.checkbox(
                "Mirror Webcam Display Horizontally (Post-Inference Selfie Preview)",
                value=bool(st.session_state.camera_flip_horizontal),
                help="Mirrors the displayed webcam video horizontally AFTER landmark extraction so left/right handedness semantics remain intact.",
            )
            if flip_val != st.session_state.camera_flip_horizontal:
                st.session_state.camera_flip_horizontal = flip_val
                _sync_runtime_debouncer_config()

            hud_val = st.checkbox(
                "Render Recognition HUD Overlay on Live Video",
                value=bool(st.session_state.show_landmark_hud),
                help="Draws real-time recognition status banners, confidence meter, and candidate overlays on the WebRTC video feed.",
            )
            if hud_val != st.session_state.show_landmark_hud:
                st.session_state.show_landmark_hud = hud_val
                _sync_runtime_debouncer_config()

            st.write("")
            render_alert(
                "Camera hardware devices are managed via browser WebRTC permissions. "
                "Live WebRTC processes frames continuously at native camera speed (HUD displays measured FPS); "
                "Upload Video (Phase 1) resamples clips to 15.0 FPS for canonical sequence parity.",
                level="info",
                title="Camera & Frame-Rate Pipeline Notice",
            )

        # SECTION 3: General Preferences
        elif selected_section == "General Preferences":
            _render_group_header(
                "Visual Identity & Theme Information",
                "Official visual design tokens and accessibility geometry.",
            )

            render_alert(
                "Visual Theme: Midnight Signal (Official Dark Theme) with standardized Comfortable layout density "
                "enforcing WCAG 2.2 AA contrast and >= 44px interactive touch targets across workspaces.",
                level="info",
                title="Standardized Visual System",
            )

            st.write("")
            render_motion_evaluation_card()

        # SECTION 4: Hardware & Telemetry
        elif selected_section == "Hardware & Telemetry":
            _render_group_header(
                "Physical Hardware & Neural Engine Diagnostics",
                "Real-time inspection of active compute devices and neural network parameters.",
            )

            hw_metrics, nn_metrics = get_system_telemetry(checkpoint_path)

            col_hw1, col_hw2 = st.columns(2, gap="medium")
            with col_hw1:
                render_telemetry_card(
                    title="Physical Hardware",
                    metrics=hw_metrics,
                    icon="cpu",
                )

            with col_hw2:
                render_telemetry_card(
                    title="Neural Network",
                    metrics=nn_metrics,
                    icon="zap",
                )

        # SECTION 5: Data & Privacy
        elif selected_section == "Data & Privacy":
            _render_group_header(
                "Data Storage, Session Auditing & Privacy",
                "Privacy declaration and unified Phase 1 / Phase 2 session record management.",
            )

            render_alert(
                "All video decoding, landmark extraction, and neural inference execute locally on your machine. "
                "Session logs live solely in ephemeral browser session memory (st.session_state) and clear on reload.",
                level="info",
                title="Privacy & Ephemeral Memory Guarantee",
            )

            st.write("")
            upload_count = len(st.session_state.get("uploaded_history", []))
            webrtc_count = len(st.session_state.webrtc_state.confirmed_history) if "webrtc_state" in st.session_state else 0
            alpha_state = st.session_state.get("alphabet_shared_state")
            alpha_snap = alpha_state.get_snapshot() if alpha_state is not None else {}
            alpha_words = len(alpha_snap.get("completed_words", []))
            alpha_buf = len(alpha_snap.get("buffer_tokens", []))
            total_events = upload_count + webrtc_count + alpha_words + alpha_buf

            st.markdown(
                f"**Current In-Memory Session Records:** `{total_events}` "
                f"(Phase 1 live: `{webrtc_count}`, Phase 2 completed words: `{alpha_words}`, "
                f"active buffer chars: `{alpha_buf}`, uploads: `{upload_count}`)."
            )

            if not st.session_state.confirm_purge_settings:
                if st.button("🗑️ Purge All Session Records", type="secondary", use_container_width=True):
                    st.session_state.confirm_purge_settings = True
                    st.rerun()
            else:
                modal_html = """<div class="sb-modal-box" role="alertdialog" aria-label="Confirm Full Session Purge">
<div style="font-weight: 700; color: #FF647C; font-size: 14px; margin-bottom: 6px;">
⚠️ Confirm Full Session Purge
</div>
<div style="font-size: 12px; color: #9BAAC2; margin-bottom: 12px;">
This clears all Phase 1 signs, Phase 2 fingerspelling buffers/words, and upload logs from session memory. Checkpoints, datasets, and governance registers remain untouched.
</div>
</div>"""
                if hasattr(st, "html"):
                    st.html(modal_html)
                else:
                    st.markdown(modal_html, unsafe_allow_html=True)

                c_p_yes, c_p_no = st.columns(2)
                with c_p_yes:
                    if st.button("Yes, Purge Session Records", type="primary", use_container_width=True):
                        if "webrtc_state" in st.session_state and st.session_state.webrtc_state:
                            st.session_state.webrtc_state.clear_history()
                        if "alphabet_shared_state" in st.session_state and st.session_state.alphabet_shared_state:
                            st.session_state.alphabet_shared_state.clear_tokens()
                        st.session_state.uploaded_history = []
                        st.session_state.alphabet_constructed_text = ""
                        st.session_state.alphabet_history = []
                        st.session_state.latest_confirmed_sign = None
                        st.session_state.confirm_purge_settings = False
                        st.success("All Phase 1, Phase 2, and upload session records purged.")
                        st.rerun()
                with c_p_no:
                    if st.button("Cancel", type="secondary", use_container_width=True):
                        st.session_state.confirm_purge_settings = False
                        st.rerun()

        # SECTION 6: About SignBridge AI
        elif selected_section == "About SignBridge":
            _render_group_header(
                "About SignBridge AI",
                "Open-source real-time Indian Sign Language recognition and translation system.",
            )

            st.markdown(
                """
                * **Product:** SignBridge AI
                * **Version:** 1.0.0 (Midnight Signal Edition)
                * **Dataset:** AI4Bharat INCLUDE (ACM Multimedia 2020; CC BY 4.0).
                * **Phase 1 (Production):** Isolated Word Sign Recognition (25 vocabulary classes across 6 semantic domains).
                * **Phase 2 (Experimental Baseline):** Alphabet & Numeral Recognition (A–I, K–Y static letters; 1–10 numerals; dynamic J & Z experimental DTW).
                * **Future Milestone:** Continuous Sign Stream Segmentation (experimental Stage A research — not deployed in UI).
                * **Future Milestone:** Continuous Fingerspelling Recognition.
                * **Future Milestone:** Unified Multi-Modal ISL-to-English Text Translation (strictly text-only).
                * **License:** MIT License (Application) / CC BY 4.0 (Dataset).
                """
            )
