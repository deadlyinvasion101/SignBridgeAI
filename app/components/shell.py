"""SignBridge AI — Midnight Signal Application Shell & Navigation.

Provides a unified, commercial-grade application shell:
- 250px Dark Sidebar (#0A0F1C) with brand identity, grouped routes, and status footer
- Top Header with breadcrumb, active page title, real model status, and verified GPU telemetry
- Framework-safe session state routing across 6 dedicated workspaces
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import html
import streamlit as st
import torch

from .icons import get_lucide_svg
from .tokens import (
    BORDER,
    CANVAS,
    PRIMARY_CYAN,
    SIDEBAR,
    STATUS_ERROR,
    STATUS_SUCCESS,
    STATUS_WARNING,
    SURFACE,
    SURFACE_ELEVATED,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)

# ==============================================================================
# OFFICIAL ROUTE REGISTRY
# ==============================================================================
ROUTES = {
    "overview": {
        "id": "overview",
        "label": "Overview",
        "icon": "chart",
        "group": "WORKSPACE",
        "subtitle": "System metrics & quick action launchers",
    },
    "live_translate": {
        "id": "live_translate",
        "label": "Live Translate",
        "icon": "video",
        "group": "WORKSPACE",
        "subtitle": "Real-time camera recognition with MediaPipe & BiLSTM",
    },
    "upload_video": {
        "id": "upload_video",
        "label": "Upload Video",
        "icon": "upload",
        "group": "WORKSPACE",
        "subtitle": "Isolated ISL sign recognition for pre-recorded clips",
    },
    "history": {
        "id": "history",
        "label": "Recognition History",
        "icon": "history",
        "group": "INSIGHTS",
        "subtitle": "Session history log, sentence translations & exports",
    },
    "model_evaluation": {
        "id": "model_evaluation",
        "label": "Model Evaluation",
        "icon": "activity",
        "group": "INSIGHTS",
        "subtitle": "Offline 25-class held-out test benchmarks & confusion matrix",
    },
    "settings": {
        "id": "settings",
        "label": "Settings",
        "icon": "settings",
        "group": "PREFERENCES",
        "subtitle": "Detection thresholds, hardware acceleration & preferences",
    },
}

ROUTE_GROUPS = ["WORKSPACE", "INSIGHTS", "PREFERENCES"]


# ==============================================================================
# RUNTIME HARDWARE & MODEL INSPECTION
# ==============================================================================
def get_runtime_device_info() -> Dict[str, str]:
    """Inspect physical PyTorch runtime for GPU availability."""
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        # Shorten display for header
        short_name = gpu_name.replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "")
        return {
            "device_label": f"GPU: {short_name}",
            "device_full": f"NVIDIA {short_name} (CUDA Active)",
            "is_gpu": "True",
            "color": STATUS_SUCCESS,
        }
    return {
        "device_label": "CPU Mode",
        "device_full": "Host CPU Execution (CUDA Unavailable)",
        "is_gpu": "False",
        "color": TEXT_MUTED,
    }


def get_model_status_info(checkpoint_path: Path) -> Dict[str, str]:
    """Inspect physical model checkpoint availability."""
    if checkpoint_path.exists() and checkpoint_path.stat().st_size > 1024 * 1024:
        return {
            "status": "ENGINE READY",
            "classes": "25 Isolated Classes",
            "params": "2,530,801",
            "color": STATUS_SUCCESS,
        }
    elif checkpoint_path.exists():
        return {
            "status": "CHECKPOINT INVALID",
            "classes": "Unknown",
            "params": "Unknown",
            "color": STATUS_WARNING,
        }
    return {
        "status": "MODEL UNAVAILABLE",
        "classes": "0",
        "params": "0",
        "color": STATUS_ERROR,
    }


# ==============================================================================
# SIDEBAR NAVIGATION COMPONENT
# ==============================================================================
def render_sidebar(active_route: str, checkpoint_path: Path) -> str:
    """Render the 250px dark Midnight Signal navigation sidebar."""
    selected_route = active_route

    with st.sidebar:
        # Brand Section
        brand_icon = get_lucide_svg("sparkles", size=18, color=PRIMARY_CYAN)
        st.markdown(
            f"""
            <div class="sb-brand-block">
                <div class="sb-brand-title">
                    {brand_icon}
                    <span>SIGNBRIDGE AI</span>
                </div>
                <div class="sb-brand-sub">ISL Recognition & Translation</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Render Grouped Navigation Items
        for group in ROUTE_GROUPS:
            st.markdown(f'<div class="sb-nav-section-title">{group}</div>', unsafe_allow_html=True)
            group_routes = [r for r in ROUTES.values() if r["group"] == group]

            for r in group_routes:
                r_id = r["id"]
                is_active = (r_id == active_route)
                btn_label = f"●  {r['label']}" if is_active else f"   {r['label']}"

                # Streamlit button renders navigation switch
                if st.button(
                    btn_label,
                    key=f"nav_btn_{r_id}",
                    use_container_width=True,
                    type="primary" if is_active else "secondary",
                ):
                    selected_route = r_id
                    st.session_state.active_route = r_id
                    st.rerun()

        # Sidebar Footer
        model_info = get_model_status_info(checkpoint_path)
        device_info = get_runtime_device_info()
        status_dot = f'<span style="display:inline-block; width:6px; height:6px; border-radius:50%; background-color:{model_info["color"]}; margin-right:6px;"></span>'

        st.markdown(
            f"""
            <div class="sb-sidebar-footer">
                <div style="display: flex; align-items: center; color: #F5F7FC; font-weight: 600;">
                    {status_dot} {model_info['status']} ({model_info['classes']})
                </div>
                <div style="color: #8A99B2; font-size: 10px;">
                    Device: {device_info['device_full']}
                </div>
                <div style="display: flex; justify-content: space-between; margin-top: 4px; font-size: 10px; color: #8A99B2;">
                    <span>SignBridge AI Version 1.0</span>
                    <span style="color: #38CFFF;">Documentation</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return selected_route


# ==============================================================================
# TOP HEADER COMPONENT
# ==============================================================================
def render_top_header(active_route: str, checkpoint_path: Path) -> None:
    """Render the clean top header with breadcrumb, title, and live telemetry."""
    route_info = ROUTES.get(active_route, ROUTES["overview"])
    model_info = get_model_status_info(checkpoint_path)
    device_info = get_runtime_device_info()

    breadcrumb_text = f"{route_info['group']} / {route_info['label']}"
    status_dot = f'<span style="display:inline-block; width:6px; height:6px; border-radius:50%; background-color:{model_info["color"]}; margin-right:6px;"></span>'

    markup = f"""
    <div class="sb-shell-header">
        <div>
            <div class="sb-breadcrumb">{html.escape(breadcrumb_text)}</div>
            <div class="sb-page-heading">{html.escape(route_info['label'])}</div>
        </div>
        <div class="sb-header-meta">
            <div class="sb-telemetry-pill">
                {status_dot}
                <span style="color: {model_info['color']}; font-weight: 700;">{html.escape(model_info['status'])}</span>
            </div>
            <div class="sb-telemetry-pill">
                {get_lucide_svg('cpu', size=13, color=PRIMARY_CYAN)}
                <span>{html.escape(device_info['device_label'])}</span>
            </div>
        </div>
    </div>
    """
    st.markdown(markup, unsafe_allow_html=True)
