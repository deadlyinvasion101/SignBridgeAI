"""SignBridge AI — Reusable Input & Form Control Components.

Standardizes form fields, search inputs, sensitivity presets,
toggles, checkboxes, and validation feedback states.

Adheres strictly to the Midnight Signal Design System & WCAG 2.2 AA.
"""

from typing import Callable, List, Optional, Tuple
import html
import streamlit as st
from .icons import get_lucide_svg
from .tokens import PRIMARY_CYAN, STATUS_ERROR, STATUS_SUCCESS, TEXT_MUTED


def render_search_input(
    placeholder: str = "Search vocabulary signs, categories, or metrics...",
    key: str = "sb_search_query",
    label: str = "Search Query",
) -> str:
    """Render a styled search input field with accessible label."""
    return st.text_input(
        label=label,
        placeholder=placeholder,
        key=key,
        label_visibility="collapsed",
    )


def render_validated_text_input(
    label: str,
    value: str = "",
    placeholder: str = "",
    helper_text: Optional[str] = None,
    error_message: Optional[str] = None,
    success_message: Optional[str] = None,
    disabled: bool = False,
    key: Optional[str] = None,
) -> str:
    """Render a text input with explicit validation state and helper text."""
    val = st.text_input(
        label=label,
        value=value,
        placeholder=placeholder,
        disabled=disabled,
        key=key,
        help=helper_text,
    )

    if error_message:
        st.markdown(
            f"""
            <div style="font-size: 11px; color: {STATUS_ERROR}; margin-top: 4px; display: flex; align-items: center; gap: 4px;">
                <span>⚠️ {html.escape(error_message)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif success_message:
        st.markdown(
            f"""
            <div style="font-size: 11px; color: {STATUS_SUCCESS}; margin-top: 4px; display: flex; align-items: center; gap: 4px;">
                <span>✓ {html.escape(success_message)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return val


def render_sample_clip_chips(
    clips: List[str],
    key_prefix: str = "sample_clip",
) -> Optional[str]:
    """Render 1-click sample video chip buttons for instant testing."""
    st.markdown(
        f"""
        <div style="display: flex; align-items: center; gap: 8px; margin: 8px 0 12px 0;">
            <span style="font-size: 12px; font-weight: 600; color: #8A99B2; text-transform: uppercase;">
                {get_lucide_svg('sparkles', size=13, color=PRIMARY_CYAN)} Try Sample Clip:
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cols = st.columns(len(clips))
    selected = None
    for idx, (col, clip_name) in enumerate(zip(cols, clips)):
        with col:
            if st.button(clip_name, key=f"{key_prefix}_{idx}", use_container_width=True):
                selected = clip_name
    return selected
