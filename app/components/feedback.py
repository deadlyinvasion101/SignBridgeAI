"""SignBridge AI — Reusable Feedback & Status Components.

Provides accessible alerts, empty states, status badges, and screen-reader
live announcer regions conforming to WCAG 2.2 AA.
"""

from typing import Optional
import html
import streamlit as st

from .icons import get_lucide_svg
from .tokens import PRIMARY_CYAN, STATUS_SUCCESS, STATUS_WARNING, STATUS_ERROR


def render_status_badge(
    text: str,
    variant: str = "cyan",
    dot: bool = True,
) -> str:
    """Generate HTML markup for a standardized Midnight Signal status badge."""
    v_clean = variant.lower()
    badge_class = f"sb-badge-{v_clean}" if v_clean in ("cyan", "indigo", "success", "warning", "error") else "sb-badge-cyan"
    dot_html = '<span class="sb-badge-dot"></span>' if dot else ""
    return f'<span class="sb-badge {badge_class}">{dot_html}{html.escape(text)}</span>'


def render_alert(
    message: str,
    level: str = "info",
    title: Optional[str] = None,
) -> None:
    """Render an accessible contextual alert box."""
    level_clean = level.lower()
    if level_clean == "success":
        cls = "sb-alert-info"
        icon_name = "check-circle"
        icon_color = STATUS_SUCCESS
    elif level_clean == "warning":
        cls = "sb-alert-warning"
        icon_name = "alert"
        icon_color = STATUS_WARNING
    elif level_clean == "error":
        cls = "sb-alert-error"
        icon_name = "alert"
        icon_color = STATUS_ERROR
    else:
        cls = "sb-alert-info"
        icon_name = "info"
        icon_color = PRIMARY_CYAN

    icon_svg = get_lucide_svg(icon_name, size=16, color=icon_color)
    title_html = f'<strong style="display: block; margin-bottom: 2px;">{html.escape(title)}</strong>' if title else ""

    markup = f"""
    <div class="sb-alert {cls}" role="alert">
        <div style="flex-shrink: 0; margin-top: 1px;">{icon_svg}</div>
        <div>
            {title_html}
            <div>{html.escape(message)}</div>
        </div>
    </div>
    """
    st.markdown(markup, unsafe_allow_html=True)


def render_empty_state(
    title: str,
    description: str,
    icon_name: str = "inbox",
) -> None:
    """Render a centered, elegant placeholder when data or camera stream is absent."""
    icon_svg = get_lucide_svg(icon_name, size=32, color="#8A99B2")
    markup = f"""
    <div class="sb-empty-state">
        <div style="display: inline-flex; justify-content: center; align-items: center; width: 56px; height: 56px; border-radius: 50%; background: #1B2740; margin-bottom: 8px;">
            {icon_svg}
        </div>
        <div class="sb-empty-title">{html.escape(title)}</div>
        <div class="sb-empty-desc">{html.escape(description)}</div>
    </div>
    """
    st.markdown(markup, unsafe_allow_html=True)


def render_live_announcer(
    confirmed_text: Optional[str],
    politeness: str = "polite",
) -> None:
    """Render an invisible ARIA live region for screen-reader accessibility."""
    if not confirmed_text:
        return
    aria_live = politeness if politeness in ("polite", "assertive", "off") else "polite"
    markup = f"""
    <div role="status" aria-live="{aria_live}" style="position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px; overflow: hidden; clip: rect(0, 0, 0, 0); border: 0;">
        Recognized sign: {html.escape(confirmed_text)}
    </div>
    """
    st.markdown(markup, unsafe_allow_html=True)
