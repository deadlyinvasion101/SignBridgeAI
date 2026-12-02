"""SignBridge AI — Reusable Card Components.

Provides standardized card layouts adhering to the Midnight Signal design tokens:
- Metric Cards (Vercel / Supabase inspired)
- Prediction Telemetry Cards (Debounced state & Top-3 distribution)
- System Status Cards
- Generic Surface Cards
"""

from typing import Dict, List, Optional, Tuple
import html
import textwrap
import streamlit as st

from .icons import get_lucide_svg
from .tokens import BORDER, PRIMARY_CYAN, STATUS_SUCCESS, STATUS_WARNING, STATUS_ERROR, TEXT_MUTED


def _safe_render_html(markup: str) -> None:
    """Safely render HTML avoiding CommonMark 4-space code block interpretation."""
    dedented = textwrap.dedent(markup).strip()
    if hasattr(st, "html"):
        st.html(dedented)
    else:
        st.markdown(dedented, unsafe_allow_html=True)


def render_metric_card(
    label: str,
    value: str,
    subtext: Optional[str] = None,
    icon: Optional[str] = None,
    status_color: Optional[str] = None,
) -> None:
    """Render a high-density, polished metric card."""
    icon_html = (
        get_lucide_svg(icon, size=14, color=status_color or TEXT_MUTED)
        if icon
        else ""
    )
    subtext_html = (
        f'<div class="sb-metric-subtext">{html.escape(subtext)}</div>'
        if subtext
        else ""
    )
    val_color_style = f' style="color: {status_color};"' if status_color else ""

    markup = f"""<div class="sb-metric-card">
<div class="sb-metric-label">
{icon_html}
<span>{html.escape(label)}</span>
</div>
<div class="sb-metric-value"{val_color_style}>{html.escape(value)}</div>
{subtext_html}
</div>"""
    _safe_render_html(markup)


def render_prediction_card(
    confirmed_label: Optional[str],
    confidence: float,
    top3: Optional[List[Tuple[str, float]]] = None,
    status: str = "Waiting",
    provisional_label: Optional[str] = None,
) -> None:
    """Render the primary real-time recognition card for webcam & video inference."""
    # Determine status border and badge color
    status_clean = status.lower()
    if "confirm" in status_clean:
        status_color = STATUS_SUCCESS
        badge_class = "sb-badge-success"
    elif "hold" in status_clean or "stabil" in status_clean or "provisional" in status_clean:
        status_color = STATUS_WARNING
        badge_class = "sb-badge-warning"
    else:
        status_color = PRIMARY_CYAN
        badge_class = "sb-badge-cyan"

    conf_pct = max(0.0, min(100.0, confidence * 100.0))
    display_sign = confirmed_label or provisional_label or "Waiting for sign..."
    provisional_text = f"Provisional: {provisional_label} ({conf_pct:.1f}%)" if provisional_label else "No active gesture detected"

    # Top-3 ranking items
    top3_rows = []
    if top3:
        for idx, (lbl, prob) in enumerate(top3, 1):
            pct = prob * 100.0
            top3_rows.append(
                f'<div style="display: flex; justify-content: space-between; align-items: center; font-size: 12px; margin-top: 4px; color: #9BAAC2;">\n'
                f'<span><strong style="color: #F5F7FC;">{idx}. {html.escape(lbl)}</strong></span>\n'
                f'<span style="font-family: monospace; font-size: 11px;">{pct:.1f}%</span>\n'
                f'</div>\n'
                f'<div class="sb-progress-container" style="height: 4px; margin: 2px 0 6px 0;">\n'
                f'<div class="sb-progress-bar" style="width: {pct}%;"></div>\n'
                f'</div>'
            )
    top3_rows_joined = "\n".join(top3_rows)

    markup = f"""<div class="sb-prediction-card" style="border-left-color: {status_color};">
<div style="display: flex; justify-content: space-between; align-items: center;">
<span style="font-size: 11px; font-weight: 600; text-transform: uppercase; color: #8A99B2; letter-spacing: 0.05em;">
Inference State
</span>
<span class="sb-badge {badge_class}">
<span class="sb-badge-dot"></span>
{html.escape(status)}
</span>
</div>
<div class="sb-big-sign">{html.escape(display_sign)}</div>
<div style="font-size: 12px; color: #9BAAC2; margin-bottom: 6px;">
{html.escape(provisional_text)}
</div>
<div class="sb-progress-container">
<div class="sb-progress-bar" style="width: {conf_pct}%;"></div>
</div>
<div style="display: flex; justify-content: space-between; font-size: 11px; color: #8A99B2; margin-bottom: 12px;">
<span>Confidence</span>
<span style="font-weight: 700; color: #F5F7FC;">{conf_pct:.1f}%</span>
</div>
{top3_rows_joined}
</div>"""
    _safe_render_html(markup)


def render_telemetry_card(
    title: str,
    metrics: Dict[str, str],
    icon: Optional[str] = "cpu",
) -> None:
    """Render a structured hardware or model telemetry box."""
    icon_svg = get_lucide_svg(icon, size=15, color=PRIMARY_CYAN) if icon else ""

    rows_html = []
    for k, v in metrics.items():
        rows_html.append(
            f'<div style="display: flex; justify-content: space-between; font-size: 12px; padding: 6px 0; border-bottom: 1px solid #1E293B;">\n'
            f'<span style="color: #8A99B2;">{html.escape(str(k))}</span>\n'
            f'<span style="color: #F5F7FC; font-weight: 600;">{html.escape(str(v))}</span>\n'
            f'</div>'
        )
    rows_joined = "\n".join(rows_html)

    markup = f"""<div class="sb-card" style="padding: 14px 16px;">
<div style="display: flex; align-items: center; gap: 8px; margin-bottom: 10px;">
{icon_svg}
<span style="font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: #F5F7FC;">
{html.escape(title)}
</span>
</div>
{rows_joined}
</div>"""
    _safe_render_html(markup)
