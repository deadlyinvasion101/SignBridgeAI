"""SignBridge AI — Midnight Signal Design Tokens.

Single source of truth for color tokens, typography scales, spacing, border radii,
and elevation across all SignBridge AI user-facing interfaces.
"""

from pathlib import Path
import streamlit as st

# ==============================================================================
# OFFICIAL COLOR TOKENS (Midnight Signal)
# ==============================================================================
CANVAS = "#0B1020"            # Main application background
SIDEBAR = "#0A0F1C"           # Navigation sidebar background
SURFACE = "#151D32"           # Primary component surface
SURFACE_ELEVATED = "#1B2740"  # Hovered or elevated container surface
BORDER = "#26334C"            # Standard 1px component border
BORDER_SUBTLE = "#1E293B"     # Inner dividers and inactive lines
BORDER_FOCUS = "#38CFFF"      # Active selection & focus outlines

# Brand Accents
PRIMARY_CYAN = "#38CFFF"      # Primary actions, key telemetry, active tabs
SECONDARY_INDIGO = "#7167FF"  # Category fills, borders, accents
SECONDARY_INDIGO_TEXT = "#948DFF"  # WCAG 2.2 AA accessible indigo text on #151D32/#1B2740

# Semantic Status Tokens
STATUS_SUCCESS = "#45D6A0"    # Confirmed signs, verified benchmarks, healthy devices
STATUS_WARNING = "#F5B94C"    # Stabilizing gestures, provisional state, cautionary alerts
STATUS_ERROR = "#FF647C"      # Corrupt containers, failed frames, critical alert text/borders
DANGER_BG = "#DC3E59"         # WCAG 2.2 AA compliant danger button background (w/ #FFFFFF >= 4.5:1)

# Typography Tokens
TEXT_PRIMARY = "#F5F7FC"      # Headings, active values, high-contrast text
TEXT_SECONDARY = "#9BAAC2"    # Body text, subtitles, table cell content
TEXT_MUTED = "#8A99B2"        # WCAG 2.2 AA accessible muted labels & metadata (>= 5.0:1 on surfaces)

# ==============================================================================
# SPACING SCALE (4px / 8px Grid System)
# ==============================================================================
SPACING = {
    "1": "4px",
    "2": "8px",
    "3": "12px",
    "4": "16px",
    "5": "20px",
    "6": "24px",
    "8": "32px",
    "10": "40px",
    "12": "48px",
}

# ==============================================================================
# BORDER RADIUS & SHAPES
# ==============================================================================
RADIUS = {
    "sm": "6px",
    "md": "8px",
    "lg": "12px",
    "xl": "16px",
    "pill": "9999px",
}

# ==============================================================================
# MOTION TOKENS (Midnight Signal Scale)
# ==============================================================================
MOTION = {
    "fast": "120ms",
    "standard": "180ms",
    "smooth": "240ms",
    "emphasis": "300ms",
    "ease_out": "cubic-bezier(0.16, 1, 0.3, 1)",
    "ease_in_out": "cubic-bezier(0.4, 0, 0.2, 1)",
    "ease_spring": "cubic-bezier(0.34, 1.56, 0.64, 1)",
}

# ==============================================================================
# TYPOGRAPHY SPECIFICATIONS
# ==============================================================================
TYPOGRAPHY = {
    "hero": {"size": "36px", "weight": "800", "line_height": "1.15"},
    "page_title": {"size": "24px", "weight": "700", "line_height": "1.25"},
    "section_title": {"size": "18px", "weight": "600", "line_height": "1.35"},
    "card_title": {"size": "15px", "weight": "600", "line_height": "1.40"},
    "body": {"size": "14px", "weight": "400", "line_height": "1.50"},
    "supporting": {"size": "13px", "weight": "400", "line_height": "1.45"},
    "label": {"size": "11px", "weight": "600", "line_height": "1.30"},
    "metric": {"size": "26px", "weight": "800", "line_height": "1.15"},
    "sign_display": {"size": "34px", "weight": "800", "line_height": "1.10"},
}


def load_stylesheet() -> str:
    """Read the centralized Midnight Signal CSS stylesheet."""
    css_path = Path(__file__).resolve().parent.parent / "styles" / "midnight_signal.css"
    if css_path.exists():
        return css_path.read_text(encoding="utf-8")
    return ""


def inject_design_system():
    """Inject the official Midnight Signal stylesheet into Streamlit."""
    css_content = load_stylesheet()
    if css_content:
        st.markdown(f"<style>{css_content}</style>", unsafe_allow_html=True)
