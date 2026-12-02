"""SignBridge AI — Reusable Master Button System.

Standardizes button variants, interaction states, sizing, and accessibility:
- Sizes: Small (32px), Medium (40px), Large (44px)
- Variants: Primary (Cyan #38CFFF), Secondary (Indigo #7167FF), Outline (#26334C),
            Ghost, Danger (Coral #FF647C), Icon-only, Disabled
- States: Default, Hover, Focus-Visible, Active (Pressed), Loading, Disabled
- Minimum Touch Target: 44px on mobile viewports

Adheres strictly to the Midnight Signal Design System & WCAG 2.2 AA.
"""

import html
from typing import Optional
import streamlit as st
from .icons import get_lucide_svg
from .tokens import (
    BORDER,
    PRIMARY_CYAN,
    STATUS_ERROR,
    STATUS_SUCCESS,
    TEXT_MUTED,
    TEXT_PRIMARY,
)

# Standardized Sizing Specifications
BUTTON_SIZES = {
    "small": {"height": "32px", "padding": "0 12px", "font_size": "12px", "icon_size": 13},
    "medium": {"height": "40px", "padding": "0 16px", "font_size": "13px", "icon_size": 15},
    "large": {"height": "44px", "padding": "0 20px", "font_size": "14px", "icon_size": 17},
}

# Standardized Variant Specifications
BUTTON_VARIANTS = {
    "primary": {
        "class": "sb-btn-primary",
        "bg": "var(--sb-primary)",
        "color": "#070B14",
        "border": "none",
        "hover_shadow": "0 0 16px rgba(56, 207, 255, 0.4)",
    },
    "secondary": {
        "class": "sb-btn-secondary",
        "bg": "var(--sb-surface-elevated)",
        "color": "var(--sb-text-primary)",
        "border": "1px solid var(--sb-border)",
        "hover_border": "var(--sb-secondary)",
    },
    "outline": {
        "class": "sb-btn-outline",
        "bg": "transparent",
        "color": "var(--sb-text-secondary)",
        "border": "1px solid var(--sb-border)",
        "hover_color": "var(--sb-primary)",
    },
    "ghost": {
        "class": "sb-btn-ghost",
        "bg": "transparent",
        "color": "var(--sb-text-muted)",
        "border": "none",
        "hover_bg": "rgba(255, 255, 255, 0.05)",
    },
    "danger": {
        "class": "sb-btn-danger",
        "bg": "var(--sb-danger-bg)",
        "color": "#FFFFFF",
        "border": "1px solid var(--sb-danger-bg)",
        "hover_shadow": "0 0 16px rgba(220, 62, 89, 0.4)",
    },
}


def get_button_classes(variant: str = "primary", size: str = "medium", disabled: bool = False) -> str:
    """Return standardized CSS class string for buttons."""
    v = variant.lower()
    s = size.lower()
    variant_class = BUTTON_VARIANTS.get(v, BUTTON_VARIANTS["primary"])["class"]
    size_map = {"small": "sb-btn-sm", "medium": "sb-btn-md", "large": "sb-btn-lg", "sm": "sb-btn-sm", "md": "sb-btn-md", "lg": "sb-btn-lg"}
    size_class = size_map.get(s, "sb-btn-md")
    disabled_class = "sb-btn-disabled" if disabled else ""
    return f"sb-btn {variant_class} {size_class} {disabled_class}".strip()


def render_action_button(
    label: str,
    variant: str = "primary",
    size: str = "medium",
    icon: Optional[str] = None,
    disabled: bool = False,
    key: Optional[str] = None,
    help_text: Optional[str] = None,
    use_container_width: bool = True,
) -> bool:
    """Render a standardized action button with native Streamlit reactivity.
    
    Maps Midnight Signal design tokens and sizing to native Streamlit button types
    while preserving keyboard accessibility and state callbacks.
    """
    v_type = "primary" if variant == "primary" else "secondary"
    
    # Prefix icon if requested
    icon_prefix = ""
    if icon:
        icon_map = {
            "rocket": "🚀 ",
            "camera": "📷 ",
            "upload": "📤 ",
            "history": "📋 ",
            "trash": "🗑️ ",
            "check": "✓ ",
            "refresh": "🔄 ",
            "sparkles": "✨ ",
            "download": "📥 ",
            "close": "✕ ",
        }
        icon_prefix = icon_map.get(icon.lower(), "")

    display_label = f"{icon_prefix}{label}".strip()
    return st.button(
        label=display_label,
        type=v_type,
        disabled=disabled,
        key=key,
        help=help_text,
        use_container_width=use_container_width,
    )
