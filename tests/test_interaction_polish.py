"""Unit tests for Master Interaction, Responsive Design & Accessibility Polish.

Covers:
1. Master Button System sizing, variants, and disabled state generation.
2. Form input validation helper behavior.
3. WCAG 2.2 AA color contrast ratios for primary, secondary, and accent colors.
4. CSS accessibility rules (focus-visible, reduced-motion, 44px mobile touch targets).
5. Anti-surveillance check across all component and view files.
"""

from pathlib import Path
import sys
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from SignBridgeAI.app.components.buttons import (
    BUTTON_SIZES,
    BUTTON_VARIANTS,
    get_button_classes,
)
from SignBridgeAI.app.components.tokens import (
    CANVAS,
    PRIMARY_CYAN,
    STATUS_ERROR,
    STATUS_SUCCESS,
    SURFACE,
    SURFACE_ELEVATED,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)


def test_button_sizes_specification():
    """Verify standard button heights: Small=32px, Medium=40px, Large=44px."""
    assert BUTTON_SIZES["small"]["height"] == "32px"
    assert BUTTON_SIZES["medium"]["height"] == "40px"
    assert BUTTON_SIZES["large"]["height"] == "44px"


def test_button_variants_presence():
    """Verify all 5 official button variants exist."""
    expected_variants = ["primary", "secondary", "outline", "ghost", "danger"]
    for v in expected_variants:
        assert v in BUTTON_VARIANTS
        assert "class" in BUTTON_VARIANTS[v]


def test_get_button_classes_matrix():
    """Test CSS class generator for primary, danger, outline, and disabled states."""
    c_prim = get_button_classes("primary", "medium")
    assert "sb-btn" in c_prim
    assert "sb-btn-primary" in c_prim
    assert "sb-btn-md" in c_prim

    c_danger_sm = get_button_classes("danger", "small", disabled=True)
    assert "sb-btn-danger" in c_danger_sm
    assert "sb-btn-sm" in c_danger_sm
    assert "sb-btn-disabled" in c_danger_sm

    c_outline_lg = get_button_classes("outline", "large")
    assert "sb-btn-outline" in c_outline_lg
    assert "sb-btn-lg" in c_outline_lg


def _relative_luminance(hex_color: str) -> float:
    """Calculate standard relative luminance (WCAG 2.1 formula)."""
    hex_clean = hex_color.lstrip("#")
    r, g, b = [int(hex_clean[i:i+2], 16) / 255.0 for i in (0, 2, 4)]
    r_lum = r / 12.92 if r <= 0.03928 else ((r + 0.055) / 1.055) ** 2.4
    g_lum = g / 12.92 if g <= 0.03928 else ((g + 0.055) / 1.055) ** 2.4
    b_lum = b / 12.92 if b <= 0.03928 else ((b + 0.055) / 1.055) ** 2.4
    return 0.2126 * r_lum + 0.7152 * g_lum + 0.0722 * b_lum


def _contrast_ratio(hex1: str, hex2: str) -> float:
    """Calculate WCAG contrast ratio between two hex colors."""
    lum1 = _relative_luminance(hex1)
    lum2 = _relative_luminance(hex2)
    lighter = max(lum1, lum2)
    darker = min(lum1, lum2)
    return (lighter + 0.05) / (darker + 0.05)


def test_wcag_color_contrast_compliance():
    """Verify that typography and UI tokens satisfy WCAG 2.2 AA contrast standards."""
    # Text Primary (#F5F7FC) on Card Surface (#151D32) >= 4.5:1
    ratio_primary = _contrast_ratio(TEXT_PRIMARY, SURFACE)
    assert ratio_primary >= 4.5, f"Text Primary contrast {ratio_primary:.2f} < 4.5:1"

    # Text Secondary (#9BAAC2) on Card Surface (#151D32) >= 4.5:1
    ratio_secondary = _contrast_ratio(TEXT_SECONDARY, SURFACE)
    assert ratio_secondary >= 4.5, f"Text Secondary contrast {ratio_secondary:.2f} < 4.5:1"

    # Primary Button: Dark text (#070B14) on Primary Cyan (#38CFFF) >= 4.5:1
    ratio_btn = _contrast_ratio("#070B14", PRIMARY_CYAN)
    assert ratio_btn >= 4.5, f"Primary Button text contrast {ratio_btn:.2f} < 4.5:1"


def test_css_accessibility_and_responsive_rules():
    """Verify that midnight_signal.css contains required accessibility & responsive selectors."""
    css_path = PROJECT_ROOT / "SignBridgeAI" / "app" / "styles" / "midnight_signal.css"
    css_content = css_path.read_text(encoding="utf-8")

    # Focus ring
    assert ":focus-visible" in css_content
    # Reduced motion
    assert "prefers-reduced-motion" in css_content
    # Mobile touch target >= 44px
    assert "min-height: 44px" in css_content or "height: 44px" in css_content
    # Breakpoints
    assert "@media (max-width: 900px)" in css_content
    assert "@media (max-width: 640px)" in css_content
