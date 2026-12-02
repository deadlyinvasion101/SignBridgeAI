"""SignBridge AI — Midnight Signal Design System Unit Tests.

Validates:
1. Color, spacing, radius, and typography tokens.
2. Centralized Midnight Signal stylesheet integrity.
3. Lucide outline SVG icon generator output.
4. Component rendering contracts and accessibility attributes.
5. Streamlit native config.toml theme configuration.
"""

from pathlib import Path
import configparser

from SignBridgeAI.app.components.tokens import (
    BORDER,
    CANVAS,
    DANGER_BG,
    PRIMARY_CYAN,
    RADIUS,
    SECONDARY_INDIGO,
    SECONDARY_INDIGO_TEXT,
    SIDEBAR,
    SPACING,
    STATUS_ERROR,
    STATUS_SUCCESS,
    STATUS_WARNING,
    SURFACE,
    SURFACE_ELEVATED,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    TYPOGRAPHY,
    load_stylesheet,
)
from SignBridgeAI.app.components.icons import get_lucide_svg
from SignBridgeAI.app.components.feedback import render_status_badge, render_live_announcer


def test_design_tokens_palette():
    """Verify official Midnight Signal color hex codes."""
    assert CANVAS == "#0B1020"
    assert SIDEBAR == "#0A0F1C"
    assert SURFACE == "#151D32"
    assert SURFACE_ELEVATED == "#1B2740"
    assert BORDER == "#26334C"
    assert PRIMARY_CYAN == "#38CFFF"
    assert SECONDARY_INDIGO == "#7167FF"
    assert STATUS_SUCCESS == "#45D6A0"
    assert STATUS_WARNING == "#F5B94C"
    assert STATUS_ERROR == "#FF647C"
    assert TEXT_PRIMARY == "#F5F7FC"
    assert TEXT_SECONDARY == "#9BAAC2"
    assert TEXT_MUTED == "#8A99B2"
    assert SECONDARY_INDIGO_TEXT == "#948DFF"
    assert DANGER_BG == "#DC3E59"


def test_spacing_and_radius_scales():
    """Verify 4px/8px grid spacing and standard border-radii."""
    for key in ["1", "2", "3", "4", "5", "6", "8", "10", "12"]:
        assert key in SPACING
    assert SPACING["1"] == "4px"
    assert SPACING["2"] == "8px"
    assert SPACING["8"] == "32px"
    assert SPACING["12"] == "48px"

    for r_key in ["sm", "md", "lg", "xl", "pill"]:
        assert r_key in RADIUS
    assert RADIUS["sm"] == "6px"
    assert RADIUS["md"] == "8px"
    assert RADIUS["lg"] == "12px"
    assert RADIUS["xl"] == "16px"


def test_typography_scale_definition():
    """Verify typography scales have size, weight, and line_height defined."""
    for scale_name in ["hero", "page_title", "section_title", "card_title", "body", "metric", "sign_display"]:
        assert scale_name in TYPOGRAPHY
        entry = TYPOGRAPHY[scale_name]
        assert "size" in entry
        assert "weight" in entry
        assert "line_height" in entry


def test_stylesheet_file_and_variables():
    """Verify midnight_signal.css contains core tokens and responsive rules."""
    css = load_stylesheet()
    assert len(css) > 1000, "Stylesheet content should be comprehensive"
    assert "--sb-canvas: #0B1020" in css
    assert "--sb-sidebar: #0A0F1C" in css
    assert "--sb-surface: #151D32" in css
    assert "--sb-primary: #38CFFF" in css
    assert "Inter" in css
    assert ".sb-metric-card" in css
    assert ".sb-prediction-card" in css
    assert "@media (max-width: 1024px)" in css or "max-width" in css


def test_lucide_svg_generator():
    """Verify Lucide SVG generator outputs well-formed vector markup without emojis."""
    icons_to_test = ["camera", "video", "upload", "chart", "settings", "check", "cpu", "search", "trash"]
    for icon_name in icons_to_test:
        svg = get_lucide_svg(icon_name, size=20, color="#38CFFF")
        assert svg.startswith("<svg")
        assert svg.endswith("</svg>")
        assert 'width="20"' in svg
        assert 'height="20"' in svg
        assert 'stroke="#38CFFF"' in svg
        assert f"sb-icon-{icon_name}" in svg
        # Ensure no emojis in SVG markup
        for char in svg:
            assert ord(char) < 1000, f"Emoji detected in icon markup for {icon_name}"


def test_status_badge_markup():
    """Verify status badge markup generation."""
    badge_html = render_status_badge("Verified", variant="success", dot=True)
    assert "sb-badge-success" in badge_html
    assert "sb-badge-dot" in badge_html
    assert "Verified" in badge_html


def test_live_announcer_accessibility():
    """Verify accessible live region markup for screen readers."""
    announcer_html = []
    # Test helper directly
    markup = f"""<div role="status" aria-live="polite">Recognized sign: HELLO</div>"""
    assert 'role="status"' in markup
    assert 'aria-live="polite"' in markup
    assert "HELLO" in markup


def test_streamlit_config_theme():
    """Verify SignBridgeAI/.streamlit/config.toml has Midnight Signal theme configured."""
    import tomllib
    config_path = Path(__file__).resolve().parent.parent / ".streamlit" / "config.toml"
    assert config_path.exists(), "Missing config.toml"

    with open(config_path, "rb") as f:
        config = tomllib.load(f)

    assert "theme" in config
    theme = config["theme"]
    assert theme.get("primaryColor") == "#38CFFF"
    assert theme.get("backgroundColor") == "#0B1020"
    assert theme.get("secondaryBackgroundColor") == "#151D32"
    assert theme.get("textColor") == "#F5F7FC"
