"""SignBridge AI — Midnight Signal Reusable Component Package.

Exports all design tokens, icons, cards, feedback, inputs, and helpers.
"""

from .tokens import (
    CANVAS,
    SIDEBAR,
    SURFACE,
    SURFACE_ELEVATED,
    BORDER,
    BORDER_SUBTLE,
    BORDER_FOCUS,
    PRIMARY_CYAN,
    SECONDARY_INDIGO,
    SECONDARY_INDIGO_TEXT,
    STATUS_SUCCESS,
    STATUS_WARNING,
    STATUS_ERROR,
    DANGER_BG,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    TEXT_MUTED,
    SPACING,
    RADIUS,
    TYPOGRAPHY,
    MOTION,
    inject_design_system,
    load_stylesheet,
)

from .icons import get_lucide_svg

from .cards import (
    render_metric_card,
    render_prediction_card,
    render_telemetry_card,
)

from .feedback import (
    render_alert,
    render_empty_state,
    render_status_badge,
    render_live_announcer,
)

from .inputs import (
    render_search_input,
    render_sample_clip_chips,
    render_validated_text_input,
)

from .buttons import (
    render_action_button,
    get_button_classes,
)

from .motion import (
    MOTION_MANIFEST,
    get_motion_manifest,
    render_vanta_waves_embed,
    render_gsap_counter_markup,
    render_motion_evaluation_card,
    render_subtle_recognition_transition_card,
)

from .shell import (
    ROUTES,
    render_sidebar,
    render_top_header,
    get_runtime_device_info,
    get_model_status_info,
)

from .visuals import render_kinematic_visual_svg, render_static_kinematic_fallback

__all__ = [
    "CANVAS",
    "SIDEBAR",
    "SURFACE",
    "SURFACE_ELEVATED",
    "BORDER",
    "BORDER_SUBTLE",
    "BORDER_FOCUS",
    "PRIMARY_CYAN",
    "SECONDARY_INDIGO",
    "SECONDARY_INDIGO_TEXT",
    "STATUS_SUCCESS",
    "STATUS_WARNING",
    "STATUS_ERROR",
    "DANGER_BG",
    "TEXT_PRIMARY",
    "TEXT_SECONDARY",
    "TEXT_MUTED",
    "SPACING",
    "RADIUS",
    "TYPOGRAPHY",
    "MOTION",
    "inject_design_system",
    "load_stylesheet",
    "get_lucide_svg",
    "render_metric_card",
    "render_prediction_card",
    "render_telemetry_card",
    "render_alert",
    "render_empty_state",
    "render_status_badge",
    "render_live_announcer",
    "render_search_input",
    "render_sample_clip_chips",
    "render_validated_text_input",
    "render_action_button",
    "get_button_classes",
    "MOTION_MANIFEST",
    "get_motion_manifest",
    "render_vanta_waves_embed",
    "render_gsap_counter_markup",
    "render_motion_evaluation_card",
    "render_subtle_recognition_transition_card",
    "ROUTES",
    "render_sidebar",
    "render_top_header",
    "get_runtime_device_info",
    "get_model_status_info",
    "render_kinematic_visual_svg",
    "render_static_kinematic_fallback",
]
