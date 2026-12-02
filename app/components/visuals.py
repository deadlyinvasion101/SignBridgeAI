"""SignBridge AI — Kinematic Landmark Visual Component.

Provides a vector SVG visualization representing MediaPipe Holistic landmark tracking,
digital kinematic joint matrices, and real-time computer vision inference.
"""

import textwrap
from .tokens import PRIMARY_CYAN, SECONDARY_INDIGO, STATUS_SUCCESS, STATUS_WARNING, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY


def render_kinematic_visual_svg() -> str:
    """Generate high-fidelity vector SVG markup for the hero computer vision motif.

    Represents 21 MediaPipe hand landmarks and upper body kinematics with
    connected vector bones, joint nodes, coordinate telemetry, and HUD reticles.
    Uses textwrap.dedent and zero un-indented blank lines to prevent CommonMark
    from converting raw SVG elements into indented code block text.
    """
    svg_raw = f"""<div class="sb-kinematic-container" style="box-sizing: border-box; width: 100%; max-width: 100%; overflow: hidden;">
<div class="sb-kinematic-header" style="box-sizing: border-box; width: 100%;">
<span style="display: flex; align-items: center; gap: 6px;">
<span style="display: inline-block; width: 6px; height: 6px; border-radius: 50%; background-color: {STATUS_SUCCESS};"></span>
<span>MediaPipe Holistic Kinematics</span>
</span>
<span style="font-family: monospace; color: {PRIMARY_CYAN}; font-size: 10px;">108-D Tensor</span>
</div>
<svg viewBox="0 0 420 260" width="100%" height="220" preserveAspectRatio="xMidYMid meet" xmlns="http://www.w3.org/2000/svg" style="max-height: 230px; width: 100%; height: auto; max-width: 100%; display: block;">
<defs>
<pattern id="kinematic-grid" width="20" height="20" patternUnits="userSpaceOnUse">
<path d="M 20 0 L 0 0 0 20" fill="none" stroke="#1A243B" stroke-width="0.75" />
</pattern>
<radialGradient id="node-glow" cx="50%" cy="50%" r="50%">
<stop offset="0%" stop-color="{PRIMARY_CYAN}" stop-opacity="0.8" />
<stop offset="100%" stop-color="{PRIMARY_CYAN}" stop-opacity="0" />
</radialGradient>
</defs>
<rect width="420" height="260" fill="url(#kinematic-grid)" rx="8" />
<path d="M 12 28 L 12 12 L 28 12" fill="none" stroke="{PRIMARY_CYAN}" stroke-width="1.5" />
<path d="M 408 28 L 408 12 L 392 12" fill="none" stroke="{PRIMARY_CYAN}" stroke-width="1.5" />
<path d="M 12 232 L 12 248 L 28 248" fill="none" stroke="{PRIMARY_CYAN}" stroke-width="1.5" />
<path d="M 408 232 L 408 248 L 392 248" fill="none" stroke="{PRIMARY_CYAN}" stroke-width="1.5" />
<circle cx="210" cy="140" r="90" fill="none" stroke="#1E2B47" stroke-dasharray="3,3" stroke-width="1" />
<circle cx="210" cy="140" r="50" fill="none" stroke="#1E2B47" stroke-dasharray="4,4" stroke-width="0.75" />
<line x1="210" y1="215" x2="165" y2="185" stroke="{SECONDARY_INDIGO}" stroke-width="2" stroke-opacity="0.75" />
<line x1="210" y1="215" x2="185" y2="155" stroke="{SECONDARY_INDIGO}" stroke-width="2" stroke-opacity="0.75" />
<line x1="210" y1="215" x2="210" y2="150" stroke="{SECONDARY_INDIGO}" stroke-width="2" stroke-opacity="0.75" />
<line x1="210" y1="215" x2="235" y2="155" stroke="{SECONDARY_INDIGO}" stroke-width="2" stroke-opacity="0.75" />
<line x1="210" y1="215" x2="255" y2="170" stroke="{SECONDARY_INDIGO}" stroke-width="2" stroke-opacity="0.75" />
<line x1="185" y1="155" x2="210" y2="150" stroke="#2D3B59" stroke-width="1.5" />
<line x1="210" y1="150" x2="235" y2="155" stroke="#2D3B59" stroke-width="1.5" />
<line x1="235" y1="155" x2="255" y2="170" stroke="#2D3B59" stroke-width="1.5" />
<line x1="165" y1="185" x2="145" y2="160" stroke="{SECONDARY_INDIGO}" stroke-width="2" />
<line x1="145" y1="160" x2="132" y2="140" stroke="{SECONDARY_INDIGO}" stroke-width="2" />
<line x1="132" y1="140" x2="120" y2="120" stroke="{PRIMARY_CYAN}" stroke-width="2" />
<line x1="185" y1="155" x2="180" y2="120" stroke="{SECONDARY_INDIGO}" stroke-width="2" />
<line x1="180" y1="120" x2="176" y2="88" stroke="{SECONDARY_INDIGO}" stroke-width="2" />
<line x1="176" y1="88" x2="174" y2="58" stroke="{PRIMARY_CYAN}" stroke-width="2.5" />
<line x1="210" y1="150" x2="210" y2="112" stroke="{SECONDARY_INDIGO}" stroke-width="2" />
<line x1="210" y1="112" x2="210" y2="76" stroke="{SECONDARY_INDIGO}" stroke-width="2" />
<line x1="210" y1="76" x2="210" y2="44" stroke="{PRIMARY_CYAN}" stroke-width="2.5" />
<line x1="235" y1="155" x2="238" y2="122" stroke="{SECONDARY_INDIGO}" stroke-width="2" />
<line x1="238" y1="122" x2="242" y2="92" stroke="{SECONDARY_INDIGO}" stroke-width="2" />
<line x1="242" y1="92" x2="245" y2="68" stroke="{PRIMARY_CYAN}" stroke-width="2" />
<line x1="255" y1="170" x2="264" y2="142" stroke="{SECONDARY_INDIGO}" stroke-width="2" />
<line x1="264" y1="142" x2="270" y2="120" stroke="{SECONDARY_INDIGO}" stroke-width="2" />
<line x1="270" y1="120" x2="276" y2="98" stroke="{PRIMARY_CYAN}" stroke-width="2" />
<line x1="210" y1="215" x2="210" y2="250" stroke="{SECONDARY_INDIGO}" stroke-width="2.5" stroke-dasharray="4,4" />
<circle cx="210" cy="215" r="5" fill="{PRIMARY_CYAN}" />
<circle cx="210" cy="215" r="9" fill="none" stroke="{PRIMARY_CYAN}" stroke-opacity="0.4" />
<circle cx="165" cy="185" r="3.5" fill="{SECONDARY_INDIGO}" />
<circle cx="185" cy="155" r="3.5" fill="{SECONDARY_INDIGO}" />
<circle cx="210" cy="150" r="3.5" fill="{SECONDARY_INDIGO}" />
<circle cx="235" cy="155" r="3.5" fill="{SECONDARY_INDIGO}" />
<circle cx="255" cy="170" r="3.5" fill="{SECONDARY_INDIGO}" />
<circle cx="145" cy="160" r="3" fill="{SECONDARY_INDIGO}" />
<circle cx="132" cy="140" r="3" fill="{SECONDARY_INDIGO}" />
<circle cx="180" cy="120" r="3" fill="{SECONDARY_INDIGO}" />
<circle cx="176" cy="88" r="3" fill="{SECONDARY_INDIGO}" />
<circle cx="210" cy="112" r="3" fill="{SECONDARY_INDIGO}" />
<circle cx="210" cy="76" r="3" fill="{SECONDARY_INDIGO}" />
<circle cx="238" cy="122" r="3" fill="{SECONDARY_INDIGO}" />
<circle cx="242" cy="92" r="3" fill="{SECONDARY_INDIGO}" />
<circle cx="264" cy="142" r="3" fill="{SECONDARY_INDIGO}" />
<circle cx="270" cy="120" r="3" fill="{SECONDARY_INDIGO}" />
<circle cx="120" cy="120" r="4.5" fill="{PRIMARY_CYAN}" />
<circle cx="120" cy="120" r="8" fill="none" stroke="{PRIMARY_CYAN}" stroke-opacity="0.5" />
<circle cx="174" cy="58" r="4.5" fill="{PRIMARY_CYAN}" />
<circle cx="174" cy="58" r="8" fill="none" stroke="{PRIMARY_CYAN}" stroke-opacity="0.6" />
<text x="184" y="55" font-family="monospace" font-size="9" fill="{PRIMARY_CYAN}">ID: 8</text>
<circle cx="210" cy="44" r="4.5" fill="{PRIMARY_CYAN}" />
<circle cx="210" cy="44" r="8" fill="none" stroke="{PRIMARY_CYAN}" stroke-opacity="0.6" />
<text x="218" y="42" font-family="monospace" font-size="9" fill="{PRIMARY_CYAN}">ID: 12</text>
<circle cx="245" cy="68" r="4" fill="{PRIMARY_CYAN}" />
<circle cx="245" cy="68" r="7" fill="none" stroke="{PRIMARY_CYAN}" stroke-opacity="0.5" />
<circle cx="276" cy="98" r="4" fill="{PRIMARY_CYAN}" />
<circle cx="276" cy="98" r="7" fill="none" stroke="{PRIMARY_CYAN}" stroke-opacity="0.5" />
<rect x="22" y="24" width="105" height="42" rx="4" fill="#0C1322" stroke="#22304C" stroke-width="0.8" />
<text x="28" y="38" font-family="monospace" font-size="8.5" fill="{TEXT_MUTED}">SAMPLING RATE</text>
<text x="28" y="54" font-family="monospace" font-size="12" font-weight="700" fill="{TEXT_PRIMARY}">30.0 FPS</text>
<rect x="290" y="200" width="112" height="42" rx="4" fill="#0C1322" stroke="#22304C" stroke-width="0.8" />
<text x="296" y="214" font-family="monospace" font-size="8.5" fill="{TEXT_MUTED}">INFERENCE TENSOR</text>
<text x="296" y="230" font-family="monospace" font-size="11" font-weight="700" fill="{PRIMARY_CYAN}">(64, 108) float32</text>
</svg>
</div>"""
    return textwrap.dedent(svg_raw).strip()


def render_static_kinematic_fallback() -> str:
    """Generate a graceful static fallback component if SVG or WebGL cannot initialize."""
    fallback_raw = f"""<div class="sb-kinematic-container" style="box-sizing: border-box; width: 100%; max-width: 100%; min-height: 240px; display: flex; flex-direction: column; justify-content: center; align-items: center; background: radial-gradient(circle at 50% 50%, rgba(56, 207, 255, 0.08) 0%, rgba(10, 15, 28, 0.95) 75%); border: 1px solid #26334C; border-radius: 12px; padding: 20px;">
<div style="font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: {PRIMARY_CYAN}; margin-bottom: 8px;">
MediaPipe Holistic Telemetry
</div>
<div style="font-size: 16px; font-weight: 700; color: {TEXT_PRIMARY}; margin-bottom: 4px;">
Kinematic Tracking Grid
</div>
<div style="font-size: 12px; color: {TEXT_SECONDARY}; text-align: center; max-width: 320px; line-height: 1.4;">
54 Spatial Joints (12 Upper-Body Pose + 42 Bimanual Hand Keypoints) Normalized to 108-D Tensor
</div>
<div style="margin-top: 14px; display: flex; gap: 8px;">
<span style="display: inline-block; padding: 4px 10px; border-radius: 9999px; font-size: 10px; font-family: monospace; background: rgba(56, 207, 255, 0.12); color: {PRIMARY_CYAN}; border: 1px solid rgba(56, 207, 255, 0.3);">30.0 FPS</span>
<span style="display: inline-block; padding: 4px 10px; border-radius: 9999px; font-size: 10px; font-family: monospace; background: rgba(113, 103, 255, 0.12); color: {SECONDARY_INDIGO}; border: 1px solid rgba(113, 103, 255, 0.3);">Tensor (64, 108)</span>
</div>
</div>"""
    return textwrap.dedent(fallback_raw).strip()

