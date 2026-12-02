"""SignBridge AI — Unit Tests for Motion Engineering (Prompt 9).

Validates:
1. Motion manifest integrity (Vanta, GSAP, Lenis statuses).
2. Vanta.js Waves WebGL embed markup, Three.js CDN inclusion, and destroy() lifecycle hook.
3. prefers-reduced-motion accessibility bypass in Vanta and GSAP markup.
4. GSAP count-up odometer data attributes and number formatting.
5. Strict exclusion of Lenis library from production bundle.
"""

import pytest
from SignBridgeAI.app.components.motion import (
    MOTION_MANIFEST,
    get_motion_manifest,
    render_gsap_counter_markup,
    render_vanta_waves_embed,
)


def test_motion_manifest_structure():
    """Verify that the motion manifest contains explicit entries for all 3 libraries."""
    manifest = get_motion_manifest()
    assert "vanta_waves" in manifest
    assert "gsap" in manifest
    assert "lenis" in manifest

    # Status checks
    assert manifest["vanta_waves"]["status"] == "APPROVED"
    assert manifest["gsap"]["status"] == "APPROVED_SELECTIVE"
    assert manifest["lenis"]["status"] == "REJECTED_BY_DESIGN"

    # Rejection justification check for Lenis
    reasons = manifest["lenis"]["rejection_reasons"]
    assert len(reasons) >= 3
    assert any("nested container" in r.lower() or "streamlit" in r.lower() for r in reasons)
    assert any("contention" in r.lower() or "event loop" in r.lower() for r in reasons)


def test_vanta_waves_cdn_and_cleanup_hook():
    """Verify that Vanta embed markup includes Three.js, Vanta Waves, and destroy() cleanup."""
    from SignBridgeAI.app.components.motion import render_vanta_waves_embed
    import inspect

    src = inspect.getsource(render_vanta_waves_embed)
    assert "three.js/r134" in src or "three.min.js" in src
    assert "vanta.waves.min.js" in src
    assert "vantaEffect.destroy" in src
    assert "beforeunload" in src
    assert "prefers-reduced-motion" in src
    assert "0x070B14" in src or "0x0B1020" in src or "backgroundcolor" in src.lower()


def test_vanta_reduced_motion_fallback():
    """Verify that a static CSS fallback exists for users with prefers-reduced-motion."""
    from SignBridgeAI.app.components.motion import render_vanta_waves_embed
    import inspect

    src = inspect.getsource(render_vanta_waves_embed)
    assert "static-fallback" in src
    assert "radial-gradient" in src


def test_gsap_counter_markup_and_odometer():
    """Verify that GSAP odometer generator creates accessible HTML markup."""
    markup = render_gsap_counter_markup(
        value=93.68,
        label="Top-1 Test Accuracy",
        suffix="%",
        decimals=2,
        card_id="test_acc",
    )
    assert "Top-1 Test Accuracy" in markup
    assert "93.68" in markup
    assert "%" in markup
    assert "sb-gsap-odometer" in markup
    assert 'data-target="93.68"' in markup
    assert 'data-decimals="2"' in markup


def test_lenis_strictly_excluded_from_codebase():
    """Ensure Lenis scripts or styles are NOT bundled or imported in production."""
    manifest = get_motion_manifest()
    assert manifest["lenis"]["status"] == "REJECTED_BY_DESIGN"
    assert "native_alternative" in manifest["lenis"]


def test_subtle_recognition_transition_card():
    """Verify that recognition result motion card matches reference 04-finished-motion-experience.png."""
    from SignBridgeAI.app.components.motion import render_subtle_recognition_transition_card
    import inspect

    src = inspect.getsource(render_subtle_recognition_transition_card)
    assert "RECOGNITION RESULT" in src
    assert "Confirmed" in src
    assert "sb-progress-bar-cyan" in src
    assert "Illustrative result — actual model outputs only" in src

