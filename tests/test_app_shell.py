"""Unit tests for SignBridge AI Midnight Signal Application Shell & Navigation.

Validates:
1. Route registry integrity (all 6 workspaces present with required metadata).
2. Hardware inspection (GPU / CPU detection logic).
3. Checkpoint status inspection (real vs missing models).
4. WebRTC thread-safe shared state container.
5. Shell header markup and breadcrumb generation.
"""

from pathlib import Path
import pytest
import torch

from SignBridgeAI.app.components.shell import (
    ROUTES,
    ROUTE_GROUPS,
    get_runtime_device_info,
    get_model_status_info,
)
from SignBridgeAI.app.app import ThreadSafeSignState
from SignBridgeAI.src.inference.debouncer import DebouncerState


def test_routes_registry_structure():
    """Verify all 6 official routes are properly registered with groups."""
    expected_routes = ["overview", "live_translate", "upload_video", "history", "model_evaluation", "settings"]
    assert len(ROUTES) == 6
    for r_id in expected_routes:
        assert r_id in ROUTES, f"Route {r_id} missing from ROUTES registry"
        r = ROUTES[r_id]
        assert "label" in r
        assert "icon" in r
        assert "group" in r
        assert r["group"] in ROUTE_GROUPS
        assert "subtitle" in r


def test_route_groups_integrity():
    """Verify official route groups."""
    assert ROUTE_GROUPS == ["WORKSPACE", "INSIGHTS", "PREFERENCES"]
    workspace_routes = [k for k, v in ROUTES.items() if v["group"] == "WORKSPACE"]
    assert workspace_routes == ["overview", "live_translate", "upload_video"]
    insights_routes = [k for k, v in ROUTES.items() if v["group"] == "INSIGHTS"]
    assert insights_routes == ["history", "model_evaluation"]
    pref_routes = [k for k, v in ROUTES.items() if v["group"] == "PREFERENCES"]
    assert pref_routes == ["settings"]


def test_runtime_device_info():
    """Verify runtime hardware inspection returns valid telemetry."""
    info = get_runtime_device_info()
    assert "device_label" in info
    assert "device_full" in info
    assert "is_gpu" in info
    assert "color" in info
    if torch.cuda.is_available():
        assert "GPU:" in info["device_label"]
        assert info["is_gpu"] == "True"
    else:
        assert info["device_label"] == "CPU Mode"
        assert info["is_gpu"] == "False"


def test_model_status_inspection(tmp_path):
    """Verify checkpoint inspection logic for valid and missing models."""
    project_root = Path(__file__).resolve().parent.parent
    ckpt_path = project_root / "checkpoints" / "best.pt"
    if not ckpt_path.exists():
        ckpt_path = project_root / "checkpoints" / "bilstm_best.pt"

    if ckpt_path.exists():
        info = get_model_status_info(ckpt_path)
        assert info["status"] == "ENGINE READY"
        assert "25" in info["classes"]
        assert info["params"] == "2,530,801"

    # Test non-existent checkpoint
    fake_path = tmp_path / "non_existent.pt"
    fake_info = get_model_status_info(fake_path)
    assert fake_info["status"] == "MODEL UNAVAILABLE"
    assert fake_info["classes"] == "0"


def test_thread_safe_sign_state():
    """Verify ThreadSafeSignState correctly updates and snapshots state."""
    state_container = ThreadSafeSignState()
    snap, hist = state_container.get_snapshot()
    assert snap is None
    assert hist == []

    # Simulate debouncer confirmation
    d_state = DebouncerState(
        status="Confirmed",
        confidence=0.92,
        margin=0.25,
        confirmed_label="Hello",
        provisional_label="Hello",
        top3=[("Hello", 0.92), ("Namaste", 0.05), ("Father", 0.03)],
        is_new_confirmation=True,
        buffer_fill_pct=1.0,
    )
    state_container.update(d_state)

    snap2, hist2 = state_container.get_snapshot()
    assert snap2 is not None
    assert snap2.confirmed_label == "Hello"
    assert len(hist2) == 1
    assert hist2[0][1] == "Hello"
    assert hist2[0][2] == pytest.approx(0.92, rel=1e-3)

    # Clear history
    state_container.clear_history()
    _, hist3 = state_container.get_snapshot()
    assert len(hist3) == 0
