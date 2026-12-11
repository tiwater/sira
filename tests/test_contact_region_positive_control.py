"""Positive certification control for the contact-region rule.

Every other scene we exercise ends in `unknown / contact_region_unresolved` or a blocked sweep, so without a
positive control the rule cannot be falsified in the direction that matters: a target that owns its measured
surface must still be able to reach a certified candidate. If certification ever becomes unreachable everywhere,
this test is the one that turns red.

The fixture renders one box from TWO camera poses so both pinch faces are measured and ingests them in one
bundle. It asserts the affordance verdict only: reaching a bound `clear` additionally needs tool geometry that
matches the candidate's certified jaw cavity, which a synthetic scene without a driver does not supply (the bound
sweep on this fixture reports blocked at terminal_target with excluded_contact_region absent).
"""
from __future__ import annotations

from typing import Any

import pytest


def test_two_view_box_certifies_a_contact_candidate() -> None:
    """A target that owns its surface from two views must be able to reach a certified candidate."""
    try:
        from sira.evidencescene_bridge import SiraEvidenceSceneBridge
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"sira bridge unavailable: {exc}")
    # The synthetic RGB-D renderer lives with the bridge fixtures; skip rather than fail if it is unavailable.
    builder_mod = pytest.importorskip("test_sira_unified_core", reason="synthetic frame builder unavailable")
    build = getattr(builder_mod, "_build_synthetic_rgbd_frame", None)
    if build is None:
        pytest.skip("synthetic frame builder unavailable")

    bridge = SiraEvidenceSceneBridge(scene_id="cert_positive_control", frame_id="world")
    if not bridge.available:
        pytest.skip("evidencescene unavailable")
    try:
        box, half = (0.55, 0.0, 0.25), (0.03, 0.03, 0.03)
        frames = [
            build(camera_id="cam_head", cam_pos=(0.0, 0.0, 0.85), cam_yaw_deg=0.0, box_center=box, box_half_ext=half),
            build(camera_id="cam_side", cam_pos=(0.55, -0.55, 0.85), cam_yaw_deg=60.0, box_center=box, box_half_ext=half),
        ]
        ingest = bridge.ingest_bundle(frames, turn=1, stride=1, effector_poses_world={"arm_0": [0.20, 0.0, 0.35]}, run_tracking=True)
        assert ingest.get("status") == "ok", ingest
        states = bridge.get_entity_states().get("entity_states_3d") or {}
        assert states, "no entity ingested"
        target = sorted(states)[0]
        aff = bridge.query_entity_affordances(target, intent="grasp", max_jaw_width_m=0.16, seed_world_xyz_m=box)
        candidates = aff.get("candidates") or []
        assert candidates, f"expected certified candidates, got {aff.get('status')}/{aff.get('reason')}"
        assert aff.get("status") == "ready", aff
        best: dict[str, Any] = aff.get("best_candidate") or candidates[0]
        assert best.get("candidate_id") and best.get("grasp_pose_4x4") and best.get("pregrasp_pose_4x4")
    finally:
        bridge.close()
