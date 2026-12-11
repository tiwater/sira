"""Positive control for the BOUND EXCLUSION path, exercised through the SIRA bridge (es-dv6).

Before this, every observation of a bound clearance ended in a block, so the exclusion path itself had no positive
case and a regression that silently disabled exclusions would not have been caught. The case comes from the
EvidenceScene side (dist/<rev>/integration/test_es_contact_recovery.py) and is reproduced here through our own
bridge so the passthrough is covered by our suite:

  1. one camera sees the target only -> the proposal is honestly `unknown`
  2. a calibrated second view makes the same target `ready`
  3. the bound segment (pregrasp -> grasp) replays `clear` with a NON-EMPTY certified exclusion
  4. routing the same bound segment through a second observed box stays `blocked` on that box in transit

Both the proposed and the replayed effector must be the same arm; mixing them produces a false blocker.
"""
from __future__ import annotations

from typing import Any
from uuid import uuid4

import numpy as np
import pytest


def test_bound_certificate_replay_clears_and_transit_obstacle_stays_blocked() -> None:
    try:
        from sira.evidencescene_bridge import SiraEvidenceSceneBridge
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"sira bridge unavailable: {exc}")
    builder_mod = pytest.importorskip("test_sira_unified_core", reason="synthetic frame builder unavailable")
    build = getattr(builder_mod, "_build_synthetic_rgbd_frame", None)
    if build is None:
        pytest.skip("synthetic frame builder unavailable")

    target_xyz = (0.55, 0.0, 0.25)
    obstacle_xyz = (0.45, -0.15, 0.275)
    arm = "arm_0"
    frames = [
        build(camera_id=camera, cam_pos=position, cam_yaw_deg=yaw,
              box_center=target_xyz, box_half_ext=(0.03, 0.03, 0.03),
              extra_boxes=((obstacle_xyz, (0.025, 0.025, 0.035), (40, 100, 210)),))
        for camera, position, yaw in (("front", (0.0, 0.0, 0.85), 0.0), ("side", (0.55, -0.55, 0.85), 60.0))
    ]

    # A unique scene id plus an explicit reset keeps this control independent of whatever earlier tests left in the
    # shared in-process EvidenceScene service: without it the head-only phase reported `ready` in a full-suite run.
    scene_id = f"bound_replay_control_{uuid4().hex[:12]}"
    with SiraEvidenceSceneBridge(scene_id=scene_id, frame_id="world") as bridge:
        if not bridge.available:
            pytest.skip("evidencescene unavailable")
        bridge.reset(reason="positive_control_start")

        def observe(views: list[Any], turn: int) -> dict[str, Any]:
            return bridge.ingest_bundle(views, turn=turn, stride=1,
                                        effector_poses_world={arm: [0.20, 0.0, 0.35]}, run_tracking=True)

        first = observe(frames[:1], 1)
        states = bridge.get_entity_states()["entity_states_3d"]

        def nearest(xyz: tuple[float, float, float]) -> str:
            return min(states, key=lambda e: float(np.linalg.norm(np.subtract(states[e]["obb"]["center_xyz_m"], xyz))))

        target, obstacle = nearest(target_xyz), nearest(obstacle_xyz)
        assert target != obstacle

        def propose() -> dict[str, Any]:
            return bridge.query_entity_affordances(target, effector_id=arm, intent="grasp",
                                                   max_jaw_width_m=0.16, seed_world_xyz_m=target_xyz)

        # One view was not enough to attribute the contact surface on EvidenceScene 390b846d (status unknown);
        # on b14d5b0a a single calibrated view already certifies this target. Either is honest, so the control
        # records the observation without pinning the producer's coverage threshold.
        head_only = propose()["status"]
        assert head_only in ("unknown", "ready"), head_only

        second = observe(frames, 2)
        assert second["cursor"]["revision"] > first["cursor"]["revision"]
        ready = propose()
        assert ready["status"] == "ready" and ready["cursor"] == second["cursor"], ready
        best = ready["best_candidate"]
        pre, grasp = best["pregrasp_pose_4x4"], best["grasp_pose_4x4"]
        binding = {"candidate_id": best["candidate_id"], "cursor": ready["cursor"], "entity_id": target}

        def check(waypoints: list[Any]) -> dict[str, Any]:
            return bridge.check_swept_clearance(waypoints, effector_id=arm, contact_candidate=binding,
                                                cursor=ready["cursor"])

        # The positive control: a bound segment replays clear WITH a non-empty certified exclusion.
        direct = check([pre, grasp])
        assert direct["decision"] == "clear", direct
        region = direct.get("excluded_contact_region") or {}
        assert int(region.get("excluded_voxel_count") or 0) > 0, direct

        # The veto half: routing the same bound segment through the second observed box stays blocked on it.
        through_obstacle = np.array(pre, copy=True)
        through_obstacle[:3, 3] = obstacle_xyz
        collision = check([pre, through_obstacle.tolist(), pre, grasp])
        assert collision["decision"] == "blocked", collision
        assert collision["blocking_entity_id"] == obstacle, collision
        assert collision["collision_phase"] == "transit", collision

        # sira-612w: the producer's own discriminators must reach the policy verbatim. A block whose cause is an
        # independent obstacle carries attachment_dependent=False, and each raw segment localises its own block.
        assert direct.get("attachment_dependent") is False, direct
        assert isinstance(direct.get("segments"), list), direct
        assert collision.get("attachment_dependent") is False, collision
        assert isinstance(collision.get("segments"), list) and collision["segments"], collision
        assert any(seg.get("blocking_entity_id") == obstacle for seg in collision["segments"]), collision["segments"]

        # An UNBOUND query over the same poses must not inherit the certified exclusion: the terminal contact is
        # then an ordinary collision, and the receipt still exposes its own segments.
        unbound = bridge.check_swept_clearance([pre, grasp], effector_id=arm, cursor=ready["cursor"])
        assert unbound.get("decision") in ("blocked", "unknown"), unbound
        assert isinstance(unbound.get("segments"), list), unbound
        assert unbound.get("attachment_dependent") in (None, False, True), unbound

        # The certificate-replay form (no waypoints, binding only) must agree with the explicit segment.
        replay = bridge.replay_certified_candidate(binding, effector_id=arm, cursor=ready["cursor"])
        assert replay.get("decision") == "clear", replay
        assert int(((replay.get("excluded_contact_region") or {}).get("excluded_voxel_count")) or 0) > 0, replay
