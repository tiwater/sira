"""Unit tests for pure-stdlib governed EpisodeBlackboard (`src/sira/episode_state.py`)."""
from __future__ import annotations

import ast
import math
from pathlib import Path
import sys

from sira.episode_state import EPISODE_STATE_CONTRACT_VERSION, EpisodeBlackboard


def test_episode_state_is_pure_stdlib() -> None:
    src = (Path(__file__).resolve().parents[1] / "src" / "sira" / "episode_state.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    stdlib = sys.stdlib_module_names
    non_stdlib = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in stdlib:
                    non_stdlib.append(top)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            top = node.module.split(".")[0]
            if top not in stdlib:
                non_stdlib.append(top)
    assert non_stdlib == []


def test_subgoal_proof_gate_rejects_unproven_or_stale_or_blocking_verdicts() -> None:
    bb = EpisodeBlackboard()
    bb.advance_turn(1, scene_cursor={"epoch": 1, "revision": 3, "scene_id": "s1"})
    assert bb.declare_subgoal("sg1", "Place mug on drip tray", target_entity_id="mug_1")["ok"] is True
    assert bb.declare_subgoal("sg2", "Close upper cabinet door", target_entity_id="cab_door_1")["ok"] is True

    # Cannot bypass proof gate via update_subgoal_status("verified").
    bypass = bb.update_subgoal_status("sg1", "verified")
    assert bypass["ok"] is False and bypass["reason"] == "verified_requires_cursor_proof"

    # Cannot verify without a real cursor.
    no_cur = bb.verify_subgoal("sg1", proof_cursor=None, proof_verdict="contained")
    assert no_cur["ok"] is False and no_cur["reason"] == "missing_or_invalid_proof_cursor"

    # Cannot verify with unknown/occluded/partially_open/unchanged verdicts.
    for bad_v in ("no", "unchanged", "unknown", "unavailable", "occluded", "partially_open", "not_contained"):
        bad = bb.verify_subgoal("sg1", proof_cursor={"epoch": 1, "revision": 3}, proof_verdict=bad_v)
        assert bad["ok"] is False and bad["reason"] == "proof_verdict_not_passing"

    # Cannot verify with a stale prior-epoch cursor.
    stale = bb.verify_subgoal("sg1", proof_cursor={"epoch": 0, "revision": 9}, proof_verdict="contained")
    assert stale["ok"] is False and stale["reason"] == "stale_proof_cursor_epoch"

    # Completion readiness is False while unverified subgoals remain.
    readiness = bb.assess_completion_readiness()
    assert readiness["ready_to_finish"] is False
    assert readiness["verified_count"] == 0 and readiness["declared_count"] == 2

    # Valid same-epoch cursor + passing verdict verifies sg1.
    ok1 = bb.verify_subgoal(
        "sg1",
        proof_cursor={"epoch": 1, "revision": 4},
        proof_verdict="contained",
        proof_summary="mug_1 contained inside drip_tray",
    )
    assert ok1["ok"] is True and ok1["subgoal"]["status"] == "verified"
    assert bb.assess_completion_readiness()["ready_to_finish"] is False

    # Verify sg2 -> now ready_to_finish is True.
    ok2 = bb.verify_subgoal("sg2", proof_cursor={"epoch": 1, "revision": 5}, proof_verdict="closed")
    assert ok2["ok"] is True
    assert bb.assess_completion_readiness()["ready_to_finish"] is True

    # Advancing epoch invalidates prior-epoch verified proofs!
    bb.advance_turn(2, scene_cursor={"epoch": 2, "revision": 1})
    assert bb.assess_completion_readiness()["ready_to_finish"] is False
    assert bb.assess_completion_readiness()["verified_count"] == 0


def test_visited_stations_bounded_vars_digest_and_restart_roundtrip() -> None:
    bb = EpisodeBlackboard(max_vars=4, max_var_bytes=256)
    bb.advance_turn(1, scene_cursor={"epoch": 1, "revision": 1})

    # Station recording merges nearby visits and tracks blocked directions & entity locations.
    s1 = bb.record_station(
        base_world_xy_m=(1.0, 2.0),
        base_yaw_rad=0.0,
        observed_entity_ids=("croissant_1", "board_1"),
        blocked_direction="+x_forward",
    )
    sid1 = s1["station"]["station_id"]
    s1_again = bb.record_station(
        base_world_xy_m=(1.08, 2.05),
        base_yaw_rad=0.10,
        turn=2,
        observed_entity_ids=("board_1", "knife_1"),
    )
    assert s1_again["station"]["station_id"] == sid1
    assert s1_again["station"]["visit_count"] == 2
    assert "+x_forward" in s1_again["station"]["blocked_directions"]

    s2 = bb.record_station(
        base_world_xy_m=(2.5, 2.0),
        base_yaw_rad=math.pi / 2.0,
        turn=5,
        observed_entity_ids=("jam_jar_1",),
    )
    assert s2["station"]["station_id"] != sid1
    found = bb.find_stations_with_entity("board_1")
    assert len(found) == 1 and found[0]["station_id"] == sid1

    # Bounded working vars enforce limits & JSON safety.
    assert bb.set_var("hinge_xy", [1.4, 2.2])["ok"] is True
    assert bb.set_var("_private", 1)["ok"] is False
    assert bb.set_var("too_big", "x" * 400)["ok"] is False
    sync = bb.sync_vars({"hinge_xy": [1.4, 2.2], "attempts": 2, "_bad": 9, "ok_flag": True})
    assert sync["ok"] is False and "_bad" in sync["rejected"]
    assert bb.get_var("attempts") == 2

    # Digest preserves all earlier turns across 15 turns.
    for t in range(1, 16):
        bb.record_turn_digest(
            turn=t,
            steps_before=(t - 1) * 20,
            steps_after=t * 20,
            actions=["move_eef"],
            summary=f"Turn {t} summary",
            scene_revision=t,
        )
    pv = bb.prompt_view(recent_turns_excluded=5)
    assert pv["contract_version"] == EPISODE_STATE_CONTRACT_VERSION
    assert len(pv["earlier_turns_digest"]) == 10
    assert pv["earlier_turns_digest"][0]["turn"] == 1
    assert pv["earlier_turns_digest"][-1]["turn"] == 10

    # Attention (capped at 3 provisional items) & anti-repeat attempt hypothesis warnings.
    att = bb.set_attention(
        [
            {"concern": "Overhang clearance under spout", "check": "es_check_clearance", "when": "before insert"},
            {"concern": "Door second leaf still closed", "check": "es_assess_revolute", "when": "before done"},
            {"concern": "Item 3", "check": "chk3", "when": "now"},
            {"concern": "Item 4 dropped by cap", "check": "chk4", "when": "never"},
        ]
    )
    assert att["ok"] is True and att["count"] == 3
    assert all(a["source_kind"] == "actor_judgment" for a in att["attention"])
    h1 = bb.record_attempt_hypothesis(target_key="knob_1", approach_signature="pitch=60,droll=+1.57", outcome="unchanged")
    assert h1["ok"] is True and h1["repeat_pattern_warning"] is False
    h2 = bb.record_attempt_hypothesis(target_key="knob_1", approach_signature="pitch=60,droll=+1.57", outcome="stalled")
    assert h2["ok"] is True and h2["repeat_pattern_warning"] is True and h2["repeat_count_for_signature"] == 2
    pv2 = bb.prompt_view(recent_turns_excluded=5)
    assert len(pv2["attention"]) == 3
    assert pv2["repeat_pattern_warnings"][0]["target_key"] == "knob_1"

    # Full serialization / restart round-trip.
    restored = EpisodeBlackboard.from_dict(bb.to_dict())
    assert restored.to_dict() == bb.to_dict()
