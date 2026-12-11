"""Branch and enclosure evidence must survive from the receipt to the bounded repair diagnostics (`sira-6qtg`).

One receipt can carry several hypothesis branches plus a separate enclosure result. Projecting only the primary
verdict hid the carried-branch conclusion and the reason an enclosure stayed unproven from the offline repair model,
so a replay that changed the carried branch from blocked to clear produced an identical diagnostic. No decision,
veto or actuation permission changes here: this is diagnostic visibility only.
"""
from __future__ import annotations

import json
from copy import deepcopy

from sira.self_audit import build_causal_episode_digest, extract_step_outcome_projection, format_repair_failure_diagnostics

_STATIONARY = "stationary_branch_obstacle_or_new_target_contact"
_CARRIED = "carried_branch_payload_collision"
_ENCLOSURE = "no_effector_context"


def _payload(*, carried_decision: str = "blocked", carried_reason: str = _CARRIED, enclosure_reason: str = _ENCLOSURE) -> dict:
    return {
        "ok": True, "status": "done", "violated_limit": None, "physical_steps": 0,
        "swept_clearance": {
            "decision": "blocked", "reason": _STATIONARY,
            "cursor": {"scene_id": "sira_scene", "epoch": 4, "revision": 8},
            "metrics": {"dual_hypothesis_probe": {
                "proposed_payload_entity_id": "glass coffee carafe", "active": True,
                "stationary_branch": {"decision": "blocked", "reason": _STATIONARY, "safe_travel_distance_m": 0.0,
                                      "blocking_entity_id": "glass coffee carafe"},
                "carried_branch": {"decision": carried_decision, "reason": carried_reason, "safe_travel_distance_m": 0.0,
                                   "blocking_entity_id": "glass coffee carafe"},
                "closed_loop_enclosure": {"proven": False, "reason": enclosure_reason},
            }},
        },
    }


def _step(payload: dict) -> dict:
    """A trace row exactly as the governed runtime captures it: truncated preview plus the typed projection."""
    step = {"step": 24, "action": "preview_motion", "read_only": True, "state": "done",
            "arguments": {"arm": "left_arm", "held_entity_id": "glass coffee carafe"},
            "result_preview": json.dumps(payload)[:400], "telemetry": {}}
    step["outcome"] = extract_step_outcome_projection(step, raw_payload=payload)
    return step


def _diagnostics(step: dict, *, cap: int) -> str:
    digest = build_causal_episode_digest([step], return_value={"status": "paused_for_operator"},
                                         verify_result={"passed": False})
    return format_repair_failure_diagnostics(
        {"causal_digest": digest, "attribution": {"layer": "policy", "code": "decision_blocked", "auto_repair_eligible": True}},
        max_chars=cap)


def test_projection_keeps_every_branch_and_the_enclosure_reason():
    payload = _payload()
    proj = extract_step_outcome_projection(_step(payload), raw_payload=payload)
    # The executed motion veto is unchanged: the primary decision and reason stay the receipt's own.
    assert proj["decision"] == "blocked" and proj["reason"] == _STATIONARY
    branches = proj["branch_evidence"]["branches"]
    assert branches["stationary_branch"]["decision"] == "blocked"
    assert branches["carried_branch"] == {"decision": "blocked", "reason": _CARRIED,
                                         "safe_travel_distance_m": 0.0, "blocking_entity_id": "glass coffee carafe"}
    assert proj["branch_evidence"]["enclosure"]["closed_loop_enclosure"] == {"proven": False, "reason": _ENCLOSURE}
    assert proj["branch_evidence"]["payload_entity_id"] == "glass coffee carafe"
    # The controlled replay: same stationary verdict, different carried verdict and enclosure reason.
    other = _payload(carried_decision="clear", carried_reason="fixture_calibrated_free",
                     enclosure_reason="fixture_missing_calibration")
    assert proj != extract_step_outcome_projection(_step(other), raw_payload=other)


def test_digest_and_budgeted_diagnostics_carry_the_branch_evidence():
    step = _step(_payload())
    digest = build_causal_episode_digest([step], return_value={"status": "paused_for_operator"},
                                         verify_result={"passed": False})
    group = next(g for g in digest["decision_outcomes"] if g["tool"] == "preview_motion")
    assert group["sample"]["branch_evidence"]["branches"]["carried_branch"]["reason"] == _CARRIED
    for cap in (7600, 5200, 3600):
        text = _diagnostics(step, cap=cap)
        assert len(text) <= cap
        json.loads(text)
        assert _CARRIED in text and _ENCLOSURE in text, cap
    # Below the engine's budget floor the formatter falls back to its bounded preview for ANY payload of this size;
    # the branch evidence is reserved, so it still survives and the block stays parseable without inventing a branch.
    tight = _diagnostics(step, cap=1800)
    assert len(tight) <= 1800
    assert _CARRIED in tight and _ENCLOSURE in tight
    json.loads(tight)
    control = _diagnostics(_step(_payload(carried_decision="clear", carried_reason="fixture_calibrated_free",
                                          enclosure_reason="fixture_missing_calibration")), cap=3600)
    assert "fixture_calibrated_free" in control and _CARRIED not in control


def test_normal_non_payload_preview_control_has_no_branch_evidence():
    payload = {"ok": True, "status": "done", "swept_clearance": {"decision": "clear", "reason": "path_free",
                                                                 "cursor": {"scene_id": "sira_scene", "epoch": 1, "revision": 1}}}
    step = _step(payload)
    assert "branch_evidence" not in step["outcome"]
    digest = build_causal_episode_digest([step], return_value={"status": "ok"}, verify_result={"passed": True})
    assert "branch_evidence" not in json.dumps(digest)
    assert deepcopy(step["outcome"])["decision"] == "clear"
