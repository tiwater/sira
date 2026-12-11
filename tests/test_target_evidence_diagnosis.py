"""The queried target, the returned target and the contact evidence stay separate in the diagnosis (`sira-0pd`).

A policy can query one entity and then name another in its return value, and the contact evidence that stayed
unobserved is a third fact. A diagnosis that keeps only one of them cannot tell a stale same-label sibling from a
missing opposing surface, so it must not claim a root cause it has not established, and it must not route that
mismatch to a policy repair.
"""
from __future__ import annotations

from sira.execution_evidence import ExecutionEvidence, TriPathRouter
from sira.probing import build_failure_hypothesis_ledger
from sira.self_audit import build_target_evidence

_TERMINAL = {"scene_id": "sira_scene", "epoch": 10, "revision": 12}
_QUERY = {"scene_id": "sira_scene", "epoch": 10, "revision": 8}
_EARLIER = {"scene_id": "sira_scene", "epoch": 10, "revision": 9}
_READ_ONLY_TOOLS = [{"name": "es_query_affordances", "annotations": {"readOnlyHint": True}}]


def _entity(label: str, *, verified_at: dict, exact: int | None = None) -> dict:
    row = {"visibility": "verified", "label_ambiguity": False, "concept_label": label,
           "last_verified_cursor": dict(verified_at)}
    if exact is not None:
        row["exact_label_match_count"] = exact
    return row


def _evidence(*, returned_id: str = "cup_1", auto_repair_eligible: bool = True) -> dict:
    query_row = {
        "step": 27, "action": "es_query_affordances", "read_only": True, "state": "ok",
        "arguments": {"entity_id": "cup", "contact_mode": "antipodal"},
        "outcome": {"step": 27, "tool": "es_query_affordances", "decision": "unknown",
                    "reason": "contact_region_unresolved", "cursor": dict(_QUERY)},
        "telemetry": {}, "result_preview": "{}",
        "spatial_entities": {"cup": _entity("bottom kraft paper cup", verified_at=_QUERY, exact=2)},
    }
    earlier_row = {
        "step": 20, "action": "es_get_scene_summary", "read_only": True, "state": "ok", "arguments": {},
        "outcome": {"step": 20, "tool": "es_get_scene_summary", "decision": "ok", "reason": None, "cursor": dict(_EARLIER)},
        "telemetry": {}, "result_preview": "{}",
        "spatial_entities": {"cup_1": _entity("bottom kraft paper cup", verified_at=_EARLIER)},
    }
    summary_row = {
        "step": 30, "action": "es_get_scene_summary", "read_only": True, "state": "ok", "arguments": {},
        "outcome": {"step": 30, "tool": "es_get_scene_summary", "decision": "ok", "reason": None, "cursor": dict(_TERMINAL)},
        "telemetry": {}, "result_preview": "{}",
        "spatial_entities": {"cup": _entity("bottom kraft paper cup", verified_at=_TERMINAL, exact=2)},
        "spatial_entity_ids": ["cup", "cup_1"],
    }
    return {
        "evidence_id": "ev-o-it6", "task_id": "pour_coffee_midair", "seed": 0, "split_kind": "seen_dev",
        "skill_sha256": "c" * 64, "physical_steps": 0, "task_passed": False, "ast_compliant": True,
        "attribution": {"layer": "perception", "code": "decision_unknown", "recommended_owner": "perception_owner",
                        "auto_repair_eligible": auto_repair_eligible, "summary": "contact_region_unresolved"},
        "mcp_trace": [earlier_row, query_row, summary_row],
        "return_value": {"status": "paused_for_operator", "blocked_entity_id": returned_id,
                         "scene_cursor": dict(_TERMINAL), "summary": "The selected track is unresolved."},
        "schema_key_misses": [], "actuation_refusals": [], "world_contract": {"mcp_tool_contracts": {}},
    }


def test_target_evidence_separates_queried_returned_and_contact():
    evidence = build_target_evidence(_evidence())
    queried = evidence["queried_entities"][0]
    returned = evidence["returned_entity"]
    assert queried["entity_id"] == "cup" and queried["identity_status"] == "current"
    assert queried["query_cursor"] == _QUERY and queried["last_verified_cursor"] == _TERMINAL
    assert returned["entity_id"] == "cup_1" and returned["identity_status"] == "stale"
    assert returned["returned_cursor"] == _TERMINAL and returned["observed_at_cursor"] == _EARLIER
    assert returned["present_in_terminal_scene"] is True
    assert evidence["queried_equals_returned"] is False and evidence["root_cause_established"] is False
    # The contact evidence is its own fact and is never merged into the identity status.
    assert evidence["contact_evidence"] == {"reasons": ["contact_region_unresolved"], "tools": ["es_query_affordances"]}

    same = build_target_evidence(_evidence(returned_id="cup"))
    assert same["queried_equals_returned"] is True and same["root_cause_established"] is True


def test_ledger_keeps_the_evidence_and_refuses_repair_on_a_mismatch():
    ledger = build_failure_hypothesis_ledger(_evidence(), _READ_ONLY_TOOLS)
    assert ledger["probe_decision"] == "unresolved_target_evidence"
    assert ledger["target_evidence"]["returned_entity"]["identity_status"] == "stale"
    same = build_failure_hypothesis_ledger(_evidence(returned_id="cup"), _READ_ONLY_TOOLS)
    assert same["probe_decision"] != "unresolved_target_evidence"
    assert "target_evidence" in same


def test_system_diagnosis_names_the_failing_tool_and_keeps_the_distinction():
    raw = _evidence(auto_repair_eligible=False)
    ev = ExecutionEvidence(evidence_id=raw["evidence_id"], task_id=raw["task_id"], seed=raw["seed"],
                           split_kind=raw["split_kind"], skill_sha256=raw["skill_sha256"],
                           attribution=raw["attribution"], return_value=raw["return_value"],
                           mcp_trace=tuple(raw["mcp_trace"]), world_contract=raw["world_contract"])
    diag = TriPathRouter._build_diagnosis(ev, iter_index=6, layer="perception", code="decision_unknown",
                                          summary="contact_region_unresolved")
    assert diag.failing_tool == "es_query_affordances"
    assert diag.target_evidence["queried_equals_returned"] is False
    assert diag.target_evidence["root_cause_established"] is False
