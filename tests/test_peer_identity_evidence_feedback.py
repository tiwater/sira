"""Typed peer-identity evidence must reach the offline repair input, distinct from missing (`sira-3ry7`).

Plane 2 publishes `metrics.identity_evidence` for same-label records: independent-view support, counter-evidence,
unproven, or nothing at all. Dropping it made all four indistinguishable in the repair input. This is information
passing only: the published ambiguity bit, every contact certificate and every motion veto stay untouched, and the
evidence stays bound to its own cursor and peers so stale or different-peer evidence cannot be cross-used.
"""
from __future__ import annotations

import json
from copy import deepcopy

from sira.probing import build_failure_hypothesis_ledger
from sira.self_audit import build_causal_episode_digest, format_repair_failure_diagnostics, project_spatial_entity_evidence

_CURSOR = {"scene_id": "sira_scene", "epoch": 4, "revision": 4}
_STALE_CURSOR = {"scene_id": "sira_scene", "epoch": 3, "revision": 9}
_ENTITY = "glass coffee carafe"
_PEER = "glass coffee carafe_1"


def _payload(status: str | None, *, corroborating=("head_cam", "overview"), contradicting=(), peers=(_PEER,), cursor=_CURSOR) -> dict:
    state = {
        "obb": {"center_xyz_m": [0.1, 0.2, 0.3]}, "visibility": "verified", "label_ambiguity": True,
        "concept_label": _ENTITY, "last_verified_cursor": dict(cursor),
    }
    if status is not None:
        state["metrics"] = {"identity_evidence": {
            "status": status, "anti_split_mode": "annotate", "same_concept_label": True, "concept_label": _ENTITY,
            "subject_id": _ENTITY, "peer_ids": list(peers), "conflicting_cameras": ["left_wrist"],
            "independent_corroborating_cameras": list(corroborating),
            "independent_contradicting_cameras": list(contradicting),
            "cross_view_depth_support": {"head_cam": {"camera_role": "fixed_world", "independent_baseline": True,
                                                      "min_baseline_to_conflicting_m": 0.54243,
                                                      "subject_points_total": 2048}},
        }}
    return {"scene_cursor": dict(cursor), "entity_states_3d": {_ENTITY: state}}


def _project(payload: dict) -> dict:
    return project_spatial_entity_evidence("es_get_scene_summary", {"entity_id": _ENTITY}, payload)[_ENTITY]


def _step(payload: dict) -> dict:
    """A trace row exactly as the governed runtime captures it."""
    step = {"step": 9, "action": "es_get_scene_summary", "read_only": True, "state": "ok",
            "arguments": {"entity_id": _ENTITY},
            "outcome": {"step": 9, "tool": "es_get_scene_summary", "decision": "ok", "reason": None, "cursor": dict(_CURSOR)},
            "telemetry": {}, "result_preview": "{}",
            "spatial_entities": project_spatial_entity_evidence("es_get_scene_summary", {"entity_id": _ENTITY}, payload)}
    return step


def _diagnostics(payload: dict, *, cap: int) -> str:
    digest = build_causal_episode_digest([_step(payload)], return_value={"status": "paused_for_operator"},
                                         verify_result={"passed": False})
    return format_repair_failure_diagnostics(
        {"causal_digest": digest, "attribution": {"layer": "policy", "code": "decision_unknown", "auto_repair_eligible": True}},
        max_chars=cap)


def test_typed_identity_evidence_is_distinct_from_missing():
    supported = _project(_payload("confirmed_single_entity_independent_view"))
    contradicted = _project(_payload("contradicted_distinct_peers", corroborating=(), contradicting=("head_cam", "right_wrist")))
    unproven = _project(_payload("unknown_uncorroborated", corroborating=(), contradicting=()))
    missing = _project(_payload(None))
    assert "identity_evidence" not in missing
    assert supported != missing and contradicted != missing and unproven != missing
    assert supported != contradicted and supported != unproven
    ev = supported["identity_evidence"]
    assert ev["status"] == "confirmed_single_entity_independent_view"
    assert ev["independent_corroborating_cameras"] == ["head_cam", "overview"]
    assert ev["peer_ids"] == [_PEER] and ev["subject_id"] == _ENTITY
    assert ev["evidence_cursor"] == _CURSOR
    assert contradicted["identity_evidence"]["independent_contradicting_cameras"] == ["head_cam", "right_wrist"]
    # Disclosure only: the published ambiguity bit is never rewritten by the projection.
    assert supported["label_ambiguity"] is True and missing["label_ambiguity"] is True


def test_identity_evidence_reaches_the_budgeted_repair_input():
    payload = _payload("confirmed_single_entity_independent_view")
    for cap in (7600, 5200, 3600):
        text = _diagnostics(payload, cap=cap)
        assert len(text) <= cap
        json.loads(text)
        assert "confirmed_single_entity_independent_view" in text, cap
        assert "independent_corroborating_cameras" in text and "head_cam" in text, cap
        assert _PEER in text, cap
    assert "confirmed_single_entity_independent_view" not in _diagnostics(_payload(None), cap=7600)


def test_stale_cursor_and_other_peer_evidence_is_not_cross_used():
    stale = _project(_payload("confirmed_single_entity_independent_view", cursor=_STALE_CURSOR))
    assert stale["identity_evidence"]["evidence_cursor"] == _STALE_CURSOR
    assert stale["last_verified_cursor"] == _STALE_CURSOR
    other_peer = _project(_payload("confirmed_single_entity_independent_view", peers=("glass coffee carafe_7",)))
    assert other_peer["identity_evidence"]["peer_ids"] == ["glass coffee carafe_7"]
    assert other_peer["identity_evidence"] != _project(_payload("confirmed_single_entity_independent_view"))["identity_evidence"]
    # A stale row's evidence is never merged into a current row: the projection is per receipt.
    current = _project(_payload("confirmed_single_entity_independent_view"))
    assert current["identity_evidence"]["evidence_cursor"] == _CURSOR


def test_identity_agreement_does_not_certify_contact_or_unlock_motion():
    step = _step(_payload("confirmed_single_entity_independent_view"))
    step["outcome"]["decision"] = "unknown"
    step["outcome"]["reason"] = "opposing_handle_contacts_require_reobservation"
    evidence = {
        "evidence_id": "ev-carafe-it0", "task_id": "pour_coffee_midair", "seed": 1, "split_kind": "seen_dev",
        "skill_sha256": "d" * 64, "physical_steps": 12, "task_passed": False, "ast_compliant": True,
        "attribution": {"layer": "policy", "code": "premature_exit_with_budget", "auto_repair_eligible": True},
        "mcp_trace": [step],
        "return_value": {"status": "paused_for_operator", "blocked_entity_id": _ENTITY, "summary": "No certified contact"},
        "schema_key_misses": [], "actuation_refusals": [], "world_contract": {"mcp_tool_contracts": {}},
    }
    ledger = build_failure_hypothesis_ledger(evidence, [{"name": "es_query_affordances", "annotations": {"readOnlyHint": True}}])
    # A confirmed single entity from an independent view does NOT certify contact or unlock motion: the episode stays
    # unresolved and the unobserved contact evidence is still reported.
    assert ledger["probe_decision"].startswith("unresolved"), ledger["probe_decision"]
    assert ledger["missing_observations"], "contact uncertainty must survive an identity agreement"
    assert deepcopy(step["outcome"])["decision"] == "unknown"
