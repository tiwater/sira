"""Regressions for the identity witness that decides between bounded repair and an unresolved halt (`sira-zgu`).

A terminal identity pause is only unresolved when NO entity carries an established, verified, non-ambiguous label
bound to the blocked target at the terminal cursor and unique across the full scene. Every other case keeps bounded
offline repair available, and an unrelated or historical label must never establish the identity.
"""
from __future__ import annotations

import json

from sira.probing import build_failure_hypothesis_ledger
from sira.self_audit import project_spatial_entity_evidence

_CURSOR = {"scene_id": "sira_scene", "epoch": 5, "revision": 7}
_STALE_CURSOR = {"scene_id": "sira_scene", "epoch": 4, "revision": 3}
_READ_ONLY_TOOLS = [{"name": "es_query_affordances", "annotations": {"readOnlyHint": True}}]


def _state(label="glass coffee carafe", *, ambiguity=False, visibility="verified", cursor=_CURSOR, center=(0.1, 0.2, 0.3)):
    state: dict = {"obb": {"center_xyz_m": list(center)}, "visibility": visibility}
    if label is not None:
        state["concept_label"] = label
    if ambiguity is not None:
        state["label_ambiguity"] = ambiguity
    if cursor is not None:
        state["last_verified_cursor"] = dict(cursor)
    return state


def _evidence(states: dict, *, blocked: str = "carafe-1") -> tuple[dict, dict]:
    projected = project_spatial_entity_evidence("es_get_scene_summary", {"entity_id": blocked},
                                                {"entity_states_3d": states, "cursor": dict(_CURSOR)})
    row = {
        "step": 9, "action": "es_get_scene_summary", "read_only": True, "state": "ok",
        "outcome": {"step": 9, "tool": "es_get_scene_summary", "decision": "ok", "reason": None, "cursor": dict(_CURSOR)},
        "telemetry": {}, "result_preview": json.dumps({"decision": "ok"}), "spatial_entities": projected,
    }
    evidence = {
        "evidence_id": "ev-j-it3", "task_id": "pour_coffee_midair", "seed": 0, "split_kind": "seen_dev",
        "skill_sha256": "b" * 64, "physical_steps": 12, "task_passed": False, "ast_compliant": True,
        "attribution": {"layer": "policy", "code": "premature_exit_with_budget", "auto_repair_eligible": True},
        "mcp_trace": [row],
        "return_value": {"status": "paused_for_operator", "blocked_entity_id": blocked, "summary": "No certified contact"},
        "schema_key_misses": [], "actuation_refusals": [],
    }
    return evidence, projected


def _decision(states: dict) -> str:
    evidence, _ = _evidence(states)
    return build_failure_hypothesis_ledger(evidence, _READ_ONLY_TOOLS)["probe_decision"]


def test_established_unique_witness_keeps_bounded_repair():
    evidence, projected = _evidence({"carafe-1": _state(), "cup-1": _state("ceramic cup", center=(0.4, 0.1, 0.05))})
    assert projected["carafe-1"]["exact_label_match_count"] == 1
    assert projected["carafe-1"]["concept_label"] == "glass coffee carafe"
    ledger = build_failure_hypothesis_ledger(evidence, _READ_ONLY_TOOLS)
    assert ledger["probe_decision"] != "unresolved_identity_ambiguity"


def test_identity_controls_stay_unresolved():
    filler = {f"filler-{i}": _state(f"filler label {i}", center=(0.2 + 0.05 * i, 0.3, 0.1)) for i in range(4)}
    controls = {
        "label_absent": {"carafe-1": _state(None), "cup-1": _state("ceramic cup")},
        "label_null": {"carafe-1": _state(None, ambiguity=None), "cup-1": _state("ceramic cup")},
        "stale_cursor": {"carafe-1": _state(cursor=_STALE_CURSOR), "cup-1": _state("ceramic cup")},
        "unverified": {"carafe-1": _state(visibility="unverified"), "cup-1": _state("ceramic cup")},
        "ambiguous": {"carafe-1": _state(ambiguity=True), "cup-1": _state("ceramic cup")},
        "unrelated_label_only": {"carafe-1": _state(None, ambiguity=True), "cup-1": _state("ceramic cup")},
        "second_exact_match_outside_projection": {"carafe-1": _state(), **filler,
                                                  "carafe-2": _state(center=(0.5, 0.5, 0.4))},
    }
    for name, states in controls.items():
        assert _decision(states) == "unresolved_identity_ambiguity", name


def test_multiplicity_is_counted_over_the_full_scene_before_truncation():
    filler = {f"filler-{i}": _state(f"filler label {i}", center=(0.2 + 0.05 * i, 0.3, 0.1)) for i in range(4)}
    _, projected = _evidence({"carafe-1": _state(), **filler, "carafe-2": _state(center=(0.5, 0.5, 0.4))})
    assert len(projected) == 4 and "carafe-2" not in projected  # the duplicate row falls outside the bounded projection
    assert projected["carafe-1"]["exact_label_match_count"] == 2
    assert projected["carafe-1"]["exact_label_match_ids"] == ["carafe-1", "carafe-2"]
