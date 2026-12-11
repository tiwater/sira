"""Regressions for the two repair-feedback losses (`sira-je9o`, `sira-wtem`).

- `sira-je9o`: a directly diagnosed local program fault is RESERVED in the repair diagnostics and never clipped,
  and no reserved block is emitted when there is no fault.
- `sira-wtem`: a field corrected by the AST preflight is learned there and reaches the next repair prompt, even
  when the retained parent has zero runtime schema misses.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

from sira.evolution_engine import EvolutionEngine
from sira.execution_evidence import ExecutionEvidence
from sira.self_audit import build_causal_episode_digest, format_repair_failure_diagnostics, render_validated_contract_notes

_FAULT_ERROR = "'<=' not supported between instances of 'dict' and 'int' at policy line 255"


def _diagnostics_payload(*, with_fault: bool = True) -> dict:
    trace = [
        {"step": i, "action": "es_observe_local_roi", "read_only": True, "state": "ok",
         "outcome": {"step": i, "tool": "es_observe_local_roi", "decision": "unknown", "reason": "out_of_camera_fov", "cursor": None},
         "telemetry": {}, "result_preview": json.dumps({"decision": "unknown", "reason": "out_of_camera_fov"})}
        for i in range(1, 9)
    ]
    ledger = {"evidence_id": "ev-h-it0", "probe_decision": "skip_direct_diagnosis_sufficient", "hypotheses": [],
              "excluded_candidates": [], "missing_observations": []}
    if with_fault:
        ledger["local_program_fault"] = {"attribution_code": "runtime_exception", "error": _FAULT_ERROR,
                                         "repair_target": "policy_source"}
    return {
        "causal_digest": build_causal_episode_digest(trace, return_value={"status": "error"}, verify_result={"passed": False}),
        "attribution": {"layer": "policy", "code": "runtime_exception", "auto_repair_eligible": True},
        "hypothesis_ledger": ledger,
    }


def test_sira_je9o_local_program_fault_is_reserved_at_every_budget():
    payload = _diagnostics_payload()
    for cap in (7600, 5200, 3600, 1800):
        text = format_repair_failure_diagnostics(payload, max_chars=cap)
        assert len(text) <= cap
        parsed = json.loads(text)  # the evolution loop parses this block
        assert "'<=' not supported between instances of 'dict' and 'int'" in text, cap
        assert "policy line 255" in text, cap
        assert parsed["local_program_fault"]["repair_target"] == "policy_source"


def test_sira_je9o_no_fault_means_no_reserved_block():
    text = format_repair_failure_diagnostics(_diagnostics_payload(with_fault=False), max_chars=3600)
    json.loads(text)
    assert "local_program_fault" not in text


def test_sira_wtem_preflight_violations_become_validated_contract_evidence():
    violation = "unknown keyword 'frame_from_camera_4x4' for es_observe_local_roi"
    engine = object.__new__(EvolutionEngine)
    engine.runtime = SimpleNamespace(preflight=lambda source, entry_fn: {"compliant": False, "violations": [violation]})
    engine.world = SimpleNamespace(policy_tools=lambda: [])
    engine._invoke_llm = lambda **kwargs: "def run_policy(mcp, params):\n    return {}"

    engine._ensure_ast_valid("def run_policy(mcp, params):\n    return {}", entry_fn="run_policy",
                             origin="llm_repair", iter_index=3)
    notes = engine._validated_contract_notes
    assert list(notes.values()) == [{"kind": "ast_preflight", "violation": violation}]
    # The evidence reaches the next repair prompt as its own section, outside the diagnostics JSON.
    assert violation in render_validated_contract_notes(notes)

    compliant = object.__new__(EvolutionEngine)
    compliant.runtime = SimpleNamespace(preflight=lambda source, entry_fn: {"compliant": True})
    compliant.world = SimpleNamespace(policy_tools=lambda: [])
    compliant._invoke_llm = lambda **kwargs: "unused"
    source = "def run_policy(mcp, params):\n    return {}"
    assert compliant._ensure_ast_valid(source, entry_fn="run_policy", origin="llm_repair", iter_index=0) is source
    assert getattr(compliant, "_validated_contract_notes", {}) == {}


def test_sira_wtem_runtime_schema_miss_notes_still_render():
    notes = {"m1": {"tool": "es_observe_local_roi", "missing_key": "frame_from_camera_4x4",
                    "valid_keys": ["camera_id", "roi"]}}
    assert render_validated_contract_notes(notes) == "es_observe_local_roi: `frame_from_camera_4x4` is undeclared (valid: camera_id, roi)"
    assert render_validated_contract_notes({}) == ""


def _reverted_child_evidence(*, with_refusal: bool) -> tuple[ExecutionEvidence, ExecutionEvidence]:
    """Parent and child whose first divergence is early while the child's refusal is the LAST step (sira-9qgz)."""
    parent_rows = [
        {"step": i, "action": "es_observe_local_roi", "read_only": True, "state": "ok", "arguments": {"entity_id": "cup"},
         "outcome": {"step": i, "tool": "es_observe_local_roi", "decision": "ok", "reason": None, "cursor": None},
         "telemetry": {}, "result_preview": "{}"}
        for i in (1, 2, 3)
    ]
    child_rows = [
        {"step": i, "action": "es_observe_local_roi", "read_only": True, "state": "ok", "arguments": {"entity_id": "cup"},
         "outcome": {"step": i, "tool": "es_observe_local_roi", "decision": "unknown" if i == 2 else "ok",
                     "reason": "out_of_camera_fov" if i == 2 else None, "cursor": None},
         "telemetry": {}, "result_preview": "{}"}
        for i in (1, 2, 3)
    ]
    if with_refusal:
        child_rows.append({
            "step": 36, "action": "move_arms", "read_only": False, "state": "LIMIT_REFUSAL: non_static_tare_rejected",
            "arguments": {"waypoints_by_arm": {"left_arm": [[[1, 0, 0, 0.4], [0, 1, 0, 0.1], [0, 0, 1, 0.9], [0, 0, 0, 1]]]}},
            "outcome": {"step": 36, "tool": "move_arms", "decision": "limit_refusal", "reason": "non_static_tare_rejected", "cursor": None},
            "telemetry": {"rem": 79, "phys_steps": 0},
            "result_preview": json.dumps({"ok": False, "status": "limit_refusal", "violated_limit": "non_static_tare_rejected",
                                          "physical_steps": 0, "requires_reconciliation": False,
                                          "telemetry": {"arm": "left_arm", "joint_speed_norm": 0.09333,
                                                        "remedy": "arm_not_at_rest_settle_before_contact_guarded_motion"}}),
        })
    common = {"task_id": "pour_coffee_midair", "seed": 0, "split_kind": "seen_dev"}
    parent = ExecutionEvidence(evidence_id="ev-p-it0", skill_sha256="a" * 64, mcp_trace=tuple(parent_rows),
                               attribution={"layer": "policy", "code": "premature_exit_with_budget"}, **common)
    child = ExecutionEvidence(evidence_id="ev-c-it2", skill_sha256="b" * 64, mcp_trace=tuple(child_rows),
                              attribution={"layer": "control", "code": "backend_limit_refusal"}, **common)
    return parent, child


def test_sira_9qgz_reverted_witness_carries_the_final_refusal_telemetry():
    from sira.probing import build_reverted_attempt_witness

    parent, child = _reverted_child_evidence(with_refusal=True)
    witness = build_reverted_attempt_witness("def run_policy(mcp, params):\n    return {}", parent,
                                             "def run_policy(mcp, params):\n    mcp.hold()\n    return {}", child,
                                             iter_index=2, why="regressed")
    parsed = json.loads(witness)
    refusal = parsed["child_final_refusal"]
    assert refusal["step"] == 36 and refusal["tool"] == "move_arms"
    assert refusal["violated_limit"] == "non_static_tare_rejected"
    assert "joint_speed_norm" in witness and "arm_not_at_rest_settle_before_contact_guarded_motion" in witness
    # The selected baseline and the candidate keep their own identity and receipt reference.
    assert parsed["parent"]["receipt_ref"] == "sira-evidence-ev-p-it0.json"
    assert parsed["child"]["receipt_ref"] == "sira-evidence-ev-c-it2.json"
    # A candidate without such a receipt stays absent: nothing is invented.
    _, child_without = _reverted_child_evidence(with_refusal=False)
    without = json.loads(build_reverted_attempt_witness("def run_policy(mcp, params):\n    return {}", parent,
                                                        "def run_policy(mcp, params):\n    mcp.hold()\n    return {}",
                                                        child_without, iter_index=2, why="regressed"))
    assert "child_final_refusal" not in without
