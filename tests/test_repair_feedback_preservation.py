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
