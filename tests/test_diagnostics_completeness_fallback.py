"""The repair diagnostics must keep the completeness-critical fields even when no budget profile fits (`sira-beq3`).

A real candidate with a terminal snapshot exceeded every profile at the default 7600-character budget. The old
fallback emitted a compact preview with a root `__more_keys__` and no hypothesis ledger, so the completeness gate
refused to issue the first repair at all (`stopped_evidence_incomplete`). The last resort now drops the optional
bulk and keeps attribution, the causal digest with its decision outcomes and the hypothesis ledger.
"""
from __future__ import annotations

import json

from sira.self_audit import build_causal_episode_digest, format_repair_failure_diagnostics


def _oversized_payload() -> dict:
    rows = [
        {"step": i, "action": "es_query_affordances", "read_only": True, "state": "ok",
         "arguments": {"entity_id": "glass coffee carafe"},
         "outcome": {"step": i, "tool": "es_query_affordances", "decision": "unknown",
                     "reason": "opposing_handle_contacts_require_reobservation", "cursor": None},
         "telemetry": {}, "result_preview": "{}"}
        for i in range(1, 6)
    ]
    return {
        "attribution": {"layer": "perception", "code": "decision_unknown", "auto_repair_eligible": True},
        "causal_digest": build_causal_episode_digest(rows, return_value={"status": "paused_for_operator"},
                                                    verify_result={"passed": False}),
        "hypothesis_ledger": {
            "evidence_id": "ev-t-it0", "probe_decision": "eligible_for_discriminative_probe",
            "first_failed_stage": "feasibility_and_clearance_check",
            "excluded_candidates": [{"tool": "es_query_affordances", "decision": "blocked", "reason": "x",
                                     "count": 1, "first_step": 3}],
            "missing_observations": [{"tool": "es_query_affordances", "decision": "unknown",
                                      "reason": "opposing_handle_contacts_require_reobservation", "count": 5,
                                      "first_step": 1}],
            "hypotheses": [{"hypothesis_id": "h1_visibility_or_viewpoint_gap",
                            "decision_if_supported": "repair_in_fov_corridor_or_reobserve"}],
        },
        # The terminal snapshot that pushed every profile past the budget on the real candidate.
        "repair_target_provenance": {"repair_episode_terminal": {"observation": {"get_robot_state": {"blob": "z" * 240000}}}},
        "physical_steps": 18, "non_readonly_calls": 4, "runtime_error": None,
    }


def test_oversized_payload_keeps_the_completeness_critical_fields():
    payload = _oversized_payload()
    for cap in (7600, 3600, 1800):
        text = format_repair_failure_diagnostics(payload, max_chars=cap)
        assert len(text) <= cap
        parsed = json.loads(text)
        # The gate: attribution + causal digest, no root placeholder, real decision outcomes.
        assert "__more_keys__" not in parsed, cap
        assert isinstance(parsed.get("attribution"), dict) and isinstance(parsed.get("causal_digest"), dict), cap
        outcomes = parsed["causal_digest"].get("decision_outcomes") or []
        assert outcomes, cap
        assert not any(isinstance(x, str) and x.startswith("<dict ") for x in outcomes), cap
        # The ledger is part of the required feedback, and the bulk that caused the overflow never survives verbatim.
        assert parsed["hypothesis_ledger"]["probe_decision"] == "eligible_for_discriminative_probe", cap
        assert "z" * 1000 not in text, cap


def test_normal_payload_still_uses_the_full_profiles():
    payload = _oversized_payload()
    payload.pop("repair_target_provenance")
    text = format_repair_failure_diagnostics(payload, max_chars=7600)
    parsed = json.loads(text)
    assert "__more_keys__" not in parsed
    assert parsed["causal_digest"]["decision_outcomes"]
    assert parsed["hypothesis_ledger"]["probe_decision"] == "eligible_for_discriminative_probe"
