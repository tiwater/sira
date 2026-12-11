"""Independent-scorer feedback must never disclose simulator state to a model-visible channel (`sira-kwzo`).

The product LLM may see the authorized outcome and sensor-derived evidence, never simulator ground truth. An
independent scorer publishes object poses in its own metrics AND exact simulator state in its free text, so every
model-visible channel projects the scorer receipt through an explicit allowlist of controlled outcome fields:
`passed`, `status`, the evidence tier, the verifier revision and score scalars. Object poses, unknown or renamed
private fields and the scorer's own wording never reach a prompt, an attribution summary, the challenge ledger or
the knowledge base. The raw receipt stays untouched in the evidence record for the proctor.
"""
from __future__ import annotations

import json
from copy import deepcopy
from types import SimpleNamespace

from sira.attribution import classify_mcp_execution
from sira.evolution_engine import EvolutionEngine
from sira.execution_evidence import ExecutionEvidence
from sira.probing import build_failure_hypothesis_ledger
from sira.self_audit import format_repair_failure_diagnostics, project_verifier_feedback_for_model, scrub_model_visible_text

_TOOLS = [{"name": "es_query_affordances", "annotations": {"readOnlyHint": True}},
          {"name": "move_arms", "annotations": {}}]
_VERIFIER = {
    "verifier_revision": "rm75-cafe-v2", "passed": False, "status": "unsatisfied", "evidence_source": "simulator",
    "metrics": {"task_id": "pour_coffee_midair", "native_score_100": 0.1,
                "carafe_xyz_m": [0.568, 0.24, 0.8898], "paper_cup_xyz_m": [0.5246, -0.145, 0.9434],
                "pour_duration_s": 0.0, "renamed_private_pose": [1.0, 2.0, 3.0]},
    "detail": "pour_duration=0.00s (max_tilt=0.0deg, min_spout_xy=9.990m, cup_upright=True)",
}
_CONTRACT = SimpleNamespace(
    execution_authority="rm75", embodiment_id="rm75", mcp_tools_sha256="c" * 64, evidence_source="simulator",
    urdf_sha256="d" * 64, frame_id="world", mcp_tool_contracts={t["name"]: t for t in _TOOLS},
    task_ids=("pour_coffee_midair",), arms=("left_arm",),
)


def _evidence(*, verifier_result: dict) -> ExecutionEvidence:
    rows = [
        {"step": 1, "action": "es_query_affordances", "read_only": True, "state": "ok", "arguments": {"entity_id": "cup"},
         "outcome": {"step": 1, "tool": "es_query_affordances", "decision": "unknown", "reason": "contact_region_unresolved", "cursor": None},
         "telemetry": {}, "result_preview": "{}"},
        {"step": 2, "action": "get_robot_state", "read_only": True, "state": "ok", "arguments": {},
         "outcome": {"step": 2, "tool": "get_robot_state", "decision": "ok", "reason": None, "cursor": None},
         "telemetry": {}, "result_preview": "{}"},
    ]
    return ExecutionEvidence(
        evidence_id="ev-p-it0", task_id="pour_coffee_midair", seed=0, split_kind="seen_dev",
        skill_sha256="a" * 64, world_contract={"mcp_tool_contracts": {t["name"]: t for t in _TOOLS}},
        attribution={"layer": "policy", "code": "premature_exit_with_budget", "auto_repair_eligible": True},
        verifier_result=verifier_result, mcp_trace=tuple(rows), physical_steps=0, task_passed=False,
        return_value={"status": "paused_for_operator", "summary": "unresolved"},
    )


def _prompt(evidence: ExecutionEvidence) -> str:
    engine = object.__new__(EvolutionEngine)
    engine.world = SimpleNamespace(policy_tools=lambda: _TOOLS)
    engine.knowledge = SimpleNamespace(render_prompt_knowledge_block=lambda **kwargs: "")
    engine.objective = SimpleNamespace(slos=SimpleNamespace(max_diagnostics_chars=7600))
    return engine._build_policy_prompt(
        contract=_CONTRACT, task_instruction="pour the coffee",
        obs={"get_robot_state": {"instruction": "pour the coffee"}}, findings=[], empirical_traces=evidence.mcp_trace,
        baseline_source="def run_policy(mcp, params):\n    return {}", baseline_evidence=evidence, regression_notes=[],
        dev_init_group={"task_id": evidence.task_id, "seed": evidence.seed},
        hypothesis_ledger=build_failure_hypothesis_ledger(evidence, _TOOLS))


def test_projection_keeps_the_controlled_outcome_and_drops_everything_private():
    projected = project_verifier_feedback_for_model(_VERIFIER)
    assert projected == {"verifier_revision": "rm75-cafe-v2", "passed": False, "status": "unsatisfied",
                         "evidence_source": "simulator", "metrics": {"native_score_100": 0.1}}
    assert project_verifier_feedback_for_model({"unknown_future_field": [1, 2, 3], "detail": "x"}) == {}


def test_free_text_scrubber_redacts_vectors_and_pose_values():
    scrubbed = scrub_model_visible_text("carafe at [0.568, 0.24, 0.8898], xpos=0.5246, pour_duration=0.00s")
    assert "[redacted-vector]" in scrubbed and "<redacted-pose>" in scrubbed
    assert "0.568" not in scrubbed and "0.5246" not in scrubbed and "pour_duration=0.00s" in scrubbed


def test_engine_prompt_is_invariant_to_private_scorer_values():
    native = _evidence(verifier_result=_VERIFIER)
    other = deepcopy(_VERIFIER)
    other["metrics"]["carafe_xyz_m"] = [0.7135, 0.2468, 0.9082]
    other["metrics"]["paper_cup_xyz_m"] = [0.1111, 0.2222, 0.3333]
    other["metrics"]["brand_new_private_field"] = {"body_xpos": [9.0, 9.0, 9.0]}
    other["detail"] = "pour_duration=0.00s (max_tilt=13.7deg, min_spout_xy=9.990m, cup_upright=True)"
    changed = _evidence(verifier_result=other)

    first, second = _prompt(native), _prompt(changed)
    assert first == second
    for leaked in ("carafe_xyz_m", "paper_cup_xyz_m", "0.568", "0.7135", "0.9082", "brand_new_private_field",
                   "body_xpos", "max_tilt=13.7deg", "max_tilt=0.0deg"):
        assert leaked not in first, leaked
    # The authorized outcome and the sensor-derived evidence are still there.
    assert "premature_exit_with_budget" in first and "contact_region_unresolved" in first
    # The raw proctor receipt stays distinguishable: the projection never mutates the evidence.
    assert native.verifier_result["metrics"]["carafe_xyz_m"] == [0.568, 0.24, 0.8898]


def test_attribution_never_carries_scorer_free_text():
    def classify(detail: str) -> dict:
        return classify_mcp_execution(ast_check={"compliant": True}, proxy=None, runtime_error=None,
                                     verify_result={"passed": False, "metrics": {"native_score_100": 0.1}, "detail": detail})
    first, second = classify("private_fixture_A"), classify("private_fixture_B")
    assert first["code"] == second["code"]
    assert "private_fixture" not in json.dumps(first) and "private_fixture" not in json.dumps(second)
    assert classify("max_tilt=13.7deg")["summary"] != ""


def test_formatter_projects_any_payload_it_is_handed():
    text = format_repair_failure_diagnostics(
        {"attribution": {"layer": "policy", "code": "premature_exit_with_budget"}, "verifier_result": _VERIFIER},
        max_chars=7600)
    assert "carafe_xyz_m" not in text and "0.8898" not in text and "max_tilt" not in text
    assert json.loads(text)["verifier_result"]["passed"] is False
