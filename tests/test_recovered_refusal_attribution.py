"""A recovered refusal is history, not the terminal cause (`sira-96w6`).

When a confirmed zero-dispatch refusal is followed by completion of the equivalent command and an independent later
terminal fault, the episode is classified from its terminal state and the refusal is kept as recorded history. An
outstanding refusal, an unconfirmed or partial command, a changed objective or action, a P0 veto and an unrelated
later success are never silently treated as recovered.
"""
from __future__ import annotations

import json
from pathlib import Path

from sira.attribution import classify_mcp_execution
from sira.execution_evidence import ExecutionEvidence
from sira.probing import build_reverted_attempt_witness
from sira.sandbox import GovernedMcpProxy
from sira.self_audit import recovered_refusal_rows

_TOOLS = [{"name": "es_query_affordances", "annotations": {"readOnlyHint": True}},
          {"name": "move_arms", "annotations": {}}]
_ARGS = {"waypoints_by_arm": {"left_arm": [[[1, 0, 0, 0.4], [0, 1, 0, 0.1], [0, 0, 1, 0.9], [0, 0, 0, 1]]]},
         "guard_mode": "gentle_contact", "max_speed_scale": 0.3}


def _refusal_row(step: int, *, command_id: str = "cmd-1", requires_reconciliation: bool = False,
                 physical_steps: int = 0) -> dict:
    return {
        "step": step, "action": "move_arms", "read_only": False, "state": "LIMIT_REFUSAL: non_static_tare_rejected",
        "arguments": {**_ARGS, "command_id": command_id},
        "outcome": {"step": step, "tool": "move_arms", "decision": "limit_refusal", "reason": "non_static_tare_rejected", "cursor": None},
        "telemetry": {"rem": 79, "phys_steps": physical_steps},
        "result_preview": json.dumps({"ok": False, "status": "limit_refusal", "violated_limit": "non_static_tare_rejected",
                                      "physical_steps": physical_steps, "requires_reconciliation": requires_reconciliation,
                                      "telemetry": {"arm": "left_arm", "joint_speed_norm": 0.08559,
                                                    "remedy": "arm_not_at_rest_settle_before_contact_guarded_motion"}}),
    }


def _success_row(step: int, *, command_id: str = "cmd-2", action: str = "move_arms", args: dict | None = None,
                 physical_steps: int = 12) -> dict:
    return {
        "step": step, "action": action, "read_only": False, "state": "done",
        "arguments": {**(args if args is not None else _ARGS), "command_id": command_id},
        "outcome": {"step": step, "tool": action, "decision": "done", "reason": None, "cursor": None},
        "telemetry": {"rem": 60, "phys_steps": physical_steps},
        "result_preview": json.dumps({"ok": True, "status": "done", "physical_steps": physical_steps}),
    }


def _terminal_query_row(step: int = 37) -> dict:
    return {
        "step": step, "action": "es_query_affordances", "read_only": True, "state": "ok",
        "arguments": {"entity_id": "glass coffee carafe", "contact_mode": "antipodal"},
        "outcome": {"step": step, "tool": "es_query_affordances", "decision": "unknown",
                    "reason": "opposing_handle_contacts_require_reobservation", "cursor": None},
        "telemetry": {}, "result_preview": "{}",
    }


def _trace(*, later: dict | None) -> list[dict]:
    rows = [_refusal_row(27), _terminal_query_row(37)]
    if later is not None:
        rows.insert(1, later)
    return rows


def _classify(tmp_path: Path, rows: list[dict]) -> dict:
    proxy = GovernedMcpProxy(None, _TOOLS, journal_path=tmp_path / "j.sqlite", run_tag="recovered-refusal-fixture")
    proxy.trace = list(rows)
    proxy.limit_refusals = [{"step": 27, "tool": "move_arms", "arguments": _ARGS, "read_only": False,
                             "violated_limit": "non_static_tare_rejected"}]
    proxy.perception_blocks = [{"step": 37, "code": "decision_unknown",
                                "detail": "opposing_handle_contacts_require_reobservation"}]
    return classify_mcp_execution(ast_check={"compliant": True}, proxy=proxy, runtime_error=None,
                                  verify_result={"passed": False, "metrics": {}},
                                  policy_return={"status": "paused_for_operator"})


def test_recovered_refusal_is_history_not_the_terminal_cause(tmp_path: Path):
    rows = _trace(later=_success_row(31))
    assert recovered_refusal_rows(rows) == [{"step": 27, "tool": "move_arms",
                                             "violated_limit": "non_static_tare_rejected", "recovered_by_step": 31}]
    result = _classify(tmp_path, rows)
    assert (result["layer"], result["code"]) == ("perception", "decision_unknown")
    assert result["recovered_refusals"][0]["recovered_by_step"] == 31
    # The refusal itself stays in the immutable trace.
    assert any(r["state"].startswith("LIMIT_REFUSAL") for r in rows)


def test_unrecovered_and_partial_controls_stay_refusal_attributed(tmp_path: Path):
    controls = {
        "outstanding": _trace(later=None),
        "partial_success_zero_steps": _trace(later=_success_row(31, physical_steps=0)),
        "changed_arguments": _trace(later=_success_row(31, args={**_ARGS, "max_speed_scale": 0.5})),
        "unrelated_action": _trace(later=_success_row(31, action="set_gripper", args={"open_ratio": 1.0})),
    }
    for name, rows in controls.items():
        assert recovered_refusal_rows(rows) == [], name
        result = _classify(tmp_path, rows)
        assert (result["layer"], result["code"]) == ("control", "backend_limit_refusal"), name
        assert "recovered_refusals" not in result, name


def test_unconfirmed_refusal_is_never_recovered(tmp_path: Path):
    rows = [_refusal_row(27, requires_reconciliation=True), _success_row(31), _terminal_query_row(37)]
    assert recovered_refusal_rows(rows) == []
    assert _classify(tmp_path, rows)["code"] == "backend_limit_refusal"


def test_reverted_witness_marks_the_recovered_refusal_as_history():
    rows = _trace(later=_success_row(31))
    common = {"task_id": "pour_coffee_midair", "seed": 0, "split_kind": "seen_dev"}
    parent = ExecutionEvidence(evidence_id="ev-p", skill_sha256="a" * 64, mcp_trace=(), **common)
    child = ExecutionEvidence(evidence_id="ev-c", skill_sha256="b" * 64, mcp_trace=tuple(rows),
                              attribution={"layer": "perception", "code": "decision_unknown"}, **common)
    witness = json.loads(build_reverted_attempt_witness("def run_policy(mcp, params):\n    return {}", parent,
                                                        "def run_policy(mcp, params):\n    mcp.hold()\n    return {}", child,
                                                        iter_index=1, why="regressed"))
    assert "child_final_refusal" not in witness
    assert witness["child_recovered_refusals"] == [{"step": 27, "tool": "move_arms",
                                                    "violated_limit": "non_static_tare_rejected", "recovered_by_step": 31}]
