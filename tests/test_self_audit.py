"""Tests for SIRA execution profiler, dual-gate Pareto evaluator, and self-audit ledger."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from sira.self_audit import AuditLedger, evaluate_pareto_gate, percentile, profile_mcp_trace


def test_profile_mcp_trace_detects_bottleneck_and_redundant_calls() -> None:
    trace = [
        {"action": "get_robot_state", "arguments": {}, "latency_ms": 2.0, "read_only": True, "non_idempotent": False},
        {"action": "get_robot_state", "arguments": {}, "latency_ms": 2.5, "read_only": True, "non_idempotent": False},
        {"action": "move_ee", "arguments": {"x": 0.3, "y": 0.0, "z": 1.15}, "latency_ms": 40.0, "read_only": False, "non_idempotent": False},
        {"action": "move_ee", "arguments": {"x": 0.3, "y": 0.0, "z": 1.06}, "latency_ms": 45.0, "read_only": False, "non_idempotent": False},
        {"action": "move_ee", "arguments": {"x": 0.38, "y": -0.17, "z": 1.12}, "latency_ms": 50.0, "read_only": False, "non_idempotent": False},
        {"action": "activate_workstation", "arguments": {"command_id": "c1"}, "latency_ms": 10.0, "read_only": False, "non_idempotent": True},
    ]
    prof = profile_mcp_trace(trace)
    assert prof["total_calls"] == 6
    assert prof["non_idempotent_calls"] == 1
    assert prof["bottleneck_tool"] == "move_ee"
    assert len(prof["redundant_consecutive_calls"]) == 1
    assert any("consecutive identical" in h for h in prof["optimization_hints"])
    assert any("Primary latency bottleneck" in h for h in prof["optimization_hints"])
    assert percentile([10.0, 20.0, 30.0, 40.0], 50.0) == 25.0


def test_pareto_gate_enforces_hard_veto_and_accuracy_speed_frontier() -> None:
    base = {
        "hard_checks": {"check_arch": True, "pytest": True},
        "accuracy": 0.90,
        "p95_ms": 100.0,
        "duplicate_non_idempotent": 0,
        "unreconciled_unknown": 0,
    }

    # 1. Hard veto rejects even if accuracy & speed improved
    d_veto = evaluate_pareto_gate(
        base,
        {**base, "accuracy": 1.0, "p95_ms": 50.0, "hard_checks": {"check_arch": False, "pytest": True}},
    )
    assert d_veto.accepted is False
    assert d_veto.reason_code == "hard_veto"
    assert "check_arch" in d_veto.hard_veto_failures

    d_dup = evaluate_pareto_gate(base, {**base, "duplicate_non_idempotent": 1})
    assert d_dup.accepted is False
    assert d_dup.reason_code == "hard_veto"

    # 2. Accuracy regression rejected even if much faster
    d_acc_reg = evaluate_pareto_gate(base, {**base, "accuracy": 0.85, "p95_ms": 40.0})
    assert d_acc_reg.accepted is False
    assert d_acc_reg.reason_code == "accuracy_regression"

    # 3. Severe p95 latency regression rejected even if accuracy improved
    d_lat_reg = evaluate_pareto_gate(base, {**base, "accuracy": 0.95, "p95_ms": 150.0}, max_p95_regression_pct=15.0)
    assert d_lat_reg.accepted is False
    assert d_lat_reg.reason_code == "latency_regression"

    # 4. Accuracy gain within latency budget -> ACCEPTED
    d_acc_gain = evaluate_pareto_gate(base, {**base, "accuracy": 0.95, "p95_ms": 105.0})
    assert d_acc_gain.accepted is True
    assert d_acc_gain.reason_code == "accuracy_gain"

    # 5. Equal accuracy with >= 5% speedup -> ACCEPTED (speedup_pareto)
    d_speed = evaluate_pareto_gate(base, {**base, "accuracy": 0.90, "p95_ms": 88.0}, min_speedup_pct=5.0)
    assert d_speed.accepted is True
    assert d_speed.reason_code == "speedup_pareto"
    assert d_speed.p95_speedup_pct == 12.0

    # 6. Initial baseline -> ACCEPTED
    d_init = evaluate_pareto_gate(None, base)
    assert d_init.accepted is True
    assert d_init.reason_code == "initial_baseline"


def test_audit_ledger_tracks_latest_accepted_baseline(tmp_path: Path) -> None:
    ledger = AuditLedger(tmp_path / "ledger.jsonl")
    assert ledger.latest_accepted_baseline(suite="s1") is None

    ledger.append({"suite": "s1", "accuracy": 0.90, "p95_ms": 100.0, "decision": {"accepted": True, "reason_code": "initial_baseline"}})
    ledger.append({"suite": "s1", "accuracy": 0.80, "p95_ms": 90.0, "decision": {"accepted": False, "reason_code": "accuracy_regression"}})
    b1 = ledger.latest_accepted_baseline(suite="s1")
    assert b1 is not None and b1["accuracy"] == 0.90

    ledger.append({"suite": "s1", "accuracy": 0.90, "p95_ms": 80.0, "decision": {"accepted": True, "reason_code": "speedup_pareto"}})
    b2 = ledger.latest_accepted_baseline(suite="s1")
    assert b2 is not None and b2["p95_ms"] == 80.0


def test_agent_engine_zero_llm_skill_replay_and_multiseed_gate(tmp_path: Path) -> None:
    import sys
    from sira.agent_engine import SiraAgentEngine
    from sira.mcp_protocol import MCPClient

    script = Path("examples/custom_mcp_robot/unknown_arm_mcp.py").resolve()
    client = MCPClient(transport="stdio", command=[sys.executable, str(script)], timeout_s=10.0)
    try:
        good_policy = (
            "def run_policy(mcp, params):\n"
            "    mcp.read_gantry_pose()\n"
            "    mcp.move_gantry_xy(x_mm=120.0, y_mm=80.0)\n"
            "    mcp.fire_dispense_valve(command_id='g-cmd-1')\n"
            "    return {'status': 'completed'}\n"
        )
        llm_calls = {"n": 0}

        def _mock_llm(prompt: str) -> dict:
            llm_calls["n"] += 1
            return {"source": good_policy, "model": "mock", "wall_s": 0.01}

        engine = SiraAgentEngine(tmp_path, lambda: (client, "stdio:gantry"), llm_fn=_mock_llm)
        engine._synthesize_sync(force_fresh=True)
        it = engine._execute_sync(task_id="dispense_task")
        assert it["execution"]["task_passed"] is True
        assert it["execution"]["profile"]["total_calls"] == 3
        assert llm_calls["n"] == 1

        with pytest.raises(ValueError, match="Active revision changed"):
            engine.verify_multiseed_sync(expected_source_sha256="stale")
        gate = engine.verify_multiseed_sync(seeds=[0, 1, 2], task_id="dispense_task")
        state = engine.get_state()
        revision = state["iterations"][state["active_iter_index"]]
        assert revision["seed_verification"] == state["step_value_summary"]["last_multiseed"] == gate
        assert (gate["iter_index"], gate["source_sha256"]) == (revision["iter_index"], revision["source_sha256"])

        # Verify zero-LLM skill replay directly from promoted skill library
        skills = engine.get_state()["available_skills"]
        assert len(skills) == 1
        replay = engine.run_skill_sync(skill_py_path=skills[0]["skill_py_path"], task_id="dispense_task")
        assert replay["llm_calls"] == 0
        assert replay["task_passed"] is True
        assert llm_calls["n"] == 1  # Strictly zero additional LLM calls!
        assert engine.get_state()["step_value_summary"]["last_skill_replay"]["llm_calls"] == 0

        meta_path = (engine.kb.repo_dir / skills[0]["skill_py_path"]).with_name("meta.json")
        metadata = json.loads(meta_path.read_text())
        metadata["mcp_tools_sha256"] = "changed-contract"
        meta_path.write_text(json.dumps(metadata))
        with pytest.raises(RuntimeError, match="stale_contract"):
            engine.run_skill_sync(skill_py_path=skills[0]["skill_py_path"], task_id="dispense_task")
        engine.set_backend_changed("new host")
        assert engine.get_state()["step_value_summary"]["last_skill_replay"] is None
    finally:
        client.close()


def test_summarize_physical_execution_events_surfaces_slip_drift_and_overlap() -> None:
    from sira.self_audit import summarize_physical_execution_events

    trace = [
        {
            "step": 1,
            "action": "detect_objects",
            "arguments": {"queries": ["receptacle"]},
            "state": "ok",
            "read_only": True,
            "telemetry": {
                "arms": {"left": {"xy": [-0.30, -0.20], "z": 0.88, "w": 0.08, "g": 1.0}, "right": {"xy": [0.30, -0.20], "z": 0.88, "w": 0.023, "g": 0.0}},
                "objects": [{"q": "receptacle", "s": 0.62, "xy": [0.08, -0.04], "ext": [0.18, 0.14]}],
            },
        },
        {
            "step": 2,
            "action": "detect_objects",
            "arguments": {"queries": ["item"]},
            "state": "ok",
            "read_only": True,
            "telemetry": {
                "objects": [{"q": "item", "s": 0.25, "xy": [0.075, -0.042], "ext": [0.18, 0.14]}],
            },
        },
        {
            "step": 3,
            "action": "move_eef",
            "arguments": {"arm": "right", "x": -0.08, "y": -0.15},
            "state": "committed",
            "read_only": False,
            "telemetry": {
                "arms": {"left": {"xy": [-0.30, -0.20], "z": 0.88, "w": 0.08, "g": 1.0}, "right": {"xy": [-0.08, -0.15], "z": 0.77, "w": 0.0002, "g": 0.0}},
            },
        },
        {
            "step": 4,
            "action": "detect_objects",
            "arguments": {"queries": ["receptacle"]},
            "state": "ok",
            "read_only": True,
            "telemetry": {
                "objects": [{"q": "receptacle", "s": 0.59, "xy": [-0.05, -0.04], "ext": [0.18, 0.14]}],
            },
        },
    ]
    events = summarize_physical_execution_events(trace)
    joined = "\n".join(events)
    assert "overlaps query" in joined
    assert "slipped from 'right'" in joined
    assert "unbraced 'receptacle' shifted" in joined
