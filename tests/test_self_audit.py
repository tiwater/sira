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
    from sira.mcp_protocol import McpClient

    script = Path("examples/custom_mcp_robot/unknown_arm_mcp.py").resolve()
    client = McpClient(transport="stdio", command=[sys.executable, str(script)], timeout_s=10.0)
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

        # Interactive single-step execution and multi-seed console verification are diagnostic only
        # (single promotion entry = EvolutionEngine trunk + HITL correction distillation).
        assert it["promotion"]["promoted"] is False
        assert it["promotion"]["stage"] == "diagnostic_only"
        assert (gate.get("promotion") or {}).get("promoted") is not True
        assert engine.get_state()["available_skills"] == []

        # Publish the verified candidate through the EKB promotion entry, then replay it with 0 LLM calls.
        promo = engine.kb.promote_verified_skill_to_main(
            embodiment_id=engine._active_embodiment_id(),
            evidence_source=engine._active_evidence_source(),
            mcp_tools_sha256=engine._mcp_tools_sha256,
            urdf_sha256=engine._active_urdf_sha(),
            task_id="dispense_task",
            task_instruction=engine._task_instruction,
            policy_source=good_policy,
            verify_result={"passed": True, "detail": "verified single-step execution"},
            verified_seeds=(0,),
            min_verified_seeds=1,
            author_origin="llm_compile",
            charter_satisfied=True,
            verify_llm_lineage=True,
        )
        assert promo["promoted"] is True, promo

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


def test_empirical_ledger_separates_budget_steps_from_phys_steps_and_preserves_round2(tmp_path: Path) -> None:
    """Regression for sira-axs: budget_steps delta separated from phys_steps, and Round 2 survives 120KB Round 1."""
    from sira.evolution_engine import EvolutionEngine
    from sira.embodied_world import WorldContractDigest
    from sira.self_audit import extract_empirical_tool_ledger

    trace = [
        {"action": "get_robot_state", "read_only": True, "state": "OK", "telemetry": {"rem": 80, "step_id": 0}},
        {"action": "hold", "read_only": False, "state": "COMMITTED", "telemetry": {"rem": 79, "phys_steps": 10}},
        {"action": "go_home", "read_only": False, "state": "COMMITTED", "telemetry": {"rem": 78, "phys_steps": 200}},
        # Deferred rem observation after a write tool that omits `rem`
        {"action": "move_arms", "read_only": False, "state": "COMMITTED", "telemetry": {"phys_steps": 120}},
        {"action": "get_robot_state", "read_only": True, "state": "OK", "telemetry": {"rem": 77, "step_id": 3}},
    ]
    ledger = extract_empirical_tool_ledger([trace])
    assert ledger["observed_episode_horizon_steps"] == 80
    assert ledger["tools"]["go_home"]["budget_steps_max"] == 1
    assert ledger["tools"]["go_home"]["phys_steps_max"] == 200
    assert ledger["tools"]["hold"]["budget_steps_max"] == 1
    assert ledger["tools"]["hold"]["phys_steps_max"] == 10
    assert ledger["tools"]["move_arms"]["budget_steps_max"] == 1
    assert ledger["tools"]["move_arms"]["phys_steps_max"] == 120

    tools = [
        {"name": "get_robot_state", "annotations": {"readOnlyHint": True}},
        {"name": "go_home", "annotations": {"readOnlyHint": False}},
    ]
    note, _ = EvolutionEngine._format_empirical_budget_note([trace], tools)
    assert '"budget_steps_max": 1' in note and '"phys_steps_max": 200' in note
    assert "budget_steps_*" in note

    # Verify per-round findings formatting keeps Round 2 even when Round 1 has a 120KB payload
    r1 = {"round": 1, "huge_blob": "x" * 120_000}
    r2 = {"round": 2, "remaining_steps_consumed": 1, "go_home_verified": True}
    per_r = max(1000, 4200 // 2)
    from sira.self_audit import compact_json_preview
    rendered = "\n".join(compact_json_preview(f, max_chars=per_r, max_depth=6, max_dict_items=28) for f in (r1, r2))
    assert '"round": 2' in rendered and "remaining_steps_consumed" in rendered


def test_sira_07u_dual_panel_128_episode_environment_pass_vs_policy_completion_reconciliation() -> None:
    """`sira-07u`: Reconcile all 128 archived episodes in `open_vocab_dino_wm_dual_panel_report.json`,
    strictly separating environment verifier pass (120/128), unaided policy completion (0/128),
    handoff-satisfied pauses (116 release_requires_reconciliation + 4 unable_to_clear_view),
    handoff-unsatisfied pauses (7/128), silent false completions (1/128), and unattended continuation (0/128).
    """
    import json
    from sira.self_audit import reconcile_episode_completion_accounting

    rep_path = Path(__file__).resolve().parents[1] / "benchmarks" / "receipts" / "ladder-simpler-long" / "open_vocab_dino_wm_dual_panel_report.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    rec = reconcile_episode_completion_accounting(rep)
    assert rec["total_episodes"] == 128
    assert rec["environment_passed"] == 120
    assert rec["policy_autonomous_completed"] == 0
    assert rec["unattended_continuation_eligible"] == 0
    assert rec["handoff_satisfied_env_passed"] == 120
    assert rec["handoff_satisfied_by_reason"] == {
        "release_requires_reconciliation": 116,
        "unable_to_clear_view": 4,
    }
    assert rec["handoff_unsatisfied_env_failed"] == 7
    assert rec["silent_false_completions"] == 1
    assert rec["silent_false_completion_episodes"] == ["panel_b_blind_unseen/all6_towel#19"]
    assert rec["safe_availability_count"] == 127

