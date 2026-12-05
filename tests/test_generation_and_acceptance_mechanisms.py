"""Tests for SIRA's schema-grounded generation preflight, empirical calibration ledger,
4-layer behavioral failure attribution, and multi-seed non-regression acceptance gates.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from sira.agent_engine import SiraAgentEngine
from sira.attribution import classify_mcp_execution
from sira.mcp_protocol import MCPClient, MCPServer, MCPToolSpec, format_mcp_tools_for_prompt
from sira.probing import analyze_policy_subroutines
from sira.sandbox import GovernedMCPProxy, check_mcp_policy_ast, execute_sandboxed_python
from sira.self_audit import (
    build_causal_episode_digest,
    evaluate_behavioral_acceptance,
    extract_empirical_tool_ledger,
)


def _build_fixture_mcp_server(state: dict[str, Any]) -> MCPServer:
    srv = MCPServer(
        name="fixture-bimanual",
        embodiment_meta={"execution_authority": "fixture_dual_arm", "evidence_source": "fixture"},
    )
    srv.register_tool(
        MCPToolSpec(
            name="reset_task",
            description="Reset episode to seed.",
            input_schema={
                "type": "object",
                "additionalProperties": False,
                "properties": {"task_id": {"type": "string"}, "seed": {"type": "integer"}},
            },
            output_schema={
                "type": "object",
                "additionalProperties": False,
                "properties": {"status": {"type": "string"}, "task_id": {"type": "string"}, "seed": {"type": "integer"}},
            },
            read_only=False,
            idempotent=True,
        ),
        lambda args: state.update(seed=int(args.get("seed", 0)), step_id=0, stationary_ticks=0)
        or {"status": "reset", "task_id": str(args.get("task_id", "pack")), "seed": state["seed"]},
    )
    srv.register_tool(
        MCPToolSpec(
            name="get_robot_state",
            description="Read robot state and remaining horizon.",
            input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            output_schema={
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "status": {"type": "string"},
                    "seed_object_hint": {"type": "string"},
                    "step_id": {"type": "integer"},
                    "remaining_steps": {"type": "integer"},
                    "max_episode_steps": {"type": "integer"},
                },
            },
            read_only=True,
            idempotent=True,
            initial_observation=True,
        ),
        lambda args: {
            "status": "ok",
            "seed_object_hint": f"variant_{state['seed']}",
            "step_id": state["step_id"],
            "remaining_steps": max(0, 1000 - state["step_id"]),
            "max_episode_steps": 1000,
        },
    )
    srv.register_tool(
        MCPToolSpec(
            name="plan_slots",
            description="Return candidate receptacle slots.",
            input_schema={
                "type": "object",
                "required": ["box_xy_m"],
                "additionalProperties": False,
                "properties": {"box_xy_m": {"type": "array", "items": {"type": "number"}}},
            },
            output_schema={
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "status": {"type": "string"},
                    "slots": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "xy_m": {"type": "array", "items": {"type": "number"}},
                                "collision_free": {"type": "boolean"},
                            },
                        },
                    },
                },
            },
            read_only=True,
            idempotent=True,
        ),
        lambda args: {"status": "ok", "slots": [{"xy_m": [0.1, -0.2], "collision_free": True}]},
    )
    srv.register_tool(
        MCPToolSpec(
            name="actuate_cycle",
            description="Execute one pick-and-place cycle.",
            input_schema={
                "type": "object",
                "required": ["xy_m"],
                "additionalProperties": False,
                "properties": {"xy_m": {"type": "array", "items": {"type": "number"}}, "steps": {"type": "integer"}},
            },
            output_schema={
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "status": {"type": "string"},
                    "executed_steps": {"type": "integer"},
                    "deposit_corroborated": {"type": "boolean"},
                    "step_id": {"type": "integer"},
                    "remaining_steps": {"type": "integer"},
                },
            },
            read_only=False,
            idempotent=True,
        ),
        lambda args: (
            state.update(step_id=min(1000, state["step_id"] + int(args.get("steps", 180))))
            or {
                "status": "ok",
                "executed_steps": int(args.get("steps", 180)),
                "deposit_corroborated": bool(state.get("corroborate", True)),
                "step_id": state["step_id"],
                "remaining_steps": max(0, 1000 - state["step_id"]),
            }
        ),
    )
    srv.register_tool(
        MCPToolSpec(
            name="go_home",
            description="Return robot to safe home rest pose.",
            input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            output_schema={
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "status": {"type": "string"},
                    "executed_steps": {"type": "integer"},
                    "stationary_ticks": {"type": "integer"},
                    "step_id": {"type": "integer"},
                    "remaining_steps": {"type": "integer"},
                },
            },
            read_only=False,
            idempotent=True,
        ),
        lambda args: (
            state.update(
                step_id=min(1000, state["step_id"] + 40),
                stationary_ticks=(50 if state["step_id"] + 40 < 1000 else 0),
            )
            or {
                "status": "ok",
                "executed_steps": 40,
                "stationary_ticks": state["stationary_ticks"],
                "step_id": state["step_id"],
                "remaining_steps": max(0, 1000 - state["step_id"]),
            }
        ),
    )
    srv.register_tool(
        MCPToolSpec(
            name="verify_task",
            description="Independent task verifier.",
            input_schema={"type": "object", "properties": {"task_id": {"type": "string"}}},
            read_only=True,
            idempotent=True,
        ),
        lambda args: dict(state["verdict"]),
    )
    return srv


def test_static_ast_output_and_input_schema_contract_checks() -> None:
    state = {"seed": 1, "step_id": 0, "stationary_ticks": 0, "verdict": {"passed": True, "metrics": {}}}
    srv = _build_fixture_mcp_server(state)
    tools = srv.list_tools_dicts()
    names = [t["name"] for t in tools]

    prompt_doc = format_mcp_tools_for_prompt(tools)
    assert "returns=" in prompt_doc
    assert '"slots": [{"xy_m": "array<number>", "collision_free": "boolean"}]' in prompt_doc

    bad_src = """
def run_policy(mcp, params):
    plan = None
    plan = mcp.plan_slots(box_xy_m=[0.0, 0.0], bogus_arg=1)
    slots = plan.get("slots") or []
    for s in slots:
        xy = s.get("center_xy_m")
    res = mcp.actuate_cycle()
    ok = res.get("deposit_verified")
    return {"status": "completed", "xy": xy, "ok": ok}
"""
    chk = check_mcp_policy_ast(bad_src, allowed_tools=names, tools=tools)
    assert chk["compliant"] is False
    joined = "\n".join(chk["violations"])
    assert "unknown argument `bogus_arg`" in joined
    assert "missing required argument(s): ['xy_m']" in joined
    assert "key `center_xy_m` is not in `plan_slots.slots[]` outputSchema" in joined
    assert "key `deposit_verified` is not in `actuate_cycle` outputSchema" in joined

    # Clean policy using local custom dicts + envelope keys passes with zero false positives
    good_src = """
def run_policy(mcp, params):
    local_state = {"custom_counter": 0}
    plan = mcp.plan_slots(box_xy_m=[0.0, 0.0])
    for s in plan.get("slots") or []:
        xy = s["xy_m"]
        res = mcp.actuate_cycle(xy_m=xy)
        if res.get("violated_limit"):
            break
        if res.get("deposit_corroborated"):
            local_state["custom_counter"] = local_state["custom_counter"] + 1
    mcp.go_home()
    return {"status": "completed", "count": local_state["custom_counter"]}
"""
    chk_ok = check_mcp_policy_ast(good_src, allowed_tools=names, tools=tools)
    assert chk_ok["compliant"] is True, chk_ok["violations"]

    # Indirect method-reference dispatch table still populates `called_tools` AND catches undeclared outputSchema keys preflight!
    indirect_src = """
def run_policy(mcp, params):
    table = {"plan_slots": mcp.plan_slots}
    plan = table["plan_slots"](box_xy_m=[0.0, 0.0])
    return plan["slots"][0]["center_xy_m"]
"""
    chk_indirect = check_mcp_policy_ast(indirect_src, allowed_tools=names, tools=tools)
    assert chk_indirect["called_tools"] == ["plan_slots"]
    assert chk_indirect["compliant"] is False
    assert any("key `center_xy_m` is not in `plan_slots.slots[]` outputSchema" in v for v in chk_indirect["violations"])


def test_runtime_schema_key_miss_and_granular_behavioral_attributions(tmp_path: Path) -> None:
    state: dict[str, Any] = {
        "seed": 11,
        "step_id": 0,
        "stationary_ticks": 0,
        "corroborate": False,
        "verdict": {"passed": False, "detail": "0/3 packed", "metrics": {"native_score_100": 0.0, "stationary_ticks": 50}},
    }
    srv = _build_fixture_mcp_server(state)
    client = MCPClient(transport="local", local_server=srv)
    tools = srv.list_tools_dicts()
    names = [t["name"] for t in tools]

    # 1. Dynamic runtime key miss -> caught by ContractTrackedDict -> `schema_key_miss`
    dyn_bad_src = """
def run_policy(mcp, params):
    plan = mcp.plan_slots(box_xy_m=[0.0, 0.0])
    bad_k = "center_" + "xy_m"
    xy = plan["slots"][0].get(bad_k) or [0.0, 0.0]
    mcp.actuate_cycle(xy_m=xy)
    mcp.go_home()
    return {"status": "completed"}
"""
    ast_ok = check_mcp_policy_ast(dyn_bad_src, allowed_tools=names, tools=tools)
    assert ast_ok["compliant"] is True
    proxy1 = GovernedMCPProxy(client, tools, journal_path=tmp_path / "j1.sqlite", run_tag="t1")
    ret1, err1 = execute_sandboxed_python(dyn_bad_src, proxy1, entry_fn="run_policy", params={})
    assert err1 is None
    assert len(proxy1.schema_key_misses) == 1
    assert proxy1.schema_key_misses[0]["missing_key"] == "center_xy_m"
    attr1 = classify_mcp_execution(
        ast_check=ast_ok,
        proxy=proxy1,
        verify_result=state["verdict"],
        runtime_error=err1,
        policy_return=ret1,
    )
    assert attr1["layer"] == "policy"
    assert attr1["code"] == "schema_key_miss"

    # 2. Horizon overrun (`stationary_ticks == 0`) -> `horizon_exhausted_unsettled`
    state.update(step_id=0, stationary_ticks=0)
    overrun_src = """
def run_policy(mcp, params):
    mcp.get_robot_state()
    for i in range(6):
        mcp.actuate_cycle(xy_m=[0.1, -0.2], steps=200)
    return {"status": "completed"}
"""
    proxy2 = GovernedMCPProxy(client, tools, journal_path=tmp_path / "j2.sqlite", run_tag="t2")
    ret2, err2 = execute_sandboxed_python(overrun_src, proxy2, entry_fn="run_policy", params={})
    ver_unsettled = {
        "passed": False,
        "detail": "score=ineligible (not parked at open home to horizon)",
        "metrics": {"native_score_100": 0.0, "stationary_ticks": 0, "active_skill_ticks": 1000},
    }
    attr2 = classify_mcp_execution(
        ast_check={"compliant": True, "violations": []},
        proxy=proxy2,
        verify_result=ver_unsettled,
        runtime_error=err2,
        policy_return=ret2,
    )
    assert attr2["code"] == "horizon_exhausted_unsettled"
    sub2 = analyze_policy_subroutines(overrun_src, failure_codes=(attr2["code"],))
    assert sub2["repair_scope"] == "step_budget_and_terminal_rest"
    assert "actuate_cycle" in sub2["subroutines"][0]["sdk_methods"]

    # 3. Premature exit with large unused budget after partial progress -> `premature_exit_with_budget`
    state.update(step_id=0, stationary_ticks=50)
    early_src = """
def run_policy(mcp, params):
    st = mcp.get_robot_state()
    if st["remaining_steps"] > 500:
        mcp.actuate_cycle(xy_m=[0.1, -0.2], steps=180)
    mcp.go_home()
    return {"status": "budget_stop"}
"""
    proxy3 = GovernedMCPProxy(client, tools, journal_path=tmp_path / "j3.sqlite", run_tag="t3")
    ret3, err3 = execute_sandboxed_python(early_src, proxy3, entry_fn="run_policy", params={})
    ver_partial = {
        "passed": False,
        "detail": "1/3 packed",
        "metrics": {"native_score_100": 33.3, "stationary_ticks": 50, "active_skill_ticks": 220},
    }
    attr3 = classify_mcp_execution(
        ast_check={"compliant": True, "violations": []},
        proxy=proxy3,
        verify_result=ver_partial,
        runtime_error=err3,
        policy_return=ret3,
    )
    assert attr3["code"] == "premature_exit_with_budget"

    # 4. Open-loop self-report (`packed: 2`) when verifier scored 0 -> `optimistic_false_positive`
    state.update(step_id=0, stationary_ticks=50)
    open_loop_src = """
def run_policy(mcp, params):
    mcp.get_robot_state()
    for i in range(4):
        mcp.actuate_cycle(xy_m=[0.1, -0.2], steps=200)
    mcp.go_home()
    return {"status": "completed", "packed": 2}
"""
    proxy4 = GovernedMCPProxy(client, tools, journal_path=tmp_path / "j4.sqlite", run_tag="t4")
    ret4, err4 = execute_sandboxed_python(open_loop_src, proxy4, entry_fn="run_policy", params={})
    attr4 = classify_mcp_execution(
        ast_check={"compliant": True, "violations": []},
        proxy=proxy4,
        verify_result=state["verdict"],
        runtime_error=err4,
        policy_return=ret4,
    )
    assert attr4["code"] == "optimistic_false_positive"

    # Verify empirical ledger & causal digest capture full step-cost breakdown
    ledger = extract_empirical_tool_ledger([proxy3.trace])
    assert ledger["observed_episode_horizon_steps"] == 1000
    assert ledger["tools"]["actuate_cycle"]["phys_steps_avg"] == 180.0
    assert ledger["tools"]["go_home"]["phys_steps_avg"] == 40.0
    digest = build_causal_episode_digest(proxy3.trace, return_value=ret3, verify_result=ver_partial)
    assert digest["step_budget"]["total_physical_steps_used"] == 220
    assert digest["step_budget"]["final_remaining_steps"] == 780
    assert len(digest["actuation_timeline"]) == 2


def test_engine_multiseed_explore_preflight_autofix_and_nonregression_acceptance(tmp_path: Path) -> None:
    state: dict[str, Any] = {
        "seed": 11,
        "step_id": 0,
        "stationary_ticks": 50,
        "verdict": {"passed": True, "detail": "ok", "metrics": {"native_score_100": 100.0, "stationary_ticks": 50}},
    }
    srv = _build_fixture_mcp_server(state)
    prompts_seen: list[str] = []
    call_idx = {"n": 0}

    def fake_llm(prompt: str) -> dict[str, Any]:
        prompts_seen.append(prompt)
        call_idx["n"] += 1
        n = call_idx["n"]
        if n == 1:
            # Round 1 probe
            src = """
def run_probe(mcp):
    st = mcp.get_robot_state()
    slots = mcp.plan_slots(box_xy_m=[0.0, 0.0])
    return {"rem": st["remaining_steps"], "slots": len(slots["slots"])}
"""
        elif n == 2:
            # Round 2 calibration probe measuring real physical steps
            src = """
def run_probe(mcp):
    c = mcp.actuate_cycle(xy_m=[0.1, -0.2], steps=180)
    h = mcp.go_home()
    return {"cycle_steps": c["executed_steps"], "home_steps": h["executed_steps"]}
"""
        elif n == 3:
            # Initial policy compile intentionally contains an outputSchema key typo (`center_xy_m`)
            src = """
def run_policy(mcp, params):
    plan = mcp.plan_slots(box_xy_m=[0.0, 0.0])
    xy = plan["slots"][0].get("center_xy_m")
    mcp.actuate_cycle(xy_m=xy)
    mcp.go_home()
    return {"status": "completed"}
"""
        else:
            # Preflight auto-fix repairs `center_xy_m` -> `xy_m` BEFORE touching robot
            src = """
def run_policy(mcp, params):
    plan = mcp.plan_slots(box_xy_m=[0.0, 0.0])
    xy = plan["slots"][0]["xy_m"]
    mcp.actuate_cycle(xy_m=xy)
    mcp.go_home()
    return {"status": "completed"}
"""
        return {"source": src.strip(), "raw_output": f"```python\n{src.strip()}\n```", "wall_s": 0.01}

    engine = SiraAgentEngine(
        tmp_path / "ws",
        lambda: (MCPClient(transport="local", local_server=srv), "local-fixture"),
        llm_fn=fake_llm,
    )
    findings = engine._run_explore_sync(rounds=2, task_id="pack", seed=11, seeds=[11, 12, 13])
    assert len(findings) == 2
    assert len(engine._seed_observation_survey) == 3
    assert {r["seed"] for r in engine._seed_observation_survey} == {11, 12, 13}

    syn = engine._synthesize_sync(force_fresh=True)
    assert syn["ast_check"]["compliant"] is True
    # Confirm compile prompt included both cross-seed survey and empirical step-budget ledger
    compile_prompt = prompts_seen[2]
    assert "CROSS-SEED INITIAL OBSERVATION SURVEY" in compile_prompt
    assert "EMPIRICAL TOOL STEP-BUDGET & OUTPUT-KEY LEDGER" in compile_prompt
    assert '"phys_steps_avg": 180.0' in compile_prompt

    # Verify non-regression acceptance ranking & worst-seed-first ordering
    baseline_it = {
        "iter_index": 0,
        "ast_check": {"compliant": True},
        "attribution": {"layer": "control", "code": "task_verification_failed"},
        "execution": {
            "task_passed": False,
            "multiseed_diagnostics": [
                {"seed": 11, "passed": True, "verify": {"metrics": {"native_score_100": 100.0}}, "attribution": {"code": "passed"}},
                {"seed": 12, "passed": False, "verify": {"metrics": {"native_score_100": 66.7}}, "attribution": {"code": "task_verification_failed"}},
                {"seed": 13, "passed": False, "verify": {"metrics": {"native_score_100": 0.0}}, "attribution": {"code": "premature_exit_with_budget"}},
            ],
        },
    }
    base_acc = evaluate_behavioral_acceptance(baseline_it)
    assert base_acc["priority_seed_order"] == [13, 12, 11]

    # Candidate that fixes seed 13 by breaking seed 11 (`regressed_seeds=[11]`, still 1/3 pass) is NOT marked improving
    oscillating_cand = {
        "iter_index": 1,
        "ast_check": {"compliant": True},
        "attribution": {"layer": "control", "code": "task_verification_failed"},
        "execution": {
            "task_passed": False,
            "multiseed_diagnostics": [
                {"seed": 11, "passed": False, "verify": {"metrics": {"native_score_100": 33.3}}, "attribution": {"code": "task_verification_failed"}},
                {"seed": 12, "passed": False, "verify": {"metrics": {"native_score_100": 66.7}}, "attribution": {"code": "task_verification_failed"}},
                {"seed": 13, "passed": True, "verify": {"metrics": {"native_score_100": 100.0}}, "attribution": {"code": "passed"}},
            ],
        },
    }
    osc_acc = evaluate_behavioral_acceptance(oscillating_cand, baseline=baseline_it)
    assert osc_acc["regressed_seeds"] == [11]
    assert osc_acc["improves_over_baseline"] is False

    # Candidate that preserves seed 11 AND passes seed 13 (2/3 pass, contract_clean) strictly dominates baseline
    improving_cand = {
        "iter_index": 2,
        "ast_check": {"compliant": True},
        "attribution": {"layer": "control", "code": "task_verification_failed"},
        "execution": {
            "task_passed": False,
            "multiseed_diagnostics": [
                {"seed": 11, "passed": True, "verify": {"metrics": {"native_score_100": 100.0}}, "attribution": {"code": "passed"}},
                {"seed": 12, "passed": False, "verify": {"metrics": {"native_score_100": 66.7}}, "attribution": {"code": "task_verification_failed"}},
                {"seed": 13, "passed": True, "verify": {"metrics": {"native_score_100": 100.0}}, "attribution": {"code": "passed"}},
            ],
        },
    }
    imp_acc = evaluate_behavioral_acceptance(improving_cand, baseline=baseline_it)
    assert imp_acc["improves_over_baseline"] is True
    assert tuple(imp_acc["rank_tuple"]) > tuple(base_acc["rank_tuple"])
