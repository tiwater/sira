"""Tests for closed outputSchema, pure-functional `robo` sandbox stdlib, Gate-2 Git evolution, and `skills.invoke`."""
from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any

import pytest

from sira.agent_engine import SiraAgentEngine
from sira.canonical_mcp_host import SiraCanonicalMcpHost
from sira.knowledge_base import ExecutableKnowledgeBase
from sira.mcp_protocol import McpClient, compute_mcp_tools_sha256, format_mcp_tools_for_prompt
from sira.robo_std import ROBO_SANDBOX_NAMESPACE
from sira.sandbox import GovernedMcpProxy, GovernedSkillInvoker, check_mcp_policy_ast, execute_sandboxed_python
from sira.workspace_registry import WorkspaceRegistry
from tests.test_m1_canonical_mcp_and_two_phase_cap import _FixtureArmDriver


def test_canonical_mcp_host_closed_output_schema_and_static_ast_catch() -> None:
    driver = _FixtureArmDriver(has_mobile_base=True, has_torso=True, arms=("left", "right"))
    host = SiraCanonicalMcpHost(driver, include_harness_tools=False)
    srv = host.build_mcp_server()
    client = McpClient(transport="local", local_server=srv)
    _, resp, _ = client.rpc("tools/list", {})
    tools = list((resp.get("result") or {}).get("tools") or [])

    assert tools
    for t in tools:
        assert isinstance(t.get("outputSchema"), dict), f"Tool {t['name']} missing outputSchema"
        assert "properties" in t["outputSchema"]

    prompt_doc = format_mcp_tools_for_prompt(tools)
    assert "returns={" in prompt_doc

    # Hallucinated key lookup on closed outputSchema MUST be caught statically before execution!
    bad_policy = """\
def run_policy(mcp, params):
    res = mcp.move_arms(waypoints_by_arm={"left": [[0.25, 0.0, 0.2]]})
    return {"status": "completed", "bogus": res["hallucinated_key"]}
"""
    chk = check_mcp_policy_ast(
        bad_policy,
        allowed_tools=[t["name"] for t in tools],
        entry_fn="run_policy",
        tools=tools,
    )
    assert chk["compliant"] is False
    assert any("hallucinated_key" in v for v in chk["violations"])


def test_robo_std_pure_math_immutability_and_sandbox_execution(tmp_path: Path) -> None:
    # Immutable namespace prevents sandbox tampering
    with pytest.raises(TypeError):
        ROBO_SANDBOX_NAMESPACE.se3 = None  # type: ignore[misc]
    with pytest.raises(TypeError):
        ROBO_SANDBOX_NAMESPACE.se3.wrap_angle = None  # type: ignore[misc]

    # Pure SE(3) & waypoint geometry math
    q = [0.0, 0.0, math.sin(0.4), math.cos(0.4)]
    r = ROBO_SANDBOX_NAMESPACE.se3.quat_to_mat3(q)
    q_back = ROBO_SANDBOX_NAMESPACE.se3.mat3_to_quat(r)
    assert abs(abs(q_back[2]) - abs(q[2])) < 1e-5
    yaw = ROBO_SANDBOX_NAMESPACE.se3.minor_axis_grasp_yaw([1.0, 0.0, 0.0])
    assert abs(yaw) <= math.pi / 2.0 + 1e-4

    arc = ROBO_SANDBOX_NAMESPACE.waypoints.over_rim_arc(
        [0.30, 0.0, 0.02], [0.50, 0.0, 0.02], rim_z_m=0.09, clearance_dz_m=0.05
    )
    assert len(arc) == 3
    assert arc[0][2] >= 0.14 - 1e-6 and arc[1][2] >= 0.14 - 1e-6

    # Revolute arc preserves exact radius from hinge
    hinge = [0.40, 0.0, 0.20]
    start = [0.40, 0.20, 0.20]
    rev = ROBO_SANDBOX_NAMESPACE.waypoints.revolute_arc(hinge, [0.0, 0.0, 1.0], start, math.pi / 2.0, steps=4)
    assert len(rev) == 4
    for wp in rev:
        assert math.isclose(ROBO_SANDBOX_NAMESPACE.se3.vec3_dist(wp, hinge), 0.20, abs_tol=1e-4)
    assert math.isclose(rev[-1][0], 0.20, abs_tol=1e-4) and math.isclose(rev[-1][1], 0.0, abs_tol=1e-4)

    # Kinematics & guards
    arm = ROBO_SANDBOX_NAMESPACE.kinematics.select_arm(
        [0.4, -0.2, 0.1], {"left": {"xyz_m": [0.2, 0.2, 0.2]}, "right": {"xyz_m": [0.2, -0.2, 0.2]}}
    )
    assert arm == "right"
    standoff = ROBO_SANDBOX_NAMESPACE.kinematics.base_standoff([1.2, 0.0, 0.1], [0.0, 0.0, 0.0], preferred_reach_range_m=(0.3, 0.6))
    assert standoff["in_reach"] is False and standoff["dx_m"] > 0.5
    assert ROBO_SANDBOX_NAMESPACE.guards.is_grasp_retained(0.03, 0.08) is True
    assert ROBO_SANDBOX_NAMESPACE.guards.is_grasp_retained(0.001, 0.08) is False

    # Short ~18-line policy using `robo.*` passes AST & executes cleanly inside sandbox!
    driver = _FixtureArmDriver()
    srv = SiraCanonicalMcpHost(driver, include_harness_tools=False).build_mcp_server()
    short_policy = """\
def run_policy(mcp, params):
    st = mcp.get_robot_state()
    bounds = st["embodiment"]["workspace_bounds_m"]
    extra = st["extra_proprioception"]
    arm = robo.kinematics.select_arm(extra["observed_object_xyz_m"], st["eef_poses_by_arm"])
    obj = extra["observed_object_xyz_m"]
    goal = extra["observed_goal_xyz_m"]
    mcp.move_arms(waypoints_by_arm={arm: robo.waypoints.approach_descend(obj, hover_dz_m=0.10, bounds_m=bounds)})
    mcp.set_gripper(arm=arm, preset="close")
    arc = robo.waypoints.over_rim_arc(obj, goal, rim_z_m=0.08, clearance_dz_m=0.06, bounds_m=bounds)
    mcp.move_arms(waypoints_by_arm={arm: arc})
    mcp.set_gripper(arm=arm, preset="open")
    mcp.move_arms(waypoints_by_arm={arm: robo.waypoints.lift_retract(goal, lift_dz_m=0.12, bounds_m=bounds)})
    return {"status": "completed", "dist_xy": round(robo.se3.vec3_dist_xy(obj, goal), 4)}
"""
    replay = SiraAgentEngine.execute_compiled_policy(
        source=short_policy,
        journal_path=tmp_path / "robo_std.sqlite",
        server=srv,
        run_tag="robo-std-test",
    )
    assert replay["ast_compliant"] is True and replay["runtime_error"] is None
    assert driver.verify_episode()["passed"] is True


def test_git_gate2_regression_blocks_main_repairs_mints_semver_and_composes_skills(tmp_path: Path) -> None:
    """Proves Gate-2 multi-seed + regression block -> diff-guided repair -> SemVer tag -> `skills.invoke`."""
    reg = WorkspaceRegistry(tmp_path / "workspaces")
    _, ws_dir = reg.create("git-gate2-v01", project_group="TestSuite", embodiment_id="fixture_arm_6dof", evidence_tier="fixture")

    dev_driver = _FixtureArmDriver()
    dev_server = SiraCanonicalMcpHost(dev_driver, include_harness_tools=True).build_mcp_server()

    prompts_seen: list[str] = []
    synth_calls = 0

    def _gate2_llm(prompt: str) -> dict[str, Any]:
        nonlocal synth_calls
        prompts_seen.append(prompt)
        if "def run_probe(" in prompt and "def run_policy(" not in prompt:
            assert "robo.waypoints" in prompt
            code = """\
def run_probe(mcp):
    st = mcp.get_robot_state()
    return {"arms": st["embodiment"]["arms"], "obj": st["extra_proprioception"]["observed_object_xyz_m"]}
"""
        else:
            synth_calls += 1
            if synth_calls == 1:
                # Overfits ONLY seed 0's hardcoded coordinates -> passes Gate 1 (seed 0), FAILS Gate 2 (seed 1)!
                code = """\
def run_policy(mcp, params):
    st = mcp.get_robot_state()
    arm = st["embodiment"]["arms"][0]
    mcp.move_arms(waypoints_by_arm={arm: [[0.32, 0.06, 0.12], [0.32, 0.06, 0.02]]})
    mcp.set_gripper(arm=arm, preset="close")
    mcp.move_arms(waypoints_by_arm={arm: [[0.32, 0.06, 0.14], [0.52, -0.08, 0.14], [0.52, -0.08, 0.02]]})
    mcp.set_gripper(arm=arm, preset="open")
    return {"status": "completed", "summary": "hardcoded seed 0"}
"""
            else:
                # Repair sees Gate 2 failure diagnostics & git diff -> generalizes using `robo.waypoints`!
                assert "gate2_multiseed_or_regression_failed" in prompt
                assert "git diff main..HEAD" in prompt.lower() or "Git Diff" in prompt
                code = """\
def run_policy(mcp, params):
    st = mcp.get_robot_state()
    bounds = st["embodiment"]["workspace_bounds_m"]
    extra = st["extra_proprioception"]
    arm = robo.kinematics.select_arm(extra["observed_object_xyz_m"], st["eef_poses_by_arm"])
    obj = extra["observed_object_xyz_m"]
    goal = extra["observed_goal_xyz_m"]
    mcp.move_arms(waypoints_by_arm={arm: robo.waypoints.approach_descend(obj, hover_dz_m=0.10, bounds_m=bounds)})
    mcp.set_gripper(arm=arm, preset="close")
    mcp.move_arms(waypoints_by_arm={arm: robo.waypoints.over_rim_arc(obj, goal, rim_z_m=0.08, clearance_dz_m=0.06, bounds_m=bounds)})
    mcp.set_gripper(arm=arm, preset="open")
    mcp.move_arms(waypoints_by_arm={arm: robo.waypoints.lift_retract(goal, lift_dz_m=0.12, bounds_m=bounds)})
    return {"status": "completed", "summary": "generalized with robo stdlib"}
"""
        return {"source": code, "raw_output": f"```python\n{code}```", "model": "fixture-gate2-llm", "wall_s": 0.01}

    engine = SiraAgentEngine(
        workspace_dir=ws_dir,
        resolve_mcp_client=lambda: (McpClient(transport="local", local_server=dev_server), "fixture-dev"),
        llm_fn=_gate2_llm,
    )
    started = engine.start_closed_loop_async(
        {
            "task_id": "transport_block",
            "task_instruction": "Transport block to goal across arbitrary seeds.",
            "explore_rounds": 1,
            "max_iters": 3,
            "seed": 0,
            "verify_seeds": [0, 1],
            "regression_tasks": [{"task_id": "regression_check", "seed": 2}],
            "fresh": True,
            # Legacy interactive loop stays opt-in; the default entry is the EvolutionEngine trunk.
            "entry": "legacy",
        }
    )
    assert started["status"] == "started"
    deadline = time.monotonic() + 20.0
    while engine.busy and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not engine.busy

    st = engine.get_state()
    assert st["phase"] == "verified", f"Expected verified after Gate-2 repair, got {st['phase']}: {st.get('event_log')[-6:]}"
    assert len(st["iterations"]) == 2
    # Legacy Gate-2 is diagnostic: it stages candidates on the session branch and NEVER publishes EKB `main`.
    assert st["iterations"][1]["promotion"]["promoted"] is False
    assert st["iterations"][1]["promotion"]["stage"] == "diagnostic_only"
    assert st["iterations"][1]["execution"]["regression_summary"]["all_passed"] is True
    assert engine.kb.next_policy_semver_tag() == "policy/v0.1.0"

    # FACTS.md automatically received runtime calibration (workspace bounds + empirical step stats + gripper widths)
    facts_md = engine.kb.read_text_file("FACTS.md")
    assert "Workspace bounds (m)" in facts_md
    assert "Empirical physical steps per primitive" in facts_md
    assert "Observed gripper width range (m)" in facts_md

    # Publish the verified candidate through the single EKB promotion entry (what the EvolutionEngine trunk does
    # after its own Gate-2), so Stage-2 skill composition below still exercises a real frozen `main` skill.
    final_iter = st["iterations"][1]
    promo = engine.kb.promote_verified_skill_to_main(
        embodiment_id=engine._active_embodiment_id(),
        evidence_source=engine._active_evidence_source(),
        mcp_tools_sha256=engine._mcp_tools_sha256,
        urdf_sha256=engine._active_urdf_sha(),
        task_id="transport_block",
        task_instruction="Transport block to goal across arbitrary seeds.",
        policy_source=str(final_iter["source"]),
        verify_result=(final_iter.get("execution") or {}).get("verify_result") or {"passed": True},
        verified_seeds=(0, 1),
        min_verified_seeds=2,
        regression_summary=(final_iter.get("execution") or {}).get("regression_summary"),
        author_origin=str(final_iter.get("origin") or "llm_compile"),
        charter_satisfied=True,
        verify_llm_lineage=True,
    )
    assert promo["promoted"] is True, promo
    assert promo["policy_version"] == "policy/v0.1.0"

    # Monotonic SemVer next tag check & BENCHMARK_LOG receipt commit
    assert engine.kb.next_policy_semver_tag() == "policy/v0.1.1"
    log_sha = engine.kb.record_blind_eval_receipt(
        policy_version="policy/v0.1.0",
        policy_sha256="abcdef0123456789",
        mcp_tools_sha256="1111222233334444",
        split_kind="unseen_blind",
        passed=4,
        total=5,
        online_llm_calls=0,
    )
    assert log_sha is not None
    assert "policy/v0.1.0" in engine.kb.read_text_file("BENCHMARK_LOG.md")

    # Stage 2: Higher-level 5-line policy composes frozen `transport_block` skill via `skills.invoke(...)` with 0 LLM calls!
    eval_driver = _FixtureArmDriver()
    eval_driver.reset("composite_task", seed=2)
    eval_server = SiraCanonicalMcpHost(eval_driver, include_harness_tools=False).build_mcp_server()
    composer_policy = """\
def run_policy(mcp, params):
    avail = skills.list_available()
    sub = skills.invoke("transport_block", params)
    return {"status": "completed", "available": avail, "sub": sub}
"""
    replay = SiraAgentEngine.execute_compiled_policy(
        source=composer_policy,
        journal_path=ws_dir / "runtime" / "compose_eval.sqlite",
        server=eval_server,
        params={"task_id": "composite_task", "seed": 2},
        run_tag="compose-s2",
        workspace_dir=ws_dir,
    )
    assert replay["ast_compliant"] is True and replay["runtime_error"] is None, replay
    assert replay["return_value"]["available"] == ["transport_block"]
    assert len(replay["skill_invocations"]) == 1 and replay["skill_invocations"][0]["ok"] is True
    assert eval_driver.verify_episode()["passed"] is True

    # Verify SHA-256 tamper rejection and cycle guard on GovernedSkillInvoker
    c_eval = McpClient(transport="local", local_server=eval_server)
    _, t_resp, _ = c_eval.rpc("tools/list", {})
    t_specs = list((t_resp.get("result") or {}).get("tools") or [])
    proxy = GovernedMcpProxy(c_eval, t_specs, journal_path=ws_dir / "runtime" / "guard.sqlite", run_tag="guard")
    tampered = GovernedSkillInvoker(
        skills_by_name={"s": {"source": "def run_policy(mcp, params): return {}", "source_sha256": "deadbeef"}},
        proxy=proxy,
        allowed_tools=[t["name"] for t in t_specs],
        tools=t_specs,
    )
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        tampered.invoke("s")

    cyclic = GovernedSkillInvoker(
        skills_by_name={"loop": {"source": "def run_policy(mcp, params): return skills.invoke('loop', params)", "source_sha256": ""}},
        proxy=proxy,
        allowed_tools=[t["name"] for t in t_specs],
        tools=t_specs,
    )
    with pytest.raises(RuntimeError, match="cycle"):
        cyclic.invoke("loop")


def test_sira_nxa_robo_helper_catalog_matches_mounted_signatures_and_all_prompts(tmp_path: Path) -> None:
    import ast
    import inspect
    import re

    from sira.embodied_world import EmbodiedWorld
    from sira.evolution_engine import EvolutionEngine
    from sira.execution_evidence import ExecutionEvidence
    from sira.governed_runtime import GovernedRuntime
    from sira.objective import Objective, VariationEnvelope
    from sira.robo_std import ROBO_SANDBOX_NAMESPACE, ROBO_STD_API_SUMMARY
    from sira.sandbox import execute_sandboxed_python

    # 1. Every function mounted on ROBO_SANDBOX_NAMESPACE is advertised in ROBO_STD_API_SUMMARY
    #    with exact parameter names, keyword-only `*` markers, and defaults matching inspect.signature.
    assert "[extent_x_m, extent_y_m]" in ROBO_STD_API_SUMMARY
    assert "Attachment requires independent evidence" in ROBO_STD_API_SUMMARY
    parsed_sigs: dict[tuple[str, str], inspect.Signature] = {}
    for line in ROBO_STD_API_SUMMARY.splitlines():
        m_sub = re.match(r"^- `robo\.(\w+)`: (.+)$", line.strip())
        if not m_sub:
            continue
        sub_name, rest = m_sub.group(1), m_sub.group(2)
        for sig_tok in re.findall(r"`([^`]+)`", rest):
            mod_ast = ast.parse(f"def {sig_tok}: pass")
            fn_def = mod_ast.body[0]
            assert isinstance(fn_def, ast.FunctionDef)
            ns_exec: dict[str, object] = {}
            exec(compile(mod_ast, "<robo_sig>", "exec"), {}, ns_exec)  # noqa: S102
            parsed_sigs[(sub_name, fn_def.name)] = inspect.signature(ns_exec[fn_def.name])  # type: ignore[arg-type]

    for sub_name in dir(ROBO_SANDBOX_NAMESPACE):
        sub_ns = getattr(ROBO_SANDBOX_NAMESPACE, sub_name)
        for fn_name in dir(sub_ns):
            key = (sub_name, fn_name)
            assert key in parsed_sigs, f"Missing robo.{sub_name}.{fn_name} from ROBO_STD_API_SUMMARY"
            raw_sig = inspect.signature(getattr(sub_ns, fn_name))
            expected_sig = raw_sig.replace(
                parameters=[p.replace(annotation=inspect.Parameter.empty) for p in raw_sig.parameters.values()],
                return_annotation=inspect.Signature.empty,
            )
            adv_sig = parsed_sigs[key]
            assert list(adv_sig.parameters.keys()) == list(expected_sig.parameters.keys()), key
            for p_adv, p_exp in zip(adv_sig.parameters.values(), expected_sig.parameters.values()):
                assert p_adv.kind == p_exp.kind, (key, p_adv, p_exp)
                if p_exp.default is inspect.Parameter.empty:
                    assert p_adv.default is inspect.Parameter.empty, (key, p_adv)
                elif isinstance(p_exp.default, float):
                    assert p_adv.default == pytest.approx(p_exp.default), (key, p_adv.default, p_exp.default)
                else:
                    assert p_adv.default == p_exp.default, (key, p_adv.default, p_exp.default)

    # 2. Exercise probe, synthesis, verifier repair, and AST-fix prompt construction on EvolutionEngine.
    driver = _FixtureArmDriver()
    world = EmbodiedWorld(driver=driver)
    world.reset_episode("transport_block", seed=0)
    contract = world.discover_contract(force=True)
    obs = world.read_initial_observation()
    captured_prompts: dict[str, str] = {}

    def _recording_llm(prompt: str, *, images=()):
        tag = f"call_{len(captured_prompts)}"
        captured_prompts[tag] = prompt
        code = "def run_policy(mcp, params):\n    return {'status': 'completed'}\n"
        return {"source": code, "raw_output": f"```python\n{code}```", "model": "fixture-llm", "provider": "fixture"}

    ws_dir = tmp_path / "ws_nxa"
    kb = ExecutableKnowledgeBase(ws_dir)
    runtime = GovernedRuntime(world=world, journal_path=ws_dir / "runtime" / "j.sqlite", knowledge=kb)
    obj = Objective(envelope=VariationEnvelope(split_kind="seen_dev", dev_task_id="transport_block", dev_seed=0))
    evo = EvolutionEngine(
        objective=obj,
        world=world,
        knowledge=kb,
        runtime=runtime,
        workspace_dir=ws_dir,
        llm_fn=_recording_llm,
    )
    explore_p = evo._build_explore_prompt(
        contract=contract, task_instruction="Move block", round_idx=1, total_rounds=1, obs=obs, prior_findings=()
    )
    synth_p = evo._build_policy_prompt(
        contract=contract,
        task_instruction="Move block",
        obs=obs,
        findings=(),
        empirical_traces=(),
        baseline_source=None,
        baseline_evidence=None,
        regression_notes=(),
    )
    dummy_ev = ExecutionEvidence(
        evidence_id="r0",
        task_id="transport_block",
        seed=0,
        split_kind="seen_dev",
        skill_sha256="0" * 64,
        ast_compliant=True,
        runtime_error=None,
        task_passed=False,
        verifier_result={"passed": False},
        attribution={"layer": "L3_POLICY_LOGIC", "code": "verifier_failed", "auto_repair_eligible": True},
        physical_steps=2,
        non_readonly_calls=1,
    )
    repair_p = evo._build_policy_prompt(
        contract=contract,
        task_instruction="Move block",
        obs=obs,
        findings=(),
        empirical_traces=(),
        baseline_source="def run_policy(mcp, params):\n    return {'status': 'completed'}\n",
        baseline_evidence=dummy_ev,
        regression_notes=("prior attempt missed goal",),
    )
    evo._ensure_ast_valid("import os\ndef run_policy(mcp, params):\n    return {}\n", entry_fn="run_policy", origin="llm_compile", iter_index=0)
    ast_fix_p = captured_prompts["call_0"]

    for stage_name, prompt_txt in (
        ("probe", explore_p),
        ("synthesis", synth_p),
        ("verifier_repair", repair_p),
        ("ast_fix", ast_fix_p),
    ):
        for sub_name in dir(ROBO_SANDBOX_NAMESPACE):
            sub_ns = getattr(ROBO_SANDBOX_NAMESPACE, sub_name)
            assert f"`robo.{sub_name}`" in prompt_txt, (stage_name, sub_name)
            for fn_name in dir(sub_ns):
                raw_sig = inspect.signature(getattr(sub_ns, fn_name))
                clean_sig = raw_sig.replace(
                    parameters=[p.replace(annotation=inspect.Parameter.empty) for p in raw_sig.parameters.values()],
                    return_annotation=inspect.Signature.empty,
                )
                assert f"`{fn_name}{clean_sig}`" in prompt_txt, (stage_name, sub_name, fn_name)

    # 3. Execute representative advertised keyword calls inside the AST sandbox + negative control with invalid keyword.
    valid_sandbox_code = """\
def run_policy(mcp, params):
    wps = robo.waypoints.linear_interp(start_xyz=[0.0, 0.0, 0.1], goal_xyz=[0.1, 0.0, 0.1], max_step_m=0.05)
    arc = robo.waypoints.over_rim_arc(start_xyz=[0.0, 0.0, 0.1], goal_xyz=[0.1, 0.0, 0.1], rim_z_m=0.15, clearance_dz_m=0.05)
    yaw = robo.se3.minor_axis_grasp_yaw(principal_axis_xyz=[1.0, 0.0, 0.0], jaw_offset_rad=1.57)
    st = robo.kinematics.base_standoff(target_xyz=[0.8, 0.0, 0.2], current_base_xyyaw=[0.0, 0.0, 0.0], preferred_reach_range_m=(0.35, 0.65))
    ok = robo.guards.has_step_budget(remaining_steps=30, estimated_needed_steps=10, reserve_steps=8)
    return {"wps": len(wps), "arc": len(arc), "yaw": yaw, "in_reach": st["in_reach"], "ok": ok}
"""
    c_loc = McpClient(transport="local", local_server=SiraCanonicalMcpHost(driver, include_harness_tools=False).build_mcp_server())
    _, t_resp, _ = c_loc.rpc("tools/list", {})
    t_specs = list((t_resp.get("result") or {}).get("tools") or [])
    proxy_nxa = GovernedMcpProxy(c_loc, t_specs, journal_path=ws_dir / "runtime" / "sbx.sqlite", run_tag="sbx")
    ret_ok, err_ok = execute_sandboxed_python(
        valid_sandbox_code,
        proxy_nxa,
        entry_fn="run_policy",
        params={},
    )
    assert err_ok is None, err_ok
    assert ret_ok["wps"] == 2 and ret_ok["arc"] == 3 and ret_ok["ok"] is True

    invalid_kw_code = """\
def run_policy(mcp, params):
    return robo.waypoints.linear_interp(p0=[0.0, 0.0, 0.1], p1=[0.1, 0.0, 0.1], max_step_m=0.05)
"""
    ret_bad, err_bad = execute_sandboxed_python(
        invalid_kw_code,
        proxy_nxa,
        entry_fn="run_policy",
        params={},
    )
    assert ret_bad is None and err_bad is not None
    assert "TypeError" in err_bad and "p0" in err_bad

