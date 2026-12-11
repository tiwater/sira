"""Tests for sira-zhu (closed-loop structural audit + multi-layout verify_seeds Gate 2) and sira-yu6 (EKB I/O contract + nested skill boundaries & attribution)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from sira.contracts import digest
from sira.embodied_world import EmbodiedWorld
from sira.execution_evidence import ExecutionEvidence
from sira.governed_runtime import GovernedRuntime
from sira.knowledge_base import ExecutableKnowledgeBase
from sira.objective import HardInvariants, Objective, OperationalSLOs, VariationEnvelope
from sira.robot_driver import ActuatorCommand, ActuatorReceipt, EmbodimentSpec, RawSensorBundle
from sira.self_audit import audit_closed_loop_execution, build_causal_episode_digest, evaluate_behavioral_acceptance


class _ClosedLoopStubDriver:
    """Minimal Plane-1 stub exposing canonical motion/gripper/preview/state tools for Gate-2 & skill-composition tests."""

    def __init__(self, *, fail_on_move_x: float | None = None) -> None:
        self._fail_on_move_x = fail_on_move_x
        self._steps = 0
        self._spec = EmbodimentSpec(
            embodiment_id="stub_cl_arm",
            arms=("arm",),
            cameras=(),
            workspace_bounds_m={"x": [-0.5, 0.5], "y": [-0.5, 0.5], "z": [0.0, 0.6]},
        )
        self._task_id = "task_a"
        self._seed = 0
        self._last_passed = True

    def get_embodiment_spec(self) -> EmbodimentSpec:
        return self._spec

    def reset(self, task_id: str, seed: int = 0) -> str:
        self._task_id, self._seed, self._steps = str(task_id), int(seed), 0
        self._last_passed = True
        return f"move target for {task_id} seed {seed}"

    def get_episode_identity(self) -> tuple[str, int]:
        return (self._task_id, self._seed)

    def read_raw_sensors(self) -> RawSensorBundle:
        return RawSensorBundle(
            instruction=f"move target for {self._task_id} seed {self._seed}",
            step_id=self._steps,
            remaining_steps=max(0, 80 - self._steps),
            joints_by_arm={"arm": [0.0] * 6},
            eef_poses_by_arm={"arm": {"xyz_m": [0.1, 0.0, 0.25]}},
            gripper_widths_by_arm={"arm": 0.06},
            sensor_timestamp_ns=1_000_000_000 + self._steps,
            sensor_clock_id="sim",
        )

    def step_actuators(self, cmd: ActuatorCommand) -> ActuatorReceipt:
        if cmd.kind == "preview_motion":
            return ActuatorReceipt(ok=True, status="done", command_id=cmd.command_id, physical_steps=0)
        if cmd.kind == "move_arms":
            wps = (cmd.payload.get("waypoints_by_arm") or {}).get("arm") or []
            if self._fail_on_move_x is not None and wps and isinstance(wps[0], list) and float(wps[0][0]) >= self._fail_on_move_x:
                return ActuatorReceipt(ok=False, status="limit_refusal", command_id=cmd.command_id, violated_limit="workspace_x_limit")
            self._steps += 6
            return ActuatorReceipt(ok=True, status="done", command_id=cmd.command_id, physical_steps=6)
        self._steps += 2
        return ActuatorReceipt(ok=True, status="done", command_id=cmd.command_id, physical_steps=2)

    def verify_episode(self) -> dict[str, Any]:
        return {"passed": self._last_passed, "score_100": 100.0 if self._last_passed else 0.0, "detail": "stub_ok"}


def _seed_llm_lineage(ws_dir: Path, source: str, *, origin: str = "llm_compile") -> None:
    log_path = ws_dir / "traces" / "llm_calls.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    prompt = "Synthesize closed-loop CaP policy."
    raw_resp = f"```python\n{source.strip()}\n```"
    rec = {
        "origin": origin,
        "status": "completed",
        "provider": "openai",
        "model": "gpt-test",
        "prompt": prompt,
        "prompt_chars": len(prompt),
        "raw_response": raw_resp,
        "response_chars": len(raw_resp),
        "extracted_source": source.strip(),
        "extracted_sha256": digest(source.strip()),
    }
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")


def test_sira_zhu_closed_loop_audit_behavioral_acceptance_and_hard_veto() -> None:
    """Closed-loop audit quantifies & demotes/blocks blind actuation and unverified completion drafts."""
    mounted = ("get_robot_state", "preview_motion", "move_arms", "set_gripper", "es_get_scene_summary")

    # 1. Closed-loop policy: preview_motion -> move_arms -> get_robot_state -> completed
    cl_trace = [
        {"step": 1, "action": "get_robot_state", "read_only": True, "state": "done"},
        {"step": 2, "action": "preview_motion", "read_only": True, "state": "done"},
        {"step": 3, "action": "move_arms", "read_only": False, "state": "done", "telemetry": {"phys_steps": 6}},
        {"step": 4, "action": "get_robot_state", "read_only": True, "state": "done"},
    ]
    cl_res = audit_closed_loop_execution(cl_trace, available_tools=mounted, return_value={"status": "completed"})
    assert cl_res["applicable"] is True
    assert cl_res["closed_loop_ok"] is True
    assert cl_res["preflight_coverage_ratio"] == 1.0
    assert cl_res["post_action_verification_calls"] == 1
    assert cl_res["violations"] == []

    # 2. Blind open-loop draft: zero preview_motion AND zero post-action state verification
    blind_trace = [
        {"step": 1, "action": "get_robot_state", "read_only": True, "state": "done"},
        {"step": 2, "action": "move_arms", "read_only": False, "state": "done", "telemetry": {"phys_steps": 6}},
        {"step": 3, "action": "set_gripper", "read_only": False, "state": "done", "telemetry": {"phys_steps": 2}},
    ]
    blind_res = audit_closed_loop_execution(blind_trace, available_tools=mounted, return_value={"status": "completed"})
    assert blind_res["closed_loop_ok"] is False
    assert "blind_motion_without_preflight" in blind_res["violations"]
    assert "completed_without_post_action_verification" in blind_res["violations"]

    # 3. evaluate_behavioral_acceptance ranks closed-loop candidate strictly above open-loop candidate
    cand_cl = {
        "ast_check": {"compliant": True},
        "attribution": {"layer": "none", "code": "passed"},
        "execution": {
            "task_passed": True,
            "mcp_trace": cl_trace,
            "available_tools": mounted,
            "return_value": {"status": "completed"},
            "verify_result": {"passed": True, "metrics": {"native_score_100": 100.0}},
        },
    }
    cand_blind = {
        "ast_check": {"compliant": True},
        "attribution": {"layer": "none", "code": "passed"},
        "execution": {
            "task_passed": True,
            "mcp_trace": blind_trace,
            "available_tools": mounted,
            "return_value": {"status": "completed"},
            "verify_result": {"passed": True, "metrics": {"native_score_100": 100.0}},
        },
    }
    ev_cl = evaluate_behavioral_acceptance(cand_cl)
    ev_blind = evaluate_behavioral_acceptance(cand_blind)
    assert ev_cl["closed_loop_satisfied"] is True
    assert ev_blind["closed_loop_satisfied"] is False
    assert tuple(ev_cl["rank_tuple"]) > tuple(ev_blind["rank_tuple"])

    # 4. Objective with require_closed_loop_verification=True vetoes open-loop draft & passes closed-loop draft
    obj_strict = Objective(hard_invariants=HardInvariants(require_closed_loop_verification=True))
    ev_blind_obj = ExecutionEvidence(
        evidence_id="e-blind", task_id="t", seed=0, split_kind="seen_dev", skill_sha256="a" * 64,
        task_passed=True, score_100=100.0, causal_digest=build_causal_episode_digest(blind_trace, available_tools=mounted, return_value={"status": "completed"}),
    )
    ev_cl_obj = ExecutionEvidence(
        evidence_id="e-cl", task_id="t", seed=0, split_kind="seen_dev", skill_sha256="b" * 64,
        task_passed=True, score_100=100.0, causal_digest=build_causal_episode_digest(cl_trace, available_tools=mounted, return_value={"status": "completed"}),
    )
    v_blind = obj_strict.evaluate([ev_blind_obj])
    v_cl = obj_strict.evaluate([ev_cl_obj])
    assert v_blind.satisfied is False and v_blind.hard_veto_passed is False
    assert any("blind_motion_without_preflight" in x for x in v_blind.hard_veto_violations)
    assert v_cl.satisfied is True and v_cl.hard_veto_passed is True

    # 5. Minimal-tool stub world (no preflight/postcheck tools mounted) is unaffected
    min_res = audit_closed_loop_execution([{"step": 1, "action": "custom_act", "read_only": False}], available_tools=("custom_act",), return_value={"status": "completed"})
    assert min_res["applicable"] is False and min_res["closed_loop_ok"] is True


def test_sira_zhu_multiseed_variation_envelope_and_strata_gate() -> None:
    """VariationEnvelope enforces multi-layout stratified verify_seeds and blocks partial promotion."""
    with pytest.raises(ValueError, match="seed_strata"):
        VariationEnvelope(dev_task_id="t", verify_seeds=(0, 1, 2, 3), seed_strata=("left", "right"))

    env = VariationEnvelope(
        dev_task_id="sort_blocks",
        dev_seed=0,
        verify_seeds=(0, 1, 2, 3),
        min_verify_seeds=4,
        seed_strata=("left_far", "center", "right_near", "cluttered"),
        split_kind="seen_dev",
    )
    obj = Objective(envelope=env, slos=OperationalSLOs(min_success_rate=1.0, min_mean_score_100=100.0))

    # Passing only 3 of 4 required seeds MUST NOT satisfy Objective
    batch_3 = [
        ExecutionEvidence(evidence_id=f"e{s}", task_id="sort_blocks", seed=s, split_kind="seen_dev", skill_sha256="a" * 64, task_passed=True, score_100=100.0)
        for s in (0, 1, 2)
    ]
    v3 = obj.evaluate(batch_3, required_verify_cases=("sort_blocks:0", "sort_blocks:1", "sort_blocks:2", "sort_blocks:3"))
    assert v3.satisfied is False
    assert any("insufficient_verified_seeds" in g for g in v3.slo_gaps)

    # Passing all 4 stratified seeds satisfies Objective
    batch_4 = [
        *batch_3,
        ExecutionEvidence(evidence_id="e3", task_id="sort_blocks", seed=3, split_kind="seen_dev", skill_sha256="a" * 64, task_passed=True, score_100=100.0),
    ]
    v4 = obj.evaluate(batch_4, required_verify_cases=("sort_blocks:0", "sort_blocks:1", "sort_blocks:2", "sort_blocks:3"))
    assert v4.satisfied is True and v4.passed_episodes == 4


def test_sira_yu6_ekb_io_contract_rendering_and_nested_skill_boundaries_and_attribution(tmp_path: Path) -> None:
    """Verify sira-yu6 Criteria 1 & 2: EKB callable I/O contract rendering + nested skill boundaries & fault attribution."""
    ws_dir = tmp_path / "ws_yu6"
    drv = _ClosedLoopStubDriver(fail_on_move_x=0.40)
    world = EmbodiedWorld(driver=drv, include_harness_tools=True)
    contract = world.discover_contract(force=True)
    policy_tools = world.policy_tools()
    kb = ExecutableKnowledgeBase(ws_dir)

    leaf_ok_src = (
        "def run_policy(mcp, params):\n"
        "    target = params.get('target_x', 0.15)\n"
        "    st = mcp.get_robot_state()\n"
        "    p = mcp.preview_motion(arm='arm', waypoints_xyz_m=[[target, 0.0, 0.25]])\n"
        "    if not p.get('ok'):\n"
        "        return {'status': 'paused_for_operator', 'summary': 'preview_failed'}\n"
        "    mcp.move_arms(waypoints_by_arm={'arm': [[target, 0.0, 0.25]]}, command_id='leaf_m1')\n"
        "    _ = mcp.get_robot_state()\n"
        "    return {'status': 'completed', 'moved_x': target, 'step_id': st.get('step_id')}\n"
    )
    mid_src = (
        "def run_policy(mcp, params):\n"
        "    sub = skills.invoke('atomic_reach', {'instruction': params.get('instruction', ''), 'target_x': params.get('target_x', 0.15)})\n"
        "    return {'status': 'completed', 'child_status': sub.get('status')}\n"
    )
    _seed_llm_lineage(ws_dir, leaf_ok_src)
    _seed_llm_lineage(ws_dir, mid_src)

    p1 = kb.promote_verified_skill_to_main(
        embodiment_id=contract.execution_authority, evidence_source=contract.evidence_source,
        mcp_tools_sha256=contract.mcp_tools_sha256, urdf_sha256=contract.urdf_sha256,
        task_id="atomic_reach", task_instruction="reach target waypoint with preflight and state check",
        policy_source=leaf_ok_src, verify_result={"passed": True, "detail": "reached_ok"},
        verified_seeds=(0, 1), min_verified_seeds=2, charter_satisfied=True, tools=policy_tools,
    )
    assert p1["promoted"] is True

    p2 = kb.promote_verified_skill_to_main(
        embodiment_id=contract.execution_authority, evidence_source=contract.evidence_source,
        mcp_tools_sha256=contract.mcp_tools_sha256, urdf_sha256=contract.urdf_sha256,
        task_id="composite_reach", task_instruction="composite reach calling atomic_reach sub-skill",
        policy_source=mid_src, verify_result={"passed": True, "detail": "composite_ok"},
        verified_seeds=(0, 1), min_verified_seeds=2, charter_satisfied=True, tools=policy_tools,
    )
    assert p2["promoted"] is True

    # Criterion 1: Prompt knowledge block renders exact callable signature, I/O keys, compat mode, & pre/post invariants
    sel = kb.select_prompt_knowledge(
        embodiment_id=contract.execution_authority, mcp_tools_sha256=contract.mcp_tools_sha256,
        evidence_source=contract.evidence_source, urdf_sha256=contract.urdf_sha256,
        current_task_id="long_horizon_reach", current_task_instruction="reach multiple waypoints in sequence",
        current_tools=policy_tools,
    )
    blk = sel["rendered_block"]
    assert "skills.invoke('atomic_reach', {'instruction': ..., 'target_x': ...})" in blk, blk
    assert "returns=`{status, moved_x, step_id, summary}`" in blk, blk
    assert "compat=exact" in blk, blk
    assert "preflight_checked" in blk and "post_action_verified" in blk, blk
    # Compatible additive extension tool list still marks skill compatible!
    ext_tools = [*policy_tools, {"name": "extra_readonly_sensor", "inputSchema": {"type": "object", "properties": {}}, "outputSchema": {"type": "object", "properties": {}}, "annotations": {"readOnlyHint": True}}]
    sel_ext = kb.select_prompt_knowledge(
        embodiment_id=contract.execution_authority, mcp_tools_sha256="different_sha_ext",
        evidence_source=contract.evidence_source, urdf_sha256=contract.urdf_sha256,
        current_task_id="long_horizon_reach", current_task_instruction="reach multiple waypoints in sequence",
        current_tools=ext_tools,
    )
    assert "compat=compatible_extension" in sel_ext["rendered_block"], sel_ext["rendered_block"]

    # Criterion 2A: Nested runtime execution records exact call boundaries, depth, sha256, version, & physical steps
    rt = GovernedRuntime(world, journal_path=ws_dir / "wal.sqlite", recordings_dir=ws_dir / "recordings", knowledge=kb)
    root_ok_src = (
        "def run_policy(mcp, params):\n"
        "    r = skills.invoke('composite_reach', {'instruction': params['instruction'], 'target_x': 0.20})\n"
        "    return {'status': 'completed', 'sub': r}\n"
    )
    ev_ok = rt.execute_episode(root_ok_src, task_id="long_horizon", seed=0)
    assert ev_ok.task_passed is True
    invs = ev_ok.causal_digest.get("skill_invocations") or []
    assert len(invs) == 2, invs
    by_name = {i["skill_name"]: i for i in invs}
    assert by_name["atomic_reach"]["caller_skill"] == "composite_reach"
    assert by_name["atomic_reach"]["depth"] == 2
    assert by_name["atomic_reach"]["physical_steps"] == 6
    assert by_name["atomic_reach"]["policy_version"] == p1["policy_version"]
    assert by_name["composite_reach"]["caller_skill"] == "root_policy"
    assert by_name["composite_reach"]["depth"] == 1
    assert by_name["composite_reach"]["physical_steps"] == 6

    # Criterion 2B: Fault inside nested sub-skill attributes fault_origin to callee sub_skill + version
    root_sub_fail_src = (
        "def run_policy(mcp, params):\n"
        "    r = skills.invoke('composite_reach', {'instruction': params['instruction'], 'target_x': 0.45})\n"
        "    return {'status': 'completed', 'sub': r}\n"
    )
    ev_sub_fail = rt.execute_episode(root_sub_fail_src, task_id="long_horizon", seed=1)
    assert ev_sub_fail.task_passed is False
    fo_sub = ev_sub_fail.attribution.get("fault_origin") or {}
    assert fo_sub.get("scope") == "sub_skill", ev_sub_fail.attribution
    assert fo_sub.get("skill_name") == "atomic_reach"
    assert fo_sub.get("caller_skill") == "composite_reach"
    assert fo_sub.get("depth") == 2
    assert fo_sub.get("policy_version") == p1["policy_version"]
    assert "[sub-skill `atomic_reach`@" in ev_sub_fail.attribution["summary"]

    # Criterion 2C: Sub-skill succeeds, outer caller fails -> fault_origin attributes to caller_policy!
    root_caller_fail_src = (
        "def run_policy(mcp, params):\n"
        "    _ = skills.invoke('atomic_reach', {'instruction': params['instruction'], 'target_x': 0.15})\n"
        "    raise ValueError('caller_post_composition_bug')\n"
    )
    ev_caller_fail = rt.execute_episode(root_caller_fail_src, task_id="long_horizon", seed=2)
    assert ev_caller_fail.task_passed is False
    fo_caller = ev_caller_fail.attribution.get("fault_origin") or {}
    assert fo_caller.get("scope") == "caller_policy", ev_caller_fail.attribution
    assert fo_caller["invoked_skills"][0]["skill_name"] == "atomic_reach"
    assert fo_caller["invoked_skills"][0]["ok"] is True
