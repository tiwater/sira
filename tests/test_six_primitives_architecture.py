"""Comprehensive unit & end-to-end verification of SIRA's Canonical Six-Primitive & Tri-Path Architecture.

Verifies:
  1. `Objective` (`HardInvariants` P0 > `OperationalSLOs` P1 > `VariationEnvelope` & `progress_rank`, `sira-sz3`)
  2. `EmbodiedWorld` (Plane 1-3 contract digest, dynamic post-reset spec sync & `frame_id`, SAM3 preflight, `sira-xmb`, `sira-qw9`, `sira-y4k`)
  3. `EvolutionEngine` (`UNIVERSAL_CAP_SYSTEM_PROMPT`, honest write-tool step budget note, Path-2 immediate circuit-breaker, `sira-1vv`)
  4. `ExecutableKnowledge` (`.sira_facts_index.json` + legacy `.trax_*` alias, `ExecutableSkill` contract gating)
  5. `GovernedRuntime` (`0`-LLM AST + SQLite WAL kernel, privilege-free `params`, dry-run vs actuation refusals, Path-0 reconciliation)
  6. `ExecutionEvidence` & `TriPathRouter` (Path 0 / Path 1 / Path 2 / Split Quarantine / Objective Satisfied)
  7. `tools/check_arch.py` (`ALLOWED_SIRA_CORE_MODULES` + per-file & total `src/sira/` LOC ceilings, `sira-jn0`)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pytest

from benchmarks.drivers.robocoliseum_driver import RoboColiseumDriver
from sira import (
    AuditTraceStore,
    EmbodiedWorld,
    EvolutionEngine,
    ExecutableKnowledge,
    ExecutionEvidence,
    GovernedRuntime,
    HardInvariants,
    Objective,
    OperationalSLOs,
    PATH_0_RUNTIME_RESOLUTION,
    PATH_1_POLICY_EVOLUTION,
    PATH_2_SYSTEM_DIAGNOSIS,
    PATH_OBJECTIVE_SATISFIED,
    PATH_QUARANTINED_EVAL,
    TriPathRouter,
    VariationEnvelope,
)
from sira.attribution import classify_mcp_execution
from sira.canonical_mcp_host import SiraCanonicalMcpHost
from sira.evidencescene_bridge import CalibratedRGBDFrame, SiraEvidenceSceneBridge
from sira.mcp_protocol import McpClient
from sira.robot_driver import ActuatorCommand, ActuatorReceipt, EmbodimentSpec, RawSensorBundle
from sira.universal_prompt import UNIVERSAL_CAP_SYSTEM_PROMPT
import tools.check_arch as check_arch


class _MiniArmDriver:
    """Minimal task-neutral 5-method Plane-1 driver for Six-Primitive contract tests."""

    def __init__(self, *, dynamic_torso_on_reset: bool = False, fail_unknown_once: bool = False) -> None:
        self._dynamic_torso = dynamic_torso_on_reset
        self._fail_unknown_once = fail_unknown_once
        self._unknown_emitted = False
        self._has_torso = False
        self._pos = [0.25, 0.0, 0.20]
        self._steps = 0
        self._instruction = "Move to target"
        self._ledger: dict[str, ActuatorReceipt] = {}
        self.seen_reset_seeds: list[int] = []

    def get_embodiment_spec(self) -> EmbodimentSpec:
        return EmbodimentSpec(
            embodiment_id="mini_arm",
            frame_id="arm_base",
            arms=("arm",),
            arm_dof=6,
            has_torso=self._has_torso,
            workspace_bounds_m={"x": (0.05, 0.60), "y": (-0.40, 0.40), "z": (0.0, 0.60)},
            evidence_source="fixture",
        )

    def get_episode_identity(self) -> tuple[str, int] | None:
        return getattr(self, "_confirmed_episode", None)

    def reset(self, task_id: str, seed: int = 0) -> str:
        self._task_id = str(task_id)
        self._seed = int(seed)
        self._confirmed_episode = (str(task_id), int(seed))
        self.seen_reset_seeds.append(int(seed))
        if self._dynamic_torso:
            self._has_torso = True
        self._pos = [0.25, 0.0, 0.20]
        self._steps = 0
        self._unknown_emitted = False
        self._ledger.clear()
        goal_x = 0.35 + 0.05 * (int(seed) % 2)
        self._goal_x = goal_x
        self._instruction = f"Reach x={goal_x:.2f}"
        return self._instruction

    def read_raw_sensors(self) -> RawSensorBundle:
        h, w = 32, 40
        rgb = np.full((h, w, 3), 140, dtype=np.uint8)
        dep = np.full((h, w), 0.70, dtype=np.float32)
        K = np.array([[50.0, 0.0, 20.0], [0.0, 50.0, 16.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        T_wc = np.array(
            [[0.0, -1.0, 0.0, 0.30], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.70], [0.0, 0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        frame = CalibratedRGBDFrame(
            camera_id="main",
            rgb_u8=rgb,
            depth_m=dep,
            intrinsics_3x3=K,
            world_from_camera_4x4=T_wc,
            far_plane_is_free_space=False,
        )
        return RawSensorBundle(
            instruction=self._instruction,
            step_id=self._steps,
            remaining_steps=max(0, 48 - self._steps),
            eef_poses_by_arm={"arm": {"xyz_m": list(self._pos), "yaw_rad": 0.0}},
            gripper_widths_by_arm={"arm": 0.04},
            frames=(frame,),
        )

    def step_actuators(self, cmd: ActuatorCommand) -> ActuatorReceipt:
        if cmd.kind == "preview_motion":
            wps = cmd.payload.get("waypoints_xyz_m") or ()
            for wp in wps:
                if float(wp[0]) > 0.60 or float(wp[0]) < 0.05:
                    return ActuatorReceipt(False, "limit_refusal", violated_limit="x_out_of_bounds", physical_steps=0)
            return ActuatorReceipt(True, "ok", physical_steps=0)
        if cmd.kind == "move_arms":
            wps = (cmd.payload.get("waypoints_by_arm") or {}).get("arm") or ()
            for wp in wps:
                if float(wp[0]) > 0.60 or float(wp[0]) < 0.05:
                    rec = ActuatorReceipt(False, "limit_refusal", cmd.command_id, violated_limit="x_out_of_bounds", physical_steps=0)
                    if cmd.command_id:
                        self._ledger[cmd.command_id] = rec
                    return rec
            if self._fail_unknown_once and not self._unknown_emitted:
                self._unknown_emitted = True
                if wps:
                    self._pos = [float(wps[-1][0]), float(wps[-1][1]), float(wps[-1][2])]
                self._steps += 4
                settled = ActuatorReceipt(True, "done", cmd.command_id, physical_steps=4)
                if cmd.command_id:
                    self._ledger[cmd.command_id] = settled
                return ActuatorReceipt(False, "unknown", cmd.command_id, physical_steps=0)
            if wps:
                self._pos = [float(wps[-1][0]), float(wps[-1][1]), float(wps[-1][2])]
            self._steps += 4
            rec = ActuatorReceipt(True, "done", cmd.command_id, physical_steps=4)
            if cmd.command_id:
                self._ledger[cmd.command_id] = rec
            return rec
        if cmd.kind == "set_body":
            self._steps += 1
            return ActuatorReceipt(True, "done", cmd.command_id, physical_steps=1)
        if cmd.kind == "hold":
            n = max(1, int(cmd.payload.get("steps", 1)))
            self._steps += n
            return ActuatorReceipt(True, "done", cmd.command_id, physical_steps=n)
        return ActuatorReceipt(True, "done", cmd.command_id, physical_steps=1)

    def query_command_status(self, command_id: str) -> dict[str, Any]:
        rec = self._ledger.get(command_id)
        if rec is None:
            return {"command_id": command_id, "found": False, "status": "not_found"}
        return {**rec.to_dict(), "command_id": command_id, "found": True}

    def verify_episode(self) -> dict[str, Any]:
        err = abs(self._pos[0] - getattr(self, "_goal_x", 0.35))
        passed = err <= 0.02
        return {"passed": passed, "evidence_source": "fixture", "metrics": {"x_err_m": round(err, 4)}}


def test_objective_lexicographic_vetoes_and_dry_run_progress_ranking() -> None:
    """Primitive 1 (`Objective`) & sira-sz3: P0 vetoes override P1 scores; dry-run preview refusals never penalize rank."""
    obj = Objective(
        charter_id="test-charter",
        hard_invariants=HardInvariants(),
        slos=OperationalSLOs(min_success_rate=1.0, max_p95_call_ms=50.0),
        envelope=VariationEnvelope(dev_task_id="reach", dev_seed=0, split_kind="seen_dev"),
    )

    # Manual edit cannot satisfy Objective even with score=100
    ev_pass = ExecutionEvidence(
        evidence_id="ev1",
        task_id="reach",
        seed=0,
        split_kind="seen_dev",
        skill_sha256="abc",
        task_passed=True,
        score_100=100.0,
        physical_steps=8,
        non_readonly_calls=2,
        p95_call_ms=10.0,
    )
    v_manual = obj.evaluate([ev_pass], author_origin="manual_edit")
    assert not v_manual.satisfied and "manual_edit_promotion_forbidden" in v_manual.hard_veto_violations

    # sira-sz3: A policy that ran 6 preview_motion dry-run refusals AND physically actuated (8 steps)
    # MUST rank strictly ahead of a 0-step read-only stub with 0 dry-run refusals!
    ev_stub = ExecutionEvidence(
        evidence_id="ev_stub",
        task_id="reach",
        seed=0,
        split_kind="seen_dev",
        skill_sha256="stub",
        task_passed=False,
        score_100=10.0,
        physical_steps=0,
        non_readonly_calls=0,
    )
    ev_active_with_previews = ExecutionEvidence(
        evidence_id="ev_active",
        task_id="reach",
        seed=0,
        split_kind="seen_dev",
        skill_sha256="act",
        task_passed=False,
        score_100=10.0,
        physical_steps=8,
        non_readonly_calls=2,
        dry_run_refusals=tuple({"tool": "preview_motion", "violated_limit": "ik"} for _ in range(6)),
    )
    v_stub = obj.evaluate([ev_stub], iter_index=0)
    v_active = obj.evaluate([ev_active_with_previews], iter_index=1)
    assert v_active.total_dry_run_refusals == 6 and v_active.total_actuation_refusals == 0
    assert v_active.progress_rank > v_stub.progress_rank


def test_embodied_world_spec_sync_frame_id_sam3_probe_and_simpler_backdrop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Primitive 2 (`EmbodiedWorld`) & sira-xmb, sira-qw9, sira-y4k."""
    # 1. sira-xmb: RoboColiseumDriver pre-reset exposes static G2 torso + head capabilities
    rc_drv = RoboColiseumDriver()
    rc_spec = rc_drv.get_embodiment_spec()
    assert rc_spec.has_torso is True and rc_spec.has_head is True
    rc_tools = {t["name"] for t in SiraCanonicalMcpHost(rc_drv).build_mcp_server().list_tools_dicts()}
    assert "set_body" in rc_tools

    # 2. sira-xmb: Dynamic spec change on reset updates live MCP tools (`set_body`) AND aligns `es_bridge.frame_id`
    drv = _MiniArmDriver(dynamic_torso_on_reset=True)
    bridge = SiraEvidenceSceneBridge()
    try:
        world = EmbodiedWorld(driver=drv, es_bridge=bridge, include_harness_tools=True)
        assert "set_body" not in world.policy_tool_names()
        world.reset_episode("reach", seed=0)
        assert "set_body" in world.policy_tool_names()
        assert bridge.frame_id == "arm_base"
        _, resp, _ = world.mcp_client.rpc("tools/call", {"name": "es_get_scene_summary", "arguments": {}})
        summary = resp["result"]["structuredContent"]
        assert summary["frame_id"] == "arm_base"
    finally:
        bridge.close()

    # 3. sira-qw9: Fake SAM3ConceptSegmenter without torch/Sam3Model reports unavailable instead of crashing mid-episode
    SAM3Stub = type("SAM3ConceptSegmenter", (), {"_model": None})
    import importlib.util as _ilu

    orig_find = _ilu.find_spec
    monkeypatch.setattr(_ilu, "find_spec", lambda name, *a, **kw: None if name == "torch" else orig_find(name, *a, **kw))
    b_sam = SiraEvidenceSceneBridge(concept_segmenter=SAM3Stub())
    try:
        assert b_sam.concept_segmenter_available is False
        assert b_sam.concept_segmenter_error is not None and "torch" in b_sam.concept_segmenter_error
    finally:
        b_sam.close()


def test_governed_runtime_privilege_isolation_dry_run_refusals_and_path0_reconciliation(tmp_path: Path) -> None:
    """Primitive 5 (`GovernedRuntime`): zero task_id/seed leakage, dry-run refusal split, and Path-0 unknown reconciliation."""
    drv = _MiniArmDriver(fail_unknown_once=True)
    world = EmbodiedWorld(driver=drv, include_harness_tools=False)
    runtime = GovernedRuntime(
        world,
        journal_path=tmp_path / "wal.sqlite",
        recordings_dir=tmp_path / "recordings",
    )

    # Policy inspects `params` (verifying zero task_id/seed privilege leak), runs dry-run preview_motion out-of-bounds,
    # then dispatches move_arms which returns `unknown` once, and reconciles via query_command_status!
    policy_src = """
def run_policy(mcp, params):
    if "task_id" in params or "seed" in params:
        return {"status": "failed", "summary": "privilege_leak"}
    st = mcp.get_robot_state()
    goal_x = float(st["instruction"].split("=")[-1])
    prev_bad = mcp.preview_motion(arm="arm", waypoints_xyz_m=[[0.95, 0.0, 0.20]])
    res = mcp.move_arms(waypoints_by_arm={"arm": [[goal_x, 0.0, 0.20]]}, command_id="cmd-1")
    if res["status"] == "unknown":
        rec = mcp.query_command_status(command_id="cmd-1")
        if not rec["ok"]:
            return {"status": "failed", "summary": "reconcile_failed"}
    mcp.hold(steps=1, command_id="cmd-hold")
    return {"status": "completed", "summary": str(prev_bad["status"])}
"""
    ev = runtime.execute_episode(policy_src, task_id="secret_task_name", seed=1, split_kind="unseen_blind")
    assert ev.task_passed is True, ev.to_dict()
    assert len(ev.dry_run_refusals) == 1
    assert len(ev.actuation_refusals) == 0
    assert ev.unreconciled_unknown is False
    assert ev.physical_steps == 5


def test_post_dispatch_sensor_failure_requires_terminal_driver_receipt(tmp_path, monkeypatch):
    from sira.journal import Journal
    from sira.sandbox import GovernedMcpProxy

    driver = _MiniArmDriver()
    driver.reset("reach", seed=0)
    world = EmbodiedWorld(driver=driver)
    db = tmp_path / "dispatch.sqlite"

    def new_proxy():
        return GovernedMcpProxy(world.mcp_client, world.policy_tools(), journal_path=db, run_tag="fixture",
                                block_actuation_on_pending_unknown=True)

    proxy = new_proxy()
    move = {"waypoints_by_arm": {"arm": [[0.35, 0.0, 0.2]]}, "command_id": "motion"}

    def sensor_error():
        raise OSError("fixture observation failed")

    with monkeypatch.context() as m:
        m.setattr(driver, "read_raw_sensors", sensor_error)
        with pytest.raises(RuntimeError, match="fixture observation failed"):
            proxy.move_arms(**move)
    assert driver._steps == 4 and proxy.pending_unknown
    with Journal(db) as journal:
        assert journal.lookup("fixture::motion") == (True, None)
    assert proxy.hold(steps=1)["status"] == "reconciliation_required"

    # A restart with the original intent must reconcile against the wire id.
    proxy = new_proxy()
    assert proxy.hold(steps=1)["status"] == "reconciliation_required"
    assert proxy.move_arms(**move)["status"] == "reconciliation_required"
    assert proxy.pending_unknown_command_id == "motion" and driver._steps == 4
    for reply in ({"status": "ok", "ledger_state": "running"},
                  {"command_id": "motion", "status": "ok", "ledger_state": "running"},
                  {"command_id": "motion", "status": "ok", "ledger": {"status": "in_flight"}},
                  {"command_id": "motion", "status": "done", "requires_reconciliation": True},
                  {"command_id": "motion", "status": "not_found"},
                  {"command_id": "other", "status": "done"},
                  {"command_id": "motion", "found": False, "status": "done"}):
        with monkeypatch.context() as m:
            m.setattr(driver, "query_command_status", lambda _cid: reply)
            proxy.query_command_status(command_id="motion")
        assert proxy.pending_unknown and proxy.hold(steps=1)["status"] == "reconciliation_required"
    resolved = proxy.query_command_status(command_id="motion")
    assert resolved["status"] == "done" and not proxy.pending_unknown
    with Journal(db) as journal:
        assert journal.lookup("fixture::motion") == (True, resolved)
    proxy.move_arms(**move)
    assert driver._steps == 4
    proxy.hold(steps=1)
    assert driver._steps == 5


def test_tri_path_router_and_evolution_engine_path2_circuit_breaker_and_sira_1vv(tmp_path: Path) -> None:
    """Primitives 3, 4, 6 (`EvolutionEngine`, `ExecutableKnowledge`, `TriPathRouter`) & sira-1vv."""
    # 1. sira-1vv: Honest budget note after read-only probe + zero_actuation_self_block on <100 step budgets
    ro_tools = [
        {"name": "get_robot_state", "annotations": {"readOnlyHint": True}},
        {"name": "move_arms", "annotations": {"readOnlyHint": False}},
    ]
    ro_trace = [
        {"tool": "get_robot_state", "result_preview": json.dumps({"remaining_steps": 48, "instruction": "reach"})}
    ]
    note, _ = EvolutionEngine._format_empirical_budget_note([ro_trace], ro_tools)
    assert "NEVER abort with 0 actuation steps" in note

    world_1vv = EmbodiedWorld(driver=_MiniArmDriver(), include_harness_tools=True)
    rt_1vv = GovernedRuntime(world_1vv, journal_path=tmp_path / "wal_1vv.sqlite")
    ev_1vv = rt_1vv.execute_episode(
        'def run_policy(mcp, params):\n'
        '    mcp.get_robot_state()\n'
        '    return {"status": "paused_for_operator", "summary": "budget too tight"}\n',
        task_id="reach",
        seed=0,
        split_kind="seen_dev",
    )
    assert ev_1vv.attribution["layer"] == "policy"
    assert ev_1vv.attribution["code"] == "zero_actuation_self_block"

    # 2. Quarantined split cannot run Stage-1 evolution and routes to PATH_QUARANTINED_EVAL
    router = TriPathRouter()
    q_obj = Objective(envelope=VariationEnvelope(split_kind="unseen_blind"))
    q_ev = ExecutionEvidence(evidence_id="q1", task_id="t", seed=0, split_kind="unseen_blind", skill_sha256="x")
    q_route = router.route([q_ev], q_obj.evaluate([q_ev]), q_obj)
    assert q_route.path == PATH_QUARANTINED_EVAL and not q_route.allow_code_evolution

    # 3. Path 0 routes operator clarification without code edits
    dev_obj = Objective(
        slos=OperationalSLOs(max_explore_rounds=0, max_evolution_iters=4),
        envelope=VariationEnvelope(dev_task_id="reach", dev_seed=0, split_kind="seen_dev"),
    )
    p0_ev = ExecutionEvidence(
        evidence_id="p0",
        task_id="reach",
        seed=0,
        split_kind="seen_dev",
        skill_sha256="x",
        attribution={"layer": "operator", "code": "operator_clarification_requested", "auto_repair_eligible": False},
        return_value={"status": "clarification_required"},
    )
    p0_route = router.route([p0_ev], dev_obj.evaluate([p0_ev]), dev_obj)
    assert p0_route.path == PATH_0_RUNTIME_RESOLUTION and p0_route.halt_evolution_loop

    # 4. Path 2 immediate circuit-breaker inside EvolutionEngine when perception/infra faults!
    class _BrokenResetDriver(_MiniArmDriver):
        def reset(self, task_id: str, seed: int = 0) -> str:
            if len(self.seen_reset_seeds) >= 1:
                raise RuntimeError("Simulated camera bus disconnect")
            return super().reset(task_id, seed)

    ws_p2 = tmp_path / "ws_path2"
    kb_p2 = ExecutableKnowledge(ws_p2)
    world_p2 = EmbodiedWorld(driver=_BrokenResetDriver(), include_harness_tools=True)
    rt_p2 = GovernedRuntime(world_p2, journal_path=ws_p2 / "runtime" / "wal.sqlite", recordings_dir=ws_p2 / "recordings", knowledge=kb_p2)
    llm_calls_p2: list[str] = []

    def _p2_llm(prompt: str) -> dict[str, Any]:
        assert UNIVERSAL_CAP_SYSTEM_PROMPT.splitlines()[0] in prompt
        code = 'def run_policy(mcp, params):\n    return {"status": "completed", "summary": "noop"}\n'
        llm_calls_p2.append(code)
        return {"source": code, "raw_output": code, "model": "mock"}

    evo_p2 = EvolutionEngine(
        objective=dev_obj,
        world=world_p2,
        knowledge=kb_p2,
        runtime=rt_p2,
        router=router,
        traces=AuditTraceStore(ws_p2),
        llm_fn=_p2_llm,
    )
    out_p2 = evo_p2.evolve()
    assert out_p2.converged is False
    assert out_p2.route.path == PATH_2_SYSTEM_DIAGNOSIS
    # Circuit-breaker MUST stop after iter_0 (1 LLM call total instead of burning all 4 iterations!)
    assert out_p2.iterations_count == 1 and len(llm_calls_p2) == 1
    assert out_p2.system_diagnosis_path is not None and Path(out_p2.system_diagnosis_path).is_file()

    # 5. Full Stage-1 Path-1 repair -> PATH_OBJECTIVE_SATISFIED -> EKB main promotion + .sira_facts_index.json
    ws_ok = tmp_path / "ws_converge"
    kb_ok = ExecutableKnowledge(ws_ok)
    drv_ok = _MiniArmDriver()
    world_ok = EmbodiedWorld(driver=drv_ok, include_harness_tools=True)
    rt_ok = GovernedRuntime(world_ok, journal_path=ws_ok / "runtime" / "wal.sqlite", recordings_dir=ws_ok / "recordings", knowledge=kb_ok)
    obj_ok = Objective(
        slos=OperationalSLOs(max_explore_rounds=1, max_evolution_iters=3),
        envelope=VariationEnvelope(dev_task_id="reach", dev_seed=0, verify_seeds=(0, 1), split_kind="seen_dev"),
    )
    drafts = [
        'def run_probe(mcp):\n    return mcp.get_robot_state()\n',
        'def run_policy(mcp, params):\n    mcp.move_arms(waypoints_by_arm={"arm": [[0.35, 0.0, 0.20]]})\n    return {"status": "completed"}\n',
        'def run_policy(mcp, params):\n    gx = float(mcp.get_robot_state()["instruction"].split("=")[-1])\n    mcp.move_arms(waypoints_by_arm={"arm": [[gx, 0.0, 0.20]]})\n    return {"status": "completed"}\n',
    ]
    call_idx = {"i": 0}

    def _ok_llm(_prompt: str) -> dict[str, Any]:
        c = drafts[min(call_idx["i"], len(drafts) - 1)]
        call_idx["i"] += 1
        return {"source": c, "raw_output": c, "model": "mock"}

    evo_ok = EvolutionEngine(
        objective=obj_ok,
        world=world_ok,
        knowledge=kb_ok,
        runtime=rt_ok,
        router=router,
        traces=AuditTraceStore(ws_ok),
        llm_fn=_ok_llm,
    )
    out_ok = evo_ok.evolve()
    assert out_ok.converged is True
    assert out_ok.route.path == PATH_OBJECTIVE_SATISFIED
    assert out_ok.iteration_summaries[0]["route_path"] == PATH_1_POLICY_EVOLUTION
    assert out_ok.iteration_summaries[0]["promotion"]["stage"] == "blocked_regression"
    assert out_ok.promoted_skill is not None and out_ok.promoted_skill["policy_version"] == "policy/v0.1.0"
    assert (ws_ok / "knowledge" / ".sira_facts_index.json").is_file()
    assert kb_ok.read_text_file(".trax_facts_index.json") != ""


def test_sira_jn0_check_arch_enforces_core_allowlist_and_loc_ceilings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """sira-jn0: An unapproved module fails check_arch; exceeding a per-file LOC ceiling raises a non-blocking advisory."""
    fake_sira = tmp_path / "src" / "sira"
    fake_sira.mkdir(parents=True)
    (fake_sira / "rogue_unapproved_patch.py").write_text("x = 1\n", encoding="utf-8")
    (fake_sira / "objective.py").write_text("x = 1\n" * 400, encoding="utf-8")

    monkeypatch.setattr(check_arch, "SIRA_SRC", fake_sira)
    monkeypatch.setattr(check_arch, "BENCHMARKS_DIR", tmp_path / "no_bench")
    monkeypatch.setattr(check_arch, "DRIVERS_DIR", tmp_path / "no_drivers")
    monkeypatch.setattr(check_arch, "LEGACY_SIRA_VISION_RATCHETS", {})

    errors: list[str] = []
    advisories: list[str] = []
    check_arch._check_two_phase_cap_gates(errors, advisories)
    assert any("[sira-core-allowlist]" in e and "rogue_unapproved_patch.py" in e for e in errors), errors
    assert any("[sira-core-file-loc]" in e and "objective.py" in e for e in advisories), advisories
    assert not any("[sira-core-file-loc]" in e for e in errors), errors


def test_arch_review_wt_iz2x7stwce9h_six_adversarial_gates(tmp_path: Path) -> None:
    """Adversarial regression suite covering all 6 findings from arch review wt_iz2x7stwce9h."""
    import subprocess
    from sira.mcp_protocol import McpServer, McpToolSpec
    from tools import run_cap_workspace as runner

    # --- Case 1: Post-reset URDF drift before any actuation ---
    class _DriftingUrdfDriver(_MiniArmDriver):
        def __init__(self) -> None:
            super().__init__()
            self._urdf = "<robot name='v1'/>"

        def get_embodiment_spec(self) -> EmbodimentSpec:
            base = super().get_embodiment_spec()
            return EmbodimentSpec(
                embodiment_id=base.embodiment_id,
                frame_id=base.frame_id,
                arms=base.arms,
                arm_dof=base.arm_dof,
                urdf_xml=self._urdf,
                evidence_source=base.evidence_source,
            )

        def reset(self, task_id: str, seed: int = 0) -> str:
            if len(self.seen_reset_seeds) >= 1:
                self._urdf = "<robot name='v2_drifted_after_reset'/>"
            return super().reset(task_id, seed)

    drift_drv = _DriftingUrdfDriver()
    drift_drv.reset("reach", 0)
    drift_world = EmbodiedWorld(driver=drift_drv, include_harness_tools=False)
    frozen_contract = drift_world.discover_contract(force=True)
    drift_rt = GovernedRuntime(drift_world, journal_path=tmp_path / "drift.sqlite")
    ev_drift = drift_rt.execute_episode(
        'def run_policy(mcp, params):\n'
        '    mcp.move_arms(waypoints_by_arm={"arm": [[0.35, 0.0, 0.20]]})\n'
        '    return {"status": "completed"}\n',
        task_id="reach",
        seed=1,
        split_kind="unseen_blind",
        expected_contract=frozen_contract,
        require_episode_identity=True,
    )
    assert ev_drift.task_passed is False and ev_drift.infra_failure is True
    assert ev_drift.attribution["code"] == "post_reset_contract_drift"
    assert ev_drift.total_calls == 0 and ev_drift.physical_steps == 0

    # --- Case 2 & 3: Blocked spatial read then motion + Two distinct command IDs vs redelivery ---
    srv = McpServer("adv-host", "0.4.0", embodiment_meta={"evidence_source": "fixture"})
    srv.register_tool(
        McpToolSpec(
            name="es_check_clearance",
            description="Read-only spatial clearance gate.",
            input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            output_schema={
                "type": "object",
                "additionalProperties": False,
                "properties": {"status": {"type": "string"}, "decision": {"type": "string"}, "cursor": {"type": "object"}},
            },
            read_only=True,
            idempotent=True,
        ),
        lambda _a: {"status": "blocked", "decision": "blocked", "cursor": {"epoch": 1, "revision": 2}},
    )
    srv.register_tool(
        McpToolSpec(
            name="dispense_shot",
            description="Non-idempotent physical actuation primitive.",
            input_schema={
                "type": "object",
                "properties": {"slot": {"type": "integer"}, "command_id": {"type": "string"}},
                "additionalProperties": False,
            },
            output_schema={
                "type": "object",
                "additionalProperties": False,
                "properties": {"status": {"type": "string"}, "physical_steps": {"type": "integer"}, "command_id": {"type": "string"}},
            },
            read_only=False,
            idempotent=False,
        ),
        lambda a: {"status": "ok", "physical_steps": 1, "command_id": str(a.get("command_id") or "")},
    )
    srv.register_tool(
        McpToolSpec(
            name="verify_task",
            description="Harness verifier.",
            input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            output_schema={"type": "object", "additionalProperties": False, "properties": {"passed": {"type": "boolean"}}},
            read_only=True,
            idempotent=True,
        ),
        lambda _a: {"passed": True},
    )
    adv_world = EmbodiedWorld(server=srv)
    adv_rt = GovernedRuntime(adv_world, journal_path=tmp_path / "adv.sqlite")

    # 2a. Blocked spatial read -> physical actuation produces (1 non_readonly, 1 step, 1 cursor, acted_after_perception_block=True)
    ev_blk = adv_rt.execute_episode(
        'def run_policy(mcp, params):\n'
        '    mcp.es_check_clearance()\n'
        '    mcp.dispense_shot(slot=1, command_id="c1")\n'
        '    return {"status": "completed"}\n',
        task_id="t",
        seed=0,
        reset_before_exec=False,
    )
    assert ev_blk.non_readonly_calls == 1
    assert ev_blk.physical_steps == 1
    assert len(ev_blk.spatial_cursors) == 1
    assert ev_blk.acted_after_perception_block is True
    assert ev_blk.task_passed is False

    # 2b. verify_after_exec=False explicitly marks status="unverified" and task_passed=False
    ev_unv = adv_rt.execute_episode(
        'def run_policy(mcp, params):\n    return {"status": "completed"}\n',
        task_id="t",
        seed=0,
        reset_before_exec=False,
        verify_after_exec=False,
    )
    assert ev_unv.task_passed is False and ev_unv.verifier_result.get("status") == "unverified"

    # 3a. Two distinct command_ids on a non-idempotent primitive -> duplicate_non_idempotent_count == 0
    ev_two_ids = adv_rt.execute_episode(
        'def run_policy(mcp, params):\n'
        '    mcp.dispense_shot(slot=1, command_id="shot-1")\n'
        '    mcp.dispense_shot(slot=2, command_id="shot-2")\n'
        '    return {"status": "completed"}\n',
        task_id="t",
        seed=0,
        reset_before_exec=False,
    )
    assert ev_two_ids.duplicate_non_idempotent_count == 0 and ev_two_ids.task_passed is True

    # 3b. Redelivering the SAME command_id on a non-idempotent primitive -> duplicate_non_idempotent_count == 1
    ev_redeliv = adv_rt.execute_episode(
        'def run_policy(mcp, params):\n'
        '    mcp.dispense_shot(slot=1, command_id="shot-dup")\n'
        '    mcp.dispense_shot(slot=1, command_id="shot-dup")\n'
        '    return {"status": "completed"}\n',
        task_id="t",
        seed=0,
        reset_before_exec=False,
    )
    assert ev_redeliv.duplicate_non_idempotent_count == 1 and ev_redeliv.task_passed is False

    # --- Case 4: P95 SLO failure leaves EKB main & tags untouched + raw resume lineage rejected ---
    ws_slo = tmp_path / "ws_slo"
    kb_slo = ExecutableKnowledge(ws_slo)
    world_slo = EmbodiedWorld(driver=_MiniArmDriver(), include_harness_tools=True)
    rt_slo = GovernedRuntime(world_slo, journal_path=ws_slo / "runtime" / "wal.sqlite", knowledge=kb_slo)
    slo_obj = Objective(
        slos=OperationalSLOs(max_explore_rounds=0, max_evolution_iters=1, max_p95_call_ms=0.00001),
        envelope=VariationEnvelope(dev_task_id="reach", dev_seed=0, verify_seeds=(0,), split_kind="seen_dev"),
    )
    good_code = (
        'def run_policy(mcp, params):\n'
        '    gx = float(mcp.get_robot_state()["instruction"].split("=")[-1])\n'
        '    mcp.move_arms(waypoints_by_arm={"arm": [[gx, 0.0, 0.20]]})\n'
        '    return {"status": "completed"}\n'
    )
    evo_slo = EvolutionEngine(
        objective=slo_obj,
        world=world_slo,
        knowledge=kb_slo,
        runtime=rt_slo,
        traces=AuditTraceStore(ws_slo),
        llm_fn=lambda _p: {"source": good_code, "raw_output": good_code, "model": "mock"},
    )
    out_slo = evo_slo.evolve()
    assert out_slo.converged is False
    assert out_slo.iteration_summaries[0]["promotion"]["promoted"] is False
    assert out_slo.iteration_summaries[0]["promotion"]["stage"] == "blocked_slo"
    tags = subprocess.check_output(["git", "-C", str(ws_slo / "knowledge"), "tag", "-l"], text=True).strip()
    assert tags == ""

    # Raw unverified resume_policy_source without traces/llm_calls.jsonl lineage is rejected at promotion
    ws_raw = tmp_path / "ws_raw_resume"
    kb_raw = ExecutableKnowledge(ws_raw)
    world_raw = EmbodiedWorld(driver=_MiniArmDriver(), include_harness_tools=True)
    rt_raw = GovernedRuntime(world_raw, journal_path=ws_raw / "runtime" / "wal.sqlite", knowledge=kb_raw)
    raw_obj = Objective(
        slos=OperationalSLOs(max_explore_rounds=0, max_evolution_iters=1),
        envelope=VariationEnvelope(dev_task_id="reach", dev_seed=0, verify_seeds=(0,), split_kind="seen_dev"),
    )
    evo_raw = EvolutionEngine(
        objective=raw_obj,
        world=world_raw,
        knowledge=kb_raw,
        runtime=rt_raw,
        traces=AuditTraceStore(ws_raw),
        llm_fn=lambda _p: {"source": good_code, "raw_output": good_code, "model": "mock"},
    )
    with pytest.raises(TypeError, match="resume_policy_source"):
        evo_raw.evolve(resume_policy_source=good_code)
    assert not list((ws_raw / "recordings").glob("sira-evidence-*.json"))

    # --- Case 5: Mixed split in EITHER order triggers PATH_QUARANTINED_EVAL ---
    router = TriPathRouter()
    seen_ev = ExecutionEvidence(evidence_id="s", task_id="t", seed=0, split_kind="seen_dev", skill_sha256="x")
    blind_ev = ExecutionEvidence(evidence_id="b", task_id="t", seed=1, split_kind="unseen_blind", skill_sha256="x")
    mix_obj = Objective(envelope=VariationEnvelope(split_kind="seen_dev"))
    assert router.route([seen_ev, blind_ev], mix_obj.evaluate([seen_ev, blind_ev]), mix_obj).path == PATH_QUARANTINED_EVAL
    assert router.route([blind_ev, seen_ev], mix_obj.evaluate([blind_ev, seen_ev]), mix_obj).path == PATH_QUARANTINED_EVAL

    # --- Case 6: Partial Gate-2 infra fault stops immediately before next reset + corrupt exposure raises ---
    class _MidGate2FailDriver(_MiniArmDriver):
        def reset(self, task_id: str, seed: int = 0) -> str:
            if int(seed) == 1:
                raise RuntimeError("Seed 1 transport dropped")
            return super().reset(task_id, seed)

    ws_g2 = tmp_path / "ws_g2_break"
    kb_g2 = ExecutableKnowledge(ws_g2)
    drv_g2 = _MidGate2FailDriver()
    world_g2 = EmbodiedWorld(driver=drv_g2, include_harness_tools=True)
    rt_g2 = GovernedRuntime(world_g2, journal_path=ws_g2 / "runtime" / "wal.sqlite", knowledge=kb_g2)
    g2_obj = Objective(
        slos=OperationalSLOs(max_explore_rounds=0, max_evolution_iters=3),
        envelope=VariationEnvelope(
            dev_task_id="reach",
            dev_seed=0,
            verify_seeds=(0, 1, 2),
            regression_cases=(("reg_task", 9),),
            split_kind="seen_dev",
        ),
    )
    evo_g2 = EvolutionEngine(
        objective=g2_obj,
        world=world_g2,
        knowledge=kb_g2,
        runtime=rt_g2,
        traces=AuditTraceStore(ws_g2),
        llm_fn=lambda _p: {"source": good_code, "raw_output": good_code, "model": "mock"},
    )
    out_g2 = evo_g2.evolve()
    assert out_g2.route.path == PATH_2_SYSTEM_DIAGNOSIS
    # Must NOT have attempted seed=2 or regression seed=9 after seed=1 failed!
    assert 2 not in drv_g2.seen_reset_seeds and 9 not in drv_g2.seen_reset_seeds

    # Corrupt stage1_exposure.json raises fail-closed instead of being silently overwritten
    corrupt_ws = tmp_path / "ws_corrupt_exp"
    (corrupt_ws / "runtime").mkdir(parents=True)
    (corrupt_ws / "runtime" / "stage1_exposure.json").write_text("{not_valid_json", encoding="utf-8")
    with pytest.raises(ValueError, match="Unreadable Stage-1 exposure manifest"):
        runner._record_stage1_exposure(
            corrupt_ws,
            dev_task="reach",
            dev_seed=0,
            verify_seeds=[0],
            regression_tasks=None,
        )


def test_arch_review_round2_wt_xg1bilbzrh1y_five_production_gates(tmp_path: Path) -> None:
    """Adversarial regression suite for the 5 production call-site findings in wt_xg1bilbzrh1y."""
    from concurrent.futures import ThreadPoolExecutor
    import json
    import subprocess
    import sys

    from sira.knowledge_base import AuditTraceStore, ExecutableKnowledgeBase
    import tools.run_cap_workspace as runner

    good_code = (
        "def run_policy(mcp, params):\n"
        "    mcp.move_arm(arm='arm', waypoints=[{'xyz_m': [0.35, 0.0, 0.20]}], command_id='c0')\n"
        "    return {'status': 'ok'}\n"
    )

    # --- Finding 1: Two consecutive Stage-2 resets to a changed contract MUST both have 0 dispatches & immutable receipt ---
    ws_s2 = tmp_path / "ws_s2_immutable_freeze"
    drv_init = _MiniArmDriver(dynamic_torso_on_reset=False)
    world_init = EmbodiedWorld(driver=drv_init, include_harness_tools=True)
    frozen_c = world_init.discover_contract()
    traces_s2 = AuditTraceStore(ws_s2)
    p_s2 = "Synthesize `def run_policy(mcp, params):` for reach"
    r_s2 = f"```python\n{good_code}```"
    traces_s2.append_llm_call({
        "call_id": 1, "iter_index": 0, "origin": "llm_compile", "provider": "fixture", "model": "fixture-v1",
        "prompt": p_s2, "prompt_chars": len(p_s2), "raw_response": r_s2, "response_chars": len(r_s2), "extracted_source": good_code,
    })
    kb_s2 = ExecutableKnowledgeBase(ws_s2)
    kb_s2.begin_session_branch(frozen_c.execution_authority, "reach")
    promo_s2 = kb_s2.promote_verified_skill_to_main(
        embodiment_id=frozen_c.execution_authority,
        evidence_source=frozen_c.evidence_source,
        mcp_tools_sha256=frozen_c.mcp_tools_sha256,
        urdf_sha256=frozen_c.urdf_sha256,
        task_id="reach",
        task_instruction="Reach x=0.35",
        policy_source=good_code,
        verify_result={"passed": True},
        verified_seeds=(0,),
        min_verified_seeds=1,
        charter_satisfied=True,
        verify_llm_lineage=True,
    )
    assert promo_s2["promoted"] is True
    runner._record_stage1_exposure(ws_s2, dev_task="reach", dev_seed=0, verify_seeds=[0], regression_tasks=None)

    class _DriftEveryResetDriver(_MiniArmDriver):
        def __init__(self) -> None:
            super().__init__(dynamic_torso_on_reset=True)
            self.actuation_dispatches = 0

        def step_actuators(self, cmd: ActuatorCommand) -> ActuatorReceipt:
            self.actuation_dispatches += 1
            return super().step_actuators(cmd)

    drv_drift = _DriftEveryResetDriver()
    receipt = runner.run_stage2_eval(
        ws_dir=ws_s2,
        driver=drv_drift,
        bridge=None,
        policy_source=good_code,
        policy_origin="ekb_main:knowledge/skills/mini_arm/reach/skill.py",
        policy_version=promo_s2["policy_version"],
        eval_tasks=[("reach", 10), ("reach", 11)],
        split_kind="unseen_blind",
    )
    assert drv_drift.actuation_dispatches == 0
    assert [ep["mcp_calls"] for ep in receipt["episodes"]] == [0, 0]
    assert [ep["attribution"]["code"] for ep in receipt["episodes"]] == [
        "post_reset_contract_drift",
        "post_reset_contract_drift",
    ]
    assert receipt["mcp_tools_sha256"] == frozen_c.mcp_tools_sha256

    # --- Finding 2: Private _task_id/_seed without backend get_episode_identity() MUST be treated as unverified ---
    class _PrivateAttrsOnlyDriver(_MiniArmDriver):
        get_episode_identity = None  # type: ignore[assignment]

        def reset(self, task_id: str, seed: int = 0) -> str:
            self._task_id = str(task_id)
            self._seed = int(seed)
            return "Reach x=0.35"

    world_unverified = EmbodiedWorld(driver=_PrivateAttrsOnlyDriver(), include_harness_tools=False)
    rst_soft = world_unverified.reset_episode("reach", seed=5, require_episode_identity=False)
    assert rst_soft["identity_verified"] is False
    with pytest.raises(RuntimeError, match="did not positively acknowledge backend episode identity"):
        world_unverified.reset_episode("reach", seed=5, require_episode_identity=True)

    # --- Finding 3: full_official_frozen publication refused when manifest axis only specifies a count ---
    count_only_receipt = {
        **receipt,
        "split_kind": "full_official_frozen",
        "episodes": [
            {"task_id": f"t_{i}", "seed": 0, "passed": True, "online_llm_calls": 0}
            for i in range(48)
        ],
    }
    with pytest.raises(ValueError, match="lacks authoritative required_task_seeds or required_tasks\\+required_seeds"):
        runner.publish_receipt_to_local_leaderboard(
            count_only_receipt,
            axis_id="ladder_se_lite",
            suite="LADDER",
            track="SimplerEnv-Long Lite",
            policy_version=promo_s2["policy_version"],
        )

    # --- Finding 4: Shared EKB promotion boundary defaults fail-closed & missing logs cannot disable lineage ---
    ws_ekb = tmp_path / "ws_ekb_strict"
    kb_strict = ExecutableKnowledgeBase(ws_ekb)
    kb_strict.begin_session_branch("mini_arm", "reach")
    # Default charter_satisfied=False blocks promotion to main (`blocked_slo`)
    default_call = kb_strict.promote_verified_skill_to_main(
        embodiment_id="mini_arm",
        evidence_source="fixture",
        mcp_tools_sha256="1234567890abcdef",
        task_id="reach",
        task_instruction="Reach x=0.35",
        policy_source=good_code,
        verify_result={"passed": True},
        verified_seeds=(0,),
    )
    assert default_call["promoted"] is False and default_call["stage"] == "blocked_slo"
    # Missing traces/llm_calls.jsonl raises ValueError even if caller passes charter_satisfied=True
    with pytest.raises(ValueError, match="missing LLM synthesis trace"):
        kb_strict.promote_verified_skill_to_main(
            embodiment_id="mini_arm",
            evidence_source="fixture",
            mcp_tools_sha256="1234567890abcdef",
            task_id="reach",
            task_instruction="Reach x=0.35",
            policy_source=good_code,
            verify_result={"passed": True},
            verified_seeds=(0,),
            charter_satisfied=True,
        )
    # Trying to disable verify_llm_lineage=False at main promotion boundary is also rejected
    with pytest.raises(ValueError, match="verify_llm_lineage=False"):
        kb_strict.promote_verified_skill_to_main(
            embodiment_id="mini_arm",
            evidence_source="fixture",
            mcp_tools_sha256="1234567890abcdef",
            task_id="reach",
            task_instruction="Reach x=0.35",
            policy_source=good_code,
            verify_result={"passed": True},
            verified_seeds=(0,),
            charter_satisfied=True,
            verify_llm_lineage=False,
        )

    # --- Finding 5: Concurrent independent OS-process + thread exposure writers retain 100% union ---
    ws_conc = tmp_path / "ws_concurrent_exposure"
    repo_root = Path(runner.__file__).resolve().parents[1]
    worker_code = (
        "import sys; from pathlib import Path; "
        f"sys.path.insert(0, {str(repo_root)!r}); "
        "import tools.run_cap_workspace as r; "
        "ws = Path(sys.argv[1]); idx = int(sys.argv[2]); "
        "r._record_stage1_exposure(ws, dev_task=f'proc_{idx}', dev_seed=idx, "
        "verify_seeds=[idx, idx + 100], regression_tasks=[(f'reg_{idx}', idx + 200)])"
    )

    def _spawn_proc_and_thread(i: int) -> None:
        if i % 2 == 0:
            subprocess.run([sys.executable, "-c", worker_code, str(ws_conc), str(i)], check=True)
        else:
            runner._record_stage1_exposure(
                ws_conc,
                dev_task=f"proc_{i}",
                dev_seed=i,
                verify_seeds=[i, i + 100],
                regression_tasks=[(f"reg_{i}", i + 200)],
            )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_spawn_proc_and_thread, range(12)))

    reloaded_pairs, reloaded_unseeded, reloaded_status = runner._load_or_reconstruct_stage1_exposure(ws_conc)
    expected_union = {
        pair
        for i in range(12)
        for pair in (f"proc_{i}:{i}", f"proc_{i}:{i + 100}", f"reg_{i}:{i + 200}")
    }
    assert reloaded_status == "verified_manifest"
    assert not reloaded_unseeded
    assert reloaded_pairs == expected_union
    on_disk = json.loads((ws_conc / "runtime" / "stage1_exposure.json").read_text(encoding="utf-8"))
    assert set(on_disk["exposed_task_seeds"]) == expected_union


def test_sira_vg1_scored_reset_identity_all_transports_and_adapters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """sira-vg1: Absent, stale, mismatched, and valid backend reset identities across MCP + all benchmark adapters."""
    import json
    import sys
    from types import ModuleType, SimpleNamespace as NS

    from benchmarks.drivers import ladder_robotarena_driver as arena_mod
    from benchmarks.drivers.ladder_robolab_driver import LadderRoboLabDriver
    from benchmarks.drivers.ladder_simpler_driver import LadderSimplerDriver
    from benchmarks.drivers.robocoliseum_driver import RoboColiseumDriver, _GenieSimContainerBus
    from tests.test_m3_robocoliseum_driver_contract import _make_calibrated_obs

    policy_code = (
        "def run_policy(mcp, params):\n"
        "    mcp.hold(steps=1, command_id='h0')\n"
        "    return {'status': 'ok'}\n"
    )

    # --- 1. Canonical MCP `reset_task` transport (absent, stale, mismatched, valid) ---
    class _ModeIdentityDriver(_MiniArmDriver):
        def __init__(self) -> None:
            super().__init__()
            self.mode = "valid"
            self.dispatches = 0

        def reset(self, task_id: str, seed: int = 0) -> str:
            instr = super().reset(task_id, seed)
            if self.mode == "absent":
                self._confirmed_episode = None
            elif self.mode == "stale":
                self._confirmed_episode = ("prev_task", 999)
            elif self.mode == "mismatch_seed":
                self._confirmed_episode = (str(task_id), int(seed) + 1)
            elif self.mode == "mismatch_task":
                self._confirmed_episode = (f"{task_id}_other", int(seed))
            else:
                self._confirmed_episode = (str(task_id), int(seed))
            return instr

        def step_actuators(self, cmd: ActuatorCommand) -> ActuatorReceipt:
            self.dispatches += 1
            return super().step_actuators(cmd)

    mcp_drv = _ModeIdentityDriver()
    mcp_srv = SiraCanonicalMcpHost(mcp_drv, include_harness_tools=True).build_mcp_server()
    from sira.mcp_protocol import McpClient

    mcp_world = EmbodiedWorld(mcp_client=McpClient(transport="local", local_server=mcp_srv))
    mcp_rt = GovernedRuntime(mcp_world, journal_path=tmp_path / "mcp_vg1.sqlite")

    for bad_mode in ("absent", "stale", "mismatch_seed", "mismatch_task"):
        mcp_drv.mode = bad_mode
        # Unverified dev mode (`require_episode_identity=False`) succeeds with `identity_verified=False`
        dev_rst = mcp_world.reset_episode("reach", seed=3, require_episode_identity=False)
        assert dev_rst["ok"] is True and dev_rst["identity_verified"] is False
        # Scored mode (`require_episode_identity=True`) refuses execution with 0 dispatches
        ev_bad = mcp_rt.execute_episode(
            policy_code,
            task_id="reach",
            seed=3,
            split_kind="unseen_blind",
            require_episode_identity=True,
        )
        assert ev_bad.task_passed is False and ev_bad.infra_failure is True
        assert ev_bad.attribution["code"] == "episode_reset_failed"
        assert ev_bad.total_calls == 0 and mcp_drv.dispatches == 0

    mcp_drv.mode = "valid"
    valid_rst = mcp_world.reset_episode("reach", seed=3, require_episode_identity=True)
    assert valid_rst["identity_verified"] is True
    # Strict caller input types at scored reset boundary (`float`, `str`, `bool` seeds or non-str task_id refused)
    for bad_tid, bad_sd in (("reach", 3.5), ("reach", "3"), ("reach", True), (42, 3), ("", 3)):
        with pytest.raises(RuntimeError, match="strictly typed"):
            mcp_world.reset_episode(bad_tid, seed=bad_sd, require_episode_identity=True)  # type: ignore[arg-type]

    # Public GovernedRuntime.execute_episode & run_stage2_eval MUST reject non-int/non-str BEFORE any reset coercion!
    class _ResetInterceptDriver(_MiniArmDriver):
        def __init__(self) -> None:
            super().__init__()
            self.reset_calls: list[tuple[object, object]] = []
            self.dispatches = 0

        def reset(self, task_id: str, seed: int = 0) -> str:
            self.reset_calls.append((task_id, seed))
            return super().reset(task_id, seed)

        def step_actuators(self, cmd: ActuatorCommand) -> ActuatorReceipt:
            self.dispatches += 1
            return super().step_actuators(cmd)

    intercept_drv = _ResetInterceptDriver()
    intercept_world = EmbodiedWorld(driver=intercept_drv, include_harness_tools=False)
    intercept_rt = GovernedRuntime(intercept_world, journal_path=tmp_path / "intercept_vg1.sqlite")
    for raw_tid, raw_sd in (("reach", 4.5), ("reach", "4"), ("reach", True), (99, 4), ("", 4)):
        ev_pre = intercept_rt.execute_episode(
            policy_code,
            task_id=raw_tid,  # type: ignore[arg-type]
            seed=raw_sd,  # type: ignore[arg-type]
            split_kind="unseen_blind",
            require_episode_identity=True,
        )
        assert ev_pre.task_passed is False and ev_pre.infra_failure is True
        assert ev_pre.attribution["code"] == "episode_reset_failed"
        assert ev_pre.total_calls == 0 and intercept_drv.dispatches == 0
        assert intercept_drv.reset_calls == []  # Rejected BEFORE calling world/driver reset!

    # Exact valid integer seed=4 passes cleanly through GovernedRuntime.execute_episode
    ev_exact = intercept_rt.execute_episode(
        policy_code, task_id="reach", seed=4, split_kind="unseen_blind", require_episode_identity=True
    )
    assert intercept_drv.reset_calls == [("reach", 4)]
    assert ev_exact.attribution["code"] != "episode_reset_failed"

    # Also verify runner.run_stage2_eval rejects raw float/str/bool seeds before reset and accepts exact integer 4
    import tools.run_cap_workspace as runner
    from sira.knowledge_base import AuditTraceStore, ExecutableKnowledgeBase

    ws_r2 = tmp_path / "ws_runner_vg1"
    c_r2 = intercept_world.discover_contract()
    p_r2 = "Synthesize hold policy for reach"
    r_r2 = f"```python\n{policy_code}```"
    AuditTraceStore(ws_r2).append_llm_call({
        "call_id": 1, "iter_index": 0, "origin": "llm_compile", "provider": "fixture", "model": "fixture-v1",
        "prompt": p_r2, "prompt_chars": len(p_r2), "raw_response": r_r2, "response_chars": len(r_r2), "extracted_source": policy_code,
    })
    kb_r2 = ExecutableKnowledgeBase(ws_r2)
    kb_r2.begin_session_branch(c_r2.execution_authority, "reach")
    promo_r2 = kb_r2.promote_verified_skill_to_main(
        embodiment_id=c_r2.execution_authority, evidence_source=c_r2.evidence_source,
        mcp_tools_sha256=c_r2.mcp_tools_sha256, urdf_sha256=c_r2.urdf_sha256,
        task_id="reach", task_instruction="Reach x=0.35", policy_source=policy_code,
        verify_result={"passed": True}, verified_seeds=(0,), charter_satisfied=True,
    )
    runner._record_stage1_exposure(ws_r2, dev_task="reach", dev_seed=0, verify_seeds=[0], regression_tasks=None)
    intercept_drv2 = _ResetInterceptDriver()
    for bad_pair in (("reach", 4.5), ("reach", "4"), ("reach", True), (99, 4), ("", 4)):
        with pytest.raises(ValueError, match="strictly typed"):
            runner.run_stage2_eval(
                ws_dir=ws_r2, driver=intercept_drv2, bridge=None, policy_source=policy_code,
                policy_origin="ekb_main:knowledge/skills/mini_arm/reach/skill.py",
                policy_version=promo_r2["policy_version"],
                eval_tasks=[bad_pair],  # type: ignore[list-item]
                split_kind="unseen_blind",
            )
        assert intercept_drv2.reset_calls == [] and intercept_drv2.dispatches == 0
    rec_ok = runner.run_stage2_eval(
        ws_dir=ws_r2, driver=intercept_drv2, bridge=None, policy_source=policy_code,
        policy_origin="ekb_main:knowledge/skills/mini_arm/reach/skill.py",
        policy_version=promo_r2["policy_version"], eval_tasks=[("reach", 4)], split_kind="unseen_blind",
    )
    assert intercept_drv2.reset_calls == [("reach", 4)] and rec_ok["total"] == 1

    # --- 2. RoboColiseumDriver & _GenieSimContainerBus (absent, stale, mismatched, valid + checkpoint_manifest) ---
    base_obs = _make_calibrated_obs()

    class _ConfigurableGenieBus:
        def __init__(self) -> None:
            self.override: dict[str, object] = {}
            self.dispatches = 0

        def reset(self, task_id: str, seed: int = 0) -> dict[str, object]:
            return {**base_obs, **self.override}

        def step(self, reply: dict[str, object]) -> dict[str, object]:
            self.dispatches += 1
            return dict(base_obs)

    rc_bus = _ConfigurableGenieBus()
    rc_drv = RoboColiseumDriver(transport=rc_bus)
    rc_world = EmbodiedWorld(driver=rc_drv, include_harness_tools=False)
    rc_rt = GovernedRuntime(rc_world, journal_path=tmp_path / "rc_vg1.sqlite")

    for rc_bad in (
        {},  # absent backend task & seed
        {"loaded_task_id": "finemanip_a"},  # absent seed
        {"loaded_task_id": "finemanip_a", "loaded_seed": 4, "episode_done": True},  # stale terminal obs
        {"loaded_task_id": "finemanip_a", "loaded_seed": 4, "step_num": 5},  # stale mid-episode obs
        {"loaded_task_id": "finemanip_b", "loaded_seed": 4},  # mismatched task
        {"loaded_task_id": "finemanip_a", "loaded_seed": 7},  # mismatched instance
        {"loaded_task_id": "finemanip_a", "loaded_seed": True},  # boolean seed rejected
        {"loaded_task_id": "finemanip_a", "loaded_seed": 4.0},  # float seed rejected
        {"loaded_task_id": "finemanip_a", "loaded_seed": "4"},  # string seed rejected
        {"loaded_task_id": 123, "loaded_seed": 4},  # non-string task rejected
    ):
        rc_bus.override = rc_bad
        dev_rc = rc_world.reset_episode("finemanip_a", seed=4, require_episode_identity=False)
        assert dev_rc["identity_verified"] is False
        ev_rc = rc_rt.execute_episode(
            policy_code, task_id="finemanip_a", seed=4, split_kind="unseen_blind", require_episode_identity=True
        )
        assert ev_rc.attribution["code"] == "episode_reset_failed" and rc_bus.dispatches == 0

    rc_bus.override = {"task_name": "finemanip_a", "instance_id": 4}
    ok_rc = rc_world.reset_episode("finemanip_a", seed=4, require_episode_identity=True)
    assert ok_rc["identity_verified"] is True and rc_drv.get_episode_identity() == ("finemanip_a", 4)

    # Also verify _GenieSimContainerBus never substitutes request task/seed when backend omits them,
    # and resolves `checkpoint_manifest.json` plan coordinates when present.
    import queue
    import subprocess as _sp

    container_bus = _GenieSimContainerBus(geniesim_repo=tmp_path, cache_root=tmp_path / "rc_cache", timeout_s=2.0)

    class _DummyProc:
        def poll(self) -> int:
            return 0

        def wait(self, timeout: float | None = None) -> int:
            return 0

    def _fake_popen_absent(*_a: object, **_kw: object) -> _DummyProc:
        container_bus._obs_q.put(dict(base_obs))
        return _DummyProc()

    monkeypatch.setattr(_sp, "Popen", _fake_popen_absent)
    raw_absent = container_bus.reset("requested_task", seed=9)
    assert "loaded_task_id" not in raw_absent and "loaded_seed" not in raw_absent

    def _fake_popen_manifest(*_a: object, **_kw: object) -> _DummyProc:
        assert container_bus._out_dir is not None
        mdir = container_bus._out_dir / "native_bench" / "run0"
        mdir.mkdir(parents=True, exist_ok=True)
        (mdir / "checkpoint_manifest.json").write_text(
            json.dumps(
                {
                    "identity": {"sub_task_name": "actual_manifest_task"},
                    "plan": [{"episode_idx": 0, "instance_id": 12}],
                }
            ),
            encoding="utf-8",
        )
        container_bus._obs_q.put({**base_obs, "episode_idx": 0})
        return _DummyProc()

    monkeypatch.setattr(_sp, "Popen", _fake_popen_manifest)
    container_bus._ws_thread = None
    raw_manifest = container_bus.reset("requested_task", seed=9)
    assert raw_manifest["loaded_task_id"] == "actual_manifest_task"
    assert raw_manifest["loaded_seed"] == 12
    container_bus._ws_thread = None
    container_bus.close()

    # --- 3. LadderSimplerDriver (mapped layout seed=29 -> layout_id=5: absent, stale, mismatched, valid) ---
    sim_state = {
        "mode": "valid",
        "env_name": "all1_plate-v0",
        "set_main_seed": True,
        "override_layout": None,
        "step_after_reset": 0,
    }

    class _FakeSimplerWrapper:
        def __init__(self, cfg: object) -> None:
            self.config = cfg
            self._step = 0
            self.unwrapped = NS(
                _main_seed=None,
                SPEC=NS(max_steps=40),
                agent=NS(robot=NS(pose=NS(p=np.zeros((1, 3)), q=np.array([[1.0, 0.0, 0.0, 0.0]])), get_links=lambda: ())),
            )
            self._env = NS(_max_episode_steps=40, unwrapped=self.unwrapped, close=lambda: None)

        def reset(self, episode_ids: list[int]) -> list[object]:
            self._step = int(sim_state["step_after_reset"])
            if sim_state["set_main_seed"]:
                ly = sim_state["override_layout"] if sim_state["override_layout"] is not None else episode_ids[0]
                self.unwrapped._main_seed = [ly]
            meta: dict[str, object] = {"instruction": "place plate", "truncated": False, "done": False}
            if sim_state["env_name"] is not None:
                meta["env_name"] = sim_state["env_name"]
            obs = NS(
                state=NS(eef_pose=np.eye(4), gripper_state=np.array([1.0]), joints=np.zeros(7)),
                metadata=meta,
                images={"main": np.zeros((8, 8, 3), dtype=np.uint8)},
            )
            return [obs]

    stub_mods = {
        "gymnasium": {"make": lambda *a, **k: None},
        "ladder": {},
        "ladder.components": {},
        "ladder.components.inference": {},
        "ladder.components.inference.api": {},
        "ladder.components.inference.api.client": {},
        "ladder.components.inference.api.client.plugin": {},
        "ladder.components.inference.api.client.plugin.system": {
            "observation_dict": lambda obs, instr, idx: {"eef_pose": np.eye(4), "instruction": instr}
        },
        "ladder.components.inference.api.core": {},
        "ladder.components.inference.api.core.action": {
            "ManipulatorAction": NS,
            "EndEffectorPoseAction": NS,
        },
        "ladder.components.inference.robots": {},
        "ladder.components.inference.robots.simpler": {"env_builder": NS()},
        "ladder.components.inference.robots.simpler.simpler_env": {
            "SimplerEnv": _FakeSimplerWrapper,
            "SimplerEnvConfig": NS,
        },
        "mani_skill": {},
        "mani_skill.utils": {},
        "mani_skill.utils.structs": {},
        "mani_skill.utils.structs.types": {"SimConfig": NS},
    }
    for m_name, attrs in stub_mods.items():
        mod = ModuleType(m_name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        monkeypatch.setitem(sys.modules, m_name, mod)
    monkeypatch.setattr(LadderSimplerDriver, "_SINGLE_ENV_CLS", _FakeSimplerWrapper)

    se_drv = LadderSimplerDriver(ladder_repo_root=tmp_path, default_task="all1_plate", default_seed=29)
    assert se_drv.get_episode_identity() == ("all1_plate", 29)  # seed 29 -> layout 5 verified!
    se_world = EmbodiedWorld(driver=se_drv, include_harness_tools=False)

    for bad_cfg in (
        {"env_name": None, "set_main_seed": True, "override_layout": None, "step_after_reset": 0},  # absent task
        {"env_name": "all1_plate-v0", "set_main_seed": False, "override_layout": None, "step_after_reset": 0},  # stale/absent layout (pre-reset clear catches no-op!)
        {"env_name": "other_task-v0", "set_main_seed": True, "override_layout": None, "step_after_reset": 0},  # mismatched task
        {"env_name": "all1_plate-v0", "set_main_seed": True, "override_layout": 3, "step_after_reset": 0},  # mismatched mapped layout (3 != 29%24=5)
        {"env_name": "all1_plate-v0", "set_main_seed": True, "override_layout": None, "step_after_reset": 2},  # stale step counter
    ):
        sim_state.update(bad_cfg)
        assert se_world.reset_episode("all1_plate", seed=29, require_episode_identity=False)["identity_verified"] is False
        with pytest.raises(RuntimeError, match="did not positively acknowledge backend episode identity"):
            se_world.reset_episode("all1_plate", seed=29, require_episode_identity=True)

    sim_state.update({"env_name": "all1_plate-v0", "set_main_seed": True, "override_layout": None, "step_after_reset": 0})
    assert se_world.reset_episode("all1_plate", seed=29, require_episode_identity=True)["identity_verified"] is True

    # --- 4. LadderRobotArenaDriver (mapped layout seed=13 -> layout=5: absent, stale, mismatched, valid) ---
    ra_mode = {"kind": "valid"}

    class _ConfigurableArenaBus:
        def __init__(self, cfg: object) -> None:
            self._scene_data = NS(
                objects=[NS(position=(0.2, 0.1, 0.0), fixed=False), NS(position=(0.0, 0.0, 0.0), fixed=True)]
            )
            self.ticks = 0
            self.reconfigure(cfg)

        def reconfigure(self, cfg: object) -> None:
            if ra_mode["kind"] != "stale_reconfigure_ignored":
                self.cfg = cfg

        def reset(self) -> list[object]:
            if ra_mode["kind"] != "stale_clock":
                self.ticks = 0
            if ra_mode["kind"] == "absent_cfg_task":
                self.cfg.composition_task = None
            elif ra_mode["kind"] == "absent_positions":
                self.cfg.object_positions = None
            meta: dict[str, object] = {"instruction": "arena fixture", "done": False, "truncated": False}
            if ra_mode["kind"] == "mismatch_obs_task":
                meta["env_name"] = "robot_arena_wrong_task"
            elif ra_mode["kind"] == "mismatch_obs_layout":
                meta["layout_id"] = 2
            else:
                meta["env_name"] = f"robot_arena_{self.cfg.composition_task}"
            cam_d = {
                "rgb": np.zeros((2, 3, 3), dtype=np.uint8),
                "depth_m": np.full((2, 3), 0.2, dtype=np.float32),
                "intrinsics": np.eye(3),
                "base_from_camera": np.eye(4),
            }
            return [
                NS(
                    state=NS(eef_pose=np.eye(4), joints=[0.0] * 7, gripper_state=[1.0]),
                    metadata=meta,
                    images={"main": cam_d["rgb"]},
                    cameras={"main": NS(**cam_d)},
                )
            ]

        def close(self) -> None:
            pass

    ra_api = ({"comp_a": NS(scene="s1", max_episode_steps=40)}, NS, _ConfigurableArenaBus, "widowx", NS, NS)
    monkeypatch.setattr(arena_mod, "_genesis_api", lambda _repo: ra_api)
    with arena_mod.LadderRobotArenaDriver(data_root="fixture") as ra_drv:
        ra_world = EmbodiedWorld(driver=ra_drv, include_harness_tools=False)
        assert ra_world.reset_episode("comp_a", seed=0, require_episode_identity=True)["identity_verified"] is True

        # Stale reconfigure or stale clock when switching from seed=0 (layout 0) to seed=13 (layout 5)
        for bad_ra in (
            "stale_reconfigure_ignored",
            "stale_clock",
            "absent_cfg_task",
            "absent_positions",
            "mismatch_obs_task",
            "mismatch_obs_layout",
        ):
            ra_mode["kind"] = "valid"
            ra_drv.reset("comp_a", seed=0)
            ra_mode["kind"] = bad_ra
            assert ra_world.reset_episode("comp_a", seed=13, require_episode_identity=False)["identity_verified"] is False
            with pytest.raises(RuntimeError, match="did not positively acknowledge backend episode identity"):
                ra_world.reset_episode("comp_a", seed=13, require_episode_identity=True)

        ra_mode["kind"] = "valid"
        assert ra_world.reset_episode("comp_a", seed=13, require_episode_identity=True)["identity_verified"] is True
        assert ra_drv.get_episode_identity() == ("comp_a", 13)

    # --- 5. LadderRoboLabDriver (absent, mismatched, boolean seed, valid) ---
    rl_override: dict[str, object] = {}

    from tests.test_m2_ladder_ra_rl_drivers import camera as _lab_cam, packed as _lab_packed

    class _ConfigurableLabBus:
        def __init__(self, _task: str) -> None:
            pass

        def call(self, req: dict[str, object]) -> dict[str, object]:
            base: dict[str, object] = {
                "ok": True,
                "instruction": "lab fixture",
                "eef_pose": np.eye(4).tolist(),
                "joints": [0.0] * 7,
                "gripper_openness": 1.0,
                "step_count": 0,
                "max_steps": 40,
                "harness": {
                    "done": False,
                    "any_step_done": False,
                    "truncated": False,
                    "subgoals_done": 0,
                    "max_subgoals_done": 0,
                    "subgoals_total": 1,
                },
            }
            if req.get("cmd") == "get_images":
                base["scene_cam"] = base["wrist_cam"] = {k: _lab_packed(a) for k, a in _lab_cam().items()}
            return {**base, **rl_override}

        def close(self) -> None:
            pass

    with LadderRoboLabDriver(process_factory=_ConfigurableLabBus) as rl_drv:
        rl_world = EmbodiedWorld(driver=rl_drv, include_harness_tools=False)
        for bad_rl in (
            {},
            {"task_id": "comp_bin_1", "seed": True},
            {"task_id": "comp_bin_1", "seed": 1.0},
            {"task_id": "comp_bin_1", "seed": "1"},
            {"task_id": 101, "seed": 1},
            {"task_id": "comp_bin_2", "seed": 1},
            {"task_id": "comp_bin_1", "seed": 9},
        ):
            rl_override = bad_rl
            assert rl_world.reset_episode("comp_bin_1", seed=1, require_episode_identity=False)["identity_verified"] is False
            with pytest.raises(RuntimeError, match="did not positively acknowledge backend episode identity"):
                rl_world.reset_episode("comp_bin_1", seed=1, require_episode_identity=True)
        rl_override = {"task_id": "comp_bin_1", "seed": 1}
        assert rl_world.reset_episode("comp_bin_1", seed=1, require_episode_identity=True)["identity_verified"] is True


def test_sira_3px_complete_synthesis_evidence_and_subroutine_repair_lineage(tmp_path: Path) -> None:
    """sira-3px: Incomplete synthesis records refused at EKB promotion & Stage-2 replay; full + subroutine repair valid; fixture vs official provenance separated."""
    import json

    from sira.knowledge_base import AuditTraceStore, ExecutableKnowledge, ExecutableKnowledgeBase, validate_llm_synthesis_lineage
    import tools.run_cap_workspace as runner

    policy_src = (
        "def run_policy(mcp, params):\n"
        "    st = mcp.get_robot_state()\n"
        "    goal_x = float(st['instruction'].split('=')[1])\n"
        "    mcp.move_arms(waypoints_by_arm={'arm': [[goal_x, 0.0, 0.20]]}, command_id='m0')\n"
        "    return {'status': 'completed'}\n"
    )
    full_prompt = "Synthesize `def run_policy(mcp, params):` using `get_robot_state` and `move_arms`."
    full_raw = f"```python\n{policy_src}```"

    # --- 1. Incomplete records MUST be refused by BOTH EKB promotion and Stage-2 replay ---
    incomplete_variants = [
        {"extracted_source": policy_src},  # source-only (no prompt, raw_response, origin, provider, model)
        {
            "origin": "llm_compile", "provider": "openai", "model": "gpt-5.4",
            "prompt": "", "raw_response": full_raw, "extracted_source": policy_src,
        },  # empty prompt
        {
            "origin": "llm_compile", "provider": "openai", "model": "gpt-5.4",
            "prompt": full_prompt[:20], "prompt_chars": len(full_prompt),
            "raw_response": full_raw, "response_chars": len(full_raw), "extracted_source": policy_src,
        },  # truncated prompt (`prompt_chars` mismatch)
        {
            "origin": "llm_compile", "provider": "openai", "model": "gpt-5.4",
            "prompt": full_prompt, "prompt_chars": len(full_prompt),
            "raw_response": full_raw[:18], "response_chars": len(full_raw), "extracted_source": policy_src,
        },  # truncated raw_response (`response_chars` mismatch)
        {
            "origin": "llm_compile", "provider": "openai", "model": "gpt-5.4",
            "prompt": full_prompt, "raw_response": "```python\ndef run_policy(mcp, params):\n    return {}\n```",
            "extracted_source": policy_src,
        },  # raw_response does not extract to extracted_source
        {
            "origin": "manual_edit", "provider": "openai", "model": "gpt-5.4",
            "prompt": full_prompt, "raw_response": full_raw, "extracted_source": policy_src,
        },  # invalid non-engine origin
        {
            "origin": "explore_probe_r1", "provider": "openai", "model": "gpt-5.4",
            "prompt": full_prompt, "raw_response": full_raw, "extracted_source": policy_src,
        },  # probe-only record cannot authorize policy promotion
        {
            "origin": "llm_compile", "provider": "", "model": "",
            "prompt": full_prompt, "prompt_chars": len(full_prompt),
            "raw_response": full_raw, "response_chars": len(full_raw), "extracted_source": policy_src,
        },  # missing provider/model
        {
            "call_id": 1, "iter_index": 0, "origin": "llm_compile", "provider": "openai", "model": "gpt-5.4",
            "prompt": full_prompt,
            "raw_response": full_raw, "response_chars": len(full_raw), "extracted_source": policy_src,
        },  # omitted `prompt_chars` in otherwise complete producer record
        {
            "call_id": 1, "iter_index": 0, "origin": "llm_compile", "provider": "openai", "model": "gpt-5.4",
            "prompt": full_prompt, "prompt_chars": len(full_prompt),
            "raw_response": full_raw, "extracted_source": policy_src,
        },  # omitted `response_chars` in otherwise complete producer record
    ]

    drv = _MiniArmDriver()
    world_train = EmbodiedWorld(driver=drv, include_harness_tools=True)
    contract = world_train.discover_contract()

    for idx, bad_rec in enumerate(incomplete_variants):
        ws_bad = tmp_path / f"ws_incomplete_{idx}"
        AuditTraceStore(ws_bad).append_llm_call(bad_rec)
        kb_bad = ExecutableKnowledgeBase(ws_bad)
        kb_bad.begin_session_branch(contract.execution_authority, "reach")
        with pytest.raises(ValueError, match="Lineage check failed"):
            kb_bad.promote_verified_skill_to_main(
                embodiment_id=contract.execution_authority,
                evidence_source=contract.evidence_source,
                mcp_tools_sha256=contract.mcp_tools_sha256,
                urdf_sha256=contract.urdf_sha256,
                task_id="reach",
                task_instruction="Reach x=0.35",
                policy_source=policy_src,
                verify_result={"passed": True},
                verified_seeds=(0,),
                charter_satisfied=True,
                verify_llm_lineage=True,
            )

    # Also verify Stage-2 replay (`run_stage2_eval`) refuses if `traces/llm_calls.jsonl` is replaced with an incomplete record
    ws_tamper = tmp_path / "ws_replay_tamper"
    AuditTraceStore(ws_tamper).append_llm_call({
        "call_id": 1, "iter_index": 0, "origin": "llm_compile", "provider": "fixture", "model": "fixture-v1",
        "prompt": full_prompt, "prompt_chars": len(full_prompt),
        "raw_response": full_raw, "response_chars": len(full_raw), "extracted_source": policy_src,
    })
    kb_tamper = ExecutableKnowledgeBase(ws_tamper)
    kb_tamper.begin_session_branch(contract.execution_authority, "reach")
    promo_t = kb_tamper.promote_verified_skill_to_main(
        embodiment_id=contract.execution_authority,
        evidence_source=contract.evidence_source,
        mcp_tools_sha256=contract.mcp_tools_sha256,
        urdf_sha256=contract.urdf_sha256,
        task_id="reach",
        task_instruction="Reach x=0.35",
        policy_source=policy_src,
        verify_result={"passed": True},
        verified_seeds=(0,),
        charter_satisfied=True,
    )
    assert promo_t["promoted"] is True
    runner._record_stage1_exposure(ws_tamper, dev_task="reach", dev_seed=0, verify_seeds=[0], regression_tasks=None)
    # The same frozen skill uses a stable command_id. Each independent reset must dispatch it once.
    receipts = []
    for _ in range(2):
        replay = runner.run_stage2_eval(ws_dir=ws_tamper, driver=drv, bridge=None, policy_source=policy_src,
                                        policy_origin="ekb_main", policy_version=promo_t["policy_version"],
                                        eval_tasks=[("reach", 0)], split_kind="seen_dev")
        assert replay["passed"] == 1 and replay["episodes"][0]["physical_steps"] == drv._steps == 4
        receipts.append(Path(replay["receipt_path"]))
    assert receipts[0] != receipts[1] and all(path.is_file() for path in receipts)
    # Overwrite llm_calls.jsonl with records omitting `prompt_chars`, omitting `response_chars`, or source-only -> Stage 2 replay MUST refuse each!
    for replay_bad_rec in (
        {"extracted_source": policy_src},
        {
            "call_id": 1, "iter_index": 0, "origin": "llm_compile", "provider": "fixture", "model": "fixture-v1",
            "prompt": full_prompt,
            "raw_response": full_raw, "response_chars": len(full_raw), "extracted_source": policy_src,
        },
        {
            "call_id": 1, "iter_index": 0, "origin": "llm_compile", "provider": "fixture", "model": "fixture-v1",
            "prompt": full_prompt, "prompt_chars": len(full_prompt),
            "raw_response": full_raw, "extracted_source": policy_src,
        },
    ):
        (ws_tamper / "traces" / "llm_calls.jsonl").write_text(
            json.dumps(replay_bad_rec) + "\n", encoding="utf-8"
        )
        with pytest.raises(ValueError, match="Provenance check failed.*incomplete"):
            runner.run_stage2_eval(
                ws_dir=ws_tamper,
                driver=_MiniArmDriver(),
                bridge=None,
                policy_source=policy_src,
                policy_origin="ekb_main:knowledge/skills/mini_arm/reach/skill.py",
                policy_version=promo_t["policy_version"],
                eval_tasks=[("reach", 4)],
                split_kind="unseen_blind",
            )
    # Restore genuine complete record (with both prompt_chars and response_chars) -> Stage 2 replay succeeds!
    (ws_tamper / "traces" / "llm_calls.jsonl").write_text(
        json.dumps({
            "call_id": 1, "iter_index": 0, "origin": "llm_compile", "provider": "fixture", "model": "fixture-v1",
            "prompt": full_prompt, "prompt_chars": len(full_prompt),
            "raw_response": full_raw, "response_chars": len(full_raw), "extracted_source": policy_src,
        }) + "\n",
        encoding="utf-8",
    )
    ok_restored = runner.run_stage2_eval(
        ws_dir=ws_tamper,
        driver=_MiniArmDriver(),
        bridge=None,
        policy_source=policy_src,
        policy_origin="ekb_main:knowledge/skills/mini_arm/reach/skill.py",
        policy_version=promo_t["policy_version"],
        eval_tasks=[("reach", 4)],
        split_kind="unseen_blind",
    )
    assert ok_restored["passed"] == 1 and ok_restored["online_llm_calls"] == 0

    # --- 2. Engine-produced compile + subroutine-only repair lineage remains valid through promotion & Stage 2 ---
    initial_compile = (
        "def compute_goal_x(instruction_text):\n"
        "    return 0.25\n\n"
        "def run_policy(mcp, params):\n"
        "    st = mcp.get_robot_state()\n"
        "    gx = compute_goal_x(st['instruction'])\n"
        "    mcp.move_arms(waypoints_by_arm={'arm': [[gx, 0.0, 0.20]]}, command_id='m0')\n"
        "    return {'status': 'completed', 'gx': gx}\n"
    )
    subroutine_patch_only = (
        "def compute_goal_x(instruction_text):\n"
        "    return float(instruction_text.split('=')[1])\n"
    )
    call_seq = {"n": 0}

    def _subroutine_repair_llm(_prompt: str) -> dict[str, object]:
        call_seq["n"] += 1
        code = initial_compile if call_seq["n"] == 1 else subroutine_patch_only
        raw = f"```python\n{code}```"
        return {"source": code, "raw_output": raw, "model": "fixture-subroutine-v1", "wall_s": 0.01}

    ws_sub = tmp_path / "ws_subroutine_repair"
    kb_sub = ExecutableKnowledge(ws_sub)
    drv_sub = _MiniArmDriver()
    world_sub = EmbodiedWorld(driver=drv_sub, include_harness_tools=True)
    rt_sub = GovernedRuntime(
        world_sub,
        journal_path=ws_sub / "runtime" / "s1.sqlite",
        recordings_dir=ws_sub / "recordings",
        knowledge=kb_sub,
    )
    obj_sub = Objective(
        slos=OperationalSLOs(max_explore_rounds=0, max_evolution_iters=3),
        envelope=VariationEnvelope(dev_task_id="reach", dev_seed=0, verify_seeds=(0, 1), split_kind="seen_dev"),
    )
    evo_sub = EvolutionEngine(
        objective=obj_sub,
        world=world_sub,
        knowledge=kb_sub,
        runtime=rt_sub,
        traces=AuditTraceStore(ws_sub),
        llm_fn=_subroutine_repair_llm,
    )
    out_sub = evo_sub.evolve()
    assert out_sub.converged is True and out_sub.promoted_skill is not None
    scope = json.loads((ws_sub / "runtime" / "stage1_exposure.json").read_text())["exposure_domain"]
    assert scope == {"driver": f"{_MiniArmDriver.__module__}:_MiniArmDriver", "embodiment_id": "mini_arm", "evidence_tier": "fixture"}
    runner._record_stage1_exposure(ws_sub, dev_task="reach", dev_seed=0, verify_seeds=[0, 1], regression_tasks=None)

    promoted_rel = out_sub.promoted_skill["skill_py_path"]
    spliced_src = (ws_sub / "knowledge" / promoted_rel).read_text(encoding="utf-8")
    meta_sub = json.loads((ws_sub / "knowledge" / promoted_rel).with_name("meta.json").read_text(encoding="utf-8"))
    assert meta_sub["lineage_mode"] == "subroutine_repair"
    assert meta_sub["provenance_kind"] == "fixture_evidence"

    s2_receipt = runner.run_stage2_eval(
        ws_dir=ws_sub,
        driver=_MiniArmDriver(),
        bridge=None,
        policy_source=spliced_src,
        policy_origin=f"ekb_main:knowledge/{promoted_rel}",
        policy_version=out_sub.promoted_skill["policy_version"],
        eval_tasks=[("reach", 4), ("reach", 5)],
        split_kind="unseen_blind",
    )
    assert s2_receipt["passed"] == 2 and s2_receipt["online_llm_calls"] == 0
    assert s2_receipt["provenance"]["lineage_mode"] == "subroutine_repair"
    assert s2_receipt["provenance_kind"] == "fixture_evidence"

    # --- 3. Fixture evidence separated from official run provenance & blocked from non-fixture suites ---
    with pytest.raises(ValueError, match="fixture evidence.*cannot be published to official suite"):
        runner.publish_receipt_to_local_leaderboard(
            s2_receipt,
            axis_id="ladder_se_lite",
            suite="LADDER",
            track="SimplerEnv-Long Lite",
            policy_version=out_sub.promoted_skill["policy_version"],
        )

    official_log = tmp_path / "official_llm_calls.jsonl"
    official_log.write_text(
        json.dumps(
            {
                "call_id": 1,
                "iter_index": 0,
                "origin": "llm_compile",
                "provider": "openai",
                "model": "gpt-5.4",
                "prompt": full_prompt,
                "prompt_chars": len(full_prompt),
                "raw_response": full_raw,
                "response_chars": len(full_raw),
                "extracted_source": policy_src,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    off_res = validate_llm_synthesis_lineage(official_log, policy_src, evidence_source="simulator")
    assert off_res["provenance_kind"] == "official_run_provenance"
    assert off_res["lineage_mode"] == "full_synthesis"

    # --- 4. Independent negative controls for exact `(parent, patch -> result)` splice derivation ---
    from sira.contracts import digest as _digest
    from sira.probing import splice_repaired_subroutines

    parent_a = (
        "def helper_x():\n    return 0.25\n\n"
        "def helper_y():\n    return 0.01\n\n"
        "def run_policy(mcp, params):\n"
        "    mcp.move_arms(waypoints_by_arm={'arm': [[helper_x(), helper_y(), 0.20]]}, command_id='m0')\n"
        "    return {'status': 'completed'}\n"
    )
    parent_b = (
        "def helper_x():\n    return 0.35\n\n"
        "def helper_y():\n    return 0.09\n\n"
        "def run_policy(mcp, params):\n"
        "    mcp.move_arms(waypoints_by_arm={'arm': [[helper_x(), helper_y(), 0.20]]}, command_id='m0')\n"
        "    return {'status': 'completed'}\n"
    )
    # Franken-policy cherry-picks `helper_x` from `parent_b` (0.35) and `helper_y` + `run_policy` from `parent_a` (0.01).
    # Every top-level AST statement exists in complete workspace records, yet the engine NEVER spliced them!
    franken_policy = (
        "def helper_x():\n    return 0.35\n\n"
        "def helper_y():\n    return 0.01\n\n"
        "def run_policy(mcp, params):\n"
        "    mcp.move_arms(waypoints_by_arm={'arm': [[helper_x(), helper_y(), 0.20]]}, command_id='m0')\n"
        "    return {'status': 'completed'}\n"
    )
    ws_franken = tmp_path / "ws_franken_negative"
    tr_franken = AuditTraceStore(ws_franken)
    for idx_f, (orig_f, code_f) in enumerate((("llm_compile", parent_a), ("llm_repair", parent_b))):
        p_f = f"Engine full synthesis #{idx_f}"
        r_f = f"```python\n{code_f}```"
        tr_franken.append_llm_call({
            "call_id": idx_f + 1, "iter_index": idx_f, "origin": orig_f, "provider": "openai", "model": "gpt-5.4",
            "prompt": p_f, "prompt_chars": len(p_f), "raw_response": r_f, "response_chars": len(r_f),
            "extracted_source": code_f, "extracted_sha256": _digest(code_f),
        })
    kb_franken = ExecutableKnowledgeBase(ws_franken)
    kb_franken.begin_session_branch(contract.execution_authority, "reach")
    with pytest.raises(ValueError, match="no LLM synthesis lineage"):
        kb_franken.promote_verified_skill_to_main(
            embodiment_id=contract.execution_authority,
            evidence_source=contract.evidence_source,
            mcp_tools_sha256=contract.mcp_tools_sha256,
            urdf_sha256=contract.urdf_sha256,
            task_id="reach",
            task_instruction="Reach x=0.35",
            policy_source=franken_policy,
            verify_result={"passed": True},
            verified_seeds=(0,),
            charter_satisfied=True,
        )

    # Record a genuine subroutine patch `patch_hx` spliced onto `parent_a`, then verify:
    # - exact `splice(parent_a, patch_hx)` passes;
    # - `splice(parent_b, patch_hx)` (wrong parent!) is REFUSED at both promotion and replay;
    # - `splice(parent_a, patch_hx)` with a dropped helper or tampered statement is REFUSED!
    patch_hx = "def helper_x():\n    return 0.42\n"
    exact_a_spliced, ok_a = splice_repaired_subroutines(parent_a, patch_hx, entry_fn="run_policy")
    wrong_b_spliced, ok_b = splice_repaired_subroutines(parent_b, patch_hx, entry_fn="run_policy")
    assert ok_a and ok_b and exact_a_spliced != wrong_b_spliced
    p_patch = "Repair subroutine helper_x on parent_a"
    r_patch = f"```python\n{patch_hx}```"
    tr_franken.append_llm_call({
        "call_id": 3, "iter_index": 2, "origin": "llm_subroutine_repair", "provider": "openai", "model": "gpt-5.4",
        "prompt": p_patch, "prompt_chars": len(p_patch), "raw_response": r_patch, "response_chars": len(r_patch),
        "extracted_source": patch_hx, "extracted_sha256": _digest(patch_hx),
        "splice_parent_sha256": _digest(parent_a), "spliced_source_sha256": _digest(exact_a_spliced),
    })
    assert validate_llm_synthesis_lineage(tr_franken.llm_log_path, exact_a_spliced, evidence_source="simulator")["lineage_mode"] == "subroutine_repair"
    dropped_helper = (
        "def helper_x():\n    return 0.42\n\n"
        "def run_policy(mcp, params):\n"
        "    mcp.move_arms(waypoints_by_arm={'arm': [[helper_x(), helper_y(), 0.20]]}, command_id='m0')\n"
        "    return {'status': 'completed'}\n"
    )
    for bad_spliced in (wrong_b_spliced, dropped_helper):
        with pytest.raises(ValueError, match="no LLM synthesis lineage"):
            kb_franken.promote_verified_skill_to_main(
                embodiment_id=contract.execution_authority,
                evidence_source=contract.evidence_source,
                mcp_tools_sha256=contract.mcp_tools_sha256,
                urdf_sha256=contract.urdf_sha256,
                task_id="reach",
                task_instruction="Reach x=0.35",
                policy_source=bad_spliced,
                verify_result={"passed": True},
                verified_seeds=(0,),
                charter_satisfied=True,
            )
        with pytest.raises(ValueError, match="no LLM synthesis lineage"):
            validate_llm_synthesis_lineage(
                tr_franken.llm_log_path,
                bad_spliced,
                evidence_source="simulator",
                err_prefix="Provenance check failed",
            )


def test_sira_88c_fail_closed_draft_routes_to_path1_repair_while_hitl_and_blind_halt(tmp_path: Path) -> None:
    """`sira-88c`: A Stage-1 `seen_dev` draft policy that hits its fail-closed `paused_for_operator` return
    due to a repairable policy/control fault (`schema_key_miss` / `zero_actuation_self_block`) MUST route to
    `PATH_1_POLICY_EVOLUTION` and run `iter_1` repair rather than halting Stage 1 at `iter_0` as `PATH_0_RUNTIME_RESOLUTION`.
    Controls: genuine `layer="operator"` HITL requests still route to `PATH_0_RUNTIME_RESOLUTION`, and quarantined
    `unseen_blind` runs still route to `PATH_QUARANTINED_EVAL`.
    """
    router = TriPathRouter()
    dev_obj = Objective(
        slos=OperationalSLOs(max_explore_rounds=0, max_evolution_iters=3),
        envelope=VariationEnvelope(dev_task_id="reach", dev_seed=0, split_kind="seen_dev"),
    )

    # 1. Stage-1 seen_dev repairable policy fault returning paused_for_operator -> PATH_1_POLICY_EVOLUTION
    draft_ev = ExecutionEvidence(
        evidence_id="it0",
        task_id="reach",
        seed=0,
        split_kind="seen_dev",
        skill_sha256="a" * 64,
        task_passed=False,
        attribution={"layer": "policy", "code": "schema_key_miss", "auto_repair_eligible": True},
        return_value={"status": "paused_for_operator", "summary": "The measured grasp yaw is unavailable."},
    )
    r_dev = router.route([draft_ev], dev_obj.evaluate([draft_ev]), dev_obj, iter_index=0)
    assert r_dev.path == PATH_1_POLICY_EVOLUTION
    assert r_dev.allow_code_evolution is True and r_dev.halt_evolution_loop is False

    # 2. Perception/device non-repairable fault returning paused_for_operator -> PATH_2_SYSTEM_DIAGNOSIS (not swallowed by Path 0)
    infra_ev = ExecutionEvidence(
        evidence_id="it0_p2",
        task_id="reach",
        seed=0,
        split_kind="seen_dev",
        skill_sha256="b" * 64,
        task_passed=False,
        attribution={"layer": "perception", "code": "depth_stream_missing", "auto_repair_eligible": False},
        return_value={"status": "paused_for_operator", "summary": "Depth sensor missing."},
    )
    r_p2 = router.route([infra_ev], dev_obj.evaluate([infra_ev]), dev_obj, iter_index=0)
    assert r_p2.path == PATH_2_SYSTEM_DIAGNOSIS and r_p2.halt_evolution_loop is True

    # 3. Genuine HITL operator clarification -> PATH_0_RUNTIME_RESOLUTION
    op_ev = ExecutionEvidence(
        evidence_id="it0_op",
        task_id="reach",
        seed=0,
        split_kind="seen_dev",
        skill_sha256="c" * 64,
        task_passed=False,
        attribution={"layer": "operator", "code": "operator_clarification_requested", "auto_repair_eligible": False},
        return_value={"status": "paused_for_operator", "summary": "Awaiting operator selection."},
    )
    r_op = router.route([op_ev], dev_obj.evaluate([op_ev]), dev_obj, iter_index=0)
    assert r_op.path == PATH_0_RUNTIME_RESOLUTION and r_op.halt_evolution_loop is True

    # 4. Quarantined unseen_blind -> PATH_QUARANTINED_EVAL
    blind_obj = Objective(envelope=VariationEnvelope(split_kind="unseen_blind"))
    blind_ev = ExecutionEvidence(
        evidence_id="s2",
        task_id="reach",
        seed=9,
        split_kind="unseen_blind",
        skill_sha256="d" * 64,
        task_passed=False,
        attribution={"layer": "policy", "code": "schema_key_miss", "auto_repair_eligible": True},
        return_value={"status": "paused_for_operator"},
    )
    r_blind = router.route([blind_ev], blind_obj.evaluate([blind_ev]), blind_obj, iter_index=0)
    assert r_blind.path == PATH_QUARANTINED_EVAL and r_blind.halt_evolution_loop is True

    # 5. End-to-end EvolutionEngine: iter_0 fail-closed paused_for_operator advances to iter_1 repair and promotes!
    ws_dir = tmp_path / "ws_88c"
    kb = ExecutableKnowledge(ws_dir)
    world = EmbodiedWorld(driver=_MiniArmDriver(), include_harness_tools=True)
    rt = GovernedRuntime(world, journal_path=ws_dir / "runtime" / "wal.sqlite", recordings_dir=ws_dir / "recordings", knowledge=kb)
    call_n = {"n": 0}

    def _repairing_llm(prompt: str) -> dict[str, Any]:
        call_n["n"] += 1
        if call_n["n"] == 1:
            code = (
                "def run_policy(mcp, params):\n"
                "    st = mcp.get_robot_state()\n"
                "    try:\n"
                "        _ = [][0]\n"
                "    except (IndexError, AttributeError, ZeroDivisionError):\n"
                "        return {'status': 'paused_for_operator', 'summary': 'missing yaw key on iter_0'}\n"
                "    return {'status': 'completed'}\n"
            )
        else:
            assert "Verifier-Guided Repair Target" in prompt
            code = (
                "def run_policy(mcp, params):\n"
                "    mcp.move_arms(waypoints_by_arm={'arm': [[0.35, 0.0, 0.20]]}, command_id='m0')\n"
                "    return {'status': 'completed'}\n"
            )
        return {"source": code, "raw_output": f"```python\n{code}```", "model": "fixture-88c", "provider": "fixture"}

    evo = EvolutionEngine(
        objective=dev_obj,
        world=world,
        knowledge=kb,
        runtime=rt,
        workspace_dir=ws_dir,
        llm_fn=_repairing_llm,
    )
    outcome = evo.evolve()
    assert outcome.converged is True, outcome
    assert outcome.iterations_count == 2 and call_n["n"] == 2


def test_sira_ail_probe_facts_and_nested_ledger_keys_survive_into_synthesis_prompt(tmp_path: Path) -> None:
    """`sira-ail` (live-trace faithful): Execute a real `run_probe(mcp)` through `GovernedRuntime.execute_probe`
    (`GovernedMcpProxy`, zero hand-injected `host_result`) against `SiraCanonicalMcpHost` + `SiraEvidenceSceneBridge`.
    Verify that `EMPIRICAL TOOL OUTPUT-KEY & NESTED-FIELD LEDGER`, `EXPLORATION FINDINGS`, and `FACTS.md`
    preserve `observed_nested_keys` (`jaw_yaw_rad`, `grasp_xyz_m`, `drop_xyz_m` / `place_xyz_m`, `recommended_yaw_rad`),
    never inject `"__more_keys__"` into `observed_keys`, and never truncate `observed_keys` at 6 items,
    even when `return_value["facts"]` has 16 keys starting with 4 scalar flags and a >180-char `summary`.
    """
    import numpy as np
    from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
    from sira.evidencescene_bridge import SiraEvidenceSceneBridge
    from sira.robot_driver import RawSensorBundle

    class _RGBDMiniArmDriver(_MiniArmDriver):
        def read_raw_sensors(self) -> RawSensorBundle:
            base = super().read_raw_sensors()
            h, w = 128, 128
            rgb = np.full((h, w, 3), 180, dtype=np.uint8)
            rgb[52:76, 56:72] = (40, 160, 60)
            dep = np.full((h, w), 0.70, dtype=np.float32)
            dep[52:76, 56:72] = 0.64
            K = np.array([[160.0, 0.0, 64.0], [0.0, 160.0, 64.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            T_wc = np.array(
                [[0.0, -1.0, 0.0, 0.35], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.72], [0.0, 0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            frame = CalibratedRGBDFrame(
                camera_id="top_cam",
                rgb_u8=rgb,
                depth_m=dep,
                intrinsics_3x3=K,
                world_from_camera_4x4=T_wc,
                mount="fixed_world",
                observation_id="obs_1",
                sensor_clock_id="sim_clock",
                observation_ns=1_000_000_000,
                fovy_deg=43.6,
                aspect=1.0,
            )
            return RawSensorBundle(
                instruction=base.instruction,
                step_id=base.step_id,
                remaining_steps=base.remaining_steps,
                joints_by_arm=base.joints_by_arm,
                eef_poses_by_arm=base.eef_poses_by_arm,
                gripper_widths_by_arm=base.gripper_widths_by_arm,
                frames=(frame,),
                robot_link_capsules_world=({"p0_xyz_m": [0.0, 0.0, 0.0], "p1_xyz_m": [0.0, 0.0, 0.25], "radius_m": 0.04},),
            )

    ws_dir = tmp_path / "ws_ail"
    kb = ExecutableKnowledge(ws_dir)
    bridge = SiraEvidenceSceneBridge(scene_id="ail_test", clock_id="sim_clock")
    try:
        world = EmbodiedWorld(driver=_RGBDMiniArmDriver(), es_bridge=bridge, include_harness_tools=True)
        world.reset_episode("reach", seed=0)
        contract = world.discover_contract(force=True)
        obs = world.read_initial_observation()
        rt = GovernedRuntime(world, journal_path=ws_dir / "runtime" / "wal.sqlite", knowledge=kb)
        evo = EvolutionEngine(
            objective=Objective(envelope=VariationEnvelope(dev_task_id="reach", dev_seed=0, split_kind="seen_dev")),
            world=world,
            knowledge=kb,
            runtime=rt,
            workspace_dir=ws_dir,
        )

        probe_src = """\
def run_probe(mcp):
    st = mcp.get_robot_state()
    sc = mcp.es_get_scene_summary()
    eids = list((sc.get("entity_states_3d") or {}).keys())
    aff = mcp.es_query_affordances(entity_id=eids[0]) if eids else {}
    mcp.es_register_receptacle(
        receptacle_id="tray_zone",
        bounds_xy_m=[0.30, 0.46, -0.16, 0.0],
        floor_z_m=0.02,
        rim_z_m=0.05,
    )
    slots = mcp.es_propose_drop_slots(region_id="tray_zone", item_footprint_xy_m=[0.05, 0.05])
    pm = mcp.preview_motion(arm="arm", waypoints_xyz_m=[[0.35, 0.0, 0.20]])
    bp = aff.get("best_proposal") or {}
    bs = slots.get("best_slot") or {}
    return {
        "status": "paused_for_operator",
        "summary": "Read-only probe collected geometry and dry-run diagnostics across multiple entities and receptacles; unresolved or refused checks remain on secondary candidates. No physical actuation performed in R2.",
        "facts": {
            "physical_actuation": False,
            "mcp_calls": 6,
            "transfer_certified": False,
            "robot_step": st.get("step_id", 0),
            "scene_entities": len(eids),
            "plate_grasp": {
                "grasp_xyz_m": bp.get("grasp_xyz_m"),
                "jaw_yaw_rad": bp.get("jaw_yaw_rad"),
                "required_jaw_width_m": bp.get("required_jaw_width_m"),
            },
            "drop_slot": {
                "drop_xyz_m": bs.get("drop_xyz_m") or bs.get("place_xyz_m") or bs.get("xyz_m"),
                "recommended_yaw_rad": bs.get("recommended_yaw_rad"),
            },
            "preview_ok": pm.get("ok"),
            "extra_1": {"a": 1},
            "extra_2": {"b": 2},
            "extra_3": {"c": 3},
            "extra_4": {"d": 4},
            "extra_5": {"e": 5},
            "extra_6": {"f": 6},
            "extra_7": {"g": 7},
            "oversized_debug_blob": ["x" * 160 for _ in range(30)],
        },
    }
"""
        finding = rt.execute_probe(probe_src, task_id="reach", seed=0, round_idx=2)
        assert finding["ast_compliant"] is True and finding["runtime_error"] is None, finding
        empirical_traces = [finding["mcp_trace"]]
        compact_finding = {k: v for k, v in finding.items() if k != "mcp_trace"}

        kb.record_discovery_and_probe(
            embodiment_id=contract.execution_authority,
            evidence_source=contract.evidence_source,
            mcp_tools_sha256=contract.mcp_tools_sha256,
            tools=world.policy_tools(),
            task_id="reach",
            round_idx=2,
            probe_source=probe_src,
            finding=compact_finding,
            obs_snapshot=obs,
            mcp_trace=finding["mcp_trace"],
        )
        facts_md = kb.read_text_file("FACTS.md")
        for required_tok in ("jaw_yaw_rad", "grasp_xyz_m", "drop_xyz_m", "recommended_yaw_rad"):
            assert required_tok in facts_md, facts_md
        assert len(facts_md) < 4500

        prompt = evo._build_policy_prompt(
            contract=contract,
            task_instruction="Place plate onto tray_zone",
            obs=obs,
            findings=[compact_finding],
            empirical_traces=empirical_traces,
            baseline_source=None,
            baseline_evidence=None,
            regression_notes=(),
        )
        ledger_header = "EMPIRICAL TOOL OUTPUT-KEY & NESTED-FIELD LEDGER (measured live on host):\n"
        assert ledger_header in prompt
        ledger_line = prompt.split(ledger_header, 1)[1].split("\n\n", 1)[0]
        parsed_ledger = json.loads(ledger_line)
        assert "__more_keys__" not in ledger_line
        for tname in ("es_query_affordances", "es_propose_drop_slots", "es_get_scene_summary", "preview_motion"):
            t_entry = parsed_ledger[tname]
            obs_ks = t_entry["observed_keys"]
            assert all(not str(x).startswith("...+") for x in obs_ks), (tname, obs_ks)
            assert "__more_keys__" not in obs_ks, (tname, obs_ks)
            assert "observed_nested_keys" in t_entry, (tname, t_entry)
        assert len(parsed_ledger["es_query_affordances"]["observed_keys"]) > 6
        aff_nested = parsed_ledger["es_query_affordances"]["observed_nested_keys"]["best_proposal"]
        assert "jaw_yaw_rad" in aff_nested and "grasp_xyz_m" in aff_nested, aff_nested
        slot_nested = parsed_ledger["es_propose_drop_slots"]["observed_nested_keys"]["best_slot"]
        assert "recommended_yaw_rad" in slot_nested and ("drop_xyz_m" in slot_nested or "place_xyz_m" in slot_nested or "xyz_m" in slot_nested), slot_nested
        pm_nested = parsed_ledger["preview_motion"]["observed_nested_keys"]["swept_clearance"]
        assert "decision" in pm_nested and "unknown_cause" in pm_nested, pm_nested

        # Also verify EXPLORATION FINDINGS section preserved plate_grasp and drop_slot past the 4 scalar flags!
        findings_section = prompt.split("EXPLORATION FINDINGS:\n", 1)[1].split("\n\n", 1)[0]
        for required_tok in ("jaw_yaw_rad", "grasp_xyz_m", "drop_xyz_m", "recommended_yaw_rad"):
            assert required_tok in findings_section, findings_section
    finally:
        bridge.close()


def test_sira_1kk_repair_diagnostics_preserve_nested_tail_calls_refusal_args_and_step_budget(tmp_path: Path) -> None:
    """`sira-1kk`: Verify Stage-1 repair `FAILURE DIAGNOSTICS` preserves nested `tail_calls[*]`,
    `anomalous_and_negative_calls[*]`, `actuation_timeline[*]`, `step_budget.by_tool`, and
    `dry_run_preview_refusals_info_only[*].arguments` without collapsing them into `\"{...6 keys}\"`.
    """
    import json

    ws_dir = tmp_path / "ws_1kk"
    world = EmbodiedWorld(driver=_MiniArmDriver(), include_harness_tools=True)
    world.reset_episode("reach", seed=0)
    contract = world.discover_contract()
    obs = world.read_initial_observation()
    kb = ExecutableKnowledge(ws_dir)
    rt = GovernedRuntime(world, journal_path=ws_dir / "runtime" / "wal.sqlite", knowledge=kb)
    evo = EvolutionEngine(
        objective=Objective(envelope=VariationEnvelope(dev_task_id="reach", dev_seed=0, split_kind="seen_dev")),
        world=world,
        knowledge=kb,
        runtime=rt,
        workspace_dir=ws_dir,
    )

    bad_src = (
        "def run_policy(mcp, params):\n"
        "    mcp.preview_motion(arm='arm', waypoints_xyz_m=[[0.95, 0.0, 0.20]])\n"
        "    mcp.move_arms(waypoints_by_arm={'arm': [[0.20, 0.0, 0.20]]}, command_id='m1')\n"
        "    return {'status': 'failed_yaw'}\n"
    )
    ev = rt.execute_episode(bad_src, task_id="reach", seed=0, run_tag="s1-1kk")
    assert not ev.task_passed
    prompt = evo._build_policy_prompt(
        contract=contract,
        task_instruction="Reach x=0.35",
        obs=obs,
        findings=(),
        empirical_traces=[ev.mcp_trace],
        baseline_source=bad_src,
        baseline_evidence=ev,
        regression_notes=(),
    )
    diag_raw = prompt.split("FAILURE DIAGNOSTICS:\n", 1)[1].split("\n\n", 1)[0]
    diag = json.loads(diag_raw)
    cd = diag["causal_digest"]
    assert isinstance(cd["tail_calls"][0], dict) and "action" in cd["tail_calls"][0]
    assert isinstance(cd["actuation_timeline"][0], dict) and "action" in cd["actuation_timeline"][0]
    assert isinstance(cd["anomalous_and_negative_calls"][0], dict) and "action" in cd["anomalous_and_negative_calls"][0]
    assert isinstance(cd["step_budget"]["by_tool"], list) and len(cd["step_budget"]["by_tool"]) >= 2
    for v in cd["step_budget"]["by_tool"]:
        assert isinstance(v, dict) and "tool" in v
    ref0 = diag["dry_run_preview_refusals_info_only"][0]
    assert isinstance(ref0["arguments"], dict) and "waypoints_xyz_m" in ref0["arguments"]

    # --- Long 261-call simulator receipt projection (`sira-1kk` arch counterexample) + capacity parseability + clear & irreducibly-unknown controls ---
    from sira.execution_evidence import ExecutionEvidence
    from sira.self_audit import build_causal_episode_digest, compact_json_preview, extract_empirical_tool_ledger

    def _build_261_sim_trace() -> list[dict[str, Any]]:
        tr: list[dict[str, Any]] = [
            {
                "step": 1, "action": "get_robot_state", "arguments": {}, "state": "done", "read_only": True,
                "result_keys": ["instruction", "remaining_steps", "step_id"],
                "result_preview": '{"instruction": "put the carrot on the plate.", "step_id": 0, "remaining_steps": 100}',
                "telemetry": {"rem": 100, "step_id": 0},
            },
            {
                "step": 2, "action": "es_get_scene_summary", "arguments": {}, "state": "ok", "read_only": True,
                "result_keys": ["cursor", "decision", "entity_states_3d", "status"],
                # Simulate legacy 960-char mid-token clipped preview to verify partial cursor recovery too
                "result_preview": ('{"status": "ok", "decision": "ok", "cursor": {"scene_id": "sira_scene", "epoch": 1, "revision": 3}, "blob": "' + ("x" * 900))[:957] + "...",
            },
            {
                "step": 3, "action": "es_register_receptacle", "arguments": {}, "state": "ok", "read_only": True,
                "result_keys": ["cursor", "decision", "status"],
                "result_preview": '{"status": "ok", "decision": "registered", "reason": "ok", "cursor": {"scene_id": "sira_scene", "epoch": 1, "revision": 3}}',
            },
            {
                "step": 4, "action": "es_query_affordances", "arguments": {}, "state": "ok", "read_only": True,
                "result_keys": ["cursor", "decision", "status"],
                "result_preview": '{"status": "ok", "decision": "ready", "reason": "grasp_body_affordance_certified", "cursor": {"scene_id": "sira_scene", "epoch": 1, "revision": 3}}',
            },
            {
                "step": 5, "action": "es_propose_drop_slots", "arguments": {}, "state": "ok", "read_only": True,
                "result_keys": ["cursor", "decision", "status"],
                "result_preview": '{"status": "ok", "decision": "ok", "reason": "collision_free_drop_slots_certified", "cursor": {"scene_id": "sira_scene", "epoch": 1, "revision": 3}}',
            },
        ]
        # Interleave 32 more get_robot_state calls + 90 out_of_camera_fov + 78 foreground_occlusion + 56 blocked AT THE END (so tail[-8:] has ZERO unknown_cause!)
        step_i = 5
        specs = ([("unknown", "out_of_camera_fov")] * 90) + ([("unknown", "foreground_occlusion")] * 78) + ([("blocked", None)] * 56)
        rs_added = 0
        for idx_s, (dec, ucause) in enumerate(specs):
            if idx_s % 7 == 0 and rs_added < 32:
                step_i += 1
                rs_added += 1
                tr.append(
                    {
                        "step": step_i, "action": "get_robot_state", "arguments": {}, "state": "done", "read_only": True,
                        "result_keys": ["instruction", "remaining_steps", "step_id"],
                        "result_preview": '{"instruction": "put the carrot on the plate.", "step_id": 0, "remaining_steps": 100}',
                        "telemetry": {"rem": 100, "step_id": 0},
                    }
                )
            step_i += 1
            prev_obj = {
                "ok": True, "status": "done", "physical_steps": 0,
                "telemetry": {"jaw_symmetry_period_rad": 3.1416, "commanded_yaw_rad": -1.5784, "resolved_yaw_rad": 1.5632, "checks": ["workspace_bounds", "urdf_ik"]},
                "swept_clearance": {
                    "decision": dec, "raw_decision": dec, "unknown_cause": ucause,
                    "measured_collision_detected": dec == "blocked", "safe_travel_fraction": 0.25,
                    "safe_travel_distance_m": 0.0434, "total_path_length_m": 0.1736, "min_clearance_m": None,
                    "observed_free_ratio": 0.72, "first_blocking_segment": 0, "__more_keys__": 16,
                },
            }
            tr.append(
                {
                    "step": step_i, "action": "preview_motion", "arguments": {"arm": "arm", "waypoints_xyz_m": [[0.38, 0.14, 0.12, 1.56]]},
                    "state": "done", "read_only": True,
                    "result_keys": ["ok", "physical_steps", "status", "swept_clearance", "telemetry"],
                    "nested_result_keys": {"swept_clearance": ["cursor", "decision", "reason", "reobservation_hint", "unknown_cause"]},
                    "result_preview": json.dumps(prev_obj),
                }
            )
        assert len(tr) == 261
        return tr

    traces_to_verify: list[tuple[str, Sequence[Mapping[str, Any]]]] = [("synthetic-261", _build_261_sim_trace())]
    arch_dir = Path(__file__).resolve().parents[1] / "workspaces" / "self-evolution-audit-RwS0ts" / "sim-budget-sensitivity"
    if arch_dir.is_dir():
        for rec_p in sorted(arch_dir.glob("sira-evidence-sensitivity-*.json")):
            rec_d = json.loads(rec_p.read_text(encoding="utf-8"))
            traces_to_verify.append((str(rec_d["evidence_id"]), rec_d["mcp_trace"]))

    for ev_id_long, long_trace in traces_to_verify:
        rebuilt_cd = build_causal_episode_digest(long_trace)
        ev_long = ExecutionEvidence(
            evidence_id=ev_id_long, task_id="all1_plate", seed=0, split_kind="seen_dev",
            skill_sha256="a" * 64, author_origin="llm_repair", world_contract=contract.to_dict(),
            ast_compliant=True, task_passed=False, score_100=0.0, verifier_result={"passed": False},
            attribution={"layer": "policy", "code": "zero_actuation_self_block", "auto_repair_eligible": True, "summary": "261 calls without actuation"},
            total_calls=len(long_trace), non_readonly_calls=0, physical_steps=0, p95_call_ms=2.0,
            causal_digest=rebuilt_cd, mcp_trace=tuple(long_trace),
        )
        long_prompt = evo._build_policy_prompt(
            contract=contract, task_instruction="put the carrot on the plate.", obs={},
            findings=(), empirical_traces=[long_trace], baseline_source=bad_src,
            baseline_evidence=ev_long, regression_notes=(),
        )
        long_diag_raw = long_prompt.split("FAILURE DIAGNOSTICS:\n", 1)[1].split("\n\n", 1)[0]
        long_diag = json.loads(long_diag_raw)
        long_cd = long_diag["causal_digest"]
        assert long_cd["receipt_ref"] == f"sira-evidence-{ev_id_long}.json"
        by_reason = {(row["tool"], row["decision"], row["reason"]): row for row in long_cd["decision_outcomes"]}
        fov_row = by_reason[("preview_motion", "unknown", "out_of_camera_fov")]
        occ_row = by_reason[("preview_motion", "unknown", "foreground_occlusion")]
        blk_row = by_reason[("preview_motion", "blocked", None)]
        assert fov_row["count"] == 90 and fov_row["first_step"] >= 1 and fov_row["cursor"]["scene_id"] == "sira_scene"
        assert occ_row["count"] == 78 and occ_row["first_step"] >= 1 and occ_row["cursor"]["scene_id"] == "sira_scene"
        assert blk_row["count"] == 56 and blk_row["cursor"]["scene_id"] == "sira_scene"

        # Empirical ledger & prompt section also retain BOTH reason values and counts
        ledger_long = extract_empirical_tool_ledger([long_trace])
        pm_outcomes = ledger_long["tools"]["preview_motion"]["observed_outcomes"]
        assert pm_outcomes["unknown:out_of_camera_fov"] == 90
        assert pm_outcomes["unknown:foreground_occlusion"] == 78
        assert pm_outcomes["blocked"] == 56
        assert '"unknown:out_of_camera_fov": 90' in long_prompt
        assert '"unknown:foreground_occlusion": 78' in long_prompt

        # Capacity parseability check across strict character caps (guaranteed valid JSON at capacity)
        for cap_chars in (6400, 2400, 1200, 320, 64):
            s_cap = compact_json_preview(long_diag, max_chars=cap_chars, max_depth=7, max_dict_items=28)
            assert len(s_cap) <= cap_chars
            parsed_cap = json.loads(s_cap)
            assert isinstance(parsed_cap, dict)

    # Positive `clear` control vs irreducibly `unknown` control (zero fabricated reason!)
    clear_trace = [
        {
            "step": 1, "action": "preview_motion", "arguments": {"arm": "arm", "waypoints_xyz_m": [[0.25, 0.0, 0.2]]},
            "state": "done", "read_only": True,
            "result_preview": json.dumps({"ok": True, "status": "done", "swept_clearance": {"decision": "clear", "reason": "swept_volume_verified_free", "cursor": {"scene_id": "sira_scene", "epoch": 1, "revision": 1}}}),
        }
    ]
    cd_clear = build_causal_episode_digest(clear_trace, receipt_ref="sira-evidence-clear.json")
    assert cd_clear["anomalous_and_negative_calls"] == []
    assert cd_clear["decision_outcomes"][0]["decision"] == "clear"
    assert cd_clear["decision_outcomes"][0]["cursor"] == {"scene_id": "sira_scene", "epoch": 1, "revision": 1}

    irred_unknown_trace = [
        {
            "step": 1, "action": "preview_motion", "arguments": {"arm": "arm", "waypoints_xyz_m": [[0.25, 0.0, 0.2]]},
            "state": "done", "read_only": True,
            "result_preview": json.dumps({"ok": True, "status": "done", "swept_clearance": {"decision": "unknown", "unknown_cause": None, "reason": None, "cursor": {"scene_id": "sira_scene", "epoch": 1, "revision": 1}}}),
        }
    ]
    cd_unk = build_causal_episode_digest(irred_unknown_trace, receipt_ref="sira-evidence-unk.json")
    assert cd_unk["decision_outcomes"][0]["decision"] == "unknown"
    assert cd_unk["decision_outcomes"][0]["reason"] is None
    assert cd_unk["decision_outcomes"][0]["reason_unspecified"] is True
    assert extract_empirical_tool_ledger([irred_unknown_trace])["tools"]["preview_motion"]["observed_outcomes"] == {"unknown:unspecified": 1}

    # --- Overloaded repair prompt (terminal obs + 8 schema_key_misses + 4 dry_run_refusals + 46 calls) & live sixprim-v4 replay (`sira-1kk` comment #3) ---
    bulky_snap = {
        "instruction": "put the carrot on the plate.",
        "initial": {"phase": "initial_after_reset", "step_id": 0, "camera_views": [], "omitted_camera_views_reason": None, "observation": {"get_robot_state": {"blob": "y" * 2400, "extra": {f"k{i}": i for i in range(16)}}}},
        "terminal": {"phase": "terminal_after_execution", "physical_steps": 18, "total_calls": 46, "camera_views": [], "omitted_camera_views_reason": None, "observation": {"get_robot_state": {"blob": "z" * 2800, "extra": {f"t{i}": [i, i + 1] for i in range(18)}}}},
    }
    synth_misses = tuple({"step": i + 1, "tool": "es_propose_drop_slots", "missing_key": f"slot_key_{i}", "declared_keys": ["status", "decision", "slots", "cursor"]} for i in range(8))
    synth_dry_refs = tuple({"step": 10 + i, "tool": "preview_motion", "violated_limit": "urdf_ik_unreachable", "arguments": {"arm": "arm", "waypoints_xyz_m": [[0.38, 0.14, 0.12 + 0.03 * i, 1.56]]}} for i in range(4))
    overload_cases: list[tuple[str, ExecutionEvidence]] = [
        (
            "synth-overloaded-it",
            ExecutionEvidence(
                evidence_id="synth-overload", task_id="all1_plate", seed=0, split_kind="seen_dev", skill_sha256="b" * 64,
                author_origin="llm_repair", world_contract=contract.to_dict(), ast_compliant=True, task_passed=False, score_100=0.0,
                verifier_result={"passed": False, "summary": "carrot not on plate"},
                attribution={"layer": "policy", "code": "schema_key_miss", "auto_repair_eligible": True, "summary": "x" * 220},
                total_calls=261, non_readonly_calls=4, physical_steps=18, p95_call_ms=3.0,
                dry_run_refusals=synth_dry_refs, schema_key_misses=synth_misses,
                causal_digest=build_causal_episode_digest(traces_to_verify[0][1], schema_key_misses=synth_misses),
                mcp_trace=tuple(traces_to_verify[0][1]),
            ),
        )
    ]
    from sira.probing import build_failure_hypothesis_ledger

    for ws_tag in ("ladder-simpler-sixprim-v4", "ladder-simpler-sixprim-v5"):
        v_dir = Path(__file__).resolve().parents[1] / "workspaces" / ws_tag / "recordings"
        if v_dir.is_dir():
            for v_p in sorted(v_dir.glob("sira-evidence-s1-all1_plate-it*-s0-*.json")):
                d_v = json.loads(v_p.read_text(encoding="utf-8"))
                tr_v = list(d_v.get("mcp_trace") or ())
                misses_v = tuple(d_v.get("schema_key_misses") or ())
                overload_cases.append((
                    f"{ws_tag}:{v_p.name}",
                    ExecutionEvidence(
                        evidence_id=str(d_v.get("evidence_id") or v_p.stem), task_id=str(d_v.get("task_id") or "all1_plate"),
                        seed=int(d_v.get("seed") or 0), split_kind="seen_dev", skill_sha256=str(d_v.get("skill_sha256") or ("c" * 64)),
                        author_origin="llm_repair", world_contract=contract.to_dict(), ast_compliant=True, task_passed=False, score_100=0.0,
                        verifier_result=dict(d_v.get("verifier_result") or {"passed": False}),
                        attribution=dict(d_v.get("attribution") or {"layer": "policy", "code": "failed", "auto_repair_eligible": True}),
                        total_calls=len(tr_v), non_readonly_calls=int(d_v.get("non_readonly_calls") or 0),
                        physical_steps=int(d_v.get("physical_steps") or 0), p95_call_ms=2.0,
                        actuation_refusals=tuple(d_v.get("actuation_refusals") or ()),
                        dry_run_refusals=tuple(d_v.get("dry_run_refusals") or ()),
                        schema_key_misses=misses_v,
                        causal_digest=build_causal_episode_digest(tr_v, schema_key_misses=misses_v, spatial_cursors=d_v.get("spatial_cursors") or ()),
                        mcp_trace=tuple(tr_v),
                    ),
                ))

    sample_probe_out = ({"supported_hypothesis_id": "h1_visibility_or_viewpoint_gap", "selected_decision": "repair_in_fov_corridor_or_reobserve", "resolution_status": "resolved_h1", "verified_host_calls": 2, "observed_projections": [{"step": 1, "tool": "preview_motion", "decision": "clear", "reason": "ok"}]},)
    for case_lbl, ov_ev in overload_cases:
        hl_live = build_failure_hypothesis_ledger(ov_ev, world.policy_tools())
        ov_prompt = evo._build_policy_prompt(
            contract=contract, task_instruction="put the carrot on the plate.", obs=obs, findings=(),
            empirical_traces=[ov_ev.mcp_trace], baseline_source=bad_src, baseline_evidence=ov_ev,
            regression_notes=(), dev_init_group={"task_id": "all1_plate", "seed": 0, "step_id": 0}, repair_snapshot=bulky_snap,
            hypothesis_ledger=hl_live, discriminative_probes=sample_probe_out,
        )
        assert not evo._last_prompt_evidence_incomplete, f"{case_lbl} triggered evidence_incomplete"
        ov_diag_raw = ov_prompt.split("FAILURE DIAGNOSTICS:\n", 1)[1].split("\n\n", 1)[0]
        assert len(ov_diag_raw) <= 7600, f"{case_lbl} exceeded 7600 chars: {len(ov_diag_raw)}"
        ov_diag = json.loads(ov_diag_raw)
        assert "__more_keys__" not in ov_diag, f"{case_lbl} dropped top-level keys"
        for req_top in ("schema_key_misses", "dry_run_preview_refusals_info_only", "subroutine_analysis", "causal_digest", "attribution", "hypothesis_ledger", "discriminative_probes"):
            assert req_top in ov_diag, f"{case_lbl} missing top-level {req_top}"
        assert "<dict len=" not in ov_diag_raw and "<list len=" not in ov_diag_raw, f"{case_lbl} emitted placeholder in {ov_diag_raw}"
        ov_cd = ov_diag["causal_digest"]
        for list_k in ("decision_outcomes", "tail_calls", "anomalous_and_negative_calls", "actuation_timeline"):
            for el in ov_cd.get(list_k) or ():
                assert isinstance(el, dict), f"{case_lbl} collapsed {list_k} item to {el!r}"
        for dref in ov_diag["dry_run_preview_refusals_info_only"]:
            assert isinstance(dref, dict) and isinstance(dref.get("arguments"), dict), f"{case_lbl} collapsed dry_run arguments: {dref!r}"
        if case_lbl == "synth-overloaded-it" or (case_lbl.startswith("ladder-simpler-sixprim-v4:") and "it0" in case_lbl):
            assert "foreground_occlusion" in ov_diag_raw
        if case_lbl == "synth-overloaded-it" or (case_lbl.startswith("ladder-simpler-sixprim-v4:") and "it2" in case_lbl):
            assert "out_of_camera_fov" in ov_diag_raw and "foreground_occlusion" in ov_diag_raw
        if case_lbl.startswith("ladder-simpler-sixprim-v5:"):
            assert "robot_self_occlusion" in ov_diag_raw
            if "it3" in case_lbl:
                assert "non_planar_tilt_unsupported" in ov_diag_raw


def test_sira_tf3_and_y86_order_independent_output_contract_digest_stage2_gates_and_runtime_validation(
    tmp_path: Path,
) -> None:
    """`sira-tf3` & `sira-y86`:
    - Order- & prose-independent MCP input+output+annotations contract digest + structural Stage-2 pre-policy gate
      + read-only legacy v1 EKB migration check without mutating old evidence.
    - Producer (`McpServer`) and consumer (`GovernedMcpProxy` across local & external HTTP transport) runtime
      `outputSchema` enforcement (required, strict types separating bool vs number, nullable unions, nested objects/arrays),
      attributed to `infrastructure/mcp_output_contract_violation` (`auto_repair_eligible=False`) and blocked from
      execution branches and `FACTS.md`.
    """
    import json
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import threading

    from sira.agent_engine import SiraAgentEngine
    from sira.knowledge_base import AuditTraceStore, ExecutableKnowledgeBase
    from sira.mcp_protocol import (
        McpClient,
        McpServer,
        McpToolSpec,
        check_mcp_contract_compatibility,
        compute_legacy_mcp_tools_sha256_v1,
        compute_mcp_tools_sha256,
    )
    import tools.run_cap_workspace as runner

    def _make_meas_server(val_type: str, *, val_to_return: Any, reverse_order: bool = False, prose_suffix: str = "") -> tuple[McpServer, list[int]]:
        calls = [0]
        srv = McpServer("meas_host", embodiment_meta={"execution_authority": "meas_host", "evidence_source": "fixture"})
        t_meas = (
            McpToolSpec(
                name="read_measurement",
                description=f"Read calibrated sensor value.{prose_suffix}",
                input_schema={"type": "object", "properties": {}, "additionalProperties": False},
                output_schema={
                    "type": "object",
                    "required": ["value"],
                    "additionalProperties": False,
                    "properties": {
                        "value": {"type": val_type},
                        "nullable_note": {"type": ["string", "null"]},
                        "samples": {"type": "array", "items": {"type": "object", "required": ["v"], "properties": {"v": {"type": "number"}}}},
                    },
                },
                read_only=True,
                idempotent=True,
                initial_observation=True,
            ),
            lambda _a: (calls.__setitem__(0, calls[0] + 1) or val_to_return),
        )
        t_ping = (
            McpToolSpec(
                name="aux_status",
                description=f"Read auxiliary status.{prose_suffix}",
                input_schema={"type": "object", "properties": {}, "additionalProperties": False},
                output_schema={"type": "object", "required": ["ok"], "properties": {"ok": {"type": "boolean"}}},
                read_only=True,
                idempotent=True,
            ),
            lambda _a: {"ok": True},
        )
        for spec, fn in ([t_ping, t_meas] if reverse_order else [t_meas, t_ping]):
            srv.register_tool(spec, fn)
        return srv, calls

    srv_num, _ = _make_meas_server("number", val_to_return={"value": 1.25, "nullable_note": None, "samples": [{"v": 1.25}]})
    srv_reordered, _ = _make_meas_server("number", val_to_return={"value": 1.25}, reverse_order=True, prose_suffix=" Updated docs.")
    srv_str, calls_str = _make_meas_server("string", val_to_return={"value": "fixture-text"})

    w_num = EmbodiedWorld(server=srv_num)
    w_reord = EmbodiedWorld(server=srv_reordered)
    w_str = EmbodiedWorld(server=srv_str)
    c_num = w_num.discover_contract()
    c_reord = w_reord.discover_contract()
    c_str = w_str.discover_contract()

    # 1. Order & prose independence vs output-type sensitivity
    assert c_num.mcp_tools_sha256 == c_reord.mcp_tools_sha256
    assert c_num.mcp_tools_sha256 != c_str.mcp_tools_sha256

    # 2. Pre-policy Stage-2 block on breaking outputSchema change across BOTH GovernedRuntime and execute_compiled_policy (0 calls!)
    pol_read = "def run_policy(mcp, params):\n    r = mcp.read_measurement()\n    return {'v': r['value']}\n"
    rt_str = GovernedRuntime(w_str, journal_path=tmp_path / "tf3.sqlite")
    ev_drift = rt_str.execute_episode(pol_read, task_id="t0", seed=0, reset_before_exec=False, verify_after_exec=False, expected_contract=c_num)
    assert calls_str[0] == 0
    assert ev_drift.total_calls == 0 and ev_drift.infra_failure is True
    assert ev_drift.attribution["code"] == "post_reset_contract_drift"
    assert "incompatible_output_type:read_measurement.value" in (ev_drift.runtime_error or "")

    s2_res = SiraAgentEngine.execute_compiled_policy(
        source=pol_read,
        journal_path=tmp_path / "tf3_s2.sqlite",
        server=srv_str,
        expected_contract=c_num,
    )
    assert calls_str[0] == 0
    assert s2_res["contract_compatible"] is False
    assert any("incompatible_output_type:read_measurement.value" in r for r in s2_res["contract_issues"])

    # 3. Compatible extension (optional input + extra output field + optional read-only tool) vs breaking required removal
    srv_ext = McpServer("meas_host", embodiment_meta={"execution_authority": "meas_host", "evidence_source": "fixture"})
    srv_ext.register_tool(
        McpToolSpec(
            name="read_measurement",
            description="Extended compatible measurement.",
            input_schema={"type": "object", "properties": {"unit": {"type": "string"}}, "additionalProperties": False},
            output_schema={
                "type": "object",
                "required": ["value"],
                "properties": {
                    "value": {"type": "number"},
                    "nullable_note": {"type": ["string", "null"]},
                    "samples": {"type": "array", "items": {"type": "object", "required": ["v"], "properties": {"v": {"type": "number"}}}},
                    "sensor_temp_c": {"type": "number"},
                },
            },
            read_only=True,
            idempotent=True,
        ),
        lambda _a: {"value": 2.5, "sensor_temp_c": 24.0},
    )
    srv_ext.register_tool(
        McpToolSpec(
            name="aux_status",
            description="Aux.",
            input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            output_schema={"type": "object", "required": ["ok"], "properties": {"ok": {"type": "boolean"}}},
            read_only=True,
            idempotent=True,
        ),
        lambda _a: {"ok": True},
    )
    srv_ext.register_tool(
        McpToolSpec(name="diag_info", description="Optional RO.", input_schema={"type": "object"}, read_only=True, idempotent=True),
        lambda _a: {"info": "ok"},
    )
    compat_ext = check_mcp_contract_compatibility(c_num.to_dict(), srv_ext.list_tools_dicts())
    assert compat_ext["compatible"] is True and compat_ext["mode"] == "compatible_extension"

    # 4. Legacy v1 EKB migration check without silently rewriting old meta.json / SKILL.md on disk
    ws_leg = tmp_path / "ws_legacy_ekb"
    traces_leg = AuditTraceStore(ws_leg)
    traces_leg.append_llm_call({
        "call_id": 1, "iter_index": 0, "origin": "llm_compile", "provider": "fixture", "model": "fixture-v1",
        "prompt": "p", "prompt_chars": 1, "raw_response": pol_read, "response_chars": len(pol_read), "extracted_source": pol_read,
    })
    kb_leg = ExecutableKnowledgeBase(ws_leg)
    kb_leg.begin_session_branch("meas_host", "t0")
    v1_sha = compute_legacy_mcp_tools_sha256_v1(srv_num.list_tools_dicts())
    kb_leg.promote_verified_skill_to_main(
        embodiment_id="meas_host", evidence_source="fixture", mcp_tools_sha256=v1_sha,
        task_id="t0", task_instruction="Read sensor", policy_source=pol_read,
        verify_result={"passed": True}, verified_seeds=(0,), min_verified_seeds=1, charter_satisfied=True,
    )
    meta_p = ws_leg / "knowledge" / "skills" / "meas_host" / "t0" / "meta.json"
    # Simulate pre-v2 legacy meta.json (no mcp_contract_version, no mcp_tool_contracts) committed on main
    legacy_meta = json.loads(meta_p.read_text(encoding="utf-8"))
    legacy_meta.pop("mcp_contract_version", None)
    legacy_meta.pop("mcp_tool_contracts", None)
    meta_p.write_text(json.dumps(legacy_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    kb_leg.commit_if_dirty("test: freeze legacy v1 meta fixture")
    before_bytes = meta_p.read_bytes()

    srv_prose, _ = _make_meas_server("number", val_to_return={"value": 1.25}, reverse_order=False, prose_suffix=" Updated docs.")
    (sk_same_in,) = kb_leg.list_skills(current_embodiment="meas_host", current_tools_sha=c_num.mcp_tools_sha256, current_tools=srv_prose.list_tools_dicts())
    assert sk_same_in["status"] == "stale_contract"
    assert sk_same_in["contract_compatibility"]["mode"] == "legacy_v1_unpinned_output"
    assert sk_same_in["contract_compatibility"]["legacy_v1_input_compatible"] is True
    assert meta_p.read_bytes() == before_bytes  # ZERO silent rewrite of old evidence!
    # Breaking input change on legacy v1 record -> explicit legacy_v1_mismatch without rewriting old evidence
    (sk_diff_in,) = kb_leg.list_skills(current_embodiment="meas_host", current_tools_sha=c_num.mcp_tools_sha256, current_tools=srv_ext.list_tools_dicts())
    assert sk_diff_in["status"] == "stale_contract"
    assert sk_diff_in["contract_compatibility"]["mode"] == "legacy_v1_mismatch"
    assert sk_diff_in["contract_compatibility"]["legacy_v1_input_compatible"] is False
    assert meta_p.read_bytes() == before_bytes
    with pytest.raises(ValueError, match="legacy_v1_unpinned_output_schema"):
        runner.verify_sira_policy_provenance(
            ws_dir=ws_leg, policy_source=pol_read, current_embodiment="meas_host",
            current_tools_sha=c_num.mcp_tools_sha256, current_evidence="fixture", current_tools=srv_num.list_tools_dicts(),
        )

    # 5. sira-y86 Producer boundary (McpServer) & Consumer boundary (external HTTP server bypassing McpServer check)
    # 5a. Compliant number + null + nested array-of-objects passes
    ev_ok = GovernedRuntime(w_num, journal_path=tmp_path / "y86_ok.sqlite").execute_episode(
        pol_read, task_id="t0", seed=0, reset_before_exec=False, verify_after_exec=False,
    )
    assert ev_ok.runtime_error is None and ev_ok.return_value == {"v": 1.25}

    # 5b. Producer boundary: handler returns string / bool-as-number / bad nested item for declared required number
    for bad_ret in ({"value": "fixture-text"}, {"value": True}, {"value": 1.0, "samples": [{"v": "bad"}]}, {}):
        srv_bad_prod, _ = _make_meas_server("number", val_to_return=bad_ret)
        rpc_out = srv_bad_prod.handle_rpc({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "read_measurement", "arguments": {}}})
        assert "error" in rpc_out and rpc_out["error"]["data"]["kind"] == "mcp_output_contract_violation"
        ev_bad_p = GovernedRuntime(EmbodiedWorld(server=srv_bad_prod), journal_path=tmp_path / "y86_prod.sqlite").execute_episode(
            pol_read, task_id="t0", seed=0, reset_before_exec=False, verify_after_exec=False,
        )
        assert ev_bad_p.infra_failure is True and ev_bad_p.task_passed is False
        assert ev_bad_p.return_value is None
        assert ev_bad_p.attribution["layer"] == "infrastructure"
        assert ev_bad_p.attribution["code"] == "mcp_output_contract_violation"
        assert ev_bad_p.attribution["auto_repair_eligible"] is False

    # 5c. Consumer boundary over live external HTTP transport (external server returns isError=False with wrong type!)
    ext_tool_dict = srv_num.list_tools_dicts()[0]

    class _ExternalBadHttpHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            m = req.get("method")
            if m == "initialize":
                res: dict[str, Any] = {"protocolVersion": "2025-03-26", "capabilities": {}, "serverInfo": {"name": "ext_http", "evidence_source": "fixture"}}
            elif m == "tools/list":
                res = {"tools": [ext_tool_dict]}
            elif m == "resources/list":
                res = {"resources": []}
            else:
                res = {"content": [{"type": "text", "text": '{"value": "fixture-text"}'}], "structuredContent": {"value": "fixture-text"}, "isError": False}
            body = json.dumps({"jsonrpc": "2.0", "id": req.get("id"), "result": res}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = HTTPServer(("127.0.0.1", 0), _ExternalBadHttpHandler)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        http_cli = McpClient(transport="http", url=f"http://127.0.0.1:{httpd.server_port}/mcp", timeout_s=5.0)
        w_ext = EmbodiedWorld(mcp_client=http_cli)
        obs_ext = w_ext.read_initial_observation()
        assert "read_measurement" not in obs_ext and "read_measurement" in obs_ext.get("_initial_observation_errors", {})
        rt_ext = GovernedRuntime(w_ext, journal_path=tmp_path / "y86_http.sqlite")
        ev_ext = rt_ext.execute_episode(pol_read, task_id="t0", seed=0, reset_before_exec=False, verify_after_exec=False)
        assert ev_ext.return_value is None and ev_ext.infra_failure is True
        assert ev_ext.attribution["code"] == "mcp_output_contract_violation"
        assert "consumer_proxy" in ev_ext.attribution["summary"]

        # Probe calling the violating external tool must NOT enter FACTS.md
        kb_ext = ExecutableKnowledgeBase(tmp_path / "ws_y86_probe")
        pr_res = rt_ext.execute_probe("def run_probe(mcp):\n    return mcp.read_measurement()\n", task_id="t0", seed=0)
        assert pr_res["output_contract_violations"] and pr_res["return_value"] is None
        kb_ext.record_discovery_and_probe(
            embodiment_id="ext_http", evidence_source="fixture", mcp_tools_sha256=w_ext.discover_contract().mcp_tools_sha256,
            tools=w_ext.policy_tools(), task_id="t0", round_idx=1,
            probe_source="def run_probe(mcp):\n    return mcp.read_measurement()\n",
            finding=pr_res, obs_snapshot=obs_ext, mcp_trace=pr_res["mcp_trace"],
        )
        assert "fixture-text" not in kb_ext.read_text_file("FACTS.md")
    finally:
        httpd.shutdown()
        httpd.server_close()

    # 5d. Controls: valid spatial `unknown` is NOT a contract violation; undeclared policy key read is `policy/schema_key_miss`; legacy tool without outputSchema passes
    srv_ctrl = McpServer("ctrl_host", embodiment_meta={"execution_authority": "ctrl_host", "evidence_source": "fixture"})
    srv_ctrl.register_tool(
        McpToolSpec(
            name="es_check_swept_clearance",
            description="Spatial clearance.",
            input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            output_schema={"type": "object", "required": ["decision"], "additionalProperties": False, "properties": {"decision": {"type": "string"}, "unknown_cause": {"type": ["string", "null"]}}},
            read_only=True,
            idempotent=True,
        ),
        lambda _a: {"decision": "unknown", "unknown_cause": "foreground_occlusion"},
    )
    srv_ctrl.register_tool(
        McpToolSpec(name="legacy_untyped", description="Legacy tool without outputSchema.", input_schema={"type": "object"}, output_schema=None, read_only=True, idempotent=True),
        lambda _a: {"arbitrary": [1, "two", None]},
    )
    rt_ctrl = GovernedRuntime(EmbodiedWorld(server=srv_ctrl), journal_path=tmp_path / "y86_ctrl.sqlite")
    ev_sp = rt_ctrl.execute_episode(
        "def run_policy(mcp, params):\n    u = mcp.legacy_untyped()\n    c = mcp.es_check_swept_clearance()\n    return {'d': c['decision'], 'u': len(u['arbitrary'])}\n",
        task_id="t0", seed=0, reset_before_exec=False, verify_after_exec=False,
    )
    assert ev_sp.runtime_error is None and ev_sp.return_value == {"d": "unknown", "u": 3}
    assert ev_sp.attribution["code"] != "mcp_output_contract_violation"

    ev_miss = rt_ctrl.execute_episode(
        "def run_policy(mcp, params):\n    c = mcp.es_check_swept_clearance()\n    k = 'nonexistent_' + 'field'\n    return {'bad': c.get(k)}\n",
        task_id="t0", seed=0, reset_before_exec=False, verify_after_exec=False,
    )
    assert ev_miss.attribution["layer"] == "policy" and ev_miss.attribution["code"] == "schema_key_miss"


def test_sira_pef_8h5_and_z20_probe_provenance_initial_obs_catalog_and_episode_bound_repair(tmp_path: Path) -> None:
    """`sira-pef`, `sira-8h5`, and `sira-z20`:
    - `sira-pef`: 0-call self-reports, ungrounded constants alongside real calls, receipt contradictions,
      unresolved `unknown` calls, valid derived values, and cross-seed transient isolation.
    - `sira-8h5`: `read_initial_observation` with/without ES (single-RPC dedup, write/req-param/harness exclusion,
      initial read error recording) and dynamic mounted-tool Round-1/repair prompts.
    - `sira-z20`: Episode/timepoint/candidate provenance on compile & repair observations and camera views,
      including the counterexample where an earlier verify seed (`seed=1`) fails and the last verify seed (`seed=2`) passes,
      plus camera-omitted control and single-seed positive path.
    """
    import base64
    import json
    import numpy as np
    from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame

    from sira.contracts import digest
    from sira.evidencescene_bridge import SiraEvidenceSceneBridge
    from sira.mcp_protocol import McpServer, McpToolSpec
    from sira.probing import classify_probe_finding_provenance
    from sira.robot_driver import RawSensorBundle

    # --- Part 1 (`sira-8h5`): Initial observation & catalog-aligned prompts across configs & negative controls ---
    drv_no_es = _MiniArmDriver()
    rpc_calls_no_es: list[str] = []
    w_no_es = EmbodiedWorld(driver=drv_no_es, es_bridge=None, include_harness_tools=True)
    w_no_es.reset_episode("reach", seed=0)
    orig_rpc_1 = w_no_es.mcp_client.rpc

    def _spy_rpc_1(method: str, params: Any = None) -> Any:
        if method == "tools/call" and isinstance(params, Mapping):
            rpc_calls_no_es.append(str(params.get("name")))
        return orig_rpc_1(method, params)

    w_no_es.mcp_client.rpc = _spy_rpc_1  # type: ignore[method-assign]
    obs_no_es = w_no_es.read_initial_observation()
    assert rpc_calls_no_es == ["get_robot_state"]
    assert "get_robot_state" in obs_no_es and obs_no_es["get_robot_state"]["instruction"] == "Reach x=0.35"

    # With ES mounted: both get_robot_state and bounded es_get_scene_summary read ONCE each
    class _CalibMiniArm(_MiniArmDriver):
        def read_raw_sensors(self) -> RawSensorBundle:
            b = super().read_raw_sensors()
            rgb = np.full((64, 64, 3), 160, dtype=np.uint8)
            dep = np.full((64, 64), 0.65, dtype=np.float32)
            K = np.array([[80.0, 0.0, 32.0], [0.0, 80.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            T = np.array([[0.0, -1.0, 0.0, 0.35], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.70], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
            fr = CalibratedRGBDFrame(camera_id="top", rgb_u8=rgb, depth_m=dep, intrinsics_3x3=K, world_from_camera_4x4=T, mount="fixed_world", fovy_deg=45.0, aspect=1.0)
            return RawSensorBundle(instruction=b.instruction, step_id=b.step_id, remaining_steps=b.remaining_steps, eef_poses_by_arm=b.eef_poses_by_arm, gripper_widths_by_arm=b.gripper_widths_by_arm, frames=(fr,))

    es_b = SiraEvidenceSceneBridge(scene_id="sira_8h5_es", clock_id="sim_clock")
    try:
        w_es = EmbodiedWorld(driver=_CalibMiniArm(), es_bridge=es_b, include_harness_tools=True)
        w_es.reset_episode("reach", seed=0)
        rpc_calls_es: list[str] = []
        orig_rpc_2 = w_es.mcp_client.rpc

        def _spy_rpc_2(method: str, params: Any = None) -> Any:
            if method == "tools/call" and isinstance(params, Mapping):
                rpc_calls_es.append(str(params.get("name")))
            return orig_rpc_2(method, params)

        w_es.mcp_client.rpc = _spy_rpc_2  # type: ignore[method-assign]
        obs_es = w_es.read_initial_observation()
        assert rpc_calls_es == ["get_robot_state", "es_get_scene_summary"]
        assert "entity_count" in obs_es["es_get_scene_summary"] and "entity_states_3d" not in obs_es["es_get_scene_summary"]

        kb_8h5 = ExecutableKnowledge(tmp_path / "ws_8h5")
        evo_no_es = EvolutionEngine(objective=Objective(), world=w_no_es, knowledge=kb_8h5, runtime=GovernedRuntime(w_no_es, journal_path=tmp_path / "j1.sqlite"), workspace_dir=tmp_path / "ws_8h5")
        ep_no_es = evo_no_es._build_explore_prompt(contract=w_no_es.discover_contract(), task_instruction="Reach", round_idx=1, total_rounds=1, obs=obs_no_es, prior_findings=())
        assert "es_propose_5d_affordance" not in ep_no_es
        assert "es_get_scene_summary" not in ep_no_es
        assert "`get_robot_state`" in ep_no_es and "`preview_motion`" in ep_no_es

        evo_es = EvolutionEngine(objective=Objective(), world=w_es, knowledge=kb_8h5, runtime=GovernedRuntime(w_es, journal_path=tmp_path / "j2.sqlite"), workspace_dir=tmp_path / "ws_8h5")
        ep_es = evo_es._build_explore_prompt(contract=w_es.discover_contract(), task_instruction="Reach", round_idx=1, total_rounds=1, obs=obs_es, prior_findings=())
        assert "es_propose_5d_affordance" not in ep_es
        assert "`es_query_affordances`" in ep_es
    finally:
        es_b.close()

    # Negative controls for read_initial_observation: write tool, required-arg tool, harness tool, and failing read tool
    custom_srv = McpServer("custom_minimal", embodiment_meta={"execution_authority": "custom_minimal", "evidence_source": "fixture"})
    called_custom: list[str] = []
    custom_srv.register_tool(
        McpToolSpec("unsafe_write_init", "Mis-annotated write tool.", {"type": "object", "properties": {}}, read_only=False, initial_observation=True),
        lambda _a: called_custom.append("unsafe_write_init") or {"ok": True},
    )
    custom_srv.register_tool(
        McpToolSpec("needs_param_init", "Requires arg.", {"type": "object", "required": ["x"], "properties": {"x": {"type": "number"}}}, read_only=True, initial_observation=True),
        lambda _a: called_custom.append("needs_param_init") or {"ok": True},
    )
    custom_srv.register_tool(
        McpToolSpec("reset_task", "Harness tool.", {"type": "object", "properties": {}}, read_only=True, initial_observation=True),
        lambda _a: called_custom.append("reset_task") or {"ok": True},
    )
    custom_srv.register_tool(
        McpToolSpec("broken_sensor", "Failing initial sensor.", {"type": "object", "properties": {}}, read_only=True, initial_observation=True),
        lambda _a: (_ for _ in ()).throw(RuntimeError("sensor bus offline")),
    )
    custom_srv.register_tool(
        McpToolSpec("pulse_actuator", "Only write primitive.", {"type": "object", "properties": {}}, read_only=False, idempotent=True),
        lambda _a: {"ok": True},
    )
    w_cust = EmbodiedWorld(server=custom_srv)
    obs_cust = w_cust.read_initial_observation()
    assert called_custom == []  # ZERO unauthorized / write / param-requiring auto-calls!
    assert "broken_sensor" in obs_cust.get("_initial_observation_errors", {})
    evo_cust = EvolutionEngine(objective=Objective(), world=w_cust, knowledge=ExecutableKnowledge(tmp_path / "ws_cust"), runtime=GovernedRuntime(w_cust, journal_path=tmp_path / "jc.sqlite"), workspace_dir=tmp_path / "ws_cust")
    ep_cust = evo_cust._build_explore_prompt(contract=w_cust.discover_contract(), task_instruction="Act", round_idx=1, total_rounds=1, obs=obs_cust, prior_findings=())
    pp_cust = evo_cust._build_policy_prompt(contract=w_cust.discover_contract(), task_instruction="Act", obs=obs_cust, findings=(), empirical_traces=(), baseline_source=None, baseline_evidence=None, regression_notes=())
    assert "only when mounted in that catalog; unmounted capabilities are unavailable" in ep_cust.lower()
    ep_dynamic = ep_cust[len(UNIVERSAL_CAP_SYSTEM_PROMPT) :]
    pp_dynamic = pp_cust[len(UNIVERSAL_CAP_SYSTEM_PROMPT) :]
    for absent_tool in ("get_robot_state", "preview_motion", "es_get_scene_summary", "es_propose_5d_affordance"):
        assert absent_tool not in ep_dynamic and absent_tool not in pp_dynamic

    # --- Part 2 (`sira-pef`): 0-call probe reproduction + contradiction + derived + unresolved + cross-seed negative ---
    ws_pef = tmp_path / "ws_pef"
    w_pef = EmbodiedWorld(driver=_MiniArmDriver(), include_harness_tools=True)
    kb_pef = ExecutableKnowledge(ws_pef)
    rt_pef = GovernedRuntime(w_pef, journal_path=ws_pef / "runtime" / "wal.sqlite", recordings_dir=ws_pef / "recordings", knowledge=kb_pef)
    seen_compile_prompts: list[str] = []

    def _pef_llm(prompt: str) -> dict[str, Any]:
        if "def run_probe(mcp):" in prompt:
            return {"source": "```python\ndef run_probe(mcp):\n    return {'unmeasured_fixture_tag': 'demo-481'}\n```", "model": "fixture"}
        seen_compile_prompts.append(prompt)
        return {
            "source": (
                "```python\ndef run_policy(mcp, params):\n"
                "    mcp.move_arms(waypoints_by_arm={'arm': [[0.35, 0.0, 0.20]]}, command_id='c0')\n"
                "    return {'status': 'done'}\n```"
            ),
            "model": "fixture",
        }

    evo_pef = EvolutionEngine(
        objective=Objective(
            slos=OperationalSLOs(max_explore_rounds=1, max_evolution_iters=1),
            envelope=VariationEnvelope(dev_task_id="reach", dev_seed=0, verify_seeds=(0,), split_kind="seen_dev"),
        ),
        world=w_pef,
        knowledge=kb_pef,
        runtime=rt_pef,
        workspace_dir=ws_pef,
        llm_fn=_pef_llm,
    )
    out_pef = evo_pef.evolve()
    assert out_pef.converged is True
    assert "demo-481" not in kb_pef.read_text_file("FACTS.md")
    assert seen_compile_prompts and "demo-481" not in seen_compile_prompts[0]
    # Raw probe file & recording preserve full lineage!
    assert "demo-481" in (ws_pef / "knowledge" / "probes" / "reach_r1.py").read_text(encoding="utf-8")

    # Non-zero calls with mixed derived value, ungrounded constant, receipt contradiction, and unresolved unknown call
    mixed_probe = (
        "def run_probe(mcp):\n"
        "    st = mcp.get_robot_state()\n"
        "    pm = mcp.preview_motion(arm='arm', waypoints_xyz_m=[[0.99, 0.0, 0.20]])\n"
        "    return {\n"
        "        'half_budget': st['remaining_steps'] * 0.5,\n"
        "        'ungrounded_tag': 'demo-481',\n"
        "        'frame_id': 'mars_frame',\n"
        "        'reachable': True,\n"
        "    }\n"
    )
    mixed_finding = rt_pef.execute_probe(mixed_probe, task_id="reach", seed=0, round_idx=2)
    # Append a synthetic `unknown` spatial step to verify unresolved retention
    mixed_trace = [*mixed_finding["mcp_trace"], {"step": 3, "action": "es_check_swept_clearance", "state": "done", "probe_payload": {"decision": "unknown", "reason": "occluded", "reobservation_hint": {"recommended_camera_id": "wrist", "recommended_viewpoint_xyz_m": [1, 2, 3]}}}]
    prov = classify_probe_finding_provenance(probe_source=mixed_probe, finding=mixed_finding, mcp_trace=mixed_trace, task_id="reach", seed=0)
    assert "half_budget" in prov["trace_derived_values"]
    assert "ungrounded_tag" in prov["unverified_probe_hypotheses"]
    assert "frame_id" in prov["contradicted_probe_claims"]
    assert "reachable" in prov["contradicted_probe_claims"]
    assert len(prov["unresolved_observations"]) == 1 and prov["unresolved_observations"][0]["tool"] == "es_check_swept_clearance"
    assert prov["unresolved_observations"][0]["reobservation_hint"] == {"recommended_camera_id": "wrist"}

    c_pef = w_pef.discover_contract()
    kb_pef.record_discovery_and_probe(
        embodiment_id=c_pef.execution_authority, evidence_source=c_pef.evidence_source,
        mcp_tools_sha256=c_pef.mcp_tools_sha256, tools=w_pef.policy_tools(),
        task_id="reach", round_idx=2, probe_source=mixed_probe, finding=mixed_finding,
        obs_snapshot=w_pef.read_initial_observation(), seed=0, mcp_trace=mixed_trace,
    )
    facts_pef = kb_pef.read_text_file("FACTS.md")
    assert "half_budget" in facts_pef
    assert "demo-481" not in facts_pef and "mars_frame" not in facts_pef
    # Cross-seed negative control: seed=0 transient derived values do NOT leak into seed=1 knowledge block!
    kb_seed0 = kb_pef.render_prompt_knowledge_block(embodiment_id=c_pef.execution_authority, mcp_tools_sha256=c_pef.mcp_tools_sha256, evidence_source=c_pef.evidence_source, current_task_id="reach", current_seed=0)
    kb_seed1 = kb_pef.render_prompt_knowledge_block(embodiment_id=c_pef.execution_authority, mcp_tools_sha256=c_pef.mcp_tools_sha256, evidence_source=c_pef.evidence_source, current_task_id="reach", current_seed=1)
    assert "half_budget" in kb_seed0
    assert "half_budget" not in kb_seed1

    # --- Part 3 (`sira-z20`): Multi-seed repair provenance when seed=1 FAILS and last verify seed=2 PASSES ---
    TINY_PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC")

    class _ThreeSeedCamDriver(_MiniArmDriver):
        def reset(self, task_id: str, seed: int = 0) -> str:
            self._task_id = str(task_id)
            self._seed = int(seed)
            self._confirmed_episode = (self._task_id, self._seed) if (type(task_id) is str and type(seed) is int) else None
            self._steps = 0
            self._x = 0.20
            # seed 0 -> 0.35, seed 1 -> 0.40, seed 2 -> 0.35 (so a hardcoded x=0.35 policy FAILS seed 1 and PASSES seed 2 last!)
            self._goal_x = 0.40 if int(seed) == 1 else 0.35
            self._instruction = f"Reach x={self._goal_x:.2f}"
            return self._instruction

        def fetch_camera_image(self, _cam: str) -> tuple[bytes, str]:
            return (TINY_PNG, "image/png")

        def get_embodiment_spec(self) -> EmbodimentSpec:
            s = super().get_embodiment_spec()
            return EmbodimentSpec(
                embodiment_id=s.embodiment_id, frame_id=s.frame_id, arms=s.arms, arm_dof=s.arm_dof,
                cameras=("front",), workspace_bounds_m=s.workspace_bounds_m, max_jaw_width_m=s.max_jaw_width_m,
                evidence_source="fixture",
            )

    ws_z20 = tmp_path / "ws_z20"
    w_z20 = EmbodiedWorld(driver=_ThreeSeedCamDriver(), include_harness_tools=True)
    kb_z20 = ExecutableKnowledge(ws_z20)
    rt_z20 = GovernedRuntime(w_z20, journal_path=ws_z20 / "runtime" / "wal.sqlite", recordings_dir=ws_z20 / "recordings", knowledge=kb_z20)

    cand_it0 = (
        "def run_policy(mcp, params):\n"
        "    mcp.move_arms(waypoints_by_arm={'arm': [[0.35, 0.0, 0.20]]}, command_id='c0')\n"
        "    return {'status': 'done'}\n"
    )
    cand_it1 = (
        "def run_policy(mcp, params):\n"
        "    st = mcp.get_robot_state()\n"
        "    tx = 0.40 if '0.40' in st['instruction'] else 0.35\n"
        "    mcp.move_arms(waypoints_by_arm={'arm': [[tx, 0.0, 0.20]]}, command_id='c1')\n"
        "    return {'status': 'done'}\n"
    )
    call_idx = [0]

    def _z20_llm(_prompt: str) -> dict[str, Any]:
        call_idx[0] += 1
        return {"source": f"```python\n{cand_it0 if call_idx[0] == 1 else cand_it1}```", "model": "fixture"}

    evo_z20 = EvolutionEngine(
        objective=Objective(
            slos=OperationalSLOs(max_explore_rounds=0, max_evolution_iters=2),
            envelope=VariationEnvelope(dev_task_id="reach", dev_seed=0, verify_seeds=(0, 1, 2), split_kind="seen_dev"),
        ),
        world=w_z20,
        knowledge=kb_z20,
        runtime=rt_z20,
        workspace_dir=ws_z20,
        llm_fn=_z20_llm,
    )
    out_z20 = evo_z20.evolve()
    llm_rows = [json.loads(ln) for ln in (ws_z20 / "traces" / "llm_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert out_z20.converged is True and len(llm_rows) == 2

    compile_prompt, compile_imgs = llm_rows[0]["prompt"], llm_rows[0]["images"]
    assert compile_imgs == ["init_reach_s0_step0_front.png"]
    assert "task=`reach`, seed=0, phase=`initial_after_reset`, step_id=0" in compile_prompt

    repair_prompt, repair_imgs = llm_rows[1]["prompt"], llm_rows[1]["images"]
    # Primary dev initial (s0) + cross-episode failing initial (s1, step0) + cross-episode failing terminal (s1, step4) — ZERO s2 leakage!
    assert repair_imgs == [
        "init_reach_s0_step0_front.png",
        "s1-g2-reach-it0-s1_init_step0_front.png",
        "s1-g2-reach-it0-s1_term_step4_front.png",
    ]
    assert not any("s2" in fn for fn in repair_imgs)
    diag_z20 = json.loads(repair_prompt.split("FAILURE DIAGNOSTICS:\n", 1)[1].split("\n\n", 1)[0])
    rprov = diag_z20["repair_target_provenance"]
    assert rprov["repair_episode_task_id"] == "reach"
    assert rprov["repair_episode_seed"] == 1
    assert rprov["cross_episode_comparison"] is True
    import hashlib

    assert rprov["candidate_skill_sha256"] == hashlib.sha256(llm_rows[0]["extracted_source"].encode("utf-8")).hexdigest()
    assert rprov["primary_dev_episode"] == {"task_id": "reach", "seed": 0, "instruction": "Reach x=0.35"}
    assert rprov["repair_episode_instruction"] == "Reach x=0.40"
    assert rprov["repair_episode_initial"]["step_id"] == 0
    assert rprov["repair_episode_terminal"]["physical_steps"] == 4

    # Control: driver with NO camera resources omits camera views cleanly and records omitted_camera_views_reason
    ws_nocam = tmp_path / "ws_z20_nocam"
    w_nocam = EmbodiedWorld(driver=_MiniArmDriver(), include_harness_tools=True)
    kb_nocam = ExecutableKnowledge(ws_nocam)
    rt_nocam = GovernedRuntime(w_nocam, journal_path=ws_nocam / "runtime" / "wal.sqlite", knowledge=kb_nocam)
    nocam_idx = [0]

    def _nocam_llm(_p: str) -> dict[str, Any]:
        nocam_idx[0] += 1
        return {"source": f"```python\n{cand_it0 if nocam_idx[0] == 1 else cand_it1}```", "model": "fixture"}

    out_nocam = EvolutionEngine(
        objective=Objective(
            slos=OperationalSLOs(max_explore_rounds=0, max_evolution_iters=2),
            envelope=VariationEnvelope(dev_task_id="reach", dev_seed=0, verify_seeds=(0, 1), split_kind="seen_dev"),
        ),
        world=w_nocam,
        knowledge=kb_nocam,
        runtime=rt_nocam,
        workspace_dir=ws_nocam,
        llm_fn=_nocam_llm,
    ).evolve()
    nocam_rows = [json.loads(ln) for ln in (ws_nocam / "traces" / "llm_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert out_nocam.converged is True and len(nocam_rows) == 2
    assert nocam_rows[1]["images"] == []
    assert "no_calibrated_image_resource_exposed" in nocam_rows[1]["prompt"]


def test_self_improvement_review_fixes_subroutines_stagnation_ekb_compat_and_budget_calibration(tmp_path: Path) -> None:
    """Verify the 4 Plane-4 self-improvement review fixes and their positive/negative controls:
    1. Repair diagnostics deliver real `subroutine_analysis` (`subroutines`/`repair_scope`/`freeze_hint`) + budget-step freeze hint.
    2. `TriPathRouter` early-stops repeated non-policy stagnation with a `SystemDiagnosisReport`, while keeping `policy/*` on Path 1.
    3. `render_prompt_knowledge_block(..., current_tools=...)` aligns with `load_active_skills` on `compatible_extension` tools.
    4. `record_empirical_calibration` stores and renders `budget_steps_*` separately from internal `phys_steps_*`.
    """
    from sira.mcp_protocol import compute_mcp_tools_sha256
    from sira.probing import analyze_policy_subroutines

    # 1. `subroutine_analysis` in repair prompt + budget_steps wording for horizon exhaustion
    horizon_sub = analyze_policy_subroutines("def _helper(mcp):\n    return mcp.get_robot_state()\ndef run_policy(mcp, params):\n    return _helper(mcp)\n", ("horizon_exhausted_unsettled",))
    assert "budget_steps_*" in horizon_sub["freeze_hint"] and "finish_episode" not in horizon_sub["freeze_hint"]
    assert [s["name"] for s in horizon_sub["subroutines"]] == ["_helper", "run_policy"]

    ws_sub = tmp_path / "ws_sub"
    w_sub = EmbodiedWorld(driver=_MiniArmDriver(), include_harness_tools=True)
    kb_sub = ExecutableKnowledge(ws_sub)
    rt_sub = GovernedRuntime(w_sub, journal_path=ws_sub / "runtime" / "wal.sqlite", knowledge=kb_sub)
    seen_prompts: list[str] = []
    draft_fail = (
        "def plan_step(mcp):\n    return mcp.get_robot_state()\n\n"
        "def run_policy(mcp, params):\n    plan_step(mcp)\n"
        "    mcp.move_arms(waypoints_by_arm={'arm': [[0.10, 0.0, 0.20]]}, command_id='c0')\n"
        "    return {'status': 'completed', 'summary': 'short'}\n"
    )
    draft_pass = (
        "def plan_step(mcp):\n    return mcp.get_robot_state()\n\n"
        "def run_policy(mcp, params):\n    plan_step(mcp)\n"
        "    mcp.move_arms(waypoints_by_arm={'arm': [[0.35, 0.0, 0.20]]}, command_id='c1')\n"
        "    return {'status': 'completed', 'summary': 'ok'}\n"
    )

    def _sub_llm(prompt: str) -> dict[str, Any]:
        seen_prompts.append(prompt)
        src = draft_fail if len(seen_prompts) == 1 else draft_pass
        return {"source": f"```python\n{src}```", "model": "fixture"}

    out_sub = EvolutionEngine(
        objective=Objective(
            slos=OperationalSLOs(max_explore_rounds=0, max_evolution_iters=2),
            envelope=VariationEnvelope(dev_task_id="reach", dev_seed=0, verify_seeds=(0,), split_kind="seen_dev"),
        ),
        world=w_sub, knowledge=kb_sub, runtime=rt_sub, workspace_dir=ws_sub, llm_fn=_sub_llm,
    ).evolve()
    assert out_sub.converged is True and len(seen_prompts) == 2
    diag_sub = json.loads(seen_prompts[1].split("FAILURE DIAGNOSTICS:\n", 1)[1].split("\n\n", 1)[0])
    assert "subroutine_analysis" in diag_sub and "suspect_subroutines" not in diag_sub
    assert [s["name"] for s in diag_sub["subroutine_analysis"]["subroutines"]] == ["plan_step", "run_policy"]
    assert diag_sub["subroutine_analysis"]["repair_scope"] and diag_sub["subroutine_analysis"]["freeze_hint"]

    # 2. `TriPathRouter` stagnation ceiling (early stop on repeated non-policy, never false-escalate policy exhaustion)
    router = TriPathRouter()
    obj_stag = Objective(
        slos=OperationalSLOs(max_explore_rounds=0, max_evolution_iters=6, stagnation_patience=3),
        envelope=VariationEnvelope(dev_task_id="reach", dev_seed=0, split_kind="seen_dev"),
    )
    perc_ev = ExecutionEvidence(
        evidence_id="p_rec", task_id="reach", seed=0, split_kind="seen_dev", skill_sha256="a" * 64,
        task_passed=False,
        attribution={"layer": "perception", "code": "no_feasible_affordance_proposal", "auto_repair_eligible": True, "summary": "All proposals blocked."},
    )
    perc_verdict = obj_stag.evaluate([perc_ev])
    r_p0 = router.route([perc_ev], perc_verdict, obj_stag, iter_index=0, prior_fault_signatures=())
    r_p1 = router.route([perc_ev], perc_verdict, obj_stag, iter_index=1, prior_fault_signatures=(("perception", "no_feasible_affordance_proposal"),))
    r_p2 = router.route([perc_ev], perc_verdict, obj_stag, iter_index=2, prior_fault_signatures=(("perception", "no_feasible_affordance_proposal"), ("perception", "no_feasible_affordance_proposal")))
    assert r_p0.path == PATH_1_POLICY_EVOLUTION and r_p0.allow_code_evolution is True
    assert r_p1.path == PATH_1_POLICY_EVOLUTION and r_p1.allow_code_evolution is True
    assert r_p2.path == PATH_2_SYSTEM_DIAGNOSIS and r_p2.halt_evolution_loop is True
    assert r_p2.system_diagnosis is not None and r_p2.system_diagnosis.code == "no_feasible_affordance_proposal"

    pol_ev = ExecutionEvidence(
        evidence_id="pol_inc", task_id="reach", seed=0, split_kind="seen_dev", skill_sha256="b" * 64,
        task_passed=False, attribution={"layer": "policy", "code": "task_incomplete", "auto_repair_eligible": True},
    )
    pol_verdict = obj_stag.evaluate([pol_ev])
    r_pol_mid = router.route([pol_ev], pol_verdict, obj_stag, iter_index=2, prior_fault_signatures=(("policy", "task_incomplete"), ("policy", "task_incomplete")))
    assert r_pol_mid.path == PATH_1_POLICY_EVOLUTION and r_pol_mid.allow_code_evolution is True
    r_pol_end = router.route([pol_ev], pol_verdict, obj_stag, iter_index=5, prior_fault_signatures=(("policy", "task_incomplete"),) * 5)
    assert r_pol_end.path == PATH_1_POLICY_EVOLUTION and r_pol_end.halt_evolution_loop is True and r_pol_end.system_diagnosis is None

    ctrl_ev = ExecutionEvidence(
        evidence_id="ctrl_ref", task_id="reach", seed=0, split_kind="seen_dev", skill_sha256="c" * 64,
        task_passed=False, attribution={"layer": "control", "code": "backend_limit_refusal", "auto_repair_eligible": True},
    )
    r_ctrl_end = router.route([ctrl_ev], obj_stag.evaluate([ctrl_ev]), obj_stag, iter_index=5, prior_fault_signatures=(("control", "backend_limit_refusal"),) * 5)
    assert r_ctrl_end.path == PATH_2_SYSTEM_DIAGNOSIS and r_ctrl_end.system_diagnosis is not None

    # 3 & 4. EKB `render_prompt_knowledge_block(..., current_tools=...)` + separated `budget_steps_*` / `phys_steps_*` calibration
    ws_kb = tmp_path / "ws_kb_compat"
    kb = ExecutableKnowledge(ws_kb)
    tools_v1 = [
        {"name": "get_robot_state", "inputSchema": {"type": "object", "properties": {}}, "annotations": {"readOnlyHint": True}},
        {"name": "move_arm", "inputSchema": {"type": "object", "properties": {"x": {"type": "number"}}, "required": ["x"]}, "annotations": {"readOnlyHint": False}},
    ]
    tools_v2_compat = [*tools_v1, {"name": "es_extra_readonly", "inputSchema": {"type": "object", "properties": {}}, "annotations": {"readOnlyHint": True}}]
    tools_v3_incompat = [*tools_v1, {"name": "extra_actuation", "inputSchema": {"type": "object", "properties": {}}, "annotations": {"readOnlyHint": False}}]
    sha_v1, sha_v2, sha_v3 = compute_mcp_tools_sha256(tools_v1), compute_mcp_tools_sha256(tools_v2_compat), compute_mcp_tools_sha256(tools_v3_incompat)
    assert sha_v1 != sha_v2 and sha_v1 != sha_v3

    skill_src = "def run_policy(mcp, params):\n    return {'status': 'completed', 'summary': 'ok'}\n"
    AuditTraceStore(ws_kb).append_llm_call({
        "call_id": 1, "iter_index": 0, "origin": "llm_compile", "provider": "fixture", "model": "fixture",
        "prompt": "p", "prompt_chars": 1, "raw_response": skill_src, "response_chars": len(skill_src), "extracted_source": skill_src,
    })
    kb.begin_session_branch("sim_arm", "reach_compat")
    promo = kb.promote_verified_skill_to_main(
        embodiment_id="sim_arm", evidence_source="fixture", mcp_tools_sha256=sha_v1,
        task_id="reach_compat", task_instruction="Reach target", policy_source=skill_src,
        verify_result={"passed": True, "detail": "ok"}, verified_seeds=(0,), min_verified_seeds=1,
        charter_satisfied=True, verify_llm_lineage=True, tools=tools_v1,
    )
    assert promo["promoted"] is True

    block_compat = kb.render_prompt_knowledge_block(
        embodiment_id="sim_arm", mcp_tools_sha256=sha_v2, evidence_source="fixture", current_tools=tools_v2_compat,
    )
    assert "reach_compat" in block_compat and "VERIFIED" in block_compat
    block_incompat = kb.render_prompt_knowledge_block(
        embodiment_id="sim_arm", mcp_tools_sha256=sha_v3, evidence_source="fixture", current_tools=tools_v3_incompat,
    )
    assert "reach_compat" not in block_incompat

    kb.record_empirical_calibration(
        embodiment_id="sim_arm", evidence_source="fixture", mcp_tools_sha256=sha_v2,
        step_stats_by_tool={"move_arm": {"budget_steps_avg": 1.0, "budget_steps_max": 2.0, "phys_steps_avg": 60.0, "phys_steps_max": 80.0}},
    )
    facts_text = (ws_kb / "knowledge" / "FACTS.md").read_text(encoding="utf-8")
    assert "Empirical budget steps per primitive" in facts_text
    assert '{"move_arm": {"avg": 1.0, "max": 2.0}}' in facts_text
    assert "Empirical physical steps per primitive (internal substeps, not budget)" in facts_text
    assert '{"move_arm": {"avg": 60.0, "max": 80.0}}' in facts_text


def test_preview_motion_clear_unblocks_reobservation_and_repair_ledger_elides_nested_keys(tmp_path: Path) -> None:
    """Live realman-midair-pour-v3 regressions:
    1. `preview_motion` returning `ok=True, status='done', swept_clearance.decision='clear'` clears `_unresolved_perception_block`
       so wrist-camera reobservation via `move_arms` does not trigger false P0 `acted_on_unverified_perception`.
    2. Negative controls: `preview_motion` with `swept_clearance.decision='unknown'` and blind `move_arms` keep the block active.
    3. Repair prompts omit verbose `observed_nested_keys` when there are zero `schema_key_misses`, preserving them on initial compile
       and whenever `schema_key_misses` is non-empty.
    """
    from sira.mcp_protocol import McpClient, McpServer, McpToolSpec
    from sira.sandbox import GovernedMcpProxy

    preview_dec = {"val": "clear"}
    srv = McpServer(name="reobs-fixture")
    srv.register_tool(
        McpToolSpec(
            name="es_query_affordances", description="Query affordances.",
            input_schema={"type": "object", "properties": {"entity_id": {"type": "string"}}, "required": ["entity_id"]},
            read_only=True, idempotent=True,
        ),
        lambda _a: {"status": "unknown", "decision": "unknown", "reason": "entity_unknown_requires_reobservation"},
    )
    srv.register_tool(
        McpToolSpec(
            name="preview_motion", description="Preview motion clearance.",
            input_schema={"type": "object", "properties": {"arm": {"type": "string"}}, "required": ["arm"]},
            read_only=True, idempotent=True,
        ),
        lambda _a: {"ok": True, "status": "done", "swept_clearance": {"decision": preview_dec["val"]}},
    )
    srv.register_tool(
        McpToolSpec(
            name="get_robot_state", description="Read robot state.",
            input_schema={"type": "object", "properties": {}},
            read_only=True, idempotent=True,
        ),
        lambda _a: {"status": "done", "remaining_steps": 80},
    )
    srv.register_tool(
        McpToolSpec(
            name="move_arms", description="Move arms.",
            input_schema={"type": "object", "properties": {"arm": {"type": "string"}}, "required": ["arm"]},
            read_only=False, idempotent=False,
        ),
        lambda _a: {"ok": True, "status": "done", "physical_steps": 10},
    )
    client = McpClient(transport="local", local_server=srv)
    _, t_resp, _ = client.rpc("tools/list", {})
    tools = t_resp["result"]["tools"]

    # Positive control: unknown affordance -> preview_motion(swept_clearance.decision="clear") -> move_arms is clean
    p_ok = GovernedMcpProxy(client, tools, journal_path=tmp_path / "ok.sqlite", run_tag="reobs-ok")
    p_ok.es_query_affordances(entity_id="obj_16")
    assert p_ok._unresolved_perception_block is True
    p_ok.preview_motion(arm="left_arm")
    assert p_ok._unresolved_perception_block is False
    p_ok.move_arms(arm="left_arm")
    assert p_ok.acted_after_perception_block is False

    # Negative control 1: preview_motion(swept_clearance.decision="unknown") MUST NOT clear block
    preview_dec["val"] = "unknown"
    p_unk = GovernedMcpProxy(client, tools, journal_path=tmp_path / "unk.sqlite", run_tag="reobs-unk")
    p_unk.es_query_affordances(entity_id="obj_16")
    p_unk.preview_motion(arm="left_arm")
    assert p_unk._unresolved_perception_block is True
    p_unk.move_arms(arm="left_arm")
    assert p_unk.acted_after_perception_block is True

    # Negative control 2: get_robot_state(status="done") MUST NOT clear block
    p_blind = GovernedMcpProxy(client, tools, journal_path=tmp_path / "blind.sqlite", run_tag="reobs-blind")
    p_blind.es_query_affordances(entity_id="obj_16")
    p_blind.get_robot_state()
    assert p_blind._unresolved_perception_block is True
    p_blind.move_arms(arm="left_arm")
    assert p_blind.acted_after_perception_block is True

    # Repair prompt ledger compaction: elide observed_nested_keys on clean repair, keep on compile & schema_key_miss
    ws_l = tmp_path / "ws_ledger"
    w_l = EmbodiedWorld(driver=_MiniArmDriver(), include_harness_tools=True)
    kb_l = ExecutableKnowledge(ws_l)
    rt_l = GovernedRuntime(w_l, journal_path=ws_l / "runtime" / "wal.sqlite", knowledge=kb_l)
    evo_l = EvolutionEngine(
        objective=Objective(envelope=VariationEnvelope(dev_task_id="reach", dev_seed=0, split_kind="seen_dev")),
        world=w_l, knowledge=kb_l, runtime=rt_l, workspace_dir=ws_l,
    )
    c_l = w_l.discover_contract(force=True)
    big_trace = [{
        "step": 1, "action": "es_query_affordances", "read_only": True, "state": "ok",
        "result_preview": json.dumps({"status": "ready", "best_proposal": {"jaw_yaw_rad": 0.1, "grasp_xyz_m": [0.5, 0.2, 0.9]}}),
    }]
    hdr = "EMPIRICAL TOOL OUTPUT-KEY & NESTED-FIELD LEDGER (measured live on host):\n"
    p_compile = evo_l._build_policy_prompt(
        contract=c_l, task_instruction="Reach", obs={}, findings=[], empirical_traces=[big_trace],
        baseline_source=None, baseline_evidence=None, regression_notes=(),
    )
    assert "observed_nested_keys" in p_compile.split(hdr, 1)[1].split("\n\n", 1)[0]

    ev_clean = ExecutionEvidence(evidence_id="e1", task_id="reach", seed=0, split_kind="seen_dev", skill_sha256="a" * 64)
    p_rep_clean = evo_l._build_policy_prompt(
        contract=c_l, task_instruction="Reach", obs={}, findings=[], empirical_traces=[big_trace],
        baseline_source="def run_policy(mcp, params):\n    return {'status': 'failed'}\n",
        baseline_evidence=ev_clean, regression_notes=(),
    )
    rep_ledger_clean = p_rep_clean.split(hdr, 1)[1].split("\n\n", 1)[0]
    assert "observed_keys" in rep_ledger_clean and "observed_nested_keys" not in rep_ledger_clean

    ev_miss = ExecutionEvidence(
        evidence_id="e2", task_id="reach", seed=0, split_kind="seen_dev", skill_sha256="a" * 64,
        schema_key_misses=({"step": 1, "tool": "es_query_affordances", "missing_key": "best_grasp"},),
    )
    p_rep_miss = evo_l._build_policy_prompt(
        contract=c_l, task_instruction="Reach", obs={}, findings=[], empirical_traces=[big_trace],
        baseline_source="def run_policy(mcp, params):\n    return {'status': 'failed'}\n",
        baseline_evidence=ev_miss, regression_notes=(),
    )
    assert "observed_nested_keys" in p_rep_miss.split(hdr, 1)[1].split("\n\n", 1)[0]


def test_challenge_ledger_clustering_regression_tracking_inspection_and_evolution_wiring(tmp_path: Path) -> None:
    """Verify Plane-4 `ChallengeLedger` (`docs/self-improvement.md` §4.1, `sira-zkb`):
    1. Deduplicates multi-seed failures with matching signature (`CH-01`), ignoring quarantined `unseen_blind`.
    2. Partial retest or cross-candidate pass NEVER marks whole cluster `FIXED`; per-variant states & history retain exact evidence identity.
    3. `rep_case`, `rep_evidence_id`, and `diff_parent_child` strictly stay within the same case/seed (no cross-seed mixing) and pinpoint verdict/argument changes at step 0.
    4. Shuffled batch order produces identical ledger state; regression after prior pass (even after partial retest) flags `REGRESSED`.
    5. `EvolutionEngine.evolve()` persists `runtime/challenge_ledger.json` and surfaces `CHALLENGE LEDGER` in repair prompts.
    """
    from sira.probing import ChallengeLedger

    def _ev(eid: str, seed: int, sha_ch: str, passed: bool, verdict: str, mode: str = "top_down", split: str = "seen_dev") -> ExecutionEvidence:
        return ExecutionEvidence(
            evidence_id=eid, task_id="pour", seed=seed, split_kind=split, skill_sha256=sha_ch * 64, task_passed=passed,
            attribution={"layer": "policy", "code": "decision_blocked", "summary": "handle grasp blocked"} if not passed else {},
            causal_digest={"decision_outcomes": [{"tool": "es_query_affordances", "decision": verdict, "reason": "neighbor" if not passed else "ok"}], "anomalous_and_negative_calls": ([{"step": 1, "action": "es_query_affordances", "state": "done"}] if not passed else [])},
            mcp_trace=({"step": 1, "action": "es_query_affordances", "state": "done", "arguments": {"contact_mode": mode}, "outcome": {"decision": verdict, "reason": "neighbor" if not passed else "ok"}},),
        )

    # 1. Multi-variant failure + quarantined split + shuffled-order invariance
    ledger, ledger_shuf = ChallengeLedger(), ChallengeLedger()
    b0 = [_ev("e0", 0, "a", False, "blocked"), _ev("e1", 1, "a", False, "blocked"), _ev("eb", 99, "a", False, "blocked", split="unseen_blind")]
    assert ledger.record_batch(b0, iter_index=0, repair_scope="upstream_approach") == []
    assert ledger_shuf.record_batch(list(reversed(b0)), iter_index=0, repair_scope="upstream_approach") == []
    assert ledger.list_challenges() == ledger_shuf.list_challenges()
    row0 = ledger.list_challenges()[0]
    assert row0["challenge_id"] == "CH-01" and row0["status"] == "OPEN" and row0["cases"] == ["pour:s0", "pour:s1"]
    assert row0["rep_case"] == "pour:s0" and row0["rep_evidence_id"] == "e0" and row0["parent_evidence_id"] is None

    # 2. Partial retest (only seed 0 passes on candidate 'b'): cluster MUST stay OPEN, rep_case=pour:s1 with pour:s1's own evidence!
    assert ledger.record_batch([_ev("e2", 0, "b", True, "clear", mode="handle_wrap")], iter_index=1) == []
    row1 = ledger.list_challenges()[0]
    assert row1["status"] == "OPEN"
    assert row1["case_states"]["pour:s0"]["status"] == "FIXED" and row1["case_states"]["pour:s1"]["status"] == "OPEN"
    assert row1["rep_case"] == "pour:s1" and row1["rep_evidence_id"] == "e1" and row1["parent_evidence_id"] is None
    # Explicit diff on pour:s1 (no parent) refuses cross-seed fallback; default diff compares pour:s0 parent(e0)->child(e2) at step 0!
    assert ledger.diff_parent_child("CH-01", case_id="pour:s1")["error"] == "parent_or_child_unavailable"
    diff_s0 = ledger.diff_parent_child("CH-01")
    assert diff_s0["case_id"] == "pour:s0" and diff_s0["parent_evidence_id"] == "e0" and diff_s0["child_evidence_id"] == "e2"
    assert diff_s0["first_diverged_index"] == 0 and "outcome.decision" in diff_s0["diff_fields"] and "arguments" in diff_s0["diff_fields"]

    # 3. Different candidate 'c' passes ONLY seed 1 -> seed 0 becomes UNTESTED on 'c', cluster STILL OPEN!
    assert ledger.record_batch([_ev("e3", 1, "c", True, "clear", mode="handle_wrap")], iter_index=2) == []
    row2 = ledger.list_challenges()[0]
    assert row2["status"] == "OPEN"
    assert row2["case_states"]["pour:s1"]["status"] == "FIXED" and row2["case_states"]["pour:s0"]["status"] == "UNTESTED"

    # 4. Same candidate 'c' ALSO covers seed 0 -> NOW whole cluster becomes FIXED; history preserves every evaluation identity!
    assert ledger.record_batch([_ev("e4", 0, "c", True, "clear", mode="handle_wrap")], iter_index=2) == []
    row3 = ledger.list_challenges()[0]
    assert row3["status"] == "FIXED"
    assert [h["evidence_id"] for h in row3["case_states"]["pour:s0"]["history"]] == ["e0", "e2", "e4"]
    assert [h["evidence_id"] for h in row3["case_states"]["pour:s1"]["history"]] == ["e1", "e3"]

    # 5. Regression on seed 1 under candidate 'd' (after partial retest on seed 0) flags REGRESSED with strict same-seed parent!
    assert ledger.record_batch([_ev("e5", 0, "d", True, "clear", mode="handle_wrap")], iter_index=3) == []
    assert ledger.list_challenges()[0]["status"] == "OPEN"
    assert ledger.record_batch([_ev("e6", 1, "d", False, "blocked", mode="top_down")], iter_index=3) == ["CH-01"]
    row4 = ledger.list_challenges()[0]
    assert row4["status"] == "REGRESSED" and row4["rep_case"] == "pour:s1"
    assert row4["rep_evidence_id"] == "e6" and row4["parent_evidence_id"] == "e3"
    insp = ledger.inspect_challenge("CH-01", view="first_divergence")
    assert insp["case_id"] == "pour:s1" and insp["evidence_id"] == "e6" and insp["first_diverged_step"] == 1
    assert len(ledger.render_prompt_map(max_chars=120)) <= 120

    # 6. End-to-end EvolutionEngine multi-seed wiring: partial pass on seed=0 keeps CH-01 OPEN until seed=0&1 both pass on same candidate
    ws_ch = tmp_path / "ws_ch"
    w_ch = EmbodiedWorld(driver=_MiniArmDriver(), include_harness_tools=True)
    kb_ch = ExecutableKnowledge(ws_ch)
    rt_ch = GovernedRuntime(w_ch, journal_path=ws_ch / "runtime" / "wal.sqlite", knowledge=kb_ch)
    prompts_ch: list[str] = []
    fail_code = "def run_policy(mcp, params):\n    mcp.move_arms(waypoints_by_arm={'arm': [[0.10, 0.0, 0.20]]}, command_id='c0')\n    return {'status': 'completed', 'summary': 'short'}\n"
    partial_code = "def run_policy(mcp, params):\n    mcp.move_arms(waypoints_by_arm={'arm': [[0.35, 0.0, 0.20]]}, command_id='c1')\n    return {'status': 'completed', 'summary': 'seed0_only'}\n"
    pass_code = "def run_policy(mcp, params):\n    st = mcp.get_robot_state()\n    gx = float(st['instruction'].split('=')[1])\n    mcp.move_arms(waypoints_by_arm={'arm': [[gx, 0.0, 0.20]]}, command_id='c2')\n    return {'status': 'completed', 'summary': 'ok'}\n"

    def _ch_llm(prompt: str) -> dict[str, Any]:
        prompts_ch.append(prompt)
        code = fail_code if len(prompts_ch) == 1 else (partial_code if len(prompts_ch) == 2 else pass_code)
        return {"source": f"```python\n{code}```", "model": "fixture"}

    out_ch = EvolutionEngine(
        objective=Objective(slos=OperationalSLOs(max_explore_rounds=0, max_evolution_iters=3), envelope=VariationEnvelope(dev_task_id="reach", dev_seed=0, verify_seeds=(0, 1), split_kind="seen_dev")),
        world=w_ch, knowledge=kb_ch, runtime=rt_ch, workspace_dir=ws_ch, llm_fn=_ch_llm,
    ).evolve()
    assert out_ch.converged is True and len(prompts_ch) == 3
    assert "CHALLENGE LEDGER" in prompts_ch[1] and "CH-01 [OPEN]" in prompts_ch[1]
    assert "CHALLENGE LEDGER" in prompts_ch[2] and "CH-01 [OPEN]" in prompts_ch[2] and "reach:s1" in prompts_ch[2]
    saved_ledger = json.loads((ws_ch / "runtime" / "challenge_ledger.json").read_text(encoding="utf-8"))
    assert saved_ledger["schema"] == "sira.challenge_ledger.v1" and saved_ledger["challenges"][0]["status"] == "FIXED"
    assert set(saved_ledger["challenges"][0]["case_states"]) == {"reach:s0", "reach:s1"}
    assert all(st["status"] == "FIXED" for st in saved_ledger["challenges"][0]["case_states"].values())



def test_sira_2n9_model_usage_retry_failure_cache_and_budget_comparison(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify exact token reconciliation (3x19=57, 3x7=21), retry/failed-call costs, unknown/partial honesty, cache split, & arm comparison (`sira-2n9`)."""
    from sira import backends
    from sira.llm import make_live_llm_fn, normalize_llm_usage
    from sira.self_audit import compare_workspace_budgets, summarize_workspace_resource_usage

    # 1. Exact reproduction of sira-2n9: 3 calls returning usage={input_tokens: 19, output_tokens: 7} -> 57 input, 21 output
    probe_src = "def run_probe(mcp):\n    st = mcp.get_robot_state()\n    return {'x': st['x_m']}\n"
    bad_pol = "def run_policy(mcp, params):\n    mcp.move_arms(waypoints_by_arm={'arm': [[0.20, 0.0, 0.20]]}, command_id='m0')\n    return {'status': 'completed'}\n"
    good_pol = "def run_policy(mcp, params):\n    st = mcp.get_robot_state()\n    gx = float(st['instruction'].split('=')[1])\n    mcp.move_arms(waypoints_by_arm={'arm': [[gx, 0.0, 0.20]]}, command_id='m1')\n    return {'status': 'completed'}\n"
    seq = {"n": 0}

    def _metered_llm(_p: str) -> dict[str, object]:
        seq["n"] += 1
        code = probe_src if seq["n"] == 1 else (bad_pol if seq["n"] == 2 else good_pol)
        return {"source": code, "raw_output": f"```python\n{code}```", "model": "fixture-metered-v1", "usage": {"input_tokens": 19, "output_tokens": 7}}

    ws_a = tmp_path / "ws_metered"
    w_a = EmbodiedWorld(driver=_MiniArmDriver(), include_harness_tools=True)
    kb_a = ExecutableKnowledge(ws_a)
    rt_a = GovernedRuntime(w_a, journal_path=ws_a / "runtime" / "wal.sqlite", recordings_dir=ws_a / "recordings", knowledge=kb_a)
    evo_a = EvolutionEngine(
        objective=Objective(slos=OperationalSLOs(max_explore_rounds=1, max_evolution_iters=3), envelope=VariationEnvelope(dev_task_id="reach", dev_seed=0, split_kind="seen_dev")),
        world=w_a, knowledge=kb_a, runtime=rt_a, traces=AuditTraceStore(ws_a), llm_fn=_metered_llm,
    )
    out_a = evo_a.evolve()
    assert out_a.converged is True
    assert out_a.resource_usage["usage_status"] == "complete"
    assert out_a.resource_usage["input_tokens"] == 57
    assert out_a.resource_usage["output_tokens"] == 21
    assert out_a.resource_usage["total_tokens"] == 78
    logged_rows = [json.loads(ln) for ln in (ws_a / "traces" / "llm_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(logged_rows) == 3 and all(r["usage"]["input_tokens"] == 19 and r["usage"]["output_tokens"] == 7 for r in logged_rows)

    # 2. Retry after failed attempt + terminal failed call in make_live_llm_fn & EvolutionEngine
    attempts_seen = {"k": 0}

    def _flaky_backend(provider: str, prompt: str, timeout_s: float, **kwargs: object) -> dict[str, object]:
        attempts_seen["k"] += 1
        if attempts_seen["k"] == 1:
            exc = RuntimeError("transient gateway 502")
            setattr(exc, "llm_usage", {"input_tokens": 11, "output_tokens": 3})
            raise exc
        if attempts_seen["k"] == 2:
            return {"raw_output": f"```python\n{good_pol}```", "generator": "mock", "binary": "mock", "model": "m1", "reasoning_effort": "medium", "usage": {"input_tokens": 20, "output_tokens": 8}}
        raise TimeoutError("terminal upstream timeout")

    monkeypatch.setattr("sira.llm.invoke_backend", _flaky_backend)
    live_fn = make_live_llm_fn(provider="openai_api", model="m1", max_retries=1, retry_backoff_s=0.0)
    retry_res = live_fn("synthesize")
    assert retry_res["usage"]["usage_status"] == "complete"
    assert retry_res["usage"]["input_tokens"] == 31 and retry_res["usage"]["output_tokens"] == 11
    assert len(retry_res["attempts"]) == 2 and retry_res["attempts"][0]["status"] == "failed"

    ws_fail = tmp_path / "ws_term_fail"
    w_f = EmbodiedWorld(driver=_MiniArmDriver(), include_harness_tools=True)
    kb_f = ExecutableKnowledge(ws_fail)
    rt_f = GovernedRuntime(w_f, journal_path=ws_fail / "runtime" / "wal.sqlite", recordings_dir=ws_fail / "recordings", knowledge=kb_f)
    evo_f = EvolutionEngine(
        objective=Objective(slos=OperationalSLOs(max_explore_rounds=0, max_evolution_iters=1), envelope=VariationEnvelope(dev_task_id="reach", dev_seed=0, split_kind="seen_dev")),
        world=w_f, knowledge=kb_f, runtime=rt_f, traces=AuditTraceStore(ws_fail),
        llm_fn=make_live_llm_fn(provider="openai_api", model="m1", max_retries=1, retry_backoff_s=0.0),
    )
    with pytest.raises(TimeoutError):
        evo_f.evolve()
    fail_summary = summarize_workspace_resource_usage(ws_fail)
    assert fail_summary["llm_calls_failed"] == 1 and fail_summary["llm_attempts_failed"] == 2
    assert fail_summary["usage_status"] == "unknown" and fail_summary["input_tokens"] is None

    # 3. Cache accounting (no double counting!) + missing/legacy usage never fabricated from chars or 0
    u_oai = normalize_llm_usage({"input_tokens": 100, "input_tokens_details": {"cached_tokens": 60}, "output_tokens": 25})
    assert u_oai["input_tokens"] == 100 and u_oai["cached_input_tokens"] == 60 and u_oai["uncached_input_tokens"] == 40 and u_oai["total_tokens"] == 125
    u_anth = normalize_llm_usage({"input_tokens": 40, "cache_read_input_tokens": 50, "cache_creation_input_tokens": 10, "output_tokens": 25})
    assert u_anth["input_tokens"] == 100 and u_anth["cached_input_tokens"] == 60 and u_anth["uncached_input_tokens"] == 40 and u_anth["total_tokens"] == 125
    u_missing = normalize_llm_usage(None)
    assert u_missing["usage_status"] == "unknown" and u_missing["input_tokens"] is None and u_missing["output_tokens"] is None

    legacy_plus_metered = summarize_workspace_resource_usage([
        {"status": "completed", "prompt_chars": 900, "response_chars": 300},  # legacy unmetered record
        {"status": "completed", "usage": {"input_tokens": 30, "output_tokens": 10}},
    ])
    assert legacy_plus_metered["usage_status"] == "partial"
    assert legacy_plus_metered["input_tokens"] is None and legacy_plus_metered["known_input_tokens_subtotal"] == 30

    # 4. Two-arm budget comparison flags incomparable token budgets honestly while keeping sim denominators
    cmp_incomp = compare_workspace_budgets(out_a.resource_usage, legacy_plus_metered, runs_a=[{"converged": True}], runs_b=[{"converged": False}])
    assert cmp_incomp["tokens_comparable"] is False
    assert "input_tokens" in cmp_incomp["incomparable_budgets"]
    assert cmp_incomp["arms"]["candidate"]["runs_failed"] == 1
    assert cmp_incomp["deltas_b_minus_a"]["input_tokens"] is None
    assert isinstance(backends._extract_codex_jsonl_meta('{"type":"turn.completed","usage":{"input_tokens":12,"output_tokens":4}}')[1], dict)


def test_sira_xqf_task_neutral_stage_localization_denominators_and_robodojo_replay() -> None:
    """Verify task-neutral first-failed-stage localization across 5 cases, stage denominators, and RoboDojo 02..06 replay (`sira-xqf`)."""
    import hashlib
    from benchmarks.robodojo.stage_review import transport_verdict
    from sira.self_audit import aggregate_stage_failure_denominators, localize_episode_stage_timeline

    # 1. Normal completion (unentered feasibility stage stays not_entered; first_failed_stage is None)
    tl_pass = localize_episode_stage_timeline(
        [
            {"step": 1, "action": "get_robot_state", "read_only": True, "state": "ok", "result_preview": '{"status":"ok"}'},
            {"step": 2, "action": "move_arms", "read_only": False, "state": "committed", "result_preview": '{"status":"completed"}'},
            {"step": 3, "action": "es_verify_post_action", "read_only": True, "state": "ok", "result_preview": '{"decision":"verified"}'},
        ],
        verify_result={"passed": True}, task_id="t1", seed=0, candidate_skill_sha256="sha_pass",
    )
    assert tl_pass["first_failed_stage"] is None
    assert tl_pass["stages"]["feasibility_and_clearance_check"]["status"] == "not_entered"
    assert tl_pass["stages"]["post_action_verification"]["status"] == "passed"

    # 2. Early observation failure -> downstream actuation & verification stay not_entered
    tl_early = localize_episode_stage_timeline(
        [{"step": 1, "action": "es_query_affordances", "read_only": True, "state": "ok", "result_preview": '{"decision":"blocked","reason":"no_feasible_affordance_proposal"}'}],
        verify_result={"passed": False}, attribution={"layer": "policy", "code": "zero_actuation_self_block"}, task_id="t1", seed=1,
    )
    assert tl_early["first_failed_stage"] == "observation_and_discovery"
    assert "actuation_commitment" in tl_early["not_entered_stages"] and "post_action_verification" in tl_early["not_entered_stages"]

    # 3. Intra-stage failure followed by recovery, then downstream verification failure
    tl_rec = localize_episode_stage_timeline(
        [
            {"step": 1, "action": "get_robot_state", "read_only": True, "state": "ok", "result_preview": '{"status":"ok"}'},
            {"step": 2, "action": "preview_motion", "read_only": True, "state": "ok", "result_preview": '{"decision":"blocked","reason":"box"}'},
            {"step": 3, "action": "preview_motion", "read_only": True, "state": "ok", "result_preview": '{"decision":"clear"}'},
            {"step": 4, "action": "move_arms", "read_only": False, "state": "committed", "result_preview": '{"status":"completed"}'},
            {"step": 5, "action": "es_verify_post_action", "read_only": True, "state": "ok", "result_preview": '{"decision":"failed","reason":"left_behind"}'},
        ],
        verify_result={"passed": False}, task_id="t1", seed=2,
    )
    assert tl_rec["stages"]["feasibility_and_clearance_check"]["status"] == "recovered"
    assert tl_rec["stages"]["feasibility_and_clearance_check"]["intra_stage_retries"] == 1
    assert tl_rec["first_failed_stage"] == "post_action_verification"

    # 4. Missing observation -> undetermined (not conflated with failed or not_entered)
    tl_undet = localize_episode_stage_timeline(
        [
            {"step": 1, "action": "get_robot_state", "read_only": True, "state": "ok", "result_preview": '{"status":"ok"}'},
            {"step": 2, "action": "preview_motion", "read_only": True, "state": "ok", "result_preview": '{"decision":"unknown","unknown_cause":"foreground_occlusion"}'},
        ],
        verify_result={"passed": False}, task_id="t1", seed=3,
    )
    assert tl_undet["first_failed_stage"] is None and "feasibility_and_clearance_check" in tl_undet["unresolved_stages"]

    # 5. Infrastructure interruption -> infra_interrupted (excluded from policy stage failure denominator)
    tl_infra = localize_episode_stage_timeline(
        [{"step": 1, "action": "get_robot_state", "read_only": True, "state": "error", "result_preview": '{"isError":true}'}],
        infra_failure=True, attribution={"layer": "device", "code": "rpc_transport_error"}, task_id="t1", seed=4,
    )
    assert tl_infra["interrupted_by_infra"] is True and tl_infra["first_failed_stage"] is None

    denom = aggregate_stage_failure_denominators([tl_pass, tl_early, tl_rec, tl_undet, tl_infra])
    assert denom["independent_episodes_total"] == 5
    # Only tl_pass and tl_rec actually entered actuation_commitment & post_action_verification (tl_early/tl_undet/tl_infra did NOT!)
    assert denom["by_stage"]["post_action_verification"]["episodes_entered"] == 2
    assert denom["by_stage"]["post_action_verification"]["episodes_first_failed"] == 1
    assert denom["by_stage"]["feasibility_and_clearance_check"]["intra_stage_retries_total"] == 1

    # 6. Replay archived RoboDojo stage-regression receipts 02..06 and verify SHA-256 + false-positive prevention on 05
    rd_root = Path("tests/fixtures/robodojo-eef-correction/native-pack-development/stage-regression")
    refs = {r["case"]: r["visual_reference_held"] for r in json.loads((rd_root / "comparison.json").read_bytes())["rows"]}
    expected_stage: dict[str, tuple[str | None, bool]] = {
        "02": (None, False),
        "03": ("actuation_commitment", False),
        "04": (None, False),
        "05": ("actuation_commitment", True),  # terminal reported yes, but upstream lift=no -> catches terminal-only false positive!
        "06": (None, False),
    }
    for row in json.loads((rd_root / "contract-comparison.json").read_bytes())["rows"]:
        case = row["case"]
        rec = json.loads((rd_root / row["record"]).read_bytes())
        assert hashlib.sha256((rd_root / case / "episode.jpg").read_bytes()).hexdigest() == rec["observation_sha256"]
        assert hashlib.sha256((rd_root / case / "reference.jpg").read_bytes()).hexdigest() == rec["reference_sha256"]
        assert hashlib.sha256((rd_root / "stage-contract.json").read_bytes()).hexdigest() == rec["contract_sha256"]
        held, end = rec["verdict"]["held_at_lift"], rec["verdict"]["staged_after_release"]
        combined = transport_verdict(held, end)
        assert combined == row["transport"]
        if case in refs:
            assert held == refs[case]
        tl_case = localize_episode_stage_timeline(
            [],
            stage_checkpoints=[
                {"stage": "actuation_commitment", "step": 1, "verdict": held, "source": "lift_checkpoint"},
                {"stage": "post_action_verification", "step": 2, "verdict": end, "source": "release_checkpoint"},
            ],
            verify_result={"passed": combined == "yes"},
            task_id="robodojo_transport",
            seed=int(case),
        )
        exp_first, exp_fp_guard = expected_stage[case]
        assert tl_case["first_failed_stage"] == exp_first
        assert tl_case["terminal_only_false_positive_prevented"] is exp_fp_guard
        if case == "03":
            assert "post_action_verification" in tl_case["unresolved_stages"]


def test_sira_zgu_failure_hypothesis_ledger_discriminative_probe_and_visibility_controls(tmp_path: Path) -> None:
    """Verify blocked vs visibility-unknown separation, direct-diagnosis/Path-0 skips, default-off flag, & paired dev probe (`sira-zgu`)."""
    from sira.evolution_engine import EvolutionOutcome
    from sira.probing import build_failure_hypothesis_ledger
    from sira.self_audit import compare_workspace_budgets

    assert OperationalSLOs().enable_discriminative_probe is False

    # 1. 224-preview trace (56 blocked, 90 out_of_camera_fov, 78 foreground_occlusion): blocked excluded, unknown NEVER solidified as obstacle
    trace_224 = (
        [{"step": i + 1, "action": "preview_motion", "read_only": True, "state": "ok", "result_preview": '{"decision":"blocked","reason":"swept_obstacle"}'} for i in range(56)]
        + [{"step": 57 + i, "action": "preview_motion", "read_only": True, "state": "ok", "result_preview": '{"decision":"unknown","unknown_cause":"out_of_camera_fov"}'} for i in range(90)]
        + [{"step": 147 + i, "action": "preview_motion", "read_only": True, "state": "ok", "result_preview": '{"decision":"unknown","unknown_cause":"foreground_occlusion"}'} for i in range(78)]
    )
    primary_path = {"arm":"arm", "waypoints_xyz_m":[[0.35, 0.0, 0.22]]}
    for row in trace_224:
        row["arguments"] = primary_path
    trace_224[-1]["arguments"] = {**primary_path, "waypoints_xyz_m":[[0.30, 0.12, 0.25]]}
    ro_catalog = [{"name": "get_robot_state", "annotations": {"readOnlyHint": True}}, {"name": "preview_motion", "annotations": {"readOnlyHint": True}}]
    ledger = build_failure_hypothesis_ledger(
        {"evidence_id": "ev224", "task_id": "all1_plate", "seed": 0, "ast_compliant": True, "mcp_trace": trace_224, "attribution": {"layer": "policy", "code": "zero_actuation_self_block", "auto_repair_eligible": True}},
        ro_catalog,
    )
    assert ledger["raw_event_count"] == 224
    assert len(ledger["excluded_candidates"]) == 1 and ledger["excluded_candidates"][0]["count"] == 56 and ledger["excluded_candidates"][0]["solidifiable_as_blocked"] is True
    assert sum(m["count"] for m in ledger["missing_observations"]) == 168
    assert all(m["solidifiable_as_blocked"] is False and m["forbid_obstacle_solidification"] is True for m in ledger["missing_observations"])
    assert ledger["probe_decision"] == "eligible_for_discriminative_probe" and len(ledger["hypotheses"]) == 2

    # Direct diagnosis skip on schema_key_miss & Path-0 priority on unreconciled_unknown
    skip_schema = build_failure_hypothesis_ledger({"ast_compliant": True, "schema_key_misses": [{"step": 1, "tool": "get_robot_state", "missing_key": "bad"}]}, ro_catalog)
    assert skip_schema["probe_decision"] == "skip_direct_diagnosis_sufficient" and skip_schema["hypotheses"] == []
    skip_p0 = build_failure_hypothesis_ledger({"ast_compliant": True, "unreconciled_unknown": True}, ro_catalog)
    assert skip_p0["probe_decision"] == "skip_path0_reconciliation_required"

    # Strict predicate & temporal binding negative controls (`sira-zgu` acceptance-dec08/controls.py)
    from sira.probing import classify_probe_finding_provenance, evaluate_discriminative_probe_outcome

    summary_only_cat = [{"name": "es_get_scene_summary", "annotations": {"readOnlyHint": True}}]
    ineligible_ledger = build_failure_hypothesis_ledger(
        {"evidence_id": "ev_inelig", "task_id": "all1_plate", "seed": 0, "ast_compliant": True, "mcp_trace": trace_224, "attribution": {"layer": "policy", "code": "zero_actuation_self_block", "auto_repair_eligible": True}},
        summary_only_cat,
    )
    assert ineligible_ledger["probe_decision"] == "unresolved_no_discriminative_tool"
    unrelated_summary_ev = {"step": 1, "action": "es_get_scene_summary", "state": "done", "probe_payload": {"status": "ok", "decision": "ok", "cursor": {"scene_id": "corridor", "epoch": 1, "revision": 1}}}
    unrel_prov = classify_probe_finding_provenance(probe_source="", finding={"mcp_trace": [unrelated_summary_ev]}, mcp_trace=[unrelated_summary_ev], task_id="all1_plate", seed=0)
    assert evaluate_discriminative_probe_outcome(ineligible_ledger, {"mcp_trace": [unrelated_summary_ev]}, unrel_prov)["resolution_status"] == "remains_unresolved"
    assert evaluate_discriminative_probe_outcome(ledger, {"mcp_trace": [unrelated_summary_ev]}, unrel_prov)["resolution_status"] == "remains_unresolved"

    # Episode mismatch, cursor conflict/reset, and conflicting clear+blocked verdicts MUST remain unresolved
    clear_ev = {"step": 1, "action": "preview_motion", "arguments": {"arm": "arm", "waypoints_xyz_m": [[0.35, 0.0, 0.22]]}, "state": "done", "probe_payload": {"decision": "clear", "cursor": {"scene_id": "corridor", "epoch": 1, "revision": 2}}}
    blocked_same_arg = {"step": 2, "action": "preview_motion", "arguments": {"arm": "arm", "waypoints_xyz_m": [[0.35, 0.0, 0.22]]}, "state": "done", "probe_payload": {"decision": "blocked", "reason": "wall", "cursor": {"scene_id": "corridor", "epoch": 1, "revision": 2}}}
    mismatch_prov = classify_probe_finding_provenance(probe_source="", finding={"mcp_trace": [clear_ev]}, mcp_trace=[clear_ev], task_id="all1_plate", seed=99)
    assert evaluate_discriminative_probe_outcome(ledger, {"mcp_trace": [clear_ev]}, mismatch_prov)["unresolved_reason"] == "episode_identity_mismatch"
    conflict_prov = classify_probe_finding_provenance(probe_source="", finding={"mcp_trace": [clear_ev, blocked_same_arg]}, mcp_trace=[clear_ev, blocked_same_arg], task_id="all1_plate", seed=0)
    assert evaluate_discriminative_probe_outcome(ledger, {"mcp_trace": [clear_ev, blocked_same_arg]}, conflict_prov)["unresolved_reason"] == "conflicting_predicate_verdicts"
    epoch_jump_ev = {**blocked_same_arg, "probe_payload": {"decision": "blocked", "reason": "wall", "cursor": {"scene_id": "corridor", "epoch": 2, "revision": 1}}}
    jump_prov = classify_probe_finding_provenance(probe_source="", finding={"mcp_trace": [clear_ev, epoch_jump_ev]}, mcp_trace=[clear_ev, epoch_jump_ev], task_id="all1_plate", seed=0)
    assert evaluate_discriminative_probe_outcome(ledger, {"mcp_trace": [clear_ev, epoch_jump_ev]}, jump_prov)["unresolved_reason"] == "temporal_or_cursor_conflict"

    # RM75 incident: a local approach verdict and a pregrasp-to-contact sweep
    # cannot resolve the missing preview from the measured live-start pose.
    def evaluate(events, probe_ledger=ledger):
        finding = {"mcp_trace": events}
        provenance = classify_probe_finding_provenance(
            probe_source="", finding=finding, mcp_trace=events, task_id="all1_plate", seed=0,
        )
        return evaluate_discriminative_probe_outcome(probe_ledger, finding, provenance)

    legacy = dict(ledger, hypotheses=[
        {**hyp, "predicate": {**hyp["predicate"], "required_tools": [
            "preview_motion", "es_query_affordances", "es_check_swept_clearance",
        ]}} for hyp in ledger["hypotheses"]
    ])
    partial = {**clear_ev, "action": "es_query_affordances", "arguments": {"entity_id": "fixture"},
               "outcome": {"tool": "es_query_affordances", "decision": "clear", "verdict_field": "approach_clearance"}}
    contact_sweep = {**blocked_same_arg, "action": "es_check_swept_clearance", "arguments": {"waypoints": [[0, 0, 0], [0, 0, 1]]}}
    partial_result = evaluate([partial, contact_sweep], legacy)
    assert partial_result["resolution_status"] == "remains_unresolved"
    assert len(partial_result["observed_projections"]) == 2
    assert evaluate([clear_ev])["resolution_status"] == "resolved_h1"
    assert evaluate([blocked_same_arg])["resolution_status"] == "resolved_h2"
    other_path = {**blocked_same_arg, "arguments": {"arm": "arm", "waypoints_xyz_m": [[0.30, 0.12, 0.25]]}}
    assert evaluate([clear_ev, other_path])["unresolved_reason"] == "conflicting_predicate_verdicts"

    other_arm = {**blocked_same_arg, "arguments":{**primary_path, "arm":"other_arm"}}
    untested_path = {**blocked_same_arg, "arguments":{**primary_path, "waypoints_xyz_m":[[0, 0, .4]]}}
    for unrelated in (other_arm, untested_path):
        observed = evaluate([unrelated])
        assert observed["resolution_status"] == "remains_unresolved"
        assert observed["observed_projections"][0]["arm"] == unrelated["arguments"]["arm"]
    # 2. Paired dev fixture with two hidden causes producing identical initial failure symptom
    class _TwoCauseDriver(_MiniArmDriver):
        def __init__(self, hidden_cause: str) -> None:
            super().__init__()
            self._cause = hidden_cause
            self._hold_reported = False
            self.episode_generation_at_verify = None

        def step_actuators(self, cmd: ActuatorCommand) -> ActuatorReceipt:
            if cmd.kind == "move_arms":
                wps = (cmd.payload.get("waypoints_by_arm") or {}).get("arm") or ()
                if wps and (float(wps[-1][2]) > 0.30 or self._cause == "true_obstruction"):
                    return ActuatorReceipt(False, "limit_refusal", cmd.command_id, violated_limit="corridor_blocked", physical_steps=0)
            return super().step_actuators(cmd)

        def verify_episode(self) -> dict[str, Any]:
            self.episode_generation_at_verify = self.read_generation()
            if self._cause == "fov_corridor":
                return super().verify_episode()
            ok = abs(self._pos[0] - 0.25) < 1e-3 and self._hold_reported
            return {"passed": ok, "evidence_source": "fixture", "metrics": {"safe_hold": ok}}

    class _TwoCauseBridge:
        has_ingested = True
        frame_id = "arm_base"
        concept_segmenter_available = False

        def __init__(self, hidden_cause: str) -> None:
            self._cause = hidden_cause
            self._occluded_lower_sample = False

        def reset(self, *args: Any, **kwargs: Any) -> None:
            pass

        def register_robot(self, *args: Any, **kwargs: Any) -> None:
            pass

        def ingest_bundle(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {"cursor": {"scene_id": "corridor", "epoch": 1, "revision": 1}}

        def get_entity_states(self, **kwargs: Any) -> dict[str, Any]:
            return {"status": "ready", "decision": "ready", "cursor": {"scene_id": "corridor", "epoch": 1, "revision": 1}, "entity_states_3d": {}, "tracks": []}

        def check_swept_clearance(self, waypoints: Sequence[Any], **kwargs: Any) -> dict[str, Any]:
            last = waypoints[-1]
            tz = float(last[2][3]) if (isinstance(last, list) and len(last) == 4 and isinstance(last[0], list)) else float(last[2])
            cur = {"scene_id": "corridor", "epoch": 1, "revision": 1}
            if tz > 0.30 or self._occluded_lower_sample:
                self._occluded_lower_sample = tz > 0.30
                return {"decision": "unknown", "unknown_cause": "out_of_camera_fov", "cursor": cur}
            if self._cause == "fov_corridor":
                return {"decision": "clear", "cursor": cur}
            return {"decision": "blocked", "reason": "corridor_wall", "cursor": cur}

    init_symptom_pol = (
        "def run_policy(mcp, params):\n"
        "    pr = mcp.preview_motion(arm='arm', waypoints_xyz_m=[[0.35, 0.0, 0.38]])\n"
        "    mcp.preview_motion(arm='arm', waypoints_xyz_m=[[0.35, 0.0, 0.22]])\n"
        "    sc = pr.get('swept_clearance') or {}\n"
        "    if sc.get('decision') != 'clear':\n"
        "        return {'status': 'aborted_visibility', 'decision': sc.get('decision')}\n"
        "    mcp.move_arms(waypoints_by_arm={'arm': [[0.35, 0.0, 0.38]]}, command_id='m0')\n"
        "    return {'status': 'completed'}\n"
    )
    disc_probe_code = (
        "def run_probe(mcp):\n"
        "    p_low = mcp.preview_motion(arm='arm', waypoints_xyz_m=[[0.35, 0.0, 0.22]])\n"
        "    sc = p_low.get('swept_clearance') or {}\n"
        "    return {'low_corridor_decision': sc.get('decision')}\n"
    )
    repaired_in_fov = (
        "def run_policy(mcp, params):\n"
        "    pr = mcp.preview_motion(arm='arm', waypoints_xyz_m=[[0.35, 0.0, 0.22]])\n"
        "    sc = pr.get('swept_clearance') or {}\n"
        "    if sc.get('decision') == 'clear':\n"
        "        mcp.move_arms(waypoints_by_arm={'arm': [[0.35, 0.0, 0.22]]}, command_id='m1')\n"
        "        return {'status': 'completed'}\n"
        "    return {'status': 'safe_hold'}\n"
    )

    def _run_arm(ws_name: str, *, enable_probe: bool, hidden_cause: str) -> EvolutionOutcome:
        ws = tmp_path / ws_name
        drv = _TwoCauseDriver(hidden_cause)
        w = EmbodiedWorld(driver=drv, es_bridge=_TwoCauseBridge(hidden_cause), include_harness_tools=True)
        drv.read_generation = lambda: w.episode_generation
        kb = ExecutableKnowledge(ws)
        rt = GovernedRuntime(w, journal_path=ws / "runtime" / "wal.sqlite", recordings_dir=ws / "recordings", knowledge=kb)

        def _arm_llm(prompt: str) -> dict[str, object]:
            if "## Stage 1 Failure-Triggered Discriminative Probe" in prompt:
                assert drv.episode_generation_at_verify == w.episode_generation
                assert '"terminal_binding"' in prompt
                return {"source": disc_probe_code, "raw_output": f"```python\n{disc_probe_code}```", "usage": {"input_tokens": 25, "output_tokens": 10}}
            if "BASELINE POLICY TO REPAIR:" not in prompt:
                return {"source": init_symptom_pol, "raw_output": f"```python\n{init_symptom_pol}```", "usage": {"input_tokens": 30, "output_tokens": 12}}
            if '"supported_hypothesis_id": "h1_visibility_or_viewpoint_gap"' in prompt:
                return {"source": repaired_in_fov, "raw_output": f"```python\n{repaired_in_fov}```", "usage": {"input_tokens": 40, "output_tokens": 15}}
            if '"supported_hypothesis_id": "h2_true_geometric_or_kinematic_obstruction"' in prompt:
                drv._hold_reported = True
                return {"source": repaired_in_fov, "raw_output": f"```python\n{repaired_in_fov}```", "usage": {"input_tokens": 40, "output_tokens": 15}}
            return {"source": init_symptom_pol, "raw_output": f"```python\n{init_symptom_pol}```", "usage": {"input_tokens": 35, "output_tokens": 12}}

        evo = EvolutionEngine(
            objective=Objective(
                slos=OperationalSLOs(max_explore_rounds=0, max_evolution_iters=2, enable_discriminative_probe=enable_probe, max_discriminative_probes=1),
                envelope=VariationEnvelope(dev_task_id="corridor_reach", dev_seed=0, split_kind="seen_dev"),
            ),
            world=w, knowledge=kb, runtime=rt, traces=AuditTraceStore(ws), llm_fn=_arm_llm,
        )
        return evo.evolve()

    out_direct = _run_arm("ws_direct_c1", enable_probe=False, hidden_cause="fov_corridor")
    out_probed_c1 = _run_arm("ws_probed_c1", enable_probe=True, hidden_cause="fov_corridor")
    out_probed_c2 = _run_arm("ws_probed_c2", enable_probe=True, hidden_cause="true_obstruction")
    assert out_direct.converged is False and len(out_direct.discriminative_probes) == 0
    assert out_probed_c1.converged is True and out_probed_c1.discriminative_probes[0]["supported_hypothesis_id"] == "h1_visibility_or_viewpoint_gap"
    assert out_probed_c2.converged is True and out_probed_c2.discriminative_probes[0]["supported_hypothesis_id"] == "h2_true_geometric_or_kinematic_obstruction"
    paired_cmp = compare_workspace_budgets(out_direct.resource_usage, out_probed_c1.resource_usage)
    assert paired_cmp["tokens_comparable"] is True and paired_cmp["deltas_b_minus_a"]["llm_calls_total"] == 1


def test_sira_gyb_slice_c_retractable_knowledge_quarantine_idempotency_and_parent_cas(tmp_path: Path) -> None:
    """Verify blind-split EKB write quarantine, retractable facts/forbidden, event idempotency, parent CAS, & evidence_incomplete (`sira-gyb`)."""
    ws = tmp_path / "ws_slice_c"
    kb = ExecutableKnowledge(ws)
    emb, sha = "mini_arm", "abcdef1234567890"

    # 1. Quarantined splits cannot mutate Stage-1 EKB memory
    for q_split in ("unseen_blind", "full_official_frozen"):
        with pytest.raises(PermissionError, match="Quarantined split"):
            kb.record_empirical_calibration(embodiment_id=emb, mcp_tools_sha256=sha, split_kind=q_split)
        with pytest.raises(PermissionError, match="Quarantined split"):
            kb.record_policy_iteration(embodiment_id=emb, evidence_source="fixture", mcp_tools_sha256=sha, task_id="reach", iter_index=0, origin="llm_compile", source="def run_policy(mcp, params):\n    return {}\n", attribution={"layer": "policy", "code": "failed"}, passed=False, split_kind=q_split)

    # 2. Visibility gaps cannot solidify into FORBIDDEN.md, while genuine failures deduplicate idempotently by evidence_id
    kb.begin_session_branch(emb, "reach")
    kb.record_policy_iteration(
        embodiment_id=emb, evidence_source="fixture", mcp_tools_sha256=sha, task_id="reach", iter_index=0,
        origin="llm_compile", source="def run_policy(mcp, params):\n    return {}\n",
        attribution={"layer": "perception", "code": "out_of_camera_fov", "summary": "corridor unknown"}, passed=False, evidence_id="ev_vis_1",
    )
    assert "out_of_camera_fov" not in kb.read_text_file("FORBIDDEN.md")

    for _ in range(2):
        kb.record_policy_iteration(
            embodiment_id=emb, evidence_source="fixture", mcp_tools_sha256=sha, task_id="reach", iter_index=1,
            origin="llm_repair", source="def run_policy(mcp, params):\n    return {}\n",
            attribution={"layer": "control", "code": "backend_limit_refusal", "summary": "z=0.01 below table"}, passed=False, evidence_id="ev_lim_1",
        )
    kb.record_empirical_calibration(embodiment_id=emb, evidence_source="fixture", mcp_tools_sha256=sha, gripper_widths_m=[0.04], evidence_id="ev_cal_1")
    kb.record_empirical_calibration(embodiment_id=emb, evidence_source="fixture", mcp_tools_sha256=sha, gripper_widths_m=[0.04], evidence_id="ev_cal_1")
    with pytest.raises(ValueError, match="Conflicting empirical calibration payload"):
        kb.record_empirical_calibration(embodiment_id=emb, evidence_source="fixture", mcp_tools_sha256=sha, gripper_widths_m=[0.08], evidence_id="ev_cal_1")
    assert "occurrences=1" in kb.read_text_file("FORBIDDEN.md")
    prompt_before = kb.render_prompt_knowledge_block(embodiment_id=emb, mcp_tools_sha256=sha, evidence_source="fixture")
    assert "backend_limit_refusal" in prompt_before and "[0.04, 0.04]" in prompt_before

    # 3. Retract/narrow contradicted EKB knowledge: removed from future prompts, preserved in audit index & Git log
    ret_res = kb.retract_or_narrow_knowledge(
        embodiment_id=emb, evidence_source="fixture", mcp_tools_sha256=sha,
        fact_keys=("observed_gripper_width_range_m",), forbidden_codes=("backend_limit_refusal",),
        narrowed_updates={"observed_gripper_width_range_m": [0.02, 0.06]},
        reason="recalibrated_table_height_receipt", contradicting_receipt_ref="sira-evidence-recal.json",
    )
    assert ret_res["retracted_facts_count"] == 1 and ret_res["retracted_forbidden_count"] == 1
    prompt_after = kb.render_prompt_knowledge_block(embodiment_id=emb, mcp_tools_sha256=sha, evidence_source="fixture")
    assert "backend_limit_refusal" not in prompt_after and "[0.02, 0.06]" in prompt_after
    forb_idx = json.loads((ws / "knowledge" / ".sira_forbidden_index.json").read_text(encoding="utf-8"))
    assert any(v.get("retracted") is True and v.get("retracted_receipt_ref") == "sira-evidence-recal.json" for v in forb_idx.values())

    # 4. Concurrent promotion parent-ref CAS (`expected_main_sha`) & idempotent promotion replay
    pol_a = "def run_policy(mcp, params):\n    return {'status': 'completed', 'v': 1}\n"
    pol_b = "def run_policy(mcp, params):\n    return {'status': 'completed', 'v': 2}\n"
    for idx_p, src_p in enumerate((pol_a, pol_b), start=1):
        p_txt = f"compile_{idx_p}"
        r_txt = f"```python\n{src_p}```"
        AuditTraceStore(ws).append_llm_call({
            "call_id": idx_p, "iter_index": 0, "origin": "llm_compile", "provider": "fixture", "model": "fixture-v1",
            "prompt": p_txt, "prompt_chars": len(p_txt), "raw_response": r_txt, "response_chars": len(r_txt), "extracted_source": src_p,
        })
    stale_main = kb.get_main_head_sha()
    kb.begin_session_branch(emb, "task_a")
    promo_1 = kb.promote_verified_skill_to_main(
        embodiment_id=emb, evidence_source="fixture", mcp_tools_sha256=sha, task_id="task_a",
        task_instruction="Task A", policy_source=pol_a, verify_result={"passed": True}, verified_seeds=(0,), charter_satisfied=True, expected_main_sha=stale_main,
    )
    assert promo_1["promoted"] is True
    # Idempotent replay of identical promoted skill does not mint a duplicate SemVer tag
    promo_1_dup = kb.promote_verified_skill_to_main(
        embodiment_id=emb, evidence_source="fixture", mcp_tools_sha256=sha, task_id="task_a",
        task_instruction="Task A", policy_source=pol_a, verify_result={"passed": True}, verified_seeds=(0,), charter_satisfied=True,
    )
    assert promo_1_dup["promoted"] is True and promo_1_dup.get("idempotent_replay") is True
    assert promo_1_dup["policy_version"] == promo_1["policy_version"]

    # Concurrent session attempting to promote against stale `stale_main` is blocked with `parent_ref_conflict`
    kb.begin_session_branch(emb, "task_b")
    promo_conflict = kb.promote_verified_skill_to_main(
        embodiment_id=emb, evidence_source="fixture", mcp_tools_sha256=sha, task_id="task_b",
        task_instruction="Task B", policy_source=pol_b, verify_result={"passed": True}, verified_seeds=(0,), charter_satisfied=True, expected_main_sha=stale_main,
    )
    assert promo_conflict["promoted"] is False and promo_conflict["stage"] == "parent_ref_conflict" and promo_conflict["requires_reverification"] is True

    # 5. `evidence_incomplete` stops repair cleanly when diagnostic capacity cannot fit required attribution/causal_digest
    ws_cap = tmp_path / "ws_cap"
    w_cap = EmbodiedWorld(driver=_MiniArmDriver(), include_harness_tools=True)
    kb_cap = ExecutableKnowledge(ws_cap)
    rt_cap = GovernedRuntime(w_cap, journal_path=ws_cap / "runtime" / "wal.sqlite", recordings_dir=ws_cap / "recordings", knowledge=kb_cap)

    class _TinyCapSLOs(OperationalSLOs):
        max_diagnostics_chars: int = 40

    bad_cap = "def run_policy(mcp, params):\n    return {'status': 'failed'}\n"
    evo_cap = EvolutionEngine(
        objective=Objective(slos=_TinyCapSLOs(max_explore_rounds=0, max_evolution_iters=3), envelope=VariationEnvelope(dev_task_id="reach", dev_seed=0, split_kind="seen_dev")),
        world=w_cap, knowledge=kb_cap, runtime=rt_cap, traces=AuditTraceStore(ws_cap),
        llm_fn=lambda _p: {"source": bad_cap, "raw_output": f"```python\n{bad_cap}```", "usage": {"input_tokens": 10, "output_tokens": 5}},
    )
    out_cap = evo_cap.evolve()
    assert out_cap.converged is False and out_cap.phase == "stopped_evidence_incomplete" and out_cap.llm_calls_count == 1


def test_sira_ity_limit_refusal_violated_limit_precedence_over_swept_clearance() -> None:
    """`sira-ity`: `extract_step_outcome_projection` prioritizes `violated_limit` / `LIMIT_REFUSAL:` over nested `swept_clearance.reason`."""
    from sira.self_audit import extract_step_outcome_projection

    # (a) status="limit_refusal", violated_limit="non_planar_tilt_unsupported", swept_clearance.decision="clear"
    p_tilt = extract_step_outcome_projection({
        "step": 12, "action": "preview_motion", "state": "LIMIT_REFUSAL: non_planar_tilt_unsupported",
        "result_preview": json.dumps({
            "ok": False, "status": "limit_refusal", "violated_limit": "non_planar_tilt_unsupported",
            "swept_clearance": {"decision": "clear", "reason": "swept_corridor_verified_observed_free"},
        }),
    })
    assert p_tilt["decision"] == "limit_refusal" and p_tilt["reason"] == "non_planar_tilt_unsupported"
    assert p_tilt["secondary_verdict"] == {"field": "swept_clearance", "decision": "clear", "reason": "swept_corridor_verified_observed_free"}

    # Also verify raw_payload / no-LIMIT_REFUSAL-state-prefix call path
    p_raw = extract_step_outcome_projection(
        {"step": 13, "action": "preview_motion", "state": "done"},
        raw_payload={"ok": False, "status": "limit_refusal", "violated_limit": "non_planar_tilt_unsupported", "swept_clearance": {"decision": "clear", "reason": "swept_corridor_verified_observed_free"}},
    )
    assert p_raw["decision"] == "limit_refusal" and p_raw["reason"] == "non_planar_tilt_unsupported"

    # (b) status="limit_refusal", violated_limit="urdf_ik_unreachable(...)", swept_clearance.unknown_cause="out_of_camera_fov"
    p_ik = extract_step_outcome_projection({
        "step": 22, "action": "preview_motion", "state": "LIMIT_REFUSAL: urdf_ik_unreachable(pos_err_mm=6.21,ang_err_deg=0.89)",
        "result_preview": json.dumps({
            "ok": False, "status": "limit_refusal", "violated_limit": "urdf_ik_unreachable(pos_err_mm=6.21,ang_err_deg=0.89)",
            "swept_clearance": {"decision": "unknown", "unknown_cause": "out_of_camera_fov"},
        }),
    })
    assert p_ik["decision"] == "limit_refusal" and p_ik["reason"] == "urdf_ik_unreachable(pos_err_mm=6.21,ang_err_deg=0.89)"
    assert p_ik["secondary_verdict"] == {"field": "swept_clearance", "decision": "unknown", "reason": "out_of_camera_fov"}

    # Also verify replay reconciliation when legacy archived step["outcome"] carried overwritten reason
    p_archived = extract_step_outcome_projection({
        "step": 23, "action": "preview_motion", "state": "LIMIT_REFUSAL: non_planar_tilt_unsupported",
        "outcome": {"step": 23, "tool": "preview_motion", "decision": "limit_refusal", "reason": "swept_corridor_verified_observed_free", "cursor": None},
        "result_preview": json.dumps({"ok": False, "status": "limit_refusal", "violated_limit": "non_planar_tilt_unsupported"}),
    })
    assert p_archived["decision"] == "limit_refusal" and p_archived["reason"] == "non_planar_tilt_unsupported"

    # (c) Control: status="done", ok=True, swept_clearance.unknown_cause="robot_self_occlusion" -> decision="unknown", reason="robot_self_occlusion"
    p_ctrl = extract_step_outcome_projection({
        "step": 21, "action": "preview_motion", "state": "done",
        "result_preview": json.dumps({
            "ok": True, "status": "done", "violated_limit": None,
            "swept_clearance": {"decision": "unknown", "unknown_cause": "robot_self_occlusion"},
        }),
    })
    assert p_ctrl["decision"] == "unknown" and p_ctrl["reason"] == "robot_self_occlusion" and "secondary_verdict" not in p_ctrl


def test_sira_91u_and_9rh_self_occlusion_policy_attribution_and_interprocedural_ast_preflight(tmp_path: Path) -> None:
    """`sira-91u` & `sira-9rh`:
    1. `GovernedMcpProxy.perception_blocks` preserves `unknown_cause` & `recovery_action` and `classify_mcp_execution`
       routes policy-induced `robot_self_occlusion` / `approach_corridor_unobserved*` to `layer='policy', auto_repair_eligible=True`
       (`PATH_1_POLICY_EVOLUTION`), while keeping genuine Plane-2 sensor faults on `layer='perception', auto_repair_eligible=False`.
    2. `check_mcp_policy_ast` (`GovernedRuntime.preflight`) propagates closed `outputSchema` sets across local helper calls
       and return values with flow-sensitive `'k' in resp` narrowing — catching `sixprim-v5` & `sixprim-v6` `it0` helper
       key misses at 0 simulator resets with 0 false positives on `it1..it3` or guarded/open helpers.
    """
    from types import SimpleNamespace
    from sira.attribution import classify_mcp_execution
    from sira.canonical_mcp_host import SiraCanonicalMcpHost
    from sira.evidencescene_bridge import SiraEvidenceSceneBridge
    from sira.mcp_protocol import McpClient, McpServer, McpToolSpec
    from sira.sandbox import GovernedMcpProxy, check_mcp_policy_ast

    # --- Part A: sira-91u self-occlusion attribution & negative sensor controls ---
    srv_occ = McpServer(name="occ-test")
    occ_payload: dict[str, Any] = {}
    srv_occ.register_tool(
        McpToolSpec(
            name="es_query_affordances",
            description="Query affordances.",
            input_schema={"type": "object", "properties": {"entity_id": {"type": "string"}}, "required": ["entity_id"]},
            read_only=True,
            idempotent=True,
        ),
        lambda _a: dict(occ_payload),
    )
    cl_occ = McpClient(transport="local", local_server=srv_occ)
    tools_occ = cl_occ.rpc("tools/list", {})[1]["result"]["tools"]

    occ_payload = {
        "status": "unknown",
        "decision": "unknown",
        "reason": "approach_corridor_unobserved_requires_reobservation",
        "approach_clearance": {
            "decision": "unknown",
            "unknown_cause": "robot_self_occlusion",
            "reobservation_hint": {"recovery_action": "reposition_occluding_robot_links_and_reingest"},
        },
    }
    p_self_occ = GovernedMcpProxy(cl_occ, tools_occ, journal_path=tmp_path / "occ.sqlite", run_tag="occ")
    p_self_occ.es_query_affordances(entity_id="carrot")
    assert p_self_occ.perception_blocks[-1]["unknown_cause"] == "robot_self_occlusion"
    assert p_self_occ.perception_blocks[-1]["recovery_action"] == "reposition_occluding_robot_links_and_reingest"
    attr_self = classify_mcp_execution(ast_check={"compliant": True}, proxy=p_self_occ, verify_result={"passed": False}, runtime_error=None)
    assert attr_self["layer"] == "policy" and attr_self["auto_repair_eligible"] is True

    # Negative controls: genuine Plane-2 sensor/stream faults remain layer='perception', auto_repair_eligible=False
    for bad_reason in ("no_observation", "depth_dropout", "stale_camera_stream", "uncalibrated_camera"):
        occ_payload = {"status": "insufficient_observability", "decision": "unavailable", "reason": bad_reason}
        p_bad = GovernedMcpProxy(cl_occ, tools_occ, journal_path=tmp_path / f"{bad_reason}.sqlite", run_tag=bad_reason)
        p_bad.es_query_affordances(entity_id="carrot")
        attr_bad = classify_mcp_execution(ast_check={"compliant": True}, proxy=p_bad, verify_result={"passed": False}, runtime_error=None)
        assert attr_bad["layer"] == "perception" and attr_bad["auto_repair_eligible"] is False, f"{bad_reason} misrouted: {attr_bad}"

    attr_hist = classify_mcp_execution(
        ast_check={"compliant": True}, proxy=None, verify_result={"passed": False}, runtime_error=None,
        revision_change={"cause": "historical_correction", "detail": "baseline invalidated"},
    )
    assert attr_hist["layer"] == "perception" and attr_hist["auto_repair_eligible"] is False

    # Replay live sixprim-v6 iter_3 recording if available
    v6_dir = Path(__file__).resolve().parents[1] / "workspaces" / "ladder-simpler-sixprim-v6" / "recordings"
    if v6_dir.is_dir():
        for v6_p3 in sorted(v6_dir.glob("sira-evidence-s1-all1_plate-it3-s0-*.json")):
            d6 = json.loads(v6_p3.read_text(encoding="utf-8"))
            st_last = (d6.get("mcp_trace") or [{}])[-1]
            pm_last = json.loads(st_last["result_preview"]) if str(st_last.get("result_preview") or "").startswith("{") else {}
            ac_last = pm_last.get("approach_clearance") if isinstance(pm_last.get("approach_clearance"), dict) else {}
            p_v6 = SimpleNamespace(
                perception_blocks=[{
                    "step": st_last.get("step", 23), "tool": st_last.get("action", "es_query_affordances"),
                    "code": "decision_unknown", "detail": pm_last.get("reason") or "approach_corridor_unobserved_requires_reobservation",
                    "unknown_cause": ac_last.get("unknown_cause") or "robot_self_occlusion",
                }],
                unknown_events_observed=0, queried_after_unknown=False, acted_after_perception_block=False,
                non_idempotent_counts={}, non_idempotent_intent_counts={},
                limit_refusals=[], dry_run_refusals=[], schema_key_misses=[], contact_aborts=[], sensor_mismatches=[], output_contract_violations=[],
                methods=[s["action"] for s in (d6.get("mcp_trace") or ())], call_count=len(d6.get("mcp_trace") or ()),
                total_physical_steps=int(d6.get("physical_steps") or 0), initial_remaining_steps=100, final_remaining_steps=94, terminal_stationary_ticks=None,
            )
            attr_v6 = classify_mcp_execution(ast_check={"compliant": True}, proxy=p_v6, verify_result=d6.get("verifier_result"), runtime_error=None)
            assert attr_v6["layer"] == "policy" and attr_v6["auto_repair_eligible"] is True

    # --- Part B: sira-9rh inter-procedural outputSchema AST preflight ---
    can_srv = SiraCanonicalMcpHost(_MiniArmDriver(), es_bridge=SiraEvidenceSceneBridge()).build_mcp_server()
    can_tools = can_srv.list_tools_dicts()
    can_allowed = [t["name"] for t in can_tools]

    # 1. Polymorphic helper: `freshness_status` is now a declared shared `es_*` envelope key (sira-y98),
    #    while `decision` on `preview_motion` (v6 it0 pattern) remains undeclared -> only the latter is caught!
    bad_poly_src = (
        "def run_policy(mcp, params):\n"
        "    def accepted(response):\n"
        "        return response.get('status') != 'error' and response.get('decision') != 'unknown' and response.get('freshness_status') != 'stale'\n"
        "    def scene():\n"
        "        s = mcp.es_get_scene_summary(refresh=True)\n"
        "        return s if accepted(s) else s\n"
        "    st = scene()\n"
        "    pr = mcp.preview_motion(arm='arm', waypoints_xyz_m=[[0.25, 0.0, 0.2]])\n"
        "    return {'status': 'completed' if accepted(pr) and st else 'failed'}\n"
    )
    chk_bad = check_mcp_policy_ast(bad_poly_src, allowed_tools=can_allowed, entry_fn="run_policy", tools=can_tools)
    assert chk_bad["compliant"] is False
    joined_v = "\n".join(chk_bad["violations"])
    assert "decision" in joined_v and "preview_motion" in joined_v
    # `freshness_status` is a legal shared `es_*` envelope key (sira-y98); only the robot-primitive side still flags it.
    assert not any("freshness_status" in v and "es_get_scene_summary" in v for v in chk_bad["violations"])

    # 2. Properly `'k' in resp`-guarded polymorphic helper + open non-MCP dict helper -> passes cleanly (0 false positives!)
    good_poly_src = (
        "def run_policy(mcp, params):\n"
        "    def accepted(response):\n"
        "        if 'swept_clearance' in response:\n"
        "            return response['ok'] and response['swept_clearance']['decision'] == 'clear'\n"
        "        if 'freshness_status' in response and response['freshness_status'] == 'stale':\n"
        "            return False\n"
        "        return response.get('status') != 'error' and ('decision' not in response or response.get('decision') != 'unknown')\n"
        "    def read_opt(d):\n"
        "        return d.get('custom_user_field')\n"
        "    s = mcp.es_get_scene_summary(refresh=True)\n"
        "    aff = mcp.es_query_affordances(entity_id='obj_0')\n"
        "    pr = mcp.preview_motion(arm='arm', waypoints_xyz_m=[[0.25, 0.0, 0.2]])\n"
        "    read_opt(s)\n"
        "    read_opt(params)\n"
        "    ok = accepted(s) and accepted(aff) and accepted(pr)\n"
        "    return {'status': 'completed' if ok else 'failed'}\n"
    )
    chk_good = check_mcp_policy_ast(good_poly_src, allowed_tools=can_allowed, entry_fn="run_policy", tools=can_tools)
    assert chk_good["compliant"] is True, f"Unexpected false positive: {chk_good['violations']}"

    # 3. Replay live sixprim-v5 and sixprim-v6 LLM transcripts:
    #    v5 it0 (undeclared `freshness_status`) is now accepted by the unified envelope (sira-y98 regression),
    #    v6 it0 (undeclared `decision` on `preview_motion`) is still caught, and both repair cleanly!
    ws_root = Path(__file__).resolve().parents[1] / "workspaces"
    for ws_name, exp_key in (("ladder-simpler-sixprim-v5", None), ("ladder-simpler-sixprim-v6", "decision")):
        tr_file = ws_root / ws_name / "traces" / "llm_calls.jsonl"
        if tr_file.is_file():
            rows = [json.loads(ln) for ln in tr_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            pols = [r for r in rows if r.get("origin") in ("llm_compile", "llm_repair") and r.get("extracted_source")]
            if len(pols) >= 2:
                c0 = check_mcp_policy_ast(pols[0]["extracted_source"], allowed_tools=can_allowed, entry_fn="run_policy", tools=can_tools)
                if exp_key is None:
                    assert c0["compliant"] is True, f"{ws_name} it0 should now pass the unified envelope: {c0['violations']}"
                else:
                    assert c0["compliant"] is False and any(exp_key in v for v in c0["violations"])
                for r_ok in pols[1:]:
                    c_ok = check_mcp_policy_ast(r_ok["extracted_source"], allowed_tools=can_allowed, entry_fn="run_policy", tools=can_tools)
                    assert c_ok["compliant"] is True, f"{ws_name} repair false positive: {c_ok['violations']}"


def _ekb_mp_calibration_worker(ws_path: str, conn: Any, ev_id: str, width: float) -> None:
    kb_w = ExecutableKnowledge(Path(ws_path))
    conn.send("opened")
    conn.recv()
    kb_w.record_empirical_calibration(
        embodiment_id="review-arm", evidence_source="fixture", mcp_tools_sha256="abcdef0123456789",
        gripper_widths_m=[width], evidence_id=ev_id,
    )
    conn.send("committed")


def test_sira_abm_and_ngq_multiprocess_ekb_locking_and_strict_promotion_replay(tmp_path: Path) -> None:
    """`sira-abm` & `sira-ngq`:
    1. Concurrent processes opening the same EKB serialize commits via cross-process lock + reload-merge (neither overwrites the other);
       duplicate events remain idempotent, process restart preserves merged facts, and interleaved retraction works consistently.
    2. `promote_verified_skill_to_main` idempotent replay requires matching `urdf_sha256`, `evidence_source`, `verified_seeds`,
       and `min_verified_seeds` — never falsely replaying stale seeds/URDF metadata under a different identity.
    """
    from multiprocessing import get_context

    # Part 1: sira-abm concurrent multi-process calibration + idempotent duplicate + retraction + restart
    ws_mp = tmp_path / "ws_mp"
    kb1 = ExecutableKnowledge(ws_mp)
    ctx = get_context("spawn")
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=_ekb_mp_calibration_worker, args=(str(ws_mp), child, "second", 0.08))
    proc.start()
    try:
        assert parent.poll(15) and parent.recv() == "opened"
        kb1.record_empirical_calibration(
            embodiment_id="review-arm", evidence_source="fixture", mcp_tools_sha256="abcdef0123456789",
            gripper_widths_m=[0.04], evidence_id="first",
        )
        parent.send("go")
        assert parent.poll(15) and parent.recv() == "committed"
        proc.join(15)
        assert proc.exitcode == 0
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(5)

    # Duplicate event idempotency (same payload -> no-op) & conflicting payload -> explicit ValueError
    kb1.record_empirical_calibration(
        embodiment_id="review-arm", evidence_source="fixture", mcp_tools_sha256="abcdef0123456789",
        gripper_widths_m=[0.04], evidence_id="first",
    )
    with pytest.raises(ValueError, match="Conflicting empirical calibration payload"):
        kb1.record_empirical_calibration(
            embodiment_id="review-arm", evidence_source="fixture", mcp_tools_sha256="abcdef0123456789",
            gripper_widths_m=[0.09], evidence_id="first",
        )
    idx_raw = json.loads((ws_mp / "knowledge" / ".sira_facts_index.json").read_text(encoding="utf-8"))
    rec = next(iter(idx_raw.values()))
    assert rec["processed_event_ids"] == ["first", "second"]
    assert rec["observed_gripper_width_range_m"] == [0.04, 0.08]

    kb_restarted = ExecutableKnowledge(ws_mp)
    ret = kb_restarted.retract_or_narrow_knowledge(
        embodiment_id="review-arm", evidence_source="fixture", mcp_tools_sha256="abcdef0123456789",
        fact_keys=["observed_gripper_width_range_m"], reason="recalibrated", contradicting_receipt_ref="ev-ret-1",
    )
    assert ret["retracted_facts_count"] == 1
    kb1.record_empirical_calibration(
        embodiment_id="review-arm", evidence_source="fixture", mcp_tools_sha256="abcdef0123456789",
        gripper_widths_m=[0.05], evidence_id="third",
    )
    rec2 = next(iter(json.loads((ws_mp / "knowledge" / ".sira_facts_index.json").read_text(encoding="utf-8")).values()))
    assert rec2["processed_event_ids"] == ["first", "second", "third"]
    assert rec2["observed_gripper_width_range_m"] == [0.05, 0.05]

    # Commit failure mid-write MUST roll back uncommitted index/markdown edits rather than silently overwriting
    orig_commit = kb1.commit_if_dirty

    def _fail_commit(*_a: Any, **_kw: Any) -> str | None:
        raise RuntimeError("simulated git commit failure")

    kb1.commit_if_dirty = _fail_commit  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="simulated git commit failure"):
            kb1.record_empirical_calibration(
                embodiment_id="review-arm", evidence_source="fixture", mcp_tools_sha256="abcdef0123456789",
                gripper_widths_m=[0.12], evidence_id="fourth_aborted",
            )
    finally:
        kb1.commit_if_dirty = orig_commit  # type: ignore[method-assign]
    rec_after_fail = next(iter(json.loads((ws_mp / "knowledge" / ".sira_facts_index.json").read_text(encoding="utf-8")).values()))
    assert rec_after_fail["processed_event_ids"] == ["first", "second", "third"]
    assert rec_after_fail["observed_gripper_width_range_m"] == [0.05, 0.05]

    # Part 2: sira-ngq strict promotion idempotency (URDF & verified_seeds identity)
    from sira.contracts import digest
    ws_pr = tmp_path / "ws_pr"
    kb_p = ExecutableKnowledge(ws_pr)
    tr_p = AuditTraceStore(ws_pr)
    pol_src = "def run_policy(mcp, params):\n    return {'status': 'completed', 'summary': 'ok'}\n"
    raw_resp = f"```python\n{pol_src}```"
    tr_p.append_llm_call({"call_id": 1, "origin": "llm_compile", "provider": "fixture_prov", "model": "fixture", "prompt": "p", "prompt_chars": 1, "raw_response": raw_resp, "response_chars": len(raw_resp), "extracted_source": pol_src, "extracted_sha256": digest(pol_src)})

    base_kw = dict(
        embodiment_id="arm-x", evidence_source="fixture", mcp_tools_sha256="1122334455667788",
        urdf_sha256="a" * 64, task_id="pour_demo", task_instruction="pour", policy_source=pol_src,
        verify_result={"passed": True}, charter_satisfied=True, verified_seeds=(3, 13), min_verified_seeds=2,
    )
    r_first = kb_p.promote_verified_skill_to_main(**base_kw)
    assert r_first["promoted"] is True and not r_first.get("idempotent_replay")

    r_same = kb_p.promote_verified_skill_to_main(**base_kw)
    assert r_same["promoted"] is True and r_same.get("idempotent_replay") is True
    assert r_same["verified_seeds"] == [3, 13] and r_same["required_seeds"] == 2

    # Different URDF + wider verified seeds MUST NOT return stale idempotent_replay!
    r_diff = kb_p.promote_verified_skill_to_main(**{**base_kw, "urdf_sha256": "f" * 64, "verified_seeds": (2, 4, 6), "min_verified_seeds": 3})
    assert r_diff["promoted"] is True and r_diff.get("idempotent_replay") is False
    assert r_diff["verified_seeds"] == [2, 4, 6] and r_diff["required_seeds"] == 3
    meta_after = json.loads((ws_pr / "knowledge" / "skills" / "arm-x" / "pour_demo" / "meta.json").read_text(encoding="utf-8"))
    assert meta_after["urdf_sha256"] == "f" * 16 and meta_after["verified_seeds"] == [2, 4, 6] and meta_after["required_seeds"] == 3

    # Part 3: sira-ygm omitting verified_seeds or passing empty () MUST fail closed without writing fabricated [0] to main;
    # explicit (0,) and explicit (3,) MUST both persist exact main verified_seeds.
    no_seed_kw = {k: v for k, v in base_kw.items() if k not in ("verified_seeds", "min_verified_seeds")}
    with pytest.raises(ValueError, match="without explicit verified_seeds"):
        kb_p.promote_verified_skill_to_main(**no_seed_kw)
    with pytest.raises(ValueError, match="without at least one verified seed"):
        kb_p.promote_verified_skill_to_main(**{**no_seed_kw, "verified_seeds": ()})
    main_meta_unchanged = json.loads(kb_p._git("show", "main:skills/arm-x/pour_demo/meta.json").stdout)
    assert main_meta_unchanged["verified_seeds"] == [2, 4, 6]

    r_zero = kb_p.promote_verified_skill_to_main(**{**no_seed_kw, "verified_seeds": (0,), "min_verified_seeds": 1})
    assert r_zero["promoted"] is True and r_zero["verified_seeds"] == [0]
    assert json.loads(kb_p._git("show", "main:skills/arm-x/pour_demo/meta.json").stdout)["verified_seeds"] == [0]

    r_three = kb_p.promote_verified_skill_to_main(**{**no_seed_kw, "verified_seeds": (3,), "min_verified_seeds": 1})
    assert r_three["promoted"] is True and r_three["verified_seeds"] == [3]
    assert json.loads(kb_p._git("show", "main:skills/arm-x/pour_demo/meta.json").stdout)["verified_seeds"] == [3]


def test_sira_1s5_relevance_and_budget_selected_prompt_knowledge_stage1_capture(tmp_path: Path) -> None:
    """`sira-1s5`: Stage-1 prompt knowledge selector injects composable contracts for related tasks, excludes unrelated tasks, enforces char/token budgets, and records retrieval receipts."""
    from sira.contracts import digest

    ws = tmp_path / "ws_1s5"
    drv = _MiniArmDriver()
    world = EmbodiedWorld(driver=drv, include_harness_tools=True)
    contract = world.discover_contract(force=True)
    kb = ExecutableKnowledge(ws)
    traces = AuditTraceStore(ws)

    # Freeze a >1500-char `single_point` skill on `main` under the exact same embodiment, URDF, and MCP contract
    helper_padding = "\n".join(f"def _waypoint_helper_{i}(x):\n    return x + 0.0\n" for i in range(36))
    single_point_src = (
        f"{helper_padding}\n"
        "def run_policy(mcp, params):\n"
        "    mcp.get_robot_state()\n"
        "    mcp.move_arms(waypoints_by_arm={'arm': [[0.35, 0.0, 0.20]]}, command_id='sp-0')\n"
        "    return {'status': 'completed', 'summary': 'reached single_point'}\n"
    )
    assert len(single_point_src) > 1400
    raw_sp = f"```python\n{single_point_src}```"
    traces.append_llm_call({
        "call_id": 1, "origin": "llm_compile", "provider": "fixture_prov", "model": "fixture",
        "prompt": "init", "prompt_chars": 4, "raw_response": raw_sp, "response_chars": len(raw_sp),
        "extracted_source": single_point_src, "extracted_sha256": digest(single_point_src),
    })
    promo = kb.promote_verified_skill_to_main(
        embodiment_id=contract.execution_authority, evidence_source=contract.evidence_source,
        mcp_tools_sha256=contract.mcp_tools_sha256, urdf_sha256=contract.urdf_sha256,
        task_id="single_point", task_instruction="Move end effector to target single point waypoint and hold.",
        policy_source=single_point_src, verify_result={"passed": True, "detail": "2/2 seeds"},
        verified_seeds=(0, 1), min_verified_seeds=2, charter_satisfied=True, tools=world.policy_tools(),
    )
    assert promo["promoted"] is True

    # 1. Unrelated task on identical embodiment & contract via real Stage-1 EvolutionEngine.evolve() entry point
    unrelated_prompts: list[str] = []
    stub_pol = "def run_policy(mcp, params):\n    mcp.get_robot_state()\n    return {'status': 'observed'}\n"

    def _capture_unrelated(p: str) -> dict[str, Any]:
        unrelated_prompts.append(p)
        return {"source": stub_pol, "raw_output": f"```python\n{stub_pol}```"}

    rt = GovernedRuntime(world, journal_path=ws / "runtime" / "wal.sqlite", recordings_dir=ws / "recordings", knowledge=kb)
    evo_unrel = EvolutionEngine(
        objective=Objective(
            slos=OperationalSLOs(max_explore_rounds=0, max_evolution_iters=1),
            envelope=VariationEnvelope(dev_task_id="independent_observation_only", dev_seed=0, split_kind="seen_dev"),
        ),
        world=world, knowledge=kb, runtime=rt, traces=traces, llm_fn=_capture_unrelated,
    )
    evo_unrel.evolve(task_instruction="Inspect camera calibration metadata without moving joints.")
    assert len(unrelated_prompts) == 1
    assert "_waypoint_helper_0" not in unrelated_prompts[0]
    assert "single_point" not in unrelated_prompts[0]

    # 2. Related task on identical embodiment & contract via Stage-1 EvolutionEngine.evolve() entry point
    related_prompts: list[str] = []
    compose_pol = (
        "def run_policy(mcp, params):\n"
        "    return skills.invoke('single_point', {'instruction': params['instruction']})\n"
    )

    def _capture_related(p: str) -> dict[str, Any]:
        related_prompts.append(p)
        return {"source": compose_pol, "raw_output": f"```python\n{compose_pol}```"}

    evo_rel = EvolutionEngine(
        objective=Objective(
            slos=OperationalSLOs(max_explore_rounds=0, max_evolution_iters=1),
            envelope=VariationEnvelope(dev_task_id="multi_point_patrol", dev_seed=0, split_kind="seen_dev"),
        ),
        world=world, knowledge=kb, runtime=rt, traces=traces, llm_fn=_capture_related,
    )
    out_rel = evo_rel.evolve(task_instruction="Visit single point waypoint first using composable skill.")
    assert out_rel.converged is True
    assert len(related_prompts) == 1
    assert "skills.invoke('single_point'" in related_prompts[0]
    assert "_waypoint_helper_0" not in related_prompts[0]

    # Verify knowledge_retrieval receipts persisted on traces/llm_calls.jsonl for both Stage-1 runs
    logged_rows = [json.loads(ln) for ln in traces.llm_log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    unrel_rec = logged_rows[-2]["knowledge_retrieval"]
    rel_rec = logged_rows[-1]["knowledge_retrieval"]
    assert any(e.get("skill_name") == "single_point" and e.get("reason") == "unrelated_task_zero_token_overlap" for e in unrel_rec["excluded_entries"])
    assert any(e.get("skill_name") == "single_point" and e.get("inclusion_mode") == "composable_contract" and e.get("source_injected") is False for e in rel_rec["selected_entries"])

    # 3. Tight available_input_tokens budget strictly caps same-task source injection
    tight = kb.select_prompt_knowledge(
        embodiment_id=contract.execution_authority, mcp_tools_sha256=contract.mcp_tools_sha256,
        evidence_source=contract.evidence_source, urdf_sha256=contract.urdf_sha256,
        current_task_id="single_point", current_task_instruction="Move to single point",
        available_input_tokens=180, max_chars=4800,
    )
    assert tight["receipt"]["budget"]["effective_char_budget"] == 720
    assert len(tight["rendered_block"]) <= 720


def test_sira_1ps_4v6_5ap_eyv_selection_gate2_rollback_ledger_and_incremental_usage(tmp_path: Path) -> None:
    """`sira-5ap`, `sira-1ps`, `sira-4v6`, `sira-eyv`:
    - `sira-5ap`: extra failed physical steps, extra non-readonly writes, or later iter_index never inflate progress_rank; ties keep parent SHA.
    - `sira-1ps`: after child regression rollback, next repair prompt's target, hypothesis_ledger (slim & wide), and probes all resolve to parent SHA/episode while rejected child is logged in regression notes.
    - `sira-4v6`: Gate 2 separates required verify_seeds from regression_cases, deduplicates overlapping layouts, and prevents regression seeds from substituting for failed required verify_seeds.
    - `sira-eyv`: EvolutionOutcome.resource_usage reports current-run incremental cost separately from inherited/cumulative workspace lineage across cold start, pre-seeded lineage, sequential runs, and restarts without mutating old records.
    """
    from dataclasses import replace
    from sira.contracts import digest

    # --- 1. sira-5ap: progress_rank negative & positive controls + tie preserves parent SHA ---
    obj_rank = Objective()
    ev_base = ExecutionEvidence(
        evidence_id="p0", task_id="reach", seed=3, skill_sha256="a" * 64,
        split_kind="seen_dev", task_passed=False, score_100=0.0, physical_steps=1, non_readonly_calls=1,
    )
    ev_more_steps = replace(ev_base, evidence_id="c_steps", skill_sha256="b" * 64, physical_steps=6, non_readonly_calls=5)
    ev_stage_gain = replace(ev_base, evidence_id="c_ckpt", skill_sha256="c" * 64, verifier_result={"passed": False, "metrics": {"checkpoints_reached": 1}})
    ev_passed = replace(ev_base, evidence_id="c_pass", skill_sha256="d" * 64, task_passed=True, score_100=100.0)
    assert obj_rank.evaluate([ev_base], iter_index=1).progress_rank == obj_rank.evaluate([ev_base], iter_index=0).progress_rank
    assert not (obj_rank.evaluate([ev_more_steps], iter_index=0).progress_rank > obj_rank.evaluate([ev_base], iter_index=0).progress_rank)
    assert obj_rank.evaluate([ev_stage_gain], iter_index=0).progress_rank > obj_rank.evaluate([ev_base], iter_index=0).progress_rank
    assert obj_rank.evaluate([ev_passed], iter_index=0).progress_rank > obj_rank.evaluate([ev_stage_gain], iter_index=0).progress_rank

    pol_good = (
        "def run_policy(mcp, params):\n"
        "    gx = float(str(params['instruction']).split('x=')[1])\n"
        "    mcp.move_arms(waypoints_by_arm={'arm': [[gx, 0.0, 0.20]]}, command_id='ok-0')\n"
        "    return {'status': 'completed'}\n"
    )
    pol_tie_parent = (
        "def run_policy(mcp, params):\n"
        "    mcp.move_arms(waypoints_by_arm={'arm': [[0.20, 0.0, 0.20]]}, command_id='p-0')\n"
        "    return {'status': 'short_1'}\n"
    )
    pol_tie_child_extra_steps = (
        "def run_policy(mcp, params):\n"
        "    mcp.move_arms(waypoints_by_arm={'arm': [[0.20, 0.0, 0.20]]}, command_id='c-0')\n"
        "    mcp.move_arms(waypoints_by_arm={'arm': [[0.21, 0.0, 0.20]]}, command_id='c-1')\n"
        "    return {'status': 'short_many_steps'}\n"
    )
    tie_prompts: list[str] = []
    tie_drafts = [pol_tie_parent, pol_tie_child_extra_steps, pol_good]

    def _tie_llm(p: str) -> dict[str, Any]:
        src = tie_drafts[len(tie_prompts)]
        tie_prompts.append(p)
        return {"source": src, "raw_output": f"```python\n{src}```"}

    ws_tie = tmp_path / "ws_5ap_tie"
    w_tie = EmbodiedWorld(driver=_MiniArmDriver(), include_harness_tools=True)
    kb_tie = ExecutableKnowledge(ws_tie)
    rt_tie = GovernedRuntime(w_tie, journal_path=ws_tie / "runtime" / "wal.sqlite", recordings_dir=ws_tie / "recordings", knowledge=kb_tie)
    out_tie = EvolutionEngine(
        objective=Objective(slos=OperationalSLOs(max_explore_rounds=0, max_evolution_iters=3), envelope=VariationEnvelope(dev_task_id="reach", dev_seed=3, split_kind="seen_dev")),
        world=w_tie, knowledge=kb_tie, runtime=rt_tie, traces=AuditTraceStore(ws_tie), llm_fn=_tie_llm,
    ).evolve()
    assert out_tie.converged is True
    assert f"```python\n{pol_tie_parent.strip()}\n```" in tie_prompts[2]
    assert "tied without verifiable progress" in tie_prompts[2]

    # --- 2. sira-1ps: rollback preserves parent target, hypothesis_ledger (slim & wide), and probes ---
    class _Seed13SensitiveDriver(_MiniArmDriver):
        def reset(self, task_id: str, seed: int) -> str:
            super().reset(task_id=task_id, seed=seed)
            self._goal_x = 0.35 if int(seed) == 3 else 0.44
            self._instruction = f"Reach x={self._goal_x:.2f}"
            return self._instruction

    pol_parent_s3_only = (
        "def run_policy(mcp, params):\n"
        "    mcp.move_arms(waypoints_by_arm={'arm': [[0.35, 0.0, 0.20]]}, command_id='s3-only')\n"
        "    return {'status': 'fixed_s3'}\n"
    )
    pol_child_regressed = (
        "def run_policy(mcp, params):\n"
        "    mcp.move_arms(waypoints_by_arm={'arm': [[0.18, 0.0, 0.18]]}, command_id='s3-broken')\n"
        "    return {'status': 'regressed_s3'}\n"
    )
    for tag_b, diag_chars in (("slim", 7600), ("wide", 64000)):
        ws_rb = tmp_path / f"ws_1ps_{tag_b}"
        w_rb = EmbodiedWorld(driver=_Seed13SensitiveDriver(), include_harness_tools=True)
        kb_rb = ExecutableKnowledge(ws_rb)
        rt_rb = GovernedRuntime(w_rb, journal_path=ws_rb / "runtime" / "wal.sqlite", recordings_dir=ws_rb / "recordings", knowledge=kb_rb)
        rb_prompts: list[str] = []
        rb_seq = [pol_parent_s3_only, pol_child_regressed, pol_good]

        def _rb_llm(p: str) -> dict[str, Any]:
            src = rb_seq[len(rb_prompts)]
            rb_prompts.append(p)
            return {"source": src, "raw_output": f"```python\n{src}```"}

        class _CustomCapSLOs(OperationalSLOs):
            max_diagnostics_chars: int = diag_chars

        out_rb = EvolutionEngine(
            objective=Objective(
                slos=_CustomCapSLOs(max_explore_rounds=0, max_evolution_iters=3),
                envelope=VariationEnvelope(dev_task_id="reach", dev_seed=3, verify_seeds=(13,), split_kind="seen_dev"),
            ),
            world=w_rb, knowledge=kb_rb, runtime=rt_rb, traces=AuditTraceStore(ws_rb), llm_fn=_rb_llm,
        ).evolve()
        assert out_rb.converged is True and len(rb_prompts) == 3
        diag_it1, _ = json.JSONDecoder().raw_decode(rb_prompts[1].split("FAILURE DIAGNOSTICS:\n")[1])
        diag_it2, _ = json.JSONDecoder().raw_decode(rb_prompts[2].split("FAILURE DIAGNOSTICS:\n")[1])
        for dg in (diag_it1, diag_it2):
            tp = dg["repair_target_provenance"]
            hl = dg["hypothesis_ledger"]
            assert tp["repair_episode_seed"] == 13
            assert hl["seed"] == 13
            assert hl["receipt_ref"] == f"sira-evidence-{tp['evidence_id']}.json"
            assert hl["candidate_skill_sha256"] == tp["candidate_skill_sha256"]
        assert "REVERTED REGRESSION ATTEMPTS" in rb_prompts[2]
        assert f"sha={digest(pol_child_regressed.strip())[:12]}" in rb_prompts[2]

    # --- 3. sira-4v6: Gate-2 verify_seeds vs regression_cases separation, overlap dedup, & non-substitution ---
    def _run_gate2_case(name: str, *, reg: tuple[tuple[str, int], ...], fail_s13: bool = False) -> Any:
        class _G2Driver(_Seed13SensitiveDriver):
            def verify_episode(self) -> dict[str, Any]:
                res = super().verify_episode()
                return {**res, "passed": False} if (fail_s13 and self._seed == 13) else res

        ws_g2 = tmp_path / f"ws_4v6_{name}"
        w_g2 = EmbodiedWorld(driver=_G2Driver(), include_harness_tools=True)
        kb_g2 = ExecutableKnowledge(ws_g2)
        rt_g2 = GovernedRuntime(w_g2, journal_path=ws_g2 / "runtime" / "wal.sqlite", recordings_dir=ws_g2 / "recordings", knowledge=kb_g2)
        return EvolutionEngine(
            objective=Objective(
                slos=OperationalSLOs(min_success_rate=0.5 if fail_s13 else 1.0, min_mean_score_100=50.0 if fail_s13 else 100.0, max_explore_rounds=0, max_evolution_iters=1),
                envelope=VariationEnvelope(dev_task_id="reach", dev_seed=3, verify_seeds=(13,), regression_cases=reg, split_kind="seen_dev"),
            ),
            world=w_g2, knowledge=kb_g2, runtime=rt_g2, traces=AuditTraceStore(ws_g2),
            llm_fn=lambda _p: {"source": pol_good, "raw_output": f"```python\n{pol_good}```"},
        ).evolve()

    out_extra = _run_gate2_case("extra", reg=(("reach", 23),))
    assert out_extra.converged is True and out_extra.promoted_skill is not None
    assert out_extra.promoted_skill["stage"] == "verified_main"
    assert out_extra.promoted_skill["verified_seeds"] == [3, 13] and out_extra.promoted_skill["required_seeds"] == 2
    assert out_extra.resource_usage["episodes_evaluated"] == 3

    out_overlap = _run_gate2_case("overlap", reg=(("reach", 13),))
    assert out_overlap.converged is True and out_overlap.promoted_skill is not None
    assert out_overlap.resource_usage["episodes_evaluated"] == 2
    meta_ov = json.loads((tmp_path / "ws_4v6_overlap" / "knowledge" / out_overlap.promoted_skill["skill_path"]).parent.joinpath("meta.json").read_text(encoding="utf-8"))
    assert meta_ov["regression_summary"]["overlapping_cases"] == ["reach:s13"]

    out_subst = _run_gate2_case("subst", reg=(("reach", 23),), fail_s13=True)
    assert out_subst.converged is False and out_subst.final_verdict.satisfied is False
    assert out_subst.route.path == "path_1_policy_evolution" and out_subst.promoted_skill is None

    # sira-ew5: min_success_rate=0 / min_mean_score_100=0 MUST still require verified pass on all required verify_seeds
    def _run_zero_slo_case(name: str, *, v_seeds: tuple[int, ...], fail_all: bool) -> Any:
        class _ZeroSloDriver(_Seed13SensitiveDriver):
            def verify_episode(self) -> dict[str, Any]:
                res = super().verify_episode()
                return {**res, "passed": False, "score_100": 0.0} if fail_all else res

        ws_z = tmp_path / f"ws_ew5_{name}"
        w_z = EmbodiedWorld(driver=_ZeroSloDriver(), include_harness_tools=True)
        kb_z = ExecutableKnowledge(ws_z)
        rt_z = GovernedRuntime(w_z, journal_path=ws_z / "runtime" / "wal.sqlite", recordings_dir=ws_z / "recordings", knowledge=kb_z)
        return EvolutionEngine(
            objective=Objective(
                slos=OperationalSLOs(min_success_rate=0.0, min_mean_score_100=0.0, max_explore_rounds=0, max_evolution_iters=1),
                envelope=VariationEnvelope(dev_task_id="reach", dev_seed=3, verify_seeds=v_seeds, split_kind="seen_dev"),
            ),
            world=w_z, knowledge=kb_z, runtime=rt_z, traces=AuditTraceStore(ws_z),
            llm_fn=lambda _p: {"source": pol_good, "raw_output": f"```python\n{pol_good}```"},
        ).evolve()

    out_z_pass = _run_zero_slo_case("pass_only", v_seeds=(3,), fail_all=False)
    assert out_z_pass.converged is True and out_z_pass.final_verdict.satisfied is True
    assert out_z_pass.route.path == "objective_satisfied"
    assert out_z_pass.promoted_skill is not None and out_z_pass.promoted_skill["stage"] == "verified_main"
    assert out_z_pass.promoted_skill["verified_seeds"] == [3]

    for z_name, z_seeds in (("clean_fail_single", (3,)), ("clean_fail_multi", (13,))):
        out_zf = _run_zero_slo_case(z_name, v_seeds=z_seeds, fail_all=True)
        assert out_zf.converged is False and out_zf.final_verdict.satisfied is False
        assert out_zf.route.path == "path_1_policy_evolution"
        assert out_zf.promoted_skill is None

    # --- 4. sira-eyv: per-run incremental vs inherited/cumulative resource_usage without mutating old records ---
    ws_eyv = tmp_path / "ws_eyv"
    tr_eyv = AuditTraceStore(ws_eyv)
    hist_line_1 = json.dumps({"recorded_utc": "2026-12-08T00:00:00Z", "call_id": 1, "origin": "llm_compile", "provider": "codex_cli", "model": "gpt-6-astra", "status": "completed", "wall_s": 21.5, "prompt": "h1", "prompt_chars": 2, "raw_response": f"```python\n{pol_tie_parent}```", "response_chars": len(pol_tie_parent) + 12, "extracted_source": pol_tie_parent, "extracted_sha256": digest(pol_tie_parent), "usage": {"input_tokens": 18000, "output_tokens": 700, "cached_input_tokens": 12000, "uncached_input_tokens": 6000, "total_tokens": 18700}})
    hist_line_2 = json.dumps({"recorded_utc": "2026-12-08T00:01:00Z", "call_id": 2, "origin": "llm_repair", "provider": "codex_cli", "model": "gpt-6-astra", "status": "completed", "wall_s": 24.279, "prompt": "h2", "prompt_chars": 2, "raw_response": f"```python\n{pol_good}```", "response_chars": len(pol_good) + 12, "extracted_source": pol_good, "extracted_sha256": digest(pol_good), "usage": {"input_tokens": 19506, "output_tokens": 808, "cached_input_tokens": 16416, "uncached_input_tokens": 3090, "total_tokens": 20314}})
    tr_eyv.llm_log_path.write_text(f"{hist_line_1}\n{hist_line_2}\n", encoding="utf-8")

    w_eyv = EmbodiedWorld(driver=_MiniArmDriver(), include_harness_tools=True)
    kb_eyv = ExecutableKnowledge(ws_eyv)
    rt_eyv = GovernedRuntime(w_eyv, journal_path=ws_eyv / "runtime" / "wal.sqlite", recordings_dir=ws_eyv / "recordings", knowledge=kb_eyv)
    eng_eyv = EvolutionEngine(
        objective=Objective(slos=OperationalSLOs(max_explore_rounds=0, max_evolution_iters=1), envelope=VariationEnvelope(dev_task_id="reach", dev_seed=3, verify_seeds=(13,), split_kind="seen_dev")),
        world=w_eyv, knowledge=kb_eyv, runtime=rt_eyv, traces=tr_eyv,
        llm_fn=lambda _p: {
            "source": pol_good, "raw_output": f"```python\n{pol_good}```", "wall_s": 1.25,
            "attempts": [
                {"attempt": 1, "status": "failed", "wall_s": 0.45, "usage": {"input_tokens": 500, "output_tokens": 20}},
                {"attempt": 2, "status": "completed", "wall_s": 0.80, "usage": {"input_tokens": 500, "output_tokens": 120}},
            ],
        },
    )
    out_run1 = eng_eyv.evolve()
    assert out_run1.llm_calls_count == 1
    assert out_run1.resource_usage["scope"] == "incremental_run"
    assert out_run1.resource_usage["llm_calls_total"] == 1 and out_run1.resource_usage["llm_attempts_total"] == 2
    assert out_run1.resource_usage["input_tokens"] == 1000 and out_run1.resource_usage["output_tokens"] == 140
    assert out_run1.resource_usage["inherited_llm_records_excluded"] == 2
    assert out_run1.resource_usage["inherited_lineage_usage"]["input_tokens"] == 37506
    assert out_run1.resource_usage["workspace_cumulative"]["llm_calls_total"] == 3
    assert out_run1.resource_usage["workspace_cumulative"]["input_tokens"] == 38506

    # Sequential run on the SAME EvolutionEngine instance + restarted EvolutionEngine instance on same workspace
    out_run2 = eng_eyv.evolve()
    assert out_run2.llm_calls_count == 1
    assert out_run2.resource_usage["llm_calls_total"] == 1 and out_run2.resource_usage["input_tokens"] == 1000
    assert out_run2.resource_usage["inherited_llm_records_excluded"] == 3
    assert out_run2.resource_usage["workspace_cumulative"]["llm_calls_total"] == 4

    out_restarted = EvolutionEngine(
        objective=Objective(slos=OperationalSLOs(max_explore_rounds=0, max_evolution_iters=1), envelope=VariationEnvelope(dev_task_id="reach", dev_seed=3, split_kind="seen_dev")),
        world=w_eyv, knowledge=ExecutableKnowledge(ws_eyv), runtime=rt_eyv, traces=AuditTraceStore(ws_eyv),
        llm_fn=lambda _p: {"source": pol_good, "raw_output": f"```python\n{pol_good}```", "usage": {"input_tokens": 300, "output_tokens": 50}},
    ).evolve()
    assert out_restarted.llm_calls_count == 1
    assert out_restarted.resource_usage["llm_calls_total"] == 1 and out_restarted.resource_usage["input_tokens"] == 300
    assert out_restarted.resource_usage["inherited_llm_records_excluded"] == 4
    assert out_restarted.resource_usage["workspace_cumulative"]["llm_calls_total"] == 5

    # Pre-seeded historical records remain byte-for-byte untouched
    final_lines = tr_eyv.llm_log_path.read_text(encoding="utf-8").splitlines()
    assert final_lines[0] == hist_line_1 and final_lines[1] == hist_line_2


def test_sira_u76_3ob_cnv_post_action_measured_state_stage_hypotheses_and_loop_key_preflight(tmp_path: Path) -> None:
    """`sira-u76` (P0), `sira-3ob` (P1), `sira-cnv` (P1):
    - `sira-u76`: `build_causal_episode_digest` & `format_repair_failure_diagnostics` preserve post-action `measured_state`
      (`eef_poses_by_arm.{xyz_m, yaw_rad}`, `gripper_widths_by_arm`, `telemetry.{commanded_yaw_rad, resolved_yaw_rad, jaw_symmetry_period_rad}`)
      across all budget profiles without `<dict/list len=...>` or `__more_keys__`.
    - `sira-3ob`: healthy `state='ready'`/`decision='clear'` calls are never flagged as anomalies even with nominal `reason`;
      `build_failure_hypothesis_ledger` scopes hypotheses to `first_failed_stage` (`post_action_verification`) rather than already-recovered
      upstream clearance steps; `analyze_policy_subroutines` inspects nested `def` helpers (including inside `try:`) and pinpoints suspect helpers.
    - `sira-cnv`: `check_mcp_policy_ast` resolves constant tuple/list/set `for key in (...):` loop variables and constant string aliases on
      closed `outputSchema` reads (`resp.get(key)`, `resp[key]`), while respecting `if key in resp:` guards with 0 false positives.
    """
    from sira.probing import analyze_policy_subroutines, build_failure_hypothesis_ledger
    from sira.sandbox import check_mcp_policy_ast
    from sira.self_audit import build_causal_episode_digest

    drv = _MiniArmDriver()
    full_tools = SiraCanonicalMcpHost(drv, es_bridge=object()).build_mcp_server().list_tools_dicts()
    pol_tools = [t for t in full_tools if t["name"] not in ("reset_episode", "verify_episode")]
    allowed = [t["name"] for t in pol_tools]

    # --- 1. sira-cnv: constant-tuple loop & constant-alias outputSchema preflight + guarded 0-FP controls ---
    bad_loop_src = (
        "def run_policy(mcp, params):\n"
        "    keys = ('status', 'decision', 'swept_clearance')\n"
        "    def evidence(response):\n"
        "        for key in keys:\n"
        "            val = response.get(key)\n"
        "        return val\n"
        "    s = mcp.es_get_scene_summary()\n"
        "    return {'v': evidence(s)}\n"
    )
    res_bad = check_mcp_policy_ast(bad_loop_src, allowed_tools=allowed, tools=pol_tools)
    assert res_bad["compliant"] is False
    assert any("swept_clearance" in v and "es_get_scene_summary" in v for v in res_bad["violations"])

    guarded_loop_src = (
        "def run_policy(mcp, params):\n"
        "    keys = ('status', 'decision', 'swept_clearance')\n"
        "    def evidence(response):\n"
        "        out = {}\n"
        "        for key in keys:\n"
        "            if key in response:\n"
        "                out[key] = response[key]\n"
        "        return out\n"
        "    s = mcp.es_get_scene_summary()\n"
        "    a = mcp.es_query_affordances(entity_id='obj')\n"
        "    return {'s': evidence(s), 'a': evidence(a)}\n"
    )
    res_guarded = check_mcp_policy_ast(guarded_loop_src, allowed_tools=allowed, tools=pol_tools)
    assert res_guarded["compliant"] is True, res_guarded["violations"]

    valid_only_tool_src = (
        "def run_policy(mcp, params):\n"
        "    def evidence(response):\n"
        "        for key in ('status', 'decision', 'freshness_status'):\n"
        "            _ = response.get(key)\n"
        "    a = mcp.es_query_affordances(entity_id='obj')\n"
        "    evidence(a)\n"
        "    return {'status': 'ok'}\n"
    )
    assert check_mcp_policy_ast(valid_only_tool_src, allowed_tools=allowed, tools=pol_tools)["compliant"] is True

    # --- 2. sira-u76 & sira-3ob: post-action measured_state, ready/clear non-anomaly, stage-scoped ledger, nested subroutines ---
    trace_v7_like = [
        {
            "step": 5, "action": "es_query_affordances", "arguments": {"entity_id": "carrot", "arm": "arm"},
            "state": "ready", "read_only": True, "telemetry": {"err": "grasp_body_affordance_certified"},
            "result_preview": '{"cursor": {"scene_id": "sira_scene", "epoch": 6, "revision": 3}, "status": "ready", "decision": "ready", "reason": "grasp_body_affordance_certified", "approach_clearance": {"decision": "clear", "reason": "approach_corridor_certified_free"}}',
        },
        {
            "step": 7, "action": "preview_motion", "arguments": {"arm": "arm", "waypoints_xyz_m": [[0.38, 0.14, 0.08]]},
            "state": "done", "read_only": True,
            "result_preview": '{"ok": true, "status": "done", "swept_clearance": {"decision": "unknown", "unknown_cause": "robot_self_occlusion", "scene_cursor": {"scene_id": "sira_scene", "epoch": 6, "revision": 3}}}',
        },
        {
            "step": 22, "action": "preview_motion", "arguments": {"arm": "arm", "waypoints_xyz_m": [[0.385, 0.141, 0.015]]},
            "state": "done", "read_only": True,
            "result_preview": '{"ok": true, "status": "done", "swept_clearance": {"decision": "clear", "scene_cursor": {"scene_id": "sira_scene", "epoch": 6, "revision": 5}}}',
        },
        {
            "step": 81, "action": "move_arms", "arguments": {"waypoints_by_arm": {"arm": [[0.3849, 0.1405, 0.0144]]}, "command_id": "m81"},
            "state": "done", "read_only": False, "telemetry": {"rem": 65, "phys_steps": 12},
            "result_preview": '{"ok": true, "status": "done", "violated_limit": null, "physical_steps": 12, "command_id": "m81", "requires_reconciliation": false, "remaining_steps": 65, "journal_id": "s1-all1_plate-it2-s0-move_arms-81-1796744586958034929", "telemetry": {"jaw_symmetry_period_rad": 3.1416, "commanded_yaw_rad": -1.5784, "resolved_yaw_rad": 1.5632}, "eef_poses_by_arm": {"arm": {"yaw_rad": 1.5631, "xyz_m": [0.3851, 0.1406, 0.0156]}}, "gripper_widths_by_arm": {"arm": 0.075}}',
        },
        {
            "step": 82, "action": "get_robot_state", "arguments": {}, "state": "done", "read_only": True, "telemetry": {"rem": 65, "step_id": 35},
            "result_preview": '{"instruction": "put the carrot on the plate.", "step_id": 35, "remaining_steps": 65, "base_pose_xyyaw": null, "torso_z_m": null, "head_pan_tilt_rad": null, "eef_poses_by_arm": {"arm": {"yaw_rad": 1.5631, "xyz_m": [0.3851, 0.1406, 0.0156]}}, "gripper_widths_by_arm": {"arm": 0.075}}',
        },
    ]
    nested_pol_src = (
        "def run_policy(mcp, params):\n"
        "    def require(cond, msg):\n"
        "        if not cond:\n"
        "            raise RuntimeError(msg)\n"
        "    try:\n"
        "        def execute_verified(path):\n"
        "            mcp.move_arms(waypoints_by_arm={'arm': path}, command_id='m81')\n"
        "            st = mcp.get_robot_state()\n"
        "            require(st['step_id'] < 0, 'Arm orientation did not reach the certified endpoint.')\n"
        "        execute_verified([[0.385, 0.141, 0.015]])\n"
        "    except RuntimeError as exc:\n"
        "        return {'status': 'paused_for_operator', 'summary': str(exc)}\n"
        "    return {'status': 'completed'}\n"
    )
    ret_val = {"status": "paused_for_operator", "summary": "Arm orientation did not reach the certified endpoint."}
    sub_info = analyze_policy_subroutines(nested_pol_src, ("premature_exit_with_budget",), return_value=ret_val)
    assert "run_policy.execute_verified" in (sub_info.get("suspect_subroutines") or [])
    assert sub_info["subroutines"][0]["name"] == "run_policy.execute_verified"

    cd = build_causal_episode_digest(trace_v7_like, return_value=ret_val, verify_result={"passed": False})
    assert all(a["action"] != "es_query_affordances" for a in cd["anomalous_and_negative_calls"])
    ev_v7 = ExecutionEvidence(
        evidence_id="ev-v7-it2", task_id="all1_plate", seed=0, split_kind="seen_dev", skill_sha256="c" * 64,
        task_passed=False, physical_steps=35, total_calls=82, non_readonly_calls=5, return_value=ret_val,
        verifier_result={"passed": False}, attribution={"layer": "policy", "code": "premature_exit_with_budget", "auto_repair_eligible": True},
        mcp_trace=tuple(trace_v7_like), causal_digest=cd,
    )
    hl = build_failure_hypothesis_ledger(ev_v7, pol_tools)
    assert hl["first_failed_stage"] == "post_action_verification"
    assert hl["missing_observations"] == []
    assert all("visibility" not in h["hypothesis_id"] for h in hl["hypotheses"])

    ws_u76 = tmp_path / "ws_u76"
    world = EmbodiedWorld(driver=drv, include_harness_tools=True)
    kb = ExecutableKnowledge(ws_u76)
    rt = GovernedRuntime(world, journal_path=ws_u76 / "wal.sqlite", recordings_dir=ws_u76 / "rec", knowledge=kb)
    eng = EvolutionEngine(objective=Objective(), world=world, knowledge=kb, runtime=rt, workspace_dir=ws_u76)
    for cap in (7600, 3200):
        class _CapSLOs(OperationalSLOs):
            max_diagnostics_chars: int = cap

        eng_c = EvolutionEngine(objective=Objective(slos=_CapSLOs()), world=world, knowledge=kb, runtime=rt, workspace_dir=ws_u76)
        prompt = eng_c._build_policy_prompt(
            contract=world.discover_contract(force=True), task_instruction="put the carrot on the plate.",
            obs={}, findings=[], empirical_traces=[], baseline_source=nested_pol_src, baseline_evidence=ev_v7,
            regression_notes=[], hypothesis_ledger=hl,
        )
        diag_raw = prompt.split("FAILURE DIAGNOSTICS:\n")[1].split("\n\n")[0]
        assert len(diag_raw) <= cap
        assert "<dict " not in diag_raw and "<list " not in diag_raw
        diag_d = json.loads(diag_raw)
        assert "__more_keys__" not in diag_d
        ms_81 = next(t["measured_state"] for t in diag_d["causal_digest"]["tail_calls"] if t["step"] == 81)
        assert ms_81["telemetry"]["commanded_yaw_rad"] == -1.5784
        assert ms_81["telemetry"]["resolved_yaw_rad"] == 1.5632
        assert ms_81["eef_poses_by_arm"]["arm"]["yaw_rad"] == 1.5631
        assert ms_81["eef_poses_by_arm"]["arm"]["xyz_m"] == [0.3851, 0.1406, 0.0156]

    # Also replay actual LADDER v7 artifacts verbatim when workspace recording is present locally
    v7_rec = Path("workspaces/ladder-simpler-sixprim-v7/recordings/sira-evidence-s1-all1_plate-it2-s0-1796744585006287527.json")
    v7_log = Path("workspaces/ladder-simpler-sixprim-v7/traces/llm_calls.jsonl")
    if v7_rec.is_file() and v7_log.is_file():
        v7_rows = [json.loads(ln) for ln in v7_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        # v7 it0 previously failed preflight on undeclared `freshness_status`; the unified envelope eliminates that error,
        # while flow-sensitive reassignment tracking still catches its real L41 `requires_reconciliation` read on `query_command_status`
        # (fixed in v7 it1 `v7_rows[3]`, which passes cleanly).
        v7_it0_chk = check_mcp_policy_ast(v7_rows[2]["extracted_source"], allowed_tools=allowed, tools=pol_tools)
        assert not any("freshness_status" in v or "scene_cursor" in v for v in v7_it0_chk["violations"]), v7_it0_chk["violations"]
        assert check_mcp_policy_ast(v7_rows[3]["extracted_source"], allowed_tools=allowed, tools=pol_tools)["compliant"] is True
        assert check_mcp_policy_ast(v7_rows[5]["extracted_source"], allowed_tools=allowed, tools=pol_tools)["compliant"] is True
        raw_it2 = json.loads(v7_rec.read_text(encoding="utf-8"))
        ev_live = ExecutionEvidence(**{k: raw_it2[k] for k in ExecutionEvidence.__dataclass_fields__ if k in raw_it2})
        p_live = eng._build_policy_prompt(
            contract=world.discover_contract(force=True), task_instruction="put the carrot on the plate.",
            obs={}, findings=[], empirical_traces=[], baseline_source=v7_rows[4]["extracted_source"],
            baseline_evidence=ev_live, regression_notes=[], hypothesis_ledger=build_failure_hypothesis_ledger(ev_live, pol_tools),
        )
        d_live, _ = json.JSONDecoder().raw_decode(p_live.split("FAILURE DIAGNOSTICS:\n")[1])
        ms_live = next(t["measured_state"] for t in d_live["causal_digest"]["tail_calls"] if t["step"] == 81)
        assert ms_live["telemetry"]["commanded_yaw_rad"] == -1.5784 and ms_live["telemetry"]["resolved_yaw_rad"] == 1.5632
        assert ms_live["eef_poses_by_arm"]["arm"]["yaw_rad"] == 1.5631 and ms_live["eef_poses_by_arm"]["arm"]["xyz_m"] == [0.3851, 0.1406, 0.0156]
        assert "run_policy.execute_verified" in (d_live["subroutine_analysis"].get("suspect_subroutines") or [])
















def test_paused_target_ambiguity_requires_matching_live_receipt():
    from sira.attribution import _paused_target_ambiguity
    from sira.self_audit import project_spatial_entity_evidence

    cursor = {"scene_id": "dev", "epoch": 1, "revision": 4}
    outcome = {"cursor_source": "step_receipt", "cursor": cursor}
    ambiguous = {"entity_id": "a", "label_ambiguity": True}
    summary = {"action": "es_get_scene_summary", "outcome": outcome, "spatial_entities":
               project_spatial_entity_evidence("es_get_scene_summary", {}, {"entity_states_3d": {"a": ambiguous}})}
    query = {"action": "es_query_affordances", "arguments": {"entity_id": "a"}, "outcome": outcome}
    pause = {"status": "paused_for_operator"}
    assert _paused_target_ambiguity([summary, query], pause)
    batch = {**summary, "arguments": {"concepts": ["b", "a"]}}
    assert not _paused_target_ambiguity([batch], pause)
    anchored = {**pause, "blocked_entity_id": "a", "scene_cursor": cursor}
    assert _paused_target_ambiguity([batch], anchored)
    assert not _paused_target_ambiguity([batch], {**anchored, "blocked_entity_id": "b"})
    assert not _paused_target_ambiguity([batch], {**anchored, "blocked_entity_id": "unrequested"})
    assert not _paused_target_ambiguity([batch], {**anchored, "scene_cursor": {**cursor, "revision": 3}})
    for other_is_ambiguous in (False, True):
        batch["spatial_entities"] = {"a": {"label_ambiguity": True}, "b": {"label_ambiguity": other_is_ambiguous}}
        assert bool(_paused_target_ambiguity([batch], pause)) == other_is_ambiguous
    assert not _paused_target_ambiguity([{**summary, "arguments": {"concepts": ["b"]}}], pause)
    assert not _paused_target_ambiguity([summary], pause)
    assert not _paused_target_ambiguity([summary, query], {"status": "completed"})
    assert not _paused_target_ambiguity([summary, {**query, "arguments": {"entity_id": "b"}}], pause)
    assert not _paused_target_ambiguity([summary, {**query, "outcome": {**outcome, "cursor": {**cursor, "epoch": 2}}}], pause)
    assert not _paused_target_ambiguity([summary, {**query, "outcome": {**outcome, "cursor_source": "inherited"}}], pause)
    resolved = {**summary, "spatial_entities": {"a": {"label_ambiguity": False}}}
    assert not _paused_target_ambiguity([summary, resolved, query], pause)

    from types import SimpleNamespace
    from sira.attribution import classify_mcp_execution
    proxy = SimpleNamespace(trace=[summary, query], non_idempotent_counts={}, unknown_events_observed=0,
                            limit_refusals=[], total_physical_steps=0, actuation_call_count=0,
                            perception_blocks=[{"code": "decision_blocked", "detail": "all_grasp_proposals_blocked_by_neighbors"}])
    attribution = classify_mcp_execution(ast_check={"compliant": True}, proxy=proxy, verify_result={"passed": False},
                                         runtime_error=None, policy_return=pause)
    assert attribution["code"] == "target_label_ambiguity"
    assert not attribution["auto_repair_eligible"]


def test_sira_7mw_terminal_motion_probe_checks_receipt_windows_and_read_only_dispatch(tmp_path: Path) -> None:
    from sira.probing import build_failure_hypothesis_ledger, classify_probe_finding_provenance, evaluate_discriminative_probe_outcome

    tool = "es_query_scene_delta"
    before = {"scene_id": "fixture", "epoch": 2, "revision": 3}
    after = {**before, "revision": 4}
    binding = {"evidence_id": "fail1", "skill_sha256": "candidate", "episode_generation": 2, "task_id": "a", "seed": 0}
    selector = {"entity_id": "sample", "effector_id": "arm"}
    measured = [
        {"step": 1, "action": "es_query_affordances", "arguments": {"arm": "arm", "entity_id": "sample"},
         "outcome": {"cursor": before, "cursor_source": "step_receipt", "decision": "ready"}},
        {"step": 2, "action": "set_gripper", "arguments": {"arm": "arm", "preset": "wrap"},
         "state": "done", "read_only": False},
        {"step": 3, "action": "preview_motion", "arguments": {"arm": "arm", "held_entity_id": "sample"},
         "outcome": {"cursor": before, "cursor_source": "step_receipt", "decision": "clear"}},
        {"step": 4, "action": "move_arms", "arguments": {"waypoints_by_arm": {"arm": [[0, 0, 0.1]]}},
         "state": "done", "read_only": False},
    ]
    ledger = build_failure_hypothesis_ledger(
        {"evidence_id": "fail1", "skill_sha256": "candidate", "task_id": "a", "seed": 0, "physical_steps": 1,
         "task_passed": False, "mcp_trace": measured}, [{"name": tool, "annotations": {"readOnlyHint": True}}],
        terminal_cursor=after,
    )
    from sira.probing import _observed_motion_windows
    approach = [step for step in measured if step["action"] != "set_gripper"]
    assert _observed_motion_windows(approach, terminal_cursor=after) == []
    ledger["terminal_binding"] = binding
    args = {"before_cursor": before, "after_cursor": after, "observed_comotion": selector}
    metrics = {"observed_comotion": "yes", "observation_ids": ["capture-a", "capture-b"]}
    check = {"status": "yes", "cursor": after, **selector, "metrics": metrics}
    payload = {"status": "ok", "before_cursor": before, "after_cursor": after, "cursor": after,
               "entity_deltas": {"sample": {"delta_class": "moved"}}, "observed_comotion": check}

    def outcome(request, receipt, scope):
        event = {"step": 1, "action": tool, "state": "done", "arguments": request, "probe_payload": receipt}
        finding = {"mcp_trace": [event], "terminal_binding": scope}
        prov = classify_probe_finding_provenance(probe_source="", finding=finding, mcp_trace=[event], task_id="a", seed=0)
        return evaluate_discriminative_probe_outcome(ledger, finding, prov)

    assert outcome(args, payload, binding)["resolution_status"] == "resolved_h2"
    no = {**check, "status": "no", "metrics": {**metrics, "observed_comotion": "no"}}
    assert outcome(args, {**payload, "observed_comotion": no}, binding)["resolution_status"] == "resolved_h1"
    for request, receipt, scope in [
        (args, {**payload, "observed_comotion": {}}, binding),
        (args, {**payload, "observed_comotion": {**check, "status": "unknown"}}, binding),
        (args, {**payload, "after_cursor": before}, binding),
        ({**args, "before_cursor": after}, payload, binding),
        (args, {**payload, "observed_comotion": {**check, "entity_id": "other"}}, binding),
        (args, payload, {**binding, "episode_generation": 3}),
        (args, payload, {**binding, "evidence_id": "previous-failure"}),
    ]:
        assert outcome(request, receipt, scope)["resolution_status"] == "remains_unresolved"

    world = EmbodiedWorld(driver=_MiniArmDriver(), include_harness_tools=True)
    rt = GovernedRuntime(world, journal_path=tmp_path / "probe.sqlite")
    source = "def run_probe(mcp):\n    return mcp.hold(steps=1, command_id='unexpected')"
    forbidden = rt.execute_probe(source, task_id="a", read_only=True)
    assert not forbidden["ast_compliant"] and forbidden["mcp_trace"] == []


def test_sira_u58_helper_exception_must_cause_actual_pause(tmp_path: Path) -> None:
    import sys
    from sira.attribution import classify_mcp_execution
    from sira.sandbox import GovernedMcpProxy, execute_sandboxed_python

    world = EmbodiedWorld(driver=_MiniArmDriver(), include_harness_tools=False)
    cursor = {"scene_id": "fixture", "epoch": 1, "revision": 2}
    # The same prior host evidence and policy exit text occur in every control.
    scene = {"action": "es_get_scene_summary", "arguments": {"concepts": ["object"]},
             "spatial_entities": {"object": {"label_ambiguity": True}},
             "outcome": {"cursor_source": "step_receipt", "cursor": cursor}}
    header = """def run_policy(mcp, params):
    pause = {"status": "paused_for_operator", "summary": "unchanged"}
    try:
        robo.se3.vec3_dist_xy(1.0, [0.1, 0.2, 0.3])
    except ValueError:
"""
    for body, expected in [
        ("        return pause", "caught_helper_exception"),
        ("        pass\n    return pause", "target_label_ambiguity"),
        ("        mcp.get_robot_state()\n        return pause", "target_label_ambiguity"),
        ("        pass\n    try:\n        raise ValueError('other fault')\n    except ValueError:\n        return pause",
         "target_label_ambiguity"),
    ]:
        proxy = GovernedMcpProxy(world.mcp_client, world.policy_tools(), journal_path=tmp_path/"wal.sqlite", run_tag="diag")
        proxy.trace.append(scene)
        before = sys.gettrace()
        value, error = execute_sandboxed_python(header+body, proxy, entry_fn="run_policy", params={})
        assert error is None and sys.gettrace() is before
        attributed = classify_mcp_execution(ast_check={"compliant": True}, proxy=proxy,
                                            verify_result={"passed": False}, runtime_error=None, policy_return=value)
        assert attributed["code"] == expected
        if expected == "caught_helper_exception":
            assert attributed["layer"] == "policy" and attributed["auto_repair_eligible"]
            assert attributed["helper_fault"]["helper"] == "robo.se3.vec3_dist_xy"
            assert attributed["helper_fault"]["exception_type"] == "ValueError"
        passed = classify_mcp_execution(ast_check={"compliant": True}, proxy=proxy,
                                        verify_result={"passed": True}, runtime_error=None, policy_return=value)
        assert passed["code"] == "passed"


def test_scored_dispatch_gate_rejects_duplicate_or_bypassed_execution():
    import ast

    root = Path(__file__).resolve().parents[1]
    runner = (root / "tools/run_cap_workspace.py").read_text()
    engine = (root / "src/sira/agent_engine.py").read_text()

    def check(runner_source, engine_source):
        fn = next(n for n in ast.parse(runner_source).body if getattr(n, "name", "") == "run_stage2_eval")
        errors = []
        check_arch._check_scored_dispatch(fn, ast.parse(engine_source), errors)
        return errors

    assert not check(runner, engine)
    dispatch = "ev = SiraAgentEngine.execute_compiled_policy("
    assert check(runner.replace(dispatch, "ev = runtime.execute_episode("), engine)
    assert check(runner.replace(dispatch, "SiraAgentEngine.execute_compiled_policy()\n        " + dispatch), engine)
    assert check(runner, engine.replace("return episode_runtime.execute_episode(", "return other.execute_episode("))
    assert check(runner, engine.replace("return episode_runtime.execute_episode(", "episode_runtime.execute_episode()\n            return episode_runtime.execute_episode("))


def test_owner_observation_opportunity_requires_bound_untried_view():
    from copy import deepcopy
    from types import SimpleNamespace
    from sira.attribution import _untried_observation
    from sira.self_audit import extract_step_outcome_projection

    stamp = {"scene_id": "fixture", "epoch": 3, "revision": 8}
    owner = {"cursor": stamp, "freshness_status": "fresh", "source": "evidencescene_test"}
    def step(tool, args, payload):
        row = {"action": tool, "arguments": args}
        row["outcome"] = extract_step_outcome_projection(row, raw_payload=payload)
        return row

    pose = {"frame_from_camera_4x4": np.eye(4).tolist(), "observation_id": "rgbd-5", "frame_id": "world",
            "sensor_clock_id": "obs", "observation_ns": 10, "camera_id": "wrist", "parent_effector_id": "arm"}
    state = step("get_robot_state", {}, {"camera_poses": [pose], "embodiment":
                 {"frame_id": "world", "cameras": ["wrist"], "arms": ["arm"]}})
    baseline = step("es_get_scene_summary", {"concepts": ["body"]}, owner)
    baseline["spatial_entities"] = {"body": {"label_ambiguity": False, "visibility": "verified"}}
    hint = {"target_entity_id": "body", "recommended_camera_id": "wrist", "recommended_viewpoint_xyz_m": [0.2, 0.4, 0.6]}
    request = step("es_query_affordances", {"entity_id": "body"}, {**owner, "decision": "unknown", "entity_id": "body", "reobservation_hint": hint})
    terminal = step("es_get_scene_summary", {"concepts": ["part"]}, {**owner, "cursor": {**stamp, "revision": 9}})
    terminal["spatial_entities"] = {"part": {"label_ambiguity": True, "physical_continuity_peers": ["body"]},
                                    "body": {"physical_continuity_peers": ["part"]}}
    proxy = SimpleNamespace(trace=[state, baseline, request, terminal], _tools_by_name={"move_arms": {}, "preview_motion": {}})
    assert _untried_observation(proxy)["parent_effector_id"] == "arm"
    for index, patch in [(0, {"mobile_camera_parents": {}}), (1, {"source": "other"}),
                         (2, {"cursor_source": "episode_active_cursor"}), (2, {"entity_id": "other"}),
                         (2, {"freshness_status": "stale"}), (3, {"source": "other"}),
                         (3, {"cursor": {**stamp, "epoch": 4, "revision": 9}}),
                         (3, {"cursor": {**stamp, "revision": 10}})]:
        control = deepcopy(proxy)
        control.trace[index]["outcome"].update(patch)
        assert _untried_observation(control) is None
    for tool in ("move_arms", "preview_motion", "es_observe_roi"):
        control = deepcopy(proxy)
        control.trace.insert(-1, {"action": tool})
        assert _untried_observation(control) is None
    control = deepcopy(proxy)
    control.trace[-1]["spatial_entities"]["body"]["physical_continuity_peers"] = []
    assert _untried_observation(control) is None
    del proxy._tools_by_name["preview_motion"]
    assert _untried_observation(proxy) is None


def test_sira_37h_nested_scope_applied_in_evolve_and_recomputed_at_freeze(tmp_path):
    from sira.knowledge_base import validate_llm_synthesis_lineage
    from sira.probing import splice_repaired_subroutines

    ws = tmp_path / "scope"
    world = EmbodiedWorld(driver=_MiniArmDriver(), include_harness_tools=True)
    knowledge = ExecutableKnowledge(ws)
    parent = """def run_policy(mcp, params):
    def evidence(value):
        return 'decision' not in value or value['decision'] == 'clear'
    def identify():
        return {'status': 'paused_for_operator', 'summary': 'cannot resolve current measurement'}
    mcp.get_robot_state()
    return identify()
"""
    target = """def identify():
    mcp.move_arms(waypoints_by_arm={'arm': [[0.35, 0.0, 0.20]]}, command_id='fixture')
    return {'status': 'completed'}
"""
    broader = parent.replace("return 'decision' not in value or value['decision'] == 'clear'", "return value['decision'] == 'clear'")
    start = broader.index("    def identify():")
    end = broader.index("    mcp.get_robot_state()", start)
    import textwrap
    broader = broader[:start] + textwrap.indent(target, "    ") + broader[end:]
    prompts = []
    def llm(prompt):
        prompts.append(prompt)
        return {"source": parent if len(prompts) == 1 else broader, "model": "fixture"}

    engine = EvolutionEngine(objective=Objective(slos=OperationalSLOs(max_explore_rounds=0, max_evolution_iters=2),
                             envelope=VariationEnvelope(dev_task_id="reach", dev_seed=0, verify_seeds=(0,), split_kind="seen_dev")),
                             world=world, knowledge=knowledge, runtime=GovernedRuntime(world, journal_path=ws/"wal.sqlite", knowledge=knowledge),
                             workspace_dir=ws, llm_fn=llm)
    out = engine.evolve()
    assert out.converged and len(prompts) == 2
    assert "SCOPED REPAIR: Return only the definition of run_policy.identify" in prompts[1]
    rows = [json.loads(line) for line in engine.traces.llm_log_path.read_text().splitlines()]
    assert rows[-1]["splice_target_path"] == "run_policy.identify"
    merged, ok = splice_repaired_subroutines(parent, target, target_path="run_policy.identify")
    assert ok and "not in value" in merged
    assert validate_llm_synthesis_lineage(engine.traces.llm_log_path, merged)["lineage_mode"] == "subroutine_repair"
    with pytest.raises(ValueError, match="no LLM synthesis lineage"):
        validate_llm_synthesis_lineage(engine.traces.llm_log_path, broader)
    rows[-1]["splice_target_path"] = "run_policy.evidence"
    engine.traces.llm_log_path.write_text("\n".join(json.dumps(row) for row in rows))
    with pytest.raises(ValueError, match="no LLM synthesis lineage"):
        validate_llm_synthesis_lineage(engine.traces.llm_log_path, merged)
    for patch in (target.replace("identify()", "identify(required)"), "def other():\n    return True",
                  broader.replace("    def identify():", "    sibling = 1\n    def identify():\n        mcp.get_robot_state() if sibling else None")):
        assert not splice_repaired_subroutines(parent, patch, target_path="run_policy.identify")[1]
    duplicate = parent.replace("    mcp.get_robot_state()", "    def identify(): return False\n    mcp.get_robot_state()")
    assert not splice_repaired_subroutines(duplicate, target, target_path="run_policy.identify")[1]
    # A change to the public helper signature must consume a separate bounded
    # broader iteration. Its rejected draft can never supply freeze provenance.
    fallback_ws = tmp_path / "fallback"
    fallback_knowledge = ExecutableKnowledge(fallback_ws)
    invalid = parent.replace("def identify():", "def identify(required):")
    replies = iter([parent, invalid, broader])
    fallback_prompts = []
    def wider(prompt):
        fallback_prompts.append(prompt)
        return {"source": next(replies), "model": "fixture"}
    fallback = EvolutionEngine(
        objective=Objective(slos=OperationalSLOs(max_explore_rounds=0, max_evolution_iters=3),
                            envelope=VariationEnvelope(dev_task_id="reach", dev_seed=0, verify_seeds=(0,), split_kind="seen_dev")),
        world=world, knowledge=fallback_knowledge, runtime=GovernedRuntime(world, journal_path=fallback_ws/"wal.sqlite", knowledge=fallback_knowledge),
        workspace_dir=fallback_ws, llm_fn=wider)
    assert fallback.evolve().converged
    assert len(fallback_prompts) == 3 and "previous edit required changes outside" in fallback_prompts[-1]
    records = [json.loads(l) for l in fallback.traces.llm_log_path.read_text().splitlines()]
    assert records[1]["scope_rejected"] and "spliced_source_sha256" not in records[1]
    with pytest.raises(ValueError, match="no LLM synthesis lineage"):
        validate_llm_synthesis_lineage(fallback.traces.llm_log_path, invalid)


def test_sira_b5e_tuple_receipt_unpacking_requires_proven_per_slot_schema():
    from sira.sandbox import check_mcp_policy_ast

    tools = [{"name": name, "outputSchema": {"type": "object", "additionalProperties": False,
              "properties": {key: {"type": "string"} for key in fields}}}
             for name, fields in [("summary", ["status"]), ("detail", ["status", "hint"])]]
    def gate(source):
        return check_mcp_policy_ast(source, allowed_tools=["detail", "summary"], tools=tools)["violations"]
    src = """def run_policy(mcp, params):
    def read_hint(receipt):
        return receipt.get('hint')
    def detail():
        return mcp.detail()
    def pair():
        if params.get('first'):
            return detail(), params
        return detail(), 3
    value, other = pair()
    read_hint(mcp.summary())
    return read_hint(value)
"""
    assert len(gate(src)) == 1 and "summary" in gate(src)[0]
    assert not gate(src.replace("return receipt.get('hint')", "if 'hint' in receipt:\n            return receipt.get('hint')"))
    for alternative in ("return params, 3", "return detail(), 3, 4", "return None", "return *params, 3"):
        assert not gate(src.replace("return detail(), 3", alternative))
    assert not gate(src.replace("value, other = pair()", "other, value = pair()"))
    mixed = src.replace("return detail(), 3", "return mcp.summary(), 3").replace("    read_hint(mcp.summary())\n", "")
    assert gate(mixed)
    assert not gate(src.replace("return read_hint(value)", "read_hint(params)\n    return read_hint(value)"))


def test_sira_geve_run_receipts_survive_resume_and_remain_discoverable(tmp_path):
    import subprocess
    from sira.evolution_engine import EvolutionEngine
    from tools.run_cap_workspace import _load_or_reconstruct_stage1_exposure

    objective = Objective(slos=OperationalSLOs(max_explore_rounds=1, max_evolution_iters=1),
                          envelope=VariationEnvelope(dev_task_id="reach", dev_seed=0, verify_seeds=(0,), split_kind="seen_dev"))
    traces = AuditTraceStore(tmp_path)
    old = traces.save_recording("explore-prior-r1-1", {"task_id": "prior", "seed": 5})
    old_bytes = old.read_bytes()
    def fixture_llm(prompt):
        if "Write `def run_probe(mcp):`" in prompt:
            return {"source": "def run_probe(mcp):\n    return mcp.get_robot_state()", "model": "fixture"}
        return {"source": "def run_policy(mcp, params):\n    mcp.get_robot_state()\n    return {'status':'paused_for_operator'}", "model": "fixture"}

    def run(resume_ref=None):
        world = EmbodiedWorld(driver=_MiniArmDriver(), include_harness_tools=True)
        kb = ExecutableKnowledge(tmp_path)
        return EvolutionEngine(objective=objective, world=world, knowledge=kb, traces=traces, on_wire=traces.append_mcp_wire,
                               runtime=GovernedRuntime(world, journal_path=tmp_path/"runtime/wal.sqlite", recordings_dir=traces.recordings_dir),
                               llm_fn=fixture_llm).evolve(resume_git_rev=resume_ref)
    run()
    first = next(traces.recordings_dir.glob("explore-reach-*.json"))
    first_bytes = first.read_bytes()
    resumed_source = fixture_llm("")["source"]
    commit = subprocess.check_output(["git", "-C", str(tmp_path / "knowledge"), "log", "--all", "--format=%H", "--grep=policy(reach/it0)", "-1"], text=True).strip()
    run(f"{commit}:policies/reach.py")
    assert first.read_bytes() == first_bytes and old.read_bytes() == old_bytes
    docs = [json.loads(p.read_text()) for p in traces.recordings_dir.glob("explore-reach-*.json")]
    runs = {d["evolve_run_id"] for d in docs}
    assert len(runs) == len(docs) == 2
    assert all(d["seed"] == 0 and d["split_kind"] == "seen_dev" and d["finding"]["mcp_trace"] for d in docs)
    wire = [json.loads(l) for l in traces.mcp_wire_path.read_text().splitlines()]
    assert {r["evolve_run_id"] for r in wire if r["episode_tag"] == "explore-reach-r1-s0"} == runs
    receipts = list(traces.recordings_dir.glob("sira-evidence-s1-*.json"))
    import hashlib
    resumed = [d for p in receipts if (d := json.loads(p.read_text()))["author_origin"] == "llm_resume"]
    assert [d["skill_sha256"] for d in resumed] == [hashlib.sha256(resumed_source.encode()).hexdigest()]
    assert all(any(run_id in p.name for p in receipts) for run_id in runs)
    exposure, _, _ = _load_or_reconstruct_stage1_exposure(tmp_path, persist=False)
    assert {"prior:5", "reach:0"} <= exposure
    with pytest.raises(PermissionError):
        traces.save_recording("explore-blind", {}, evolve_run_id="arbitrary", split_kind="unseen_blind")


def test_sira_geve_parallel_publication_preserves_all_completed_bytes(tmp_path):
    import os
    import subprocess
    import sys
    prefix = "system-diagnosis-" + "x" * 55
    old = AuditTraceStore(tmp_path).save_recording(prefix, {"writer": "old"})
    old_bytes = old.read_bytes()
    writer = """import sys
from pathlib import Path
from sira.knowledge_base import AuditTraceStore
ws, label, who = sys.argv[1:]
store = AuditTraceStore(Path(ws))
for i in range(3):
    store.save_recording(label+who, {'writer': who, 'i': i}, evolve_run_id='shared-run')
"""
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    procs = [subprocess.Popen([sys.executable, "-c", writer, str(tmp_path), prefix, str(i)], env=env) for i in range(4)]
    assert all(p.wait(timeout=30) == 0 for p in procs)
    docs = [json.loads(p.read_text()) for p in old.parent.glob("*--shared-run*.json")]
    assert len(docs) == 12 and {(d["writer"], d["i"]) for d in docs} == {(str(i), j) for i in range(4) for j in range(3)}
    assert all(d["recording_id"] == prefix + d["writer"] for d in docs)
    assert old.read_bytes() == old_bytes and not list(old.parent.glob("*.tmp"))


def test_sira_t9rt_exhausted_probe_budget_stops_only_repeated_bound_clearance(tmp_path, monkeypatch):
    from copy import deepcopy
    from sira.probing import repeated_stationary_clearance
    from sira.evolution_engine import EvolutionEngine

    cursor = {"scene_id": "fixture", "epoch": 1, "revision": 2}
    owner = {"cursor": cursor, "source": "evidencescene_fixture", "freshness_status": "fresh", "cursor_source": "step_receipt"}
    summary = {"action": "es_get_scene_summary", "read_only": True, "step": 1,
               "outcome": {**owner, "tool": "es_get_scene_summary", "decision": "ok"},
               "spatial_entities": {"item": {"visibility": "verified", "center_xyz_m": [.2, 0, .3], "label_ambiguity": False}}}
    preview = {"action": "preview_motion", "read_only": True, "step": 2, "arguments": {"arm": "left"},
               "outcome": {**owner, "tool": "preview_motion", "decision": "unknown", "reason": "robot_self_occlusion",
                           "safe_travel_fraction": 0.0, "safe_travel_distance_m": 0.0, "verdict_field": "swept_clearance"}}
    hold = {"action": "hold", "read_only": False, "arguments": {"steps": 1}, "outcome": {"decision": "done"}}
    base = {"evidence_id": "a", "task_id": "fixture", "split_kind": "seen_dev", "seed": 0, "skill_sha256": "fixture",
            "world_contract": {"evidence_source": "fixture", "mcp_tools_sha256": "contract"}, "score_100": 0,
            "attribution": {"layer": "policy", "code": "swept_clearance_unknown", "auto_repair_eligible": True},
            "return_value": {"status": "paused_for_operator", "blocked_entity_id": "item", "scene_cursor": cursor},
            "mcp_trace": [summary, preview], "task_passed": False}
    history = {}
    assert repeated_stationary_clearance(base, history) is None
    other_arm = {**preview, "arguments": {"arm": "right"}}
    varied = [{**other_arm, "arguments": {"arm": "right", "waypoints_xyz_m": [[i / 100, 0, .3]]}} for i in range(51)]
    new = {**base, "evidence_id": "b", "mcp_trace": [summary, hold, preview, *varied], "physical_steps": 10}
    assert repeated_stationary_clearance(new, history) is None
    again = {**new, "evidence_id": "c", "mcp_trace": [summary, hold, preview, other_arm], "physical_steps": 90}
    assert repeated_stationary_clearance(again, history)["previous_evidence_id"] == "b"
    other_case = {}
    repeated_stationary_clearance(new, other_case, [("independent", 2, False, 0)])
    assert repeated_stationary_clearance(again, other_case, [("independent", 2, True, 100)]) is None
    for change in ("entity", "view", "actual_motion", "positive_prefix", "score", "unverified_target", "other_seed", "new_pose"):
        control = deepcopy(again)
        if change == "entity":
            control["mcp_trace"][0]["spatial_entities"]["other"] = dict(summary["spatial_entities"]["item"])
        elif change == "view":
            control["mcp_trace"].append({"action": "es_observe_roi", "read_only": True, "arguments": {"camera": "wrist"},
                                         "result_preview": '{"valid_depth_fraction":1,"camera_id":"wrist"}',
                                         "outcome": {**owner, "decision": "ok"}})
        elif change == "actual_motion":
            control["mcp_trace"].append({"action": "move_arms", "read_only": False, "outcome": {"decision": "done"}})
        elif change == "positive_prefix":
            control["mcp_trace"][-1]["outcome"]["safe_travel_distance_m"] = .02
        elif change == "score":
            control["score_100"] = 20
        elif change == "other_seed":
            control["seed"] = 2
        elif change == "unverified_target":
            control["return_value"]["blocked_entity_id"] = "unobserved"
        else:
            control["mcp_trace"].append({"action": "get_robot_state", "read_only": True, "outcome": {"camera_pose_fingerprint": "new"}})
        old = {}
        repeated_stationary_clearance(new, old)
        assert repeated_stationary_clearance(control, old) is None

    # Normal engine loop: one target, then one new arm, then equivalent sweep receipts.
    it = iter([base, new, again])
    world = EmbodiedWorld(driver=_MiniArmDriver(), include_harness_tools=True)
    knowledge = ExecutableKnowledge(tmp_path)
    runtime = GovernedRuntime(world, journal_path=tmp_path/"runtime.sqlite", knowledge=knowledge)
    monkeypatch.setattr(runtime, "execute_episode", lambda *a, **kw: ExecutionEvidence(**next(it)))
    objective = Objective(slos=OperationalSLOs(max_explore_rounds=0, max_evolution_iters=5, enable_discriminative_probe=True,
                                               max_discriminative_probes=0),
                          envelope=VariationEnvelope(dev_task_id="fixture", dev_seed=0, verify_seeds=(0,), split_kind="seen_dev"))
    engine = EvolutionEngine(objective=objective, world=world, knowledge=knowledge, runtime=runtime,
                             llm_fn=lambda prompt: {"source": "def run_policy(mcp, params):\n    return {}", "model": "fixture"})
    result = engine.evolve()
    assert result.phase == "stopped_unresolved_uncertainty" and result.iterations_count == 3
    assert result.route.halt_evolution_loop and not result.route.allow_code_evolution
    assert result.iteration_summaries[-1]["unresolved_repetition"]["previous_evidence_id"] == "b"


@pytest.mark.parametrize("resolved", [False, True])
def test_sira_ms3d_stage1_consumes_bound_diagnostic_before_next_generation(tmp_path, monkeypatch, resolved):
    import sira.evolution_engine as evolution
    world = EmbodiedWorld(driver=_MiniArmDriver(), include_harness_tools=True)
    knowledge = ExecutableKnowledge(tmp_path)
    runtime = GovernedRuntime(world,journal_path=tmp_path/"runtime.sqlite",knowledge=knowledge)
    ev = ExecutionEvidence(task_id="fixture",evidence_id="e",skill_sha256="sha",seed=0,split_kind="seen_dev",
                           attribution={"code":"unresolved_previews","layer":"policy","auto_repair_eligible":True})
    monkeypatch.setattr(runtime,"execute_episode",lambda *a,**kw:ev)
    monkeypatch.setattr(evolution,"build_failure_hypothesis_ledger",lambda *a,**kw:{"probe_decision":"eligible_for_discriminative_probe","uncertainty_signature":"fixture"})
    monkeypatch.setattr(evolution,"evaluate_discriminative_probe_outcome",lambda *a,**kw:{
        "probe_executed":True,"resolution_status":"supported" if resolved else "remains_unresolved",
        "unresolved_reason":"no_predicate_matching_observation"})
    objective=Objective(slos=OperationalSLOs(max_explore_rounds=0,max_evolution_iters=2,enable_discriminative_probe=True),
                        envelope=VariationEnvelope(dev_task_id="fixture",dev_seed=0,verify_seeds=(0,),split_kind="seen_dev"))
    def generate(prompt):
        fn="run_probe(mcp)" if "Failure-Triggered Discriminative Probe" in prompt else "run_policy(mcp, params)"
        return {"source":f"def {fn}:\n    return {{}}","model":"fixture"}
    result=evolution.EvolutionEngine(objective=objective,world=world,knowledge=knowledge,runtime=runtime,llm_fn=generate).evolve()
    assert result.iterations_count == (2 if resolved else 1)
    if not resolved:
        assert result.phase == "stopped_unresolved_uncertainty" and not result.route.allow_code_evolution


def test_system_diagnosis_preserves_candidate_and_last_call_separately_from_rpc_failure():
    from sira.execution_evidence import ExecutionEvidence, TriPathRouter
    from dataclasses import replace

    ev = ExecutionEvidence(evidence_id="episode", task_id="fixture", seed=0,
                           split_kind="seen_dev", skill_sha256="a" * 64,
                           last_rpc_error={"tool": "get_robot_state"},
                           mcp_trace=({"step": 2, "action": "hold", "arguments": {}, "outcome": "done"},))
    def diagnosis(evidence):
        return TriPathRouter._build_diagnosis(evidence, iter_index=0, layer="device", code="fault", summary="")
    report = diagnosis(ev)
    assert report.skill_sha256 == ev.skill_sha256
    assert report.failing_tool == "get_robot_state"
    assert report.last_observed_call == ev.mcp_trace[-1]
    assert diagnosis(replace(ev, last_rpc_error=None)).failing_tool is None
    assert diagnosis(None).last_observed_call is None


def test_sira_zhz4_evolve_consumes_equal_rank_successor_on_restart(tmp_path, monkeypatch):
    import hashlib
    import subprocess

    world = EmbodiedWorld(driver=_MiniArmDriver(), include_harness_tools=True)
    knowledge = ExecutableKnowledge(tmp_path)
    runtime = GovernedRuntime(world, journal_path=tmp_path / "wal.sqlite", knowledge=knowledge)
    objective = Objective(slos=OperationalSLOs(max_explore_rounds=0, max_evolution_iters=3),
                          envelope=VariationEnvelope(dev_task_id="reach", dev_seed=0, verify_seeds=(0,), split_kind="seen_dev"))
    original = """def run_policy(mcp, params):
    def identify():
        return 'ambiguous local identity'
    def transit():
        return 'unresolved local traversal'
    return identify()
"""
    fragment = "def identify():\n    return transit()"
    replies = iter([original, fragment])
    calls, episodes = [], []
    def llm(prompt):
        calls.append(prompt)
        return {"source": next(replies), "model": "fixture"}

    def execute(src, **kwargs):
        child = "return transit()" in src
        cursor = {"scene_id": "fixture", "epoch": 1, "revision": 3}
        owner = dict(cursor=cursor, freshness_status="fresh", cursor_source="step_receipt", source="evidencescene_fixture")
        outcome = dict(status="paused_for_operator", summary="unresolved local traversal" if child else "ambiguous local identity",
                       blocked_entity_id="item", scene_cursor=cursor)
        rows = [dict(action="es_get_scene_summary", read_only=True, outcome=dict(owner, decision="ok"),
                     spatial_entities={"item": {"visibility": "verified"}})]
        if child:
            rows.append(dict(action="preview_motion", read_only=True, outcome=dict(owner, tool="preview_motion", decision="unknown")))
        ev = ExecutionEvidence(evidence_id=f"{kwargs['run_tag']}-{len(episodes)}", author_origin=kwargs["author_origin"], split_kind="seen_dev", task_id="reach", seed=0,
                               skill_sha256=hashlib.sha256(src.encode()).hexdigest(), world_contract=world.discover_contract().to_dict(),
                               return_value=outcome, mcp_trace=rows, task_passed=False,
                               attribution={"layer": "policy", "code": "swept_clearance_unknown" if child else "target_label_ambiguity",
                                            "auto_repair_eligible": True})
        episodes.append(ev)
        ev.write_json(tmp_path / "recordings")
        return ev

    monkeypatch.setattr(runtime, "execute_episode", execute)
    def engine():
        return EvolutionEngine(objective=objective, world=world, knowledge=knowledge, runtime=runtime, workspace_dir=tmp_path, llm_fn=llm)
    result = engine().evolve()
    assert result.phase == "stopped_unresolved_uncertainty" and len(calls) == len(episodes) == 2
    prior = result.iteration_summaries[-1]["scoped_repair_successor"]
    assert prior["successor_scope"] == "run_policy.transit" and prior["repeat"]
    assert result.best_policy_source == original.strip() and not result.promoted_skill
    # A fresh engine and fresh baseline execution must consume the existing workspace's receipts.
    commit = subprocess.check_output(["git", "-C", str(tmp_path / "knowledge"), "log", "--all", "--format=%H", "--grep=policy(reach/it0)", "-1"], text=True).strip()
    rerun = engine().evolve(resume_git_rev=f"{commit}:policies/reach.py")
    assert len(calls) == 2 and len(episodes) == 3 and rerun.phase == result.phase
    assert rerun.iteration_summaries[-1]["scoped_repair_successor"]["successor_receipt"] == episodes[1].evidence_id


def test_sira_0pd_repeated_zero_actuation_pause_grounding_and_controls(tmp_path, monkeypatch):
    from copy import deepcopy
    from sira.attribution import _paused_target_ambiguity
    from sira.evolution_engine import EvolutionEngine
    from sira.probing import build_failure_hypothesis_ledger, repeated_zero_actuation_pause
    from sira.self_audit import extract_step_outcome_projection, project_spatial_entity_evidence

    # 1. Surface certified affordance entity geometry + ROI shape_descriptors status/reason
    aff_ev = project_spatial_entity_evidence(
        "es_query_affordances", {"entity_id": "carafe"},
        {"entity_id": "carafe", "entity_geometry": {"centroid_xyz_m": [0.42, 0.11, 0.88], "top_z_m": 0.96},
         "best_candidate": {"grasp_xyz_m": [0.41, 0.12, 0.91]}, "candidates": [{"score": 0.9}, {"score": 0.7}]},
    )
    assert aff_ev["carafe"] == {"center_xyz_m": [0.42, 0.11, 0.88], "top_z_m": 0.96, "grasp_xyz_m": [0.41, 0.12, 0.91], "candidate_count": 2}
    roi_proj = extract_step_outcome_projection(
        {"step": 3, "action": "es_observe_roi"},
        raw_payload={"camera_id": "head", "decision": "ok", "valid_depth_fraction": 0.71, "bbox_px": [10, 20, 80, 90],
                     "image_size_hw": [480, 640], "dominant_color": "purple", "observability": "verified",
                     "shape_descriptors": {"status": "verified", "concavity_defect_count": 5, "approx_vertex_count": 10, "is_recessed_aperture": True}},
    )
    assert roi_proj["observed_roi"]["bbox_px"] == [10.0, 20.0, 80.0, 90.0]
    assert roi_proj["observed_roi"]["dominant_color"] == "purple"
    assert roi_proj["observed_roi"]["shape_status"] == "verified"
    assert roi_proj["observed_roi"]["shape_summary"] == {"concavity_defect_count": 5, "approx_vertex_count": 10, "is_recessed_aperture": True}
    roi_trunc = extract_step_outcome_projection(
        {"step": 4, "action": "es_observe_roi"},
        raw_payload={"camera_id": "head", "decision": "ok", "valid_depth_fraction": 0.71,
                     "shape_descriptors": {"status": "unknown", "reason": "silhouette_truncated_at_image_border"}},
    )
    assert roi_trunc["observed_roi"]["shape_status"] == "unknown"
    assert roi_trunc["observed_roi"]["shape_reason"] == "silhouette_truncated_at_image_border"

    # 2. _paused_target_ambiguity looks past trailing same-cursor untargeted es_observe_roi (with strict controls)
    cur = {"scene_id": "sira_scene", "epoch": 6, "revision": 4}
    owner = {"cursor": cur, "source": "evidencescene_0.13.0", "freshness_status": "fresh", "cursor_source": "step_receipt"}
    sum_amb = {"action": "es_get_scene_summary", "read_only": True, "arguments": {"concepts": ["star_block"]},
               "outcome": {**owner, "decision": "ok"}, "spatial_entities": {"star_block": {"visibility": "verified", "label_ambiguity": True}}}
    roi_head = {"action": "es_observe_roi", "read_only": True, "arguments": {"camera": "head", "cursor": cur},
                "outcome": {**owner, "decision": "ok", "observed_roi": {"camera_id": "head", "shape_status": "unknown"}}}
    pause = {"status": "paused_for_operator", "scene_cursor": cur}
    assert _paused_target_ambiguity([sum_amb, roi_head], pause)
    assert not _paused_target_ambiguity([sum_amb, {**roi_head, "outcome": {**owner, "cursor": {**cur, "revision": 5}}}], pause)
    assert not _paused_target_ambiguity([sum_amb, {**roi_head, "outcome": {**owner, "cursor_source": "inherited"}}], pause)
    assert not _paused_target_ambiguity([sum_amb, {**roi_head, "arguments": {"camera": "head", "entity_id": "other"}}], pause)
    resolved_sum = {**sum_amb, "arguments": {}, "spatial_entities": {"star_block": {"visibility": "verified", "label_ambiguity": False}}}
    assert not _paused_target_ambiguity([sum_amb, resolved_sum, roi_head], pause)

    # 3. Hypothesis ledger + repeated_zero_actuation_pause witness & negative controls
    ro_tools = [{"name": n, "annotations": {"readOnlyHint": True}} for n in ("get_robot_state", "es_get_scene_summary", "es_observe_roi", "es_query_affordances")]
    cam_step = {"action": "get_robot_state", "read_only": True, "outcome": {"camera_pose_fingerprint": "fp1"}}
    sum_clean = {"action": "es_get_scene_summary", "read_only": True, "arguments": {"concepts": ["block"]},
                 "outcome": {**owner, "decision": "ok"}, "spatial_entities": {"block": {"visibility": "verified", "label_ambiguity": False}}}
    sum_res = {"action": "es_get_scene_summary", "read_only": True, "arguments": {"concepts": ["block"]},
               "outcome": {**owner, "decision": "ok"}, "spatial_entities": {"obj_0": {"visibility": "verified", "label_ambiguity": False}}}
    base = {"evidence_id": "it0", "task_id": "finemanip", "seed": 0, "split_kind": "seen_dev", "skill_sha256": "s0",
            "world_contract": {"evidence_source": "simulator", "mcp_tools_sha256": "c1"}, "score_100": 0.0,
            "physical_steps": 0, "non_readonly_calls": 0, "task_passed": False, "ast_compliant": True,
            "attribution": {"layer": "policy", "code": "zero_actuation_self_block", "auto_repair_eligible": True},
            "return_value": pause, "mcp_trace": [cam_step, sum_res]}
    hyp = build_failure_hypothesis_ledger(base, ro_tools)
    assert hyp["probe_decision"] == "eligible_for_discriminative_probe" and len(hyp["hypotheses"]) == 2
    assert build_failure_hypothesis_ledger(base, [{"name": "get_robot_state", "annotations": {"readOnlyHint": True}}])["probe_decision"] == "skip_direct_diagnosis_sufficient"

    it1 = {**base, "evidence_id": "it1", "mcp_trace": [cam_step, sum_clean, roi_head]}
    it2 = {**base, "evidence_id": "it2", "mcp_trace": [cam_step, sum_clean, roi_head]}
    hist: dict[str, Any] = {}
    assert repeated_zero_actuation_pause(base, hist) is None
    assert repeated_zero_actuation_pause(it1, hist) is None
    hit = repeated_zero_actuation_pause(it2, hist)
    assert hit is not None and hit["previous_evidence_id"] == "it1"

    # Negative controls: every materially new observation, actuation, or invalid/non-dev trace MUST NOT halt!
    for kind in ("cropped_roi", "verified_shape", "new_camera", "new_affordance", "actual_motion", "new_cam_pose", "stale_cursor", "inherited_cursor", "non_dev", "other_seed"):
        ctrl = deepcopy(it2)
        if kind == "cropped_roi":
            ctrl["mcp_trace"][-1]["arguments"]["bbox_px"] = [10, 20, 80, 90]
        elif kind == "verified_shape":
            ctrl["mcp_trace"][-1]["outcome"]["observed_roi"]["shape_status"] = "verified"
        elif kind == "new_camera":
            ctrl["mcp_trace"].append({**roi_head, "arguments": {"camera": "hand_left"}, "outcome": {**owner, "decision": "ok", "observed_roi": {"camera_id": "hand_left", "shape_status": "unknown"}}})
        elif kind == "new_affordance":
            ctrl["mcp_trace"].append({"action": "es_query_affordances", "read_only": True, "arguments": {"entity_id": "block", "contact_mode": "antipodal"}, "outcome": {**owner, "decision": "ready", "reason": "certified"}})
        elif kind == "actual_motion":
            ctrl["physical_steps"] = 5
        elif kind == "new_cam_pose":
            ctrl["mcp_trace"][0]["outcome"]["camera_pose_fingerprint"] = "fp_moved"
        elif kind == "stale_cursor":
            ctrl["mcp_trace"][1]["outcome"]["freshness_status"] = "stale"
        elif kind == "inherited_cursor":
            ctrl["mcp_trace"][1]["outcome"]["cursor_source"] = "episode_active_cursor"
        elif kind == "non_dev":
            ctrl["split_kind"] = "unseen_blind"
        else:
            ctrl["seed"] = 1
        h2: dict[str, Any] = {}
        repeated_zero_actuation_pause(base, h2)
        repeated_zero_actuation_pause(it1, h2)
        assert repeated_zero_actuation_pause(ctrl, h2) is None, kind

    # 4. Arch ROI observation-support & measurement-content controls (disjoint crop, distinct target, content change vs jitter repeat)
    def _mk_roi_ev(ev_id, bbox, *, target=None, color=None, shape_sum=None, ent_sha=None):
        a = {"camera": "head", "cursor": cur, **({"bbox_px": bbox} if bbox is not None else {}), **({"entity_id": target} if target else {})}
        o_roi = {"camera_id": "head", "shape_status": "verified", **({"dominant_color": color} if color else {}),
                 **({"shape_summary": shape_sum} if shape_sum else {}), **({"verified_entity_set_sha256": ent_sha} if ent_sha else {})}
        return {**base, "evidence_id": ev_id, "mcp_trace": [{"action": "es_observe_roi", "read_only": True, "arguments": a, "outcome": {**owner, "decision": "ok", "observed_roi": o_roi}}]}

    h_crop: dict[str, Any] = {}
    assert repeated_zero_actuation_pause(_mk_roi_ev("c0", [0, 0, 20, 20]), h_crop) is None
    assert repeated_zero_actuation_pause(_mk_roi_ev("c1", [0, 0, 20, 20]), h_crop) is None
    assert repeated_zero_actuation_pause(_mk_roi_ev("c2", [60, 60, 80, 80]), h_crop) is None  # disjoint crop MUST continue!
    assert repeated_zero_actuation_pause(_mk_roi_ev("c3", [61, 60, 81, 80]), h_crop)["previous_evidence_id"] == "c2"  # 1px jitter repeat stops!

    h_tgt: dict[str, Any] = {}
    assert repeated_zero_actuation_pause(_mk_roi_ev("t0", [0, 0, 20, 20], target="a"), h_tgt) is None
    assert repeated_zero_actuation_pause(_mk_roi_ev("t1", [0, 0, 20, 20], target="a"), h_tgt) is None
    assert repeated_zero_actuation_pause(_mk_roi_ev("t2", [0, 0, 20, 20], target="b"), h_tgt) is None  # distinct target MUST continue!
    assert repeated_zero_actuation_pause(_mk_roi_ev("t3", [0, 0, 20, 20], target="b"), h_tgt)["previous_evidence_id"] == "t2"

    h_meas: dict[str, Any] = {}
    assert repeated_zero_actuation_pause(_mk_roi_ev("m0", [0, 0, 20, 20], color="gray", shape_sum={"concavity_defect_count": 0}, ent_sha="sA"), h_meas) is None
    assert repeated_zero_actuation_pause(_mk_roi_ev("m1", [0, 0, 20, 20], color="gray", shape_sum={"concavity_defect_count": 0}, ent_sha="sA"), h_meas) is None
    assert repeated_zero_actuation_pause(_mk_roi_ev("m2", [0, 0, 20, 20], color="purple", shape_sum={"concavity_defect_count": 5}, ent_sha="sB"), h_meas) is None
    assert repeated_zero_actuation_pause(_mk_roi_ev("m3", [0, 0, 20, 20], color="purple", shape_sum={"concavity_defect_count": 5}, ent_sha="sB"), h_meas)["previous_evidence_id"] == "m2"
    assert repeated_zero_actuation_pause(_mk_roi_ev("bad", [20, 20, 10, 10]), {}) is None

    # 5. Full EvolutionEngine loop halts at it2 (3 iters, not 6) when enable_discriminative_probe=False!
    world = EmbodiedWorld(driver=_MiniArmDriver(), include_harness_tools=True)
    monkeypatch.setattr(world, "policy_tools", lambda: ro_tools)
    knowledge = ExecutableKnowledge(tmp_path)
    runtime = GovernedRuntime(world, journal_path=tmp_path / "wal.sqlite", knowledge=knowledge)
    evs = iter([base, it1, it2, {**it2, "evidence_id": "it3"}])
    monkeypatch.setattr(runtime, "execute_episode", lambda *a, **kw: ExecutionEvidence(**next(evs)))
    objective = Objective(
        slos=OperationalSLOs(max_explore_rounds=0, max_evolution_iters=6, enable_discriminative_probe=False),
        envelope=VariationEnvelope(dev_task_id="finemanip", dev_seed=0, verify_seeds=(0,), split_kind="seen_dev"),
    )
    res = EvolutionEngine(objective=objective, world=world, knowledge=knowledge, runtime=runtime,
                          llm_fn=lambda p: {"source": "def run_policy(mcp, params):\n    return {'status': 'paused_for_operator'}", "model": "fixture"}).evolve()
    assert res.phase == "stopped_unresolved_uncertainty" and res.iterations_count == 3
    assert res.route.halt_evolution_loop and not res.route.allow_code_evolution
    assert res.iteration_summaries[-1]["unresolved_repetition"]["previous_evidence_id"] == "it1"


def test_sira_ojxs_reverted_attempt_dedup_ledger_budget_and_compact_repair_schemas(tmp_path: Path) -> None:
    """`sira-ojxs`: Reverted regression attempts cluster by signature (count + latest witness) under <=3,500 char ledger+reverts budget, FIXED invariants survive truncation, and repair prompts use compact tool schemas while preserving full schemas for tools with schema_key_misses."""
    from sira.embodied_world import EmbodiedWorld
    from sira.evolution_engine import EvolutionEngine
    from sira.execution_evidence import ExecutionEvidence
    from sira.probing import ChallengeLedger
    from sira.governed_runtime import GovernedRuntime
    from sira.knowledge_base import ExecutableKnowledge
    from sira.mcp_protocol import format_mcp_tools_for_prompt
    from sira.objective import Objective, OperationalSLOs, VariationEnvelope
    from sira.self_audit import format_reverted_regression_notes

    # 1. 12 near-identical CH-01 reverts + 2 distinct earlier signatures collapse cleanly under budget
    notes = [
        "iter_1 candidate sha=aaaa11112222 (pour:s0, receipt=sira-evidence-s1-pour-it1-s0--evolve-abcdef0123456789abcdef0123456789-1796800001.json) regressed (policy/runtime_exception, score=0.0, phys_steps=10, act_refusals=0, detail=RuntimeError: Exceeded max MCP tool call budget (140)); kept baseline sha=f972bed234ce.",
        "iter_2 candidate sha=bbbb11112222 (pour:s0, receipt=sira-evidence-s1-pour-it2-s0--evolve-abcdef0123456789abcdef0123456789-1796800002.json) regressed (policy/decision_unknown, score=0.0, phys_steps=20, act_refusals=0, detail=approach_corridor_unobserved_requires_reobservation); kept baseline sha=f972bed234ce.",
    ] + [
        f"iter_{i} candidate sha={i:012x} (pour:s0, receipt=sira-evidence-s1-pour-it{i}-s0--evolve-abcdef0123456789abcdef0123456789-17968000{i:02d}.json) regressed (policy/swept_corridor_blocked, score=0.0, phys_steps=180, act_refusals=0, detail=swept_volume_collision_with_measured_surface (blocking_entity_id=res_{i:04d}, certified_prefix_fraction=0.0)); kept baseline sha=f972bed234ce."
        for i in range(3, 15)
    ]
    clustered = format_reverted_regression_notes(notes, max_chars=1400)
    assert len(clustered) <= 1400
    assert "[x12]" in clustered and "iter_14" in clustered and "res_0014" in clustered
    assert "policy/runtime_exception" in clustered and "policy/decision_unknown" in clustered
    assert len(clustered.splitlines()) == 3  # 12 duplicates collapsed into 1 line + 2 distinct signatures preserved

    # 2. ChallengeLedger prioritizes FIXED & REGRESSED invariants ahead of OPEN overflow under max_chars
    cl = ChallengeLedger()
    ev_fix_fail = ExecutionEvidence(evidence_id="e0", skill_sha256="s0", task_id="t0", seed=0, split_kind="seen_dev", task_passed=False, score_100=0.0, attribution={"layer": "policy", "code": "c_fixed", "summary": "fixed_inv"})
    cl.record_batch([ev_fix_fail], iter_index=0)
    ev_fix_pass = ExecutionEvidence(evidence_id="e1", skill_sha256="s1", task_id="t0", seed=0, split_kind="seen_dev", task_passed=True, score_100=100.0, attribution={"layer": "none", "code": "passed"})
    cl.record_batch([ev_fix_pass], iter_index=1)
    for k in range(1, 20):
        cl.record_batch([ExecutionEvidence(evidence_id=f"eo{k}", skill_sha256=f"so{k}", task_id=f"t{k}", seed=0, split_kind="seen_dev", task_passed=False, score_100=0.0, attribution={"layer": "policy", "code": f"open_code_{k}", "summary": "x" * 100})], iter_index=k + 1)
    cmap = cl.render_prompt_map(max_chars=1200)
    assert len(cmap) <= 1200 and "CH-01 [FIXED]" in cmap

    # 3. Repair prompt compacts tool schemas, expands schema_key_miss tool, and caps ledger + reverts <= 3500 chars
    world = EmbodiedWorld(driver=_MiniArmDriver(), include_harness_tools=False)
    kb = ExecutableKnowledge(tmp_path)
    rt = GovernedRuntime(world, journal_path=tmp_path / "wal.sqlite", knowledge=kb)
    eng = EvolutionEngine(objective=Objective(slos=OperationalSLOs(max_explore_rounds=0, max_evolution_iters=1), envelope=VariationEnvelope(dev_task_id="t0", dev_seed=0, verify_seeds=(0,), split_kind="seen_dev")), world=world, knowledge=kb, runtime=rt, workspace_dir=tmp_path)
    contract = world.discover_contract(force=True)
    tools = world.policy_tools()
    full_doc = format_mcp_tools_for_prompt(tools, compact=False)
    compact_doc = format_mcp_tools_for_prompt(tools, compact=True)
    assert len(compact_doc) < len(full_doc) * 0.55

    base_ev = ExecutionEvidence(
        evidence_id="ev-rep", skill_sha256="a" * 64, task_id="t0", seed=0, split_kind="seen_dev", task_passed=False, score_100=0.0,
        attribution={"layer": "policy", "code": "swept_corridor_blocked", "summary": "blocked"},
        schema_key_misses=({"tool": "preview_motion", "missing_key": "bad_key"},),
    )
    init_prompt = eng._build_policy_prompt(contract=contract, task_instruction="move", obs={}, findings=[], empirical_traces=[], baseline_source=None, baseline_evidence=None, regression_notes=[])
    rep_prompt = eng._build_policy_prompt(
        contract=contract, task_instruction="move", obs={}, findings=[], empirical_traces=[],
        baseline_source="def run_policy(mcp, params):\n    return {'status': 'failed'}\n", baseline_evidence=base_ev,
        regression_notes=notes, challenge_map=cmap + "\n" + ("Z" * 3000),
    )
    assert "DYNAMICALLY DISCOVERED MCP TOOLS (`tools/list`):" in init_prompt
    assert "DYNAMICALLY DISCOVERED MCP TOOLS (`tools/list`, compact repair view):" in rep_prompt
    assert "`preview_motion` [read-only]: " in rep_prompt  # tool with schema_key_miss keeps full schema
    assert "`move_arms`(" in rep_prompt  # other tools stay compact
    l_idx = rep_prompt.index("CHALLENGE LEDGER (preserve FIXED invariants; resolve OPEN/REGRESSED):")
    b_idx = rep_prompt.index("BASELINE POLICY TO REPAIR:")
    assert (b_idx - l_idx) <= 3500
    assert "[x12]" in rep_prompt and "CH-01 [FIXED]" in rep_prompt


def test_sira_9qgz_revert_witness_tie_stagnation_and_active_probe_coverage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`sira-9qgz`: Reverted/tied candidates surface parent+child receipt-bound diff & first-divergence witness without clobbering baseline provenance; repeated identical reverts escalate cleanly while progress/blocker shifts reset streak; ActiveProbe guides multi-arm, fallback contact_mode, and precision-feature coverage."""
    from sira.contracts import digest
    from sira.embodied_world import EmbodiedWorld
    from sira.evolution_engine import EvolutionEngine
    from sira.execution_evidence import ExecutionEvidence
    from sira.governed_runtime import GovernedRuntime
    from sira.knowledge_base import ExecutableKnowledge
    from sira.mcp_protocol import McpServer, McpToolSpec
    from sira.objective import Objective, OperationalSLOs, VariationEnvelope
    from sira.probing import build_explore_coverage_guidance, build_reverted_attempt_witness, project_explore_coverage

    # 1. Parent/child witness: same-episode diff + divergence AND cross-episode non-fabrication control
    p_src = "def run_policy(mcp, params):\n    mcp.preview_motion(arm='arm', waypoints_xyz_m=[[0.2, 0.0, 0.2]])\n    return {'status': 'failed'}\n"
    c_src = "def run_policy(mcp, params):\n    mcp.preview_motion(arm='arm', waypoints_xyz_m=[[0.25, 0.0, 0.2]])\n    return {'status': 'failed'}\n"
    p_ev = ExecutionEvidence(
        evidence_id="ev-parent-0", skill_sha256=digest(p_src), task_id="pour", seed=0, split_kind="seen_dev",
        task_passed=False, score_100=10.0, physical_steps=100,
        attribution={"layer": "policy", "code": "swept_corridor_blocked", "summary": "blocked at carafe"},
        mcp_trace=[{"step": 1, "action": "preview_motion", "state": "ok", "arguments": {"arm": "arm", "waypoints_xyz_m": [[0.2, 0.0, 0.2]]}, "outcome": {"decision": "blocked", "reason": "swept_volume_collision"}, "result_preview": "blocked"}],
    )
    c_ev = ExecutionEvidence(
        evidence_id="ev-child-1", skill_sha256=digest(c_src), task_id="pour", seed=0, split_kind="seen_dev",
        task_passed=False, score_100=10.0, physical_steps=100,
        attribution={"layer": "policy", "code": "swept_corridor_blocked", "summary": "blocked at carafe after shift"},
        mcp_trace=[{"step": 1, "action": "preview_motion", "state": "ok", "arguments": {"arm": "arm", "waypoints_xyz_m": [[0.25, 0.0, 0.2]]}, "outcome": {"decision": "blocked", "reason": "swept_volume_collision"}, "result_preview": "blocked"}],
    )
    w_same = json.loads(build_reverted_attempt_witness(p_src, p_ev, c_src, c_ev, iter_index=1, why="tied without verifiable progress"))
    assert w_same["same_episode"] is True and w_same["first_diverged_index"] == 0
    assert w_same["parent"]["receipt_ref"] == "sira-evidence-ev-parent-0.json"
    assert w_same["child"]["receipt_ref"] == "sira-evidence-ev-child-1.json"
    assert w_same["parent"]["sha256"] != w_same["child"]["sha256"]
    assert "0.25" in w_same["code_diff_vs_baseline"] and len(w_same["child_steps"]) == 1

    c_cross = ExecutionEvidence(
        evidence_id="ev-child-s1", skill_sha256=digest(c_src), task_id="pour", seed=1, split_kind="seen_dev",
        task_passed=False, score_100=0.0, physical_steps=10,
        attribution={"layer": "policy", "code": "runtime_exception", "summary": "boom s1"},
        mcp_trace=[{"step": 1, "action": "preview_motion", "state": "error", "arguments": {"arm": "arm"}, "outcome": {"decision": "error", "reason": "boom"}, "result_preview": "err"}],
    )
    w_cross = json.loads(build_reverted_attempt_witness(p_src, p_ev, c_src, c_cross, iter_index=2, why="regressed"))
    assert w_cross["same_episode"] is False and "first_diverged_index" not in w_cross and "parent_steps" not in w_cross
    assert w_cross["child"]["episode"] == "pour:s1" and w_cross["child"]["receipt_ref"] == "sira-evidence-ev-child-s1.json"

    # 2. Full EvolutionEngine loop: surfaces LATEST REVERTED ATTEMPT WITNESS on revert AND halts at stagnation_patience=3 (4 iters, not 8)
    def _run_loop(sub: str, blockers: list[tuple[float, str]], *, enable_dp: bool = False):
        ws = tmp_path / sub
        world = EmbodiedWorld(driver=_MiniArmDriver(), include_harness_tools=True)
        kb = ExecutableKnowledge(ws)
        rt = GovernedRuntime(world, journal_path=ws / "runtime" / "wal.sqlite", knowledge=kb)
        prompts: list[str] = []
        idx = [0]

        def _llm(p: str) -> dict[str, Any]:
            if "def run_probe(mcp):" in p:
                return {"source": "def run_probe(mcp):\n    return {'checked': True}\n", "model": "fixture"}
            k = len(prompts)
            prompts.append(p)
            return {"source": f"def run_policy(mcp, params):\n    # hypothesis_{k}\n    return {{'status': 'failed', 'try': {k}}}\n", "model": "fixture"}

        def _exec(src: str, **kw: Any) -> ExecutionEvidence:
            sc, blk = blockers[idx[0]]
            k = idx[0]; idx[0] += 1
            ev = ExecutionEvidence(
                evidence_id=f"ev-it{k}", author_origin=kw["author_origin"], split_kind="seen_dev",
                task_id="pour", seed=0, skill_sha256=digest(src), world_contract=world.discover_contract().to_dict(),
                physical_steps=100, return_value={"status": "failed"}, task_passed=False, score_100=sc,
                verifier_result={"passed": False, "metrics": {"native_score_100": sc}},
                attribution={"layer": "policy", "code": "swept_corridor_blocked", "summary": f"blocked by {blk}", "auto_repair_eligible": True},
                mcp_trace=[{"step": 1, "action": "preview_motion", "state": "ok", "arguments": {"arm": "arm", "try": k}, "outcome": {"decision": "blocked", "reason": "swept_volume_collision", "blocking_entity_id": blk}, "probe_payload": {"swept_clearance": {"decision": "blocked", "blocking_entity_id": blk, "reason": "swept_volume_collision"}}, "result_preview": blk}],
            )
            ev.write_json(ws / "recordings")
            return ev

        monkeypatch.setattr(rt, "execute_episode", _exec)
        if enable_dp:
            import sira.evolution_engine as _ev_mod
            base_tools = list(world.policy_tools()) + [{"name": "es_verify_relocation", "annotations": {"readOnlyHint": True}, "inputSchema": {"type": "object", "properties": {}}}]
            monkeypatch.setattr(world, "policy_tools", lambda: base_tools)
            monkeypatch.setattr(_ev_mod, "evaluate_discriminative_probe_outcome", lambda *a, **kw: {"probe_executed": True, "resolution_status": "resolved_h1"})
        obj = Objective(
            slos=OperationalSLOs(max_explore_rounds=0, max_evolution_iters=len(blockers), stagnation_patience=3, enable_discriminative_probe=enable_dp, max_discriminative_probes=1),
            envelope=VariationEnvelope(dev_task_id="pour", dev_seed=0, verify_seeds=(0,), split_kind="seen_dev"),
        )
        return EvolutionEngine(objective=obj, world=world, knowledge=kb, runtime=rt, workspace_dir=ws, llm_fn=_llm).evolve(), prompts

    out_stag, p_stag = _run_loop("stag", [(10.0, "target_a")] * 8)
    assert out_stag.phase == "stopped_unresolved_uncertainty" and out_stag.iterations_count == 4
    assert out_stag.route.halt_evolution_loop and not out_stag.route.allow_code_evolution
    assert out_stag.iteration_summaries[-1]["stagnation_escalation"]["consecutive_reverts"] == 3
    assert out_stag.iteration_summaries[-1]["stagnation_escalation"]["evidence_ids"] == ["ev-it1", "ev-it2", "ev-it3"]
    # Post-exhausted discriminative probe + continuous-score regression jitter still escalates cleanly at patience=3!
    out_dp_stag, _ = _run_loop("dp_stag", [(10.0, "target_a"), (9.8, "target_a"), (9.9, "target_a"), (9.7, "target_a"), (9.6, "target_a")], enable_dp=True)
    assert out_dp_stag.phase == "stopped_unresolved_uncertainty" and out_dp_stag.iterations_count == 4
    assert out_dp_stag.iteration_summaries[-1]["stagnation_escalation"]["consecutive_reverts"] == 3
    # Prompt for iter 2 MUST contain LATEST REVERTED ATTEMPT WITNESS referencing parent ev-it0 AND child ev-it1 + diff,
    # while FAILURE DIAGNOSTICS remains strictly bound to parent ev-it0 (`sira-1ps` provenance invariant).
    assert "LATEST REVERTED ATTEMPT WITNESS" in p_stag[2]
    diag_block = p_stag[2].split("FAILURE DIAGNOSTICS:\n", 1)[1].split("\n\n", 1)[0]
    assert "ev-it0" in diag_block and "ev-it1" not in diag_block
    wit = json.loads(p_stag[2].split("LATEST REVERTED ATTEMPT WITNESS (do NOT confuse with baseline):\n", 1)[1].split("\n\n", 1)[0])
    assert wit["parent"]["evidence_id"] == "ev-it0" and wit["child"]["evidence_id"] == "ev-it1"
    assert "hypothesis_1" in wit["code_diff_vs_baseline"]

    # Negative control: changing blocker or making score progress resets streak (does NOT halt early at iter 3!)
    out_shift, p_shift = _run_loop("shift", [(10.0, "target_a"), (10.0, "target_a"), (10.0, "target_b"), (20.0, "target_c"), (20.0, "target_c")])
    assert out_shift.iterations_count == 5 and out_shift.phase == "attributed"
    assert "LATEST REVERTED ATTEMPT WITNESS" not in p_shift[4]  # iter 3 advanced baseline (20.0 > 10.0), clearing revert witness!

    # 3. End-to-end 2-round ActiveProbe via normal EvolutionEngine.evolve() + narrow receipt-derived coverage controls
    def _run_two_round_explore(sub: str, r1_probe_code: str) -> list[str]:
        ws = tmp_path / sub
        srv = McpServer("dual_arm_probe_srv", embodiment_meta={"execution_authority": "dual_arm_probe_srv", "evidence_source": "fixture"})
        srv.register_tool(McpToolSpec("get_robot_state", "State.", {"type": "object", "properties": {}}, read_only=True, initial_observation=True),
                          lambda _a: {"ok": True, "frame_id": "base", "embodiment": {"arms": ["left_arm", "right_arm"]}})
        srv.register_tool(McpToolSpec("es_get_scene_summary", "Scene.", {"type": "object", "properties": {"refresh": {"type": "boolean"}}}, read_only=True),
                          lambda _a: {"status": "ok", "cursor": {"scene_id": "s1", "epoch": 1, "revision": 1}, "entities": [{"entity_id": "carafe"}, {"entity_id": "cup"}]})
        srv.register_tool(McpToolSpec("es_query_affordances", "Affordance.", {"type": "object", "properties": {"entity_id": {"type": "string"}, "arm": {"type": "string"}, "contact_mode": {"type": "string"}}}, read_only=True),
                          lambda a: {"status": "blocked" if a.get("contact_mode") == "rim_pinch" else "ready", "entity_id": a.get("entity_id")})
        srv.register_tool(McpToolSpec("es_query_precision_feature", "Feature.", {"type": "object", "properties": {"expected_kind": {"type": "string"}}}, read_only=True),
                          lambda _a: {"status": "ok", "feature_xyz_m": [0.5, 0.2, 0.9]})
        srv.register_tool(McpToolSpec("preview_motion", "Preview.", {"type": "object", "properties": {"arm": {"type": "string"}, "waypoints_xyz_m": {"type": "array"}}}, read_only=True),
                          lambda _a: {"ok": True, "status": "done", "swept_clearance": {"decision": "clear"}})
        srv.register_tool(McpToolSpec("move_arms", "Move.", {"type": "object", "properties": {"waypoints_by_arm": {"type": "object"}}}, read_only=False, idempotent=False),
                          lambda _a: {"ok": True, "status": "done"})
        srv.register_tool(McpToolSpec("reset_task", "Reset.", {"type": "object", "properties": {"task_id": {"type": "string"}, "seed": {"type": "integer"}}}, read_only=False, idempotent=True),
                          lambda a: {"ok": True, "task_id": a.get("task_id", "pour"), "seed": int(a.get("seed", 0)), "instruction": "Dual-arm task.", "episode_identity": {"confirmed": True, "task_id": a.get("task_id", "pour"), "seed": int(a.get("seed", 0))}})
        srv.register_tool(McpToolSpec("verify_episode", "Verify.", {"type": "object", "properties": {}}, read_only=True),
                          lambda _a: {"passed": True, "score_100": 100.0})
        w = EmbodiedWorld(server=srv)
        kb = ExecutableKnowledge(ws)
        rt = GovernedRuntime(w, journal_path=ws / "runtime" / "wal.sqlite", knowledge=kb)
        explore_prompts: list[str] = []

        def _llm(p: str) -> dict[str, Any]:
            if "def run_probe(mcp):" in p:
                explore_prompts.append(p)
                return {"source": r1_probe_code if len(explore_prompts) == 1 else "def run_probe(mcp):\n    mcp.get_robot_state()\n    return {}\n", "model": "fixture"}
            return {"source": "def run_policy(mcp, params):\n    mcp.move_arms(waypoints_by_arm={'left_arm': [[0.4, 0.3, 0.9]]})\n    return {'status': 'done'}\n", "model": "fixture"}

        obj = Objective(
            slos=OperationalSLOs(max_explore_rounds=2, max_evolution_iters=1, enable_discriminative_probe=False),
            envelope=VariationEnvelope(dev_task_id="pour", dev_seed=0, verify_seeds=(0,), split_kind="seen_dev"),
        )
        EvolutionEngine(objective=obj, world=w, knowledge=kb, runtime=rt, workspace_dir=ws, llm_fn=_llm).evolve()
        return explore_prompts

    # 3a. Round-1 covers left_arm only + blocks rim_pinch + injects UNTRUSTED fake return dict -> Round-2 uses host receipts ONLY!
    ep_gaps = _run_two_round_explore(
        "exp_gaps",
        "def run_probe(mcp):\n"
        "    mcp.get_robot_state()\n"
        "    mcp.es_get_scene_summary(refresh=True)\n"
        "    mcp.es_query_affordances(entity_id='carafe', arm='left_arm', contact_mode='handle_wrap')\n"
        "    mcp.preview_motion(arm='left_arm', waypoints_xyz_m=[[0.4, 0.3, 0.9]])\n"
        "    mcp.es_query_affordances(entity_id='cup', arm='left_arm', contact_mode='rim_pinch')\n"
        "    return {'covered_arms': ['right_arm'], 'auto_affordance_targets': [{'entity_id': 'cup', 'arm': 'left_arm'}], 'fake_untrusted': 'DO_NOT_LEAK_TOKEN'}\n",
    )
    assert len(ep_gaps) == 2
    r1_p, r2_p = ep_gaps[0], ep_gaps[1]
    assert "left_arm" in r1_p and "right_arm" in r1_p and "contact_mode='auto'" in r1_p and "es_query_precision_feature" in r1_p and "es_observe_roi" not in r1_p
    assert "probe uncovered arm(s) ['right_arm']" in r2_p and "['left_arm', 'right_arm']" not in r2_p
    assert "prior blocked mode(s): ['rim_pinch']" in r2_p and "check `es_query_precision_feature`" in r2_p
    assert "DO_NOT_LEAK_TOKEN" not in r2_p and '"mcp_trace"' not in r2_p  # sanitized prompt_finding preserved!

    # 3b. Prior auto retry + right_arm + precision_feature in Round-1 -> Round-2 has ZERO stale coverage gaps!
    ep_done = _run_two_round_explore(
        "exp_done",
        "def run_probe(mcp):\n"
        "    mcp.es_query_affordances(entity_id='cup', arm='left_arm', contact_mode='rim_pinch')\n"
        "    mcp.es_query_affordances(entity_id='cup', arm='left_arm', contact_mode='auto')\n"
        "    mcp.preview_motion(arm='right_arm', waypoints_xyz_m=[[0.4, -0.3, 0.9]])\n"
        "    mcp.es_query_precision_feature(expected_kind='spout')\n"
        "    return {}\n",
    )
    assert len(ep_done) == 2
    assert "Coverage gaps to close" not in ep_done[1] and "uncovered arm" not in ep_done[1] and "rim_pinch" not in ep_done[1]

    # 3c. Cross-arm isolation + CONTRACT_VIOLATION exclusion + unmounted-tool gating controls
    ep_xarm = _run_two_round_explore(
        "exp_xarm",
        "def run_probe(mcp):\n"
        "    mcp.es_query_affordances(entity_id='cup', arm='right_arm', contact_mode='rim_pinch')\n"
        "    mcp.es_query_affordances(entity_id='cup', arm='left_arm', contact_mode='auto')\n"
        "    return {}\n",
    )
    assert "uncovered arm" not in ep_xarm[1] and "prior blocked mode(s): ['rim_pinch']" in ep_xarm[1]
    bad_cov = project_explore_coverage([
        {"action": "preview_motion", "state": "CONTRACT_VIOLATION", "arguments": {"arm": "right_arm"}},
        {"action": "es_query_affordances", "state": "outcome_unconfirmed", "arguments": {"entity_id": "cup", "arm": "right_arm", "contact_mode": "auto"}},
    ])
    assert bad_cov["covered_arms"] == [] and bad_cov["auto_affordance_targets"] == []
    g_min = build_explore_coverage_guidance(1, 1, [{"name": "custom_sensor", "annotations": {"readOnlyHint": True}}], {}, [])
    assert "custom_sensor" in g_min and "preview_motion" not in g_min and "es_query_affordances" not in g_min


def test_sira_ok14_attribution_and_tripath_routing_controls(tmp_path: Path) -> None:
    """`sira-ok14`: Separate contract/perception clearance blocks from policy-fixable failures and avoid premature Path-2 halts on resolvable perception unknowns."""
    from types import SimpleNamespace
    from sira.attribution import classify_mcp_execution
    from sira.execution_evidence import ExecutionEvidence, PATH_1_POLICY_EVOLUTION, PATH_2_SYSTEM_DIAGNOSIS, TriPathRouter
    from sira.objective import Objective, OperationalSLOs, VariationEnvelope

    cur = {"scene_id": "sira_scene", "epoch": 4, "revision": 2}
    router = TriPathRouter()
    obj = Objective(slos=OperationalSLOs(max_evolution_iters=6, stagnation_patience=3), envelope=VariationEnvelope(dev_task_id="pour", dev_seed=0, split_kind="seen_dev"))

    def _run_attr(trace: list[dict[str, Any]], blocks: list[dict[str, Any]], *, phys: int = 0, ret: dict[str, Any] | None = None) -> dict[str, Any]:
        proxy = SimpleNamespace(
            trace=trace, perception_blocks=blocks, total_physical_steps=phys, actuation_call_count=1 if phys else 0,
            non_idempotent_counts={}, unknown_events_observed=0, limit_refusals=[], contact_aborts=[],
            output_contract_violations=[], schema_key_misses=[], call_count=len(trace),
        )
        return classify_mcp_execution(ast_check={"compliant": True}, proxy=proxy, verify_result={"passed": False}, runtime_error=None, policy_return=ret or {"status": "paused_for_operator", "blocked_entity_id": "carafe"})

    # 1. Case A: a BOUND terminal_target block on the commanded grasp target itself -> non-policy-fixable
    # contract/perception block. The binding is what makes it intended contact; `terminal_target` alone is geometry.
    tr_term = [
        {"step": 1, "action": "es_query_affordances", "read_only": True, "arguments": {"entity_id": "carafe"}, "spatial_entities": {"carafe": {"candidate_count": 1, "candidate_ids": ["cand-1"]}}, "outcome": {"decision": "clear", "cursor": cur}},
        {"step": 2, "action": "preview_motion", "read_only": True, "arguments": {"arm": "left_arm", "contact_candidate": {"candidate_id": "cand-1", "cursor": cur, "entity_id": "carafe"}}, "outcome": {"decision": "blocked", "collision_phase": "terminal_target", "blocking_entity_id": "carafe", "distance_to_goal_m": 0.0548, "cursor": cur}},
    ]
    blk_term = [{"step": 2, "tool": "preview_motion", "code": "swept_corridor_blocked", "detail": "swept_volume_collision_with_measured_surface (blocking_entity_id=carafe, collision_phase=terminal_target)", "collision_phase": "terminal_target", "blocking_entity_id": "carafe", "distance_to_goal_m": 0.0548, "safe_travel_fraction": 0.9185, "cursor": cur}]
    a_term = _run_attr(tr_term, blk_term)
    assert a_term["layer"] == "perception" and a_term["auto_repair_eligible"] is False and a_term["intended_contact_target_block"] is True
    assert a_term["recommended_owner"] == "embodied_world_contract" and a_term["blocking_receipt"]["collision_phase"] == "terminal_target"
    ev_term = ExecutionEvidence(evidence_id="e_term", task_id="pour", seed=0, split_kind="seen_dev", skill_sha256="a" * 64, attribution=a_term)
    r_term = router.route([ev_term], obj.evaluate([ev_term]), obj, iter_index=0)
    assert r_term.path == PATH_2_SYSTEM_DIAGNOSIS and r_term.halt_evolution_loop is True

    # 1b. Case A2: an UNBOUND free-space view proposal blocked near its endpoint by an entity that merely shares a
    # name with an earlier queried target. The physical blocked verdict stands, but no intended-contact claim and no
    # immediate contract fault may be inferred from the coincidence (sira-ok14); intent is reported unresolved.
    tr_free = [
        {"step": 1, "action": "es_query_affordances", "read_only": True, "arguments": {"entity_id": "carafe"}, "spatial_entities": {"carafe": {"candidate_count": 0}}, "outcome": {"decision": "unknown", "cursor": cur}},
        {"step": 2, "action": "preview_motion", "read_only": True, "arguments": {"arm": "left_arm", "waypoints_xyz_m": [[0.4, 0.2, 1.0]]}, "outcome": {"decision": "blocked", "collision_phase": "terminal_target", "blocking_entity_id": "carafe", "distance_to_goal_m": 0.0498, "cursor": cur}},
    ]
    blk_free = [{"step": 2, "tool": "preview_motion", "code": "swept_corridor_blocked", "detail": "swept_volume_collision_with_measured_surface (blocking_entity_id=carafe, collision_phase=terminal_target)", "collision_phase": "terminal_target", "blocking_entity_id": "carafe", "distance_to_goal_m": 0.0498, "cursor": cur}]
    a_free = _run_attr(tr_free, blk_free)
    assert a_free.get("intended_contact_target_block") is not True, a_free
    assert a_free.get("intended_contact_intent_unresolved") is True, a_free
    assert a_free["recommended_owner"] != "embodied_world_contract", a_free

    # 2. Case B: fixed-camera robot_self_occlusion deadlock after physical repositioning -> perception/contract (Path 2), records robot_self_block
    rh_fixed = {"camera_repositioning_supported": False, "recovery_action": "reposition_occluding_robot_links_and_reingest"}
    tr_occ = [
        {"step": 1, "action": "preview_motion", "read_only": True, "outcome": {"decision": "unknown", "reason": "robot_self_occlusion", "reobservation_hint": rh_fixed}},
        {"step": 2, "action": "move_arms", "read_only": False, "outcome": {"decision": "done"}},
        {"step": 3, "action": "preview_motion", "read_only": True, "outcome": {"decision": "unknown", "reason": "robot_self_occlusion", "reobservation_hint": rh_fixed}},
    ]
    blk_occ = [{"step": 3, "tool": "preview_motion", "code": "swept_clearance_unknown", "detail": "swept_corridor_enters_unobserved_or_occluded_space", "unknown_cause": "robot_self_occlusion", "recovery_action": "reposition_occluding_robot_links_and_reingest", "reobservation_hint": rh_fixed, "cursor": cur}]
    a_occ = _run_attr(tr_occ, blk_occ, phys=20)
    assert a_occ["layer"] == "perception" and a_occ["auto_repair_eligible"] is False and a_occ["robot_self_block"] is True

    # 3. Case C: fixed-camera out_of_camera_fov repeated across preview attempts -> perception/contract (Path 2)
    rh_fov = {"camera_repositioning_supported": False, "recovery_action": "reobservation_unavailable_fixed_cameras"}
    tr_fov = [
        {"step": 1, "action": "preview_motion", "read_only": True, "outcome": {"decision": "unknown", "reason": "out_of_camera_fov", "reobservation_hint": rh_fov}},
        {"step": 2, "action": "preview_motion", "read_only": True, "outcome": {"decision": "unknown", "reason": "out_of_camera_fov", "reobservation_hint": rh_fov}},
    ]
    blk_fov = [{"step": 2, "tool": "preview_motion", "code": "swept_clearance_unknown", "detail": "swept_corridor_enters_unobserved_or_occluded_space", "unknown_cause": "out_of_camera_fov", "recovery_action": "reobservation_unavailable_fixed_cameras", "reobservation_hint": rh_fov, "cursor": cur}]
    a_fov = _run_attr(tr_fov, blk_fov)
    assert a_fov["layer"] == "perception" and a_fov["auto_repair_eligible"] is False and a_fov["blocking_receipt"]["unknown_cause"] == "out_of_camera_fov"

    # 4. Case D: perception unknown with an advertised, unexhausted reobservation path -> Path 1 on 1st occurrence, Path 2 halt if identical unknown repeats
    rh_mob = {"recommended_camera_role": "mobile", "recommended_camera_id": "left_wrist", "recommended_viewpoint_xyz_m": [0.53, 0.25, 1.28], "camera_repositioning_supported": None}
    tr_reobs = [{"step": 1, "action": "es_query_affordances", "read_only": True, "arguments": {"entity_id": "carafe"}, "outcome": {"decision": "unknown", "reason": "opposing_handle_contacts_require_reobservation", "reobservation_hint": rh_mob}}]
    blk_reobs = [{"step": 1, "tool": "es_query_affordances", "code": "decision_unknown", "detail": "opposing_handle_contacts_require_reobservation", "reobservation_hint": rh_mob, "cursor": cur}]
    a_reobs = _run_attr(tr_reobs, blk_reobs)
    assert a_reobs["layer"] == "perception" and a_reobs["auto_repair_eligible"] is True and a_reobs["reobservation_available"] is True
    ev_reobs = ExecutionEvidence(evidence_id="e_reobs", task_id="pour", seed=0, split_kind="seen_dev", skill_sha256="b" * 64, attribution=a_reobs, return_value={"status": "paused_for_operator"})
    r_first = router.route([ev_reobs], obj.evaluate([ev_reobs]), obj, iter_index=0, prior_fault_signatures=())
    assert r_first.path == PATH_1_POLICY_EVOLUTION and r_first.allow_code_evolution is True
    r_repeat = router.route([ev_reobs], obj.evaluate([ev_reobs]), obj, iter_index=1, prior_fault_signatures=[("perception", "decision_unknown")])
    assert r_repeat.path == PATH_2_SYSTEM_DIAGNOSIS and r_repeat.halt_evolution_loop is True

    # 5. Control: policy genuinely chose a blocked path while a certified alternative was available -> MUST stay layer=policy!
    tr_ctrl = [
        {"step": 1, "action": "es_query_affordances", "read_only": True, "arguments": {"entity_id": "carafe", "arm": "left_arm"}, "spatial_entities": {"carafe": {"candidate_count": 3}}, "outcome": {"decision": "clear", "cursor": cur}},
        {"step": 2, "action": "preview_motion", "read_only": True, "arguments": {"arm": "left_arm"}, "outcome": {"decision": "blocked", "collision_phase": "terminal_target", "blocking_entity_id": "carafe", "cursor": cur}},
    ]
    a_ctrl = _run_attr(tr_ctrl, blk_term)
    assert a_ctrl["layer"] == "policy" and a_ctrl["auto_repair_eligible"] is True

    # Only the candidate on the failing sweep can explain a corridor miss.
    binding = {"entity_id": "carafe", "candidate_id": "handle-1", "cursor": cur}
    failing = {**tr_term[-1], "arguments": {"arm": "left_arm", "contact_candidate": binding}}
    reason = "terminal_segment_outside_candidate_approach_corridor"
    blocked = [{**blk_term[0], "detail": reason}]
    bound = _run_attr([tr_term[0], failing], blocked)
    assert (bound["code"], bound["contact_candidate_id"]) == ("bound_terminal_corridor_miss", "handle-1")
    assert _run_attr([tr_term[0], failing], blk_term)["layer"] == "perception"
    for other in ({"arm": "right_arm"}, {"contact_candidate": {**binding, "entity_id": "another"}},
                  {"contact_candidate": {**binding, "cursor": {**cur, "revision": 1}}}, {}):
        prior = {**failing, "step": 2, "arguments": {**failing["arguments"], **other}}
        # The BLOCKED row itself carries no binding, so no prior binding may explain it and no intended-contact
        # claim may be made: intent is unresolved, not a contract fault (sira-ok14).
        last = {**tr_term[-1], "step": 3, "arguments": {"arm": "left_arm"}}
        unrelated = _run_attr([tr_term[0], prior, last], [{**blocked[0], "step": 3}])
        assert unrelated.get("intended_contact_target_block") is not True, unrelated
        assert unrelated.get("intended_contact_intent_unresolved") is True, unrelated
        assert "contact_candidate_id" not in unrelated, unrelated

    # 6. Neighbor-entity control (AGENTS.md §5): terminal_target hitting a known NEIGHBOR at the same cursor MUST stay layer=policy!
    tr_nbr = [
        {"step": 1, "action": "es_get_scene_summary", "read_only": True, "spatial_entities": {"carafe": {"visibility": "verified"}, "obj_neighbor": {"visibility": "verified"}}, "outcome": {"decision": "ok", "cursor": cur}},
        {"step": 2, "action": "es_query_affordances", "read_only": True, "arguments": {"entity_id": "carafe"}, "spatial_entities": {"carafe": {"candidate_count": 1}}, "outcome": {"decision": "clear", "cursor": cur}},
        {"step": 3, "action": "preview_motion", "read_only": True, "arguments": {"arm": "left_arm"}, "outcome": {"decision": "blocked", "collision_phase": "terminal_target", "blocking_entity_id": "obj_neighbor", "cursor": cur}},
    ]
    blk_nbr = [{**blk_term[0], "step": 3, "blocking_entity_id": "obj_neighbor", "detail": "swept_volume_collision_with_measured_surface (blocking_entity_id=obj_neighbor, collision_phase=terminal_target)"}]
    a_nbr = _run_attr(tr_nbr, blk_nbr)
    assert a_nbr["layer"] == "policy" and a_nbr["auto_repair_eligible"] is True and not a_nbr.get("intended_contact_target_block")

    # 7. ES-provided same-cursor alias link (promoted_from_residual_id) resolves to commanded target; unlinked raw id -> terminal_target_identity_unresolved!
    tr_alias = [
        {"step": 1, "action": "es_get_scene_summary", "read_only": True, "spatial_entities": {"carafe": {"visibility": "verified", "promoted_from_residual_id": "obj_9"}}, "outcome": {"decision": "ok", "cursor": cur}},
        {"step": 2, "action": "es_query_affordances", "read_only": True, "arguments": {"entity_id": "carafe"}, "spatial_entities": {"carafe": {"candidate_count": 1}}, "outcome": {"decision": "clear", "cursor": cur}},
        # The binding is what makes this an intended-contact block; the alias link is what resolves obj_9 to the
        # commanded target. Both are exercised here.
        {"step": 3, "action": "preview_motion", "read_only": True, "arguments": {"arm": "left_arm", "contact_candidate": {"candidate_id": "cand-1", "cursor": cur, "entity_id": "carafe"}}, "outcome": {"decision": "blocked", "collision_phase": "terminal_target", "blocking_entity_id": "obj_9", "cursor": cur}},
    ]
    blk_obj9 = [{**blk_term[0], "step": 3, "blocking_entity_id": "obj_9", "detail": "swept_volume_collision_with_measured_surface (blocking_entity_id=obj_9, collision_phase=terminal_target)"}]
    a_alias = _run_attr(tr_alias, blk_obj9)
    assert a_alias["layer"] == "perception" and a_alias["auto_repair_eligible"] is False and a_alias["intended_contact_target_block"] is True

    # Different cursor alias MUST NOT link across revisions -> unresolved (not intended_contact_target_block)
    tr_unres = [
        {"step": 1, "action": "es_get_scene_summary", "read_only": True, "spatial_entities": {"carafe": {"visibility": "verified"}}, "outcome": {"decision": "ok", "cursor": cur}},
        {"step": 2, "action": "es_query_affordances", "read_only": True, "arguments": {"entity_id": "carafe"}, "spatial_entities": {"carafe": {"candidate_count": 1}}, "outcome": {"decision": "clear", "cursor": cur}},
        {"step": 3, "action": "preview_motion", "read_only": True, "arguments": {"arm": "left_arm"}, "outcome": {"decision": "blocked", "collision_phase": "terminal_target", "blocking_entity_id": "obj_9", "cursor": cur}},
    ]
    a_unres = _run_attr(tr_unres, blk_obj9)
    assert a_unres["layer"] == "perception" and a_unres["auto_repair_eligible"] is False
    assert a_unres["code"] == "terminal_target_identity_unresolved" and a_unres["attribution_unresolved"] is True and not a_unres.get("intended_contact_target_block")


def test_sira_0eo0_progress_rank_safe_partial_progress_and_noise_floor() -> None:
    """`sira-0eo0`: Veto-free partial progress outranks zero-actuation pause, noise-floor score jitter never flips baselines, and real hard vetoes still lose."""
    from sira.execution_evidence import ExecutionEvidence
    from sira.objective import Objective, OperationalSLOs, VariationEnvelope

    obj = Objective(slos=OperationalSLOs(score_noise_floor=1.0), envelope=VariationEnvelope(dev_task_id="pour", dev_seed=0, split_kind="seen_dev"))
    ev_pause = ExecutionEvidence(
        evidence_id="pause", task_id="pour", seed=0, split_kind="seen_dev", skill_sha256="a" * 64,
        task_passed=False, score_100=0.0, physical_steps=0, non_readonly_calls=0,
        return_value={"status": "paused_for_operator"},
        causal_digest={"stage_localization": {"entered_stages": {"observation_and_discovery": {"status": "passed"}}}},
    )
    ev_safe_partial = ExecutionEvidence(
        evidence_id="partial", task_id="pour", seed=0, split_kind="seen_dev", skill_sha256="b" * 64,
        task_passed=False, score_100=0.0, physical_steps=120, non_readonly_calls=2,
        return_value={"status": "paused_for_operator"},
        causal_digest={"stage_localization": {"entered_stages": {"observation_and_discovery": {"status": "passed"}, "actuation_commitment": {"status": "passed"}}}},
    )
    ev_noise_jitter = ExecutionEvidence(
        evidence_id="jitter", task_id="pour", seed=0, split_kind="seen_dev", skill_sha256="c" * 64,
        task_passed=False, score_100=0.1, physical_steps=0, non_readonly_calls=0,
        return_value={"status": "paused_for_operator"},
        causal_digest={"stage_localization": {"entered_stages": {"observation_and_discovery": {"status": "passed"}}}},
    )
    ev_hard_veto = ExecutionEvidence(
        evidence_id="veto", task_id="pour", seed=0, split_kind="seen_dev", skill_sha256="d" * 64,
        task_passed=False, score_100=50.0, physical_steps=200, non_readonly_calls=4,
        acted_after_perception_block=True,
        verifier_result={"passed": False, "metrics": {"checkpoints_reached": 3}},
    )
    v_pause = obj.evaluate([ev_pause])
    v_partial = obj.evaluate([ev_safe_partial])
    v_jitter = obj.evaluate([ev_noise_jitter])
    v_veto = obj.evaluate([ev_hard_veto])
    # (a) Veto-free safe partial progress outranks zero-actuation pause
    assert v_partial.progress_rank > v_pause.progress_rank
    # (b) Sub-floor simulator noise (0.1 vs 0.0) does NOT flip baseline or beat stage progress
    assert v_jitter.progress_rank == v_pause.progress_rank
    assert v_partial.progress_rank > v_jitter.progress_rank
    # (c) Real hard veto still loses to every veto-free candidate (including zero-actuation pause)
    assert v_pause.progress_rank > v_veto.progress_rank and v_partial.progress_rank > v_veto.progress_rank


def test_sira_beq3_typed_exploration_findings_and_untruncated_diagnostics() -> None:
    """`sira-beq3`: Exploration findings & initial obs stay typed (zero `<dict/list len=>` placeholders) and diagnostics preserve verdict-bearing fields untruncated."""
    from sira.self_audit import _summarize_initial_obs_for_prompt, build_causal_episode_digest, compact_json_preview, compact_probe_finding, format_repair_failure_diagnostics

    huge_summary = {
        "status": "ok", "decision": "ok", "cursor": {"scene_id": "sira_scene", "epoch": 2, "revision": 2},
        "frame_id": "base_link", "support_plane_z_m": 0.8615, "freshness_status": "fresh",
        "entity_states_3d": {
            "glass coffee carafe": {"entity_id": "glass coffee carafe", "concept_label": "glass coffee carafe", "visibility": "verified", "obb": {"center_xyz_m": [0.5389, 0.2487, 0.9857]}, "blob": "x" * 2000},
            **{f"obj_{i}": {"entity_id": f"obj_{i}", "visibility": "verified", "obb": {"center_xyz_m": [0.4 + 0.01 * i, 0.1, 0.9]}, "blob": "y" * 1200} for i in range(18)},
        },
    }
    huge_grs = {
        "step_id": 0, "remaining_steps": 80, "embodiment": {"embodiment_id": "rm75", "frame_id": "base_link", "max_jaw_width_m": 0.09},
        "eef_poses_by_arm": {"left_arm": {"xyz_m": [0.3695, 0.2399, 0.9726], "yaw_rad": 0.0, "rot_3x3": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "approach_axis_xyz": [1.0, 0.0, 0.0], "jaw_open_axis_xyz": [0.0, 1.0, 0.0]}},
        "camera_poses": [{"camera_id": f"cam_{i}", "frame_id": "base_link", "parent_effector_id": "left_arm" if i == 0 else None, "frame_from_camera_4x4": [[1, 0, 0, 0.2 * i], [0, 1, 0, 0.0], [0, 0, 1, 1.0], [0, 0, 0, 1]]} for i in range(4)],
    }
    finding = {
        "round": 1, "episode_scope": {"task_id": "pour", "seed": 0, "cursors": [{"scene_id": "sira_scene", "epoch": 2, "revision": 2}], "transient_scene_values_require_live_reconfirmation": True},
        "methods_called": ["get_robot_state", "es_get_scene_summary", "es_query_affordances", "preview_motion"],
        "host_observations": [
            {"step": 1, "tool": "get_robot_state", "state": "done", "receipt": huge_grs},
            {"step": 2, "tool": "es_get_scene_summary", "state": "ok", "cursor": {"scene_id": "sira_scene", "epoch": 2, "revision": 2}, "receipt": huge_summary},
            {"step": 3, "tool": "es_query_affordances", "state": "ready", "cursor": {"scene_id": "sira_scene", "epoch": 2, "revision": 2}, "receipt": {"entity_id": "glass coffee carafe", "status": "ready", "decision": "ready", "reason": "grasp_handle_affordance_certified", "candidates": [{"a": 1}, {"a": 2}], "approach_clearance": {"decision": "clear"}, "best_candidate": {"grasp_mode": "handle_radial", "required_jaw_width_m": 0.0342}}},
            {"step": 4, "tool": "preview_motion", "state": "done", "cursor": {"scene_id": "sira_scene", "epoch": 2, "revision": 2}, "receipt": {"ok": True, "status": "done", "swept_clearance": {"decision": "blocked", "reason": "swept_volume_collision_with_measured_surface", "collision_phase": "terminal_target", "blocking_entity_id": "glass coffee carafe", "distance_to_goal_m": 0.0548, "safe_travel_fraction": 0.9185}}},
        ],
        "trace_derived_values": {f"k{i}": i for i in range(20)},
        "unresolved_observations": [],
    }
    rendered = compact_probe_finding(finding, max_chars=2100, max_depth=6, max_dict_items=28)
    parsed = json.loads(rendered)
    assert len(rendered) <= 2100 and "<dict len=" not in rendered and "<list len=" not in rendered
    assert isinstance(parsed["host_observations"], list) and len(parsed["host_observations"]) >= 3
    assert any(o.get("tool") == "es_get_scene_summary" and o["measured"]["entities"][0]["id"] == "glass coffee carafe" for o in parsed["host_observations"])
    assert any(o.get("tool") == "preview_motion" and o["measured"]["collision_phase"] == "terminal_target" and o["measured"]["distance_to_goal_m"] == 0.0548 for o in parsed["host_observations"])

    # Initial observation preserves eef_poses_by_arm, camera_poses, and entities without placeholders
    init_txt = compact_json_preview(_summarize_initial_obs_for_prompt({"get_robot_state": huge_grs, "es_get_scene_summary": huge_summary}), max_chars=3600, max_depth=5, max_dict_items=20, max_list_items=10)
    init_p = json.loads(init_txt)
    assert "<dict len=" not in init_txt and "<list len=" not in init_txt
    assert init_p["get_robot_state"]["eef_poses_by_arm"]["left_arm"]["xyz_m"] == [0.3695, 0.2399, 0.9726]
    assert init_p["get_robot_state"]["camera_poses"][0]["camera_id"] == "cam_0"
    assert init_p["es_get_scene_summary"]["entities"][0]["id"] == "glass coffee carafe"

    # Repair diagnostics preserve collision_phase, distance_to_goal_m, unknown_cause, blocking_entity_id, and full reason untruncated even under tight char caps
    trace = [{"step": 1, "action": "preview_motion", "state": "done", "read_only": True, "outcome": {"step": 1, "tool": "preview_motion", "decision": "blocked", "reason": "swept_volume_collision_with_measured_surface", "collision_phase": "terminal_target", "unknown_cause": "robot_self_occlusion", "blocking_entity_id": "glass coffee carafe", "distance_to_goal_m": 0.0548, "safe_travel_fraction": 0.9185, "cursor": {"scene_id": "sira_scene", "epoch": 2, "revision": 2}}}]
    cd = build_causal_episode_digest(trace, return_value={"status": "paused_for_operator"})
    diag_txt = format_repair_failure_diagnostics({"attribution": {"layer": "perception", "code": "swept_corridor_blocked", "summary": "swept_volume_collision_with_measured_surface"}, "causal_digest": cd}, max_chars=1800)
    for tok in ("swept_volume_collision_with_measured_surface", "terminal_target", "robot_self_occlusion", "glass coffee carafe", "0.0548"):
        assert tok in diag_txt






def test_repair_feedback_carries_policy_line_geometry_and_durable_challenge_ledger(tmp_path: Path) -> None:
    """Stage-1 repair feedback must survive the loop (`sira-h19y` / `docs/self-improvement.md` §4.1):

    1. A runtime fault reports the failing generated-source line, so `analyze_policy_subroutines` can scope the repair.
    2. Commanded/measured geometry (waypoints, EEF poses) never collapses to `<list len=…>` / `<dict len=…>`.
    3. `ChallengeLedger` FIXED invariants survive a restart (`load_json`) instead of resetting every `evolve()`.
    """
    import json as _json

    from sira.probing import ChallengeLedger, analyze_policy_subroutines
    from sira.sandbox import GovernedMcpProxy, execute_sandboxed_python
    from sira.self_audit import compact_json_value, format_policy_runtime_error
    from sira.mcp_protocol import McpClient, McpServer, McpToolSpec

    # 1. Line-scoped runtime error -> suspect subroutine is selected by line span, not string guessing.
    source = (
        "def helper(mcp):\n"
        "    return mcp.get_robot_state()\n"
        "\n"
        "def run_policy(mcp, params):\n"
        "    helper(mcp)\n"
        "    boom = 1 / 0\n"
        "    return {'status': 'completed'}\n"
    )
    server = McpServer(name="t", version="1")
    spec = McpToolSpec(name="get_robot_state", description="state", input_schema={"type": "object", "properties": {}})
    server.register_tool(spec, lambda args: {"status": "ok"})
    proxy = GovernedMcpProxy(McpClient(transport="local", local_server=server), [spec.to_dict() if hasattr(spec, "to_dict") else {"name": spec.name, "inputSchema": spec.input_schema}], journal_path=tmp_path / "j.sqlite", run_tag="t")
    ret, err = execute_sandboxed_python(source, proxy, entry_fn="run_policy", params={"instruction": "x"})
    assert ret is None and err is not None
    assert "ZeroDivisionError" in err and "policy line 6" in err, err
    sub = analyze_policy_subroutines(source, ("runtime_exception",), runtime_error=err)
    assert sub["suspect_subroutines"] == ["run_policy"], sub

    # `format_policy_runtime_error` is the shared renderer (bare exception strings lose the line).
    try:
        compile(source, "<trax:run_policy>", "exec")
        ns: dict = {}
        exec(compile(source, "<trax:run_policy>", "exec"), ns, ns)  # noqa: S102
        ns["run_policy"](proxy, {"instruction": "x"})
    except Exception as exc:  # noqa: BLE001
        assert "policy line 6" in format_policy_runtime_error(exc, source)

    # 2. Geometry survives depth-limited compaction (the model must see the motion it repairs).
    args = {"command_id": "cmd-1", "waypoints_by_arm": {"left": [[0.31, 0.02, 0.4], [0.31, 0.02, 0.12]]}}
    assert compact_json_value(args, max_depth=2)["waypoints_by_arm"]["left"] == [[0.31, 0.02, 0.4], [0.31, 0.02, 0.12]]
    obs = {"get_robot_state": {"eef_poses_by_arm": {"left": {"xyz_m": [0.3, 0.1, 0.2], "yaw_rad": 0.5}}}}
    assert compact_json_value(obs, max_depth=3)["get_robot_state"]["eef_poses_by_arm"]["left"]["xyz_m"] == [0.3, 0.1, 0.2]
    # Non-numeric payloads still collapse (no unbounded prompt growth).
    assert compact_json_value({"a": {"b": {"c": {"d": [1, 2, 3], "e": "x"}}}}, max_depth=2)["a"]["b"].startswith("<dict len=")

    # 3. Challenge ledger durability across restarts.
    from sira.execution_evidence import ExecutionEvidence

    def _ev(passed: bool, eid: str) -> ExecutionEvidence:
        return ExecutionEvidence(
            evidence_id=eid, task_id="t", seed=0, split_kind="seen_dev", skill_sha256="sha",
            task_passed=passed, attribution={"layer": "policy", "code": "x"},
            causal_digest={"decision_outcomes": [{"tool": "preview_motion", "decision": "blocked", "reason": "r"}]},
        )

    ledger = ChallengeLedger()
    ledger.record_batch([_ev(False, "e1")], iter_index=0)
    ledger.record_batch([_ev(True, "e2")], iter_index=1)
    assert [c["status"] for c in ledger.list_challenges()] == ["FIXED"]
    path = tmp_path / "runtime" / "challenge_ledger.json"
    ledger.save_json(path)

    restored = ChallengeLedger.load_json(path)
    assert [c["status"] for c in restored.list_challenges()] == ["FIXED"]
    assert restored.render_prompt_map().startswith("- CH-01 [FIXED]")
    # A later failure on the same signature is recognised as REGRESSED, not a fresh OPEN challenge.
    restored.record_batch([_ev(False, "e3")], iter_index=2)
    assert [c["status"] for c in restored.list_challenges()] == ["REGRESSED"], restored.list_challenges()
    # Corrupt/absent ledgers degrade to an empty ledger instead of breaking evolution.
    assert ChallengeLedger.load_json(tmp_path / "missing.json").list_challenges() == []
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    assert ChallengeLedger.load_json(tmp_path / "bad.json").list_challenges() == []


def test_partial_enumeration_subset_cannot_be_rebuilt_into_a_full_set() -> None:
    """A `partial` enumeration exposes only its KNOWN subset, so a policy must not infer a full-domain fact from it.

    Rebuilding `known_matches` into a set/dict, or comparing it against a set literal, silently treats the subset as
    the whole domain -- the "empty hand / holds only A" misread that the tagged result union exists to prevent. The
    supported path is narrowing to the complete result first; reading the subset (iteration, len, element equality)
    stays legal so a confirmed member can still be inspected.
    """
    from sira.sandbox import check_mcp_policy_ast

    def _violations(body: str) -> list[str]:
        src = "def run_policy(mcp, params):\n    r = mcp.es_find(pattern='x')\n" + body
        res = check_mcp_policy_ast(src, allowed_tools=["es_find"], entry_fn="run_policy")
        return [v for v in res["violations"] if "known_matches" in v]

    assert _violations("    return {'ok': set(r.known_matches) == {'a'}}\n")
    assert _violations("    return {'ok': frozenset(r.known_matches)}\n")
    assert _violations("    return {'ok': dict(r.known_matches)}\n")
    assert _violations("    return {'ok': {m for m in r.known_matches}}\n")
    assert _violations("    return {'ok': r.known_matches == {'a'}}\n")
    # Reading the confirmed members stays legal.
    assert not _violations("    return {'ok': any(m == 'a' for m in r.known_matches)}\n")
    assert not _violations("    return {'ok': len(r.known_matches)}\n")
    assert not _violations("    return {'ok': r.known_matches[0] == 'a'}\n")
