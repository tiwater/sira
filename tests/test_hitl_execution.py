"""End-to-end acceptance and safety-mode tests for Governed HITL Takeover & Auto-Distillation.

Covers:
1. Product acceptance test (real MuJoCo SO-101 physics):
   - Correct one wrong-object pick (`red_cylinder` vs `green_cylinder`) via `Take over` ->
     `Select target -> Pick up` -> `Return control` (resuming placement automatically so the
     operator solves the job once).
   - Verify the revised 0-LLM skill picks `green_cylinder` unaided (`human_interventions == 0`)
     both on the original layout AND after objects move/swap positions (`seed=1`), while
     preserving previously correct `red_cylinder` picks (`pick_and_place_zone`).
2. Choice 2 (`Drive manually -> Return control`): manual teleop grasp + handback placement resumption.
3. Failure, restart, target identity drift, and unknown non-idempotent receipt reconciliation.
4. Three-way semantic disposition (`skill_defect`, `order_override`, `clarification_needed`).
5. Remote HTTP host (`HttpHostDriver` <-> `StandaloneSimHostApp`) and Console `/api/execution/*` routes.
"""
from __future__ import annotations

import json
from pathlib import Path
import threading
import pytest

from sira.agent_engine import SiraAgentEngine
from sira.config import SceneConfig
from sira.hitl import (
    CorrectionStore,
    DISPOSITION_CLARIFICATION_NEEDED,
    DISPOSITION_ORDER_OVERRIDE,
    DISPOSITION_SKILL_DEFECT,
    HITLSessionController,
)
from sira.host_driver import FixtureHostDriver, HttpHostDriver
from sira.knowledge_base import ExecutableKnowledgeBase
from sira.mcp_protocol import McpClient, build_driver_mcp_server
from sira.regression import RegressionSuite
from sira.sim_host_server import StandaloneSimHostApp, create_sim_host_server

mujoco = pytest.importorskip("mujoco")


DEFECTIVE_V1_POLICY = """def pick_and_place(mcp, obj, zone, table_z):
    ox, oy = obj["world_m"][0], obj["world_m"][1]
    zx, zy = zone[0], zone[1]
    mcp.set_gripper(open_ratio=1.0)
    mcp.move_ee(x=ox, y=oy, z=table_z + 0.155, steps=80)
    mcp.move_ee(x=ox, y=oy, z=table_z + 0.052, steps=80)
    mcp.set_gripper(open_ratio=0.0)
    mcp.move_ee(x=ox, y=oy, z=table_z + 0.16, steps=80)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.16, steps=80)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.055, steps=80)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.055, steps=80)
    mcp.set_gripper(open_ratio=1.0)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.16, steps=80)
    mcp.go_home()

def run_policy(mcp, params):
    scene = mcp.get_scene_objects()
    objs = scene.get("objects") or []
    if not objs:
        return {"status": "no_objects"}
    # Defect: blindly picks objs[0] (red_cylinder) even when task specifies green_cylinder!
    target = objs[0]
    zone = (scene.get("zones") or {}).get("target_zone_a") or [0.38, -0.17, 1.0]
    table_z = scene.get("table_top_z_m") or 1.0
    pick_and_place(mcp, target, zone, table_z)
    return {"status": "completed", "picked": target.get("id")}
"""


REVISED_V2_OBJECT_CENTRIC_POLICY = """def select_target_object(objs, instruction):
    wanted = "green_cylinder" if "green" in instruction else "red_cylinder"
    for item in objs:
        if item.get("id") == wanted:
            return item
    return objs[0]

def pick_and_place(mcp, obj, zone, table_z):
    ox, oy = obj["world_m"][0], obj["world_m"][1]
    zx, zy = zone[0], zone[1]
    mcp.set_gripper(open_ratio=1.0)
    mcp.move_ee(x=ox, y=oy, z=table_z + 0.155, steps=80)
    mcp.move_ee(x=ox, y=oy, z=table_z + 0.052, steps=80)
    mcp.set_gripper(open_ratio=0.0)
    mcp.move_ee(x=ox, y=oy, z=table_z + 0.16, steps=80)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.16, steps=80)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.055, steps=80)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.055, steps=80)
    mcp.set_gripper(open_ratio=1.0)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.16, steps=80)
    mcp.go_home()

def run_policy(mcp, params):
    scene = mcp.get_scene_objects()
    objs = scene.get("objects") or []
    if not objs:
        return {"status": "no_objects"}
    instruction = str(params.get("instruction") or "")
    target = select_target_object(objs, instruction)
    zone = (scene.get("zones") or {}).get("target_zone_a") or [0.38, -0.17, 1.0]
    table_z = scene.get("table_top_z_m") or 1.0
    pick_and_place(mcp, target, zone, table_z)
    return {"status": "completed", "picked": target.get("id")}
"""


CLARIFYING_POLICY = """def run_policy(mcp, params):
    scene = mcp.get_scene_objects()
    objs = scene.get("objects") or []
    candidates = [o.get("id") for o in objs if o.get("observable_ambiguous")]
    if scene.get("ambiguous_targets") or len(candidates) >= 2:
        return {
            "status": "clarification_required",
            "reason": "unobservable_target_distinction",
            "candidates": candidates,
        }
    return {"status": "completed"}
"""


def _so101_config() -> SceneConfig:
    cfg = SceneConfig.from_file("examples/single_cup_coffee_config.json")
    data = cfg.to_dict()
    data["budget"]["deployment_scope"] = "simulator"
    data["budget"]["allow_live_actuation"] = True
    data["budget"]["allow_sim_reset"] = True
    return SceneConfig.from_dict(data)


@pytest.fixture(scope="module")
def shared_so101_driver():
    from sira.mujoco_so101_driver import MuJoCoSO101HostDriver

    drv = MuJoCoSO101HostDriver(_so101_config())
    yield drv
    drv.close()


def _mcp_factory_for(driver):
    lock = threading.RLock()
    srv = build_driver_mcp_server(driver, lock)
    return lambda: (McpClient(transport="local", local_server=srv), f"local:{driver.driver_name}")


def test_wrong_object_pick_hitl_takeover_and_unaided_generalization_mujoco(tmp_path: Path, shared_so101_driver, monkeypatch):
    """Product Acceptance Test:
    1) Correct one wrong-object pick (`red_cylinder` -> `green_cylinder`) via Take over -> Select target -> Pick up -> Return control.
    2) Verify the live job finishes in one pass by resuming placement automatically (`human_interventions == 1`).
    3) Verify assisted completion is rejected as a regression pass and blocked from KB promotion.
    4) Compile revised skill v2 from the recorded correction and verify unaided (`human_interventions == 0`)
       on original layout, moved/swapped object layout (`seed=1`), and preserved `red_cylinder` pick (`pick_and_place_zone`).
    """
    driver = shared_so101_driver
    mcp_factory = _mcp_factory_for(driver)
    hitl = HITLSessionController(
        tmp_path,
        driver_getter=lambda: driver,
        mcp_client_factory=mcp_factory,
    )

    # First confirm baseline v1 works on single-object red pick (`pick_and_place_zone`)
    r_red = hitl.start_job(
        policy_source=DEFECTIVE_V1_POLICY,
        policy_id="v1_baseline",
        task_id="pick_and_place_zone",
        seed=0,
    )
    assert r_red["ok"] is True
    assert hitl.wait_for_state(("completed_unassisted", "failed"), timeout_s=20.0) == "completed_unassisted"
    assert hitl.get_state()["last_result"]["task_passed_unassisted"] is True

    # Now run v1 on dual-object `pick_green_and_place_zone` (`seed=0`), pausing right as it proposes its pick motion
    r_start = hitl.start_job(
        policy_source=DEFECTIVE_V1_POLICY,
        policy_id="v1_baseline",
        task_id="pick_green_and_place_zone",
        seed=0,
        step_delay_ms=400,
    )
    assert r_start["ok"] is True

    # Wait briefly for v1 to enter actuation (`set_gripper` / `move_ee` toward red_cylinder) and click `Take over`
    deadline_state = None
    for _ in range(60):
        st = hitl.get_state()
        prop = st.get("pending_proposal")
        if prop and prop.get("tool") == "move_ee":
            deadline_state = st
            break
        threading.Event().wait(0.05)
    assert deadline_state is not None
    assert deadline_state["pending_proposal"]["inferred_target_id"] == "red_cylinder"

    ack = hitl.request_takeover(reason="Policy reached for red_cylinder instead of green_cylinder")
    assert ack["ok"] is True
    assert ack["status"] == "host_confirmed_takeover"
    assert hitl.get_state()["state"] == "operator_control"
    assert driver.get_control_authority()["control_owner"] == "operator"

    # Host boundary check: any rogue policy actuation call MUST be refused while operator holds control!
    blocked_policy_move = driver.low_level_move_ee(0.33, -0.05, 1.12)
    assert blocked_policy_move["ok"] is False
    assert blocked_policy_move["status"] == "control_held_by_operator"

    # Operator Choice 1: Select target (`green_cylinder`) -> confirm highlight -> Pick up
    sel = hitl.select_target("green_cylinder")
    assert sel["ok"] is True
    assert sel["status"] == "target_highlighted"
    assert sel["selected_target"]["object_id"] == "green_cylinder"

    pick = hitl.execute_selected_pick()
    assert pick["ok"] is True
    assert pick["status"] == "picked_and_verified"
    assert pick["verified_hold"] is True
    assert pick["grasped_object_id"] == "green_cylinder"

    # Operator clicks Return control -> SIRA reconciles, sees green_cylinder held, and resumes at placement!
    hb = hitl.return_control(disposition=DISPOSITION_SKILL_DEFECT, operator_note="Target must be green_cylinder")
    assert hb["ok"] is True
    final_state = hitl.wait_for_state(("completed_assisted", "failed"), timeout_s=20.0)
    assert final_state == "completed_assisted"

    st_done = hitl.get_state()
    res = st_done["last_result"]
    assert res["task_passed"] is True
    assert res["task_passed_unassisted"] is False
    assert res["human_interventions"] == 1
    assert res["disposition"] == DISPOSITION_SKILL_DEFECT
    assert res["regression_case_id"] is not None

    # Verify RegressionCase rejects assisted completion (`human_interventions == 1`)
    reg_cases = hitl.regression_suite.cases
    assert len(reg_cases) == 1
    assert reg_cases[0].requires_unassisted_replay is True
    assert reg_cases[0].replay_outcome(res) == "assisted"

    # Verify ExecutableKnowledgeBase refuses to promote an assisted run
    kb = ExecutableKnowledgeBase(tmp_path)
    kb.begin_session_branch("trax-mujoco-so101-sim", "pick_green_and_place_zone")
    with pytest.raises(ValueError, match="human_interventions == 0"):
        kb.promote_verified_skill_to_main(
            embodiment_id="trax-mujoco-so101-sim",
            evidence_source="simulator",
            mcp_tools_sha256="1234567890abcdef",
            task_id="pick_green_and_place_zone",
            task_instruction="Pick green_cylinder",
            policy_source=DEFECTIVE_V1_POLICY,
            verify_result={"passed": True},
            human_interventions=1,
        )

    # Compile revised skill v2 from the recorded HITL CorrectionRecord and verify unaided across moved layouts + control
    captured_prompts: list[str] = []

    def _mock_compiler_llm(prompt: str) -> dict[str, str]:
        captured_prompts.append(prompt)
        return {
            "provider": "mock_offline_compiler",
            "model": "test-compiler-v1",
            "raw_output": f"```python\n{REVISED_V2_OBJECT_CENTRIC_POLICY}\n```",
            "source": REVISED_V2_OBJECT_CENTRIC_POLICY,
        }

    engine = SiraAgentEngine(tmp_path, mcp_factory, llm_fn=_mock_compiler_llm)
    def reject_live_reset(*args, **kwargs):
        pytest.fail("Offline correction replay reset the execution workcell")

    with monkeypatch.context() as patch:
        patch.setattr(driver, "low_level_reset_task", reject_live_reset)
        # A policy depending on privileged `params['seed']` can never pass a Stage-2-equivalent unaided trial,
        # so the correction must stay open (privilege-free params are enforced before any promotion).
        overfit = REVISED_V2_OBJECT_CENTRIC_POLICY.replace(
            "def run_policy(mcp, params):", "def run_policy(mcp, params):\n    if params.get('seed') not in (0, 1):\n        return {}"
        )
        with monkeypatch.context() as compiler:
            compiler.setattr(engine, "_llm_fn", lambda _: {"provider": "test", "model": "test", "source": overfit,
                                                           "raw_output": overfit})
            rejected = engine.compile_and_verify_from_correction_sync(correction_id=res["correction_id"])
            assert not any(t["passed_unaided"] for t in rejected["trials"])
            assert not rejected["resolved"]
            assert rejected["promotion"] is None and not engine.corrections.get(res["correction_id"]).resolved
        compile_report = engine.compile_and_verify_from_correction_sync(
            correction_id=res["correction_id"],
            verify_seeds=(0, 1),
            control_tasks=("pick_and_place_zone",),
        )

    # Verify the compiler prompt included the exact HITL correction record & generalization rule
    assert len(captured_prompts) == 1
    assert "HUMAN-IN-THE-LOOP OPERATOR CORRECTIONS" in captured_prompts[0]
    assert "red_cylinder" in captured_prompts[0]
    assert "green_cylinder" in captured_prompts[0]

    # Verify all 3 unaided trials passed with 0 human interventions and 0 online LLM calls!
    assert compile_report["ok"] is True
    assert compile_report["resolved"] is True
    assert compile_report["human_interventions"] == 0
    assert compile_report["online_llm_calls_during_replay"] == 0
    assert compile_report["holdout"]["passed_unaided"]
    assert compile_report["holdout"]["seed"] not in (0, 1)
    assert compile_report["holdout"]["candidate_sha256"] == compile_report["candidate_sha256"]
    assert len(compile_report["trials"]) == 3
    by_role = {(t["role"], t["task_id"], t["seed"]): t for t in compile_report["trials"]}
    assert by_role[("target_layout_seed", "pick_green_and_place_zone", 0)]["passed_unaided"] is True
    assert by_role[("moved_objects_seed", "pick_green_and_place_zone", 1)]["passed_unaided"] is True
    assert by_role[("control_preserved_pick", "pick_and_place_zone", 0)]["passed_unaided"] is True

    # Confirm seed=0 and seed=1 genuinely moved and swapped the cylinder Y sides in MuJoCo!
    s0 = driver.low_level_reset_task("pick_green_and_place_zone", seed=0)["scene"]["objects"]
    s1 = driver.low_level_reset_task("pick_green_and_place_zone", seed=1)["scene"]["objects"]
    g0_y = next(o["world_m"][1] for o in s0 if o["id"] == "green_cylinder")
    r0_y = next(o["world_m"][1] for o in s0 if o["id"] == "red_cylinder")
    g1_y = next(o["world_m"][1] for o in s1 if o["id"] == "green_cylinder")
    r1_y = next(o["world_m"][1] for o in s1 if o["id"] == "red_cylinder")
    assert (g0_y - r0_y) * (g1_y - r1_y) < 0.0  # Sides swapped!

    # Confirm CorrectionRecord is now marked resolved on disk
    reloaded_rec = CorrectionStore(tmp_path).get(res["correction_id"])
    assert reloaded_rec is not None
    assert reloaded_rec.resolved is True
    assert reloaded_rec.resolved_by_sha256 == compile_report["candidate_sha256"]


def test_manual_drive_takeover_and_handback_resumes_placement_mujoco(tmp_path: Path, shared_so101_driver):
    """Choice 2 (`Drive manually -> Return control`):
    Operator takes over, drives EEF manually over `green_cylinder`, closes gripper, lifts, and
    returns control; SIRA detects held `green_cylinder` and automatically resumes placement onto `target_zone_a`.
    """
    driver = shared_so101_driver
    mcp_factory = _mcp_factory_for(driver)
    hitl = HITLSessionController(tmp_path, driver_getter=lambda: driver, mcp_client_factory=mcp_factory)

    hitl.start_job(
        policy_source=DEFECTIVE_V1_POLICY,
        policy_id="v1_manual_test",
        task_id="pick_green_and_place_zone",
        seed=0,
        pause_before_actuation=True,
    )
    assert hitl.wait_for_state(("operator_control", "failed"), timeout_s=10.0) == "operator_control"

    scene = driver.low_level_get_scene_objects()
    green = next(o for o in scene["objects"] if o["id"] == "green_cylinder")
    gx, gy, _ = green["world_m"]
    table_z = float(scene["table_top_z_m"])

    # Manual teleop steps via governed HITL manual_action API
    assert hitl.execute_manual_action(action="set_gripper", params={"open_ratio": 1.0})["ok"] is True
    assert hitl.execute_manual_action(action="move_ee", params={"x": gx, "y": gy, "z": table_z + 0.15, "steps": 80})["ok"] is True
    assert hitl.execute_manual_action(action="move_ee", params={"x": gx, "y": gy, "z": table_z + 0.052, "steps": 80})["ok"] is True
    close_res = hitl.execute_manual_action(action="set_gripper", params={"open_ratio": 0.0})
    assert close_res["ok"] is True
    assert close_res["grasped_object_id"] == "green_cylinder"
    assert hitl.execute_manual_action(action="jog_ee", params={"dx": 0.0, "dy": 0.0, "dz": 0.11, "steps": 80})["ok"] is True

    # Return control -> SIRA resumes placement and finishes the task!
    hb = hitl.return_control(disposition=DISPOSITION_SKILL_DEFECT)
    assert hb["ok"] is True
    assert hitl.wait_for_state(("completed_assisted", "failed"), timeout_s=20.0) == "completed_assisted"
    res = hitl.get_state()["last_result"]
    assert res["task_passed"] is True
    assert res["human_interventions"] == 1
    rec = hitl.corrections.get(res["correction_id"])
    assert rec is not None
    assert rec.intervention["mode"] == "manual_drive"
    assert rec.post_intervention["resumption_mode"] == "resume_from_grasp"


def test_failure_modes_unconfirmed_takeover_identity_drift_and_unknown_ack_reconciliation(
    tmp_path: Path, shared_so101_driver
):
    """AGENTS.md Rule #10: Test unconfirmed takeover, target identity drift, unknown command reconciliation, and restart."""
    driver = shared_so101_driver
    mcp_factory = _mcp_factory_for(driver)
    hitl = HITLSessionController(tmp_path, driver_getter=lambda: driver, mcp_client_factory=mcp_factory)

    # 1. Unconfirmed host takeover MUST fail closed and block operator actuation
    driver.low_level_reset_task("pick_green_and_place_zone", seed=0)
    driver._simulate_takeover_failure = True
    try:
        ack_fail = hitl.request_takeover(reason="Test stop timeout")
        assert ack_fail["ok"] is False
        assert hitl.get_state()["state"] == "takeover_unconfirmed"
        assert hitl.select_target("green_cylinder")["ok"] is False
        assert hitl.execute_manual_action(action="go_home")["status"] == "takeover_unconfirmed"
    finally:
        driver._simulate_takeover_failure = False
        abt_unconf = hitl.abort_job("reset after unconfirmed takeover test")
        assert abt_unconf["ok"] is False
        assert abt_unconf["status"] == "recovery_required"
        assert hitl.can_start_or_reset()[0] is False
        assert hitl.confirm_recovery()["ok"] is True

    # 2. Target identity/position drift between selection and `Pick up` aborts with zero motion
    driver.low_level_reset_task("pick_green_and_place_zone", seed=0)
    ack_ok = hitl.request_takeover(reason="Test drift")
    assert ack_ok["ok"] is True
    sel = hitl.select_target("green_cylinder")
    assert sel["ok"] is True
    ee_before = list(driver.low_level_get_robot_state()["ee_pos_m"])

    # Perturb green_cylinder by 55 mm (> 25 mm drift limit) after operator highlighted it
    gx, gy = sel["selected_target"]["world_m"][:2]
    with driver._lock:
        driver._set_free_body_pose("obj-cup-b", gx, gy + 0.055, sel["selected_target"]["world_m"][2])
        driver._mj.mj_forward(driver._model, driver._data)

    drift_res = hitl.execute_selected_pick(max_drift_m=0.025)
    assert drift_res["ok"] is False
    assert drift_res["status"] == "target_identity_drift"
    assert hitl.get_state()["selected_target"] is None  # Cleared so operator must re-select!
    ee_after = list(driver.low_level_get_robot_state()["ee_pos_m"])
    assert sum((a - b) ** 2 for a, b in zip(ee_after, ee_before)) ** 0.5 < 0.001  # Zero robot motion (<1mm float forward)!

    # 3. Unknown non-idempotent command receipt blocks both operator pick and handback until reconciled
    driver._simulate_station_timeout = True
    unk = driver.low_level_activate_workstation("station-unk-42", _caller_authority="operator")
    assert unk["receipt"] == "unknown"

    blocked_hb = hitl.return_control()
    assert blocked_hb["ok"] is False
    assert blocked_hb["status"] == "handback_blocked_unreconciled"
    assert hitl.get_state()["state"] == "operator_control"

    # Reconcile via query_command_status -> handback now succeeds!
    rec_act = hitl.execute_manual_action(action="reconcile_command", params={"command_id": "station-unk-42"})
    assert rec_act["ok"] is True
    hb_ok = hitl.return_control(disposition=DISPOSITION_ORDER_OVERRIDE)
    assert hb_ok["ok"] is True

    # 4. Restart durability: reload stores from disk in fresh instances
    reloaded_store = CorrectionStore(tmp_path)
    assert len(reloaded_store.list_records()) >= 1
    reloaded_reg = RegressionSuite(tmp_path / "runtime" / "regression_suite.json")
    assert isinstance(reloaded_reg.cases, list)


def test_three_way_disposition_order_override_and_ambiguous_clarification(tmp_path: Path, shared_so101_driver):
    """Verify `order_override` stays scoped to the order, while `clarification_needed` learns to ask."""
    driver = shared_so101_driver
    mcp_factory = _mcp_factory_for(driver)
    hitl = HITLSessionController(tmp_path, driver_getter=lambda: driver, mcp_client_factory=mcp_factory)

    # Case A: Order-only preference override -> NO regression case minted, NO prompt defect block
    driver.low_level_reset_task("pick_green_and_place_zone", seed=0)
    assert hitl.request_takeover(reason="Customer asked for red cup on this order")["ok"] is True
    assert hitl.select_target("red_cylinder")["ok"] is True
    assert hitl.execute_selected_pick()["ok"] is True
    hb_order = hitl.return_control(disposition=DISPOSITION_ORDER_OVERRIDE, operator_note="One-off customer swap")
    assert hb_order["ok"] is True
    assert len(hitl.regression_suite.cases) == 0
    assert hitl.corrections.render_prompt_corrections_block(embodiment_id="trax-mujoco-so101-sim") == ""

    # Case B: Unobservable distinction (`pick_ambiguous_cylinder`) -> auto-classifies `clarification_needed` & emits ClarificationRequest
    driver.low_level_reset_task("pick_ambiguous_cylinder", seed=0)
    assert hitl.request_takeover(reason="Identical unlabeled cylinders")["ok"] is True
    assert hitl.select_target("cylinder_b")["ok"] is True
    assert hitl.execute_selected_pick()["ok"] is True
    hb_amb = hitl.return_control()  # Disposition omitted -> auto-detects unobservable distinction!
    assert hb_amb["ok"] is True
    amb_rec = hitl.corrections.get(hb_amb["correction_id"])
    assert amb_rec is not None
    assert amb_rec.disposition == DISPOSITION_CLARIFICATION_NEEDED
    assert amb_rec.clarification_request is not None
    assert amb_rec.clarification_request["authoritative_scene_state"] is False

    # A skill that only asks cannot resolve the recorded intervention.
    engine = SiraAgentEngine(
        tmp_path,
        mcp_factory,
        llm_fn=lambda p: {
            "provider": "mock",
            "model": "mock",
            "raw_output": f"```python\n{CLARIFYING_POLICY}\n```",
            "source": CLARIFYING_POLICY,
        },
    )
    rep = engine.compile_and_verify_from_correction_sync(correction_id=amb_rec.correction_id, verify_seeds=(0,))
    assert rep["ok"] is False
    assert rep["resolved"] is False
    assert not engine.corrections.get(amb_rec.correction_id).resolved


def test_http_host_and_console_execution_endpoints(tmp_path: Path):
    """Verify remote `HttpHostDriver` <-> `StandaloneSimHostApp` takeover endpoints and `SiraUIApp` `/api/execution/*`."""
    from sira_console.server import SiraUIApp, ui_get, ui_post

    base_cfg = SceneConfig.from_file("examples/single_cup_coffee_config.json")
    fixture_drv = FixtureHostDriver(base_cfg)
    sim_app = StandaloneSimHostApp(fixture_drv)
    srv = create_sim_host_server(sim_app, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        cfg_d = base_cfg.to_dict()
        cfg_d["host"]["base_url"] = f"http://127.0.0.1:{port}"
        cfg_d["host"]["evaluator_base_url"] = f"http://127.0.0.1:{port}"
        http_drv = HttpHostDriver(SceneConfig.from_dict(cfg_d))

        # Test HTTP takeover -> pick -> place -> return_control roundtrip
        ack = http_drv.request_takeover(takeover_id="tk-http-1", reason="HTTP test")
        assert ack["ok"] is True
        assert http_drv.get_control_authority()["control_owner"] == "operator"
        pick = http_drv.operator_pick_object(takeover_id="tk-http-1", object_id="obj-cup-a", command_id="c1")
        assert pick["ok"] is True
        assert pick["verified_hold"] is True
        place = http_drv.operator_place_object(takeover_id="tk-http-1", zone_id="station_pad", command_id="c2")
        assert place["ok"] is True
        assert place["verified_placement"] is True
        ret = http_drv.return_control(takeover_id="tk-http-1")
        assert ret["ok"] is True
        assert http_drv.get_control_authority()["control_owner"] == "policy"

        # Test HTTP `/takeover/interference` GET + POST roundtrip
        interf_post = http_drv.apply_physical_interference(
            kind="obstruct_zone",
            params={"zone_id": "station_pad"},
        )
        assert interf_post["ok"] is True
        interf_get = http_drv.get_environment_interference_state()
        assert any(ev["kind"] == "zone_obstruction" for ev in interf_get["events"])
        assert http_drv.apply_physical_interference(kind="human_clear_zone", params={"zone_id": "station_pad"})["ok"] is True
        assert http_drv.apply_physical_interference(kind="reset_disturbances", params={})["ok"] is True

        # Test Console `/sira/execution` SPA route and `/api/execution/*` JSON endpoints
        ui_app = SiraUIApp(SceneConfig.from_dict(cfg_d), fixture_drv, tmp_path / "ui_ws")
        try:
            page_res = ui_get(ui_app, "/sira/execution", {})
            assert page_res.status == 200
            st_res = ui_get(ui_app, "/sira/api/execution/state", {})
            assert st_res.status == 200
            st_json = json.loads(st_res.body.decode("utf-8"))
            assert st_json["state"] == "idle"

            tk_res = ui_post(ui_app, "/sira/api/execution/takeover", json.dumps({"reason": "UI button"}).encode("utf-8"))
            assert json.loads(tk_res.body.decode("utf-8"))["ok"] is True
            sel_res = ui_post(ui_app, "/sira/api/execution/select_target", json.dumps({"object_id": "obj-cup-a"}).encode("utf-8"))
            assert json.loads(sel_res.body.decode("utf-8"))["ok"] is True
            pk_res = ui_post(ui_app, "/sira/api/execution/pick_selected", b"{}")
            assert json.loads(pk_res.body.decode("utf-8"))["verified_hold"] is True
            zs_res = ui_post(ui_app, "/sira/api/execution/select_zone", json.dumps({"zone_id": "target_zone_a"}).encode("utf-8"))
            assert json.loads(zs_res.body.decode("utf-8"))["ok"] is True
            pl_res = ui_post(ui_app, "/sira/api/execution/place_selected", b"{}")
            assert json.loads(pl_res.body.decode("utf-8"))["verified_placement"] is True
            hb_res = ui_post(
                ui_app,
                "/sira/api/execution/return_control",
                json.dumps({"disposition": "order_override"}).encode("utf-8"),
            )
            assert json.loads(hb_res.body.decode("utf-8"))["ok"] is True
        finally:
            ui_app.close()
    finally:
        srv.shutdown()
        srv.server_close()


DEFECTIVE_STATION_WRONG_PICK_POLICY = """def pick_and_place(mcp, obj, zone, table_z):
    ox, oy = obj["world_m"][0], obj["world_m"][1]
    zx, zy = zone[0], zone[1]
    mcp.set_gripper(open_ratio=1.0)
    mcp.move_ee(x=ox, y=oy, z=table_z + 0.155, steps=80)
    mcp.move_ee(x=ox, y=oy, z=table_z + 0.052, steps=80)
    mcp.set_gripper(open_ratio=0.0)
    mcp.move_ee(x=ox, y=oy, z=table_z + 0.16, steps=80)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.155, steps=80)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.155, steps=80)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.048, steps=80)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.048, steps=80)
    mcp.set_gripper(open_ratio=1.0)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.16, steps=80)

def run_policy(mcp, params):
    scene = mcp.get_scene_objects()
    objs = scene.get("objects") or []
    # Defect: picks brown_block (objs[-1]) instead of red_cylinder!
    target = objs[-1]
    zone = (scene.get("zones") or {}).get("station_pad") or [0.25, 0.0, 1.0]
    table_z = scene.get("table_top_z_m") or 1.0
    pick_and_place(mcp, target, zone, table_z)
    act = mcp.activate_workstation(command_id="station-hitl-cmd-1")
    if act.get("receipt") == "unknown":
        mcp.query_command_status(command_id="station-hitl-cmd-1")
    mcp.go_home()
    return {"status": "completed"}
"""


DEFECTIVE_STATION_WRONG_ZONE_POLICY = """def pick_and_place(mcp, obj, zone, table_z):
    ox, oy = obj["world_m"][0], obj["world_m"][1]
    zx, zy = zone[0], zone[1]
    mcp.set_gripper(open_ratio=1.0)
    mcp.move_ee(x=ox, y=oy, z=table_z + 0.155, steps=80)
    mcp.move_ee(x=ox, y=oy, z=table_z + 0.052, steps=80)
    mcp.set_gripper(open_ratio=0.0)
    mcp.move_ee(x=ox, y=oy, z=table_z + 0.16, steps=80)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.155, steps=80)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.048, steps=80)
    mcp.set_gripper(open_ratio=1.0)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.16, steps=80)

def run_policy(mcp, params):
    scene = mcp.get_scene_objects()
    objs = scene.get("objects") or []
    target = next((o for o in objs if o.get("id") == "red_cylinder"), objs[0])
    # Defect: places onto target_zone_a instead of station_pad before activating workstation!
    zone = (scene.get("zones") or {}).get("target_zone_a")
    table_z = scene.get("table_top_z_m") or 1.0
    pick_and_place(mcp, target, zone, table_z)
    act = mcp.activate_workstation(command_id="station-zone-cmd-1")
    if act.get("receipt") == "unknown":
        mcp.query_command_status(command_id="station-zone-cmd-1")
    mcp.go_home()
    return {"status": "completed"}
"""


EXPLICIT_RESUME_HOOK_POLICY = """def run_policy(mcp, params):
    scene = mcp.get_scene_objects()
    objs = scene.get("objects") or []
    bad = objs[-1]
    table_z = scene.get("table_top_z_m") or 1.0
    mcp.set_gripper(open_ratio=1.0)
    mcp.move_ee(x=bad["world_m"][0], y=bad["world_m"][1], z=table_z + 0.155, steps=80)
    return {"status": "completed"}

def resume_policy(mcp, params):
    resume = params.get("hitl_resume") or {}
    scene = mcp.get_scene_objects()
    robot = mcp.get_robot_state()
    table_z = scene.get("table_top_z_m") or 1.0
    zone_name = resume.get("destination_zone") or "station_pad"
    zx, zy, _ = scene["zones"][zone_name]
    if robot.get("grasped_object_id"):
        mcp.move_ee(x=zx, y=zy, z=table_z + 0.155, steps=80)
        mcp.move_ee(x=zx, y=zy, z=table_z + 0.155, steps=80)
        mcp.move_ee(x=zx, y=zy, z=table_z + 0.048, steps=80)
        mcp.move_ee(x=zx, y=zy, z=table_z + 0.048, steps=80)
        mcp.set_gripper(open_ratio=1.0)
        mcp.move_ee(x=zx, y=zy, z=table_z + 0.16, steps=80)
    if "activate_workstation" not in (resume.get("committed_non_idempotent_tools") or []):
        act = mcp.activate_workstation(command_id="resume-hook-station-1")
        if act.get("receipt") == "unknown":
            mcp.query_command_status(command_id="resume-hook-station-1")
    mcp.go_home()
    return {"status": "resumed_via_hook", "zone": zone_name}
"""


BIDIRECTIONAL_CLARIFYING_POLICY = """def pick_and_place(mcp, obj, zone, table_z):
    ox, oy = obj["world_m"][0], obj["world_m"][1]
    zx, zy = zone[0], zone[1]
    mcp.set_gripper(open_ratio=1.0)
    mcp.move_ee(x=ox, y=oy, z=table_z + 0.155, steps=80)
    mcp.move_ee(x=ox, y=oy, z=table_z + 0.052, steps=80)
    mcp.set_gripper(open_ratio=0.0)
    mcp.move_ee(x=ox, y=oy, z=table_z + 0.16, steps=80)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.16, steps=80)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.055, steps=80)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.055, steps=80)
    mcp.set_gripper(open_ratio=1.0)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.16, steps=80)
    mcp.go_home()

def run_policy(mcp, params):
    scene = mcp.get_scene_objects()
    objs = scene.get("objects") or []
    clar = params.get("operator_clarification") or {}
    confirmed_id = clar.get("confirmed_target_id") or params.get("target_object_id")
    candidates = [o.get("id") for o in objs if o.get("observable_ambiguous")]
    if not confirmed_id and (scene.get("ambiguous_targets") or len(candidates) >= 2):
        return {
            "status": "clarification_required",
            "reason": "unobservable_target_distinction",
            "question": "Two visually identical cylinders are present; select cylinder_a or cylinder_b.",
            "candidates": candidates,
        }
    target = next((o for o in objs if o.get("id") == confirmed_id), objs[0])
    zone = (scene.get("zones") or {}).get("target_zone_a")
    table_z = scene.get("table_top_z_m") or 1.0
    pick_and_place(mcp, target, zone, table_z)
    return {"status": "completed", "picked": target.get("id")}
"""


def test_multistage_resumption_modes_wrong_zone_and_inplace_drift_mujoco(tmp_path: Path, shared_so101_driver):
    """ADR 0005: Verify AST post-stage continuation, zone placement (`operator_place_object`),
    explicit `resume_policy` hook, and `continue_paused_call` drift protection on MuJoCo SO-101.
    """
    driver = shared_so101_driver
    mcp_factory = _mcp_factory_for(driver)
    hitl = HITLSessionController(tmp_path, driver_getter=lambda: driver, mcp_client_factory=mcp_factory)

    # 1. Pure inspection pause + `continue_paused_call`: 0 operator actions -> continues in-place with 0 interventions!
    hitl.start_job(
        policy_source=DEFECTIVE_V1_POLICY,
        policy_id="v1_inspect_continue",
        task_id="pick_and_place_zone",
        seed=0,
        pause_before_actuation=True,
    )
    assert hitl.wait_for_state(("operator_control", "failed"), timeout_s=10.0) == "operator_control"

    hb_step1 = hitl.return_control()
    assert hb_step1["ok"] is True
    assert hb_step1["resumption_mode"] == "continue_paused_call"
    assert hitl.wait_for_state(("completed_unassisted", "failed"), timeout_s=20.0) == "completed_unassisted"
    assert hitl.get_state()["last_result"]["human_interventions"] == 0

    # Also explicitly verify `resumption_blocked_scene_drift` when target moves while paused at `move_ee`
    hitl.start_job(
        policy_source=DEFECTIVE_V1_POLICY,
        policy_id="v1_drift_block",
        task_id="pick_and_place_zone",
        seed=0,
        step_delay_ms=400,
    )
    for _ in range(60):
        prop = hitl.get_state().get("pending_proposal")
        if prop and prop.get("tool") == "move_ee":
            break
        threading.Event().wait(0.05)
    assert hitl.request_takeover(reason="Inspect move_ee")["ok"] is True
    s_mov = driver.low_level_get_scene_objects()
    r_mov = next(o for o in s_mov["objects"] if o["id"] == "red_cylinder")
    with driver._lock:
        driver._set_free_body_pose("obj-cup-a", r_mov["world_m"][0], r_mov["world_m"][1] + 0.05, r_mov["world_m"][2])
        driver._mj.mj_forward(driver._model, driver._data)
    drift_block = hitl.return_control(resumption_mode="continue_paused_call", max_drift_m=0.025)
    assert drift_block["ok"] is False
    assert drift_block["status"] == "resumption_blocked_scene_drift"
    assert hitl.get_state()["state"] == "operator_control"
    hitl.abort_job("clean up drift block test")

    # 2. Multi-stage `place_and_activate_station` (Wrong Pick -> `ast_post_stage_continuation` + lost-ACK reconciliation)
    driver._simulate_station_timeout = True
    try:
        hitl.start_job(
            policy_source=DEFECTIVE_STATION_WRONG_PICK_POLICY,
            policy_id="v1_station_wrong_pick",
            task_id="place_and_activate_station",
            seed=0,
            step_delay_ms=400,
        )
        for _ in range(60):
            prop = hitl.get_state().get("pending_proposal")
            if prop and prop.get("tool") == "move_ee":
                break
            threading.Event().wait(0.05)
        assert hitl.get_state()["pending_proposal"]["inferred_target_id"] == "brown_block"
        assert hitl.request_takeover(reason="Reached for brown_block instead of red_cylinder")["ok"] is True
        assert hitl.select_target("red_cylinder")["ok"] is True
        assert hitl.execute_selected_pick()["verified_hold"] is True

        hb_st = hitl.return_control(disposition=DISPOSITION_SKILL_DEFECT)
        assert hb_st["ok"] is True
        assert hb_st["resumption_mode"] == "ast_post_stage_continuation"
        assert hitl.wait_for_state(("completed_assisted", "failed"), timeout_s=25.0) == "completed_assisted"

        st_res = hitl.get_state()["last_result"]
        assert st_res["task_passed"] is True
        assert st_res["verify_result"]["metrics"]["workstation_activations"] == 1
        assert st_res["verify_result"]["metrics"]["duplicate_actuation"] is False
        assert "activate_workstation" in st_res["methods"]
        assert "query_command_status" in st_res["methods"]
    finally:
        driver._simulate_station_timeout = False

    # 3. Wrong Zone Placement while already holding `red_cylinder` (`Select zone -> Place held` + post-placement continuation)
    hitl.start_job(
        policy_source=DEFECTIVE_STATION_WRONG_ZONE_POLICY,
        policy_id="v1_station_wrong_zone",
        task_id="place_and_activate_station",
        seed=0,
        step_delay_ms=350,
    )
    zone_prop = None
    for _ in range(120):
        st = hitl.get_state()
        prop = st.get("pending_proposal")
        if prop and prop.get("inferred_zone_id") == "target_zone_a":
            zone_prop = prop
            break
        threading.Event().wait(0.05)
    assert zone_prop is not None
    assert hitl.request_takeover(reason="Policy headed to target_zone_a instead of station_pad")["ok"] is True
    assert hitl.get_state()["grasped_object_id"] == "red_cylinder"

    z_sel = hitl.select_zone("station_pad")
    assert z_sel["ok"] is True
    pl_ok = hitl.execute_selected_place()
    assert pl_ok["ok"] is True
    assert pl_ok["verified_placement"] is True

    hb_zone = hitl.return_control(disposition=DISPOSITION_SKILL_DEFECT)
    assert hb_zone["ok"] is True
    assert hb_zone["resumption_mode"] == "ast_post_stage_continuation"
    assert hitl.wait_for_state(("completed_assisted", "failed"), timeout_s=20.0) == "completed_assisted"
    z_res = hitl.get_state()["last_result"]
    assert z_res["task_passed"] is True
    assert z_res["verify_result"]["metrics"]["workstation_activations"] == 1
    z_rec = hitl.corrections.get(z_res["correction_id"])
    assert z_rec is not None
    assert z_rec.pre_intervention["proposed_call"]["inferred_zone_id"] == "target_zone_a"
    assert z_rec.intervention["selected_zone_id"] == "station_pad"

    # 4. Explicit `def resume_policy(mcp, params):` hook (`policy_resume_hook`)
    hitl.start_job(
        policy_source=EXPLICIT_RESUME_HOOK_POLICY,
        policy_id="v1_explicit_hook",
        task_id="place_and_activate_station",
        seed=0,
        step_delay_ms=400,
    )
    for _ in range(60):
        prop = hitl.get_state().get("pending_proposal")
        if prop and prop.get("tool") == "move_ee":
            break
        threading.Event().wait(0.05)
    assert hitl.request_takeover(reason="Test resume_policy hook")["ok"] is True
    assert hitl.select_target("red_cylinder")["ok"] is True
    assert hitl.execute_selected_pick()["verified_hold"] is True
    hb_hook = hitl.return_control(disposition=DISPOSITION_SKILL_DEFECT)
    assert hb_hook["ok"] is True
    assert hb_hook["resumption_mode"] == "policy_resume_hook"
    assert hitl.wait_for_state(("completed_assisted", "failed"), timeout_s=25.0) == "completed_assisted"
    assert hitl.get_state()["last_result"]["task_passed"] is True


def test_live_policy_clarification_pause_drift_restart_and_bidirectional_compile_mujoco(
    tmp_path: Path, shared_so101_driver
):
    """ADR 0005: Verify live `awaiting_clarification` pause, candidate drift rejection,
    controller restart recovery, and bidirectional `clarification_needed` offline distillation.
    """
    driver = shared_so101_driver
    mcp_factory = _mcp_factory_for(driver)
    ws_dir = tmp_path / "clar_ws"
    hitl = HITLSessionController(ws_dir, driver_getter=lambda: driver, mcp_client_factory=mcp_factory)

    # 1. Start bidirectional clarifying skill on ambiguous scene -> enters `awaiting_clarification` (does NOT fail!)
    hitl.start_job(
        policy_source=BIDIRECTIONAL_CLARIFYING_POLICY,
        policy_id="v2_clarifying_skill",
        task_id="pick_ambiguous_cylinder",
        seed=0,
    )
    assert hitl.wait_for_state(("awaiting_clarification", "failed"), timeout_s=10.0) == "awaiting_clarification"
    st_clar = hitl.get_state()
    pending_clar = st_clar["pending_clarification"]
    assert pending_clar is not None
    assert pending_clar["authoritative_scene_state"] is False
    assert set(pending_clar["options"]) == {"cylinder_a", "cylinder_b"}

    # 2. Candidate position drift while awaiting clarification MUST block with zero robot motion & refresh snapshot
    with driver._lock:
        driver._mj.mj_forward(driver._model, driver._data)
    ee_before = list(driver.low_level_get_robot_state()["ee_pos_m"])
    cand_b = next(c for c in pending_clar["candidate_details"] if c["id"] == "cylinder_b")
    bx, by, bz = cand_b["world_m"]
    with driver._lock:
        driver._set_free_body_pose("obj-cup-b", bx, by + 0.045, bz)
        driver._mj.mj_forward(driver._model, driver._data)

    drift_clar = hitl.resolve_clarification(selected_option="cylinder_b", max_drift_m=0.025)
    assert drift_clar["ok"] is False
    assert drift_clar["status"] == "target_identity_drift"
    assert hitl.get_state()["state"] == "awaiting_clarification"
    ee_after = list(driver.low_level_get_robot_state()["ee_pos_m"])
    assert sum((a - b) ** 2 for a, b in zip(ee_after, ee_before)) ** 0.5 < 0.001

    # Restore cylinder_b within workspace bounds, refresh candidate snapshot, then confirm & complete!
    with driver._lock:
        driver._set_free_body_pose("obj-cup-b", bx, by, bz)
        driver._mj.mj_forward(driver._model, driver._data)
    refresh_back = hitl.resolve_clarification(selected_option="cylinder_b", max_drift_m=0.025)
    assert refresh_back["status"] == "target_identity_drift"
    stale_after_drift = hitl.resolve_clarification(selected_option="cylinder_b", candidate_revision=1, max_drift_m=0.025)
    assert stale_after_drift["status"] == "stale_clarification_revision"
    refreshed_rev = hitl.get_state()["pending_clarification"]["candidate_revision"]
    assert refreshed_rev >= 3
    ok_clar = hitl.resolve_clarification(
        selected_option="cylinder_b",
        candidate_revision=refreshed_rev,
        max_drift_m=0.025,
    )
    assert ok_clar["ok"] is True
    assert hitl.wait_for_state(("completed_with_clarification", "failed"), timeout_s=25.0) == "completed_with_clarification"
    done_clar = hitl.get_state()["last_result"]
    assert done_clar["task_passed"] is True
    assert done_clar["human_interventions"] == 0
    assert done_clar["clarification_resolutions"] == 1
    assert done_clar["verify_result"]["metrics"]["placed_id"] == "cylinder_b"

    # 3. Controller restart recovery while paused in `awaiting_clarification` (`pending_clarification.json`)
    ws_restart = tmp_path / "clar_restart_ws"
    hitl_first = HITLSessionController(ws_restart, driver_getter=lambda: driver, mcp_client_factory=mcp_factory)
    hitl_first.start_job(
        policy_source=BIDIRECTIONAL_CLARIFYING_POLICY,
        policy_id="v2_clarifying_restart",
        task_id="pick_ambiguous_cylinder",
        seed=0,
    )
    assert hitl_first.wait_for_state(("awaiting_clarification", "failed"), timeout_s=10.0) == "awaiting_clarification"
    assert (ws_restart / "runtime" / "pending_clarification.json").is_file()

    # Simulate process restart: instantiate a brand-new controller over `ws_restart` while worker_1 is abandoned
    hitl_reloaded = HITLSessionController(ws_restart, driver_getter=lambda: driver, mcp_client_factory=mcp_factory)
    assert hitl_reloaded.get_state()["state"] == "awaiting_clarification"
    res_reloaded = hitl_reloaded.resolve_clarification(selected_option="cylinder_a", max_drift_m=0.025)
    assert res_reloaded["ok"] is True
    assert hitl_reloaded.wait_for_state(("completed_with_clarification", "failed"), timeout_s=25.0) == "completed_with_clarification"
    assert hitl_reloaded.get_state()["last_result"]["verify_result"]["metrics"]["placed_id"] == "cylinder_a"
    assert not (ws_restart / "runtime" / "pending_clarification.json").exists()
    hitl_first.abort_job("cleanup old test thread")

    # 4. Bidirectional `clarification_needed` offline distillation verifies BOTH Phase 1 (ask) & Phase 2 (execute confirmed)
    ws_comp = tmp_path / "clar_compile_ws"
    hitl_comp = HITLSessionController(ws_comp, driver_getter=lambda: driver, mcp_client_factory=mcp_factory)
    driver.low_level_reset_task("pick_ambiguous_cylinder", seed=0)
    assert hitl_comp.request_takeover(reason="Ambiguous cylinders")["ok"] is True
    assert hitl_comp.select_target("cylinder_b")["ok"] is True
    assert hitl_comp.execute_selected_pick()["ok"] is True
    hb_c = hitl_comp.return_control()
    assert hb_c["ok"] is True

    engine = SiraAgentEngine(
        ws_comp,
        mcp_factory,
        llm_fn=lambda p: {
            "provider": "mock",
            "model": "mock",
            "raw_output": f"```python\n{BIDIRECTIONAL_CLARIFYING_POLICY}\n```",
            "source": BIDIRECTIONAL_CLARIFYING_POLICY,
        },
    )
    comp_rep = engine.compile_and_verify_from_correction_sync(correction_id=hb_c["correction_id"], verify_seeds=(0, 1))
    assert comp_rep["ok"] is True
    assert comp_rep["resolved"] is True
    assert len(comp_rep["trials"]) == 2
    assert all(
        t["verify_result"]["metrics"].get("clarification_resumption_verified") is True
        for t in comp_rep["trials"]
    )


STATE_GUARDED_STATION_POLICY = """def run_policy(mcp, params):
    robot = mcp.get_robot_state()
    scene = mcp.get_scene_objects()
    table_z = scene.get("table_top_z_m") or 1.0
    if robot.get("grasped_object_id") is None:
        # Defect when unassisted: targets brown_block instead of red_cylinder
        bad = (scene.get("objects") or [])[-1]
        mcp.set_gripper(open_ratio=1.0)
        mcp.move_ee(x=bad["world_m"][0], y=bad["world_m"][1], z=table_z + 0.155, steps=80)
        mcp.move_ee(x=bad["world_m"][0], y=bad["world_m"][1], z=table_z + 0.052, steps=80)
        mcp.set_gripper(open_ratio=0.0)
        mcp.move_ee(x=bad["world_m"][0], y=bad["world_m"][1], z=table_z + 0.16, steps=80)
    zx, zy, _ = scene["zones"]["station_pad"]
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.155, steps=80)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.155, steps=80)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.048, steps=80)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.048, steps=80)
    mcp.set_gripper(open_ratio=1.0)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.16, steps=80)
    act = mcp.activate_workstation(command_id="stateful-station-1")
    if act.get("receipt") == "unknown":
        mcp.query_command_status(command_id="stateful-station-1")
    mcp.go_home()
    return {"status": "completed"}
"""


INTERACTIVE_TOOL_CLARIFICATION_POLICY = """def run_policy(mcp, params):
    obs = mcp.observe_scene()
    cands = [o.get("object_id") for o in (obs.get("objects") or [])]
    ack = mcp.request_operator_confirmation(reason="dual_cup_ambiguity", candidates=cands)
    return {"status": "completed", "confirmed": ack.get("confirmed_target_id")}
"""


def test_stateful_reentry_and_interactive_mcp_confirmation_tool_pause(tmp_path: Path, shared_so101_driver):
    """ADR 0005: Verify `stateful_policy_reentry` on state-guarded skills and mid-call
    `request_operator_confirmation` pause + unreconciled-command block + Console resolution endpoint.
    """
    from sira_console.server import SiraUIApp, ui_post

    # 1. `stateful_policy_reentry` (`if robot.get("grasped_object_id") is None:`) on MuJoCo SO-101
    driver = shared_so101_driver
    mcp_factory = _mcp_factory_for(driver)
    hitl = HITLSessionController(tmp_path / "stateful_ws", driver_getter=lambda: driver, mcp_client_factory=mcp_factory)
    hitl.start_job(
        policy_source=STATE_GUARDED_STATION_POLICY,
        policy_id="stateful_v1",
        task_id="place_and_activate_station",
        seed=0,
        step_delay_ms=400,
    )
    for _ in range(60):
        prop = hitl.get_state().get("pending_proposal")
        if prop and prop.get("tool") == "move_ee":
            break
        threading.Event().wait(0.05)
    assert hitl.request_takeover(reason="Fix target for state-guarded policy")["ok"] is True
    assert hitl.select_target("red_cylinder")["ok"] is True
    assert hitl.execute_selected_pick()["verified_hold"] is True
    hb = hitl.return_control(disposition=DISPOSITION_SKILL_DEFECT)
    assert hb["ok"] is True
    assert hb["resumption_mode"] == "stateful_policy_reentry"
    assert hitl.wait_for_state(("completed_assisted", "failed"), timeout_s=25.0) == "completed_assisted"
    assert hitl.get_state()["last_result"]["task_passed"] is True
    assert hitl.get_state()["last_result"]["verify_result"]["metrics"]["workstation_activations"] == 1

    # 2. Interactive mid-call `mcp.request_operator_confirmation` + `clarification_blocked_unreconciled` + Console route
    base_cfg = SceneConfig.from_file("examples/single_cup_coffee_config.json")
    fixture_drv = FixtureHostDriver(base_cfg)
    fixture_drv.reset_scenario({"preset": "sim_dual_cup"})
    ui_app = SiraUIApp(base_cfg, fixture_drv, tmp_path / "ui_clar_ws")
    try:
        ui_app.hitl.start_job(
            policy_source=INTERACTIVE_TOOL_CLARIFICATION_POLICY,
            policy_id="interactive_clar_v1",
            task_id="sim_dual_cup",
            seed=0,
            reset_before_run=False,
        )
        assert ui_app.hitl.wait_for_state(("awaiting_clarification", "failed"), timeout_s=10.0) == "awaiting_clarification"
        assert ui_app.hitl.get_state()["pending_clarification"]["pause_origin"] == "mcp_tool_call"

        # Inject pending unknown command -> `resolve_clarification` MUST refuse until reconciled!
        fixture_drv._state["pending_unknown_commands"] = ["brew-unk-99"]
        blocked = ui_post(
            ui_app,
            "/sira/api/execution/resolve_clarification",
            json.dumps({"selected_option": "obj-cup-b"}).encode("utf-8"),
        )
        blocked_json = json.loads(blocked.body.decode("utf-8"))
        assert blocked_json["ok"] is False
        assert blocked_json["status"] == "clarification_blocked_unreconciled"

        # Clear pending unknown -> `resolve_clarification` unblocks the waiting Python stack frame directly!
        fixture_drv._state["pending_unknown_commands"] = []
        ok_res = ui_post(
            ui_app,
            "/sira/api/execution/resolve_clarification",
            json.dumps({"selected_option": "obj-cup-b"}).encode("utf-8"),
        )
        assert json.loads(ok_res.body.decode("utf-8"))["ok"] is True
        assert ui_app.hitl.wait_for_state(("completed_with_clarification", "failed"), timeout_s=10.0) in (
            "completed_with_clarification",
            "failed",
        )
        last_ret = ui_app.hitl.get_state()["last_result"]["return_value"]
        assert last_ret == {"status": "completed", "confirmed": "obj-cup-b"}
    finally:
        ui_app.close()


CLOSED_LOOP_RESILIENT_POLICY = """def observe_clear_scene(mcp):
    scene = mcp.get_scene_objects()
    for retry_idx in range(3):
        if scene.get("status") != "insufficient_observability":
            return scene
        mcp.go_home()
        scene = mcp.get_scene_objects()
    return scene

def pick_intended_object(objs, instruction):
    want_green = "green" in (instruction or "")
    for o in objs:
        oid = str(o.get("id") or "")
        app = str(o.get("appearance") or "")
        if want_green and ("green" in oid or "green" in app):
            return o
        if (not want_green) and ("red" in oid or "red" in app):
            return o
    return objs[0] if objs else None

def run_policy(mcp, params):
    instruction = str((params or {}).get("instruction") or "")
    zone_name = "station_pad" if "station_pad" in instruction else "target_zone_a"

    for cycle in range(4):
        scene = observe_clear_scene(mcp)
        if scene.get("status") == "insufficient_observability":
            return {
                "status": "paused_for_operator",
                "reason": "persistent_camera_occlusion",
                "required_kind": "environment_clearance",
                "candidates": ["environment_cleared_resume", "abort_and_escalate"],
            }

        table_z = float(scene.get("table_top_z_m") or 1.0)
        zones = scene.get("zones") or {}
        z_xyz = zones.get(zone_name) or [0.38, -0.17, table_z]
        zx, zy = float(z_xyz[0]), float(z_xyz[1])

        robot = mcp.get_robot_state()
        held = robot.get("grasped_object_id")
        occ = (scene.get("occupied_zones") or {}).get(zone_name) or []
        blocking = [oid for oid in occ if oid != held]
        if blocking:
            return {
                "status": "paused_for_operator",
                "reason": "destination_zone_obstructed",
                "required_kind": "environment_clearance",
                "zone_id": zone_name,
                "candidates": ["environment_cleared_resume", "abort_and_escalate"],
            }

        if not held:
            objs = scene.get("objects") or []
            target = pick_intended_object(objs, instruction)
            if target is None:
                return {"status": "failed", "reason": "no_target_observed"}
            if target.get("reachable_in_workspace") is False:
                mcp.set_gripper(open_ratio=1.0)
                mcp.go_home()
                return {
                    "status": "paused_for_operator",
                    "reason": "target_out_of_workspace_reach",
                    "required_kind": "environment_clearance",
                    "target_object_id": target.get("id"),
                    "candidates": ["environment_cleared_resume", "abort_and_escalate"],
                }

            ox, oy = float(target["world_m"][0]), float(target["world_m"][1])
            mcp.set_gripper(open_ratio=1.0)
            mcp.move_ee(x=ox, y=oy, z=table_z + 0.155, steps=80)

            # Closed-loop re-observation at hover catches mid-approach bumps & averages sensor noise
            s_re1 = observe_clear_scene(mcp)
            s_re2 = observe_clear_scene(mcp)
            t1 = pick_intended_object(s_re1.get("objects") or [], instruction)
            t2 = pick_intended_object(s_re2.get("objects") or [], instruction)
            if t1 is not None and t2 is not None:
                if t1.get("reachable_in_workspace") is False or t2.get("reachable_in_workspace") is False:
                    mcp.go_home()
                    return {
                        "status": "paused_for_operator",
                        "reason": "target_out_of_workspace_reach",
                        "required_kind": "environment_clearance",
                        "target_object_id": t1.get("id"),
                        "candidates": ["environment_cleared_resume", "abort_and_escalate"],
                    }
                ox = 0.5 * (float(t1["world_m"][0]) + float(t2["world_m"][0]))
                oy = 0.5 * (float(t1["world_m"][1]) + float(t2["world_m"][1]))
                mcp.move_ee(x=ox, y=oy, z=table_z + 0.155, steps=80)

            mcp.move_ee(x=ox, y=oy, z=table_z + 0.050, steps=80)
            mcp.move_ee(x=ox, y=oy, z=table_z + 0.050, steps=80)
            g_res = mcp.set_gripper(open_ratio=0.0)
            lift_res = mcp.move_ee(x=ox, y=oy, z=table_z + 0.16, steps=80)
            held = lift_res.get("grasped_object_id") or g_res.get("grasped_object_id")
            if not held:
                continue

        # Closed-loop transport: verify object is still held after transit before releasing
        tr1 = mcp.move_ee(x=zx, y=zy, z=table_z + 0.16, steps=80)
        if not tr1.get("grasped_object_id"):
            mcp.set_gripper(open_ratio=1.0)
            continue
        tr2 = mcp.move_ee(x=zx, y=zy, z=table_z + 0.052, steps=80)
        if not tr2.get("grasped_object_id"):
            mcp.set_gripper(open_ratio=1.0)
            continue
        mcp.move_ee(x=zx, y=zy, z=table_z + 0.052, steps=80)
        mcp.set_gripper(open_ratio=1.0)
        mcp.move_ee(x=zx, y=zy, z=table_z + 0.16, steps=80)

        if "station_pad" in instruction:
            act = mcp.activate_workstation(command_id="resilient-station-1")
            if act.get("receipt") == "unknown":
                mcp.query_command_status(command_id="resilient-station-1")
        mcp.go_home()
        return {"status": "completed", "placed_object": held, "zone": zone_name, "cycles": cycle + 1}

    return {"status": "failed", "reason": "recovery_budget_exhausted"}
"""


def test_non_ideal_physical_interference_human_clearance_rescan_and_robot_self_correction_mujoco(
    tmp_path: Path, shared_so101_driver
):
    """ADR 0005 §3: Verify full non-ideal physical workcell workflow on MuJoCo SO-101 (`evidence_source="simulator"`):
    1. Open-loop policy fails on mid-approach physical bump; human takeover rescues and auto-classifies `robot_recovery_defect`.
    2. `compile_and_verify_from_correction_sync` distills closed-loop skill and verifies 0-intervention self-correction
       under BOTH `disturbed_bump_and_noise` and `disturbed_slip_and_occlusion` (`0` online LLM calls).
    3. Non-automatable physical exceptions (`destination_zone_obstructed`, `target_out_of_workspace_reach`,
       `persistent_camera_occlusion`) safely pause without collision, block premature resume (`exception_not_cleared`),
       require a fresh perception re-scan after human tabletop clearance (`rescan_required_before_resume`), and complete cleanly.
    """
    from sira.hitl import DISPOSITION_ROBOT_RECOVERY_DEFECT
    from sira_console.server import SiraUIApp, ui_get, ui_post

    driver = shared_so101_driver
    assert driver.evidence_source == "simulator"
    mcp_factory = _mcp_factory_for(driver)
    ws = tmp_path / "non_ideal_physical_ws"
    hitl = HITLSessionController(ws, driver_getter=lambda: driver, mcp_client_factory=mcp_factory)

    try:
        # --- Part 1: Open-loop policy fails under mid-approach external object bump ---
        driver.apply_physical_interference(
            kind="configure_environment",
            params={"sensor_noise": True, "domain_randomization": True, "arm_bump_on_approach": True},
        )
        hitl.start_job(
            policy_source=DEFECTIVE_V1_POLICY,
            policy_id="open_loop_v1",
            task_id="pick_and_place_zone",
            seed=0,
        )
        assert hitl.wait_for_state(("completed_unassisted", "failed"), timeout_s=25.0) == "failed"
        fail_res = hitl.get_state()["last_result"]
        assert fail_res["task_passed"] is False
        env_after_fail = driver.get_environment_interference_state()
        assert any(ev["kind"] == "external_object_bump" for ev in env_after_fail["events"])

        # --- Part 2: Human takeover rescues live mid-run after physical bump -> auto-classifies `robot_recovery_defect` ---
        driver.low_level_reset_task("pick_and_place_zone", seed=0)
        assert driver.get_environment_interference_state()["events"] == []
        hitl.start_job(
            policy_source=DEFECTIVE_V1_POLICY,
            policy_id="open_loop_v1",
            task_id="pick_and_place_zone",
            seed=0,
            reset_before_run=False,
            step_delay_ms=350,
        )
        # Wait until the armed mid-approach bump fires during live policy approach
        for _ in range(60):
            evs = driver.get_environment_interference_state().get("events") or []
            if any(e.get("kind") == "external_object_bump" for e in evs):
                break
            threading.Event().wait(0.05)
        assert hitl.request_takeover(reason="Target bumped during approach; rescuing grasp")["ok"] is True
        assert hitl.select_target("red_cylinder")["ok"] is True
        assert hitl.execute_selected_pick()["verified_hold"] is True
        hb_bump = hitl.return_control()
        assert hb_bump["ok"] is True
        assert hitl.wait_for_state(("completed_assisted", "failed"), timeout_s=25.0) == "completed_assisted"

        corr_id = hitl.get_state()["last_result"]["correction_id"]
        rec_bump = hitl.corrections.get(corr_id)
        assert rec_bump is not None
        assert rec_bump.disposition == DISPOSITION_ROBOT_RECOVERY_DEFECT
        assert rec_bump.evidence_source == "simulator"
        assert any(ev["kind"] == "external_object_bump" for ev in rec_bump.pre_intervention["interference_events"])
        assert rec_bump.resolved is False

        # --- Part 3: Disturbed-replay compilation verifies closed-loop robot self-correction unaided ---
        driver.apply_physical_interference(kind="reset_disturbances", params={})
        engine = SiraAgentEngine(
            ws,
            mcp_factory,
            llm_fn=lambda p: {
                "provider": "mock",
                "model": "mock",
                "raw_output": f"```python\n{CLOSED_LOOP_RESILIENT_POLICY}\n```",
                "source": CLOSED_LOOP_RESILIENT_POLICY,
            },
        )
        dist_report = engine.compile_and_verify_from_correction_sync(
            correction_id=rec_bump.correction_id,
            verify_seeds=(0, 1),
            control_tasks=("pick_green_and_place_zone",),
        )
        assert dist_report["ok"] is True
        assert dist_report["resolved"] is True
        assert dist_report["evidence_source"] == "simulator"
        assert dist_report["human_interventions"] == 0
        assert dist_report["online_llm_calls_during_replay"] == 0
        roles_run = [t["role"] for t in dist_report["trials"]]
        assert "disturbed_bump_and_noise" in roles_run
        assert "disturbed_slip_and_occlusion" in roles_run
        assert all(t["passed_unaided"] is True for t in dist_report["trials"])

        # --- Part 4: Non-automatable zone obstruction + Console clearance + Mandatory Re-Scan Gate ---
        base_cfg = SceneConfig.from_file("examples/single_cup_coffee_config.json")
        ui_app = SiraUIApp(base_cfg, driver, tmp_path / "ui_interference_ws")
        try:
            driver.low_level_reset_task("place_and_activate_station", seed=0)
            obs_post = ui_post(
                ui_app,
                "/sira/api/execution/interference",
                json.dumps({"kind": "obstruct_zone", "params": {"zone_id": "station_pad"}}).encode("utf-8"),
            )
            assert json.loads(obs_post.body.decode("utf-8"))["ok"] is True

            # Verify live execution state exposes `scene_occupied_zones` without fabricating hidden state
            st_before = json.loads(ui_get(ui_app, "/sira/api/execution/state", {}).body.decode("utf-8"))
            assert "brown_block" in (st_before["scene_occupied_zones"].get("station_pad") or [])

            ui_app.hitl.start_job(
                policy_source=CLOSED_LOOP_RESILIENT_POLICY,
                policy_id="resilient_v2",
                task_id="place_and_activate_station",
                seed=0,
                reset_before_run=False,
            )
            assert ui_app.hitl.wait_for_state(("awaiting_clarification", "failed"), timeout_s=15.0) == "awaiting_clarification"
            p_clar = ui_app.hitl.get_state()["pending_clarification"]
            assert p_clar["reason"] == "destination_zone_obstructed"
            assert p_clar["required_kind"] == "environment_clearance"
            assert p_clar["authoritative_scene_state"] is False

            # Premature confirm BEFORE clearing physical obstruction MUST fail with `exception_not_cleared`
            premature_1 = json.loads(
                ui_post(
                    ui_app,
                    "/sira/api/execution/resolve_clarification",
                    json.dumps({"selected_option": "environment_cleared_resume"}).encode("utf-8"),
                ).body.decode("utf-8")
            )
            assert premature_1["ok"] is False
            assert premature_1["status"] == "exception_not_cleared"

            # Human clears zone by hand -> `rescan_required` MUST gate resumption until fresh perception scan
            clear_res = json.loads(
                ui_post(
                    ui_app,
                    "/sira/api/execution/interference",
                    json.dumps({"kind": "human_clear_zone", "params": {"zone_id": "station_pad"}}).encode("utf-8"),
                ).body.decode("utf-8")
            )
            assert clear_res["ok"] is True
            assert clear_res["rescan_required"] is True

            premature_2 = json.loads(
                ui_post(
                    ui_app,
                    "/sira/api/execution/resolve_clarification",
                    json.dumps({"selected_option": "environment_cleared_resume"}).encode("utf-8"),
                ).body.decode("utf-8")
            )
            assert premature_2["ok"] is False
            assert premature_2["status"] == "rescan_required_before_resume"

            # Persistent camera occlusion also blocks `rescan_scene` without leaking hidden poses
            ui_post(
                ui_app,
                "/sira/api/execution/interference",
                json.dumps({"kind": "occlude_camera", "params": {"mode": "persistent", "clear_on_home": False}}).encode("utf-8"),
            )
            occl_scene = driver.low_level_get_scene_objects(_consume_occlusion_poll=False)
            assert occl_scene["status"] == "insufficient_observability"
            assert occl_scene["objects"] == []
            blocked_rescan = json.loads(
                ui_post(ui_app, "/sira/api/execution/rescan_scene", b"{}").body.decode("utf-8")
            )
            assert blocked_rescan["ok"] is False
            assert blocked_rescan["status"] == "insufficient_observability"

            # Human clears camera occlusion -> fresh perception `rescan_scene` unlocks resumption
            ui_post(
                ui_app,
                "/sira/api/execution/interference",
                json.dumps({"kind": "human_clear_occlusion", "params": {}}).encode("utf-8"),
            )
            ok_rescan = json.loads(
                ui_post(ui_app, "/sira/api/execution/rescan_scene", b"{}").body.decode("utf-8")
            )
            assert ok_rescan["ok"] is True
            assert ok_rescan["rescan_required"] is False
            moved_ids = [m["object_id"] for m in ok_rescan["rescan_summary"]["objects_moved"]]
            assert "brown_block" in moved_ids

            # Confirm cleared environment -> robot places red_cylinder on station_pad, activates once, reconciles ACK!
            cur_rev = ui_app.hitl.get_state()["pending_clarification"]["candidate_revision"]
            resume_ok = json.loads(
                ui_post(
                    ui_app,
                    "/sira/api/execution/resolve_clarification",
                    json.dumps({"selected_option": "environment_cleared_resume", "candidate_revision": cur_rev}).encode("utf-8"),
                ).body.decode("utf-8")
            )
            assert resume_ok["ok"] is True
            assert (
                ui_app.hitl.wait_for_state(("completed_with_clarification", "failed"), timeout_s=30.0)
                == "completed_with_clarification"
            )
            station_done = ui_app.hitl.get_state()["last_result"]
            assert station_done["task_passed"] is True
            assert station_done["verify_result"]["metrics"]["zone_clear_of_obstructions"] is True
            assert station_done["verify_result"]["metrics"]["workstation_activations"] == 1

            # --- Part 5: Mid-transport out-of-reach drop (`r > 0.34 m`) -> human move into reach + re-scan + resume ---
            driver.apply_physical_interference(
                kind="configure_environment",
                params={"arm_slip_on_transit": "out_of_reach"},
            )
            ui_app.hitl.start_job(
                policy_source=CLOSED_LOOP_RESILIENT_POLICY,
                policy_id="resilient_v2",
                task_id="pick_and_place_zone",
                seed=0,
            )
            assert ui_app.hitl.wait_for_state(("awaiting_clarification", "failed"), timeout_s=25.0) == "awaiting_clarification"
            oob_clar = ui_app.hitl.get_state()["pending_clarification"]
            assert oob_clar["reason"] == "target_out_of_workspace_reach"

            assert ui_app.hitl.resolve_clarification(selected_option="environment_cleared_resume")["status"] == "exception_not_cleared"
            mv_in = ui_app.hitl.apply_interference(
                kind="human_move_object_into_workspace",
                params={"object_id": "red_cylinder"},
            )
            assert mv_in["ok"] is True
            assert mv_in["rescan_required"] is True
            assert (
                ui_app.hitl.resolve_clarification(selected_option="environment_cleared_resume")["status"]
                == "rescan_required_before_resume"
            )
            assert ui_app.hitl.rescan_scene()["ok"] is True
            oob_rev = ui_app.hitl.get_state()["pending_clarification"]["candidate_revision"]
            assert ui_app.hitl.resolve_clarification(
                selected_option="environment_cleared_resume",
                candidate_revision=oob_rev,
            )["ok"] is True
            assert (
                ui_app.hitl.wait_for_state(("completed_with_clarification", "failed"), timeout_s=25.0)
                == "completed_with_clarification"
            )
            assert ui_app.hitl.get_state()["last_result"]["task_passed"] is True
        finally:
            ui_app.close()
    finally:
        driver.apply_physical_interference(kind="reset_disturbances", params={})


def test_release_held_wrong_object_then_pick_intended_target_mujoco(tmp_path: Path, shared_so101_driver):
    """Verify taking over AFTER policy already grasped wrong `brown_block`:
    `Set aside` (`release_held`) places `brown_block` on a clear tabletop staging spot, refreshes highlighted
    selection, lets operator pick `red_cylinder`, and completes `place_and_activate_station` without zone obstruction.
    """
    driver = shared_so101_driver
    mcp_factory = _mcp_factory_for(driver)
    hitl = HITLSessionController(tmp_path / "release_held_ws", driver_getter=lambda: driver, mcp_client_factory=mcp_factory)

    hitl.start_job(
        policy_source=DEFECTIVE_STATION_WRONG_PICK_POLICY,
        policy_id="wrong_pick_already_held",
        task_id="place_and_activate_station",
        seed=0,
        step_delay_ms=250,
    )
    # Wait until the policy has actually grasped `brown_block`!
    for _ in range(80):
        if driver.low_level_get_robot_state().get("grasped_object_id") == "brown_block":
            break
        threading.Event().wait(0.05)
    assert driver.low_level_get_robot_state().get("grasped_object_id") == "brown_block"

    tk = hitl.request_takeover(reason="Robot already picked brown_block; set aside and pick red_cylinder")
    assert tk["ok"] is True
    assert hitl.get_state()["grasped_object_id"] == "brown_block"

    # Highlight intended `red_cylinder` while `brown_block` is still held
    assert hitl.select_target("red_cylinder")["ok"] is True
    pre_pick = hitl.execute_selected_pick()
    assert pre_pick["ok"] is False
    assert pre_pick["status"] == "precondition_failed"

    # Set `brown_block` aside via `release_held` (`mode="set_aside"`)
    rel = hitl.execute_manual_action(action="release_held", params={"mode": "set_aside"})
    assert rel["ok"] is True
    assert rel["status"] == "released_and_verified"
    assert rel["released_object_id"] == "brown_block"
    assert hitl.get_state()["grasped_object_id"] is None

    # Now `execute_selected_pick()` succeeds immediately using the refreshed `red_cylinder` selection!
    ok_pick = hitl.execute_selected_pick()
    assert ok_pick["ok"] is True
    assert ok_pick["verified_hold"] is True
    assert ok_pick["grasped_object_id"] == "red_cylinder"

    hb = hitl.return_control(disposition=DISPOSITION_SKILL_DEFECT)
    assert hb["ok"] is True
    assert hitl.wait_for_state(("completed_assisted", "failed"), timeout_s=25.0) == "completed_assisted"
    done = hitl.get_state()["last_result"]
    assert done["task_passed"] is True
    assert done["verify_result"]["metrics"]["zone_clear_of_obstructions"] is True
    assert done["verify_result"]["metrics"]["workstation_activations"] == 1

    # Part 2: Verify one-step intelligent swap (`replace_held=True`) via Console `/api/execution/pick_selected`
    from sira_console.server import SiraUIApp, ui_post

    base_cfg = SceneConfig.from_file("examples/single_cup_coffee_config.json")
    ui_app = SiraUIApp(base_cfg, driver, tmp_path / "swap_ui_ws")
    try:
        ui_app.hitl.start_job(
            policy_source=DEFECTIVE_STATION_WRONG_PICK_POLICY,
            policy_id="wrong_pick_swap_ui",
            task_id="place_and_activate_station",
            seed=0,
            step_delay_ms=250,
        )
        for _ in range(80):
            if driver.low_level_get_robot_state().get("grasped_object_id") == "brown_block":
                break
            threading.Event().wait(0.05)
        assert driver.low_level_get_robot_state().get("grasped_object_id") == "brown_block"

        assert json.loads(ui_post(ui_app, "/sira/api/execution/takeover", b"{}").body.decode("utf-8"))["ok"] is True
        assert (
            json.loads(
                ui_post(ui_app, "/sira/api/execution/select_target", json.dumps({"object_id": "red_cylinder"}).encode("utf-8")).body.decode("utf-8")
            )["ok"]
            is True
        )

        # Single-click `Release brown_block & pick red_cylinder` (`replace_held: true`)!
        swap_res = json.loads(
            ui_post(
                ui_app,
                "/sira/api/execution/pick_selected",
                json.dumps({"max_drift_m": 0.025, "replace_held": True}).encode("utf-8"),
            ).body.decode("utf-8")
        )
        assert swap_res["ok"] is True
        assert swap_res["released_previous_object_id"] == "brown_block"
        assert swap_res["verified_hold"] is True
        assert swap_res["grasped_object_id"] == "red_cylinder"
        assert ui_app.hitl.get_state()["intervention_mode"] == "replace_held_and_pick"

        hb_swap = json.loads(
            ui_post(
                ui_app,
                "/sira/api/execution/return_control",
                json.dumps({"disposition": "skill_defect"}).encode("utf-8"),
            ).body.decode("utf-8")
        )
        assert hb_swap["ok"] is True
        assert ui_app.hitl.wait_for_state(("completed_assisted", "failed"), timeout_s=25.0) == "completed_assisted"
        done_swap = ui_app.hitl.get_state()["last_result"]
        assert done_swap["task_passed"] is True
        assert done_swap["verify_result"]["metrics"]["zone_clear_of_obstructions"] is True
        assert done_swap["verify_result"]["metrics"]["workstation_activations"] == 1
    finally:
        ui_app.close()


def test_declarative_operation_deduction_and_multistep_chains_mujoco(tmp_path: Path, shared_so101_driver):
    """ADR 0005 §4: Verify BFS precondition-effect deduction (`deduce_operations`) & step-verified execution
    (`execute_deduced_operation` / `/api/execution/execute_operation`) without hardcoded UI logic:
    1. Holding `brown_block` + focus `brown_block` -> `already_satisfied` (no Pick button), immediate affordances = release/place.
    2. Pending unknown command + holding `brown_block` + focus `red_cylinder` -> 3-step chain
       `[reconcile_command, release_held, pick_object]` with precondition `resolved_by_step` annotations.
    3. Empty gripper + focus `station_pad` -> 2-step chain `[pick_object(red_cylinder), place_object(station_pad)]`.
    4. Obstructed `station_pad` + holding `red_cylinder` + focus `station_pad` -> 3-step step-gated chain
       `[human_clear_zone, rescan_scene, place_object]` advancing cleanly through fresh perception re-scan.
    """
    from sira.hitl import deduce_operations
    from sira_console.server import SiraUIApp, ui_get, ui_post

    driver = shared_so101_driver
    base_cfg = SceneConfig.from_file("examples/single_cup_coffee_config.json")
    ui_app = SiraUIApp(base_cfg, driver, tmp_path / "deduce_ui_ws")
    try:
        # 1. Pure symbolic multi-constraint chain check (3-step: reconcile -> release_held -> pick_object)
        scene_sample = {
            "status": "ok",
            "objects": [
                {"id": "red_cylinder", "world_m": [0.33, -0.02, 1.035], "reachable_in_workspace": True},
                {"id": "brown_block", "world_m": [0.24, 0.24, 1.15], "grasped": True, "reachable_in_workspace": True},
            ],
            "zones": {"station_pad": [0.45, 0.0, 1.0], "target_zone_a": [0.38, -0.17, 1.0]},
            "occupied_zones": {},
        }
        d_same = deduce_operations(
            control_owner="operator",
            holding="brown_block",
            pending_unknown=(),
            rescan_required=False,
            scene=scene_sample,
            capabilities={"pick": True, "place": True, "manual": True, "interference": True},
            focus={"kind": "object", "id": "brown_block"},
        )
        assert d_same["focused_plan"]["status"] == "already_satisfied"
        assert d_same["focused_plan"]["button_label"] is None
        assert not any("Pick" in op["button_label"] for op in d_same["immediate_operations"])
        assert any(op["button_label"] == "Set aside `brown_block`" for op in d_same["immediate_operations"])

        d_three = deduce_operations(
            control_owner="operator",
            holding="brown_block",
            pending_unknown=("station-unk-7",),
            rescan_required=False,
            scene=scene_sample,
            capabilities={"pick": True, "place": True, "manual": True, "interference": True},
            focus={"kind": "object", "id": "red_cylinder"},
        )
        fp = d_three["focused_plan"]
        assert fp["status"] == "executable"
        assert [s["op"] for s in fp["steps"]] == ["reconcile_command", "release_held", "pick_object"]
        assert fp["button_label"] == "Reconcile `station-unk-7` → Set aside `brown_block` → Pick `red_cylinder`"
        pre_map = {p["fact"]: p for p in fp["preconditions"]}
        assert pre_map["no_unknown_commands"]["satisfied"] is False
        assert pre_map["no_unknown_commands"]["resolved_by_step"] == 0
        assert pre_map["gripper_empty"]["satisfied"] is False
        assert pre_map["gripper_empty"]["resolved_by_step"] == 1

        # 2. Live MuJoCo execution of deduced 2-step `[pick_object(red_cylinder), place_object(station_pad)]` from empty jaw!
        driver.low_level_reset_task("place_and_activate_station", seed=0)
        assert json.loads(ui_post(ui_app, "/sira/api/execution/takeover", b"{}").body.decode("utf-8"))["ok"] is True
        assert (
            json.loads(
                ui_post(ui_app, "/sira/api/execution/select_zone", json.dumps({"zone_id": "station_pad"}).encode("utf-8")).body.decode("utf-8")
            )["ok"]
            is True
        )
        st_zone = json.loads(ui_get(ui_app, "/sira/api/execution/state", {}).body.decode("utf-8"))
        z_plan = st_zone["deduced_operations"]["focused_plan"]
        assert [s["op"] for s in z_plan["steps"]] == ["pick_object", "place_object"]
        assert z_plan["button_label"] == "Pick `red_cylinder` → Place in `station_pad`"

        exec_2step = json.loads(
            ui_post(
                ui_app,
                "/sira/api/execution/execute_operation",
                json.dumps({"steps": z_plan["steps"], "max_drift_m": 0.025}).encode("utf-8"),
            ).body.decode("utf-8")
        )
        assert exec_2step["ok"] is True
        assert exec_2step["completed_steps"] == 2
        assert exec_2step["verified_placement"] is True
        ui_post(ui_app, "/sira/api/execution/return_control", json.dumps({"disposition": "order_override"}).encode("utf-8"))

        # 3. Live MuJoCo step-gated 3-step chain `[human_clear_zone, rescan_scene, place_object]` when zone is obstructed!
        driver.low_level_reset_task("place_and_activate_station", seed=0)
        driver.apply_physical_interference(kind="obstruct_zone", params={"zone_id": "station_pad"})
        assert json.loads(ui_post(ui_app, "/sira/api/execution/takeover", b"{}").body.decode("utf-8"))["ok"] is True
        ui_post(ui_app, "/sira/api/execution/select_target", json.dumps({"object_id": "red_cylinder"}).encode("utf-8"))
        st_pick = json.loads(ui_get(ui_app, "/sira/api/execution/state", {}).body.decode("utf-8"))
        ui_post(
            ui_app,
            "/sira/api/execution/execute_operation",
            json.dumps({"steps": st_pick["deduced_operations"]["focused_plan"]["steps"]}).encode("utf-8"),
        )
        ui_post(ui_app, "/sira/api/execution/select_zone", json.dumps({"zone_id": "station_pad"}).encode("utf-8"))

        # Step 1 of 3 deduced: `human_clear_zone`
        st_s1 = json.loads(ui_get(ui_app, "/sira/api/execution/state", {}).body.decode("utf-8"))
        p_s1 = st_s1["deduced_operations"]["focused_plan"]
        assert [s["op"] for s in p_s1["steps"]] == ["human_clear_zone", "rescan_scene", "place_object"]
        assert p_s1["execution_mode"] == "step_gated"
        r_s1 = json.loads(
            ui_post(ui_app, "/sira/api/execution/execute_operation", json.dumps({"steps": p_s1["steps"]}).encode("utf-8")).body.decode("utf-8")
        )
        assert r_s1["ok"] is True and r_s1["step_gated"] is True and r_s1["rescan_required"] is True

        # Step 2 of 2 automatically deduced next: `rescan_scene`
        st_s2 = json.loads(ui_get(ui_app, "/sira/api/execution/state", {}).body.decode("utf-8"))
        p_s2 = st_s2["deduced_operations"]["focused_plan"]
        assert [s["op"] for s in p_s2["steps"]] == ["rescan_scene", "place_object"]
        r_s2 = json.loads(
            ui_post(ui_app, "/sira/api/execution/execute_operation", json.dumps({"steps": p_s2["steps"]}).encode("utf-8")).body.decode("utf-8")
        )
        assert r_s2["ok"] is True and r_s2["rescan_required"] is False

        # Step 3 automatically deduced next: 1-step `place_object` ("Place held object")
        st_s3 = json.loads(ui_get(ui_app, "/sira/api/execution/state", {}).body.decode("utf-8"))
        p_s3 = st_s3["deduced_operations"]["focused_plan"]
        assert [s["op"] for s in p_s3["steps"]] == ["place_object"]
        assert p_s3["button_label"] == "Place held object"
        r_s3 = json.loads(
            ui_post(ui_app, "/sira/api/execution/execute_operation", json.dumps({"steps": p_s3["steps"]}).encode("utf-8")).body.decode("utf-8")
        )
        assert r_s3["ok"] is True and r_s3["verified_placement"] is True

        # 4. Verify host-evaluated `available_actions` contract (`get_operator_actions`) has zero multi-step guessing:
        # When gripper is empty after placement, `place:*` actions report `enabled=False, blocked_reason="Nothing held in gripper"`,
        # while `pick:red_cylinder` reports `enabled=True, label="Pick up"`.
        st_post = json.loads(ui_get(ui_app, "/sira/api/execution/state", {}).body.decode("utf-8"))
        avail_by_id = {a["action_id"]: a for a in st_post["available_actions"]}
        assert avail_by_id["pick:red_cylinder"]["enabled"] is True
        assert avail_by_id["pick:red_cylinder"]["label"] == "Pick up"
        assert avail_by_id["place:station_pad"]["enabled"] is False
        assert avail_by_id["place:station_pad"]["blocked_reason"] == "Nothing held in gripper"
    finally:
        driver.apply_physical_interference(kind="reset_disturbances", params={})
        ui_app.close()


def test_review_fixes_recovery_gate_manual_rescan_and_request_bound_clarification(
    tmp_path: Path, shared_so101_driver
):
    """Regression suite for GPT UX/governance review findings (`trax-06g`, `trax-918`, `trax-5w0`):
    1. `takeover_unconfirmed` (including mid-job parked worker) and `interrupted_restart` block `start`,
       `reset_task`, and `takeover` (`status="recovery_required"`) until `confirm_recovery` verifies live
       host stop, zero pending unknown commands, and unoccluded perception without letting parked workers resume.
    2. `rescan_required=True` blocks all manual actuating motion (`jog_ee`, `set_gripper`, `go_home`,
       `pick_selected`, `place_selected`) with `status="rescan_required_before_motion"`, while keeping
       `reconcile_command` available.
    3. `resolve_clarification` validates `request_id` and rejects stale IDs with `status="stale_clarification_request"`.
    """
    from sira_console.server import SiraUIApp, ui_get, ui_post

    driver = shared_so101_driver
    base_cfg = SceneConfig.from_file("examples/single_cup_coffee_config.json")

    # --- 1a. Mid-job `takeover_unconfirmed` locks start/reset and safely aborts parked worker on recovery ---
    ui_unconf = SiraUIApp(base_cfg, driver, tmp_path / "unconf_ui_ws")
    try:
        driver.low_level_reset_task("pick_and_place_zone", seed=0)
        ui_unconf.hitl.start_job(
            policy_source=DEFECTIVE_V1_POLICY,
            policy_id="unconfirmed_takeover_v1",
            task_id="pick_and_place_zone",
            seed=0,
            reset_before_run=False,
            step_delay_ms=450,
        )
        for _ in range(60):
            if ui_unconf.hitl.get_state().get("pending_proposal") is not None:
                break
            threading.Event().wait(0.05)

        driver._simulate_takeover_failure = True
        try:
            tk_fail = json.loads(ui_post(ui_unconf, "/sira/api/execution/takeover", b"{}").body.decode("utf-8"))
            assert tk_fail["ok"] is False
            st_unconf = json.loads(ui_get(ui_unconf, "/sira/api/execution/state", {}).body.decode("utf-8"))
            assert st_unconf["state"] == "takeover_unconfirmed"
            assert "did not confirm stop" in (st_unconf["host_authority"].get("detail") or "")

            # Both `start` and `reset_task` MUST be blocked while `takeover_unconfirmed`
            start_blk = json.loads(
                ui_post(
                    ui_unconf,
                    "/sira/api/execution/start",
                    json.dumps({"policy_ref": "builtin:starter_pick_first", "task_id": "pick_and_place_zone"}).encode("utf-8"),
                ).body.decode("utf-8")
            )
            assert start_blk["ok"] is False
            assert start_blk["status"] == "recovery_required"

            reset_blk = json.loads(
                ui_post(
                    ui_unconf,
                    "/sira/api/execution/reset_task",
                    json.dumps({"task_id": "pick_and_place_zone", "seed": 1}).encode("utf-8"),
                ).body.decode("utf-8")
            )
            assert reset_blk["ok"] is False
            assert reset_blk["status"] == "recovery_required"

            # `confirm_recovery` MUST refuse while host stop is still unconfirmed
            rec_blk = json.loads(ui_post(ui_unconf, "/sira/api/execution/confirm_recovery", b"{}").body.decode("utf-8"))
            assert rec_blk["ok"] is False
            assert rec_blk["status"] == "host_not_stopped"
        finally:
            driver._simulate_takeover_failure = False

        ee_before_rec = list(driver.low_level_get_robot_state()["ee_pos_m"])
        rec_ok = json.loads(ui_post(ui_unconf, "/sira/api/execution/confirm_recovery", b"{}").body.decode("utf-8"))
        assert rec_ok["ok"] is True
        assert rec_ok["status"] == "recovery_confirmed"
        assert rec_ok["state"] == "idle"
        assert ui_unconf.hitl.get_state()["state"] == "idle"
        ee_after_rec = list(driver.low_level_get_robot_state()["ee_pos_m"])
        assert sum((a - b) ** 2 for a, b in zip(ee_after_rec, ee_before_rec)) ** 0.5 < 0.001
    finally:
        ui_unconf.close()

    # --- 1b. `interrupted_restart` blocks `start`, `reset_task`, and `takeover` until `confirm_recovery` ---
    restart_ws = tmp_path / "interrupted_restart_ws"
    (restart_ws / "runtime").mkdir(parents=True, exist_ok=True)
    (restart_ws / "runtime" / "pending_clarification.json").write_text(
        json.dumps(
            {
                "pending_clarification": {
                    "request_id": "clar-int-01",
                    "reason": "dual_cup_ambiguity",
                    "question": "Confirm target cylinder",
                    "required_kind": "object_binding",
                    "options": ["cylinder_a", "cylinder_b"],
                    "pause_origin": "mcp_tool_call",
                    "authoritative_scene_state": False,
                },
                "task_id": "pick_ambiguous_cylinder",
                "seed": 0,
            }
        ),
        encoding="utf-8",
    )
    ui_restart = SiraUIApp(base_cfg, driver, restart_ws)
    try:
        st_int = json.loads(ui_get(ui_restart, "/sira/api/execution/state", {}).body.decode("utf-8"))
        assert st_int["state"] == "interrupted_restart"
        assert "interrupted by a process restart" in (st_int.get("last_error") or "")

        for endpoint, payload in (
            ("start", {"policy_ref": "builtin:starter_pick_first", "task_id": "pick_and_place_zone"}),
            ("reset_task", {"task_id": "pick_and_place_zone", "seed": 0}),
            ("takeover", {"reason": "Attempt takeover before recovery"}),
        ):
            resp = json.loads(
                ui_post(ui_restart, f"/sira/api/execution/{endpoint}", json.dumps(payload).encode("utf-8")).body.decode("utf-8")
            )
            assert resp["ok"] is False
            assert resp["status"] == "recovery_required"

        unlock_int = json.loads(ui_post(ui_restart, "/sira/api/execution/confirm_recovery", b"{}").body.decode("utf-8"))
        assert unlock_int["ok"] is True
        assert unlock_int["state"] == "idle"
        assert not (restart_ws / "runtime" / "pending_clarification.json").exists()
        reset_after = json.loads(
            ui_post(
                ui_restart,
                "/sira/api/execution/reset_task",
                json.dumps({"task_id": "place_and_activate_station", "seed": 0}).encode("utf-8"),
            ).body.decode("utf-8")
        )
        assert reset_after["ok"] is True
    finally:
        ui_restart.close()

    # --- 2. `trax-918`: `rescan_required=True` blocks manual motion & pick/place, while `reconcile_command` works ---
    ui_rescan = SiraUIApp(base_cfg, driver, tmp_path / "manual_rescan_ws")
    try:
        driver.low_level_reset_task("place_and_activate_station", seed=0)
        driver.apply_physical_interference(kind="obstruct_zone", params={"zone_id": "station_pad"})
        assert json.loads(ui_post(ui_rescan, "/sira/api/execution/takeover", b"{}").body.decode("utf-8"))["ok"] is True

        driver._simulate_station_timeout = True
        try:
            unk_cmd = driver.low_level_activate_workstation("station-unk-918", _caller_authority="operator")
            assert unk_cmd["receipt"] == "unknown"
        finally:
            driver._simulate_station_timeout = False

        assert ui_rescan.hitl.select_target("red_cylinder")["ok"] is True
        assert ui_rescan.hitl.select_zone("station_pad")["ok"] is True

        clr = ui_rescan.hitl.apply_interference(kind="human_clear_zone", params={"zone_id": "station_pad"})
        assert clr["ok"] is True and clr["rescan_required"] is True

        for man_act, man_params in (
            ("jog_ee", {"dx": 0.03, "dy": 0.0, "dz": 0.0}),
            ("set_gripper", {"open_ratio": 1.0}),
            ("go_home", {}),
            ("release_held", {"mode": "in_place"}),
        ):
            m_blk = ui_rescan.hitl.execute_manual_action(action=man_act, params=man_params)
            assert m_blk["ok"] is False
            assert m_blk["status"] == "rescan_required_before_motion"

        assert ui_rescan.hitl.execute_selected_pick()["status"] == "rescan_required_before_motion"
        assert ui_rescan.hitl.execute_selected_place()["status"] == "rescan_required_before_motion"

        # Governance reconciliation MUST remain permitted while `rescan_required=True`
        rec_cmd = ui_rescan.hitl.execute_manual_action(
            action="reconcile_command",
            params={"command_id": "station-unk-918"},
        )
        assert rec_cmd["ok"] is True

        # Fresh perception re-scan unlocks manual motion
        assert ui_rescan.hitl.rescan_scene()["ok"] is True
        assert ui_rescan.hitl.execute_manual_action(action="go_home", params={})["ok"] is True
        assert ui_rescan.hitl.return_control(disposition="order_override")["ok"] is True
    finally:
        driver.apply_physical_interference(kind="reset_disturbances", params={})
        ui_rescan.close()

    # --- 3. `trax-5w0`: `resolve_clarification` validates `request_id` against active request ---
    ui_clar = SiraUIApp(base_cfg, driver, tmp_path / "req_bound_clar_ws")
    try:
        ui_clar.hitl.start_job(
            policy_source=BIDIRECTIONAL_CLARIFYING_POLICY,
            policy_id="clar_req_id_v1",
            task_id="pick_ambiguous_cylinder",
            seed=0,
        )
        assert ui_clar.hitl.wait_for_state(("awaiting_clarification", "failed"), timeout_s=10.0) == "awaiting_clarification"
        active_req_id = ui_clar.hitl.get_state()["pending_clarification"]["request_id"]

        stale_res = json.loads(
            ui_post(
                ui_clar,
                "/sira/api/execution/resolve_clarification",
                json.dumps({"request_id": "clar-stale-000", "selected_option": "cylinder_a"}).encode("utf-8"),
            ).body.decode("utf-8")
        )
        assert stale_res["ok"] is False
        assert stale_res["status"] == "stale_clarification_request"
        assert stale_res["expected_request_id"] == active_req_id
        assert ui_clar.hitl.get_state()["state"] == "awaiting_clarification"

        valid_res = json.loads(
            ui_post(
                ui_clar,
                "/sira/api/execution/resolve_clarification",
                json.dumps({"request_id": active_req_id, "selected_option": "cylinder_a"}).encode("utf-8"),
            ).body.decode("utf-8")
        )
        assert valid_res["ok"] is True
        assert (
            ui_clar.hitl.wait_for_state(("completed_with_clarification", "failed"), timeout_s=25.0)
            == "completed_with_clarification"
        )
    finally:
        ui_clar.close()


def test_round2_review_fixes_concurrency_evidence_abort_rescan_revision_and_override(
    tmp_path: Path, shared_so101_driver
):
    """Regression suite for Round-2 GPT review findings (`trax-553`, `trax-csz`, `trax-3oc`, `trax-1o4`, `trax-6ad`, `trax-5wv`)."""
    driver = shared_so101_driver
    mcp_factory = _mcp_factory_for(driver)

    # --- 1. `trax-553`: Recovery and rescan reject missing host authority or empty/missing MCP observations ---
    class _EmptyMcpClient:
        def __init__(self, tools=(), structured_scene=None):
            self._tools = list(tools)
            self._structured_scene = structured_scene

        def rpc(self, method, params=None):
            if method == "tools/list":
                return 200, {"result": {"tools": self._tools}}, None
            if method == "tools/call":
                return 200, {"result": {"structuredContent": self._structured_scene}}, None
            return 200, {"result": {}}, None

    class _BareHost:
        driver_name = "bare"
        evidence_source = "fixture"

    bare_ws = tmp_path / "bare_evidence_ws"
    bare_hitl = HITLSessionController(
        bare_ws,
        driver_getter=lambda: _BareHost(),
        mcp_client_factory=lambda: (_EmptyMcpClient(), "mock://empty"),  # type: ignore[return-value]
    )
    with bare_hitl._cond:
        bare_hitl._state = "takeover_unconfirmed"
        bare_hitl._rescan_required = True
    # No `get_control_authority` -> MUST fail with `missing_host_authority`
    no_auth_rec = bare_hitl.confirm_recovery()
    assert no_auth_rec["ok"] is False
    assert no_auth_rec["status"] == "missing_host_authority"
    assert bare_hitl.get_state()["state"] == "takeover_unconfirmed"

    # Host authority present (`stopped=True`), but empty MCP tool list -> BOTH confirm_recovery & rescan_scene MUST fail
    class _StoppedHostNoObs:
        driver_name = "stopped_no_obs"
        evidence_source = "fixture"

        def get_control_authority(self):
            return {"control_owner": "policy", "stopped": True, "pending_unknown_commands": []}

    no_obs_hitl = HITLSessionController(
        tmp_path / "no_obs_ws",
        driver_getter=lambda: _StoppedHostNoObs(),
        mcp_client_factory=lambda: (_EmptyMcpClient(tools=[], structured_scene={}), "mock://no-obs"),  # type: ignore[return-value]
    )
    with no_obs_hitl._cond:
        no_obs_hitl._state = "takeover_unconfirmed"
        no_obs_hitl._rescan_required = True
    rec_no_obs = no_obs_hitl.confirm_recovery()
    assert rec_no_obs["ok"] is False
    assert rec_no_obs["status"] == "missing_scene_observation"
    assert no_obs_hitl.get_state()["state"] == "takeover_unconfirmed"

    rescan_no_obs = no_obs_hitl.rescan_scene()
    assert rescan_no_obs["ok"] is False
    assert rescan_no_obs["status"] == "missing_scene_observation"
    assert rescan_no_obs["rescan_required"] is True
    assert no_obs_hitl.get_state()["rescan_required"] is True

    # Also verify `get_scene_objects` returning `{}` (empty dict) is rejected
    empty_dict_hitl = HITLSessionController(
        tmp_path / "empty_dict_obs_ws",
        driver_getter=lambda: _StoppedHostNoObs(),
        mcp_client_factory=lambda: (_EmptyMcpClient(tools=[{"name": "get_scene_objects"}], structured_scene={}), "mock://empty-dict"),  # type: ignore[return-value]
    )
    with empty_dict_hitl._cond:
        empty_dict_hitl._state = "interrupted_restart"
        empty_dict_hitl._rescan_required = True
    assert empty_dict_hitl.confirm_recovery()["status"] == "missing_scene_observation"
    assert empty_dict_hitl.rescan_scene()["status"] == "missing_scene_observation"

    # --- 2. `trax-csz`: `abort_job` preserves `takeover_unconfirmed` / `interrupted_restart` recovery lock ---
    abort_ws = tmp_path / "abort_lock_ws"
    abort_hitl = HITLSessionController(abort_ws, driver_getter=lambda: driver, mcp_client_factory=mcp_factory)
    driver._simulate_takeover_failure = True
    try:
        assert abort_hitl.request_takeover()["ok"] is False
        assert abort_hitl.get_state()["state"] == "takeover_unconfirmed"
        assert abort_hitl.can_start_or_reset()[0] is False
        stale_abt = abort_hitl.abort_job("Stale abort must not clear recovery gate")
        assert stale_abt["ok"] is False
        assert stale_abt["status"] == "recovery_required"
        assert abort_hitl.get_state()["state"] == "takeover_unconfirmed"
        assert abort_hitl.can_start_or_reset()[0] is False
    finally:
        driver._simulate_takeover_failure = False
    assert abort_hitl.confirm_recovery()["ok"] is True
    assert abort_hitl.can_start_or_reset()[0] is True

    # --- 3. `trax-3oc`: Concurrent `start_job` and `reset_task` strictly serialize under single lock scope ---
    conc_hitl = HITLSessionController(tmp_path / "conc_ws", driver_getter=lambda: driver, mcp_client_factory=mcp_factory)
    conc_hitl._spawn_job_worker = lambda *, reset_before_run: None  # type: ignore[method-assign]
    barrier = threading.Barrier(2)
    results: list[dict] = []
    res_lock = threading.Lock()

    def _try_start(idx: int) -> None:
        barrier.wait(timeout=5.0)
        r = conc_hitl.start_job(
            policy_source=DEFECTIVE_V1_POLICY,
            policy_id=f"conc_{idx}",
            task_id="pick_and_place_zone",
            seed=0,
        )
        with res_lock:
            results.append(r)

    t1 = threading.Thread(target=_try_start, args=(1,))
    t2 = threading.Thread(target=_try_start, args=(2,))
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert len(results) == 2
    started_cnt = sum(1 for r in results if r.get("status") == "started")
    busy_cnt = sum(1 for r in results if r.get("status") == "busy")
    assert started_cnt == 1
    assert busy_cnt == 1
    # While `running_policy` is reserved, `reset_task` is also serialized and rejected as `busy`
    assert conc_hitl.reset_task(task_id="pick_and_place_zone", seed=0)["status"] == "busy"
    conc_hitl.abort_job("clean up stubbed start")

    # --- 4. `trax-1o4` & `trax-6ad`: Return-based clarification persists `rescan_required` across restart & rotates revision ---
    rescan_clar_ws = tmp_path / "rescan_clar_restart_ws"
    rc_hitl_1 = HITLSessionController(rescan_clar_ws, driver_getter=lambda: driver, mcp_client_factory=mcp_factory)
    driver.low_level_reset_task("place_and_activate_station", seed=0)
    driver.apply_physical_interference(kind="obstruct_zone", params={"zone_id": "station_pad"})
    try:
        rc_hitl_1.start_job(
            policy_source=CLOSED_LOOP_RESILIENT_POLICY,
            policy_id="resilient_restart_rescan",
            task_id="place_and_activate_station",
            seed=0,
            reset_before_run=False,
        )
        assert rc_hitl_1.wait_for_state(("awaiting_clarification", "failed"), timeout_s=15.0) == "awaiting_clarification"
        clar_init = rc_hitl_1.get_state()["pending_clarification"]
        assert clar_init["candidate_revision"] == 1
        clr_human = rc_hitl_1.apply_interference(kind="human_clear_zone", params={"zone_id": "station_pad"})
        assert clr_human["rescan_required"] is True

        # Simulate process restart while `awaiting_clarification` AND `rescan_required=True`
        rc_hitl_2 = HITLSessionController(rescan_clar_ws, driver_getter=lambda: driver, mcp_client_factory=mcp_factory)
        st_restored = rc_hitl_2.get_state()
        assert st_restored["state"] == "awaiting_clarification"
        assert st_restored["rescan_required"] is True
        assert (
            rc_hitl_2.resolve_clarification(selected_option="environment_cleared_resume")["status"]
            == "rescan_required_before_resume"
        )

        # Fresh `rescan_scene` clears `rescan_required` AND rotates `candidate_revision` from 1 -> 2 (`trax-6ad`)
        assert rc_hitl_2.rescan_scene()["ok"] is True
        clar_rot = rc_hitl_2.get_state()["pending_clarification"]
        assert clar_rot["candidate_revision"] == 2
        assert (
            rc_hitl_2.resolve_clarification(selected_option="environment_cleared_resume", candidate_revision=1)["status"]
            == "stale_clarification_revision"
        )
        assert (
            rc_hitl_2.resolve_clarification(selected_option="environment_cleared_resume")["status"]
            == "stale_clarification_revision"
        )
        assert (
            rc_hitl_2.resolve_clarification(selected_option="environment_cleared_resume", candidate_revision=2)["ok"]
            is True
        )
        assert (
            rc_hitl_2.wait_for_state(("completed_with_clarification", "failed"), timeout_s=25.0)
            == "completed_with_clarification"
        )
        rc_hitl_1.abort_job("cleanup abandoned worker")
    finally:
        driver.apply_physical_interference(kind="reset_disturbances", params={})

    # --- 5. `trax-5wv`: Reactive job-only `order_override` records `completed_with_order_override` & 0 open defects ---
    ov_hitl = HITLSessionController(tmp_path / "order_override_ws", driver_getter=lambda: driver, mcp_client_factory=mcp_factory)
    driver.low_level_reset_task("pick_green_and_place_zone", seed=0)
    assert ov_hitl.request_takeover(reason="One-off job override")["ok"] is True
    assert ov_hitl.select_target("green_cylinder")["ok"] is True
    assert ov_hitl.execute_selected_pick()["ok"] is True
    hb_ov = ov_hitl.return_control(disposition="order_override")
    assert hb_ov["ok"] is True
    assert hb_ov["status"] == "completed_with_order_override"
    st_ov = ov_hitl.get_state()
    assert st_ov["last_result"]["status"] == "completed_with_order_override"
    assert st_ov["last_result"]["disposition"] == "order_override"
    assert st_ov["unresolved_skill_defects"] == 0


def test_sira_7mn_takeover_host_restart_and_identity_mismatch_recovery_without_resend(tmp_path: Path) -> None:
    """`sira-7mn`: Reproduce isolated MuJoCo simulator host restart / authority & gripper identity drift
    during `operator_control` (`session.state=operator_control`, `session.grasped_object_id='green_cylinder'`,
    while restarted host reports `control_owner='policy'`, `takeover_id=None`, empty gripper). Verify session
    locks into `takeover_unconfirmed` with explicit `authority_mismatch`, blocks manual actions & handback with
    ZERO automatic command resend, blocks recovery while an unknown command is pending, and unlocks cleanly
    only after `confirm_recovery` re-verifies control owner, takeover token, and live scene/gripper state.
    """
    from sira.mujoco_so101_driver import MuJoCoSO101HostDriver

    host_1 = MuJoCoSO101HostDriver(_so101_config())
    host_2: MuJoCoSO101HostDriver | None = None
    active = [host_1]
    dispatched_on_restarted_host: list[str] = []
    try:
        def _mcp_factory():
            srv_cur = build_driver_mcp_server(active[0])
            return (McpClient(transport="local", local_server=srv_cur), srv_cur)

        hitl = HITLSessionController(tmp_path / "hitl_7mn_ws", driver_getter=lambda: active[0], mcp_client_factory=_mcp_factory)
        host_1.low_level_reset_task("pick_green_and_place_zone", seed=0)

        assert hitl.request_takeover(reason="Inspect and grasp manually")["ok"] is True
        assert hitl.select_target("green_cylinder")["ok"] is True
        assert hitl.execute_selected_pick()["ok"] is True
        st_before = hitl.get_state()
        assert st_before["state"] == "operator_control"
        assert st_before["grasped_object_id"] == "green_cylinder"

        # Simulate isolated simulator host restart behind the active session (`control_owner='policy'`, `takeover_id=None`, gripper empty)
        host_2 = MuJoCoSO101HostDriver(_so101_config())
        host_2.low_level_reset_task("pick_green_and_place_zone", seed=0)
        orig_man = host_2.operator_manual_action
        orig_pick = host_2.operator_pick_object
        host_2.operator_manual_action = lambda **kw: dispatched_on_restarted_host.append(f"manual:{kw.get('action')}") or orig_man(**kw)  # type: ignore[method-assign]
        host_2.operator_pick_object = lambda **kw: dispatched_on_restarted_host.append(f"pick:{kw.get('object_id')}") or orig_pick(**kw)  # type: ignore[method-assign]
        host_2._pending_unknown_workstation_cmd = "cmd-unreconciled-pick-1"
        active[0] = host_2

        # Manual motion immediately detects mismatch, latches `takeover_unconfirmed`, and sends ZERO commands to host_2
        man_refused = hitl.execute_manual_action(action="move_delta", params={"dz_m": 0.02})
        assert man_refused["ok"] is False and man_refused["status"] == "takeover_identity_mismatch"
        assert dispatched_on_restarted_host == []

        st_drifted = hitl.get_state()
        assert st_drifted["state"] == "takeover_unconfirmed"
        assert st_drifted["can_start_or_reset"] is False
        assert st_drifted["authority_mismatch"] is not None
        reasons_joined = ",".join(st_drifted["authority_mismatch"]["reasons"])
        assert "authority_drift" in reasons_joined and "gripper_hold_drift" in reasons_joined

        # While an unknown command is pending on the host, confirm_recovery blocks WITHOUT resending any action
        rec_blocked = hitl.confirm_recovery()
        assert rec_blocked["ok"] is False and rec_blocked["status"] == "recovery_blocked_unreconciled"
        assert rec_blocked["pending_command_id"] == "cmd-unreconciled-pick-1"
        assert dispatched_on_restarted_host == []

        # Once unknown command is reconciled (without resend) and live stop + scene are verified, confirm_recovery unlocks cleanly
        host_2._pending_unknown_workstation_cmd = None
        rec_ok = hitl.confirm_recovery()
        assert rec_ok["ok"] is True and rec_ok["status"] == "recovery_confirmed"
        assert rec_ok["state"] == "idle"
        assert rec_ok["grasped_object_id"] is None
        st_after = hitl.get_state()
        assert st_after["state"] == "idle" and st_after["takeover_id"] is None
        assert st_after["grasped_object_id"] is None and st_after["verified_hold"] is False
        assert st_after["authority_mismatch"] is None and st_after["can_start_or_reset"] is True
        assert dispatched_on_restarted_host == []
    finally:
        host_1.close()
        if host_2 is not None:
            host_2.close()

