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

from trax.agent_engine import TraxAgentEngine
from trax.config import SceneConfig
from trax.hitl import (
    CorrectionStore,
    DISPOSITION_CLARIFICATION_NEEDED,
    DISPOSITION_ORDER_OVERRIDE,
    DISPOSITION_SKILL_DEFECT,
    HITLSessionController,
)
from trax.host_driver import FixtureHostDriver, HttpHostDriver
from trax.knowledge_base import ExecutableKnowledgeBase
from trax.mcp_protocol import MCPClient, build_driver_mcp_server
from trax.regression import RegressionSuite
from trax.sim_host_server import StandaloneSimHostApp, create_sim_host_server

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


REVISED_V2_OBJECT_CENTRIC_POLICY = """def select_target_object(objs, task_id):
    wanted = "green_cylinder" if "green" in task_id else "red_cylinder"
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
    task_id = str(params.get("task_id") or "pick_and_place_zone")
    target = select_target_object(objs, task_id)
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
    from trax.mujoco_so101_driver import MuJoCoSO101HostDriver

    drv = MuJoCoSO101HostDriver(_so101_config())
    yield drv
    drv.close()


def _mcp_factory_for(driver):
    lock = threading.RLock()
    srv = build_driver_mcp_server(driver, lock)
    return lambda: (MCPClient(transport="local", local_server=srv), f"local:{driver.driver_name}")


def test_wrong_object_pick_hitl_takeover_and_unaided_generalization_mujoco(tmp_path: Path, shared_so101_driver):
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

    # Operator clicks Return control -> TRAX reconciles, sees green_cylinder held, and resumes at placement!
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

    engine = TraxAgentEngine(tmp_path, mcp_factory, llm_fn=_mock_compiler_llm)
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
    returns control; TRAX detects held `green_cylinder` and automatically resumes placement onto `target_zone_a`.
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

    # Return control -> TRAX resumes placement and finishes the task!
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
        hitl.abort_job("reset after unconfirmed takeover test")

    # 2. Target identity/position drift between selection and `Pick up` aborts with zero motion
    driver.low_level_reset_task("pick_green_and_place_zone", seed=0)
    ack_ok = hitl.request_takeover(reason="Test drift")
    assert ack_ok["ok"] is True
    sel = hitl.select_target("green_cylinder")
    assert sel["ok"] is True
    ee_before = list(driver.low_level_get_robot_state()["ee_pos_m"])

    # Perturb green_cylinder by 55 mm (> 25 mm drift limit) after operator highlighted it
    gx, gy = sel["selected_target"]["world_m"][:2]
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

    # Compiling from `clarification_needed` verifies the revised policy returns `clarification_required` unaided
    engine = TraxAgentEngine(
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
    assert rep["ok"] is True
    assert rep["resolved"] is True


def test_http_host_and_console_execution_endpoints(tmp_path: Path):
    """Verify remote `HttpHostDriver` <-> `StandaloneSimHostApp` takeover endpoints and `TraxUIApp` `/api/execution/*`."""
    from trax_console.server import TraxUIApp, ui_get, ui_post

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

        # Test HTTP takeover -> pick -> return_control roundtrip
        ack = http_drv.request_takeover(takeover_id="tk-http-1", reason="HTTP test")
        assert ack["ok"] is True
        assert http_drv.get_control_authority()["control_owner"] == "operator"
        pick = http_drv.operator_pick_object(takeover_id="tk-http-1", object_id="obj-cup-a", command_id="c1")
        assert pick["ok"] is True
        assert pick["verified_hold"] is True
        ret = http_drv.return_control(takeover_id="tk-http-1")
        assert ret["ok"] is True
        assert http_drv.get_control_authority()["control_owner"] == "policy"

        # Test Console `/trax/execution` SPA route and `/api/execution/*` JSON endpoints
        ui_app = TraxUIApp(SceneConfig.from_dict(cfg_d), fixture_drv, tmp_path / "ui_ws")
        try:
            page_res = ui_get(ui_app, "/trax/execution", {})
            assert page_res.status == 200
            st_res = ui_get(ui_app, "/trax/api/execution/state", {})
            assert st_res.status == 200
            st_json = json.loads(st_res.body.decode("utf-8"))
            assert st_json["state"] == "idle"

            tk_res = ui_post(ui_app, "/trax/api/execution/takeover", json.dumps({"reason": "UI button"}).encode("utf-8"))
            assert json.loads(tk_res.body.decode("utf-8"))["ok"] is True
            sel_res = ui_post(ui_app, "/trax/api/execution/select_target", json.dumps({"object_id": "obj-cup-a"}).encode("utf-8"))
            assert json.loads(sel_res.body.decode("utf-8"))["ok"] is True
            pk_res = ui_post(ui_app, "/trax/api/execution/pick_selected", b"{}")
            assert json.loads(pk_res.body.decode("utf-8"))["verified_hold"] is True
            hb_res = ui_post(
                ui_app,
                "/trax/api/execution/return_control",
                json.dumps({"disposition": "order_override"}).encode("utf-8"),
            )
            assert json.loads(hb_res.body.decode("utf-8"))["ok"] is True
        finally:
            ui_app.close()
    finally:
        srv.shutdown()
        srv.server_close()
