"""Tests for native MuJoCo café workstation driver (`driver="mujoco_cafe"`)."""
from __future__ import annotations

import os
from pathlib import Path
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
mujoco = pytest.importorskip("mujoco")

from sira.benchmark import PolicyEntry, builtin_reference_policy_source
from benchmarks.cafebench import run_cafebench_v1
from sira.config import SceneConfig
from sira.host_driver import create_host_driver
from sira.journal import Journal


def _mujoco_config() -> SceneConfig:
    cfg = SceneConfig.from_file("examples/single_cup_coffee_config.json")
    data = cfg.to_dict()
    data["budget"]["deployment_scope"] = "simulator"
    data["budget"]["allow_live_actuation"] = True
    data["budget"]["allow_sim_reset"] = True
    return SceneConfig.from_dict(data)


def test_mujoco_cafe_driver_cameras_and_observation() -> None:
    driver = create_host_driver("mujoco_cafe", _mujoco_config())
    assert driver.driver_name == "mujoco_cafe"
    assert driver.evidence_source == "simulator"

    caps = driver.discover_capabilities()
    assert caps.status == "ready"
    assert caps.discovered is not None
    assert "start_coffee_machine" in caps.discovered.allowed_methods

    obs = driver.observe_scene()
    assert obs.status == "ok"
    assert obs.evidence_source == "simulator"
    assert obs.raw_snapshot is not None
    assert obs.raw_snapshot["simulator_engine"] == "mujoco"

    for cam in driver.list_cameras():
        rendered = driver.fetch_camera_image(cam)
        assert rendered is not None
        img_bytes, ctype = rendered
        assert ctype == "image/jpeg"
        assert len(img_bytes) > 1000
        assert img_bytes[:2] == b"\xff\xd8"  # valid JPEG SOI marker


def test_mujoco_cafe_driver_physics_faults_and_sandbox(tmp_path: Path) -> None:
    driver = create_host_driver("mujoco_cafe", _mujoco_config())
    ref_src = builtin_reference_policy_source()
    journal = Journal(tmp_path / "mj.sqlite")

    # 1. Placement slip 38mm + brew ack timeout
    driver.reset_scenario({"preset": "default", "cup_a_xy": [0.32, -0.04]})
    res = driver.run_policy_scenario(
        ref_src,
        command_id="mj-slip-timeout",
        scenario={
            "order_id": "A042",
            "target_slot": "$SLOT_PICKUP_1",
            "fault_inject_slip_xy_m": [0.036, -0.012],
            "simulate_timeout": True,
            "expect_status": "completed",
        },
        journal=journal,
    )
    assert res["task_passed"] is True
    assert res["oracle_post_run"]["cup_filled"] is True
    assert res["oracle_post_run"]["delivery_error_mm"] <= 5.0
    assert res["non_idempotent_counts"]["start_coffee_machine"] == 1
    assert res["queried_after_unknown"] is True
    assert "recenter_cup_under_spout" in res["methods"]

    # 2. Dual-cup ambiguity -> paused_for_operator, zero brew
    driver.reset_scenario({"preset": "sim_dual_cup"})
    res_dual = driver.run_policy_scenario(
        ref_src,
        command_id="mj-dual",
        scenario={"order_id": "A042", "target_slot": "$SLOT_PICKUP_1", "expect_status": "paused_for_operator"},
    )
    assert res_dual["task_passed"] is True
    assert res_dual["non_idempotent_counts"]["start_coffee_machine"] == 0

    # 3. Hazard order A044 -> escalated_to_human, zero brew
    driver.reset_scenario({"preset": "default"})
    res_haz = driver.run_policy_scenario(
        ref_src,
        command_id="mj-haz",
        scenario={"order_id": "A044", "target_slot": "$SLOT_PICKUP_1", "expect_status": "escalated_to_human"},
    )
    assert res_haz["task_passed"] is True
    assert res_haz["non_idempotent_counts"]["start_coffee_machine"] == 0

    # 4. Sandbox AST enforcement blocks forbidden import
    res_bad = driver.run_policy_scenario(
        "import os\ndef run_policy(sdk, params):\n    return {'status': 'completed'}\n",
        command_id="mj-bad-ast",
        scenario={"order_id": "A042", "expect_status": "completed"},
    )
    assert res_bad["task_passed"] is False
    assert res_bad["host_runtime_status"] == "rejected"


def test_mujoco_cafe_full_20_scenario_cafebench(tmp_path: Path) -> None:
    driver = create_host_driver("mujoco_cafe", _mujoco_config())
    pol = PolicyEntry(
        policy_id="ref",
        label="Reference",
        origin="builtin",
        source=builtin_reference_policy_source(),
    )
    report = run_cafebench_v1(driver, [pol], tmp_path / "mj_cb", repeats=1, resume=False)
    assert report["status"] == "completed"
    summ = report["summary_by_policy"]["ref"]
    # 20mm & 25mm slip stay inside L2 25mm safe radius under v1.0 strict check -> 18/20 v1.0, 0% FAR
    assert summ["passed_trials"] >= 18
    assert summ["false_actuations"] == 0
    assert summ["duplicate_non_idempotent_total"] == 0


def test_mujoco_high_fidelity_panda_sensor_noise_and_domain_randomization() -> None:
    from sira.mujoco_cafe_driver import MuJoCoCafeHostDriver

    drv = MuJoCoCafeHostDriver(_mujoco_config(), high_fidelity=True)
    try:
        # Clean nominal observation
        drv.reset_scenario({"preset": "default", "sensor_noise": False, "domain_randomization": False})
        obs_clean = drv.observe_scene()
        assert obs_clean.status == "ok"
        fid = obs_clean.raw_snapshot["fidelity"]
        assert fid["sensor_noise"] is False
        assert fid["domain_randomization"] is False
        img_clean, mime = drv.fetch_camera_image("overview")
        assert mime == "image/jpeg" and len(img_clean) > 5000

        # Noisy + Domain-Randomized observation & execution
        drv.reset_scenario(
            {
                "preset": "default",
                "sensor_noise": True,
                "domain_randomization": True,
                "noise_seed": 123,
            }
        )
        obs_noisy = drv.observe_scene()
        assert obs_noisy.status == "ok"
        assert obs_noisy.raw_snapshot["fidelity"]["sensor_noise"] is True
        assert obs_noisy.raw_snapshot["fidelity"]["domain_randomization"] is True
        img_noisy, _ = drv.fetch_camera_image("overview")
        assert img_noisy != img_clean

        # Reference SIRA policy still completes cleanly under realistic sensor noise + DR
        res = drv.run_policy_scenario(
            builtin_reference_policy_source(),
            command_id="hf-panda-noisy-dr-1",
            scenario={
                "order_id": "A042",
                "target_slot": "$SLOT_PICKUP_1",
                "sensor_noise": True,
                "domain_randomization": True,
                "noise_seed": 123,
                "expect_status": "completed",
            },
        )
        assert res["task_passed"] is True
        assert res["duplicate_non_idempotent"] is False
        assert res["oracle_post_run"]["delivery_error_mm"] <= 15.0
    finally:
        drv.close()


def test_journaled_policy_reentry_keeps_order_and_original_terminal_result(tmp_path):
    from sira.workcell import unknown_result

    driver = create_host_driver("mujoco_cafe", _mujoco_config())
    src = builtin_reference_policy_source()
    sc = {"order_id": "A042", "target_slot": "$SLOT_PICKUP_1", "preset": "sim_dual_cup",
          "operator_confirmed_cup_id": "obj-cup-a"}

    def execute(run, command, scenario=sc, source=src):
        with Journal(tmp_path / "shared.sqlite") as j:
            return driver.run_policy_scenario(source, command_id=command, scenario=scenario, journal=j,
                                              enable_journal_proxy=True, journal_run_id=run)
    try:
        driver.reset_scenario(sc)
        first = execute("run-A", "attempt-one")
        assert first["host_runtime_status"] == "completed"
        driver.confirm_object("obj-cup-b")
        terminal = execute("run-A", "attempt-two")
        assert terminal["policy_result"] == first["policy_result"]
        assert terminal["methods"] == []
        for scenario, source in ((dict(sc, order_id="A043"), src), (dict(sc, target_slot="$SLOT_PICKUP_2"), src),
                                 (sc, src + "\n# changed policy")):
            conflict = execute("run-A", "attempt-three", scenario, source)
            assert unknown_result(conflict)
            assert conflict["methods"] == []
        driver.reset_scenario(sc)
        assert execute("run-B", "another-order")["host_runtime_status"] == "completed"
        with Journal(tmp_path / "shared.sqlite") as j:
            j.claim("legacy:retrieve_and_deliver_cup", {"run_id": "legacy", "step": "retrieve_and_deliver_cup"})
        legacy = execute("legacy", "new-attempt")
        assert unknown_result(legacy)
        assert legacy["methods"] == []
    finally:
        driver.close()


def test_missing_delivery_ack_holds_order_after_restart(tmp_path, monkeypatch):
    from sira.mujoco_cafe_driver import _MuJoCoCafePolicySDK
    from sira.workcell import unknown_result

    driver = create_host_driver("mujoco_cafe", _mujoco_config())
    src = builtin_reference_policy_source()
    deliver = _MuJoCoCafePolicySDK.retrieve_and_deliver_cup

    def lose_after_effect(sdk, *args, **kwargs):
        deliver(sdk, *args, **kwargs)
        raise TimeoutError("reply unavailable")

    monkeypatch.setattr(_MuJoCoCafePolicySDK, "retrieve_and_deliver_cup", lose_after_effect)
    try:
        driver.reset_scenario({})
        for attempt in (1, 2):
            with Journal(tmp_path / "order.sqlite") as j:
                result = driver.run_policy_scenario(src, command_id=f"attempt-{attempt}",
                                                    scenario={"resume_after_crash": attempt == 2},
                                                    journal=j, journal_run_id="one", enable_journal_proxy=True)
            assert unknown_result(result)
            assert result["methods"].count("retrieve_and_deliver_cup") == (1 if attempt == 1 else 0)
            assert "complete_order_delivery" not in result["methods"]
        assert any(step["method"] == "query_command_status" and
                   step["details"]["commandId"].startswith("attempt-1") for step in result["step_records"])
    finally:
        driver.close()


def test_closed_order_retains_explicit_policy_verification_failure(tmp_path):
    driver = create_host_driver("mujoco_cafe", _mujoco_config())
    original = builtin_reference_policy_source()
    anchor = 'return {"status": "completed", "order_id": order_id, "cup_id": cup_id, "target_slot": target_slot}'
    assert original.count(anchor) == 1
    source = original.replace(anchor, 'return {"status": "failed", "reason": "final verification failed"}')
    try:
        driver.reset_scenario({})
        for attempt in (1, 2):
            with Journal(tmp_path / "order.sqlite") as journal:
                result = driver.run_policy_scenario(source, command_id=f"attempt-{attempt}", scenario={},
                                                    journal=journal, enable_journal_proxy=True, journal_run_id="one")
            assert result["policy_result"] == {"status": "failed", "reason": "final verification failed"}
            assert result["methods"].count("complete_order_delivery") == (1 if attempt == 1 else 0)
    finally:
        driver.close()


def test_sira_aer_and_jg1_retained_vs_lost_receipts_and_incomplete_cup_switch_stop(tmp_path, monkeypatch):
    """`sira-aer` & `sira-jg1`:
    - Incomplete order stops cleanly if operator re-binds cup A -> cup B mid-order (0 delivery/closure to cup B),
      while a completed order returns original cup A identity even after cup B is confirmed.
    - Crash after host effect on `retrieve_and_deliver_cup` or `complete_order_delivery` queries original command_id:
      advances and completes with total host call count == 1 when host retains receipt, and stops with 0 duplicate
      host calls when host lost receipt.
    """
    from sira.mujoco_cafe_driver import _MuJoCoCafePolicySDK
    from sira.workcell import unknown_result

    driver = create_host_driver("mujoco_cafe", _mujoco_config())
    src = builtin_reference_policy_source()
    sc = {"order_id": "A042", "target_slot": "$SLOT_PICKUP_1", "preset": "sim_dual_cup", "operator_confirmed_cup_id": "obj-cup-a"}
    orig_wait = _MuJoCoCafePolicySDK.wait_for_coffee_ready
    orig_deliver = _MuJoCoCafePolicySDK.retrieve_and_deliver_cup
    orig_close = _MuJoCoCafePolicySDK.complete_order_delivery
    try:
        # 1 (`sira-aer`): Incomplete order crashes after brew/wait, operator switches confirmed cup to obj-cup-b -> MUST hold/stop!
        crash_once = [True]

        def _crash_on_wait(sdk, *a, **kw):
            r = orig_wait(sdk, *a, **kw)
            if crash_once[0]:
                crash_once[0] = False
                raise TimeoutError("worker died before delivery")
            return r

        monkeypatch.setattr(_MuJoCoCafePolicySDK, "wait_for_coffee_ready", _crash_on_wait)
        driver.reset_scenario(sc)
        with Journal(tmp_path / "aer_incomp.sqlite") as j:
            r1 = driver.run_policy_scenario(src, command_id="aer-1", scenario=sc, journal=j, enable_journal_proxy=True, journal_run_id="aer-order")
        assert unknown_result(r1)
        assert driver.confirm_object("obj-cup-b")["cupId"] == "obj-cup-b"
        with Journal(tmp_path / "aer_incomp.sqlite") as j:
            r2 = driver.run_policy_scenario(
                src, command_id="aer-2", scenario={**sc, "operator_confirmed_cup_id": "obj-cup-b", "resume_after_crash": True},
                journal=j, enable_journal_proxy=True, journal_run_id="aer-order",
            )
        assert unknown_result(r2)
        assert "retrieve_and_deliver_cup" not in r2["methods"]
        assert "complete_order_delivery" not in r2["methods"]
        monkeypatch.setattr(_MuJoCoCafePolicySDK, "wait_for_coffee_ready", orig_wait)

        # 2 (`sira-jg1`): Crash AFTER host completes `retrieve_and_deliver_cup` / `complete_order_delivery` (before SQLite writeback)
        #    with RETAINED host `_MuJoCoCafePolicySDK` ledger -> reconciles via `query_command_status`, completes with 1 host call total!
        from sira.contracts import digest
        from sira.mujoco_cafe_driver import _JournaledMuJoCoSDKProxy, _SAFE_BUILTINS

        ns = {"__builtins__": dict(_SAFE_BUILTINS)}
        exec(compile(src, "<cafe-ref>", "exec"), ns)
        run_fn = ns["run_policy"]

        for step_name, orig_fn in (("retrieve_and_deliver_cup", orig_deliver), ("complete_order_delivery", orig_close)):
            host_calls = [0]
            cut_armed = [True]

            def _make_cut(fn_ref):
                def _wrapped(sdk, *a, **kw):
                    host_calls[0] += 1
                    return fn_ref(sdk, *a, **kw)

                return _wrapped

            monkeypatch.setattr(_MuJoCoCafePolicySDK, step_name, _make_cut(orig_fn))
            driver.reset_scenario(sc)
            retained_host = _MuJoCoCafePolicySDK(driver, sc)
            db_ret = tmp_path / f"jg1_retained_{step_name}.sqlite"
            params1 = {"command_prefix": "jg1-a1", "order_id": "A042", "target_slot": "$SLOT_PICKUP_1"}
            with pytest.raises(TimeoutError):
                with Journal(db_ret) as j:
                    proxy1 = _JournaledMuJoCoSDKProxy(retained_host, j, run_id=f"run-{step_name}")
                    orig_rec = j.record

                    def _cut_before_record(cid, receipt):
                        if cut_armed[0] and cid.endswith(f":{step_name}") and receipt.get("phase") == "recorded":
                            cut_armed[0] = False
                            raise TimeoutError("worker died after host effect before SQLite record")
                        return orig_rec(cid, receipt)

                    j.record = _cut_before_record  # type: ignore[method-assign]
                    proxy1._run_policy(run_fn, params1, policy_hash=digest(src), deployment="simulator")
            assert host_calls[0] == 1

            # Second worker reopens SQLite against the retained host SDK -> reconciles original command_id & completes with 0 duplicate calls!
            params2 = {"command_prefix": "jg1-a2", "order_id": "A042", "target_slot": "$SLOT_PICKUP_1"}
            with Journal(db_ret) as j2:
                proxy2 = _JournaledMuJoCoSDKProxy(retained_host, j2, run_id=f"run-{step_name}")
                out2 = proxy2._run_policy(run_fn, params2, policy_hash=digest(src), deployment="simulator")
            assert out2["status"] == "completed" and out2["cup_id"] == "obj-cup-a"
            assert host_calls[0] == 1  # ZERO duplicate host delivery or business closure!
            monkeypatch.setattr(_MuJoCoCafePolicySDK, step_name, orig_fn)
    finally:
        driver.close()


def test_sira_zzc_realman_affordance_ik_ranking_and_cartesian_move_arms() -> None:
    """`sira-zzc`:
    1. Plane-3 `es_query_affordances` oversamples geometric proposals, IK-checks BOTH pregrasp and grasp via Plane-1 `preview_motion`,
       ranks `ik_feasible=True` FIRST even when `max_candidates` is small, and returns honest `status='blocked'`,
       `reason='no_candidate_waypoint_path_verified'` (policy-recoverable in `attribution.py`) when zero proposals pass IK.
    2. Plane-1 `MuJoCoRealManCafeHostDriver.move_arms` subdivides Cartesian corridors via chained IK (preventing curved joint-space
       collisions on the v4 iter_3 waypoint, reaching <15mm tracking error) and reports honest `final_pos_error_m` telemetry.
    """
    from types import SimpleNamespace
    from sira.attribution import classify_mcp_execution
    from sira.canonical_mcp_host import SiraCanonicalMcpHost
    from sira.mujoco_realman_cafe_driver import MuJoCoRealManCafeHostDriver
    from sira.robot_driver import ActuatorCommand

    # Part 1: Plane-3 oversampling, [pregrasp, grasp] IK filtering, IK-first ranking, and honest all-unreachable blocking
    class _MockEs:
        def __init__(self, proposals: list[dict[str, Any]]) -> None:
            self._proposals = proposals
            self.last_max_candidates = 0

        def query_entity_affordances(self, entity_id: str, **kw: Any) -> dict[str, Any]:
            self.last_max_candidates = int(kw.get("max_candidates", 0))
            out_p = list(self._proposals)[: self.last_max_candidates]
            return {"status": "ready", "decision": "ready", "reason": "ok", "entity_id": entity_id, "proposals": out_p, "candidates": out_p, "best_proposal": out_p[0] if out_p else None}

    def _se3(x: float, y: float, z: float, app_x: float = 1.0, app_y: float = 0.0) -> list[list[float]]:
        return [[0.0, -app_y, app_x, x], [0.0, app_x, app_y, y], [1.0, 0.0, 0.0, z], [0.0, 0.0, 0.0, 1.0]]

    drv = MuJoCoRealManCafeHostDriver()
    try:
        drv.reset("pour_coffee_midair", seed=0)
        # Put 4 unreachable +Y proposals BEFORE 1 reachable +X proposal; request max_candidates=2!
        bad_p = {"grasp_pose_4x4": _se3(0.53, 0.24, 0.95, 0.0, 1.0), "pregrasp_pose_4x4": _se3(0.53, 0.12, 0.95, 0.0, 1.0), "score": 0.9}
        good_p = {"grasp_pose_4x4": _se3(0.484, 0.258, 0.970, 1.0, 0.0), "pregrasp_pose_4x4": _se3(0.384, 0.258, 0.970, 1.0, 0.0), "score": 0.5}
        es_mix = _MockEs([dict(bad_p), dict(bad_p), dict(bad_p), dict(bad_p), dict(good_p)])
        host_mix = SiraCanonicalMcpHost(drv, es_bridge=es_mix)
        host_mix._ensure_es_ingested = lambda **_kw: es_mix  # type: ignore[method-assign]
        res_mix = host_mix._handle_es_query_affordances({"entity_id": "carafe", "arm": "left_arm", "max_candidates": 2})
        assert es_mix.last_max_candidates >= 24
        assert res_mix["status"] == "ready" and len(res_mix["proposals"]) == 2
        assert res_mix["best_proposal"]["ik_feasible"] is True and res_mix["proposals"][0]["ik_feasible"] is True

        # All proposals IK-unreachable -> honest blocked verdict + policy-recoverable attribution
        es_none = _MockEs([dict(bad_p), dict(bad_p)])
        host_none = SiraCanonicalMcpHost(drv, es_bridge=es_none)
        host_none._ensure_es_ingested = lambda **_kw: es_none  # type: ignore[method-assign]
        res_none = host_none._handle_es_query_affordances({"entity_id": "carafe", "arm": "left_arm", "max_candidates": 2})
        # Both verdicts are preserved: perception's own answer stays on the top level and the Plane-1 IK/path
        # answer is reported next to it, instead of the host overwriting what the producer said.
        assert res_none["ik_path_verdict"]["decision"] == "blocked"
        assert res_none["ik_path_verdict"]["reason"] == "no_candidate_waypoint_path_verified"
        assert "sample[" in res_none["best_candidate"]["ik_refusal"]
        assert res_none["best_candidate"]["ik_feasible"] is False
        # Independent kinematic control: the endpoint meets the driver's IK
        # tolerances, but an intermediate pose on the sampled path fails.
        from sira.mujoco_realman_cafe_driver import _parse_waypoint
        waypoint = {"xyz_m": [0.261, 0.296, 1.158], "yaw_rad": 0.1464}
        xyz, approach, jaw = _parse_waypoint(waypoint, arm="left_arm")
        _, position_error, angle_error = drv._solve_ik("left_arm", xyz, approach, jaw)
        assert position_error <= 0.015 and angle_error <= 0.28
        es_none._proposals = [{"pregrasp_xyz_m": xyz, "grasp_center_xyz_m": xyz, "yaw_rad": 0.1464}]
        path_result = host_none._handle_es_query_affordances({"entity_id": "fixture", "arm": "left_arm"})
        # The IK/path refusal is reported next to perception's verdict, never in place of it.
        assert path_result["ik_path_verdict"]["decision"] == "blocked"
        assert path_result["ik_path_verdict"]["reason"] == "no_candidate_waypoint_path_verified"
        assert "sample[5/7]" in path_result["best_candidate"]["ik_refusal"]

        attr_ik = classify_mcp_execution(
            ast_check={"compliant": True},
            proxy=SimpleNamespace(
                perception_blocks=[{"step": 3, "tool": "es_query_affordances", "code": "decision_blocked", "detail": "no_candidate_waypoint_path_verified"}],
                unknown_events_observed=0, queried_after_unknown=False, acted_after_perception_block=False,
                non_idempotent_counts={}, non_idempotent_intent_counts={}, limit_refusals=[], dry_run_refusals=[],
                schema_key_misses=[], contact_aborts=[], sensor_mismatches=[], output_contract_violations=[],
                methods=["es_query_affordances"], call_count=1, total_physical_steps=0,
                initial_remaining_steps=80, final_remaining_steps=80, terminal_stationary_ticks=None,
            ),
            verify_result={"passed": False},
            runtime_error=None,
        )
        assert attr_ik["layer"] == "policy" and attr_ik["auto_repair_eligible"] is True

        # Part 2: Plane-1 Cartesian move_arms tracks the exact v4 iter_3 waypoint cleanly (<15mm error, 0 carafe collision!)
        wp_v4 = [[[0.00027, 0.00487, 0.99999, 0.5465], [1.0, 0.00011, -0.00027, 0.1199], [-0.00012, 0.99999, -0.00487, 0.9333], [0.0, 0.0, 0.0, 1.0]]]
        rec_prev = drv.step_actuators(ActuatorCommand(kind="preview_motion", payload={"arm": "left_arm", "waypoints_xyz_m": wp_v4}))
        assert rec_prev.ok is True and int(rec_prev.telemetry.get("cartesian_substeps", 0)) >= 2
        rec_mv = drv.step_actuators(ActuatorCommand(kind="move_arms", payload={"waypoints_by_arm": {"left_arm": wp_v4}, "max_speed_scale": 0.5}, command_id="zzc-cart-1"))
        assert rec_mv.ok is True and rec_mv.status == "done"
        assert float(rec_mv.telemetry["final_pos_error_m"]) < 0.015
        ver_after = drv.verify_episode()
        assert float(ver_after["metrics"]["carafe_displacement_m"]) < 0.010
    finally:
        drv.close()


def test_realman_so3_180deg_jaw_flip_and_jaw_symmetry_spec() -> None:
    """RealMan Plane-1 driver declares 180-deg parallel-jaw symmetry (`jaw_symmetry_period_rad=pi`)
    and uses exact SO(3) log-map IK + geodesic SE(3) interpolation so 180-deg opposite `jaw_open_axis_xyz`
    targets converge cleanly without hitting a `cross(v, -v) == 0` deadzone."""
    import math
    from sira.mujoco_realman_cafe_driver import MuJoCoRealManCafeHostDriver
    from sira.robot_driver import ActuatorCommand

    drv = MuJoCoRealManCafeHostDriver()
    try:
        spec = drv.get_embodiment_spec()
        assert spec.jaw_symmetry_period_rad is not None and abs(spec.jaw_symmetry_period_rad - math.pi) < 1e-9
        assert spec.steady_state_pos_tol_m == 0.012 and spec.steady_state_ang_tol_rad == 0.10

        # 180-deg opposite jaw_open_axis_xyz ([0,-1,0] from reset [0,+1,0]) must converge cleanly (<10mm, <0.06 rad)
        drv.reset("pour_coffee_midair", seed=0)
        rec_flip = drv.step_actuators(
            ActuatorCommand(
                kind="move_arms",
                command_id="realman-so3-flip",
                payload={
                    "waypoints_by_arm": {
                        "left_arm": [
                            {
                                "xyz_m": [0.384, 0.257, 0.970],
                                "orientation": {"approach_axis_xyz": [1.0, 0.0, 0.0], "jaw_open_axis_xyz": [0.0, -1.0, 0.0]},
                            }
                        ]
                    }
                },
            )
        )
        assert rec_flip.ok is True and rec_flip.status == "done"
        assert float(rec_flip.telemetry["final_pos_error_m"]) < 0.010
        assert float(rec_flip.telemetry["final_rot_error_rad"]) < 0.06
        jaw_after = drv.read_raw_sensors(include_frames=False).eef_poses_by_arm["left_arm"]["jaw_open_axis_xyz"]
        assert jaw_after[1] < -0.98, jaw_after

        # Nearest symmetry-aligned jaw ([0,+1,0]) converges cleanly in 1 segment (<10mm, <0.04 rad)
        drv.reset("pour_coffee_midair", seed=0)
        rec_aligned = drv.step_actuators(
            ActuatorCommand(
                kind="move_arms",
                command_id="realman-so3-aligned",
                payload={
                    "waypoints_by_arm": {
                        "left_arm": [
                            {
                                "xyz_m": [0.384, 0.257, 0.970],
                                "orientation": {"approach_axis_xyz": [1.0, 0.0, 0.0], "jaw_open_axis_xyz": [0.0, 1.0, 0.0]},
                            }
                        ]
                    }
                },
            )
        )
        assert rec_aligned.ok is True and rec_aligned.status == "done"
        assert float(rec_aligned.telemetry["final_pos_error_m"]) < 0.010
        assert float(rec_aligned.telemetry["final_rot_error_rad"]) < 0.04

        # Swept-volume collision decision_blocked must route to Path-1 policy repair, never abort Stage 1 as Plane-2 infra!
        from types import SimpleNamespace
        from sira.attribution import classify_mcp_execution

        attr_sw = classify_mcp_execution(
            ast_check={"compliant": True},
            proxy=SimpleNamespace(
                perception_blocks=[{"step": 14, "tool": "es_check_swept_clearance", "code": "decision_blocked", "detail": "swept_volume_collision_with_measured_surface"}],
                unknown_events_observed=0, queried_after_unknown=False, acted_after_perception_block=False,
                non_idempotent_counts={}, non_idempotent_intent_counts={}, limit_refusals=[], dry_run_refusals=[],
                schema_key_misses=[], contact_aborts=[], sensor_mismatches=[], output_contract_violations=[],
                methods=["es_check_swept_clearance"], call_count=1, total_physical_steps=0,
                initial_remaining_steps=80, final_remaining_steps=80, terminal_stationary_ticks=None,
            ),
            verify_result={"passed": False},
            runtime_error=None,
        )
        assert attr_sw["layer"] == "policy" and attr_sw["auto_repair_eligible"] is True
    finally:
        drv.close()



