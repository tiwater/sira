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
