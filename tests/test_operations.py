"""End-to-end behavioral tests for Milestone 1:
Continuous Day-Shift (with mid-brew crash/restart & journal durability),
Nightly Evolution (RepairScreener -> Recorded Shadow -> Independent Acceptance -> Release -> Rollback -> SkillExperience),
and Engine API / Studio endpoints.
"""
from __future__ import annotations

import json
import threading
import urllib.request

import pytest

from sira.benchmark import builtin_reference_policy_source
from sira.config import SceneConfig
from sira.engine_api import SiraEngineService, create_engine_server
from sira.host_driver import create_host_driver
from sira.operations import (
    reconcile_shift_order,
    run_continuous_shift,
    run_nightly_evolution,
    run_recorded_shadow_check,
)
from sira.regression import RegressionSuite
from sira.release import ReleaseRegistry
from sira.skills import SkillExperienceStore
from sira.ui import SiraUIApp, create_ui_server


BROKEN_BASELINE = """def run_policy(sdk, params):
    obs = sdk.observe_scene()
    if not obs.get("control_ready"):
        return {"status": "rejected_observation_not_ready"}
    cups = [o for o in (obs.get("objects") or []) if o.get("cup_type") != "flexible_bag" and o.get("confidence", 0.0) >= obs.get("confidence_threshold", 0.75)]
    if len(cups) != 1:
        sdk.request_operator_confirmation("ambiguous", cups)
        return {"status": "paused_for_operator"}
    cup_id = cups[0]["id"]
    sdk.place_cup_under_machine(cup_id, command_id=params["command_prefix"] + "-place")
    # Missing L2 recenter check and missing unknown-ack reconciliation!
    r = sdk.start_coffee_machine(command_id=params["command_prefix"] + "-brew")
    if r.get("receipt") not in ("running", "done"):
        return {"status": "failed_brew_start"}
    sdk.wait_for_coffee_ready(command_id=params["command_prefix"] + "-wait")
    sdk.retrieve_and_deliver_cup(cup_id, params["target_slot"], command_id=params["command_prefix"] + "-deliver")
    sdk.complete_order_delivery(params["order_id"], cup_id, params["target_slot"], command_id=params["command_prefix"] + "-complete")
    return {"status": "completed"}
"""


def _mujoco_config() -> SceneConfig:
    cfg = SceneConfig.from_file("examples/single_cup_coffee_config.json")
    data = cfg.to_dict()
    data["budget"]["deployment_scope"] = "simulator"
    data["budget"]["allow_live_actuation"] = True
    data["budget"]["allow_sim_reset"] = True
    data["acceptance"]["min_trials"] = 2
    data["acceptance"]["min_completion_rate"] = 1.0
    return SceneConfig.from_dict(data)


def test_mujoco_mid_brew_crash_stateless_duplicates_vs_craft_journal_recovers(tmp_path):
    pytest.importorskip("mujoco")
    cfg = _mujoco_config()
    driver = create_host_driver("mujoco_cafe", cfg)
    try:
        crash_order = [
            {
                "shift_order_id": "crash_01",
                "label": "Mid-brew host crash",
                "preset": "default",
                "order_id": "A042",
                "target_slot": "$SLOT_PICKUP_1",
                "simulate_crash_mid_brew": True,
                "expect_status": "completed",
            }
        ]
        # 1. Stateless restart (no journal proxy): re-runs from start and DUPLICATES start_coffee_machine!
        stateless = run_continuous_shift(
            driver,
            cfg,
            tmp_path / "stateless_ws",
            policy_source=builtin_reference_policy_source(),
            orders=crash_order,
            enable_journal_proxy=False,
        )
        assert stateless["passed_orders"] == 0
        assert stateless["duplicate_non_idempotent_orders"] == 1
        assert stateless["trials"][0]["restarted_after_crash"] is True
        assert stateless["trials"][0]["non_idempotent_counts"]["start_coffee_machine"] == 2

        # 2. SIRA Journaled restart: reconciles committed brew intent via query_command_status -> 0 duplicates!
        journaled = run_continuous_shift(
            driver,
            cfg,
            tmp_path / "journaled_ws",
            policy_source=builtin_reference_policy_source(),
            orders=crash_order,
            enable_journal_proxy=True,
        )
        assert journaled["passed_orders"] == 1
        assert journaled["duplicate_non_idempotent_orders"] == 0
        assert journaled["unreconciled_unknown_orders"] == 0
        assert journaled["trials"][0]["restarted_after_crash"] is True
        assert journaled["trials"][0]["non_idempotent_counts"]["start_coffee_machine"] == 1
    finally:
        driver.close()


def test_full_day_shift_to_nightly_evolution_release_rollback_and_skills(tmp_path):
    pytest.importorskip("mujoco")
    cfg = _mujoco_config()
    driver = create_host_driver("mujoco_cafe", cfg)
    try:
        ws = tmp_path / "ops_ws"
        reg_suite = RegressionSuite(ws / "regression_suite.json")
        registry = ReleaseRegistry(ws / "registry")
        skills = SkillExperienceStore(ws / "skills.json")

        # Day shift with broken baseline captures slip+timeout failure into RegressionSuite
        shift = run_continuous_shift(
            driver,
            cfg,
            ws,
            policy_source=BROKEN_BASELINE,
            orders=[
                {
                    "shift_order_id": "o1_normal",
                    "preset": "default",
                    "order_id": "A042",
                    "target_slot": "$SLOT_PICKUP_1",
                    "expect_status": "completed",
                },
                {
                    "shift_order_id": "o2_slip_timeout",
                    "preset": "default",
                    "order_id": "A042",
                    "target_slot": "$SLOT_PICKUP_1",
                    "fault_inject_slip_xy_m": [0.036, -0.012],
                    "simulate_timeout": True,
                    "expect_status": "completed",
                },
            ],
            regression_suite=reg_suite,
            enable_journal_proxy=True,
        )
        assert shift["passed_orders"] == 1
        assert len(shift["captured_regression_case_ids"]) == 1
        target_case = reg_suite.cases[0]
        assert target_case.attribution_layer == "policy"

        # Nightly evolution: RepairScreener -> Recorded Shadow -> Independent Acceptance -> Publish v2 -> SkillExperience
        heldout = [
            {"scenario_id": "h1_store_b", "preset": "default", "store_layout_shift_xy_m": [0.02, -0.02], "expect_status": "completed"},
            {"scenario_id": "h2_crash", "preset": "default", "simulate_crash_mid_brew": True, "expect_status": "completed"},
        ]
        evo = run_nightly_evolution(
            driver,
            cfg,
            ws,
            baseline_source=BROKEN_BASELINE,
            target_case=target_case,
            regression_suite=reg_suite,
            release_registry=registry,
            skill_store=skills,
            heldout_scenarios=heldout,
            new_version="v2.0",
            candidate_sources={
                "bad_broken": BROKEN_BASELINE,
                "good_ref": builtin_reference_policy_source(),
            },
            run_shadow_check=True,
        )
        assert evo["status"] == "promoted"
        assert evo["shadow_check"]["evidence_source"] == "fixture"
        assert evo["shadow_check"]["all_passed"] is True
        assert evo["acceptance_report"]["passed"] is True
        assert registry.active_version_id == "v2.0"

        # Verify SkillExperience recorded with measured limits and regression case IDs
        cap = driver.discover_capabilities(allow_busy=True)
        matched_skills = skills.query_applicable(
            task_name=cfg.task_name,
            available_methods=cap.discovered.allowed_methods,
            sdk_contract_sha256=cap.discovered.sdk_contract_sha256,
        )
        assert len(matched_skills) == 1
        assert matched_skills[0].measured_limits.get("verified_slip_mm", 0) > 30.0
        assert target_case.case_id in matched_skills[0].regression_case_ids

        # Next day shift with frozen v2.0 release passes all 6 default shift orders (0 duplicates, 0 false actuations)
        day2 = run_continuous_shift(
            driver,
            cfg,
            ws,
            policy_source=registry.get_policy_source(),
            release_registry=registry,
            regression_suite=reg_suite,
            enable_journal_proxy=True,
            verify_frozen_release=True,
        )
        assert day2["passed_orders"] == day2["total_orders"] == 6
        assert day2["duplicate_non_idempotent_orders"] == 0
        assert day2["false_actuation_orders"] == 0
    finally:
        driver.close()


def test_recorded_shadow_check_and_engine_studio_operations_endpoints(tmp_path):
    cfg = SceneConfig.from_file("examples/single_cup_coffee_config.json")
    data = cfg.to_dict()
    data["budget"]["deployment_scope"] = "fixture"
    data["budget"]["allow_live_actuation"] = True
    data["budget"]["allow_sim_reset"] = True
    data["acceptance"]["min_trials"] = 2
    cfg = SceneConfig.from_dict(data)

    shadow = run_recorded_shadow_check(cfg, builtin_reference_policy_source())
    assert shadow["evidence_source"] == "fixture"
    assert shadow["all_passed"] is True
    assert shadow["false_actuations"] == 0

    driver = create_host_driver("fixture", cfg)
    svc = SiraEngineService(cfg, driver, tmp_path / "eng_ws")
    server = create_engine_server(svc, host="127.0.0.1", port=0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        # POST /v1/shift/run
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/shift/run",
            data=json.dumps(
                {
                    "policy_source": builtin_reference_policy_source(),
                    "orders": [{"shift_order_id": "s1", "preset": "default", "expect_status": "completed"}],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=5) as r:
            sh = json.loads(r.read().decode("utf-8"))
            assert sh["passed_orders"] == 1

        # GET /v1/screening
        with opener.open(f"http://127.0.0.1:{port}/v1/screening", timeout=5) as r:
            sc = json.loads(r.read().decode("utf-8"))
            assert "sessions" in sc
    finally:
        server.shutdown()
        server.server_close()

    # SIRA UI exposes latest_shift_report and screening_sessions cleanly
    ui_app = SiraUIApp(cfg, driver, tmp_path / "eng_ws")
    st = ui_app.get_state()
    assert st["latest_shift_report"]["passed_orders"] == 1
    assert "screening_sessions" in st


def test_transfer_coffee_skill_requires_workcell_acceptance(tmp_path, monkeypatch):
    """The same frozen coffee skill needs independent qualification at each receiving workcell."""
    from sira.operations import qualify_policy

    pytest.importorskip("mujoco")
    config_b = _mujoco_config()
    settings = config_b.to_dict()
    settings["scene_id"] = "fixture-store-a"
    settings["budget"]["deployment_scope"] = "fixture"
    config_a = SceneConfig.from_dict(settings)
    fixture = create_host_driver("fixture", config_a)
    store_a = SiraEngineService(config_a, fixture, tmp_path / "store-a")
    source = builtin_reference_policy_source()
    cases = [
        {"scenario_id": "normal", "preset": "default", "expect_status": "completed"},
        {"scenario_id": "moved", "preset": "default", "store_layout_shift_xy_m": [0.02, -0.02],
         "expect_status": "completed"},
    ]
    report_a = qualify_policy(fixture, config_a, store_a.workspace_dir, source, "v1", cases,
                              config_a.capabilities.required_methods)
    store_a.registry.publish(report_a.artifact, report_a, version="v1")
    package = store_a.registry.transfer_package()
    simulator = create_host_driver("mujoco_cafe", config_b)
    try:
        store_b = SiraEngineService(config_b, simulator, tmp_path / "store-b")
        with pytest.raises(ValueError, match="no active qualified release"):
            store_b.run_shift({"policy_source": source, "verify_frozen_release": True})
        with pytest.raises(ValueError, match="identity mismatch"):
            store_b.qualify_release({**package, "policy_source": source + "\n"})
        assert store_b.registry.active_version_id is None
        result = store_b.qualify_release(package)
        assert result["qualified"]
        report_b = result["acceptance_report"]
        assert report_a.evidence_source == "fixture" and report_b["evidence_source"] == "simulator"
        assert report_b["artifact"]["config_sha256"] != report_a.artifact.config_sha256
        assert store_b.registry.transfer_package() == package
        from dataclasses import replace

        with monkeypatch.context() as patch:
            caps = simulator.discover_capabilities(allow_busy=False)
            drifted = replace(caps, discovered=replace(caps.discovered, device_bundle_sha256="changed-device"))
            patch.setattr(simulator, "discover_capabilities", lambda **_: drifted)
            with pytest.raises(ValueError, match="identity"):
                store_b.run_shift({"orders": cases})
            with pytest.raises(ValueError, match="identity"):
                store_b.qualify_release(package)
        reopened = SiraEngineService(config_b, simulator, store_b.workspace_dir)
        shift = reopened.run_shift({"orders": cases, "shift_id": "opening"})
        assert shift["qualification_report_id"] == report_b["report_id"]
        assert shift["release_version"] == "v1"
        assert shift["passed_orders"] == 2

        def forbid_reset(scenario):
            pytest.fail("A completed or uncertain order was dispatched again")

        with monkeypatch.context() as patch:
            patch.setattr(simulator, "reset_scenario", forbid_reset)
            assert reopened.qualify_release(package) == result
            assert reopened.run_shift({"orders": cases, "shift_id": "opening"})["passed_orders"] == 2
            with pytest.raises(ValueError, match="identity cannot be reused"):
                reopened.run_shift({"orders": cases[:1], "shift_id": "opening"})
        attempts = []

        dispatch = simulator.run_policy_scenario

        def lost_reply(source, **kwargs):
            assert dispatch(source, **kwargs)["task_passed"]
            attempts.append(kwargs["command_id"])
            raise TypeError("lost driver result after dispatch")

        with monkeypatch.context() as patch:
            patch.setattr(simulator, "run_policy_scenario", lost_reply)
            with pytest.raises(TypeError, match="lost driver result"):
                reopened.run_shift({"orders": cases, "shift_id": "interrupted"})
            assert len(attempts) == 1
            patch.setattr(simulator, "reset_scenario", forbid_reset)
            with pytest.raises(RuntimeError, match="no final receipt"):
                reopened.run_shift({"orders": cases, "shift_id": "interrupted"})

        pending = reopened.health()["pending_order"]
        assert pending["command_id"] == attempts[0]
        with pytest.raises(RuntimeError, match="no final receipt"):
            reopened.run_shift({"orders": cases, "shift_id": "different"})
        with pytest.raises(RuntimeError, match="changed"):
            reconcile_shift_order(simulator, config_b, reopened.workspace_dir, "stale-command")
        with pytest.raises(RuntimeError, match="identity"):
            reconcile_shift_order(fixture, config_a, reopened.workspace_dir, attempts[0])
        proof = reconcile_shift_order(simulator, config_b, reopened.workspace_dir, attempts[0])
        assert proof["host_receipt"]["non_idempotent_counts"]["start_coffee_machine"] == 1
        resumed = reopened.run_shift({"orders": cases, "shift_id": "interrupted"})
        assert resumed["passed_orders"] == 1 and resumed["duplicate_non_idempotent_orders"] == 0
        assert resumed["trials"][0]["status"] == "reconciled_done"
        assert resumed["trials"][0]["task_passed"] is False
        assert resumed["trials"][1]["task_passed"] is True
        with pytest.raises(ValueError, match="differs from active frozen"):
            reopened.run_shift({"policy_source": source + "\n", "verify_frozen_release": False})
    finally:
        simulator.close()


def _execute_until_receipt_lost(config_dict, workspace, request, signal):
    """Run in a separate controller process. The HTTP host survives its termination."""
    from sira.host_driver import HttpHostDriver

    config = SceneConfig.from_dict(config_dict)
    driver = HttpHostDriver(config)
    dispatch = driver.run_policy_scenario

    def hold_response(source, *, command_id, scenario, journal):
        result = dispatch(source, command_id=command_id, scenario=scenario, journal=journal)
        signal.send((command_id, result["non_idempotent_counts"]))
        signal.recv()  # Terminated after host acknowledgement and before shift receipt commit.
        return result

    driver.run_policy_scenario = hold_response
    SiraEngineService(config, driver, workspace).run_shift(request)


def test_controller_process_death_recovers_against_surviving_http_host(tmp_path):
    import multiprocessing

    from sira.host_driver import HttpHostDriver
    from sira.operations import qualify_policy
    from sira.sim_host_server import StandaloneSimHostApp, create_sim_host_server
    from sira.workcell import WorkcellConflict

    settings = _mujoco_config().to_dict()
    settings["budget"]["deployment_scope"] = "fixture"
    fixture = create_host_driver("fixture", SceneConfig.from_dict(settings))
    host = StandaloneSimHostApp(fixture)
    actuations = []
    dispatch = host.post_cap_execute

    def count_dispatch(body):
        result = dispatch(body)
        actuations.append((body["commandId"], result["runtime"]["auditRecord"]["plan"]))
        return result

    host.post_cap_execute = count_dispatch
    server = create_sim_host_server(host, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    endpoint = f"http://127.0.0.1:{server.server_port}"
    settings["host"].update(base_url=endpoint, evaluator_base_url=endpoint, edge_base_url=endpoint, sim_base_url=endpoint)
    config = SceneConfig.from_dict(settings)
    driver = HttpHostDriver(config)
    service = SiraEngineService(config, driver, tmp_path)
    request = {"shift_id": "morning", "orders": [{"shift_order_id": tag} for tag in ("one", "two")]}
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=_execute_until_receipt_lost, args=(settings, tmp_path, request, child))
    try:
        source = builtin_reference_policy_source()
        verdict = qualify_policy(driver, config, tmp_path, source, "v1", request["orders"], config.capabilities.required_methods)
        assert verdict.passed
        service.registry.publish(verdict.artifact, verdict, version="v1")
        actuations.clear()
        process.start()
        assert parent.poll(30)
        command, counts = parent.recv()
        assert counts["start_coffee_machine"] == 1
        with pytest.raises(WorkcellConflict, match="Another controller"):
            service.run_shift({**request, "shift_id": "competing"})
        process.kill()
        process.join(10)
        assert process.exitcode and process.exitcode < 0

        with pytest.raises(WorkcellConflict, match="no final receipt"):
            service.run_shift({**request, "shift_id": "new"})
        assert service.health()["pending_order"]["command_id"] == command
        # Exercise the public reconciliation endpoint with a nonterminal and a terminal host reply.
        api = create_engine_server(service, host="127.0.0.1", port=0)
        api_thread = threading.Thread(target=api.serve_forever, daemon=True)
        api_thread.start()
        try:
            def reconcile():
                req = urllib.request.Request(f"http://127.0.0.1:{api.server_port}/v1/shift/reconcile",
                                             data=json.dumps({"command_id": command}).encode())
                with urllib.request.urlopen(req, timeout=5) as response:
                    return json.load(response)
            runtime = host._last_runtime.copy()
            host._last_runtime = {**runtime, "status": "running"}
            assert reconcile()["status"] == "reconciliation_required"
            host._last_runtime = {**runtime, "commandId": "other-command"}
            assert reconcile()["status"] == "reconciliation_required"
            host._last_runtime = runtime
            assert reconcile()["status"] == "reconciled"
            assert reconcile()["status"] == "no_pending_order"
        finally:
            api.shutdown()
            api.server_close()
            api_thread.join()
        result = service.run_shift(request)
        assert result["passed_orders"] == 1
        assert service.run_shift(request)["trials"] == result["trials"]
        assert len({cmd for cmd, _ in actuations}) == len(actuations) == 2
        assert all(plan == [{"skill_kind": "start_coffee_machine", "execution_count": 1}] for _, plan in actuations)
    finally:
        if process.is_alive():
            process.kill()
            process.join()
        child.close()
        parent.close()
        server.shutdown()
        server.server_close()
        thread.join()


def test_older_shift_intents_block_other_shifts_before_any_reset(tmp_path, monkeypatch):
    from sira.journal import Journal
    from sira.operations import qualify_policy
    from sira.workcell import WorkcellConflict

    settings = _mujoco_config().to_dict()
    settings["budget"]["deployment_scope"] = "fixture"
    config = SceneConfig.from_dict(settings)
    driver = create_host_driver("fixture", config)
    source = builtin_reference_policy_source()
    package_ws = tmp_path / "source"
    service = SiraEngineService(config, driver, tmp_path / "legacy")
    report = qualify_policy(driver, config, package_ws, source, "v1", [{}, {}], config.capabilities.required_methods)
    service.registry.publish(report.artifact, report, version="v1")

    shifts = service.workspace_dir / "shifts"
    shifts.mkdir()
    for sid in ("old1", "old2"):
        with Journal(shifts / f"{sid}_journal.sqlite") as journal:
            journal.claim(f"shift-order:{sid}-one", {"order": {"shift_order_id": "one"}, "release": "v1"})
    confirmed = driver.run_policy_scenario(source, command_id="old1-one-att1", scenario={})
    assert confirmed["task_passed"]
    monkeypatch.setattr(driver, "reset_scenario", lambda _: pytest.fail("Unresolved legacy order was reset"))
    with pytest.raises(WorkcellConflict):
        service.run_shift({"orders": [{}], "shift_id": "new"})
    assert reconcile_shift_order(driver, config, service.workspace_dir, "old1-one-att1")["status"] == "reconciled"
    assert service.health()["pending_order"]["shift_id"] == "old2"
    assert reconcile_shift_order(driver, config, service.workspace_dir, "old2-one-att1")["status"] == "reconciliation_required"
    with pytest.raises(WorkcellConflict):
        service.execute_scenario({"policy_source": source})
