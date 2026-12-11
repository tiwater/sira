"""Acceptance tests for WorkspaceRegistry UI/REST integration and Two-Phase CaP EKB governance views."""
from __future__ import annotations

import json
import os
from pathlib import Path
import threading

import pytest

from sira.config import SceneConfig
from sira.host_driver import FixtureHostDriver
from sira.knowledge_base import AuditTraceStore, ExecutableKnowledgeBase
from sira.workspace_registry import WorkspaceRegistry
from sira_console.server import SiraUIApp, create_ui_server, ui_get, ui_post

DIST = Path(__file__).resolve().parents[1] / "ui/python/sira_console/static/dist"


def _make_app(tmp_path: Path) -> tuple[SiraUIApp, Path]:
    cfg_d = SceneConfig.from_file("examples/single_cup_coffee_config.json").to_dict()
    cfg_d["budget"].update(deployment_scope="fixture", allow_sim_reset=True, allow_live_actuation=True)
    cfg = SceneConfig.from_dict(cfg_d)
    driver = FixtureHostDriver(cfg)
    ws_root = tmp_path / "workspaces"
    reg = WorkspaceRegistry(ws_root)
    reg.create(
        "ladder-simpler-v01",
        name="LADDER SimplerEnv",
        project_group="LADDER",
        sub_board="simplerenv_long",
        embodiment_id="fixture",
        evidence_tier="fixture",
        description="Isolated LADDER workspace",
    )
    app = SiraUIApp(cfg, driver, tmp_path / "default_ws", workspaces_root=ws_root)
    return app, ws_root


def _seed_ladder_ekb(ws_dir: Path, contract_sha: str) -> None:
    kb = ExecutableKnowledgeBase(ws_dir)
    traces = AuditTraceStore(ws_dir)
    for idx, code_s in enumerate((
        "def run_policy(mcp, params):\n    return {'status': 'ok'}\n",
        "def run_policy(mcp, params):\n    return {'status': 'draft'}\n",
    )):
        p_s = f"Synthesize CaP policy #{idx}"
        r_s = f"```python\n{code_s}```"
        traces.append_llm_call({
            "call_id": idx + 1, "iter_index": idx, "origin": "llm_compile", "provider": "fixture", "model": "fixture-v1",
            "prompt": p_s, "prompt_chars": len(p_s), "raw_response": r_s, "response_chars": len(r_s), "extracted_source": code_s,
        })
    kb.record_empirical_calibration(
        embodiment_id="fixture",
        step_stats_by_tool={"move_ee": {"phys_steps_avg": 42.5, "phys_steps_max": 68.0}},
        gripper_widths_m=[0.0082, 0.0395],
    )
    kb.begin_session_branch("fixture", "pick_spoon")
    promo_ok = kb.promote_verified_skill_to_main(
        embodiment_id="fixture",
        evidence_source="fixture",
        mcp_tools_sha256=contract_sha,
        task_id="pick_spoon",
        task_instruction="Pick the spoon and place it on the towel",
        policy_source="def run_policy(mcp, params):\n    return {'status': 'ok'}\n",
        verify_result={"passed": True, "detail": "spoon_on_towel=True"},
        verified_seeds=(0, 1, 2),
        min_verified_seeds=2,
        regression_summary={"passed": 3, "total": 3, "all_passed": True, "failed_tasks": []},
        charter_satisfied=True,
    )
    assert promo_ok["promoted"] is True
    assert promo_ok["policy_version"] == "policy/v0.1.0"

    kb.record_blind_eval_receipt(
        policy_version="policy/v0.1.0",
        policy_sha256="a1b2c3d4e5f60123456789abcdef",
        mcp_tools_sha256=contract_sha,
        split_kind="unseen_blind",
        passed=21,
        total=24,
        online_llm_calls=0,
        notes="Held-out blind seed split",
    )

    kb.begin_session_branch("fixture", "place_mug")
    promo_blocked = kb.promote_verified_skill_to_main(
        embodiment_id="fixture",
        evidence_source="fixture",
        mcp_tools_sha256=contract_sha,
        task_id="place_mug",
        task_instruction="Place mug in sink",
        policy_source="def run_policy(mcp, params):\n    return {'status': 'draft'}\n",
        verify_result={"passed": True, "detail": "mug_in_sink=True"},
        verified_seeds=(0, 1),
        min_verified_seeds=2,
        regression_summary={
            "passed": 2,
            "total": 3,
            "all_passed": False,
            "failed_tasks": ["stack_cube"],
        },
    )
    assert promo_blocked["promoted"] is False
    assert promo_blocked["stage"] == "blocked_regression"


def test_workspace_registry_rest_api_and_ekb_isolation(tmp_path: Path) -> None:
    app, ws_root = _make_app(tmp_path)
    try:
        # 1. List grouped workspaces
        res = ui_get(app, "/sira/api/workspaces", {})
        assert res.status == 200
        catalog = json.loads(res.body)
        assert catalog["active_workspace_id"] == "default"
        assert "default" in catalog["grouped"]
        assert "LADDER" in catalog["grouped"]
        assert catalog["grouped"]["LADDER"][0]["workspace_id"] == "ladder-simpler-v01"

        # 2. Create a second workspace in RoboColiseum project_group
        create_res = ui_post(
            app,
            "/sira/api/workspaces",
            json.dumps(
                {
                    "workspace_id": "robocoliseum-p1",
                    "name": "RoboColiseum P1",
                    "project_group": "RoboColiseum",
                    "sub_board": "tabletop_arx",
                    "embodiment_id": "arx_x5",
                    "evidence_tier": "simulator",
                    "activate": False,
                }
            ).encode("utf-8"),
        )
        assert create_res.status == 201
        created = json.loads(create_res.body)
        assert created["workspace"]["project_group"] == "RoboColiseum"
        assert "RoboColiseum" in created["grouped"]
        assert (ws_root / "robocoliseum-p1" / "knowledge" / ".git").is_dir()

        # Duplicate creation without exist_ok -> 409 Conflict
        dup_res = ui_post(
            app,
            "/sira/api/workspaces",
            json.dumps({"workspace_id": "robocoliseum-p1"}).encode("utf-8"),
        )
        assert dup_res.status == 409

        # Invalid slug / path traversal -> 400 Bad Request
        for bad_id in ("../escape", "UPPER_CASE", "a/b", ""):
            bad_res = ui_post(
                app,
                "/sira/api/workspaces",
                json.dumps({"workspace_id": bad_id}).encode("utf-8"),
            )
            assert bad_res.status == 400
        assert ui_get(app, "/sira/w/..%2Fescape/api/kb/state", {}).status == 400
        assert ui_get(app, "/sira/w/nonexistent-ws/api/kb/state", {}).status == 404

        # 3. Seed Two-Phase CaP governance state in ladder-simpler-v01 ONLY
        ladder_ledger = json.loads(ui_get(app, "/sira/w/ladder-simpler-v01/api/audit/ledger", {}).body)
        contract_sha = (ladder_ledger.get("mcp_safety") or {}).get("tools_sha256") or "0123456789abcdef0123456789abcdef"
        _seed_ladder_ekb(ws_root / "ladder-simpler-v01", contract_sha)

        # Query ladder-simpler-v01 via /w/:workspaceId/api/kb/state (while active workspace is still 'default')
        ladder_kb_resp = ui_get(app, "/sira/w/ladder-simpler-v01/api/kb/state", {})
        assert ladder_kb_resp.status == 200
        raw_kb_text = ladder_kb_resp.body.decode("utf-8")
        assert str(tmp_path) not in raw_kb_text, "Must not leak private host filesystem paths"
        ladder_kb = json.loads(raw_kb_text)
        assert ladder_kb["workspace"]["workspace_id"] == "ladder-simpler-v01"
        assert ladder_kb["policy_semver_tags"] == ["policy/v0.1.0"]
        assert ladder_kb["latest_policy_version"] == "policy/v0.1.0"
        assert ladder_kb["next_policy_semver"] == "policy/v0.1.1"
        assert ladder_kb["mounted_skills"] == ["pick_spoon"]
        assert ladder_kb["gate2_summary"]["verified_main_count"] == 1
        assert ladder_kb["gate2_summary"]["active_mounted_count"] == 1
        assert ladder_kb["gate2_summary"]["blocked_regression_count"] == 1
        assert ladder_kb["gate2_summary"]["blocked_skills"][0]["skill_name"] == "place_mug"
        assert ladder_kb["gate2_summary"]["blocked_skills"][0]["regressed_tasks"] == ["stack_cube"]

        # Runtime FACTS.md empirical calibration
        cal = ladder_kb["facts_calibration"]
        assert len(cal) == 1
        assert cal[0]["empirical_step_calibration"]["move_ee"] == {"avg": 42.5, "max": 68.0}
        assert cal[0]["observed_gripper_width_range_m"] == [0.0082, 0.0395]

        # Stage-2 BENCHMARK_LOG.md evaluation receipts
        eval_entries = ladder_kb["benchmark_log_entries"]
        assert len(eval_entries) == 1
        assert eval_entries[0]["policy_version"] == "policy/v0.1.0"
        assert eval_entries[0]["split_kind"] == "unseen_blind"
        assert eval_entries[0]["passed"] == 21 and eval_entries[0]["total"] == 24
        assert eval_entries[0]["zero_online_code_gen"] is True

        # Audit ledger also exposes cap_governance for Audit & Governance view
        ladder_audit = json.loads(ui_get(app, "/sira/w/ladder-simpler-v01/api/audit/ledger", {}).body)
        assert ladder_audit["cap_governance"]["latest_policy_version"] == "policy/v0.1.0"
        assert ladder_audit["cap_governance"]["gate2_summary"]["blocked_regression_count"] == 1
        assert len(ladder_audit["cap_governance"]["benchmark_log_entries"]) == 1

        # 4. Verify robocoliseum-p1 is strictly isolated (0 leaked tags, 0 leaked skills, 0 leaked eval logs)
        robo_kb = json.loads(
            ui_get(app, "/sira/api/kb/state", {"X-Sira-Workspace-Id": "robocoliseum-p1"}).body
        )
        assert robo_kb["workspace"]["workspace_id"] == "robocoliseum-p1"
        assert robo_kb["policy_semver_tags"] == []
        assert robo_kb["next_policy_semver"] == "policy/v0.1.0"
        assert robo_kb["skills"] == []
        assert robo_kb["benchmark_log_entries"] == []

        # 5. Switch active workspace via POST /api/workspaces/switch
        sw_res = ui_post(
            app,
            "/sira/api/workspaces/switch",
            json.dumps({"workspace_id": "ladder-simpler-v01"}).encode("utf-8"),
        )
        assert sw_res.status == 200
        assert app.active_workspace_id == "ladder-simpler-v01"
        active_kb = json.loads(ui_get(app, "/sira/api/kb/state", {}).body)
        assert active_kb["latest_policy_version"] == "policy/v0.1.0"
    finally:
        app.close()


def test_browser_workspace_switcher_routing_and_cap_governance_views(tmp_path: Path) -> None:
    pw = pytest.importorskip("playwright.sync_api")
    if not (DIST / "index.html").is_file():
        pytest.skip("Build UI bundle first (npm --prefix ui run build)")

    app, ws_root = _make_app(tmp_path)
    ladder_ledger = json.loads(ui_get(app, "/sira/w/ladder-simpler-v01/api/audit/ledger", {}).body)
    contract_sha = (ladder_ledger.get("mcp_safety") or {}).get("tools_sha256") or "0123456789abcdef0123456789abcdef"
    _seed_ladder_ekb(ws_root / "ladder-simpler-v01", contract_sha)

    server = create_ui_server(app, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    chromium_exec = os.getenv("SIRA_TEST_CHROMIUM") or os.getenv("TRAX_TEST_CHROMIUM")
    try:
        with pw.sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                executable_path=chromium_exec,
                args=["--enable-unsafe-swiftshader"],
            )
            page = browser.new_page(viewport={"width": 1360, "height": 900})
            errors: list[str] = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))

            base_url = f"http://127.0.0.1:{server.server_port}/sira"

            # 1. Deep-link directly to /sira/w/ladder-simpler-v01/knowledge
            page.goto(f"{base_url}/w/ladder-simpler-v01/knowledge", wait_until="domcontentloaded")
            pw.expect(page.get_by_role("button", name="policy/v0.1.0")).to_be_visible(timeout=15000)
            pw.expect(page.get_by_text("move_ee: 42.5/68 steps")).to_be_visible()
            pw.expect(page.get_by_text("[0.0082, 0.0395] m")).to_be_visible()
            pw.expect(page.get_by_role("button", name="1 mounted · 1 blocked")).to_be_visible()

            # Switch to Eval Log (BENCHMARK_LOG.md) tab
            page.get_by_role("tab", name="Eval Log (1)").click()
            pw.expect(page.get_by_text("unseen_blind")).to_be_visible()
            pw.expect(page.get_by_text("21/24")).to_be_visible()
            pw.expect(page.get_by_text("87.5%")).to_be_visible()
            pw.expect(page.get_by_text("0 LLM")).to_be_visible()

            # 2. Navigate to Skills under /w/ladder-simpler-v01/skills
            page.get_by_role("button", name="Skills", exact=True).click()
            pw.expect(page).to_have_url(f"{base_url}/w/ladder-simpler-v01/skills")
            pw.expect(page.get_by_text("skills.invoke")).to_be_visible()
            pw.expect(page.get_by_text("Gate-2 pass (3/3)")).to_be_visible()

            # 3. Navigate to Audit -> CaP Governance (/w/ladder-simpler-v01/governance)
            page.goto(f"{base_url}/w/ladder-simpler-v01/governance", wait_until="domcontentloaded")
            pw.expect(page.get_by_text("Gate-2 Regression Hold — Blocked from EKB main merge")).to_be_visible(
                timeout=15000
            )
            pw.expect(page.get_by_text("regressed_tasks: [stack_cube]")).to_be_visible()

            # 4. Open Workspace Switcher grouped by project_group & create a new isolated workspace
            page.get_by_role("button", name="Switch workspace: LADDER SimplerEnv").click()
            pw.expect(page.get_by_text("LADDER", exact=True)).to_be_visible()
            page.get_by_role("button", name="New workspace").click()
            page.get_by_label("Workspace ID").fill("robocoliseum-eval-01")
            page.get_by_label("Display name").fill("RoboColiseum Eval 01")
            page.get_by_label("Project group").fill("RoboColiseum")
            page.get_by_label("Sub-board").fill("tabletop_v1")
            page.get_by_role("button", name="Create workspace").click()

            pw.expect(page).to_have_url(f"{base_url}/w/robocoliseum-eval-01/governance", timeout=15000)
            pw.expect(page.get_by_role("button", name="Switch workspace: RoboColiseum Eval 01")).to_be_visible()
            pw.expect(page.get_by_text("Gate-2 Regression Hold")).to_have_count(0)
            assert not errors, f"Unexpected browser page errors: {errors}"
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
        app.close()


def test_radar_builder_honors_unrun_axes_without_legacy_receipt_fallbacks(tmp_path: Path) -> None:
    """Axes with scope=='unrun' or empty receipt_path must render clean 0.0 without reading legacy receipts."""
    from sira_console.handlers.radar_builder import build_multi_radar_views

    # Plant legacy-named files under tmp_path/receipts to prove radar_builder NEVER reads them when unrun/empty.
    fake_root = tmp_path / "receipts"
    for legacy_rel in (
        "ladder-robotarena-long/robotarena_long_lite_4tasks_v21_es41_open_vocab_dino_wm_summary.json",
        "robocoliseum-20261207/v3_9_es421_5case_verify_summary.json",
        "robocoliseum-20261206/finemanip_all8_panel_summary.json",
        "robodojo-eval-20261207/gate6-v21/panel_report.json",
    ):
        p = fake_root / legacy_rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(
                {
                    "passed_final_rate": 0.99,
                    "four_board_equal_weighted_pbw": 0.88,
                    "per_board_pbw": {"finemanip": 0.9, "wbc": 0.9, "crsemb": 0.9, "dexmanip": 0.9},
                    "aggregate": {"populated_dimensions": {"Generalization": {"mean_score_100": 95.0}}},
                }
            ),
            encoding="utf-8",
        )

    progress = json.loads(
        (Path(__file__).resolve().parents[1] / "benchmarks/receipts/leaderboard-progress.json").read_text(
            encoding="utf-8"
        )
    )
    # Force every axis to clean-slate unrun / 0.0 / empty receipt_path
    for ax in progress["axes"]:
        ax["sira_value"] = 0.0
        ax["scope"] = "unrun"
        ax["receipt_path"] = ""

    views = build_multi_radar_views(fake_root, progress)
    for ax in views["overall_radar"]["axes"]:
        assert ax["sira_value"] == 0.0, f"Overall radar axis {ax['axis_id']} leaked non-zero score: {ax}"
        assert ax["scope"] == "unrun"
        assert ax["receipt_path"] == ""

    for board in views["board_radars"]:
        assert board["headline_sira"] == 0.0, f"Board {board['board_id']} leaked non-zero headline: {board}"
        for ax in board["axes"]:
            assert ax["sira_value"] == 0.0, f"Sub-radar axis {ax['axis_id']} leaked non-zero score: {ax}"
            assert ax["scope"] == "unrun"
            assert ax["receipt_path"] == ""


def test_sira_e3hm_persisted_offline_diagnostics_and_heldout_quarantine(tmp_path: Path) -> None:
    """sira-e3hm: diagnostics API surfaces persisted seen_dev CLI outcomes/receipts while keeping live
    idle state distinct and strictly quarantining held-out Stage-2 receipts and symlink/traversal paths."""
    app, ws_root = _make_app(tmp_path)
    try:
        ws_dir = ws_root / "ladder-simpler-v01"
        rec_dir = ws_dir / "recordings"
        rec_dir.mkdir(parents=True, exist_ok=True)
        run_id = "evolve-8e35be29b07246cb938a60ed56371432"
        ev_id = f"s1-pour_coffee_midair-it0-s1--{run_id}-1796793292381940691"
        ep_name = f"sira-evidence-{ev_id}.json"
        diag_name = f"system-diagnosis-diag-it0-s1-pour_coffee_midair---{run_id}.json"
        out_name = f"stage1-outcome--{run_id}.json"
        (rec_dir / ep_name).write_text(
            json.dumps({
                "evidence_id": ev_id, "task_id": "pour_coffee_midair", "seed": 1,
                "split_kind": "seen_dev", "skill_sha256": "a" * 64, "task_passed": False,
            }),
            encoding="utf-8",
        )
        (rec_dir / diag_name).write_text(
            json.dumps({
                "evidence_id": ev_id, "split_kind": "seen_dev", "route": "path_2_system_diagnosis",
                "reason": "perception_target_ambiguity",
            }),
            encoding="utf-8",
        )
        (rec_dir / out_name).write_text(
            json.dumps({
                "evolve_run_id": run_id, "split_kind": "seen_dev", "phase": "system_diagnosis",
                "policy_version": None, "promoted_skill_path": None,
            }),
            encoding="utf-8",
        )
        # Plant held-out Stage-2 receipt + forged s1-named unseen_blind receipt + symlink escape
        s2_name = "sira-evidence-s2-pour_coffee_midair-s9-0-1796799999999999999.json"
        (rec_dir / s2_name).write_text(
            json.dumps({"evidence_id": "s2-secret", "split_kind": "unseen_blind", "secret_score": 42}),
            encoding="utf-8",
        )
        forged_name = f"sira-evidence-s1-secret-it0-s9--evolve-{'b' * 32}-1796799999999999999.json"
        (rec_dir / forged_name).write_text(
            json.dumps({"evidence_id": f"s1-secret-it0-s9--evolve-{'b' * 32}-1796799999999999999", "split_kind": "unseen_blind", "secret_score": 99}),
            encoding="utf-8",
        )
        outside = tmp_path / "outside.json"
        outside.write_text(json.dumps({"split_kind": "seen_dev", "secret": True}), encoding="utf-8")
        sym_name = f"sira-evidence-s1-sym-it0-s0--evolve-{'c' * 32}-1796799999999999998.json"
        (rec_dir / sym_name).symlink_to(outside)

        # 1. Live state stays idle/distinct while persisted diagnostics surfaces offline CLI run
        live = json.loads(ui_get(app, "/sira/w/ladder-simpler-v01/api/evolve/state", {}).body)
        assert live.get("executed_runs", []) == []

        traces = json.loads(ui_get(app, "/sira/w/ladder-simpler-v01/api/diagnostics/traces", {}).body)
        runs = traces["offline_runs"]
        assert len(runs) == 1, f"Expected only seen_dev run, got {runs}"
        row = runs[0]
        assert row["run_id"] == run_id
        assert row["task"] == "pour_coffee_midair" and row["seed"] == 1
        assert row["skill_sha256"] == "a" * 64 and row["passed"] is False
        assert row["phase"] == "system_diagnosis" and row["promotion"] is False
        assert row["receipt"] == ep_name and row["diagnosis"] == diag_name
        assert row["workspace_has_stage2_receipts"] is True

        # 2. Scoped receipt endpoint serves seen_dev episode + diagnosis, rejects held-out/forged/symlink/traversal
        ep_res = ui_get(app, f"/sira/w/ladder-simpler-v01/api/diagnostics/receipt?name={ep_name}", {})
        assert ep_res.status == 200 and json.loads(ep_res.body)["evidence_id"] == ev_id
        diag_res = ui_get(app, f"/sira/w/ladder-simpler-v01/api/diagnostics/receipt?name={diag_name}", {})
        assert diag_res.status == 200 and json.loads(diag_res.body)["route"] == "path_2_system_diagnosis"

        for blocked in (s2_name, forged_name, sym_name, "../workspace.json", ""):
            res = ui_get(app, f"/sira/w/ladder-simpler-v01/api/diagnostics/receipt?name={blocked}", {})
            assert res.status == 404, f"Quarantined receipt `{blocked}` was exposed (status={res.status})"
    finally:
        app.close()

