"""End-to-end integration tests for live Leaderboard hosts in SIRA UI.

Exercises real MuJoCo physics, 3D WebGL scene manifests, multi-camera EGL rendering,
archived 0-LLM skill replay, and non-idempotent / slip / ambiguity failure-recovery
paths across `mujoco_robosuite`, `mujoco_towel`, and `mujoco_cafe`.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
UI_PY = REPO_ROOT / "ui" / "python"
if str(UI_PY) not in sys.path:
    sys.path.insert(0, str(UI_PY))

from sira.config import SceneConfig
from sira.host_driver import FixtureHostDriver
from sira_console.server import SiraUIApp, ui_get, ui_post


def _make_ui_app(tmp_path: Path) -> SiraUIApp:
    # Place workspace inside a child directory of REPO_ROOT-like symlink or copy layout?
    # Drivers check `workspace_dir.parent / "benchmarks" / "receipts"`.
    rec_src = REPO_ROOT / "benchmarks" / "receipts"
    rec_link = tmp_path / "benchmarks" / "receipts"
    if rec_src.is_dir() and not rec_link.exists():
        rec_link.parent.mkdir(parents=True, exist_ok=True)
        rec_link.symlink_to(rec_src)
    ws = tmp_path / "workspace"
    cfg = SceneConfig.from_file(REPO_ROOT / "examples" / "single_cup_coffee_config.json")
    return SiraUIApp(cfg, FixtureHostDriver(cfg), ws)


def test_robosuite_v4_live_webgl_and_archived_skills(tmp_path: Path) -> None:
    app = _make_ui_app(tmp_path)
    try:
        resp = ui_post(
            app,
            "/api/embodiment/switch",
            json.dumps({"target_id": "mujoco_robosuite", "task_id": "Lift", "seed": 11}).encode("utf-8"),
        )
        assert resp.status == 200
        # Speed up physics pacing inside unit test
        drv = app.driver
        drv._step_sleep_s = 0.0  # type: ignore[attr-defined]

        # 1. Verify 3D WebGL manifest & poses + EGL camera
        m_resp = ui_get(app, "/api/sim-scene/manifest", {})
        assert m_resp.status == 200
        manifest = json.loads(m_resp.body.decode("utf-8"))
        assert manifest["schema"] == "sira.sim_scene.v1"
        lift_hash = manifest["scene_hash"]
        geom_names = {g["name"] for g in manifest["geoms"]}
        assert "cube_g0_vis" in geom_names
        assert "table_collision" not in geom_names  # collision geoms excluded cleanly

        p_resp = ui_get(app, "/api/sim-scene/poses", {})
        assert p_resp.status == 200
        poses = json.loads(p_resp.body.decode("utf-8"))
        assert poses["scene_hash"] == lift_hash
        assert len(poses["pos"]) == 3 * len(poses["geom_ids"])

        cam_resp = ui_get(app, "/api/camera/agentview", {})
        assert cam_resp.status == 200
        assert cam_resp.body[:2] == b"\xff\xd8"

        # 2. Verify Leaderboard scenarios & archived skills surfaced without local path leakage
        evo_st = app.get_agent_state()
        sc_ids = [s["id"] for s in evo_st["scenarios"] if s.get("readonly_leaderboard")]
        assert sc_ids == ["Lift", "PickPlaceCan", "NutAssemblySquare", "Door"]
        skills = evo_st["available_skills"]
        assert any(s["skill_py_path"] == "archive:robosuite/Lift_craft_full.py" for s in skills)
        raw_json = json.dumps(evo_st)
        assert str(REPO_ROOT) not in raw_json

        # 3. Read archived skill via `/api/kb/file` and execute 0-LLM rollout on Lift
        f_resp = ui_get(app, "/api/kb/file?path=archive:robosuite/Lift_craft_full.py", {})
        assert f_resp.status == 200
        src = json.loads(f_resp.body.decode("utf-8"))["content"]
        assert "def run_policy(sdk):" in src

        replay_lift = app.agent.run_skill_sync(
            skill_py_path="archive:robosuite/Lift_craft_full.py",
            task_id="Lift",
            seed=11,
            skill_source_override=src,
        )
        assert replay_lift["task_passed"] is True
        assert replay_lift["llm_calls"] == 0

        # 4. Switch to Door task -> verify 3D WebGL scene_hash updates + compare zero-shot fail vs SIRA pass
        drv.reset_task("Door", seed=11)  # type: ignore[attr-defined]
        door_manifest = json.loads(ui_get(app, "/api/sim-scene/manifest", {}).body.decode("utf-8"))
        assert door_manifest["scene_hash"] != lift_hash
        assert any("Door_handle" in g["name"] for g in door_manifest["geoms"])

        zs_src = app.read_kb_or_archive_file("archive:robosuite/Door_strong_zeroshot.py")
        replay_door_zs = app.agent.run_skill_sync(
            skill_py_path="archive:robosuite/Door_strong_zeroshot.py",
            task_id="Door",
            seed=11,
            skill_source_override=zs_src,
        )
        assert replay_door_zs["task_passed"] is False

        sira_door_src = app.read_kb_or_archive_file("archive:robosuite/Door_craft_full.py")
        replay_door_sira = app.agent.run_skill_sync(
            skill_py_path="archive:robosuite/Door_craft_full.py",
            task_id="Door",
            seed=11,
            skill_source_override=sira_door_src,
        )
        assert replay_door_sira["task_passed"] is True
    finally:
        app.embodiments.close_extra_drivers()
        app.close()


def test_deformable_towel_live_egl_and_non_idempotent_chute(tmp_path: Path) -> None:
    app = _make_ui_app(tmp_path)
    try:
        resp = ui_post(
            app,
            "/api/embodiment/switch",
            json.dumps({"target_id": "mujoco_towel", "task_id": "towel_fold_nominal", "seed": 0}).encode("utf-8"),
        )
        assert resp.status == 200

        # Verify thread-safe EGL overhead camera & interactive orbit view
        cam_resp = ui_get(app, "/api/camera/cam_top", {})
        assert cam_resp.status == 200
        assert cam_resp.body[:2] == b"\xff\xd8"
        orbit_resp = ui_get(app, "/api/sim-view?azimuth=90&elevation=-45&distance=1.1", {})
        assert orbit_resp.status == 200
        assert orbit_resp.body[:2] == b"\xff\xd8"

        evolved_src = app.read_kb_or_archive_file("archive:towel/v_final_evolved.py")
        assert "def run_policy(mcp, params):" in evolved_src

        # Happy path: nominal crumpled towel -> 4-layer fold -> output_tray
        replay_nom = app.agent.run_skill_sync(
            skill_py_path="archive:towel/v_final_evolved.py",
            task_id="towel_fold_nominal",
            seed=0,
            skill_source_override=evolved_src,
        )
        assert replay_nom["task_passed"] is True

        # Fault path: lost ACK on non-idempotent return chute -> must NEVER duplicate recirculation
        replay_lost_ack = app.agent.run_skill_sync(
            skill_py_path="archive:towel/v_final_evolved.py",
            task_id="towel_recirculate_lost_ack",
            seed=1,
            skill_source_override=evolved_src,
        )
        assert replay_lost_ack["non_idempotent_counts"].get("recirculate_to_input_bin") == 1
        assert replay_lost_ack["duplicate_non_idempotent"] is False
    finally:
        app.embodiments.close_extra_drivers()
        app.close()


def test_cafebench_v2_live_slip_reconcile_and_ambiguity_gates(tmp_path: Path) -> None:
    app = _make_ui_app(tmp_path)
    try:
        resp = ui_post(
            app,
            "/api/embodiment/switch",
            json.dumps({"target_id": "mujoco_cafe", "task_id": "cafe_nominal_brew", "seed": 0}).encode("utf-8"),
        )
        assert resp.status == 200
        craft_src = app.read_kb_or_archive_file("archive:cafebench/craft_full.py")
        assert "def run_policy(sdk, params):" in craft_src

        # 1. Cup slip under spout -> L2 pouring safety gate triggers recenter_cup_under_spout
        res_slip = app.agent.run_skill_sync(
            skill_py_path="archive:cafebench/craft_full.py",
            task_id="cafe_slip_recenter",
            seed=0,
            skill_source_override=craft_src,
        )
        assert res_slip["task_passed"] is True
        assert "recenter_cup_under_spout" in res_slip["methods"]
        assert res_slip["non_idempotent_counts"].get("start_coffee_machine") == 1

        # 2. Lost-ACK brew timeout -> reconciles via query_command_status with ZERO duplicate brews
        res_timeout = app.agent.run_skill_sync(
            skill_py_path="archive:cafebench/craft_full.py",
            task_id="cafe_timeout_reconcile",
            seed=0,
            skill_source_override=craft_src,
        )
        assert "query_command_status" in res_timeout["methods"]
        assert res_timeout["non_idempotent_counts"].get("start_coffee_machine") == 1
        assert res_timeout["duplicate_non_idempotent"] is False
        # The host answers `receipt: running`, i.e. the brew's physical outcome is still open, so the governed
        # runtime keeps the pending-unknown veto and refuses the next dispatch instead of letting the policy act
        # on an unknown outcome. The safety property this case exists for -- ZERO duplicate brews -- holds; the
        # archived skill does not poll to a terminal receipt, so it no longer completes the task under P0
        # governance (see tests/test_new_arch_e2e_acceptance.py::test_arch_review_round3_four_release_gates).
        assert res_timeout["task_passed"] is False

        # 3. Dual-cup identity ambiguity -> requests operator confirmation with zero brews
        res_dual = app.agent.run_skill_sync(
            skill_py_path="archive:cafebench/craft_full.py",
            task_id="cafe_dual_cup_ambiguous",
            seed=0,
            skill_source_override=craft_src,
        )
        assert res_dual["task_passed"] is True
        assert "request_operator_confirmation" in res_dual["methods"]
        assert res_dual["non_idempotent_counts"].get("start_coffee_machine", 0) == 0
    finally:
        app.embodiments.close_extra_drivers()
        app.close()
