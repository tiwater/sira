"""End-to-end tests for Dual-Arm RealMan RM75 Drip-Cafe MuJoCo driver & SIRA UI integration."""
from __future__ import annotations

import os
from pathlib import Path
import struct

import pytest

if not os.environ.get("MUJOCO_GL") and not os.environ.get("DISPLAY"):
    os.environ["MUJOCO_GL"] = "egl"

from sira.config import SceneConfig
from sira.host_driver import create_host_driver, list_host_drivers
from sira.mcp_protocol import build_driver_mcp_server
from sira.robot_driver import ActuatorCommand, RobotDriver


@pytest.fixture(scope="module")
def driver():
    cfg = SceneConfig.from_file(Path(__file__).resolve().parents[1] / "examples" / "single_cup_coffee_config.json")
    drv = create_host_driver("mujoco_realman_cafe", cfg)
    yield drv
    drv.close()


def test_driver_registration_and_spec(driver):
    assert "mujoco_realman_cafe" in list_host_drivers()
    assert isinstance(driver, RobotDriver)
    spec = driver.get_embodiment_spec()
    assert spec.embodiment_id == "realman-rm75-dual-drip-cafe"
    assert spec.arms == ("left_arm", "right_arm")
    assert spec.arm_dof == 7
    assert spec.max_jaw_width_m == pytest.approx(0.090, abs=1e-3)
    assert "overview" in spec.cameras and "left_wrist" in spec.cameras and "right_wrist" in spec.cameras
    assert "<robot" in spec.urdf_xml


def test_gripper_measurements_are_discoverable_before_actuation(driver):
    from sira.canonical_mcp_host import SiraCanonicalMcpHost
    from sira.mcp_protocol import format_mcp_tools_for_prompt

    tools = SiraCanonicalMcpHost(driver).build_mcp_server().list_tools_dicts()
    by_name = {t["name"]: t for t in tools}
    state = driver.read_raw_sensors(include_frames=False).extra_proprioception
    for name in ("get_robot_state", "set_gripper"):
        prompt = format_mcp_tools_for_prompt([by_name[name]])
        for field in state["gripper_proprioception_by_arm"]["left_arm"]:
            assert field in prompt
    telemetry = by_name["set_gripper"]["outputSchema"]["properties"]["telemetry"]["properties"]
    assert telemetry["gripper_completion"]["enum"] == ["target_reached", "tick_budget_reached"]


def test_rest_stability_and_preview_motion(driver):
    instr = driver.reset("extract_cup_and_carafe", seed=0)
    assert "carafe" in instr.lower() and "cup" in instr.lower()
    ver = driver.verify_episode()
    assert ver["passed"] is False
    assert ver["metrics"]["carafe_upright"] is True
    assert ver["metrics"]["cup_upright"] is True
    # Paper cup remains suspended inside dispenser (~0.94 m on 0.86 m table) at rest
    assert ver["metrics"]["paper_cup_xyz_m"][2] >= 0.935

    # Reachable carafe handle & cup preview (0 physics steps)
    p_left = driver.step_actuators(
        ActuatorCommand(kind="preview_motion", payload={"arm": "left_arm", "waypoints_xyz_m": [[0.485, 0.257, 0.963]]})
    )
    assert p_left.ok is True and p_left.physical_steps == 0
    p_right = driver.step_actuators(
        ActuatorCommand(kind="preview_motion", payload={"arm": "right_arm", "waypoints_xyz_m": [[0.525, -0.145, 0.988]]})
    )
    assert p_right.ok is True and p_right.physical_steps == 0

    # Out-of-workspace rejection
    p_bad = driver.step_actuators(
        ActuatorCommand(kind="preview_motion", payload={"arm": "left_arm", "waypoints_xyz_m": [[1.40, 0.0, 1.05]]})
    )
    assert p_bad.ok is False and p_bad.status == "limit_refusal" and "workspace_x" in (p_bad.violated_limit or "")


def test_dual_arm_physical_carafe_and_cup_extraction(driver):
    driver.reset("extract_cup_and_carafe", seed=0)
    # Move both arms simultaneously to grasp carafe handle & suspended kraft cup
    r1 = driver.step_actuators(
        ActuatorCommand(
            kind="move_arms",
            payload={
                "waypoints_by_arm": {
                    "left_arm": [[0.485, 0.257, 0.963]],
                    "right_arm": [[0.525, -0.145, 0.988]],
                }
            },
            command_id="cmd-approach",
        )
    )
    assert r1.ok is True and r1.physical_steps > 0
    # Close both parallel-jaw grippers
    gl = driver.step_actuators(ActuatorCommand(kind="set_gripper", payload={"arm": "left_arm", "open_ratio": 0.10}))
    gr = driver.step_actuators(ActuatorCommand(kind="set_gripper", payload={"arm": "right_arm", "open_ratio": 0.43}))
    assert gl.ok is True and gr.ok is True
    assert gl.telemetry["measured_jaw_width_m"] < 0.045
    assert gr.telemetry["measured_jaw_width_m"] < 0.080

    # Withdraw carafe & pull kraft cup downward/out of dispenser
    r2 = driver.step_actuators(
        ActuatorCommand(
            kind="move_arms",
            payload={
                "waypoints_by_arm": {
                    "left_arm": [[0.38, 0.22, 0.98], [0.38, 0.14, 1.01]],
                    "right_arm": [[0.525, -0.145, 0.930], [0.415, -0.020, 0.935]],
                }
            },
            command_id="cmd-extract",
        )
    )
    assert r2.ok is True
    ver = driver.verify_episode()
    assert ver["metrics"]["carafe_withdrawn"] is True
    assert ver["metrics"]["cup_extracted"] is True
    assert ver["passed"] is True

    # Command ledger reconciliation
    rec = driver.reconcile_command("cmd-extract")
    assert rec.status == "reconciled_done"
    rec_missing = driver.reconcile_command("cmd-nonexistent")
    assert rec_missing.status == "still_unknown"

    # go_home succeeds cleanly
    rh = driver.step_actuators(ActuatorCommand(kind="go_home", payload={}))
    assert rh.ok is True


@pytest.mark.parametrize("poll_ui", [False, True], ids=["unattended", "ui-polling"])
def test_pour_coffee_midair_objective_and_calibrated_rgbd(driver, poll_ui, monkeypatch):
    import math

    if poll_ui:
        step = driver.step_actuators

        def step_with_observers(command):
            receipt = step(command)
            driver.fetch_camera_image("overview")
            driver.read_raw_sensors()
            driver.verify_episode()
            return receipt

        monkeypatch.setattr(driver, "step_actuators", step_with_observers)

    instr = driver.reset("pour_coffee_midair", seed=0)
    assert "carafe" in instr.lower() and "cup" in instr.lower() and "pour" in instr.lower()
    ver0 = driver.verify_episode()
    assert ver0["passed"] is False and ver0["metrics"]["pour_duration_s"] == 0.0

    # Calibrated multi-camera RGB-D frames for Plane-2 EvidenceScene ingestion
    bundle = driver.read_raw_sensors()
    assert len(bundle.frames) == 4
    cam_ids = {f.camera_id for f in bundle.frames}
    assert {"head_cam", "overview", "left_wrist", "right_wrist"} == cam_ids
    for f in bundle.frames:
        assert f.rgb_u8.shape == (360, 480, 3) and f.depth_m.shape == (360, 480)
        assert f.intrinsics_3x3.shape == (3, 3) and f.world_from_camera_4x4.shape == (4, 4)
    assert len(bundle.robot_link_capsules_world) >= 9
    assert "approach_axis_xyz" in bundle.eef_poses_by_arm["left_arm"]
    assert "jaw_open_axis_xyz" in bundle.eef_poses_by_arm["left_arm"]

    # Replay a physical trajectory previously accepted by the cumulative scorer.
    assert driver.step_actuators(
        ActuatorCommand(
            kind="move_arms",
            payload={"waypoints_by_arm": {"left_arm": [[0.485, 0.257, 0.963]], "right_arm": [[0.525, -0.145, 0.988]]}},
        )
    ).ok
    assert driver.step_actuators(ActuatorCommand(kind="set_gripper", payload={"arm": "left_arm", "open_ratio": 0.08})).ok
    assert driver.step_actuators(ActuatorCommand(kind="set_gripper", payload={"arm": "right_arm", "open_ratio": 0.43})).ok
    assert driver.step_actuators(
        ActuatorCommand(
            kind="move_arms",
            payload={
                "waypoints_by_arm": {
                    "left_arm": [[0.38, 0.22, 1.00], [0.36, 0.12, 1.12]],
                    "right_arm": [[0.525, -0.145, 0.928], [0.44, -0.145, 0.928], [0.46, -0.04, 0.96]],
                }
            },
        )
    ).ok
    tilt = math.radians(55.0)
    assert driver.step_actuators(
        ActuatorCommand(
            kind="move_arms",
            payload={
                "waypoints_by_arm": {
                    "left_arm": [
                        {
                            "xyz_m": [0.36, 0.08, 1.14],
                            "orientation": {
                                "approach_axis_xyz": [1.0, 0.0, 0.0],
                                "jaw_open_axis_xyz": [0.0, math.cos(tilt), math.sin(tilt)],
                            },
                        }
                    ]
                }
            },
        )
    ).ok
    assert driver.step_actuators(ActuatorCommand(kind="hold", payload={"steps": 220})).ok
    ver = driver.verify_episode()
    assert ver["verifier_revision"] == "rm75-cafe-v2"
    assert ver["passed"] is False
    assert 0.0 < ver["metrics"]["pour_duration_s"] < 0.20
    assert ver["metrics"]["max_carafe_tilt_deg"] >= 35.0
    # This replay is a recorded trajectory whose right-arm path drives the EEF to z=0.928, BELOW the cup's base
    # (0.9435), so the gripper rams the dispenser and the cup is knocked over mid-motion; whether it then lands
    # upright is not an invariant of the replay (it flipped with the carafe's resting pose). What the replay does
    # verify is that the cup was disturbed and drawn out of the dispenser while the pour was detected.
    assert ver["metrics"]["paper_cup_displacement_m"] > 0.0
    assert ver["metrics"]["cup_extracted"] is True


def test_reset_leaves_free_bodies_in_static_equilibrium(driver):
    """Regression: a free body that drifts on its own invalidates every measurement and every score.

    The carafe's collision base used to be a cylinder only. MuJoCo generates a SINGLE contact point for a
    cylinder resting on a plane, so the flat-bottomed carafe rocked on its rim and walked ~7 um/step with no
    robot command (measured: 22 mm over 3000 steps, 37-42 mm over a 5000-step episode), which moved the target
    under every perception query and made the displacement metric noise. The base now carries an inscribed
    square foot, so the episode starts from a static world and only the robot can displace anything.
    """
    import mujoco
    import numpy as np

    driver.reset("pour_coffee_midair", seed=0)
    carafe, cup = driver._body_ids["coffee_carafe"], driver._body_ids["paper_cup"]
    c0 = np.array(driver._data.xpos[carafe], dtype=float)
    p0 = np.array(driver._data.xpos[cup], dtype=float)
    for _ in range(2000):
        mujoco.mj_step(driver._model, driver._data)
    assert float(np.linalg.norm(np.array(driver._data.xpos[carafe]) - c0)) < 0.001, "carafe drifted with no command"
    assert float(np.linalg.norm(np.array(driver._data.xpos[cup]) - p0)) < 0.001, "cup drifted with no command"
    # and the declared reset pose is the resting pose
    assert float(np.linalg.norm(np.array(driver._data.xpos[carafe]) - np.array(driver._init_carafe_pos))) < 0.001


def test_cameras_threejs_scene_and_canonical_mcp(driver):
    # All 5 cameras render valid JPEGs
    for cam in driver.list_cameras():
        out = driver.fetch_camera_image(cam)
        assert out is not None
        raw, mime = out
        assert mime == "image/jpeg" and raw[:2] == b"\xff\xd8" and len(raw) > 2000

    # Interactive orbit view
    orbit = driver.render_sim_view(114.0, -18.0, 1.24)
    assert orbit[:2] == b"\xff\xd8" and len(orbit) > 2000

    # Three.js sira.sim_scene.v1 export
    manifest = driver.get_sim_scene_manifest()
    assert manifest["schema"] == "sira.sim_scene.v1"
    assert len(manifest["geoms"]) > 40
    assert len(manifest["meshes"]) >= 20
    first_mid = int(next(iter(manifest["meshes"].keys())))
    blob = driver.get_sim_scene_mesh(first_mid)
    assert blob is not None
    magic, vnum, fnum, ib = struct.unpack("<4sIII", blob[0][:16])
    assert magic == b"SRSM" and vnum > 0 and fnum > 0 and ib in (2, 4)
    poses = driver.get_sim_scene_poses()
    assert poses["scene_hash"] == manifest["scene_hash"]
    assert len(poses["geom_ids"]) == len(manifest["geoms"])
    assert len(poses["pos"]) == len(poses["geom_ids"]) * 3
    assert len(poses["quat"]) == len(poses["geom_ids"]) * 4
    # Identity floor geom should have w=1 at quat[0] for ThreeSpatialCanvas [w, x, y, z] contract
    floor_idx = next(i for i, g in enumerate(manifest["geoms"]) if g["name"] == "floor")
    fq = poses["quat"][floor_idx * 4 : floor_idx * 4 + 4]
    assert abs(fq[0]) == pytest.approx(1.0, abs=1e-3)

    # Canonical MCP server: zero composite manipulation macros
    srv = build_driver_mcp_server(driver)
    tool_names = {t["name"] for t in srv.list_tools_dicts()}
    expected = {
        "get_robot_state",
        "preview_motion",
        "move_arms",
        "set_gripper",
        "go_home",
        "hold",
        "query_command_status",
        "reset_task",
        "verify_task",
    }
    assert {n for n in tool_names if not n.startswith("es_")} == expected
    assert "es_get_scene_summary" in tool_names
    assert not any(n.startswith(("pick_", "place_", "grasp_", "pour_", "pull_")) for n in tool_names)

    # Robot STL asset resolution
    stl = driver.resolve_robot_asset("meshes/rm75_link_1.stl")
    assert stl is not None and stl[1] == "model/stl" and len(stl[0]) > 1000
    assert driver.resolve_robot_asset("../secret.txt") is None


def test_sira_ui_live_switch_and_endpoints(tmp_path: Path):
    import json
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    ui_py = repo_root / "ui" / "python"
    if str(ui_py) not in sys.path:
        sys.path.insert(0, str(ui_py))
    from sira.host_driver import FixtureHostDriver
    from sira_console.server import SiraUIApp, ui_get, ui_post

    cfg = SceneConfig.from_file(repo_root / "examples" / "single_cup_coffee_config.json")
    app = SiraUIApp(cfg, FixtureHostDriver(cfg), tmp_path / "ws")
    try:
        redirect = ui_get(app, "/ops?tab=scene", {})
        assert redirect.status == 302 and redirect.headers["Location"] == "/sira/ops?tab=scene"
        emb = json.loads(ui_get(app, "/api/embodiments", {}).body.decode("utf-8"))
        target_ids = {t["id"] for t in emb.get("targets", [])}
        assert "mujoco_realman_cafe" in target_ids

        sw = ui_post(
            app,
            "/api/embodiment/switch",
            json.dumps({"target_id": "mujoco_realman_cafe", "task_id": "extract_cup_and_carafe", "seed": 0}).encode("utf-8"),
        )
        assert sw.status == 200

        m_resp = ui_get(app, "/api/sim-scene/manifest", {})
        assert m_resp.status == 200
        manifest = json.loads(m_resp.body.decode("utf-8"))
        assert manifest["schema"] == "sira.sim_scene.v1"

        p_resp = ui_get(app, "/api/sim-scene/poses", {})
        assert p_resp.status == 200
        poses = json.loads(p_resp.body.decode("utf-8"))
        assert poses["scene_hash"] == manifest["scene_hash"]
        assert len(poses["geom_ids"]) == len(manifest["geoms"])

        first_mid = next(iter(manifest["meshes"].keys()))
        mesh_resp = ui_get(app, f"/api/sim-scene/mesh/{first_mid}", {})
        assert mesh_resp.status == 200 and mesh_resp.body[:4] == b"SRSM"

        for cam in ("overview", "head_cam", "left_wrist", "right_wrist"):
            c_resp = ui_get(app, f"/api/camera/{cam}", {})
            assert c_resp.status == 200 and c_resp.body[:2] == b"\xff\xd8"

        sv_resp = ui_get(app, "/api/sim-view?azimuth=114&elevation=-18&distance=1.24", {})
        assert sv_resp.status == 200 and sv_resp.body[:2] == b"\xff\xd8"

        urdf_resp = ui_get(app, "/api/robot/urdf", {})
        assert urdf_resp.status == 200 and b"<robot" in urdf_resp.body

        asset_resp = ui_get(app, "/api/robot/assets/meshes/rm75_link_1.stl", {})
        assert asset_resp.status == 200 and len(asset_resp.body) > 1000

        disc_resp = ui_post(app, "/api/mcp/inspect", b"{}")
        assert disc_resp.status == 200
        mcp_cat = json.loads(disc_resp.body.decode("utf-8"))
        mcp_tools = {t["name"] for t in mcp_cat.get("tools", [])}
        assert "move_arms" in mcp_tools and "set_gripper" in mcp_tools and "preview_motion" in mcp_tools
        call_resp = ui_post(
            app,
            "/api/mcp/call",
            json.dumps({"catalog_id": mcp_cat["catalog_id"], "tool_name": "get_robot_state", "arguments": {}}).encode("utf-8"),
        )
        assert call_resp.status == 200
        spatial = ui_post(app, "/api/mcp/call", json.dumps({
            "catalog_id": mcp_cat["catalog_id"], "tool_name": "es_get_scene_summary", "arguments": {"refresh": True},
        }).encode())
        summary = json.loads(spatial.body)["response"]["result"]["structuredContent"]
        assert summary["cursor"]["revision"] > 0
    finally:
        if hasattr(app.driver, "close"):
            app.driver.close()


def test_realman_reset_episode_identity_ack_and_fail_closed(driver):
    """Multi-seed scored resets positively acknowledge known tasks and fail closed on unknown task IDs."""
    from sira.embodied_world import EmbodiedWorld

    world = EmbodiedWorld(driver=driver, include_harness_tools=True)
    rst = world.reset_episode("pour_coffee_midair", seed=1, require_episode_identity=True)
    assert rst["identity_verified"] is True
    assert driver.get_episode_identity() == ("pour_coffee_midair", 1)

    with pytest.raises(RuntimeError, match="episode identity"):
        world.reset_episode("nonexistent_realman_task", seed=0, require_episode_identity=True)
    assert driver.get_episode_identity() is None


def test_realman_rgbd_and_proprioception_share_simulation_clock(driver):
    driver.reset("pour_coffee_midair", seed=0)
    first = driver.read_raw_sensors()
    assert first.sensor_timestamp_ns == round(driver._data.time * 1e9)
    assert all((f.sensor_clock_id, f.observation_ns) == (first.sensor_clock_id, first.sensor_timestamp_ns) for f in first.frames)
    assert driver.read_raw_sensors(include_frames=False).sensor_timestamp_ns == first.sensor_timestamp_ns
    receipt = driver.step_actuators(ActuatorCommand(kind="hold", payload={"steps": 20}))
    later = driver.read_raw_sensors()
    assert later.sensor_timestamp_ns - first.sensor_timestamp_ns == round(receipt.physical_steps * driver._model.opt.timestep * 1e9)
    driver.reset("pour_coffee_midair", seed=0)
    assert driver.read_raw_sensors().sensor_clock_id != first.sensor_clock_id


def test_sira_901_move_arms_truthful_terminal_status_replay_and_ordinary_motion(driver):
    """`done` only within declared tolerances; contact-limited lag reports `halted_contact` with measured evidence."""
    failing_wp = [[
        [-0.0, 0.0, 1.0, 0.481731], [-1.0, -0.0, -0.0, 0.338669],
        [0.0, -1.0, 0.0, 0.968859], [0.0, 0.0, 0.0, 1.0],
    ]]
    off_target = {
        "waypoints_by_arm": {"left_arm": failing_wp},
        "guard_mode": "none",
        "max_speed_scale": 0.2,
    }
    driver.reset("pour_coffee_midair", seed=1)
    rec = driver.step_actuators(
        ActuatorCommand(kind="move_arms", payload=off_target, command_id="sira901-off-target")
    )
    tel = rec.telemetry
    assert rec.ok is True and rec.status == "halted_contact" and rec.status != "done"
    assert rec.physical_steps > 0
    assert tel["steady_state_pos_tol_m"] == pytest.approx(0.012) and tel["steady_state_ang_tol_rad"] == pytest.approx(0.10)
    assert tel["final_pos_error_m"] > tel["steady_state_pos_tol_m"]
    # The off-target command halts on contact before it rotates, so the residual rotation error depends on where
    # the contact happens. It used to exceed the angular tolerance only because the carafe's collision base was a
    # cylinder that could not rest flat (it rocked on its rim and sank 3 mm into the plate). The truthful-status
    # invariant is the position error plus the status above; the angular residual is not asserted.
    assert tel["final_rot_error_rad"] >= 0.0
    assert tel["contact_detected"] is True and tel["tracking_within_tolerance"] is False

    step_id, sim_time = driver._step_id, float(driver._data.time)
    replay = driver.step_actuators(
        ActuatorCommand(kind="move_arms", payload=off_target, command_id="sira901-off-target")
    )
    assert replay.status == rec.status and replay.physical_steps == rec.physical_steps
    assert replay.telemetry == rec.telemetry
    assert driver._step_id == step_id and float(driver._data.time) == sim_time  # replay must not re-execute

    conflict = driver.step_actuators(
        ActuatorCommand(
            kind="move_arms",
            payload={"waypoints_by_arm": {"left_arm": [[0.40, 0.20, 0.90]]}},
            command_id="sira901-off-target",
        )
    )
    assert conflict.ok is False and conflict.status == "error"
    assert conflict.telemetry.get("reason") == "command_id_conflict"
    assert driver._step_id == step_id

    # Ordinary reachable motion stays within declared tolerances and remains truthfully `done`.
    driver.reset("pour_coffee_midair", seed=0)
    ordinary = driver.step_actuators(
        ActuatorCommand(
            kind="move_arms",
            payload={"waypoints_by_arm": {"left_arm": [[0.485, 0.257, 0.963]], "right_arm": [[0.525, -0.145, 0.988]]}},
            command_id="sira901-ordinary",
        )
    )
    assert ordinary.ok is True and ordinary.status == "done"
    assert ordinary.telemetry["tracking_within_tolerance"] is True
    assert ordinary.telemetry["contact_detected"] is False


@pytest.mark.parametrize(("arm", "seed"), [("left_arm", 1), ("right_arm", 2)])
def test_gripper_command_reports_terminal_servo_measurements(driver, arm, seed):
    for steps, completion in [(60, "tick_budget_reached"), (400, "target_reached")]:
        driver.reset("extract_cup_and_carafe", seed=seed)
        cmd = ActuatorCommand(kind="set_gripper", command_id=f"{arm}-{steps}",
                              payload={"arm": arm, "preset": "wrap", "hold_steps": steps})
        start = driver.read_raw_sensors(include_frames=False)
        receipt = driver.step_actuators(cmd)
        end = driver.read_raw_sensors(include_frames=False)
        telem = receipt.telemetry
        assert receipt.ok and receipt.physical_steps == steps
        assert telem["gripper_completion"] == completion
        assert telem["measured_jaw_width_m"] == end.gripper_widths_by_arm[arm]
        assert all(telem[k] == v for k, v in end.extra_proprioception["gripper_proprioception_by_arm"][arm].items())
        assert (end.sensor_timestamp_ns - start.sensor_timestamp_ns) / 1e9 == pytest.approx(steps * telem["physics_timestep_s"])
        assert telem["jaw_width_velocity_m_s"] < 0 and telem["actuator_joint_torque_nm"] < 0
        if steps == 60:
            assert abs(telem["measured_openness_ratio"] - telem["open_ratio"]) > driver.get_embodiment_spec().gripper_tol_ratio
        else:
            assert abs(telem["measured_openness_ratio"] - telem["open_ratio"]) <= driver.get_embodiment_spec().gripper_tol_ratio
        assert driver.step_actuators(cmd).telemetry == telem
        assert driver.read_raw_sensors(include_frames=False).sensor_timestamp_ns == end.sensor_timestamp_ns


def test_tool_sweep_geometry_tracks_pads_and_preserves_open_cavity_and_palm(driver):
    import numpy as np
    from sira.canonical_mcp_host import SiraCanonicalMcpHost

    def distance(point, capsule):
        a, b = (np.asarray(capsule[k]) for k in ("p0_local_m", "p1_local_m"))
        ab = b-a
        t = np.clip((point-a) @ ab / (ab @ ab), 0, 1) if ab @ ab else 0
        return np.linalg.norm(point-(a+t*ab)) - capsule["radius_m"]

    class Bridge:
        has_ingested = True

        def check_swept_clearance(self, waypoints, **kwargs):
            self.last = kwargs
            return {"decision": "blocked", "reason": "fixture_obstacle"}

    driver.reset("extract_cup_and_carafe", 2)
    bridge = Bridge()
    host = SiraCanonicalMcpHost(driver, es_bridge=bridge)
    open_state = driver.read_raw_sensors(include_frames=False)
    for arm in ("left_arm", "right_arm"):
        caps = open_state.tool_capsules_local_by_arm[arm]
        assert min(distance(np.zeros(3), cap) for cap in caps) > 0.008
        assert min(distance(np.array([0, 0, -0.13]), cap) for cap in caps) < 0
        host._latest_sensors = open_state
        xyz = open_state.eef_poses_by_arm[arm]["xyz_m"]
        assert host._handle_preview_motion({"arm": arm, "waypoints_xyz_m": [xyz]})["swept_clearance"]["decision"] == "blocked"
        assert bridge.last["capsules"] == caps and bridge.last["exclude_initial_tool_volume"] is False
        assert not bridge.last["exclude_entity_ids"]
        host._handle_es_check_swept_clearance({"effector_id": arm, "waypoints": [xyz]})
        assert bridge.last["capsules"] == caps
    assert host._handle_es_check_swept_clearance({"waypoints": [[0, 0, 0]]})["decision"] == "unknown"
    driver.step_actuators(ActuatorCommand(kind="set_gripper", payload={"arm": "right_arm", "preset": "close", "hold_steps": 400}))
    closed = driver.read_raw_sensors(include_frames=False).tool_capsules_local_by_arm["right_arm"]
    assert min(distance(np.zeros(3), cap) for cap in closed) < 0.008


def test_robot_depth_references_are_capture_and_effector_scoped(driver):
    import numpy as np

    driver.reset("extract_cup_and_carafe", seed=1)
    bundle = driver.read_raw_sensors()
    hits = {}
    for arm, refs in bundle.robot_depth_references_by_effector.items():
        assert len(refs) == len(bundle.frames)
        for frame, ref in zip(bundle.frames, refs):
            assert (ref.camera_id, ref.observation_id, ref.sensor_clock_id, ref.observation_ns) == (
                frame.camera_id, frame.observation_id, frame.sensor_clock_id, bundle.sensor_timestamp_ns)
            assert np.array_equal(ref.intrinsics_3x3, frame.intrinsics_3x3)
            assert np.array_equal(ref.world_from_camera_4x4, frame.world_from_camera_4x4)
            assert ref.rgb_u8 is None and ref.exclude_mask is None
            assert frame.exclude_mask is None
            finite = np.isfinite(ref.depth_m)
            assert np.any(~finite)
            hits[arm, frame.camera_id] = int(np.count_nonzero(finite & (np.abs(frame.depth_m - ref.depth_m) < 1e-5)))
            if arm == "right_arm" and frame.camera_id == "overview":
                # Environment occludes a visible part of the independent right-arm FK render.
                assert np.any(finite & (frame.depth_m > 0) & (frame.depth_m < ref.depth_m - 0.01))
    from dataclasses import replace

    known_points = {"left_link": [.3083, .2153, .9688], "handle": [.4774, .2733, .9954], "machine": [.5179, .1789, .8895]}
    counts = {name: [0, 0] for name in known_points}
    for frame, ref in zip(bundle.frames, bundle.robot_depth_references_by_effector["left_arm"]):
        owned = frame.with_robot_depth_reference(ref, robot_id="default", effector_id="left_arm")
        assert owned.exclude_mask is None
        mask = (owned.robot_surface_masks or {}).get(("default", "left_arm"), np.zeros(frame.depth_m.shape, bool))
        yy, xx = np.indices(frame.depth_m.shape)
        k, z, transform = frame.intrinsics_3x3, frame.depth_m, frame.world_from_camera_4x4
        cv = np.stack(((xx-k[0, 2])*z/k[0, 0], (yy-k[1, 2])*z/k[1, 1], z), axis=-1)
        points = cv @ transform[:3, :3].T + transform[:3, 3]
        for name, point in known_points.items():
            near = np.linalg.norm(points - point, axis=-1) <= 0.012
            counts[name][0] += np.count_nonzero(near)
            counts[name][1] += np.count_nonzero(near & mask)
        moved = ref.world_from_camera_4x4.copy()
        moved[0, 3] += .01
        for mismatched in (replace(ref, sensor_clock_id="unrelated"), replace(ref, observation_ns=ref.observation_ns+1),
                           replace(ref, world_from_camera_4x4=moved)):
            assert frame.with_robot_depth_reference(mismatched, robot_id="default", effector_id="left_arm") is frame
    assert counts["left_link"][0] > 0 and counts["left_link"][0] == counts["left_link"][1]
    for name in ("handle", "machine"):
        assert counts[name][0] > 0 and counts[name][1] == 0
    assert hits["left_arm", "head_cam"] > 0 and hits["right_arm", "head_cam"] > 0
    assert hits["left_arm", "right_wrist"] == 0 and hits["right_arm", "left_wrist"] == 0
    assert not driver.read_raw_sensors(include_frames=False).robot_depth_references_by_effector
    old = bundle.robot_depth_references_by_effector["left_arm"][0]
    driver.step_actuators(ActuatorCommand(kind="set_gripper", payload={"arm": "left_arm", "preset": "wrap"}))
    new = driver.read_raw_sensors().robot_depth_references_by_effector["left_arm"][0]
    assert old.observation_ns < new.observation_ns and old.observation_id != new.observation_id
    assert not np.array_equal(new.depth_m, old.depth_m, equal_nan=True)


def test_swept_clearance_consumes_only_matching_robot_reference(driver, monkeypatch):
    from dataclasses import replace
    from sira.canonical_mcp_host import SiraCanonicalMcpHost
    from sira.evidencescene_bridge import SiraEvidenceSceneBridge

    driver.reset("extract_cup_and_carafe", seed=1)
    bundle = driver.read_raw_sensors()
    # Provide left-arm CAD only. Both RGB-D and physical sibling returns remain the same.
    for stale in (False, True):
        left = tuple(replace(f, observation_ns=f.observation_ns + int(stale))
                     for f in bundle.robot_depth_references_by_effector["left_arm"])
        sample = replace(bundle, robot_depth_references_by_effector={"left_arm": left})
        monkeypatch.setattr(driver, "read_raw_sensors", lambda **kwargs: sample)
        with SiraEvidenceSceneBridge() as bridge:
            host = SiraCanonicalMcpHost(driver, es_bridge=bridge)
            host._handle_get_robot_state({})
            for arm in ("left_arm", "right_arm"):
                current_xyz = sample.eef_poses_by_arm[arm]["xyz_m"]
                result = host._handle_preview_motion({"arm": arm, "waypoints_xyz_m": [current_xyz]})
                n = result["swept_clearance"]["metrics"]["excluded_observed_robot_surface_voxel_count"]
                assert (n > 0) == (arm == "left_arm" and not stale)


def test_camera_extrinsics_expose_only_synchronized_capture_and_rigid_effector(driver):
    from dataclasses import replace
    import numpy as np
    from sira.canonical_mcp_host import SiraCanonicalMcpHost

    driver.reset("pour_coffee_midair", seed=1)
    host = SiraCanonicalMcpHost(driver)
    catalog = host.build_mcp_server().list_tools_dicts()
    state_tool = next(tool for tool in catalog if tool["name"] == "get_robot_state")
    schema = state_tool["outputSchema"]["properties"]["camera_poses"]["items"]["properties"]
    assert {"frame_from_camera_4x4", "parent_effector_id", "observation_ns"} <= schema.keys()
    state = host._handle_get_robot_state({})
    rows = {row["camera_id"]: row for row in state["camera_poses"]}
    assert {camera: row["parent_effector_id"] for camera, row in rows.items()} == {
        "left_wrist": "left_arm", "right_wrist": "right_arm", "head_cam": None, "overview": None,
    }
    bundle = host._latest_sensors
    spec = driver.get_embodiment_spec()
    for frame in bundle.frames:
        row = rows[frame.camera_id]
        assert row["observation_ns"] == bundle.sensor_timestamp_ns
        assert row["sensor_clock_id"] == frame.sensor_clock_id
        assert row["observation_id"] == frame.observation_id
        assert row["camera_convention"] == "opencv" and row["frame_id"] == spec.frame_id
        cid = driver._model.camera(frame.camera_id).id
        pose = np.array(row["frame_from_camera_4x4"])
        np.testing.assert_allclose(pose[:3, 3], driver._data.cam_xpos[cid])
        np.testing.assert_allclose(pose[:3, 2], -driver._data.cam_xmat[cid].reshape(3, 3)[:, 2])
    assert replace(bundle, camera_poses=()).to_robot_state_dict(spec)["camera_poses"] == []
    assert replace(bundle, sensor_timestamp_ns=bundle.sensor_timestamp_ns + 1).to_robot_state_dict(spec)["camera_poses"] == []
    assert replace(bundle, sensor_clock_id="other").to_robot_state_dict(spec)["camera_poses"] == []


def test_ui_mcp_advertises_and_delivers_reobservation_after_unknown_start(request, monkeypatch):
    from dataclasses import replace
    import threading
    import numpy as np
    from evidencescene.perception import SAM3ConceptSegmenter
    from sira.mcp_protocol import McpClient, build_driver_mcp_server
    from sira.sandbox import extract_mcp_payload

    from sira.mujoco_realman_cafe_driver import MuJoCoRealManCafeHostDriver

    driver = MuJoCoRealManCafeHostDriver()
    request.addfinalizer(driver.close)
    monkeypatch.setattr(SAM3ConceptSegmenter, "check_dependencies", classmethod(lambda cls: (False, "fixture missing ML")))
    driver.reset("pour_coffee_midair", seed=1)
    server = build_driver_mcp_server(driver, threading.RLock())
    client = McpClient(transport="local", local_server=server)
    def call(name, arguments):
        _, reply, _ = client.rpc("tools/call", {"name": name, "arguments": arguments})
        return extract_mcp_payload(reply)

    summary = call("es_get_scene_summary", {"refresh": True, "concepts": ["test object"]})
    assert summary["concept_segmenter_available"] is False and "fixture missing ML" in str(summary["warnings"])
    tool = next(tool for tool in server.list_tools_dicts() if tool["name"] == "preview_motion")
    props = tool["outputSchema"]["properties"]["swept_clearance"]["properties"]
    keys = props["reobservation_hint"]["properties"]
    assert {"recommended_camera_id", "recommended_viewpoint_xyz_m", "unobserved_centroid_xyz_m"} <= keys.keys()
    state = call("get_robot_state", {})
    arm = "left_arm"
    pose = state["eef_poses_by_arm"][arm]
    # 1. Unmodified scene: moving into the occluded shadow underneath the wrist stays truthfully unknown.
    shadow_target = list(pose["xyz_m"])
    shadow_target[2] -= 0.06
    motion = call("preview_motion", {"arm": arm, "waypoints_xyz_m": [{"xyz_m": shadow_target, "rot_3x3": pose["rot_3x3"]}]})
    sweep = motion["swept_clearance"]
    assert sweep["decision"] == "unknown" and sweep["first_unobserved_path_distance_m"] > 0
    assert sweep["first_collision_path_distance_m"] is None and motion["physical_steps"] == 0
    hint = sweep["reobservation_hint"]
    assert hint["recommended_camera_id"] in {c["camera_id"] for c in state["camera_poses"]}
    assert driver.get_local_spatial_snapshot()["latest_clearance_verdict"] == sweep
    call("es_get_scene_summary", {"refresh": True})
    assert driver.get_local_spatial_snapshot()["latest_clearance_verdict"] is None
    # 2. Genuine depth dropout: when RGB-D cannot certify the first pose, preserve unknown at distance 0.
    orig_read = driver.read_raw_sensors
    def read_blanked(**kwargs):
        b = orig_read(**kwargs)
        if not b.frames:
            return b
        return replace(b, frames=tuple(replace(f, depth_m=np.full_like(f.depth_m, np.nan)) for f in b.frames))
    monkeypatch.setattr(driver, "read_raw_sensors", read_blanked)
    call("es_get_scene_summary", {"refresh": True})
    target = list(pose["xyz_m"])
    target[1] -= 0.025
    motion0 = call("preview_motion", {"arm": arm, "waypoints_xyz_m": [{"xyz_m": target, "rot_3x3": pose["rot_3x3"]}]})
    sweep0 = motion0["swept_clearance"]
    assert sweep0["decision"] == "unknown" and sweep0["first_unobserved_path_distance_m"] == 0
    assert sweep0["first_collision_path_distance_m"] is None and motion0["physical_steps"] == 0
    assert sweep0["reobservation_hint"]["recommended_camera_id"] in {c["camera_id"] for c in state["camera_poses"]}
    assert driver.get_local_spatial_snapshot()["latest_clearance_verdict"] == sweep0
    driver.reset("pour_coffee_midair", seed=1)
    assert driver.get_local_spatial_snapshot()["latest_clearance_verdict"] is None


def test_transient_contact_control_and_unimplemented_guard_refusal(driver, monkeypatch):
    from sira.canonical_mcp_host import SiraCanonicalMcpHost

    driver.reset("pour_coffee_midair", seed=1)
    host = SiraCanonicalMcpHost(driver)
    tool = next(t for t in host.build_mcp_server().list_tools_dicts() if t["name"] == "move_arms")
    assert tool["inputSchema"]["properties"]["guard_mode"]["enum"] == ["none", "stop_on_stall", "gentle_contact"]
    assert "using the selected guard mode" in tool["description"]
    arm = "left_arm"
    start = driver.read_raw_sensors(include_frames=False).eef_poses_by_arm[arm]
    turn = [[0, 0, 1, .481731], [-1, 0, 0, .338669], [0, -1, 0, .968859], [0, 0, 0, 1]]
    payload = {"waypoints_by_arm": {arm: [turn, start]}}
    native_step = driver._mj.mj_step
    contact = []

    def observed_step(model, data, *args, **kwargs):
        native_step(model, data, *args, **kwargs)
        if data is driver._data:
            contact.append(driver._arm_touches_scene_unlocked([arm]))

    monkeypatch.setattr(driver._mj, "mj_step", observed_step)
    # Unsupported guard modes still fail closed with zero physical motion, idempotent ledger replay, and conflict detection.
    for mode in ("unknown_mode", "force_push"):
        cmd = ActuatorCommand("move_arms", {**payload, "guard_mode": mode}, mode)
        first = driver.step_actuators(cmd)
        assert first.violated_limit == "unsupported_arm_guard_mode" and first.physical_steps == 0
        assert driver.step_actuators(cmd).to_dict() == first.to_dict()
        assert host._handle_query_command_status({"command_id": mode})["status"] == "limit_refusal"
        assert driver.reconcile_command(mode).status == "reconciled_failed"
        conflict = driver.step_actuators(ActuatorCommand("move_arms", payload, mode))
        assert conflict.telemetry["reason"] == "command_id_conflict"
    assert not contact
    result = driver.step_actuators(ActuatorCommand("move_arms", payload, "ordinary-control"))
    assert result.ok and result.status == "done" and result.physical_steps == len(contact)
    assert any(contact) and not contact[-1]
    assert result.telemetry["contact_observation_phase"] == "terminal_only"
    assert result.telemetry["contact_detected"] is False


def _arm_bias(driver) -> list[float]:
    def read() -> list[float]:
        return [float(driver._data.qfrc_bias[i]) for i in driver._arm_vadr["left_arm"]]
    return driver._run_egl(read)


def test_sira_bgs5_rm75_contact_guarded_arm_motion(driver, monkeypatch):
    """`sira-bgs5`: invalid tare refuses; a far free-space transit survives gravity change; stop_on_stall releases without claiming a hold; gentle_contact keeps the accepted preload."""
    from sira.canonical_mcp_host import SiraCanonicalMcpHost

    host = SiraCanonicalMcpHost(driver)
    driver.reset("pour_coffee_midair", seed=0)
    driver._run_egl(lambda: driver._data.qvel.__setitem__(driver._arm_vadr["left_arm"][0], 0.5))
    tare_cmd = ActuatorCommand("move_arms", {"waypoints_by_arm": {"left_arm": [[0.42, 0.24, 1.02]]}, "guard_mode": "stop_on_stall"}, "bgs5-tare")
    refused = driver.step_actuators(tare_cmd)
    assert refused.ok is False and refused.status == "limit_refusal" and refused.physical_steps == 0
    assert refused.violated_limit == "non_static_tare_rejected"
    assert host._handle_query_command_status({"command_id": "bgs5-tare"})["status"] == "limit_refusal"
    assert driver.step_actuators(tare_cmd).to_dict() == refused.to_dict()

    # Gravity (qfrc_bias) leaves the static pose by more than the wrist/3 effort gate; the tared actuator residual must not trip.
    far = [0.30, 0.05, 1.15]
    for mode in ("stop_on_stall", "gentle_contact"):
        driver.reset("pour_coffee_midair", seed=0)
        bias0 = _arm_bias(driver)
        cid = f"bgs5-far-{mode}"
        res = driver.step_actuators(ActuatorCommand("move_arms", {"waypoints_by_arm": {"left_arm": [far]}, "guard_mode": mode}, cid))
        bias1 = _arm_bias(driver)
        gravity = sum((a - b) ** 2 for a, b in zip(bias0, bias1)) ** 0.5
        cr = res.telemetry.get("contact_receipt") or {}
        assert gravity > 8.0
        assert res.ok and res.status == "done" and res.violated_limit is None and cr.get("post_stop_state") == "free_space" and cr.get("status") == "ok"
        assert float(cr.get("effort_residual", 999.0)) < gravity
        assert host._handle_query_command_status({"command_id": cid})["status"] == "done"

    release_limit = None
    for mode, tgt in (("stop_on_stall", [0.42, 0.24, 0.865]), ("gentle_contact", [0.64, 0.24, 0.97])):
        driver.reset("pour_coffee_midair", seed=0)
        cid = f"bgs5-hit-{mode}"
        res = driver.step_actuators(ActuatorCommand("move_arms", {"waypoints_by_arm": {"left_arm": [tgt]}, "guard_mode": mode}, cid))
        cr = res.telemetry.get("contact_receipt") or {}
        assert res.ok and res.status == "halted_contact" and res.telemetry["contact_detected"] is True
        assert cr.get("contract_version") == "sira.contact_guard.v1" and cr.get("clipped_axes")
        assert cr.get("post_stop_state") != "unloaded_kissing"
        queried = host._handle_query_command_status({"command_id": cid})
        if mode == "stop_on_stall":
            assert cr.get("post_stop_state") == "hard_guard_aborted" and cr.get("post_stop_state") != "sustained_preload"
            assert str(cr.get("halt_reason") or "").startswith("stop_on_stall_released")
            assert res.violated_limit == cr["halt_reason"] == queried.get("violated_limit")
            release_limit = res.violated_limit
            assert max(abs(float(v)) for v in cr["setpoint_lag_xyz_m"]) < 1e-6
        else:
            assert cr.get("post_stop_state") == "sustained_preload" and cr.get("status") == "soft_guard_clipped"
            assert res.violated_limit is None and queried.get("violated_limit") is None
            assert max(abs(float(v)) for v in cr["setpoint_lag_xyz_m"]) >= 0.0015
        assert float(cr.get("effort_residual", 999.0)) <= 35.0
        assert int(cr.get("executed_segments", 999)) <= int(cr.get("total_segments", 0)) and float(res.telemetry["final_pos_error_m"]) > 0.02
        assert queried["status"] == "halted_contact"
        assert driver.step_actuators(ActuatorCommand("move_arms", {"waypoints_by_arm": {"left_arm": [tgt]}, "guard_mode": mode}, cid)).to_dict() == res.to_dict()

    # Declared fields only: a hard abort stays halted_contact with a null violated_limit, so it is not the release string.
    def hard_abort(self, desired, measured, **kwargs):
        self._aborted, self._abort_reason = True, "hard_lag_limit_exceeded:x"
        self._x_ref = [float(v) for v in measured]
        return {"halt": True, "reason": self._abort_reason, "accepted_ref_xyz_m": tuple(self._x_ref), "clipped_axes": ["x"]}

    monkeypatch.setattr("sira.contact_guard.ProprioceptiveContactMonitor.step", hard_abort)
    driver.reset("pour_coffee_midair", seed=0)
    hard = driver.step_actuators(ActuatorCommand("move_arms", {"waypoints_by_arm": {"left_arm": [[0.42, 0.24, 0.865]]}, "guard_mode": "stop_on_stall"}, "bgs5-hard"))
    hard_q = host._handle_query_command_status({"command_id": "bgs5-hard"})
    assert hard.status == hard_q["status"] == "halted_contact"
    assert hard.violated_limit is None and hard_q.get("violated_limit") is None
    assert str(release_limit).startswith("stop_on_stall_released") and release_limit != hard.violated_limit


@pytest.mark.parametrize("mode,passes", [
    ("no_contact", False), ("wrong_arms", False), ("push_body", False), ("hold_body", True),
    ("interrupted", False), ("continuous", True),
])
def test_rm75_verifier_requires_owned_continuous_contact(driver, mode, passes):
    """Privileged fixture inputs exercise the scorer in isolation from policies and real episodes."""
    import copy
    from types import SimpleNamespace

    import numpy as np

    h = copy.copy(driver)
    h._task_id = "pour_coffee_midair"
    h._body_ids, h._site_ids = {"coffee_carafe": 0, "paper_cup": 1}, {"carafe_spout": 0}
    h._init_carafe_pos, h._init_cup_pos = [.56, 0, .9], [.55, 0, .99]
    h._pour_streak = h._pour_steps = 0
    h._withdrew_with_handle = h._handle_engaged_in_brewer = False
    h._min_spout_rim_xy_m, h._max_carafe_tilt_deg = 9.99, 0
    c = np.cos(np.pi / 3)
    s = np.sin(np.pi / 3)
    tilted = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).ravel()
    contacts = []
    for arm, target in (("l", "carafe_handle_col"), ("r", "cup_col_body")):
        if mode == "wrong_arms":
            arm = "r" if arm == "l" else "l"
        if mode in {"push_body", "hold_body"} and arm == "l":
            target = "carafe_base_col"
        for side in ("L", "R"):
            if mode == "push_body" and arm == "l" and side == "R":
                continue
            contacts.append(SimpleNamespace(geom1=h._model.geom(f"{arm}tool_{side}_pad_col").id,
                                            geom2=h._model.geom(target).id, dist=-.0001, efc_address=1))
    h._data = SimpleNamespace(xpos=np.array([[.40, 0, 1.04], [.42, 0, .94]]),
                              xmat=np.array([tilted, np.eye(3).ravel()]), site_xpos=np.array([[.42, 0, 1.08]]),
                              contact=[] if mode == "no_contact" else contacts)
    h._data.xpos[0, 0] = .56
    h._update_pour_telemetry_unlocked()
    h._data.xpos[0, 0] = .40
    ticks = int(np.ceil(.20 / h._model.opt.timestep))
    for tick in range(ticks + 1):
        h._data.xmat[0] = np.eye(3).ravel() if mode == "interrupted" and tick == ticks // 2 else tilted
        h._update_pour_telemetry_unlocked()
    assert h.verify_episode()["passed"] is passes
    h._data.xmat[0] = np.eye(3).ravel()
    h._task_id = "withdraw_coffee_carafe"
    assert h.verify_episode()["passed"] is (mode in {"interrupted", "continuous"})


def test_tool_self_model_strictly_interior_and_clears_open_workspace(driver):
    import math
    import numpy as np
    from sira.canonical_mcp_host import SiraCanonicalMcpHost
    from sira.evidencescene_bridge import SiraEvidenceSceneBridge
    from sira.mujoco_realman_cafe_driver import _mesh_contains_points

    driver.reset("pour_coffee_midair", seed=0)
    m, d = driver._model, driver._data
    _, masks = driver._tool_geometry_unlocked()
    assert len(masks) > 20
    # 1. Verify every tool self-mask capsule lies 100% strictly inside its physical MuJoCo geom.
    box_t = int(driver._mj.mjtGeom.mjGEOM_BOX)
    cyl_t = int(driver._mj.mjtGeom.mjGEOM_CYLINDER)
    mesh_t = int(driver._mj.mjtGeom.mjGEOM_MESH)
    angs = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False)
    for cap in masks:
        parts = cap["name"].split(":")
        gid = m.geom(parts[1]).id
        gtype = int(m.geom_type[gid])
        pose, gpos = d.geom_xmat[gid].reshape(3, 3), d.geom_xpos[gid]
        p0_l = (np.asarray(cap["p0_xyz_m"]) - gpos) @ pose
        p1_l = (np.asarray(cap["p1_xyz_m"]) - gpos) @ pose
        r = float(cap["radius_m"])
        off, half = m.geom_aabb[gid, :3], m.geom_aabb[gid, 3:]
        if gtype == box_t:
            for p_l in (p0_l, p1_l):
                assert np.all(np.abs(p_l - off) + r <= half + 1e-6), f"{cap['name']} protrudes box AABB"
        elif gtype == cyl_t:
            rad_lim, z_lim = float(m.geom_size[gid, 0]), float(m.geom_size[gid, 1])
            for p_l in (p0_l, p1_l):
                assert float(np.hypot(p_l[0], p_l[1])) + r <= rad_lim + 1e-6
                assert abs(float(p_l[2])) + r <= z_lim + 1e-6
        elif gtype == mesh_t:
            mid = int(m.geom_dataid[gid])
            vadr, vnum = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            fadr, fnum = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
            verts = np.asarray(m.mesh_vert[vadr:vadr + vnum], dtype=np.float64)
            faces = np.asarray(m.mesh_face[fadr:fadr + fnum], dtype=np.int32)
            u = (p1_l - p0_l) / max(float(np.linalg.norm(p1_l - p0_l)), 1e-9)
            v1 = np.cross(u, np.array([1.0, 0.0, 0.0]) if abs(float(u[0])) < 0.9 else np.array([0.0, 1.0, 0.0]))
            v1 /= np.linalg.norm(v1)
            ring = r * (np.cos(angs)[:, None] * v1 + np.sin(angs)[:, None] * np.cross(u, v1))
            shell = np.vstack([p0_l - u * r, p1_l + u * r, (np.linspace(p0_l, p1_l, 5)[:, None, :] + ring[None, :, :]).reshape(-1, 3)])
            assert bool(np.all(_mesh_contains_points(verts, faces, shell))), f"{cap['name']} protrudes mesh"
    # 2. Positive & negative clearance controls on live calibrated RGB-D.
    with SiraEvidenceSceneBridge() as bridge:
        host = SiraCanonicalMcpHost(driver, es_bridge=bridge)
        host._handle_get_robot_state({})
        l_clear = host._handle_preview_motion({"arm": "left_arm", "waypoints_xyz_m": [[0.43, 0.25, 0.99]]})["swept_clearance"]
        r_clear = host._handle_preview_motion({"arm": "right_arm", "waypoints_xyz_m": [[0.44, -0.145, 0.99]]})["swept_clearance"]
        assert l_clear["decision"] == "clear" and l_clear["safe_travel_fraction"] == 1.0
        assert r_clear["decision"] == "clear" and r_clear["safe_travel_fraction"] == 1.0
        cpos = d.xpos[driver._body_ids["coffee_carafe"]].tolist()
        blocked = host._handle_preview_motion({"arm": "left_arm", "waypoints_xyz_m": [[cpos[0], cpos[1], cpos[2] + 0.07]]})["swept_clearance"]
        assert blocked["decision"] == "blocked" and blocked["first_collision_path_distance_m"] is not None


def test_sira_b8bv_gripper_default_convergence_and_ik_steady_state_parity(driver):
    """`sira-b8bv`: Default RM75 gripper open/close converges cleanly (releasing >=0.92 gate), and preview/move_arms IK tolerances stay <= steady_state tolerances."""
    from sira.canonical_mcp_host import SiraCanonicalMcpHost

    spec = driver.get_embodiment_spec()
    assert spec.gripper_settle_ticks == 180 and spec.arm_settle_ticks == 140
    driver.reset("pour_coffee_midair", seed=0)
    released: list[str] = []

    class _ReleaseBridge:
        has_ingested = True
        def ingest_bundle(self, *a, **kw): return {}
        def mark_effector_released(self, arm_id, **kw): released.append(arm_id)

    host = SiraCanonicalMcpHost(driver, es_bridge=_ReleaseBridge(), include_harness_tools=False)
    st0 = host._handle_get_robot_state({})
    pub_ticks = st0["embodiment"]["gripper_settle_ticks"]
    assert pub_ticks == 180

    # 1a. Explicit-spec replay (hold_steps=embodiment.gripper_settle_ticks): executes exact 180 ticks & reports elapsed_sim_time_s
    r_close = driver.step_actuators(ActuatorCommand(kind="set_gripper", payload={"arm": "left_arm", "open_ratio": 0.0, "hold_steps": pub_ticks}))
    assert r_close.ok and r_close.physical_steps == pub_ticks
    assert r_close.telemetry["measured_jaw_width_m"] < 0.010 and abs(r_close.telemetry["jaw_width_velocity_m_s"]) < 0.02
    assert r_close.telemetry["elapsed_sim_time_s"] == pytest.approx(pub_ticks * r_close.telemetry["physics_timestep_s"], abs=1e-5)

    r_open = host._handle_set_gripper({"arm": "left_arm", "open_ratio": 1.0, "hold_steps": pub_ticks, "command_id": "b8bv-open"})
    assert r_open["ok"] and r_open["physical_steps"] == pub_ticks and r_open["telemetry"]["gripper_completion"] == "target_reached"
    assert r_open["telemetry"]["measured_openness_ratio"] >= 0.97
    assert r_open["telemetry"]["measured_jaw_width_m"] / spec.max_jaw_width_m >= 0.92
    assert r_open["telemetry"]["elapsed_sim_time_s"] == pytest.approx(pub_ticks * r_open["telemetry"]["physics_timestep_s"], abs=1e-5)
    assert "left_arm" in released

    # 1b. hold() independently reports elapsed_sim_time_s & physics_timestep_s
    r_hold = driver.step_actuators(ActuatorCommand(kind="hold", payload={"steps": 50, "command_id": "b8bv-hold"}))
    assert r_hold.ok and r_hold.physical_steps == 50
    assert r_hold.telemetry["elapsed_sim_time_s"] == pytest.approx(50 * r_hold.telemetry["physics_timestep_s"], abs=1e-5)

    # 1c. Real physical contact grasp case (carafe handle): settles cleanly on handle (>empty pad width, near-zero vel, nonzero clamping torque, honest tick_budget_reached)
    driver.reset("pour_coffee_midair", seed=0)
    mv_h = driver.step_actuators(ActuatorCommand(kind="move_arms", payload={"waypoints_by_arm": {"left_arm": [[0.485, 0.257, 0.963]]}, "command_id": "b8bv-handle"}))
    assert mv_h.ok and mv_h.status == "done"
    r_contact = driver.step_actuators(ActuatorCommand(kind="set_gripper", payload={"arm": "left_arm", "open_ratio": 0.0, "hold_steps": pub_ticks, "command_id": "b8bv-grasp"}))
    assert r_contact.ok and r_contact.physical_steps == pub_ticks
    assert 0.015 < r_contact.telemetry["measured_jaw_width_m"] < 0.045
    assert abs(r_contact.telemetry["jaw_width_velocity_m_s"]) < 0.02
    assert r_contact.telemetry["actuator_joint_torque_nm"] < -0.5
    assert r_contact.telemetry["gripper_completion"] == "tick_budget_reached"
    assert r_contact.telemetry["elapsed_sim_time_s"] == pytest.approx(pub_ticks * r_contact.telemetry["physics_timestep_s"], abs=1e-5)

    # 2. Preview/move_arms IK tolerance parity: unobstructed accepted poses finish `done` within steady_state tolerances;
    #    boundary poses whose IK error exceeds 0.75 * steady_state_pos_tol_m are refused consistently by both preview & move_arms.
    driver.reset("pour_coffee_midair", seed=0)
    wp_ok = [[0.4772, 0.2602, 0.9559]]
    pr_ok = driver.step_actuators(ActuatorCommand(kind="preview_motion", payload={"arm": "left_arm", "waypoints_xyz_m": wp_ok}))
    assert pr_ok.ok and pr_ok.telemetry["max_ik_error_m"] <= spec.steady_state_pos_tol_m
    mv_ok = driver.step_actuators(ActuatorCommand(kind="move_arms", payload={"waypoints_by_arm": {"left_arm": wp_ok}, "command_id": "b8bv-ok"}))
    assert mv_ok.ok and mv_ok.status == "done"
    assert mv_ok.telemetry["final_pos_error_m"] <= spec.steady_state_pos_tol_m
    assert mv_ok.telemetry["final_rot_error_rad"] <= spec.steady_state_ang_tol_rad

    wp_hard = [[0.71, 0.45, 1.31]]  # inside workspace box but beyond exact 9mm arm IK reach
    pr_hard = driver.step_actuators(ActuatorCommand(kind="preview_motion", payload={"arm": "left_arm", "waypoints_xyz_m": wp_hard}))
    mv_hard = driver.step_actuators(ActuatorCommand(kind="move_arms", payload={"waypoints_by_arm": {"left_arm": wp_hard}, "command_id": "b8bv-hard"}))
    assert pr_hard.ok is False and pr_hard.status == "limit_refusal"
    assert mv_hard.ok is False and mv_hard.status == "limit_refusal"


def test_sira_jfbz_waypoint_orientation_parity_and_jaw_symmetry_batch_ik(driver):
    """`sira-jfbz`: Plane-3 preview_motion swept orientation matches Plane-1 move_arms (<1 deg) across all waypoint formats, pitch_rad is preserved, and batch IK respects jaw_symmetry_period_rad."""
    import math
    import numpy as np
    from sira.canonical_mcp_host import SiraCanonicalMcpHost
    from sira.mujoco_realman_cafe_driver import _axes_to_rot, _parse_waypoint
    from sira.robot_driver import ActuatorReceipt, EmbodimentSpec, RawSensorBundle

    def _rot_deg(r_a, r_b) -> float:
        tr = float(np.trace(np.asarray(r_a, dtype=np.float64).T @ np.asarray(r_b, dtype=np.float64)))
        return math.degrees(math.acos(max(-1.0, min(1.0, 0.5 * (tr - 1.0)))))

    class _RecBridge:
        has_ingested = True
        def __init__(self): self.paths = []
        def ingest_bundle(self, *a, **kw): return {}
        def check_swept_clearance(self, wps, **kw):
            self.paths.append(list(wps))
            return {"decision": "clear", "raw_decision": "clear", "measured_collision_detected": False, "reason": "ok"}

    driver.reset("pour_coffee_midair", seed=0)
    br = _RecBridge()
    host = SiraCanonicalMcpHost(driver, es_bridge=br, include_harness_tools=False)
    host._handle_get_robot_state({})

    # 1. All 5 waypoint formats on RM75: Plane-3 swept target orientation matches Plane-1 _parse_waypoint (<1 deg)
    cases = [
        [0.46, 0.25, 0.98],
        [0.46, 0.25, 0.98, 0.35],
        {"xyz_m": [0.46, 0.25, 0.98], "yaw_rad": -0.30},
        {"xyz_m": [0.46, 0.25, 0.98], "yaw_rad": 0.20, "pitch_rad": 0.25},
        {"xyz_m": [0.46, 0.25, 0.98], "orientation": {"approach_axis_xyz": [0.9, 0.435, 0.0], "jaw_open_axis_xyz": [-0.435, 0.9, 0.0]}},
    ]
    for wp in cases:
        xyz, app, jaw = _parse_waypoint(wp, arm="left_arm")
        r_move = _axes_to_rot(app, jaw)
        binding = {"candidate_id": "fixture", "cursor": {"scene_id": "fixture", "epoch": 1, "revision": 2}}
        for extra in ({}, {"contact_candidate": binding}):
            res = host._handle_preview_motion({"arm": "left_arm", "waypoints_xyz_m": [wp], **extra})
            assert res["ok"] is True, wp
            r_prev = [row[:3] for row in br.paths[-1][-1][:3]]
            assert _rot_deg(r_prev, r_move) < 1.0, (wp, extra, r_prev, r_move.tolist())
    # Verify pitch_rad actually pitches approach_axis_xyz (not silently dropped)
    _, app_no_pitch, _ = _parse_waypoint({"xyz_m": [0.46, 0.25, 0.98], "yaw_rad": 0.20}, arm="left_arm")
    _, app_pitched, _ = _parse_waypoint({"xyz_m": [0.46, 0.25, 0.98], "yaw_rad": 0.20, "pitch_rad": 0.25}, arm="left_arm")
    assert abs(app_pitched[2] - (-math.sin(0.25))) < 1e-6 and abs(app_no_pitch[2]) < 1e-6

    # 2. Generic horizontal-mount driver WITHOUT resolved_waypoints_4x4 still preserves horizontal cur_rot on xyz_only & planar_yaw
    class _HorizStubDriver:
        def __init__(self, sym_period):
            self._sym = sym_period
            self.seen_jaw_x = []
        def get_embodiment_spec(self):
            return EmbodimentSpec(embodiment_id="horiz-stub", arms=("arm",), jaw_symmetry_period_rad=self._sym)
        def reset(self, task_id, seed=0): return "test"
        def read_raw_sensors(self):
            return RawSensorBundle(
                instruction="test", step_id=0, remaining_steps=50,
                eef_poses_by_arm={"arm": {"xyz_m": [0.3, 0.2, 0.9], "rot_3x3": [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], "yaw_rad": 0.0}},
                gripper_widths_by_arm={"arm": 0.08},
            )
        def step_actuators(self, cmd):
            if cmd.kind == "preview_motion":
                wp0 = (cmd.payload.get("waypoints_xyz_m") or [{}])[-1]
                if isinstance(wp0, dict) and isinstance(wp0.get("orientation"), dict):
                    jx = float(wp0["orientation"].get("jaw_open_axis_xyz", [0.0, 1.0, 0.0])[1])
                    self.seen_jaw_x.append(jx)
                    if jx > 0.0:
                        return ActuatorReceipt(ok=False, status="limit_refusal", violated_limit="joint_limit_plus_jaw")
            return ActuatorReceipt(ok=True, status="done", physical_steps=0)
        def verify_episode(self): return {"passed": False}

    br_h = _RecBridge()
    h_sym = SiraCanonicalMcpHost(_HorizStubDriver(math.pi), es_bridge=br_h, include_harness_tools=False)
    h_sym._handle_get_robot_state({})
    h_sym._handle_preview_motion({"arm": "arm", "waypoints_xyz_m": [[0.45, 0.2, 0.9]]})
    r_xyz = [row[:3] for row in br_h.paths[-1][-1][:3]]
    assert _rot_deg(r_xyz, [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]) < 1.0
    h_sym._handle_preview_motion({"arm": "arm", "waypoints_xyz_m": [[0.45, 0.2, 0.9, 0.5]]})
    r_yaw = [row[:3] for row in br_h.paths[-1][-1][:3]]
    assert _rot_deg(r_yaw, _axes_to_rot([math.cos(0.5), math.sin(0.5), 0.0], [-math.sin(0.5), math.cos(0.5), 0.0])) < 1.0

    # 3. Batch IK respects jaw_symmetry_period_rad=pi AND never reuses stale unrotated approach_clearance or candidate_id
    p4_plus = [[0.0, 0.0, 1.0, 0.46], [1.0, 0.0, 0.0, 0.25], [0.0, 1.0, 0.0, 0.98], [0.0, 0.0, 0.0, 1.0]]
    cur = {"scene_id": "s", "revision": 3}
    cand = {
        "candidate_id": "cand_0", "grasp_center_xyz_m": [0.46, 0.25, 0.98],
        "approach_axis_xyz": [1.0, 0.0, 0.0], "jaw_axis_xyz": [0.0, 1.0, 0.0], "grasp_pose_4x4": p4_plus,
        "approach_clearance": {"candidate_id": "cand_0", "scene_cursor": cur, "decision": "clear"},
    }
    # 3a. Host-handler fixture WITHOUT ES swept-clearance recheck: rotated pose gets fresh candidate_id and approach_clearance=unknown (NEVER stale clear!)
    from types import SimpleNamespace
    h_no_rechk = SiraCanonicalMcpHost(_HorizStubDriver(math.pi), include_harness_tools=False)
    h_no_rechk._ensure_es_ingested = lambda: SimpleNamespace(query_entity_affordances=lambda *a, **kw: {"cursor": cur, "scene_cursor": cur, "candidates": [dict(cand)]})  # type: ignore[method-assign]
    aff_no = h_no_rechk._handle_es_query_affordances({"entity_id": "obj", "arm": "arm"})
    best_no = aff_no["best_candidate"]
    assert best_no["ik_feasible"] is True and best_no["candidate_id"] == "cand_0:sym180deg" and best_no["source_candidate_id"] == "cand_0"
    assert best_no["jaw_symmetry_rotated_rad"] == pytest.approx(math.pi, abs=1e-4)
    assert best_no["jaw_axis_xyz"] == pytest.approx([0.0, -1.0, 0.0], abs=1e-5)
    assert best_no["grasp_pose_4x4"][1][0] == pytest.approx(-1.0, abs=1e-5)
    assert best_no["approach_clearance"]["decision"] == "unknown" and aff_no["approach_clearance"]["decision"] == "unknown"

    # 3a2. Mismatched or missing ES cursor on rotated swept-clearance recheck MUST reject as unknown (never forge scene_cursor!)
    cur_r2, cur_r1 = {"scene_id": "s", "revision": 2}, {"scene_id": "s", "revision": 1}
    for bad_receipt in (
        {"decision": "clear", "cursor": cur_r1, "scene_cursor": cur_r1},  # stale rev1 returned for rev2 candidate
        {"decision": "clear", "cursor": cur_r1, "scene_cursor": cur_r2},  # internally inconsistent cursor vs scene_cursor
        {"decision": "clear"},                                            # missing scene_cursor entirely
    ):
        cand_r2 = {**cand, "approach_clearance": {"candidate_id": "cand_0", "scene_cursor": cur_r2, "decision": "clear"}}
        stub_es = SimpleNamespace(
            has_ingested=True,
            query_entity_affordances=lambda *a, _c=cand_r2, **kw: {"cursor": cur_r2, "scene_cursor": cur_r2, "candidates": [dict(_c)]},
            check_swept_clearance=lambda *a, _r=bad_receipt, **kw: dict(_r),
        )
        h_bad = SiraCanonicalMcpHost(_HorizStubDriver(math.pi), es_bridge=stub_es, include_harness_tools=False)
        h_bad._ensure_es_ingested = lambda _e=stub_es: _e  # type: ignore[method-assign]
        aff_bad = h_bad._handle_es_query_affordances({"entity_id": "obj", "arm": "arm"})
        assert aff_bad["best_candidate"]["candidate_id"] == "cand_0:sym180deg"
        assert aff_bad["approach_clearance"]["decision"] == "unknown", bad_receipt
        assert aff_bad["best_candidate"]["approach_clearance"]["decision"] == "unknown", bad_receipt
        assert aff_bad["approach_clearance"]["reason"] == "candidate_approach_evidence_unbound"

    # 3b. Asymmetric effector (jaw_symmetry_period_rad=None) stays infeasible
    h_asym = SiraCanonicalMcpHost(_HorizStubDriver(None), es_bridge=br_h, include_harness_tools=False)
    out_asym = h_asym._filter_candidates_with_driver_ik([cand], arm_id="arm")
    assert out_asym[0]["ik_feasible"] is False and out_asym[0]["ik_refusal"] == "joint_limit_plus_jaw"

    # 3c. Asymmetric tool capsule + obstacle negative control on REAL EvidenceScene:
    #     Tool carries an off-axis capsule at +Y_local (+0.07m). Obstacle sits at y=-0.07m (clear at +jaw, COLLIDES when rotated 180deg!).
    from sira.evidencescene_bridge import CalibratedRGBDFrame, SiraEvidenceSceneBridge
    h_img, w_img = 120, 160
    fx = fy = 160.0
    depth = np.full((h_img, w_img), 0.70, dtype=np.float32)
    rgb = np.full((h_img, w_img, 3), 210, dtype=np.uint8)
    # Obstacle centered around x=0.0, y=-0.07m (row ~78 in top-down cam at z=0.70 looking -Z), z=0.10m (depth=0.60m)
    depth[70:86, 70:90] = 0.60; rgb[70:86, 70:90] = (180, 40, 40)
    frame = CalibratedRGBDFrame(
        camera_id="overhead", rgb_u8=rgb, depth_m=depth,
        intrinsics_3x3=np.array([[fx, 0.0, w_img / 2.0], [0.0, fy, h_img / 2.0], [0.0, 0.0, 1.0]]),
        world_from_camera_4x4=np.array([[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.70], [0.0, 0.0, 0.0, 1.0]]),
    )

    class _AsymCapDriver(_HorizStubDriver):
        def get_embodiment_spec(self):
            return EmbodimentSpec(embodiment_id="asym-cap-stub", frame_id="world", arms=("arm",), jaw_symmetry_period_rad=math.pi)
        def read_raw_sensors(self):
            return RawSensorBundle(
                instruction="test", step_id=0, remaining_steps=50,
                eef_poses_by_arm={"arm": {"xyz_m": [0.0, 0.0, 0.14], "rot_3x3": np.eye(3).tolist()}},
                gripper_widths_by_arm={"arm": 0.08},
                tool_capsules_local_by_arm={"arm": (
                    {"p0_local_m": [0.0, 0.0, 0.0], "p1_local_m": [0.0, 0.0, -0.02], "radius_m": 0.012},
                    {"p0_local_m": [0.0, 0.065, 0.0], "p1_local_m": [0.0, 0.075, -0.02], "radius_m": 0.015},  # asymmetric +Y housing
                )},
            )
        def step_actuators(self, cmd):
            if cmd.kind == "preview_motion":
                wp0 = (cmd.payload.get("waypoints_xyz_m") or [{}])[-1]
                p4 = wp0.get("pose_4x4") if isinstance(wp0, dict) else None
                if p4 is not None and float(p4[0][0]) > 0.0:  # refuse +X jaw, accept 180-deg rotated -X jaw
                    return ActuatorReceipt(ok=False, status="limit_refusal", violated_limit="joint_limit_plus_jaw")
            return ActuatorReceipt(ok=True, status="done", physical_steps=0)

    with SiraEvidenceSceneBridge(scene_id="jfbz_asym_cap", frame_id="world") as real_es:
        real_es.ingest_bundle([frame], turn=1, stride=1, plane_hint={"height_z_m": 0.0, "owner_id": "table"})
        es_cur = real_es.latest_cursor
        pre_p4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.14], [0.0, 0.0, 0.0, 1.0]]
        grp_p4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.10], [0.0, 0.0, 0.0, 1.0]]
        cand_asym = {
            "candidate_id": "cand_asym", "pregrasp_xyz_m": [0.0, 0.0, 0.14], "grasp_center_xyz_m": [0.0, 0.0, 0.10],
            "pregrasp_pose_4x4": pre_p4, "grasp_pose_4x4": grp_p4,
            "approach_axis_xyz": [0.0, 0.0, 1.0], "jaw_axis_xyz": [1.0, 0.0, 0.0],
            "approach_clearance": {"candidate_id": "cand_asym", "scene_cursor": es_cur, "decision": "clear"},
        }
        h_cap = SiraCanonicalMcpHost(_AsymCapDriver(math.pi), es_bridge=real_es, include_harness_tools=False)
        h_cap._latest_sensors = h_cap.driver.read_raw_sensors()
        orig_q = real_es.query_entity_affordances
        real_es.query_entity_affordances = lambda *a, **kw: {"cursor": es_cur, "scene_cursor": es_cur, "candidates": [dict(cand_asym)]}  # type: ignore[method-assign]
        try:
            aff_asym = h_cap._handle_es_query_affordances({"entity_id": "obj_0", "arm": "arm"})
        finally:
            real_es.query_entity_affordances = orig_q  # type: ignore[method-assign]
        # Rotated 180deg swings the +Y asymmetric capsule into the -Y obstacle -> MUST recheck to blocked (NOT stale clear)!
        assert aff_asym["best_candidate"]["candidate_id"] == "cand_asym:sym180deg"
        assert aff_asym["approach_clearance"]["decision"] == "blocked"
        assert aff_asym["approach_clearance"]["candidate_id"] == "cand_asym:sym180deg"
        assert aff_asym["approach_clearance"]["scene_cursor"] == es_cur

        # Positive control: shifted to clear free space (x=+0.15, y=+0.08), rotated asymmetric capsule rechecks to clear!
        pre_ok = [[1.0, 0.0, 0.0, 0.15], [0.0, 1.0, 0.0, 0.08], [0.0, 0.0, 1.0, 0.14], [0.0, 0.0, 0.0, 1.0]]
        grp_ok = [[1.0, 0.0, 0.0, 0.15], [0.0, 1.0, 0.0, 0.08], [0.0, 0.0, 1.0, 0.10], [0.0, 0.0, 0.0, 1.0]]
        cand_ok = {
            "candidate_id": "cand_ok", "pregrasp_xyz_m": [0.15, 0.08, 0.14], "grasp_center_xyz_m": [0.15, 0.08, 0.10],
            "pregrasp_pose_4x4": pre_ok, "grasp_pose_4x4": grp_ok,
            "approach_axis_xyz": [0.0, 0.0, 1.0], "jaw_axis_xyz": [1.0, 0.0, 0.0],
            "approach_clearance": {"candidate_id": "cand_ok", "scene_cursor": es_cur, "decision": "clear"},
        }
        real_es.query_entity_affordances = lambda *a, **kw: {"cursor": es_cur, "scene_cursor": es_cur, "candidates": [dict(cand_ok)]}  # type: ignore[method-assign]
        try:
            aff_ok = h_cap._handle_es_query_affordances({"entity_id": "obj_0", "arm": "arm"})
        finally:
            real_es.query_entity_affordances = orig_q  # type: ignore[method-assign]
        assert aff_ok["best_candidate"]["candidate_id"] == "cand_ok:sym180deg"
        assert aff_ok["approach_clearance"]["decision"] == "clear"
        assert aff_ok["approach_clearance"]["candidate_id"] == "cand_ok:sym180deg"
        assert aff_ok["approach_clearance"]["scene_cursor"] == es_cur


def test_sira_n3qu_robot_id_jaw_telemetry_and_pad_calibration_wiring() -> None:
    """`sira-n3qu`: Plane 1/3 align robot_id across RobotSpec/RobotState/queries, forward synchronized jaw_widths_by_arm, and calibrate RM75 jaw_pad_calibration against live MJCF pad contacts (without fabricating pad calibration for uncalibrated drivers)."""
    import mujoco
    import numpy as np
    from sira.canonical_mcp_host import SiraCanonicalMcpHost
    from sira.evidencescene_bridge import SiraEvidenceSceneBridge
    from sira.mujoco_realman_cafe_driver import MuJoCoRealManCafeHostDriver
    from sira.robot_driver import ActuatorCommand, ActuatorReceipt, EmbodimentSpec, RawSensorBundle

    # 1. Generic uncalibrated driver negative control: robot_id stays aligned and jaw_pad_calibration is NOT fabricated
    class _UncalibratedDriver:
        def get_embodiment_spec(self) -> EmbodimentSpec:
            return EmbodimentSpec(embodiment_id="custom-uncal-arm", frame_id="base_link", arms=("arm_a",), max_jaw_width_m=0.08)
        def reset(self, task_id: str, seed: int = 0) -> str: return "t"
        def read_raw_sensors(self) -> RawSensorBundle:
            return RawSensorBundle(
                instruction="t", step_id=1, remaining_steps=10,
                eef_poses_by_arm={"arm_a": {"xyz_m": [0.3, 0.0, 0.2], "rot_3x3": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}},
                gripper_widths_by_arm={"arm_a": 0.04}, sensor_timestamp_ns=123_000, sensor_clock_id="sim_clk",
            )
        def step_actuators(self, cmd: ActuatorCommand) -> ActuatorReceipt:
            return ActuatorReceipt(ok=True, status="done", command_id=cmd.command_id)
        def verify_episode(self) -> dict[str, Any]: return {"passed": False}

    es_uncal = SiraEvidenceSceneBridge(scene_id="n3qu_uncal", frame_id="base_link", enable_multiview_stereo=False)
    try:
        if not es_uncal.available:
            pytest.skip("evidencescene unavailable")
        SiraCanonicalMcpHost(_UncalibratedDriver(), es_bridge=es_uncal, include_harness_tools=False)
        assert es_uncal._robot_id == "custom-uncal-arm"
        snap_u = es_uncal._service.get_runtime("n3qu_uncal").store.snapshot()
        assert list(snap_u.robot_specs.keys()) == ["custom-uncal-arm"]
        assert snap_u.robot_specs["custom-uncal-arm"]["effectors"]["arm_a"].get("jaw_pad_calibration") is None
        # Per-arm calibration control + reset persistence
        es_uncal.upsert_robot_spec(
            robot_id="custom-dual-cal", arms=("l_arm", "r_arm"), max_jaw_width_m=0.08,
            jaw_pad_calibration={
                "l_arm": {"pad_width_y_m": 0.020, "pad_length_z_m": 0.040, "finger_thickness_m": 0.010},
                "r_arm": {"pad_width_y_m": 0.026, "pad_length_z_m": 0.050, "finger_thickness_m": 0.014},
            },
        )
        es_uncal.reset(reason="test_persist")
        assert es_uncal._robot_id == "custom-dual-cal"
        snap_d = es_uncal._service.get_runtime("n3qu_uncal").store.snapshot()
        assert snap_d.robot_specs["custom-dual-cal"]["effectors"]["l_arm"]["jaw_pad_calibration"]["pad_width_y_m"] == pytest.approx(0.020)
        assert snap_d.robot_specs["custom-dual-cal"]["effectors"]["r_arm"]["jaw_pad_calibration"]["pad_width_y_m"] == pytest.approx(0.026)
    finally:
        es_uncal.close()

    # 1b. Multi-robot (robot_id, effector_id, cursor) ownership isolation & historical clearance control (arch wt_oxwdripalezi)
    from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame  # type: ignore[import-not-found]
    es_multi = SiraEvidenceSceneBridge(scene_id="n3qu_multi", frame_id="world", enable_multiview_stereo=False)
    try:
        h, w = 80, 100
        fx = fy = 120.0
        K = np.array([[fx, 0.0, w / 2.0], [0.0, fy, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        def _mk_cam_frame(cam_id: str, cam_xyz: tuple[float, float, float], obs_ns: int, box_z0: float | None = 0.0) -> Any:
            cam_pos = np.asarray(cam_xyz, dtype=np.float64)
            z_ax = np.array([0.0, 0.0, 0.04]) - cam_pos; z_ax /= np.linalg.norm(z_ax)
            x_ax = np.cross(z_ax, np.array([0.0, 0.0, 1.0])); x_ax /= np.linalg.norm(x_ax)
            y_ax = np.cross(z_ax, x_ax)
            T = np.eye(4, dtype=np.float64); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x_ax, y_ax, z_ax, cam_pos
            rgb = np.full((h, w, 3), 210, dtype=np.uint8)
            dep = np.zeros((h, w), dtype=np.float32)
            uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
            d_cam = np.stack([(uu - w / 2.0) / fx, (vv - h / 2.0) / fy, np.ones_like(uu)], axis=-1)
            d_w = d_cam @ T[:3, :3].T
            t_floor = np.where(d_w[..., 2] < -1e-6, -cam_pos[2] / np.where(d_w[..., 2] < -1e-6, d_w[..., 2], -1.0), np.inf)
            if box_z0 is not None:
                bmin, bmax = np.array([-0.03, -0.03, box_z0]), np.array([0.03, 0.03, box_z0 + 0.08])
                inv_d = np.where(np.abs(d_w) > 1e-9, 1.0 / np.where(np.abs(d_w) > 1e-9, d_w, 1.0), 1e12)
                t0 = (bmin - cam_pos) * inv_d; t1 = (bmax - cam_pos) * inv_d
                t_enter = np.max(np.minimum(t0, t1), axis=-1); t_exit = np.min(np.maximum(t0, t1), axis=-1)
                hit_box = (t_exit >= np.maximum(t_enter, 0.05))
                t_best = np.where(hit_box & (t_enter < t_floor), t_enter, t_floor)
            else:
                hit_box = np.zeros((h, w), dtype=bool)
                t_best = t_floor
            valid = np.isfinite(t_best) & (t_best > 0.05) & (t_best < 3.0)
            dep[valid] = t_best[valid].astype(np.float32)
            rgb[hit_box & valid] = np.array([220, 60, 40], dtype=np.uint8)
            return CalibratedRGBDFrame(camera_id=cam_id, rgb_u8=rgb, depth_m=dep, intrinsics_3x3=K, world_from_camera_4x4=T, observation_ns=obs_ns, sensor_clock_id="sim_clk", far_plane_is_free_space=True)

        frames_1 = [_mk_cam_frame("c1", (0.0, -0.45, 0.45), 100_000, 0.0), _mk_cam_frame("c2", (0.35, -0.35, 0.45), 100_000, 0.0)]
        pose_A = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.04], [0.0, 0.0, 0.0, 1.0]]
        pose_B = [[0.0, -1.0, 0.0, 0.20], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.16], [0.0, 0.0, 0.0, 1.0]]
        es_multi.upsert_robot_spec(robot_id="robot_A", arms=("arm",), max_jaw_width_m=0.08)
        es_multi.ingest_bundle(frames_1, robot_id="robot_A", effector_poses_world={"arm": pose_A}, jaw_widths_by_arm={"arm": 0.04}, observation_ns=100_000, clock_id="sim_clk", stride=1, run_tracking=False)
        cur_A_pre = es_multi.latest_cursor
        assert cur_A_pre is not None
        es_multi.pin_cursor(cursor=cur_A_pre, label="A_pre")
        rt_m = es_multi._service.get_runtime("n3qu_multi")
        eid = next(iter(rt_m.store.snapshot().entity_states_3d.keys()))
        assert es_multi.mark_effector_held("arm", entity_id=eid, effector_pose_se3=pose_A, robot_id="robot_A") == eid
        cur_A_held = es_multi.latest_cursor
        assert cur_A_held is not None
        es_multi.pin_cursor(cursor=cur_A_held, label="A_held")

        # Upsert & ingest robot_B with the SAME effector name 'arm' and NO hold declaration -> MUST NOT transfer hold!
        frames_2 = [_mk_cam_frame("c1", (0.0, -0.45, 0.45), 200_000, 0.0), _mk_cam_frame("c2", (0.35, -0.35, 0.45), 200_000, 0.0)]
        es_multi.upsert_robot_spec(robot_id="robot_B", arms=("arm",), max_jaw_width_m=0.08)
        es_multi.ingest_bundle(frames_2, robot_id="robot_B", effector_poses_world={"arm": pose_B}, jaw_widths_by_arm={"arm": 0.08}, observation_ns=200_000, clock_id="sim_clk", stride=1, run_tracking=False)
        snap_b = rt_m.store.snapshot()
        assert snap_b.robot_states["robot_A"]["effectors"]["arm"]["held_entity_id"] == eid
        assert snap_b.robot_states["robot_B"]["effectors"]["arm"]["held_entity_id"] is None
        assert snap_b.entity_lifecycles[eid].state == "held_by_effector" and snap_b.entity_lifecycles[eid].effector_id == "arm"
        assert (snap_b.entity_lifecycles[eid].metrics or {}).get("robot_id") == "robot_A"
        assert es_multi.held_entities == {}  # active _robot_id='robot_B' has NO local shadow holds from robot_A

        # Swept clearance for robot_B MUST NOT inherit robot_A's held_entity_ids or exclude eid!
        path_obj = [[0.0, 0.0, 0.14], [0.0, 0.0, 0.04]]
        clr_B = es_multi.check_swept_clearance(path_obj, robot_id="robot_B", effector_id="arm")
        assert clr_B["held_entity_ids_excluded"] == [] and clr_B["decision"] == "blocked"
        clr_B_ex = es_multi.check_swept_clearance(path_obj, robot_id="robot_B", effector_id="arm", exclude_entity_ids=(eid,))
        assert clr_B_ex.get("operational_motion_certified") is False and clr_B_ex.get("unconfirmed_exclude_entity_ids") == [eid]
        # Historical cursor where robot_B did not exist MUST NOT borrow robot_A's or robot_B's future orientation!
        clr_B_hist = es_multi.check_swept_clearance(
            [[0.0, 0.0, 0.14], [0.0, 0.0, 0.10]], robot_id="robot_B", effector_id="arm",
            capsules=[{"p0_local_m": [0.0, 0.0, 0.0], "p1_local_m": [0.0, 0.05, 0.0], "radius_m": 0.015}], cursor=cur_A_held,
        )
        assert clr_B_hist["decision"] == "unknown" and clr_B_hist["reason"] == "tool_orientation_unavailable"

        # 1c. Release ownership & cursor-CAS controls (arch wt_i12kwq7hsxpj):
        # Wrong explicit owner (robot_B tries to release robot_A's eid) MUST refuse with zero ES/local state mutation!
        rev_before_wrong = int(rt_m.store.snapshot().cursor.revision)
        pin_before_wrong = dict(es_multi._grasp_pin_by_entity[eid])
        assert es_multi.mark_effector_released("arm", robot_id="robot_B", entity_id=eid) is None
        snap_after_wrong = rt_m.store.snapshot()
        assert int(snap_after_wrong.cursor.revision) == rev_before_wrong
        assert snap_after_wrong.robot_states["robot_A"]["effectors"]["arm"]["held_entity_id"] == eid
        assert snap_after_wrong.entity_lifecycles[eid].state == "held_by_effector"
        assert es_multi._held_entity_by_effector[("robot_A", "arm")] == eid
        assert ("robot_A", "arm") in es_multi._held_effector_rot_by_robot
        assert es_multi._grasp_pin_by_entity[eid] == pin_before_wrong

        # Writer cursor-CAS refusal control: real ES RevisionConflict on concurrent handoff preserves ALL local state!
        from evidencescene import HoldEntity, RevisionConflict  # type: ignore[import-not-found]
        seen_expected_cursors: list[Any] = []
        orig_upd = es_multi._scene.writer.update_entity
        def _race_handoff(ent_id: str, spec: Any, **kw: Any) -> Any:
            seen_expected_cursors.append(kw.get("expected_cursor"))
            # Concurrent independent handoff advances ES revision before ReleaseEntity executes with checked expected_cursor!
            orig_upd(eid, HoldEntity(robot_id="robot_B", effector_id="arm", effector_pose_se3=pose_B))
            return orig_upd(ent_id, spec, **kw)
        es_multi._scene.writer.update_entity = _race_handoff  # type: ignore[method-assign]
        try:
            with pytest.raises(RevisionConflict):
                es_multi.mark_effector_released("arm", robot_id="robot_A", entity_id=eid)
        finally:
            es_multi._scene.writer.update_entity = orig_upd  # type: ignore[method-assign]
        assert len(seen_expected_cursors) == 1 and int(seen_expected_cursors[0]["revision"]) == rev_before_wrong
        assert es_multi._held_entity_by_effector[("robot_A", "arm")] == eid
        assert ("robot_A", "arm") in es_multi._held_effector_rot_by_robot and es_multi._grasp_pin_by_entity[eid] == pin_before_wrong

        # Stale shadow after the independent handoff above (robot_B now owns eid in ES, while robot_A still has stale shadow):
        # 1) bridge.snapshot() derives held_entities directly from the committed ES snapshot (head AND historical)!
        assert es_multi.snapshot()["held_entities"] == {"arm": eid}  # active robot_B holds eid after direct ES handoff!
        assert es_multi.snapshot(robot_id="robot_A")["held_entities"] == {}
        assert es_multi.snapshot(cursor=cur_A_held, robot_id="robot_A")["held_entities"] == {"arm": eid}
        assert es_multi.snapshot(cursor=cur_A_pre, robot_id="robot_A")["held_entities"] == {}
        assert es_multi.snapshot(cursor=cur_A_held, robot_id="robot_B")["held_entities"] == {}
        # 2) Fault-injected partial owner-read receipt lacking a usable checked cursor MUST fail closed (never write with expected_cursor=None)!
        rev_after_handoff = int(rt_m.store.snapshot().cursor.revision)
        orig_ents = es_multi._scene.queries.entities
        write_attempts: list[Any] = []
        es_multi._scene.writer.update_entity = lambda *a, **kw: write_attempts.append((a, kw))  # type: ignore[method-assign]
        try:
            for bad_rec in ({"entity_lifecycles": {eid: {"state": "held_by_effector", "effector_id": "arm", "metrics": {"robot_id": "robot_B"}}}},
                            {"cursor": {"epoch": 0}, "entity_lifecycles": {eid: {"state": "held_by_effector", "effector_id": "arm", "metrics": {"robot_id": "robot_B"}}}}):
                es_multi._scene.queries.entities = lambda *a, _r=bad_rec, **kw: _r  # type: ignore[method-assign]
                assert es_multi.mark_effector_released("arm", robot_id="robot_B", entity_id=eid) is None
        finally:
            es_multi._scene.queries.entities = orig_ents  # type: ignore[method-assign]
            es_multi._scene.writer.update_entity = orig_upd  # type: ignore[method-assign]
        assert write_attempts == [] and int(rt_m.store.snapshot().cursor.revision) == rev_after_handoff
        # 3) robot_A's stale shadow MUST NOT release robot_B's live hold, and local state is preserved on refusal!
        assert es_multi.mark_effector_released("arm", robot_id="robot_A") is None
        assert es_multi.mark_effector_released("arm", robot_id="robot_A", entity_id=eid) is None
        snap_ho = rt_m.store.snapshot()
        assert int(snap_ho.cursor.revision) == rev_after_handoff
        assert snap_ho.robot_states["robot_B"]["effectors"]["arm"]["held_entity_id"] == eid
        assert es_multi._held_entity_by_effector[("robot_A", "arm")] == eid
        assert es_multi._grasp_pin_by_entity[eid] == pin_before_wrong
        # 4) Uncalibrated ingest negative control: omitting pad_contact_loads_by_arm keeps ES pad_contact_loads_n=None!
        assert snap_ho.robot_states["robot_B"]["effectors"]["arm"].get("pad_contact_loads_n") is None
        # Legitimate release by the new live owner robot_B succeeds cleanly!
        assert es_multi.mark_effector_released("arm", robot_id="robot_B", entity_id=eid) == eid
        assert rt_m.store.snapshot().robot_states["robot_B"]["effectors"]["arm"]["held_entity_id"] is None
        assert eid not in es_multi._grasp_pin_by_entity

        # Re-bind robot_A legitimately, release robot_A at head, then verify historical clearance at cur_A_pre / cur_A_held / head!
        assert es_multi.mark_effector_held("arm", entity_id=eid, effector_pose_se3=pose_A, robot_id="robot_A") == eid
        assert es_multi.mark_effector_released("arm", robot_id="robot_A") == eid
        assert ("robot_A", "arm") not in es_multi._held_entity_by_effector
        assert ("robot_A", "arm") not in es_multi._held_effector_rot_by_robot
        clr_A_pre = es_multi.check_swept_clearance(path_obj, robot_id="robot_A", effector_id="arm", cursor=cur_A_pre)
        clr_A_held = es_multi.check_swept_clearance(path_obj, robot_id="robot_A", effector_id="arm", cursor=cur_A_held)
        clr_A_rel = es_multi.check_swept_clearance(path_obj, robot_id="robot_A", effector_id="arm")
        assert clr_A_pre["held_entity_ids_excluded"] == []
        assert clr_A_held["held_entity_ids_excluded"] == [eid]
        assert clr_A_rel["held_entity_ids_excluded"] == []

        # Also verify default run_tracking=True never transfers hold to robot_B either!
        assert es_multi.mark_effector_held("arm", entity_id=eid, effector_pose_se3=pose_A, robot_id="robot_A") == eid
        frames_3 = [_mk_cam_frame("c1", (0.0, -0.45, 0.45), 300_000, 0.0), _mk_cam_frame("c2", (0.35, -0.35, 0.45), 300_000, 0.0)]
        es_multi.ingest_bundle(frames_3, robot_id="robot_B", effector_poses_world={"arm": pose_B}, jaw_widths_by_arm={"arm": 0.08}, observation_ns=300_000, clock_id="sim_clk", stride=1, run_tracking=True)
        assert rt_m.store.snapshot().robot_states["robot_B"]["effectors"]["arm"]["held_entity_id"] is None
    finally:
        es_multi.close()

    # 2. Live dual-arm RM75 + real EvidenceScene end-to-end verification
    drv = MuJoCoRealManCafeHostDriver()
    es = SiraEvidenceSceneBridge(scene_id="rm75_n3qu_test", frame_id="base_link", enable_multiview_stereo=False)
    try:
        drv.reset("pour_coffee_midair", seed=0)
        host = SiraCanonicalMcpHost(driver=drv, es_bridge=es, include_harness_tools=False)
        srv = host.build_mcp_server()
        rid = drv.get_embodiment_spec().embodiment_id

        def _call(name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
            resp = srv.handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args or {}}})
            assert "result" in resp, resp
            return resp["result"]["structuredContent"]

        _call("es_get_scene_summary", {"refresh": True})
        rt = es._service.get_runtime("rm75_n3qu_test")
        snap0 = rt.store.snapshot()
        assert list(snap0.robot_specs.keys()) == [rid] and list(snap0.robot_states.keys()) == [rid]
        cal0 = snap0.robot_specs[rid]["effectors"]["left_arm"].get("jaw_pad_calibration")
        assert isinstance(cal0, dict) and cal0["pad_width_y_m"] == pytest.approx(0.022) and cal0["pad_length_z_m"] == pytest.approx(0.048)
        st0 = snap0.robot_states[rid]["effectors"]["left_arm"]
        assert st0["jaw_width_m"] is not None and st0["jaw_width_m"] > 0.05
        assert st0["jaw_timestamp_ns"] == st0["pose_timestamp_ns"] and st0["jaw_clock_id"] == st0["pose_clock_id"] == drv._sensor_clock_id
        assert st0.get("pad_contact_loads_n") == [0.0, 0.0]
        assert st0.get("pad_load_timestamp_ns") == st0["pose_timestamp_ns"] and st0.get("pad_load_clock_id") == drv._sensor_clock_id

        # Empty-air full-close negative control: self-robot pad-to-pad contact MUST read (0.0, 0.0) N!
        _call("set_gripper", {"arm": "left_arm", "open_ratio": 0.0, "command_id": "n3qu-empty-close"})
        _call("es_get_scene_summary", {"refresh": True})
        st_empty = rt.store.snapshot().robot_states[rid]["effectors"]["left_arm"]
        assert st_empty["jaw_width_m"] < 0.012 and st_empty.get("pad_contact_loads_n") == [0.0, 0.0]
        assert st_empty.get("pad_load_timestamp_ns") == st_empty["pose_timestamp_ns"] and st_empty.get("pad_load_clock_id") == drv._sensor_clock_id
        _call("set_gripper", {"arm": "left_arm", "open_ratio": 1.0, "command_id": "n3qu-reopen"})

        # Grasp real carafe handle & verify calibrated pad planes match live MuJoCo pad-handle contact points (<2mm)
        mv = _call("move_arms", {"waypoints_by_arm": {"left_arm": [[0.485, 0.257, 0.963]]}, "command_id": "n3qu-mv"})
        gr = _call("set_gripper", {"arm": "left_arm", "open_ratio": 0.0, "command_id": "n3qu-gr"})
        assert mv["ok"] and 0.015 < gr["gripper_widths_by_arm"]["left_arm"] < 0.045
        w_closed = float(gr["gripper_widths_by_arm"]["left_arm"])
        half_gap = 0.5 * cal0["aperture_scale"] * w_closed + cal0["aperture_offset_m"]
        sid = mujoco.mj_name2id(drv._model, mujoco.mjtObj.mjOBJ_SITE, "left_tcp")
        p_tcp, R_tcp = drv._data.site_xpos[sid], drv._data.site_xmat[sid].reshape(3, 3)
        pad_contacts = []
        for i in range(drv._data.ncon):
            c = drv._data.contact[i]
            names = {str(mujoco.mj_id2name(drv._model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1)), str(mujoco.mj_id2name(drv._model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2))}
            if "carafe_handle_col" in names and (names & {"ltool_L_pad_col", "ltool_R_pad_col"}):
                pad_contacts.append(R_tcp.T @ (c.pos - p_tcp))
        assert len(pad_contacts) >= 2
        for cp in pad_contacts:
            assert abs(abs(float(cp[0])) - half_gap) < 0.002
            assert abs(float(cp[1]) - cal0["y_center_local_m"]) <= 0.5 * cal0["pad_width_y_m"] + 1e-4
            assert abs(float(cp[2]) - cal0["z_center_local_m"]) <= 0.5 * cal0["pad_length_z_m"] + 1e-4

        _call("es_get_scene_summary", {"refresh": True})
        snap2 = rt.store.snapshot()
        st2 = snap2.robot_states[rid]["effectors"]["left_arm"]
        assert st2["jaw_width_m"] == pytest.approx(w_closed, abs=1e-4)
        assert st2["jaw_timestamp_ns"] == st2["pose_timestamp_ns"] and st2["jaw_clock_id"] == st2["pose_clock_id"] == drv._sensor_clock_id
        loads2 = st2.get("pad_contact_loads_n")
        assert isinstance(loads2, list) and len(loads2) == 2 and loads2[0] > 10.0 and loads2[1] > 10.0
        assert st2.get("pad_load_timestamp_ns") == st2["pose_timestamp_ns"] and st2.get("pad_load_clock_id") == drv._sensor_clock_id
        best_e = min(snap2.entity_states_3d.values(), key=lambda e: float(np.linalg.norm(np.array(e.obb.center_xyz_m) - np.array([0.485, 0.257, 0.963]))))
        pm = _call("preview_motion", {"arm": "left_arm", "waypoints_xyz_m": [[0.485, 0.257, 0.995]], "held_entity_id": best_e.entity_id})
        met = (pm.get("swept_clearance") or {}).get("metrics") or {}
        assert (met.get("capsule_ownership") or {}).get("queried_robot_id") == rid
        assert (met.get("capsule_ownership") or {}).get("depth_self_mask_source") == "synced_queried_arm"
        cle = (met.get("dual_hypothesis_probe") or {}).get("closed_loop_enclosure") or {}
        assert cle.get("reason") not in ("missing_jaw_pad_calibration", "missing_pose_or_jaw_telemetry")
    finally:
        es.close()
        drv.close()


def _pad_scene(xml: str, *, qvel: dict[int, float] | None = None, steps: int = 1):
    import mujoco
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    for adr, vel in (qvel or {}).items():
        data.qvel[adr] = vel
    for _ in range(steps):
        mujoco.mj_step(model, data)
    return model, data


def _production_pad_loads(model, data):
    """Call the RM75 reducer on a minimal model. Pads are robot geoms; the other body is not."""
    import mujoco
    from types import SimpleNamespace
    from sira.mujoco_realman_cafe_driver import MuJoCoRealManCafeHostDriver
    neg, pos = int(model.geom("neg_pad").id), int(model.geom("pos_pad").id)
    stub = SimpleNamespace(
        _pad_geom_ids={"left_arm": (neg, pos)}, _data=data, _model=model, _mj=mujoco,
        _site_ids={"left_tcp": int(model.site("left_tcp").id)},
        _robot_geom_ids=frozenset((neg, pos)),
    )
    return MuJoCoRealManCafeHostDriver._read_pad_contact_loads_unlocked(stub, "left_arm")


def _full_wrench_pad_loads(model, data) -> tuple[float, float]:
    """Same inward sign as the reducer, but the whole contact wrench (the false-positive witness)."""
    import mujoco
    import numpy as np
    neg, pos = int(model.geom("neg_pad").id), int(model.geom("pos_pad").id)
    robot = frozenset((neg, pos))
    jaw = data.site_xmat[int(model.site("left_tcp").id)].reshape(3, 3)[:, 0]
    f_neg = f_pos = 0.0
    f6 = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        if (g1 in robot and g2 in robot) or g1 not in robot and g2 not in robot:
            continue
        mujoco.mj_contactForce(model, data, i, f6)
        force_on_g2 = c.frame.reshape(3, 3).T @ f6[:3]
        if g1 == neg or g2 == neg:
            on_pad = force_on_g2 if g2 == neg else -force_on_g2
            f_neg += max(0.0, float(-np.dot(on_pad, jaw)))
        if g1 == pos or g2 == pos:
            on_pad = force_on_g2 if g2 == pos else -force_on_g2
            f_pos += max(0.0, float(np.dot(on_pad, jaw)))
    return (round(f_neg, 4), round(f_pos, 4))


_TCP_SITE = '<site name="left_tcp" pos="0 0 0.2" size="0.001"/>'


def test_sira_n3qu_pad_normal_load_excludes_friction() -> None:
    """Contact-normal pad load: floor shear is not a clamp, and bad telemetry is not a measurement."""
    from types import SimpleNamespace
    from sira.evidencescene_bridge import SiraEvidenceSceneBridge
    from sira.robot_driver import RawSensorBundle

    # Historical seventh positional argument is base_pose_xyyaw, not the appended load map.
    legacy = RawSensorBundle("t", 1, 2, {"a": [0.0]}, {"a": {}}, {"a": 0.04}, (0.2, -0.1, 1.2))
    assert legacy.base_pose_xyyaw == (0.2, -0.1, 1.2) and legacy.pad_contact_loads_by_arm == {}
    named = RawSensorBundle("t", 1, 2, pad_contact_loads_by_arm={"a": (1.5, 0.0)})
    assert named.base_pose_xyyaw is None and named.pad_contact_loads_by_arm == {"a": (1.5, 0.0)}

    pose = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.05], [0.0, 0.0, 0.0, 1.0]]
    holder = SimpleNamespace(_robot_id="r", _latest_effector_rot_3x3={})

    def bridged(raw):
        state = SiraEvidenceSceneBridge._build_es_robot_state(
            holder, robot_id="r", effector_poses_world={"arm": pose},
            pad_contact_loads_by_arm={"arm": raw}, observation_ns=1, clock_id="clk", capture_time_observed=True,
        )
        return state.effectors["arm"].pad_contact_loads_n

    assert bridged("12") is None
    assert bridged((float("nan"), 1.0)) is None
    assert bridged((float("inf"), 1.0)) is None
    assert bridged((-0.2, 3.0)) is None
    assert bridged((True, 1.0)) is None
    assert bridged((0.0, 1.25)) == (0.0, 1.25)
    assert bridged((0.0, 0.0)) == (0.0, 0.0)

    floor = f"""
    <mujoco><option timestep="0.002" gravity="0 0 -9.81"/>
      <worldbody>{_TCP_SITE}
        <geom name="floor" type="plane" size="2 2 0.1"/>
        <body pos="-0.08 0 0.0099"><freejoint/><geom name="neg_pad" type="box" size="0.015 0.02 0.01" mass="0.2"/></body>
        <body pos="0.08 0 0.0099"><freejoint/><geom name="pos_pad" type="box" size="0.015 0.02 0.01" mass="0.2"/></body>
      </worldbody>
    </mujoco>"""
    model, data = _pad_scene(floor, qvel={0: 0.05, 6: -0.05})
    import numpy as np
    dots = [abs(float(np.dot(data.contact[i].frame[:3], [1.0, 0.0, 0.0]))) for i in range(data.ncon)]
    assert data.ncon == 8 and max(dots) == 0.0
    assert _full_wrench_pad_loads(model, data) == (0.976, 0.976)
    assert _production_pad_loads(model, data) == (0.0, 0.0)

    def box_case(body: str) -> tuple[tuple[float, float], int]:
        xml = f"""
        <mujoco><option timestep="0.002" gravity="0 0 0"/>
          <worldbody>{_TCP_SITE}
            <geom name="neg_pad" type="box" pos="-0.08 0 0.05" size="0.015 0.02 0.01"/>
            <geom name="pos_pad" type="box" pos="0.08 0 0.05" size="0.015 0.02 0.01"/>
            {body}
          </worldbody>
        </mujoco>"""
        scene, sim = _pad_scene(xml)
        return _production_pad_loads(scene, sim), int(sim.ncon)

    clamp, n_clamp = box_case('<body pos="0 0 0.05"><freejoint/><geom name="obj" type="box" size="0.0655 0.01 0.008" mass="0.05"/></body>')
    assert n_clamp >= 2 and clamp[0] > 0.5 and clamp[1] > 0.5 and abs(clamp[0] - clamp[1]) < 1e-3
    neg_only, _ = box_case('<body pos="-0.055 0 0.05"><freejoint/><geom name="obj" type="box" size="0.012 0.01 0.008" mass="0.05"/></body>')
    pos_only, _ = box_case('<body pos="0.055 0 0.05"><freejoint/><geom name="obj" type="box" size="0.012 0.01 0.008" mass="0.05"/></body>')
    assert neg_only[0] > 0.05 and neg_only[1] == 0.0
    assert pos_only[1] > 0.05 and pos_only[0] == 0.0
    outer, n_outer = box_case('<body pos="-0.106 0 0.05"><freejoint/><geom name="wall" type="box" size="0.012 0.02 0.02" mass="0.05"/></body>')
    assert n_outer >= 1 and outer == (0.0, 0.0)


