"""M3 Plane-1 RoboColiseumDriver Contract Tests (runs cleanly in pure .venv without GPU)."""
from __future__ import annotations

import ast
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image
import pytest
from scipy.spatial.transform import Rotation as R

from benchmarks.drivers.robocoliseum_driver import (
    RoboColiseumDriver,
    _build_geniesim_benchmark_cli,
    _check_workspace_bounds,
    _detect_geniesim_task_runtime,
    _extract_waypoint,
    _parse_native_eval,
    _resolve_geniesim_backend_identity,
    _tip_from_flange,
)
from sira.canonical_mcp_host import (
    ALLOWED_EVIDENCESCENE_TOOLS,
    ALLOWED_ROBOT_PRIMITIVE_TOOLS,
    SiraCanonicalMcpHost,
)
from sira.mcp_protocol import McpClient
from sira.robot_driver import ActuatorCommand, RobotDriver
from sira.sandbox import check_mcp_policy_ast


def _geniesim_repo_or_none() -> Path | None:
    env_p = os.environ.get("GENIESIM_REPO", "").strip()
    if env_p and Path(env_p).is_dir():
        return Path(env_p)
    return None


def _make_calibrated_obs(
    *,
    robot_type: str = "g2a_sim",
    ee_type: str = "zhiyuan_gripper_ctek90d",
    prompt: str = "Place the item onto the target surface",
    arm_dof: int = 7,
    gripper_states: list[float] | None = None,
    with_chassis: bool = True,
    with_depth: bool = True,
    end_pose: dict[str, Any] | None = None,
    q_left: list[float] | None = None,
    q_right: list[float] | None = None,
    waist_q: list[float] | None = None,
    episode_done: bool = False,
) -> dict[str, Any]:
    w, h = 96, 72
    img = Image.new("RGB", (w, h), (185, 190, 195))
    # Draw a distinct foreground object patch at center
    arr = np.asarray(img, dtype=np.uint8).copy()
    arr[28:44, 40:56] = (45, 170, 70)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    jpg_bytes = buf.getvalue()

    dep_mm = np.full((h, w), 1000, dtype="<u2")  # table at z = 1.75 - 1.00 = 0.75m
    dep_mm[28:44, 40:56] = 900  # object top at z = 0.85m
    # Camera looking straight down from (0.55, 0.0, 1.75) in base_link
    T_bc = [
        [0.0, -1.0, 0.0, 0.55],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 1.75],
        [0.0, 0.0, 0.0, 1.0],
    ]
    cal_ok = {
        "available": True,
        "rgb_depth_aligned": True,
        "pose_checked_against_render": True,
        "snapshot_id": "snap_m3",
        "frame": "base_link",
        "model": "opencv_pinhole",
        "depth_kind": "distance_to_image_plane",
        "width": w,
        "height": h,
        "fx": 120.0,
        "fy": 120.0,
        "cx": 0.5 * w,
        "cy": 0.5 * h,
        "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
        "optical_to_frame": T_bc,
        "depth_scale_m": 0.001,
    }
    stub = {"encoding": "JPEG", "image_data": jpg_bytes, "width": w, "height": h, "calibration": {"available": False}}
    images: dict[str, Any] = {
        "head": {
            "encoding": "JPEG",
            "image_data": jpg_bytes,
            "width": w,
            "height": h,
            "snapshot_id": "snap_m3",
            "calibration": cal_ok if with_depth else {"available": False},
        },
        "hand_left": dict(stub),
        "hand_right": dict(stub),
    }
    if with_depth:
        images["head_depth"] = {
            "encoding": "RAW_UINT16",
            "image_data": dep_mm.tobytes(),
            "width": w,
            "height": h,
            "snapshot_id": "snap_m3",
        }
    ql = list(q_left) if q_left is not None else [0.1] * arm_dof
    qr = list(q_right) if q_right is not None else [-0.1] * arm_dof
    g_st = list(gripper_states) if gripper_states is not None else [0.0, 0.0]
    ep = end_pose or {
        "base_link": {
            "left_arm": {"position": [0.40, 0.22, 1.05], "orientation": [0.0, 1.0, 0.0, 0.0]},
            "right_arm": {"position": [0.40, -0.22, 1.05], "orientation": [0.0, 1.0, 0.0, 0.0]},
        },
        "arm_base_link": {
            "left_arm": {"position": [0.30, 0.22, 0.35], "orientation": [0.0, 1.0, 0.0, 0.0]},
            "right_arm": {"position": [0.30, -0.22, 0.35], "orientation": [0.0, 1.0, 0.0, 0.0]},
        },
    }
    states: dict[str, Any] = {
        "arm_joint_states": ql + qr,
        "gripper_states": g_st,
        "waist_joint_states": list(waist_q) if waist_q is not None else [-0.5327, 0.8683, 0.0, 0.0, 0.0],
        "head_joint_states": [0.0, 0.0, 0.15],
        "end_pose": ep,
    }
    if with_chassis:
        states["chassis_states"] = [0.0, 0.0, 0.0]
    return {
        "robot_type": robot_type,
        "ee_type": ee_type,
        "prompt": prompt,
        "episode_done": episode_done,
        "states": states,
        "images": images,
    }


class _FakeGenieSimBus:
    """In-process deterministic Genie Sim bus stub for pure-CPU driver contract tests."""

    def __init__(
        self,
        initial_obs: dict[str, Any],
        *,
        eval_payload: dict[str, Any] | None = None,
        fail_on_step: int | None = None,
        freeze_flange_on_step: int | None = None,
    ) -> None:
        self._init_obs = initial_obs
        self._eval_payload = eval_payload or {
            "statistics": {"pbw": 1.0, "average": 1.0, "e2e": 1.0},
            "details": [{"result": {"scores": {"pbw": 1.0, "average": 1.0, "e2e": 1.0, "steps": [["Pick", 1.0], ["Place", 1.0]]}}}],
        }
        self._fail_on_step = fail_on_step
        self._freeze_flange_on_step = freeze_flange_on_step
        self.reset_calls: list[tuple[str, int]] = []
        self.replies: list[dict[str, Any]] = []
        self.final_reply: dict[str, Any] | None = None
        self.closed = False
        self._cur_obs = dict(initial_obs)

    def reset(self, task_id: str, seed: int = 0) -> dict[str, Any]:
        self.reset_calls.append((task_id, seed))
        self.replies.clear()
        self.final_reply = None
        self._cur_obs = {
            **self._init_obs,
            "loaded_task_id": task_id,
            "loaded_seed": int(seed),
            "states": dict(self._init_obs["states"]),
            "images": dict(self._init_obs["images"]),
        }
        return self._cur_obs

    def step(self, reply_payload: dict[str, Any]) -> dict[str, Any] | None:
        step_idx = len(self.replies) + 1
        self.replies.append(reply_payload)
        if self._fail_on_step is not None and step_idx == self._fail_on_step:
            raise ConnectionError("simulated websocket drop mid-dispatch")
        res = reply_payload["result"]
        st = dict(self._cur_obs["states"])
        ql_end = list(res["left_arm"]["values"][-1])
        qr_end = list(res["right_arm"]["values"][-1])
        if self._freeze_flange_on_step is not None and step_idx == self._freeze_flange_on_step:
            # Keep previous joint/flange pose to simulate physical contact stall!
            pass
        else:
            st["arm_joint_states"] = ql_end + qr_end
        if "waist" in res:
            st["waist_joint_states"] = list(res["waist"]["values"][-1])
        if "head" in res:
            st["head_joint_states"] = list(res["head"][-1])
        le = res["left_effector"][-1]
        re = res["right_effector"][-1]
        st["gripper_states"] = list(le) + list(re)
        self._cur_obs = {**self._cur_obs, "states": st}
        return self._cur_obs

    def finish_and_read_eval(self, final_reply: dict[str, Any] | None) -> dict[str, Any] | None:
        self.final_reply = final_reply
        return dict(self._eval_payload)

    def close(self) -> None:
        self.closed = True


def test_robocoliseum_driver_static_plane1_boundaries() -> None:
    path = Path("benchmarks/drivers/robocoliseum_driver.py")
    src = path.read_text(encoding="utf-8")
    loc = len(src.splitlines())
    assert loc <= 800, f"Plane-1 driver must stay <= 800 LOC, got {loc}"

    tree = ast.parse(src)
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert "McpServer" not in names
    assert "McpToolSpec" not in names
    assert not any(n.endswith("_SYSTEM_PROMPT") or n == "SYSTEM_INSTRUCTIONS" for n in names)

    cls_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RoboColiseumDriver")
    methods = {n.name for n in cls_node.body if isinstance(n, ast.FunctionDef)}
    required = {"get_embodiment_spec", "reset", "read_raw_sensors", "step_actuators", "verify_episode"}
    assert required.issubset(methods)

    # Zero-arg constructor must work cleanly on pure CPU (required by tools/run_cap_workspace.py)
    drv = RoboColiseumDriver()
    assert isinstance(drv, RobotDriver)
    spec = drv.get_embodiment_spec()
    assert spec.frame_id == "base_link"
    assert spec.arms == ("left", "right")
    assert spec.evidence_source == "simulator"


def test_waypoint_parser_bounds_interlock_and_eval_parser() -> None:
    xyz, yaw, orient, ref = _extract_waypoint([0.45, -0.15, 0.90], default_yaw=None)
    assert xyz == [0.45, -0.15, 0.90] and yaw is None and orient is None and ref == "tool_center"

    xyz2, yaw2, _, _ = _extract_waypoint([0.45, -0.15, 0.90, 0.75], default_yaw=0.0)
    assert xyz2 == [0.45, -0.15, 0.90] and yaw2 == pytest.approx(0.75)

    xyz3, yaw3, orient3, ref3 = _extract_waypoint(
        {"xyz_m": [0.50, 0.10, 0.85], "yaw_rad": -0.4, "eef_reference": "pinch_point"}, default_yaw=0.0
    )
    assert xyz3 == [0.50, 0.10, 0.85] and yaw3 == pytest.approx(-0.4) and orient3 is None and ref3 == "pinch_point"

    bounds = {"x": (-0.15, 1.15), "y": (-0.85, 0.85), "z": (0.45, 1.75)}
    assert _check_workspace_bounds([0.45, 0.0, 0.95], bounds) is None
    assert _check_workspace_bounds([1.40, 0.0, 0.95], bounds) is not None
    assert _check_workspace_bounds([0.45, -1.20, 0.95], bounds) is not None
    assert _check_workspace_bounds([0.45, 0.0, 0.10], bounds) is not None
    assert _check_workspace_bounds([float("nan"), 0.0, 0.95], bounds) == "non_finite_waypoint"

    ev = _parse_native_eval({"statistics": {"pbw": 0.64, "average": 0.75, "e2e": 0.0}})
    assert ev["passed"] is False and ev["pbw"] == 0.64 and ev["average"] == 0.75
    ev_none = _parse_native_eval(None)
    assert ev_none["passed"] is False and ev_none["pbw"] == 0.0


def test_driver_full_lifecycle_interlocks_idempotency_unknown_and_verify() -> None:
    repo = _geniesim_repo_or_none()
    obs0 = _make_calibrated_obs(
        with_chassis=True,
        with_depth=True,
        q_left=[0.2, 0.4, 0.3, -1.2, 0.1, 0.2, 0.0],
        q_right=[-0.2, -0.4, -0.3, -1.2, -0.1, 0.2, 0.0],
    )
    if repo is not None:
        obs0["states"]["end_pose"] = None  # let real URDF FK provide kinematically consistent flange poses
    obs0["chassis_odometry_authoritative"] = True
    obs0["timestamps"] = {"head": 9012345678, "states": 9012345678}
    bus = _FakeGenieSimBus(obs0)
    drv = RoboColiseumDriver(geniesim_repo=repo, transport=bus, allow_mobile_base=True, max_dispatches=10)

    instr = drv.reset("g2crsb90d_wbc_open_the_door", seed=0)
    assert instr == "Place the item onto the target surface"
    assert bus.reset_calls == [("g2crsb90d_wbc_open_the_door", 0)]

    spec = drv.get_embodiment_spec()
    assert spec.has_mobile_base is True
    assert spec.has_head is True
    assert spec.cameras == ("head", "hand_left", "hand_right")

    # Calibrated raw sensors include real EvidenceScene CalibratedRGBDFrame + proprioception
    sensors = drv.read_raw_sensors()
    assert sensors.sensor_timestamp_ns == sensors.frames[0].observation_ns == 9012345678
    assert sensors.sensor_clock_id == sensors.frames[0].sensor_clock_id
    assert drv.read_raw_sensors().sensor_timestamp_ns == sensors.sensor_timestamp_ns
    assert sensors.instruction == instr
    assert sensors.step_id == 0 and sensors.remaining_steps == 10
    assert len(sensors.frames) == 1 and sensors.frames[0].camera_id == "head"
    cam_poses = sensors.to_robot_state_dict(spec)["camera_poses"]
    assert len(cam_poses) == 1 and cam_poses[0]["camera_id"] == "head" and cam_poses[0]["parent_effector_id"] is None
    assert cam_poses[0]["observation_ns"] == sensors.sensor_timestamp_ns and cam_poses[0]["sensor_clock_id"] == sensors.sensor_clock_id
    assert sensors.frames[0].depth_m.shape == (72, 96)
    assert sensors.base_pose_xyyaw == (0.0, 0.0, 0.0)

    # Reachable nearby target relative to measured right tip (works in both passthrough & real G2 URDF IK)
    tip_r = sensors.eef_poses_by_arm["right"]["xyz_m"]
    wp_ok = [round(tip_r[0] + 0.04, 4), round(tip_r[1], 4), round(tip_r[2] - 0.02, 4)]

    # Preview motion: 0 physics steps; valid passes, out-of-bounds refuses
    p_ok = drv.step_actuators(ActuatorCommand(kind="preview_motion", payload={"arm": "right", "waypoints_xyz_m": [wp_ok]}))
    assert p_ok.ok is True and p_ok.physical_steps == 0
    p_bad = drv.step_actuators(ActuatorCommand(kind="preview_motion", payload={"arm": "right", "waypoints_xyz_m": [[3.50, 0.0, 0.95]]}))
    assert p_bad.ok is False and p_bad.status == "limit_refusal" and p_bad.violated_limit is not None
    assert len(bus.replies) == 0

    # Atomic move_arms + command_id idempotency (second call with same command_id does NOT double-step!)
    m1 = drv.step_actuators(
        ActuatorCommand(
            kind="move_arms",
            command_id="cmd-move-1",
            payload={"waypoints_by_arm": {"right": [wp_ok]}, "max_speed_scale": 1.0},
        )
    )
    assert m1.ok is True and m1.status == "done" and m1.physical_steps > 0
    assert len(bus.replies) == 1
    assert "wheels" in bus.replies[0]["result"]  # WBC chassis engage hold on first chunk!
    m1_dup = drv.step_actuators(
        ActuatorCommand(
            kind="move_arms",
            command_id="cmd-move-1",
            payload={"waypoints_by_arm": {"right": [wp_ok]}},
        )
    )
    assert m1_dup == m1 and len(bus.replies) == 1

    # set_gripper with out-of-range open_ratio refuses; valid close settles >= 36 rows on G2 CTEK90d
    g_bad = drv.step_actuators(ActuatorCommand(kind="set_gripper", payload={"arm": "right", "open_ratio": 1.5}))
    assert g_bad.ok is False and g_bad.status == "limit_refusal"
    g_ok = drv.step_actuators(ActuatorCommand(kind="set_gripper", command_id="cmd-grip-1", payload={"arm": "right", "preset": "close"}))
    assert g_ok.ok is True and g_ok.physical_steps >= 36
    assert "grasp_outcome" in g_ok.telemetry

    # move_base enforces local bounds & emits POSE_DELTA
    b_bad = drv.step_actuators(ActuatorCommand(kind="move_base", payload={"dx_m": 2.5, "dy_m": 0.0, "dyaw_rad": 0.0}))
    assert b_bad.ok is False and b_bad.status == "limit_refusal"
    b_ok = drv.step_actuators(ActuatorCommand(kind="move_base", command_id="cmd-base-1", payload={"dx_m": 0.35, "dy_m": 0.0, "dyaw_rad": 0.1}))
    assert b_ok.ok is True and "wheels" in bus.replies[-1]["result"]
    assert b_ok.telemetry["base_stalled"] is True
    assert drv.read_raw_sensors().base_pose_xyyaw == (0.0, 0.0, 0.0)  # Fixture reports stationary chassis.

    # set_body head limit refusal vs valid head pan/tilt
    h_bad = drv.step_actuators(ActuatorCommand(kind="set_body", payload={"head_pan_tilt_rad": [2.0, 0.1]}))
    assert h_bad.ok is False and h_bad.status == "limit_refusal"
    h_ok = drv.step_actuators(ActuatorCommand(kind="set_body", command_id="cmd-head-1", payload={"head_pan_tilt_rad": [0.1, 0.25]}))
    assert h_ok.ok is True and "head" in bus.replies[-1]["result"]

    # go_home and hold
    assert drv.step_actuators(ActuatorCommand(kind="go_home", command_id="cmd-home")).ok is True
    assert drv.step_actuators(ActuatorCommand(kind="hold", command_id="cmd-hold", payload={"steps": 8})).ok is True

    # Harness-only verify_episode sends final done=True reply and returns official scores
    ver = drv.verify_episode()
    assert ver["passed"] is True
    assert ver["evidence_source"] == "simulator"
    assert ver["official_submission"] is False
    assert ver["hardware_approval"] is False
    assert ver["metrics"]["pbw"] == 1.0 and ver["metrics"]["e2e"] == 1.0
    assert bus.final_reply is not None and bus.final_reply["result"]["episode_done"] is True
    drv.close()
    assert bus.closed is True


def test_driver_transport_failure_unknown_outcome_and_budget_interlock() -> None:
    obs0 = _make_calibrated_obs(with_chassis=False, with_depth=False)
    bus = _FakeGenieSimBus(obs0, fail_on_step=2)
    drv = RoboColiseumDriver(transport=bus, allow_mobile_base=False, max_dispatches=2)
    drv.reset("g2crsb90d_finemanip_insert_coin_into_money_box", seed=1)

    # Fixed-base embodiment refuses move_base
    mb_ref = drv.step_actuators(ActuatorCommand(kind="move_base", payload={"dx_m": 0.2}))
    assert mb_ref.ok is False and mb_ref.status == "limit_refusal" and mb_ref.violated_limit == "mobile_base_unsupported"

    # Step 1 succeeds
    r1 = drv.step_actuators(ActuatorCommand(kind="hold", command_id="c1", payload={"steps": 6}))
    assert r1.ok is True and r1.status == "done"

    # Step 2 throws transport error -> MUST return status="unknown" (no auto-retry!) and cache in ledger
    r2 = drv.step_actuators(ActuatorCommand(kind="hold", command_id="c2", payload={"steps": 6}))
    assert r2.ok is False and r2.status == "unknown"
    assert len(bus.replies) == 2  # no silent retry!
    assert drv.step_actuators(ActuatorCommand(kind="hold", command_id="c2", payload={"steps": 6})).status == "unknown"

    # Dispatch budget (2) is now exhausted -> refuses further motion
    r3 = drv.step_actuators(ActuatorCommand(kind="hold", command_id="c3", payload={"steps": 6}))
    assert r3.ok is False and r3.status == "limit_refusal" and r3.violated_limit == "dispatch_budget_exhausted"


def test_driver_wuji_urdf_capsules_and_canonical_mcp_host_stage2_replay(tmp_path: Path) -> None:
    """End-to-end Plane 1 -> Plane 2 (EvidenceScene) -> Plane 3 (SiraCanonicalMcpHost) -> Plane 4 (0-codegen replay)."""
    from sira.agent_engine import SiraAgentEngine
    from sira.evidencescene_bridge import SiraEvidenceSceneBridge

    repo = _geniesim_repo_or_none()
    wuji_g40 = [0.0] * 40
    obs0 = _make_calibrated_obs(
        robot_type="g2a_sim",
        ee_type="wuji",
        prompt="Stack the bowls cleanly",
        arm_dof=7,
        gripper_states=wuji_g40,
        with_chassis=False,
        with_depth=True,
        q_left=[0.2, 0.4, 0.3, -1.2, 0.1, 0.2, 0.0],
        q_right=[-0.2, -0.4, -0.3, -1.2, -0.1, 0.2, 0.0],
        waist_q=[0.0, 0.0, 0.0, 0.0, 0.0],
        end_pose=None if repo is not None else None,
    )
    if repo is not None:
        # Remove end_pose so local URDF FK computes consistent Wuji flange poses!
        obs0["states"]["end_pose"] = None

    bus = _FakeGenieSimBus(obs0)
    drv = RoboColiseumDriver(
        geniesim_repo=repo,
        default_embodiment=("g2a_sim", "wuji"),
        allow_mobile_base=False,
        max_dispatches=16,
        transport=bus,
    )
    drv.reset("g2crsbwuji_dexmanip_stack_bowls", seed=1)

    spec = drv.get_embodiment_spec()
    assert spec.embodiment_id == "g2_crsb_wuji"
    assert spec.effector_dof_per_arm == 20
    assert spec.has_mobile_base is False
    if repo is not None:
        assert len(spec.urdf_xml) > 1000
        sensors = drv.read_raw_sensors()
        assert len(sensors.robot_link_capsules_world) >= 48

    # Wire into Plane-2 EvidenceScene + ONE Canonical Plane-3 MCP Host (Stage-2 online: include_harness_tools=False!)
    bridge = SiraEvidenceSceneBridge(scene_id="m3_rc_canonical", frame_id="base_link")
    host = SiraCanonicalMcpHost(drv, es_bridge=bridge, include_harness_tools=False)
    server = host.build_mcp_server()
    tool_names = {t["name"] for t in server.list_tools_dicts()}
    assert "reset_task" not in tool_names and "verify_task" not in tool_names
    assert "move_base" not in tool_names  # pruned because Wuji has_mobile_base=False!
    assert tool_names.issubset(ALLOWED_ROBOT_PRIMITIVE_TOOLS | ALLOWED_EVIDENCESCENE_TOOLS)

    # Execute a Stage-2 frozen policy with 0 online LLM calls through SiraAgentEngine + SQLite WAL!
    policy_src = (
        "def run_policy(mcp, params):\n"
        "    st = mcp.get_robot_state()\n"
        "    scene = mcp.es_get_scene_summary()\n"
        "    prev = mcp.preview_motion(arm='right', waypoints_xyz_m=[[0.55, -0.20, 0.92]])\n"
        "    g = mcp.set_gripper(arm='right', preset='pinch', open_ratio=0.0, command_id='wuji-pinch-1')\n"
        "    q = mcp.query_command_status(command_id='wuji-pinch-1')\n"
        "    return {\n"
        "        'instruction': st['instruction'],\n"
        "        'n_entities': len(scene.get('entity_states_3d') or {}),\n"
        "        'preview_ok': prev['ok'],\n"
        "        'grip_ok': g['ok'],\n"
        "        'ledger_found': q['found'],\n"
        "    }\n"
    )
    replay = SiraAgentEngine.execute_compiled_policy(
        source=policy_src,
        journal_path=tmp_path / "m3_stage2.sqlite",
        server=server,
        params={"task_id": "g2crsbwuji_dexmanip_stack_bowls", "seed": 1},
        run_tag="m3-contract",
        max_calls=30,
        workspace_dir=tmp_path,
    )
    assert replay["ast_compliant"] is True
    assert replay["runtime_error"] is None, replay
    rv = replay["return_value"]
    assert rv["instruction"] == "Stack the bowls cleanly"
    assert rv["n_entities"] >= 1
    assert rv["grip_ok"] is True and rv["ledger_found"] is True
    assert bridge.has_ingested is True
    # Wuji 20-DoF pinch vector was dispatched over the bus!
    assert len(bus.replies[-1]["result"]["right_effector"][0]) == 20
    bridge.close()
    drv.close()


def test_driver_restart_embodiment_switch_contact_stall_and_dynamic_loader() -> None:
    import importlib

    # Verify exact `tools/run_cap_workspace.py --driver benchmarks.drivers.robocoliseum_driver:RoboColiseumDriver` load path
    mod = importlib.import_module("benchmarks.drivers.robocoliseum_driver")
    drv_cls = getattr(mod, "RoboColiseumDriver")
    assert drv_cls is RoboColiseumDriver
    assert isinstance(drv_cls(), RobotDriver)

    # Restart + embodiment switch: G2 7-DoF mobile -> ARX_One 6-DoF fixed-base resets ledger & spec cleanly
    obs_g2 = _make_calibrated_obs(with_chassis=True, with_depth=False)
    obs_arx = _make_calibrated_obs(
        robot_type="arx_sim",
        ee_type="arx_gripper",
        prompt="Sort the desk items",
        arm_dof=6,
        gripper_states=[0.04, 0.04],
        with_chassis=False,
        with_depth=False,
    )
    obs_arx["states"]["waist_joint_states"] = []
    obs_arx["states"]["head_joint_states"] = []

    class _SwitchBus(_FakeGenieSimBus):
        def reset(self, task_id: str, seed: int = 0) -> dict[str, Any]:
            self._init_obs = obs_arx if "arx" in task_id else obs_g2
            return super().reset(task_id, seed)

    bus = _SwitchBus(obs_g2)
    drv = RoboColiseumDriver(geniesim_repo=None, transport=bus, allow_mobile_base=True, max_dispatches=8)
    drv.reset("g2crsb90d_wbc_open_the_door", seed=0)
    assert drv.get_embodiment_spec().arm_dof == 7
    assert drv.get_embodiment_spec().has_mobile_base is True
    r1 = drv.step_actuators(ActuatorCommand(kind="hold", command_id="reused-id", payload={"steps": 4}))
    assert r1.ok is True and drv.read_raw_sensors().step_id == 1

    # Second reset switches embodiment to 6-DoF fixed-base ARX_One and clears ledger/counters
    instr2 = drv.reset("arxone_desktop_sort_items", seed=2)
    assert instr2 == "Sort the desk items"
    spec2 = drv.get_embodiment_spec()
    assert spec2.embodiment_id == "arx" and spec2.arm_dof == 6 and spec2.has_mobile_base is False
    assert drv.read_raw_sensors().step_id == 0
    r2 = drv.step_actuators(ActuatorCommand(kind="hold", command_id="reused-id", payload={"steps": 4}))
    assert r2.ok is True and len(bus.replies) == 1  # ledger cleared on reset!

    # Contact-stall guard under real G2 URDF (`freeze_flange_on_step=1` -> status="halted_contact")
    repo = _geniesim_repo_or_none()
    if repo is not None:
        obs_stall = _make_calibrated_obs(
            with_chassis=False,
            with_depth=False,
            q_left=[0.2, 0.4, 0.3, -1.2, 0.1, 0.2, 0.0],
            q_right=[-0.2, -0.4, -0.3, -1.2, -0.1, 0.2, 0.0],
        )
        obs_stall["states"]["end_pose"] = None
        stall_bus = _FakeGenieSimBus(obs_stall, freeze_flange_on_step=1)
        stall_drv = RoboColiseumDriver(geniesim_repo=repo, transport=stall_bus, allow_mobile_base=False)
        stall_drv.reset("g2crsb90d_finemanip_stall_check", seed=0)
        tip_r = stall_drv.read_raw_sensors().eef_poses_by_arm["right"]["xyz_m"]
        wp_far = [round(tip_r[0] + 0.06, 4), round(tip_r[1], 4), round(tip_r[2] - 0.03, 4)]
        rec = stall_drv.step_actuators(
            ActuatorCommand(
                kind="move_arms",
                command_id="stall-1",
                payload={"waypoints_by_arm": {"right": [wp_far]}, "guard_mode": "stop_on_stall"},
            )
        )
        assert rec.ok is True and rec.status == "halted_contact"
        assert rec.telemetry["blocked_contact"]["right"]["blocked"] is True


def test_sira_gow_and_7fa_ws_terminal_handshake_container_reap_and_torso_capsules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify sira-gow (Genie Sim post-episode_done terminal WS handshake + podman rm -f reap)
    and sira-7fa (URDF torso/chest/shoulder link capsules covering G2 chest column).
    """
    import asyncio
    import json
    import subprocess
    import threading
    import msgpack
    from websockets.asyncio.client import connect
    from benchmarks.drivers.robocoliseum_driver import RoboColiseumDriver, _GenieSimContainerBus

    reaped_cmds: list[list[str]] = []

    class _FakeContainerProc:
        def __init__(self, cmd: list[str], bus_ref: _GenieSimContainerBus) -> None:
            self._done = threading.Event()
            # Extract --infer-host=127.0.0.1:<port> from inner command string
            inner_cmd = cmd[-1]
            port = int(inner_cmd.split("--infer-host=127.0.0.1:")[1].split()[0])
            out_dir = bus_ref._out_dir
            assert out_dir is not None

            def _sim_client() -> None:
                async def _run() -> None:
                    async with connect(f"ws://127.0.0.1:{port}", max_size=32 * 1024**2) as ws:
                        # 1. Initial reset observation
                        await ws.send(msgpack.packb({"params": {"prompt": "Insert block", "episode_done": False}}, use_bin_type=True))
                        rep1 = msgpack.unpackb(await ws.recv(), raw=False)
                        assert rep1["result"]["episode_done"] is True
                        # 2. Genie Sim post-episode_done terminal observation handshake BEFORE writing evaluate_ret_*.json!
                        await ws.send(msgpack.packb({"params": {"prompt": "Insert block", "episode_done": True}}, use_bin_type=True))
                        rep2 = msgpack.unpackb(await ws.recv(), raw=False)
                        assert rep2["result"]["episode_done"] is True
                        nb = out_dir / "native_bench"
                        nb.mkdir(parents=True, exist_ok=True)
                        (nb / "evaluate_ret_0.json").write_text(
                            json.dumps({"statistics": {"pbw": 0.75, "average": 0.75, "e2e": 1.0}}),
                            encoding="utf-8",
                        )

                try:
                    asyncio.run(_run())
                finally:
                    self._done.set()

            self._thr = threading.Thread(target=_sim_client, daemon=True)
            self._thr.start()

        def poll(self) -> int | None:
            return 0 if self._done.is_set() else None

        def wait(self, timeout: float | None = None) -> int:
            if not self._done.wait(timeout=timeout):
                raise subprocess.TimeoutExpired(cmd="podman", timeout=timeout or 0.0)
            return 0

        def terminate(self) -> None:
            self._done.set()

        def kill(self) -> None:
            self._done.set()

    bus = _GenieSimContainerBus(geniesim_repo=tmp_path, cache_root=tmp_path / "cache")
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda cmd, **kw: _FakeContainerProc(list(cmd), bus),
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kw: reaped_cmds.append([str(x) for x in cmd]),
    )
    obs0 = bus.reset("g2crsb90d_finemanip_insert_building_block", seed=0)
    assert obs0["prompt"] == "Insert block"
    eval_out = bus.finish_and_read_eval({"result": {"episode_done": True, "need_depth": False}})
    bus.close()
    assert eval_out is not None and eval_out["statistics"]["e2e"] == 1.0
    assert any(cmd[:3] == ["podman", "rm", "-f"] for cmd in reaped_cmds), reaped_cmds

    # sira-7fa: URDF torso/chest/shoulder capsules emitted in read_raw_sensors()
    repo = _geniesim_repo_or_none()
    if repo is not None:
        obs_torso = _make_calibrated_obs(with_chassis=True, with_depth=True)
        obs_torso["states"]["waist_joint_states"] = [-0.4, 0.8, 0.3, 0.0, 0.0]
        obs_torso["states"]["end_pose"] = None
        t_drv = RoboColiseumDriver(geniesim_repo=repo, transport=_FakeGenieSimBus(obs_torso))
        t_drv.reset("g2crsb90d_finemanip_insert_building_block", seed=0)
        bundle = t_drv.read_raw_sensors()
        torso_caps = [c for c in bundle.robot_link_capsules_world if float(c["radius_m"]) >= 0.139]
        assert len(torso_caps) >= 3, f"Expected torso spine + shoulder capsules, got {torso_caps}"
        assert all(c.get("owner_role") == "base" for c in torso_caps), torso_caps
        arm_caps = [c for c in bundle.robot_link_capsules_world if float(c["radius_m"]) < 0.139]
        assert arm_caps and all(c.get("effector_id") in ("left", "right") for c in arm_caps), arm_caps


def test_sira_du4_wire_faithful_geniesim_obs0_and_manifest_identity_verification(tmp_path: Path) -> None:
    import json
    from sira.embodied_world import EmbodiedWorld

    # Create wire-faithful Genie Sim task YAML layout (matching upstream geniesim_benchmark/config/*.yaml)
    repo_root = tmp_path / "genie_sim"
    cfg_dir = repo_root / "source/geniesim_benchmark/src/geniesim_benchmark/config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    task_slug = "g2crsb90d_finemanip_insert_building_block"
    (cfg_dir / f"{task_slug}.yaml").write_text(
        "\n".join(
            [
                "app:",
                "  enable_rate_limit: true",
                "benchmark:",
                "  task_name: table_task_g2_crsb_90d_room2_building_block_main",
                "  platform: g2_crsb_90d",
                "  sub_task_name: insert_building_block",
                "  model_arc: corobot",
                "  num_episode: 1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    class _WireFaithfulGenieSimTransport:
        def __init__(
            self,
            *,
            wire_sub_task: str = "insert_building_block",
            manifest_task_name: str = "table_task_g2_crsb_90d_room2_building_block_main",
            manifest_sub_task: str = "insert_building_block",
            manifest_instance_override: int | None = None,
            robot_type: str = "g2a_sim",
            ee_type: str = "zhiyuan_gripper_ctek90d",
            episode_done: bool = False,
            step_num: int | None = None,
            write_manifest: bool = True,
        ) -> None:
            self._wire_sub_task = wire_sub_task
            self._manifest_task_name = manifest_task_name
            self._manifest_sub_task = manifest_sub_task
            self._manifest_instance_override = manifest_instance_override
            self._robot_type = robot_type
            self._ee_type = ee_type
            self._episode_done = episode_done
            self._step_num = step_num
            self._write_manifest = write_manifest
            self._out_dir: Path | None = None
            self._counter = 0

        def reset(self, task_id: str, seed: int = 0) -> dict[str, Any]:
            self._counter += 1
            self._out_dir = tmp_path / f"eval_out_{self._counter}"
            if self._write_manifest:
                m_dir = self._out_dir / "native_bench" / self._manifest_task_name / self._manifest_sub_task
                m_dir.mkdir(parents=True, exist_ok=True)
                actual_iid = int(seed) if self._manifest_instance_override is None else self._manifest_instance_override
                manifest = {
                    "version": 1,
                    "run_id": "0123456789abcdef0123456789abcdef",
                    "result_file": "evaluate_ret_00.json",
                    "identity": {
                        "parameters": {
                            "task_name": self._manifest_task_name,
                            "sub_task_name": self._manifest_sub_task,
                            "instance_ids": str(actual_iid),
                            "model_arc": "corobot",
                        }
                    },
                    "task_config": {
                        "specific_task_name": self._manifest_task_name,
                        "sub_task_name": self._manifest_sub_task,
                    },
                    "plan": [{"episode_idx": 0, "instance_id": actual_iid, "file_idx": 0, "episode_id": 0}],
                    "completed": [],
                    "skipped": [],
                }
                (m_dir / "checkpoint_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            # Wire-faithful corobotpolicy.py:485-506 payload: ZERO loaded_task_id/loaded_seed/instance_id/seed keys!
            obs = _make_calibrated_obs(
                robot_type=self._robot_type,
                ee_type=self._ee_type,
                prompt="Insert the building block into the matching slot",
                episode_done=self._episode_done,
            )
            for forbidden_key in ("loaded_task_id", "task_id", "loaded_seed", "instance_id", "seed"):
                obs.pop(forbidden_key, None)
            obs["task_name"] = self._wire_sub_task
            obs["episode_idx"] = 0
            if self._step_num is not None:
                obs["step_num"] = self._step_num
            return obs

    # 1. Positive control: multi-seed reset (seed=0 and seed=1) through EmbodiedWorld(require_episode_identity=True)
    ok_drv = RoboColiseumDriver(geniesim_repo=repo_root, transport=_WireFaithfulGenieSimTransport())
    ok_world = EmbodiedWorld(driver=ok_drv)
    for s in (0, 1):
        rst = ok_world.reset_episode(task_slug, seed=s, require_episode_identity=True)
        assert rst["identity_verified"] is True
        assert rst["task_id"] == task_slug and rst["seed"] == s
        assert ok_drv.get_episode_identity() == (task_slug, s)

    # 2. Negative controls: every mismatch or missing runtime proof fails closed before policy execution
    bad_transports = [
        _WireFaithfulGenieSimTransport(wire_sub_task="insert_coin"),
        _WireFaithfulGenieSimTransport(manifest_task_name="table_task_wrong_main"),
        _WireFaithfulGenieSimTransport(manifest_instance_override=7),
        _WireFaithfulGenieSimTransport(robot_type="arx_sim", ee_type="arx_gripper"),
        _WireFaithfulGenieSimTransport(episode_done=True),
        _WireFaithfulGenieSimTransport(step_num=2),
        _WireFaithfulGenieSimTransport(write_manifest=False),
    ]
    for bad_tr in bad_transports:
        bad_drv = RoboColiseumDriver(geniesim_repo=repo_root, transport=bad_tr)
        bad_world = EmbodiedWorld(driver=bad_drv)
        with pytest.raises(RuntimeError, match="did not positively acknowledge backend episode identity"):
            bad_world.reset_episode(task_slug, seed=0, require_episode_identity=True)
        assert bad_drv.get_episode_identity() is None


def test_sira_s64_wuji_measured_per_finger_receipts_and_six_controls() -> None:
    """`sira-s64`: Verify `RoboColiseumDriver` + `SiraCanonicalMcpHost` preserve factual 20-DoF Wuji finger
    measurements across all 6 controls using independent synthetic joint readbacks (never command-echo sensors).
    """
    import copy

    class _IndependentWujiBus:
        def __init__(self, mode: str) -> None:
            self.mode = mode
            self.step_count = 0

        def reset(self, task_id: str, seed: int = 0) -> dict[str, Any]:
            self.step_count = 0
            obs = _make_calibrated_obs(
                robot_type="g2a_sim",
                ee_type="wuji",
                prompt="Pinch the small peg",
                arm_dof=7,
                gripper_states=[0.05] * 40,
                with_chassis=False,
                with_depth=False,
            )
            obs["loaded_task_id"] = task_id
            obs["loaded_seed"] = seed
            obs["episode_idx"] = 0
            obs["step_num"] = 0
            return obs

        def step(self, reply: dict[str, Any]) -> dict[str, Any] | None:
            self.step_count += 1
            if self.mode == "terminal_none":
                return None
            cmd_l = [float(v) for v in reply["result"]["left_effector"][-1]]
            cmd_r = [float(v) for v in reply["result"]["right_effector"][-1]]
            obs = _make_calibrated_obs(
                robot_type="g2a_sim",
                ee_type="wuji",
                prompt="Pinch the small peg",
                arm_dof=7,
                gripper_states=[0.0] * 40,
                with_chassis=False,
                with_depth=False,
            )
            obs["loaded_task_id"] = "g2crsbwuji_dexmanip_pinch"
            obs["loaded_seed"] = 1
            obs["episode_idx"] = 0
            obs["step_num"] = self.step_count
            if self.mode == "clear_to_limit":
                # Independent synthetic encoder measurement with +0.012/-0.008 rad noise (NOT command echo, within 0.06 rad)
                meas_r = [v + (0.012 if i % 2 == 0 else -0.008) for i, v in enumerate(cmd_r)]
                obs["states"]["gripper_states"] = [v + 0.005 for v in cmd_l] + meas_r
            elif self.mode == "measured_lag":
                # Independent stall on thumb (0..3) and index (4..7) by 0.24 rad; non-holder fingers reach closed limit
                meas_r = [v + 0.01 for v in cmd_r]
                for idx in (1, 2, 5, 6):
                    meas_r[idx] = cmd_r[idx] - 0.24 if cmd_r[idx] >= 0 else cmd_r[idx] + 0.24
                obs["states"]["gripper_states"] = list(cmd_l) + meas_r
            elif self.mode == "truncated_readback":
                obs["states"]["gripper_states"] = [0.1] * 18
            elif self.mode == "missing_readback":
                obs["states"].pop("gripper_states", None)
            elif self.mode == "epoch_mismatch":
                meas_r = [v + 0.01 for v in cmd_r]
                obs["states"]["gripper_states"] = list(cmd_l) + meas_r
                obs["loaded_seed"] = 99  # Stale/mismatched episode seed!
            return copy.deepcopy(obs)

    def _call_pinch(mode: str, *, runtime: str = "isaac") -> dict[str, Any]:
        drv = RoboColiseumDriver(
            geniesim_repo=None,
            default_embodiment=("g2a_sim", "wuji"),
            allow_mobile_base=False,
            native_runtime=runtime,
            transport=_IndependentWujiBus(mode),
        )
        drv.reset("g2crsbwuji_dexmanip_pinch", seed=1)
        srv = SiraCanonicalMcpHost(drv, es_bridge=None, include_harness_tools=False).build_mcp_server()
        resp = srv.handle_rpc({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "set_gripper",
                "arguments": {"arm": "right", "preset": "pinch", "open_ratio": 0.0, "command_id": f"wuji-{mode}-{runtime}"},
            },
        })
        return resp["result"]["structuredContent"]

    # 1. Clear-to-limit (independent synthetic encoder readback within tracking tolerance)
    r_clear = _call_pinch("clear_to_limit")
    go_clear = r_clear["telemetry"]["grasp_outcome"]
    assert go_clear["status"] == "closed_to_limit_empty"
    assert go_clear["holding"] is False
    assert go_clear["source_kind"] == "proprioceptive_joint_lag_only_not_contact_truth"
    assert go_clear["max_err_rad_by_finger"]["thumb"] == pytest.approx(0.012, abs=1e-3)

    # 2. Measured per-finger lag on pinch holder fingers (thumb + index)
    r_lag = _call_pinch("measured_lag")
    go_lag = r_lag["telemetry"]["grasp_outcome"]
    assert go_lag["status"] == "stalled_holding"
    assert go_lag["holding"] is True
    assert set(go_lag["holder_fingers_stopped"]) == {"thumb", "index"}
    assert go_lag["source_kind"] == "proprioceptive_joint_lag_only_not_contact_truth"

    # 3. Missing & truncated readbacks -> honest unavailable
    for bad_mode in ("truncated_readback", "missing_readback"):
        r_bad = _call_pinch(bad_mode)
        assert r_bad["telemetry"]["grasp_outcome"]["status"] == "unavailable"
        assert r_bad["telemetry"]["grasp_outcome"]["holding"] is None
        assert r_bad["telemetry"]["grasp_outcome"]["source_kind"] == "proprioception_missing"

    # 4. Terminal / no-new-observation (`transport.step` returns None) -> honest unavailable (never reuses obs0!)
    r_term = _call_pinch("terminal_none")
    assert r_term["telemetry"]["fresh_observation"] is False
    assert r_term["telemetry"]["grasp_outcome"]["status"] == "unavailable"
    assert r_term["telemetry"]["grasp_outcome"]["holding"] is None

    # 5. Epoch mismatch -> honest unavailable
    r_ep = _call_pinch("epoch_mismatch")
    assert r_ep["telemetry"]["fresh_observation"] is False
    assert r_ep["telemetry"]["grasp_outcome"]["status"] == "unavailable"
    assert r_ep["telemetry"]["grasp_outcome"]["holding"] is None

    # 6. Unsupported runtime (`newton`) -> honest untold
    r_untold = _call_pinch("measured_lag", runtime="newton")
    assert r_untold["telemetry"]["grasp_outcome"]["status"] == "untold"
    assert r_untold["telemetry"]["grasp_outcome"]["holding"] is None
    assert r_untold["telemetry"]["grasp_outcome"]["source_kind"] == "proprioception_unavailable_for_contact_on_runtime"




@pytest.mark.parametrize("timestamps", [None, {"head": 12, "states": 13}, {"head": False, "states": 0}])
def test_packet_without_paired_clock_and_declared_odometry(timestamps):
    obs = _make_calibrated_obs(with_chassis=True, with_depth=True)
    obs["timestamps"] = timestamps
    obs["states"]["chassis_states"] = [0.3, 0.1, 0.0]
    driver = RoboColiseumDriver(transport=_FakeGenieSimBus(obs), allow_mobile_base=True)
    driver.reset("g2crsb90d_wbc_open_the_door", seed=0)
    bundle = driver.read_raw_sensors()
    assert bundle.sensor_timestamp_ns is bundle.sensor_clock_id is None
    assert bundle.frames[0].observation_ns is None
    assert bundle.base_pose_xyyaw is None
    receipt = driver.step_actuators(ActuatorCommand(kind="move_base", payload={"dx_m": 0.2}))
    assert receipt.ok
    assert receipt.telemetry["base_stalled"] is None
    assert driver.read_raw_sensors().base_pose_xyyaw is None


def _es_pose_4x4(approach: np.ndarray, jaw: np.ndarray, xyz: list[float]) -> np.ndarray:
    """Canonical EvidenceScene pose_4x4 columns: jaw (col0), normal (col1), approach (col2)."""
    approach = approach / np.linalg.norm(approach)
    jaw = jaw - float(np.dot(jaw, approach)) * approach
    jaw = jaw / np.linalg.norm(jaw)
    normal = np.cross(approach, jaw)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2] = jaw, normal, approach
    pose[:3, 3] = xyz
    return pose


def test_sira_hze_6dof_se3_waypoints_preserve_exact_orientation_and_reject_invalid() -> None:
    """sira-hze: preview_motion & move_arms accept 4x4 SE(3), pose_4x4, rot_3x3 and orientation+roll_rad,
    solve the exact URDF flange rotation, and fail closed on non-orthonormal matrices."""
    obs0 = _make_calibrated_obs(with_chassis=True, with_depth=False)
    bus = _FakeGenieSimBus(obs0)
    drv = RoboColiseumDriver(transport=bus, allow_mobile_base=True, max_dispatches=8)
    drv.reset("g2crsb90d_finemanip_insert_coin_into_money_box", seed=0)
    tip_r = drv.read_raw_sensors().eef_poses_by_arm["right"]["xyz_m"]
    target = [round(tip_r[0] + 0.03, 4), round(tip_r[1], 4), round(tip_r[2] - 0.01, 4)]
    r_ft = drv._emb.r_flange_tool("right")
    tool_offset = drv._tool_offset("right")

    approach = np.array([0.0, -1.0, 0.0])  # horizontal side approach (non-top-down!)
    jaw = np.array([1.0, 0.0, 0.0])
    pose4 = _es_pose_4x4(approach, jaw, target)
    normal = pose4[:3, 1]

    def _solved_tip_rotation(waypoint: Any) -> dict[str, Any]:
        segs, err = drv._resolve_arm_segments("right", [waypoint])
        assert err is None, err
        assert segs is not None and len(segs) == 1
        flange_end = segs[0][1]
        return _tip_from_flange(flange_end, tool_offset, r_ft)

    waypoints: list[tuple[str, Any]] = [
        ("4x4_matrix", pose4.tolist()),
        ("pose_4x4", {"xyz_m": target, "pose_4x4": pose4.tolist()}),
        ("rot_3x3", {"xyz_m": target, "rot_3x3": pose4[:3, :3].tolist()}),
    ]
    for label, wp in waypoints:
        tip = _solved_tip_rotation(wp)
        assert np.allclose(tip["rot_3x3"], pose4[:3, :3], atol=1e-6), label
        assert np.allclose(tip["approach_axis_xyz"], approach, atol=1e-6), label
        assert np.allclose(tip["jaw_open_axis_xyz"], jaw, atol=1e-6), label
        receipt = drv.step_actuators(ActuatorCommand(kind="preview_motion", payload={"arm": "right", "waypoints_xyz_m": [wp]}))
        assert receipt.ok is True and receipt.physical_steps == 0, (label, receipt)
    assert bus.replies == []  # previews never dispatch physics

    # `orientation` with an explicit roll_rad must rotate jaw/normal exactly about the approach axis.
    roll = 0.35
    tip_rolled = _solved_tip_rotation(
        {"xyz_m": target, "orientation": {"approach_axis_xyz": approach.tolist(), "jaw_open_axis_xyz": jaw.tolist(), "roll_rad": roll}}
    )
    c, s = np.cos(roll), np.sin(roll)
    jaw_rolled, normal_rolled = c * jaw + s * normal, -s * jaw + c * normal
    expected_rolled = np.column_stack([jaw_rolled, normal_rolled, approach])
    assert np.allclose(tip_rolled["rot_3x3"], expected_rolled, atol=1e-6)
    assert np.allclose(tip_rolled["approach_axis_xyz"], approach, atol=1e-6)
    receipt_rolled = drv.step_actuators(
        ActuatorCommand(
            kind="preview_motion",
            payload={"arm": "right", "waypoints_xyz_m": [{"xyz_m": target, "orientation": {"approach_axis_xyz": approach.tolist(), "jaw_open_axis_xyz": jaw.tolist(), "roll_rad": roll}}]},
        )
    )
    assert receipt_rolled.ok is True

    # move_arms must dispatch the 6-DoF waypoint instead of silently falling back to the current flange quat.
    moved = drv.step_actuators(
        ActuatorCommand(kind="move_arms", command_id="cmd-4x4", payload={"waypoints_by_arm": {"right": [pose4.tolist()]}})
    )
    assert moved.ok is True and moved.status == "done" and moved.physical_steps > 0
    assert len(bus.replies) == 1
    assert len(bus.replies[0]["result"]["right_arm"]["values"]) == moved.physical_steps

    # Non-orthonormal / malformed SE(3) matrices fail closed as `limit_refusal` with zero dispatch.
    bad_rot = np.eye(3)
    bad_rot[0, 0] = 2.0
    bad_pose4 = pose4.copy()
    bad_pose4[:3, :3] = bad_rot
    bad_bottom = pose4.copy()
    bad_bottom[3, :] = [1.0, 0.0, 0.0, 1.0]
    for bad in (
        {"xyz_m": target, "rot_3x3": bad_rot.tolist()},
        {"xyz_m": target, "pose_4x4": bad_pose4.tolist()},
        bad_bottom.tolist(),
    ):
        prev_bad = drv.step_actuators(ActuatorCommand(kind="preview_motion", payload={"arm": "right", "waypoints_xyz_m": [bad]}))
        assert prev_bad.ok is False and prev_bad.status == "limit_refusal"
        assert isinstance(prev_bad.violated_limit, str) and prev_bad.violated_limit.startswith("invalid_waypoint:")
        move_bad = drv.step_actuators(
            ActuatorCommand(kind="move_arms", command_id="cmd-bad-se3", payload={"waypoints_by_arm": {"right": [bad]}})
        )
        assert move_bad.ok is False and move_bad.status == "limit_refusal"
    assert len(bus.replies) == 1  # zero dispatch from every invalid waypoint


_RUNTIME_TASK_CASES = (
    # task slug suffix, YAML, expected runtime, identity seed source
    ("cloth_hanger", "runtime: libuipc\nbenchmark:\n  task_name: cloth_hanger\n", "libuipc", 7),
    ("rubik_cube_solve", "benchmark:\n  backend: mujoco\n  task_name: rubik_cube_solve\n", "mujoco", 7),
    ("wok_flip", "runtime: newton\nbenchmark:\n  task_name: wok_flip\n", "newton", 7),
    ("fold_cloth", "runtime: isaac\nbenchmark:\n  task_name: fold_cloth\n", "isaac", 3),
)


def _runtime_repo(tmp_path: Path) -> Path:
    root = tmp_path / "genie_sim"
    cfg = root / "source/geniesim_benchmark/src/geniesim_benchmark/config"
    cfg.mkdir(parents=True)
    for slug, yaml_text, _rt, _seed in _RUNTIME_TASK_CASES:
        (cfg / f"g2crsbwuji_dexmanip_{slug}.yaml").write_text(yaml_text, encoding="utf-8")
    return root


def _backend_manifest(out_dir: Path, runtime: str, task_name: str, *, seed: int, plan_seed: int) -> None:
    bench = out_dir / "native_bench"
    bench.mkdir(parents=True, exist_ok=True)
    (bench / "checkpoint_manifest.json").write_text(
        json.dumps(
            {
                "identity": {
                    "runtime": runtime,
                    "parameters": {"task_name": task_name},
                    "config": {
                        "benchmark": {"num_instances": 1, "seed": seed, "task_name": task_name},
                        "libuipc": {"task": task_name},
                    },
                },
                "task_config": {"specific_task_name": task_name, "sub_task_name": ""},
                "plan": [{"episode_idx": 0, "instance_id": plan_seed}],
            }
        ),
        encoding="utf-8",
    )


def test_sira_37x_non_isaac_runtime_detection_cli_reply_and_identity(tmp_path: Path) -> None:
    """sira-37x: detect libuipc/mujoco/newton from task YAML, omit Isaac-only CLI flags and reply keys,
    and confirm backend episode identity from checkpoint manifests for all four runtimes."""
    repo = _runtime_repo(tmp_path)
    non_isaac = {"libuipc", "mujoco", "newton"}

    for slug, _yaml, expected_rt, expected_seed in _RUNTIME_TASK_CASES:
        task_id = f"g2crsbwuji_dexmanip_{slug}"
        detected_rt, meta = _detect_geniesim_task_runtime(task_id, repo)
        assert detected_rt == expected_rt, (task_id, detected_rt)
        assert meta["has_yaml"] is True and meta["task_name"] == slug

        cli = _build_geniesim_benchmark_cli(task_id, runtime=detected_rt, port=8123, seed=4)
        assert f"--infer-host=127.0.0.1:8123" in cli
        if detected_rt == "isaac":
            assert "--benchmark.instance_ids=4" in cli
            assert "--benchmark.pause_physics_during_inference=true" in cli and "--app.headless=true" in cli
        else:
            assert detected_rt in non_isaac
            assert "--benchmark.num_instances=1" in cli and "--benchmark.seed=4" in cli
            assert "--benchmark.instance_ids=" not in cli
            assert "--benchmark.pause_physics_during_inference" not in cli
            assert "--app.headless=true" not in cli

        # Reply packing must not emit waist/head/wheels fields on non-Isaac native runtimes.
        drv = RoboColiseumDriver(
            geniesim_repo=repo, transport=_FakeGenieSimBus(_make_calibrated_obs()), native_runtime=detected_rt
        )
        reply = drv._pack_reply(
            [[0.0] * 7] * 2, [[0.0] * 7] * 2, 1.0, 1.0,
            wheels=[[0.0, 0.0, 0.0]] * 2, waist=[[0.0] * 5] * 2, head=[[0.0, 0.0, 0.1]] * 2,
        )["result"]
        if detected_rt == "isaac":
            assert {"wheels", "waist", "head"}.issubset(reply)
        else:
            assert not ({"wheels", "waist", "head"} & set(reply)), (detected_rt, sorted(reply))

        # Backend identity is read from the runtime manifest, never synthesized from task_id/seed.
        out_dir = tmp_path / f"out_{slug}"
        _backend_manifest(out_dir, detected_rt, slug, seed=expected_seed, plan_seed=3)
        obs = {"robot_type": "g2a_sim", "ee_type": "wuji", "task_name": slug, "episode_idx": 0}
        btid, bseed = _resolve_geniesim_backend_identity(task_id, obs, repo_root=repo, out_dir=out_dir)
        assert btid == task_id and bseed == expected_seed, (detected_rt, btid, bseed)

    # Contradictory runtime manifest or wrong embodiment must fail closed (no synthetic fallback).
    out_dir = tmp_path / "out_mismatch"
    _backend_manifest(out_dir, "newton", "cloth_hanger", seed=7, plan_seed=3)
    obs = {"robot_type": "g2a_sim", "ee_type": "wuji", "task_name": "cloth_hanger", "episode_idx": 0}
    assert _resolve_geniesim_backend_identity(
        "g2crsbwuji_dexmanip_cloth_hanger", obs, repo_root=repo, out_dir=out_dir
    ) == (None, None)
    wrong_emb = {"robot_type": "g2a_sim", "ee_type": "zhiyuan_gripper_ctek90d", "episode_idx": 0}
    assert _resolve_geniesim_backend_identity(
        "g2crsbwuji_dexmanip_cloth_hanger", wrong_emb, repo_root=repo, out_dir=out_dir
    ) == (None, None)


def test_sira_37x_reset_switches_native_runtime_from_task_yaml(tmp_path: Path) -> None:
    """Runtime detection must be applied at reset (not just at init) so reply packing follows the task YAML."""
    repo = _runtime_repo(tmp_path)
    obs0 = _make_calibrated_obs(robot_type="g2a_sim", ee_type="wuji")
    bus = _FakeGenieSimBus(obs0)
    drv = RoboColiseumDriver(geniesim_repo=repo, transport=bus, allow_mobile_base=None, max_dispatches=4)
    assert drv._native_runtime == "isaac"
    drv.reset("g2crsbwuji_dexmanip_cloth_hanger", seed=0)
    assert drv._native_runtime == "libuipc"
    assert drv._has_mobile_base is False and drv._has_torso is False and drv._has_head is False
    reply = drv._pack_reply(
        [[0.0] * 7], [[0.0] * 7], 1.0, 1.0,
        wheels=[[0.0, 0.0, 0.0]], waist=[[0.0] * 5], head=[[0.0, 0.0, 0.1]],
    )["result"]
    assert not ({"wheels", "waist", "head"} & set(reply))
    assert drv.get_episode_identity() == ("g2crsbwuji_dexmanip_cloth_hanger", 0)


class _KinStub:
    """Minimal kinematics double that records per-segment synchronized trajectory lengths."""

    body = None
    finger_chains = None

    def __init__(self) -> None:
        self.arms = {side: SimpleNamespace(flange_to_center_pos=np.zeros(3)) for side in ("left", "right")}
        self.calls: dict[str, list[int]] = {"left": [], "right": []}

    def solve_flange_trajectory(self, arm: str, seg_ik: list[Any], q_start: Any = None, extra_seeds: Any = None) -> dict[str, Any]:
        self.calls[arm].append(len(seg_ik))
        return {"valid": True, "joint_trajectory": [[0.0] * 7 for _ in seg_ik], "max_pos_err_mm": 0.0}

    def arm_link_positions_base(self, side: str, q: Any, T: Any = None) -> list[list[float]]:
        return [[0.0, 0.0, 0.0], [0.0, 0.0, 0.15], [0.35, 0.20 if side == "left" else -0.20, 0.90]]


def _wuji_driver(*, with_kin: bool = True, max_dispatches: int = 8) -> RoboColiseumDriver:
    obs = _make_calibrated_obs(robot_type="g2a_sim", ee_type="wuji", gripper_states=[0.5] * 20, with_chassis=False)
    return RoboColiseumDriver(
        transport=_FakeGenieSimBus(obs),
        kinematics=_KinStub() if with_kin else None,
        max_dispatches=max_dispatches,
    )


def test_sira_ufy_bimanual_move_arms_synchronizes_waypoint_phase() -> None:
    """Both arms must reach each waypoint pair on the same simulation row (no short-arm padding lazy-drag)."""
    driver = _wuji_driver()
    kin = driver._kin
    assert isinstance(kin, _KinStub)
    driver.reset("g2crsbwuji_dexmanip_fold_cloth", seed=0)

    def _move(tag: str, left: list[list[float]], right: list[list[float]]) -> list[int]:
        receipt = driver.step_actuators(
            ActuatorCommand(kind="move_arms", command_id=tag, payload={"waypoints_by_arm": {"left": left, "right": right}})
        )
        assert receipt.ok is True and receipt.status == "done", (tag, receipt)
        reply = driver._transport.replies[-1]["result"]  # type: ignore[attr-defined]
        n_rows = len(reply["left_arm"]["values"])
        assert n_rows == len(reply["right_arm"]["values"]), tag
        assert kin.calls["left"][-len(left):] == kin.calls["right"][-len(right):], tag
        return kin.calls["left"][-len(left):]

    # Asymmetric segment distances must be equalized to the same per-segment row counts.
    single = _move("sync-one", [[0.40, 0.20, 0.88]], [[0.36, -0.20, 0.88]])
    assert len(single) == 1 and single[0] > 0
    two = _move("sync-two", [[0.42, 0.20, 0.88], [0.44, 0.22, 0.90]], [[0.37, -0.20, 0.88], [0.38, -0.22, 0.90]])
    assert len(two) == 2 and two == kin.calls["right"][-2:]

    # A one-arm move still plans normally (no cross-arm coupling).
    one_arm = driver.step_actuators(
        ActuatorCommand(kind="move_arms", command_id="sync-single-arm", payload={"waypoints_by_arm": {"left": [[0.40, 0.20, 0.88]]}})
    )
    assert one_arm.ok is True


def test_sira_ufy_dexterous_finger_targets_validate_and_dispatch() -> None:
    """Expose embodiment-agnostic per-finger/joint targets on multi-DoF hands, fail closed on 1-DoF/bad input."""
    driver = _wuji_driver()
    driver.reset("g2crsbwuji_dexmanip_fold_cloth", seed=0)
    host = SiraCanonicalMcpHost(driver)
    server = host.build_mcp_server()
    tools = server.list_tools_dicts()
    client = McpClient(transport="local", local_server=server)
    client.rpc("initialize", {})

    spec = next(t for t in tools if t["name"] == "set_gripper")
    assert {"joint_targets", "finger_ratios"}.issubset(set(spec["inputSchema"]["properties"]))
    assert check_mcp_policy_ast(
        'def run_policy(mcp, params):\n'
        '    mcp.set_gripper(arm="right", finger_ratios=[0.2, 0.3, 0.4, 0.5, 0.6])\n'
        '    return {"status": "completed"}\n',
        allowed_tools=[t["name"] for t in tools], entry_fn="run_policy", tools=tools,
    )["compliant"] is True

    def _call(arguments: dict[str, Any]) -> dict[str, Any]:
        _, resp, _ = client.rpc("tools/call", {"name": "set_gripper", "arguments": arguments})
        assert "result" in resp, resp
        return resp["result"]["structuredContent"]

    ratios = {"thumb": 0.2, "index": 0.3, "middle": 0.4, "ring": 0.5, "pinky": 0.6}
    first = _call({"arm": "right", "finger_ratios": ratios})
    assert first["ok"] is True and first["status"] == "done"
    vec_first = list(driver._transport.replies[-1]["result"]["right_effector"][-1])  # type: ignore[attr-defined]
    assert len(vec_first) == 20

    opened = _call({"arm": "right", "finger_ratios": {"thumb": 0.9, "index": 0.9, "middle": 0.9, "ring": 0.9, "pinky": 0.9}})
    assert opened["ok"] is True
    vec_open = list(driver._transport.replies[-1]["result"]["right_effector"][-1])  # type: ignore[attr-defined]
    assert vec_open != vec_first

    joints = _call({"arm": "right", "joint_targets": [0.05] * 20})
    assert joints["ok"] is True

    n_before = len(driver._transport.replies)  # type: ignore[attr-defined]
    bad = _call({"arm": "right", "finger_ratios": [0.1, 0.2, 1.5, 0.4, 0.5]})
    assert bad["ok"] is False and bad["status"] == "limit_refusal" and "outside [0,1]" in str(bad["violated_limit"])
    assert len(driver._transport.replies) == n_before  # rejected before dispatch

    one_dof = RoboColiseumDriver(transport=_FakeGenieSimBus(_make_calibrated_obs()), max_dispatches=4)
    one_dof.reset("g2crsb90d_finemanip_insert_coin_into_money_box", seed=0)
    refused = one_dof.step_actuators(ActuatorCommand(kind="set_gripper", payload={"arm": "right", "finger_ratios": [0.5] * 5}))
    assert refused.ok is False and refused.status == "limit_refusal"
    assert refused.violated_limit == "dexterous_controls_unsupported_on_1dof_gripper"


class _ClockBus(_FakeGenieSimBus):
    """Fake bus that advances an explicit capture clock independently of observation counts/rows."""

    STEP_NS = 33_000_000

    def __init__(self, initial_obs: dict[str, Any], *, start_ns: int = 1_000_000_000) -> None:
        super().__init__(initial_obs)
        self.start_ns = int(start_ns)
        self.now_ns = int(start_ns)
        self._cur_obs["timestamps"] = {"head": self.now_ns, "states": self.now_ns}

    def reset(self, task_id: str, seed: int = 0) -> dict[str, Any]:
        obs = super().reset(task_id, seed)
        obs = {**obs, "timestamps": {"head": self.now_ns, "states": self.now_ns}}
        self._cur_obs = obs
        return obs

    def step(self, reply_payload: dict[str, Any]) -> dict[str, Any] | None:
        obs = super().step(reply_payload)
        self.now_ns += self.STEP_NS
        if obs is not None:
            obs = {**obs, "timestamps": {"head": self.now_ns, "states": self.now_ns}}
            self._cur_obs = obs
        return obs


def test_sira_5de_capture_timestamps_are_wire_clock_not_observation_counts() -> None:
    """Frame/bundle timestamps come from the paired wire capture clock; rows/reads never synthesize sim seconds."""
    obs0 = _make_calibrated_obs(with_chassis=False)
    bus = _ClockBus(obs0)
    driver = RoboColiseumDriver(transport=bus, max_dispatches=6)
    driver.reset("g2crsb90d_finemanip_insert_coin_into_money_box", seed=0)

    first = driver.read_raw_sensors()
    assert first.sensor_timestamp_ns == bus.start_ns
    assert first.frames and first.frames[0].observation_ns == bus.start_ns
    assert first.frames[0].sensor_clock_id == first.sensor_clock_id
    again = driver.read_raw_sensors()
    assert again.sensor_timestamp_ns == bus.start_ns  # reading the same receipt does not advance source time
    assert again.frames[0].observation_ns == first.frames[0].observation_ns

    # Multi-row action: the wire stamp advances by exactly one capture interval, never by row count * 1e9.
    multi = driver.step_actuators(
        ActuatorCommand(kind="move_arms", payload={"waypoints_by_arm": {"right": [[0.36, -0.2, 0.88], [0.37, -0.2, 0.88]]}})
    )
    assert multi.ok is True and multi.physical_steps > 2
    multi_bundle = driver.read_raw_sensors()
    assert multi_bundle.sensor_timestamp_ns == bus.start_ns + bus.STEP_NS
    assert multi_bundle.frames[0].observation_ns == multi_bundle.sensor_timestamp_ns
    assert multi_bundle.sensor_timestamp_ns != multi.physical_steps * 1_000_000_000

    # Single-row action advances the same wire clock by one capture interval.
    hold = driver.step_actuators(ActuatorCommand(kind="hold", payload={"steps": 1}))
    assert hold.ok is True and hold.physical_steps == 1
    hold_bundle = driver.read_raw_sensors()
    assert hold_bundle.sensor_timestamp_ns == bus.start_ns + 2 * bus.STEP_NS

    # A reset starts a new clock-domain epoch from the new receipt, not from the previous count.
    old_clock = hold_bundle.sensor_clock_id
    bus.now_ns = bus.start_ns + 500_000_000
    driver.reset("g2crsb90d_finemanip_insert_coin_into_money_box", seed=1)
    reset_bundle = driver.read_raw_sensors()
    assert reset_bundle.sensor_timestamp_ns == bus.now_ns
    assert reset_bundle.sensor_clock_id != old_clock

    # Missing/mismatched capture pairs remain explicitly unavailable (no fabricated velocity source).
    partial = _make_calibrated_obs(with_chassis=False)
    partial["timestamps"] = {"head": 12, "states": 13}
    partial_driver = RoboColiseumDriver(transport=_FakeGenieSimBus(partial), max_dispatches=2)
    partial_driver.reset("g2crsb90d_finemanip_insert_coin_into_money_box", seed=0)
    partial_bundle = partial_driver.read_raw_sensors()
    assert partial_bundle.sensor_timestamp_ns is None and partial_bundle.sensor_clock_id is None
    assert partial_bundle.frames[0].observation_ns is None
