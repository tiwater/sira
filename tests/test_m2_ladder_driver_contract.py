"""M2 Plane-1 Driver Contract Tests (runs cleanly in pure .venv without ManiSkill GPU)."""
from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest

from benchmarks.drivers.ladder_simpler_driver import (
    NEUTRAL_JAW_AXIS_YAW_RAD,
    WORKSPACE_BOUNDS_M,
    LadderSimplerDriver,
    _check_bounds,
    _extract_waypoint,
    _jaw_yaw_to_wrist_delta,
)
from sira.robot_driver import RobotDriver


def test_ladder_simpler_driver_static_plane1_boundaries() -> None:
    path = Path("benchmarks/drivers/ladder_simpler_driver.py")
    src = path.read_text(encoding="utf-8")
    loc = len(src.splitlines())
    assert loc <= 800, f"Plane-1 driver must stay <= 800 LOC, got {loc}"

    tree = ast.parse(src)
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert "McpServer" not in names
    assert "McpToolSpec" not in names
    assert not any(n.endswith("_SYSTEM_PROMPT") or n == "SYSTEM_INSTRUCTIONS" for n in names)

    # Confirm required 5 RobotDriver protocol methods exist on the class
    cls_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "LadderSimplerDriver")
    methods = {n.name for n in cls_node.body if isinstance(n, ast.FunctionDef)}
    required = {"get_embodiment_spec", "reset", "read_raw_sensors", "step_actuators", "verify_episode"}
    assert required.issubset(methods)
    assert issubclass(LadderSimplerDriver, RobotDriver) or all(hasattr(LadderSimplerDriver, m) for m in required)


def test_ladder_driver_waypoint_parser_and_bounds_interlock() -> None:
    xyz, yaw = _extract_waypoint([0.30, 0.05, 0.12], default_yaw=0.2)
    assert xyz == [0.30, 0.05, 0.12] and yaw == pytest.approx(0.2)

    xyz2, yaw2 = _extract_waypoint([0.30, 0.05, 0.12, -0.75], default_yaw=0.0)
    assert xyz2 == [0.30, 0.05, 0.12] and yaw2 == pytest.approx(-0.75)

    xyz3, yaw3 = _extract_waypoint({"xyz_m": [0.25, -0.1, 0.08], "yaw_rad": 0.5}, default_yaw=0.0)
    assert xyz3 == [0.25, -0.1, 0.08] and yaw3 == pytest.approx(0.5)

    assert _check_bounds([0.30, 0.0, 0.10]) is None
    assert _check_bounds([WORKSPACE_BOUNDS_M["x"][1] + 0.05, 0.0, 0.10]) is not None
    assert _check_bounds([0.30, WORKSPACE_BOUNDS_M["y"][0] - 0.05, 0.10]) is not None
    assert _check_bounds([0.30, 0.0, -0.01]) is not None
    assert _check_bounds([float("nan"), 0.0, 0.10]) == "non_finite_waypoint"


def test_widowx_jaw_yaw_to_wrist_delta_calibration() -> None:
    """WidowX jaws open along +Y (+pi/2) at wrist_delta=0; symmetric parallel jaw folds mod pi."""
    assert NEUTRAL_JAW_AXIS_YAW_RAD == pytest.approx(math.pi / 2.0)
    # Jaw opening along +Y or -Y requires 0 wrist rotation from neutral
    assert _jaw_yaw_to_wrist_delta(math.pi / 2.0) == pytest.approx(0.0, abs=1e-6)
    assert _jaw_yaw_to_wrist_delta(-math.pi / 2.0) == pytest.approx(0.0, abs=1e-6)
    # Live Round 3 carrot affordance (jaw_yaw_rad=4.6982 ~= 3*pi/2 - 0.014) -> ~-0.014 rad delta
    assert _jaw_yaw_to_wrist_delta(4.6982) == pytest.approx(4.6982 - 1.5 * math.pi, abs=1e-5)
    # Jaw opening along +X (0 rad) or -X (pi rad) requires +-pi/2 wrist rotation
    assert abs(_jaw_yaw_to_wrist_delta(0.0)) == pytest.approx(math.pi / 2.0, abs=1e-6)
    assert abs(_jaw_yaw_to_wrist_delta(math.pi)) == pytest.approx(math.pi / 2.0, abs=1e-6)
    # Always folded within symmetric parallel-jaw bounds [-pi/2, pi/2]
    for deg in range(-360, 361, 15):
        delta = _jaw_yaw_to_wrist_delta(math.radians(deg))
        assert -math.pi / 2.0 - 1e-6 <= delta <= math.pi / 2.0 + 1e-6


def test_sira_k5z_preview_motion_prepends_live_eef_start_segment_on_multi_waypoint_paths() -> None:
    """`sira-k5z`: `preview_motion` must include `live_eef -> waypoints[0]` even when `len(waypoints_xyz_m) >= 2`
    or before `get_robot_state()` has been called, preventing 0-length in-place rotations from bypassing swept clearance.
    """
    from typing import Any
    from sira.canonical_mcp_host import SiraCanonicalMcpHost
    from sira.robot_driver import ActuatorCommand, ActuatorReceipt, EmbodimentSpec, RawSensorBundle

    class _StubArmDriver:
        def __init__(self) -> None:
            self._eef = [0.2921, -0.0061, 0.1253]

        def get_embodiment_spec(self) -> EmbodimentSpec:
            return EmbodimentSpec(embodiment_id="widowx_stub", max_jaw_width_m=0.075, jaw_symmetry_period_rad=math.pi)

        def reset(self, task_id: str, seed: int = 0) -> str:
            return "Place plate"

        def read_raw_sensors(self) -> RawSensorBundle:
            return RawSensorBundle(
                instruction="Place plate",
                step_id=0,
                remaining_steps=80,
                eef_poses_by_arm={"arm": {"xyz_m": list(self._eef), "yaw_rad": math.pi / 2}},
                gripper_widths_by_arm={"arm": 0.075},
                frames=("synthetic_frame",),
            )

        def step_actuators(self, cmd: ActuatorCommand) -> ActuatorReceipt:
            return ActuatorReceipt(ok=True, status="done", physical_steps=0)

        def verify_episode(self) -> dict[str, Any]:
            return {"passed": False}

    class _RecordingEsBridge:
        def __init__(self) -> None:
            self.has_ingested = False
            self.checked_paths: list[list[Any]] = []

        def ingest_bundle(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            self.has_ingested = True
            return {"status": "ok"}

        def check_swept_clearance(self, waypoints: list[Any], **_kwargs: Any) -> dict[str, Any]:
            self.checked_paths.append(list(waypoints))
            # Obstacle sits at [0.33, 0.06, 0.11] between start_eef [0.2921, -0.0061, 0.1253] and hover [0.3849, 0.1405, 0.102]
            first = waypoints[0]
            p0 = [first[0][3], first[1][3], first[2][3]] if isinstance(first[0], list) else list(first[:3])
            includes_transit = math.dist(p0, [0.2921, -0.0061, 0.1253]) < 1e-4
            return {
                "decision": "blocked" if includes_transit else "clear",
                "raw_decision": "blocked" if includes_transit else "clear",
                "measured_collision_detected": includes_transit,
                "reason": "obstacle_on_initial_transit" if includes_transit else "zero_length_rotation_only",
            }

    bridge = _RecordingEsBridge()
    host = SiraCanonicalMcpHost(_StubArmDriver(), es_bridge=bridge)
    srv = host.build_mcp_server()

    # 1. Exact LADDER v3 iter_3 step 15 repro BEFORE get_robot_state(): 2 waypoints at same XYZ (0.0 m rotation) 17.5 cm away
    resp = srv.handle_rpc({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {
            "name": "preview_motion",
            "arguments": {
                "arm": "arm",
                "waypoints_xyz_m": [
                    [0.3849, 0.1405, 0.1020, 1.5632],
                    [0.3849, 0.1405, 0.1020, -1.5784],
                ],
            },
        },
    })
    out = resp["result"]["structuredContent"]
    assert out["swept_clearance"]["decision"] == "blocked"
    assert len(bridge.checked_paths[-1]) == 3
    first_wp = bridge.checked_paths[-1][0]
    first_xyz = [first_wp[0][3], first_wp[1][3], first_wp[2][3]] if isinstance(first_wp[0], list) else first_wp[:3]
    assert first_xyz == pytest.approx([0.2921, -0.0061, 0.1253])

    # 2. 4x4 SE(3) multi-waypoint matrix path also prepends live EEF translation
    mat_a = [[1.0, 0.0, 0.0, 0.3849], [0.0, 1.0, 0.0, 0.1405], [0.0, 0.0, 1.0, 0.1020], [0.0, 0.0, 0.0, 1.0]]
    mat_b = [[0.0, -1.0, 0.0, 0.3849], [1.0, 0.0, 0.0, 0.1405], [0.0, 0.0, 1.0, 0.0500], [0.0, 0.0, 0.0, 1.0]]
    resp2 = srv.handle_rpc({
        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "preview_motion", "arguments": {"arm": "arm", "waypoints_xyz_m": [mat_a, mat_b]}},
    })
    assert resp2["result"]["structuredContent"]["swept_clearance"]["decision"] == "blocked"
    assert len(bridge.checked_paths[-1]) == 3

    # 3. Control: when waypoints[0] already starts at live EEF, do NOT duplicate start waypoint
    resp3 = srv.handle_rpc({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {
            "name": "preview_motion",
            "arguments": {"arm": "arm", "waypoints_xyz_m": [[0.2921, -0.0061, 0.1253], [0.3849, 0.1405, 0.1020]]},
        },
    })
    assert resp3["result"]["structuredContent"]["swept_clearance"]["decision"] == "blocked"
    assert len(bridge.checked_paths[-1]) == 2

    for delta_y in (0.0, 0.0001, 0.0009, 0.0011):
        target = [0.2921, -0.0061 - delta_y, 0.1253]
        srv.handle_rpc({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                        "params": {"name": "preview_motion", "arguments": {"arm": "arm", "waypoints_xyz_m": [target]}}})
        assert bridge.checked_paths[-1] == ([[0.2921, -0.0061, 0.1253]] if delta_y else []) + [target]

    for delta_yaw in (0.0, 0.0005, 0.002, 0.01):
        target = [0.2921, -0.0061, 0.1253, math.pi / 2 + delta_yaw]
        srv.handle_rpc({"jsonrpc": "2.0", "id": 5, "method": "tools/call",
                        "params": {"name": "preview_motion", "arguments": {"arm": "arm", "waypoints_xyz_m": [target]}}})
        assert len(bridge.checked_paths[-1]) == (2 if delta_yaw else 1)
        assert bridge.checked_paths[-1][0][0][0] == pytest.approx(math.cos(math.pi / 2))

    # 4. SE(3) live initial orientation counterexamples (`sira-k5z` arch repro):
    #    Live XYZ=[0.2, 0.0, 0.1], measured yaw=0.0.
    class _OrientArmDriver(_StubArmDriver):
        def __init__(self, pose_dict: dict[str, Any]) -> None:
            super().__init__()
            self._pose_dict = pose_dict

        def read_raw_sensors(self) -> RawSensorBundle:
            return RawSensorBundle(
                instruction="Rotate & reach",
                step_id=0,
                remaining_steps=80,
                eef_poses_by_arm={"arm": dict(self._pose_dict)},
                gripper_widths_by_arm={"arm": 0.075},
                frames=("synthetic_frame",),
            )

    class _ClearRecordingBridge(_RecordingEsBridge):
        def check_swept_clearance(self, waypoints: list[Any], **_kwargs: Any) -> dict[str, Any]:
            self.checked_paths.append(list(waypoints))
            return {"decision": "clear", "raw_decision": "clear", "measured_collision_detected": False, "reason": "ok"}

    b_yaw = _ClearRecordingBridge()
    srv_yaw = SiraCanonicalMcpHost(_OrientArmDriver({"xyz_m": [0.2, 0.0, 0.1], "yaw_rad": 0.0}), es_bridge=b_yaw).build_mcp_server()

    # 4a. Same-XYZ in-place rotation [[0.2, 0.0, 0.1, pi/2]] MUST prepend live starting rotation (yaw=0 -> yaw=pi/2)
    r_rot = srv_yaw.handle_rpc({
        "jsonrpc": "2.0", "id": 4, "method": "tools/call",
        "params": {"name": "preview_motion", "arguments": {"arm": "arm", "waypoints_xyz_m": [[0.2, 0.0, 0.1, math.pi / 2]]}},
    })["result"]["structuredContent"]
    assert r_rot["swept_clearance"]["decision"] == "clear"
    assert len(b_yaw.checked_paths[-1]) == 2
    p_start, p_end = b_yaw.checked_paths[-1]
    assert [p_start[0][3], p_start[1][3], p_start[2][3]] == pytest.approx([0.2, 0.0, 0.1])
    assert math.atan2(p_start[1][0], p_start[0][0]) == pytest.approx(0.0, abs=1e-6)
    assert math.atan2(p_end[1][0], p_end[0][0]) == pytest.approx(math.pi / 2, abs=1e-6)

    # 4b. Simultaneous translation + rotation [[0.35, 0.0, 0.1, pi/2]] MUST start at measured yaw=0.0 (NOT target pi/2!)
    r_tr = srv_yaw.handle_rpc({
        "jsonrpc": "2.0", "id": 5, "method": "tools/call",
        "params": {"name": "preview_motion", "arguments": {"arm": "arm", "waypoints_xyz_m": [[0.35, 0.0, 0.1, math.pi / 2]]}},
    })["result"]["structuredContent"]
    assert r_tr["swept_clearance"]["decision"] == "clear"
    assert len(b_yaw.checked_paths[-1]) == 2
    p_tr0, p_tr1 = b_yaw.checked_paths[-1]
    assert [p_tr0[0][3], p_tr0[1][3], p_tr0[2][3]] == pytest.approx([0.2, 0.0, 0.1])
    assert math.atan2(p_tr0[1][0], p_tr0[0][0]) == pytest.approx(0.0, abs=1e-6)
    assert [p_tr1[0][3], p_tr1[1][3], p_tr1[2][3]] == pytest.approx([0.35, 0.0, 0.1])
    assert math.atan2(p_tr1[1][0], p_tr1[0][0]) == pytest.approx(math.pi / 2, abs=1e-6)

    # 4c. Genuinely equal initial SE(3) pose [[0.2, 0.0, 0.1, 0.0]] does NOT duplicate start pose
    srv_yaw.handle_rpc({
        "jsonrpc": "2.0", "id": 6, "method": "tools/call",
        "params": {"name": "preview_motion", "arguments": {"arm": "arm", "waypoints_xyz_m": [[0.2, 0.0, 0.1, 0.0]]}},
    })
    assert len(b_yaw.checked_paths[-1]) == 1
    srv_yaw.handle_rpc({
        "jsonrpc": "2.0", "id": 7, "method": "tools/call",
        "params": {"name": "preview_motion", "arguments": {"arm": "arm", "waypoints_xyz_m": [[0.2, 0.0, 0.1, 0.0], [0.35, 0.0, 0.1, math.pi / 2]]}},
    })
    assert len(b_yaw.checked_paths[-1]) == 2

    # 4d. Full 6-DoF SO(3) measured vs unmeasured pose components report explicit uncertainty
    b_so3 = _ClearRecordingBridge()
    srv_so3 = SiraCanonicalMcpHost(
        _OrientArmDriver({"xyz_m": [0.2, 0.0, 0.1], "rot_3x3": [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]}),
        es_bridge=b_so3,
    ).build_mcp_server()
    target_4x4 = [[0.0, -1.0, 0.0, 0.30], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.12], [0.0, 0.0, 0.0, 1.0]]
    r_so3 = srv_so3.handle_rpc({
        "jsonrpc": "2.0", "id": 8, "method": "tools/call",
        "params": {"name": "preview_motion", "arguments": {"arm": "arm", "waypoints_xyz_m": [target_4x4]}},
    })["result"]["structuredContent"]
    assert r_so3["swept_clearance"]["decision"] == "clear"
    assert "initial_pose_uncertainty" not in r_so3["swept_clearance"]
    assert [r[:3] for r in b_so3.checked_paths[-1][0][:3]] == [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]

    # 6-DoF 4x4 request on yaw-only sensor reports unmeasured roll/pitch and downgrades false clear -> unknown
    r_partial = srv_yaw.handle_rpc({
        "jsonrpc": "2.0", "id": 9, "method": "tools/call",
        "params": {"name": "preview_motion", "arguments": {"arm": "arm", "waypoints_xyz_m": [target_4x4]}},
    })["result"]["structuredContent"]
    assert r_partial["swept_clearance"]["decision"] == "unknown"
    assert r_partial["swept_clearance"]["unknown_cause"] == "unmeasured_initial_orientation"
    assert r_partial["telemetry"]["initial_pose_uncertainty"]["unmeasured_components"] == ["roll_rad", "pitch_rad"]

    # XYZ-only sensor (zero orientation measured) on planar-yaw request reports unmeasured yaw_rad -> unknown
    b_no_ori = _ClearRecordingBridge()
    srv_no_ori = SiraCanonicalMcpHost(_OrientArmDriver({"xyz_m": [0.2, 0.0, 0.1]}), es_bridge=b_no_ori).build_mcp_server()
    r_no_ori = srv_no_ori.handle_rpc({
        "jsonrpc": "2.0", "id": 10, "method": "tools/call",
        "params": {"name": "preview_motion", "arguments": {"arm": "arm", "waypoints_xyz_m": [[0.2, 0.0, 0.1, math.pi / 2]]}},
    })["result"]["structuredContent"]
    assert r_no_ori["swept_clearance"]["decision"] == "unknown"
    assert r_no_ori["swept_clearance"]["unknown_cause"] == "unmeasured_initial_orientation"
    assert r_no_ori["telemetry"]["initial_pose_uncertainty"]["unmeasured_components"] == ["yaw_rad"]


def test_sira_ykm_parallel_jaw_symmetry_contract_and_measured_flange_yaw_roundtrip() -> None:
    """`sira-ykm`: Parallel-jaw mod-pi symmetry is explicitly declared in `EmbodimentSpec` & receipts,
    `LadderSimplerDriver` reads physical flange yaw from `eef_pose` (not `_target_yaw`), and `SingleArmDriver`
    distinguishes symmetric (pi) vs asymmetric (2*pi) effectors.
    """
    from types import SimpleNamespace
    import numpy as np
    from scipy.spatial.transform import Rotation

    from benchmarks.drivers._ladder_arm import ArmSample, SingleArmDriver
    from benchmarks.drivers.ladder_simpler_driver import _resolve_parallel_jaw_yaw
    from sira.canonical_mcp_host import SiraCanonicalMcpHost
    from sira.robo_std import ROBO_SANDBOX_NAMESPACE
    from sira.robot_driver import ActuatorCommand, EmbodimentSpec

    # 1. Exact LADDER v3 iter_3 step 18 angle round-trip: es_query_affordances jaw_yaw_rad=4.7048 -> wrap -1.578385 -> resolved +1.563208
    es_jaw_yaw = 4.7048
    cmd_yaw = ROBO_SANDBOX_NAMESPACE.se3.wrap_angle(es_jaw_yaw)
    assert cmd_yaw == pytest.approx(-1.578385, abs=1e-5)
    resolved = _resolve_parallel_jaw_yaw(cmd_yaw)
    assert resolved == pytest.approx(1.563208, abs=1e-4)
    assert abs(ROBO_SANDBOX_NAMESPACE.se3.jaw_angle_diff(resolved, cmd_yaw, symmetry_period_rad=math.pi)) < 1e-5
    assert abs(ROBO_SANDBOX_NAMESPACE.se3.jaw_angle_diff(resolved, es_jaw_yaw, symmetry_period_rad=math.pi)) < 1e-5
    # Asymmetric effector (None / 2*pi) preserves full pi difference!
    assert abs(ROBO_SANDBOX_NAMESPACE.se3.jaw_angle_diff(resolved, cmd_yaw, symmetry_period_rad=None)) == pytest.approx(math.pi, abs=1e-4)

    # 2. LadderSimplerDriver._measured_jaw_yaw reads physical simulator eef_pose[:3, :3], NOT self._target_yaw echo
    sim_stub = object.__new__(LadderSimplerDriver)
    sim_stub._spec = SimpleNamespace(control_hz=5.0)
    sim_stub._np = np
    sim_stub._base_rot = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    sim_stub._target_yaw = 1.5632  # Commanded target yaw
    lagged_delta = -0.32  # Physical flange lagged at pi/2 - 0.32 = 1.2508 rad
    flange = np.eye(4, dtype=np.float64)
    flange[:3, :3] = Rotation.from_euler("z", lagged_delta).as_matrix() @ sim_stub._base_rot
    flange[:3, 3] = [0.30, 0.10, 0.12]
    sim_stub._obs = SimpleNamespace(state=SimpleNamespace(eef_pose=flange, gripper_state=np.array([1.0])), metadata={"truncated": False})
    sim_stub._instruction = "Place plate"
    sim_stub._episode_steps = 4
    sim_stub._max_episode_steps = 80
    sim_stub._observation_dict = lambda *_a: {"depth": {}, "images": {}}
    bundle = sim_stub.read_raw_sensors()
    assert bundle.sensor_timestamp_ns == sim_stub._episode_steps * 200_000_000
    assert bundle.sensor_clock_id == "sim_clock"
    assert bundle.eef_poses_by_arm["arm"]["yaw_rad"] == pytest.approx(NEUTRAL_JAW_AXIS_YAW_RAD + lagged_delta, abs=1e-3)
    assert bundle.eef_poses_by_arm["arm"]["yaw_rad"] != pytest.approx(sim_stub._target_yaw, abs=0.1)
    assert bundle.eef_poses_by_arm["arm"]["jaw_symmetry_period_rad"] == pytest.approx(math.pi, abs=1e-4)

    # 3. SingleArmDriver + SiraCanonicalMcpHost round-trip for symmetric (pi) vs asymmetric (None -> 2*pi) effectors
    class _MemSingleArm(SingleArmDriver):
        def __init__(self, sym_period: float | None) -> None:
            super().__init__(
                EmbodimentSpec(
                    embodiment_id="test_jaw",
                    workspace_bounds_m={"x": [0.0, 0.6], "y": [-0.4, 0.4], "z": [0.0, 0.5]},
                    jaw_symmetry_period_rad=sym_period,
                ),
                offset_m=0.0,
                max_step_m=0.20,
                jaw_axis_in_flange=(0.0, 1.0, 0.0),
            )
            self._cur_flange = np.eye(4)
            self._cur_flange[:3, 3] = [0.25, 0.0, 0.20]
            self._cur_step = 0

        def _reset_bus(self, task_id: str, seed: int) -> ArmSample:
            self._cur_flange = np.eye(4)
            self._cur_flange[:3, 3] = [0.25, 0.0, 0.20]
            self._cur_step = 0
            self._backend_episode = (task_id, seed)
            return ArmSample(self._cur_flange.copy(), 1.0, None, "test", 0, 50, False)

        def _send(self, flange: Any, grip: float) -> ArmSample:
            self._cur_flange = flange.copy()
            self._cur_step += 1
            return ArmSample(self._cur_flange.copy(), grip, None, "test", self._cur_step, 50, False)

        def _frames(self, _state: ArmSample) -> tuple[Any, ...]:
            return ()

        def _verification(self) -> dict[str, Any]:
            return {"passed": True}

    sym_drv = _MemSingleArm(math.pi)
    sym_drv.reset("t", 0)
    sym_srv = SiraCanonicalMcpHost(sym_drv).build_mcp_server()
    st_sym = sym_srv.handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "get_robot_state", "arguments": {}}})["result"]["structuredContent"]
    assert st_sym["embodiment"]["jaw_symmetry_period_rad"] == pytest.approx(math.pi, abs=1e-5)
    pm_sym = sym_drv.step_actuators(ActuatorCommand(kind="preview_motion", payload={"waypoints_xyz_m": [[0.30, 0.05, 0.15, cmd_yaw]]}))
    mv_sym = sym_drv.step_actuators(ActuatorCommand(kind="move_arms", payload={"waypoints_by_arm": {"arm": [[0.30, 0.05, 0.15, cmd_yaw]]}}))
    meas_sym = sym_drv.read_raw_sensors().eef_poses_by_arm["arm"]["yaw_rad"]
    assert pm_sym.telemetry["resolved_yaw_rad"] == pytest.approx(resolved, abs=1e-4)
    assert mv_sym.telemetry["resolved_yaw_rad"] == pytest.approx(resolved, abs=1e-4)
    assert meas_sym == pytest.approx(resolved, abs=1e-4)

    # A local approach-axis half-turn preserves both top-down and tilted approach.
    for tilt in (180, 155):
        driver = _MemSingleArm(math.pi)
        driver.reset("t", 0)
        pose = np.eye(4)
        pose[:3, 3] = [0.25, 0.0, 0.20]
        pose[:3, :3] = Rotation.from_euler("x", tilt, degrees=True).as_matrix()
        rigid = driver._canonical_axes_to_flange_rot(pose[:3, :3])
        twin = rigid @ np.diag([-1., -1., 1.])
        driver._state.flange[:3, :3] = twin
        for flags, expected in (({}, twin), ({"exact_orientation": True}, rigid), ({"allow_jaw_symmetry": False}, rigid)):
            waypoint = {"pose_4x4": pose.tolist(), **flags}
            for kind in ("preview_motion", "move_arms"):
                driver._state.flange[:3, :3] = twin
                payload = {"waypoints_xyz_m": [waypoint]} if kind == "preview_motion" else {"waypoints_by_arm": {"arm": [waypoint]}}
                payload["allow_jaw_symmetry"] = True
                receipt = driver.step_actuators(ActuatorCommand(kind=kind, payload=payload))
                np.testing.assert_allclose(receipt.telemetry["resolved_rot_3x3"], expected, atol=1e-6)
            np.testing.assert_allclose(driver._cur_flange[:3, :3], expected, atol=1e-6)

    asym_drv = _MemSingleArm(None)
    asym_drv.reset("t", 0)
    mv_asym = asym_drv.step_actuators(ActuatorCommand(kind="move_arms", payload={"waypoints_by_arm": {"arm": [[0.30, 0.05, 0.15, cmd_yaw]]}}))
    meas_asym = asym_drv.read_raw_sensors().eef_poses_by_arm["arm"]["yaw_rad"]
    assert mv_asym.telemetry["jaw_symmetry_period_rad"] is None
    assert mv_asym.telemetry["resolved_yaw_rad"] == pytest.approx(cmd_yaw, abs=1e-4)
    assert meas_asym == pytest.approx(cmd_yaw, abs=1e-4)


def test_sira_1oe_6dof_se3_waypoint_contract_robo_std_helpers_and_4dof_tilt_refusal() -> None:
    """`sira-1oe`: First-class 6-DoF SE(3) waypoint contract in `SiraCanonicalMcpHost`, pure-math 6-DoF
    helpers in `robo_std`, 6-DoF orientation acceptance in `SingleArmDriver`, and explicit `limit_refusal`
    for non-planar tilt in 4-DoF `LadderSimplerDriver`.
    """
    import numpy as np

    from benchmarks.drivers._ladder_arm import ArmSample, SingleArmDriver
    from benchmarks.drivers.ladder_simpler_driver import _check_waypoint_tilt, _extract_waypoint
    from sira.canonical_mcp_host import SiraCanonicalMcpHost, _normalize_es_waypoints
    from sira.robo_std import ROBO_SANDBOX_NAMESPACE, ROBO_STD_API_SUMMARY
    from sira.robot_driver import ActuatorCommand, EmbodimentSpec

    # 1. Pure-math 6-DoF helpers in `robo.se3` & `robo.waypoints` + dynamic `ROBO_STD_API_SUMMARY`
    for fn_name in ("rotate_axis_angle", "pose_4x4_from_axes", "compose_pose_4x4", "approach_along_axis", "tilt_pose_arc"):
        assert fn_name in ROBO_STD_API_SUMMARY
    r_y90 = ROBO_SANDBOX_NAMESPACE.se3.rotate_axis_angle([0.0, 1.0, 0.0], math.pi / 2)
    assert r_y90[0][2] == pytest.approx(1.0, abs=1e-6) and r_y90[2][0] == pytest.approx(-1.0, abs=1e-6)

    app_poses = ROBO_SANDBOX_NAMESPACE.waypoints.approach_along_axis(
        [0.32, 0.04, 0.18], [0.7071068, 0.0, -0.7071068], standoff_m=0.10, jaw_open_axis_xyz=[0.0, 1.0, 0.0]
    )
    assert len(app_poses) == 2
    pre_p, goal_p = app_poses
    assert [goal_p[0][3], goal_p[1][3], goal_p[2][3]] == pytest.approx([0.32, 0.04, 0.18], abs=1e-5)
    assert math.dist([pre_p[0][3], pre_p[1][3], pre_p[2][3]], [0.32, 0.04, 0.18]) == pytest.approx(0.10, abs=1e-4)

    arc_poses = ROBO_SANDBOX_NAMESPACE.waypoints.tilt_pose_arc([0.32, 0.04, 0.18], goal_p, [0.0, 1.0, 0.0], math.pi / 3, steps=3)
    assert len(arc_poses) == 3
    # Pivot stays invariant when start_pose origin equals pivot_xyz
    assert [arc_poses[-1][0][3], arc_poses[-1][1][3], arc_poses[-1][2][3]] == pytest.approx([0.32, 0.04, 0.18], abs=1e-5)

    # 2. _normalize_es_waypoints preserves full 6-DoF orientation & rot_3x3 as 4x4 SE(3)
    norm_6d = _normalize_es_waypoints([
        {"xyz_m": [0.30, 0.0, 0.20], "orientation": {"approach_axis_xyz": [0.6, 0.0, -0.8], "jaw_open_axis_xyz": [0.0, 1.0, 0.0]}},
        {"xyz_m": [0.30, 0.0, 0.20], "rot_3x3": r_y90},
    ])
    assert len(norm_6d) == 2 and all(len(m) == 4 and len(m[0]) == 4 for m in norm_6d)
    assert norm_6d[0][0][2] == pytest.approx(0.6, abs=1e-5) and norm_6d[0][2][2] == pytest.approx(-0.8, abs=1e-5)

    # 3. Canonical MCP schemas advertise 6-DoF SE(3) formats on preview_motion and move_arms
    class _SixDofBusArm(SingleArmDriver):
        def __init__(self) -> None:
            super().__init__(
                EmbodimentSpec(embodiment_id="sixdof_arm", workspace_bounds_m={"x": [0.0, 0.6], "y": [-0.4, 0.4], "z": [0.0, 0.5]}),
                offset_m=0.0, max_step_m=0.10, jaw_axis_in_flange=(0.0, 1.0, 0.0),
            )
            self._fl = np.diag([1.0, -1.0, -1.0, 1.0])
            self._fl[:3, 3] = [0.25, 0.0, 0.20]
            self._st_step = 0

        def _reset_bus(self, task_id: str, seed: int) -> ArmSample:
            self._fl = np.diag([1.0, -1.0, -1.0, 1.0])
            self._fl[:3, 3] = [0.25, 0.0, 0.20]
            self._st_step = 0
            self._backend_episode = (task_id, seed)
            return ArmSample(self._fl.copy(), 1.0, None, "tilt", 0, 60, False)

        def _send(self, flange: Any, grip: float) -> ArmSample:
            self._fl = flange.copy()
            self._st_step += 1
            return ArmSample(self._fl.copy(), grip, None, "tilt", self._st_step, 60, False)

        def _frames(self, _state: ArmSample) -> tuple[Any, ...]:
            return ()

        def _verification(self) -> dict[str, Any]:
            return {"passed": True}

    drv6 = _SixDofBusArm()
    drv6.reset("tilt", 0)
    srv6 = SiraCanonicalMcpHost(drv6).build_mcp_server()
    tmap = {t["name"]: t for t in srv6.list_tools_dicts()}
    assert "4x4 SE(3)" in tmap["preview_motion"]["inputSchema"]["properties"]["waypoints_xyz_m"]["description"]
    assert "4x4 SE(3)" in tmap["move_arms"]["inputSchema"]["properties"]["waypoints_by_arm"]["description"]

    mv6 = drv6.step_actuators(ActuatorCommand(kind="move_arms", payload={"waypoints_by_arm": {"arm": [goal_p]}}))
    assert mv6.ok is True and mv6.status == "done"
    meas_rot = np.asarray(drv6.read_raw_sensors().eef_poses_by_arm["arm"]["rot_3x3"])
    # Flange +Z approach axis matches requested tilted approach_axis_xyz = [0.7071, 0, -0.7071]!
    assert meas_rot[:, 2].tolist() == pytest.approx([0.7071068, 0.0, -0.7071068], abs=1e-3)

    # 4. 4-DoF planar LadderSimplerDriver explicitly returns `non_planar_tilt_unsupported` on tilted 6-DoF waypoints
    assert _check_waypoint_tilt(goal_p) == "non_planar_tilt_unsupported"
    assert _check_waypoint_tilt({"xyz_m": [0.3, 0.0, 0.15], "orientation": {"approach_axis_xyz": [0.5, 0.0, -0.866]}}) == "non_planar_tilt_unsupported"
    planar_wp = {"xyz_m": [0.3, 0.0, 0.15], "orientation": {"approach_axis_xyz": [0.0, 0.0, -1.0], "jaw_open_axis_xyz": [0.0, 1.0, 0.0]}}
    assert _check_waypoint_tilt(planar_wp) is None
    _, yaw_planar = _extract_waypoint(planar_wp, 0.0)
    assert yaw_planar == pytest.approx(math.pi / 2, abs=1e-4)


def test_sira_cyg_compliant_pd_sag_instantaneous_ramp_stall_and_multitick_gripper_closure() -> None:
    """`sira-cyg`: Verify `EmbodimentSpec` compliance tolerances allow unobstructed PD gravity sag without
    false `target_not_reached`/`encoder_stall`, slow cubic ramp ease-in does NOT trigger false stall, genuine
    mid-stroke obstacle contact raises `halted_contact`, and multi-tick physical gripper closure settles to
    target or arrests on object contact.
    """
    import numpy as np

    from benchmarks.drivers._ladder_arm import ArmSample, SingleArmDriver
    from sira.robot_driver import ActuatorCommand, EmbodimentSpec

    class _PhysicsSimArm(SingleArmDriver):
        def __init__(self, *, sag_z_m: float = 0.0, wall_x_m: float | None = None, object_openness_floor: float = 0.0) -> None:
            super().__init__(
                EmbodimentSpec(
                    embodiment_id="compliant_pd_arm",
                    workspace_bounds_m={"x": [0.0, 0.6], "y": [-0.4, 0.4], "z": [0.0, 0.5]},
                    control_hz=5.0,
                    steady_state_pos_tol_m=0.012,
                    steady_state_ang_tol_rad=0.08,
                    arm_settle_ticks=10,
                    gripper_settle_ticks=14,
                ),
                offset_m=0.0,
                max_step_m=0.015,  # Forces multi-tick slow cubic ease-in (20+ ticks on 20 cm stroke)
                jaw_axis_in_flange=(0.0, 1.0, 0.0),
                binary_gripper=False,
            )
            self._sag_z = sag_z_m
            self._wall_x = wall_x_m
            self._obj_floor = object_openness_floor
            self._fl = np.diag([1.0, -1.0, -1.0, 1.0])
            self._fl[:3, 3] = [0.18, 0.0, 0.22]
            self._open = 1.0
            self._step = 0

        def _reset_bus(self, task_id: str, seed: int) -> ArmSample:
            self._fl = np.diag([1.0, -1.0, -1.0, 1.0])
            self._fl[:3, 3] = [0.18, 0.0, 0.22]
            self._open = 1.0
            self._step = 0
            self._backend_episode = (task_id, seed)
            return ArmSample(self._fl.copy(), self._open, None, "pd", 0, 120, False)

        def _send(self, flange: Any, grip: float) -> ArmSample:
            self._step += 1
            actual = flange.copy()
            # Simulate 8.5 mm steady-state gravity sag in -Z
            actual[2, 3] -= self._sag_z
            if self._wall_x is not None and actual[0, 3] > self._wall_x:
                actual[0, 3] = self._wall_x
            self._fl = actual
            # Multi-tick physical jaw dynamics (max 0.18 ratio change per tick, stopped by grasped object floor)
            delta_g = max(-0.18, min(0.18, float(grip) - self._open))
            self._open = max(self._obj_floor, min(1.0, self._open + delta_g))
            return ArmSample(self._fl.copy(), self._open, None, "pd", self._step, 120, False)

        def _frames(self, _state: ArmSample) -> tuple[Any, ...]:
            return ()

        def _verification(self) -> dict[str, Any]:
            return {"passed": True}

    # 1. Compliant 8.5 mm PD gravity sag + slow 20-tick cubic ramp with stop_on_stall guard -> `done` (zero false stall!)
    arm_sag = _PhysicsSimArm(sag_z_m=0.0085)
    arm_sag.reset("pd", 0)
    rec_move = arm_sag.step_actuators(
        ActuatorCommand(kind="move_arms", payload={"guard_mode": "stop_on_stall", "waypoints_by_arm": {"arm": [[0.38, 0.0, 0.22]]}})
    )
    assert rec_move.ok is True and rec_move.status == "done" and rec_move.physical_steps >= 15
    rec_home = arm_sag.step_actuators(ActuatorCommand(kind="go_home", payload={"guard_mode": "stop_on_stall"}))
    assert rec_home.ok is True and rec_home.status == "done"

    # 2. Genuine obstacle wall at x=0.25 blocking transit to x=0.38 -> `halted_contact`
    arm_wall = _PhysicsSimArm(sag_z_m=0.004, wall_x_m=0.25)
    arm_wall.reset("pd", 0)
    rec_wall = arm_wall.step_actuators(
        ActuatorCommand(kind="move_arms", payload={"guard_mode": "stop_on_stall", "waypoints_by_arm": {"arm": [[0.38, 0.0, 0.22]]}})
    )
    assert rec_wall.ok is False and rec_wall.status == "halted_contact"

    # 3. Multi-tick empty gripper closure reaches < 0.03 (`target_reached`) instead of stopping at 1 tick (0.82 open!)
    rec_empty_close = arm_sag.step_actuators(ActuatorCommand(kind="set_gripper", payload={"open_ratio": 0.0}))
    assert rec_empty_close.ok is True and rec_empty_close.physical_steps >= 5
    assert rec_empty_close.telemetry["gripper_completion"] == "target_reached"
    assert rec_empty_close.telemetry["measured_openness_ratio"] <= 0.03

    # 4. Multi-tick gripper closure onto a 31 mm object (`object_openness_floor=0.42`) arrests cleanly (`contact_arrested`)
    arm_grasp = _PhysicsSimArm(object_openness_floor=0.42)
    arm_grasp.reset("pd", 0)
    rec_grasp = arm_grasp.step_actuators(ActuatorCommand(kind="set_gripper", payload={"open_ratio": 0.0}))
    assert rec_grasp.ok is True and rec_grasp.physical_steps >= 5
    assert rec_grasp.telemetry["gripper_completion"] == "contact_arrested"
    assert rec_grasp.telemetry["measured_openness_ratio"] == pytest.approx(0.42, abs=1e-3)


def test_sira_2hl_reset_flange_tilt_roundtrip_and_side_tilt_refusal() -> None:
    """`sira-2hl`: `LadderSimplerDriver` accepts round-tripped `get_robot_state().eef_poses_by_arm["arm"]["rot_3x3"]`
    (including realistic 3.26 deg WidowX reset flange tilt and pure world-Z yaw rotations) without unwanted 90-deg
    wrist flips, while refusing genuinely out-of-plane tilted orientations with `non_planar_tilt_unsupported`.
    """
    from types import SimpleNamespace
    import numpy as np
    import scipy.spatial.transform as st

    from sira.robot_driver import ActuatorCommand, EmbodimentSpec

    # Exact live WidowX 250S reset flange matrix from workspaces/ladder-simpler-sixprim-v5 (3.26 deg natural tilt)
    live_base_rot = np.array(
        [
            [0.99821, -0.01874, -0.05680],
            [-0.01897, -0.99981, -0.00346],
            [-0.05672, 0.00453, -0.99838],
        ],
        dtype=np.float64,
    )
    u, _, vt = np.linalg.svd(live_base_rot)
    live_base_rot = u @ vt

    drv = object.__new__(LadderSimplerDriver)
    drv._np = np
    drv._st = st
    drv._spec = EmbodimentSpec(
        embodiment_id="widowx_250s",
        workspace_bounds_m={k: list(v) for k, v in WORKSPACE_BOUNDS_M.items()},
        max_jaw_width_m=0.075,
        jaw_symmetry_period_rad=math.pi,
        steady_state_pos_tol_m=0.008,
        steady_state_ang_tol_rad=0.08,
    )
    drv._base_rot = live_base_rot.copy()
    drv._target_tip = np.array([0.2921, -0.0061, 0.1253], dtype=np.float64)
    drv._wrist_delta_rad = 0.0
    drv._target_yaw = NEUTRAL_JAW_AXIS_YAW_RAD
    drv._gripper_cmd = 1.0
    drv._episode_steps = 0
    drv._max_episode_steps = 100
    drv._instruction = "put the carrot on the plate."
    drv._observation_dict = lambda *_a: {"depth": {}, "images": {}}

    cur_eef = np.eye(4, dtype=np.float64)
    cur_eef[:3, :3] = live_base_rot.copy()
    cur_eef[:3, 3] = [0.2921, -0.0061, 0.1353]
    drv._obs = SimpleNamespace(state=SimpleNamespace(eef_pose=cur_eef, gripper_state=np.array([1.0])), metadata={"truncated": False})

    class _StubEnv:
        def step(self, actions):
            act = actions[0].arm_action
            nxt = np.eye(4, dtype=np.float64)
            nxt[:3, :3] = np.asarray(act.rotation, dtype=np.float64)
            nxt[:3, 3] = np.asarray(act.translation, dtype=np.float64)
            return [SimpleNamespace(state=SimpleNamespace(eef_pose=nxt, gripper_state=np.array([actions[0].gripper_action])), metadata={"truncated": False})]

    drv._env = _StubEnv()
    drv._ManipulatorAction = lambda arm_action, gripper_action: SimpleNamespace(arm_action=arm_action, gripper_action=gripper_action)
    drv._EndEffectorPoseAction = lambda translation, rotation: SimpleNamespace(translation=translation, rotation=rotation)

    # 1. Round-trip get_robot_state().eef_poses_by_arm["arm"]["rot_3x3"] through preview_motion and move_arms
    st0 = drv.read_raw_sensors().to_robot_state_dict(drv.get_embodiment_spec())
    arm0 = st0["eef_poses_by_arm"]["arm"]
    assert math.atan2(arm0["rot_3x3"][1][0], arm0["rot_3x3"][0][0]) == pytest.approx(arm0["yaw_rad"], abs=1e-3)

    reobs_wp = {"xyz_m": [0.2921, -0.0061, 0.1553], "rot_3x3": arm0["rot_3x3"]}
    pm_ok = drv.step_actuators(ActuatorCommand(kind="preview_motion", payload={"waypoints_xyz_m": [reobs_wp]}))
    assert pm_ok.ok is True and pm_ok.status == "done" and pm_ok.violated_limit is None

    mv_ok = drv.step_actuators(ActuatorCommand(kind="move_arms", command_id="obs_1", payload={"waypoints_by_arm": {"arm": [reobs_wp]}, "max_speed_scale": 0.5}))
    assert mv_ok.ok is True and mv_ok.status == "done" and mv_ok.physical_steps >= 1

    st1 = drv.read_raw_sensors().to_robot_state_dict(drv.get_embodiment_spec())
    arm1 = st1["eef_poses_by_arm"]["arm"]
    assert math.dist(arm1["xyz_m"], [0.2921, -0.0061, 0.1553]) <= arm0.get("pos_tol", 0.008)
    r0_arr, r1_arr = np.asarray(arm0["rot_3x3"]), np.asarray(arm1["rot_3x3"])
    ang_diff = float(st.Rotation.from_matrix(r1_arr @ r0_arr.T).magnitude())
    assert ang_diff <= 0.005, f"Expected pure translation without wrist spin, got ang_diff={ang_diff:.4f} rad"

    # 2. Pure world-Z yaw rotation of live `rot_3x3` AND nominal vertical `[0, 0, -1]` canonical frame are accepted
    yaw_rot = (st.Rotation.from_euler("z", 0.35).as_matrix() @ r0_arr).tolist()
    pm_yaw = drv.step_actuators(ActuatorCommand(kind="preview_motion", payload={"waypoints_xyz_m": [{"xyz_m": [0.29, 0.02, 0.15], "rot_3x3": yaw_rot}]}))
    assert pm_yaw.ok is True and pm_yaw.violated_limit is None

    top_down_rot = [[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]
    pm_top = drv.step_actuators(ActuatorCommand(kind="preview_motion", payload={"waypoints_xyz_m": [{"xyz_m": [0.29, 0.02, 0.15], "rot_3x3": top_down_rot}]}))
    assert pm_top.ok is True and pm_top.violated_limit is None

    # 3. Genuinely side-tilted (15 deg and 45 deg) orientations are still refused with `non_planar_tilt_unsupported`
    for tilt_deg in (15.0, 45.0):
        side_rot = (st.Rotation.from_euler("y", math.radians(tilt_deg)).as_matrix() @ top_down_rot).tolist()
        pm_bad = drv.step_actuators(ActuatorCommand(kind="preview_motion", payload={"waypoints_xyz_m": [{"xyz_m": [0.29, 0.0, 0.15], "rot_3x3": side_rot}]}))
        mv_bad = drv.step_actuators(ActuatorCommand(kind="move_arms", command_id=f"bad_{int(tilt_deg)}", payload={"waypoints_by_arm": {"arm": [{"xyz_m": [0.29, 0.0, 0.15], "rot_3x3": side_rot}]}}))
        assert pm_bad.ok is False and pm_bad.status == "limit_refusal" and pm_bad.violated_limit == "non_planar_tilt_unsupported"
        assert mv_bad.ok is False and mv_bad.status == "limit_refusal" and mv_bad.violated_limit == "non_planar_tilt_unsupported"




