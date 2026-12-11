"""CPU bus fixtures. No simulated rollout or physical execution is scored here."""

import math
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from benchmarks.drivers import ladder_robotarena_driver as arena
from benchmarks.drivers.ladder_robolab_driver import LadderRoboLabDriver
from sira.canonical_mcp_host import SiraCanonicalMcpHost
from sira.robot_driver import ActuatorCommand, RobotDriver


def pose():
    result = np.diag([1.0, -1.0, -1.0, 1.0])
    result[:3, 3] = [0.25, 0.0, 0.24]
    return result


def camera():
    return {
        "rgb": np.arange(18, dtype=np.uint8).reshape(2, 3, 3),
        "depth_m": np.full((2, 3), 0.17, dtype=np.float32),
        "intrinsics": np.diag([80.0, 80.0, 1.0]),
        "base_from_camera": pose(),
    }


def packed(a):
    return {"data": a.tobytes(), "dtype": str(a.dtype), "shape": list(a.shape)}


class ArenaBus:
    arm_joints = (0.0,) * 6
    reset_openness = 1.0

    def __init__(self, cfg):
        self._scene_data = NS(
            objects=[
                NS(position=(0.2, 0.1, 0.0), fixed=False),
                NS(position=(0.0, 0.0, 0.0), fixed=True),
            ]
        )
        self.closed = False
        self.reconfigure(cfg)

    def reconfigure(self, cfg):
        assert cfg.expose_privileged is False and cfg.publish_depth
        self.cfg = cfg

    def reset(self):
        self.ticks = 0
        self.flange = pose()
        self.grip = self.reset_openness
        return [self.obs()]

    def obs(self):
        cam = camera()
        return NS(
            state=NS(
                eef_pose=self.flange,
                joints=[*self.arm_joints, self.grip * 0.037],
                gripper_state=[0.0],
            ),
            metadata={
                "instruction": "fixture",
                "done": self.ticks == 1,
                "truncated": self.ticks >= 40,
                "oracle": {"achieved": [self.ticks == 1]},
            },
            images={"main": cam["rgb"], "wrist": cam["rgb"]},
            cameras={"main": NS(**cam)},
        )

    def step(self, actions):
        (a,) = actions
        self.flange[:3, :3] = a.arm_action.rotation
        self.flange[:3, 3] = a.arm_action.translation
        self.grip = a.gripper_action
        self.ticks += 1
        return [self.obs()]

    def close(self):
        self.closed = True


class LabBus:
    arm_joints = (0.0,) * 7
    reset_openness = 1.0

    def __init__(self, task):
        self.requests = []
        self.closed = False

    def call(self, request):
        self.requests.append(request)
        cmd = request["cmd"]
        if cmd == "reset":
            self.ticks = 0
            self.flange = pose()
            self.grip = self.reset_openness
            self.cur_task = request["task"]
            self.cur_seed = int(request["seed"])
        elif cmd == "step_action":
            assert request["return_images"] is False
            self.ticks += 1
            self.flange = np.asarray(request["eef_pose"])
            self.grip = request["gripper"]
        else:
            assert cmd == "get_images"
        reply = {
            "ok": True,
            "task_id": getattr(self, "cur_task", "fixture"),
            "seed": getattr(self, "cur_seed", 0),
            "instruction": "fixture",
            "eef_pose": self.flange.tolist(),
            "joints": list(self.arm_joints),
            "gripper_openness": self.grip,
            "step_count": self.ticks,
            "max_steps": 40,
            "harness": {
                "done": self.ticks == 1,
                "any_step_done": self.ticks > 0,
                "truncated": self.ticks >= 40,
                "subgoals_done": int(self.ticks == 1),
                "max_subgoals_done": int(self.ticks > 0),
                "subgoals_total": 1,
            },
        }
        if cmd == "get_images":
            reply["scene_cam"] = reply["wrist_cam"] = {
                k: packed(a) for k, a in camera().items()
            }
        return reply

    def close(self):
        self.closed = True


@pytest.fixture(params=["arena", "lab"])
def driver(request, monkeypatch):
    if request.param == "arena":
        api = (
            {"fixture": NS(scene="fixture", max_episode_steps=40)},
            NS,
            ArenaBus,
            "widowx",
            NS,
            NS,
        )
        monkeypatch.setattr(arena, "_genesis_api", lambda repo: api)
        obj = arena.LadderRobotArenaDriver(data_root="fixture")
    else:
        obj = LadderRoboLabDriver(process_factory=LabBus)
    with obj:
        assert isinstance(obj, RobotDriver)
        assert obj.reset("fixture", 5) == "fixture"
        yield obj


def cmd(kind, cid=None, **payload):
    return ActuatorCommand(kind, payload, cid)


def test_raw_observations_and_seeded_reset(driver):
    spec = driver.get_embodiment_spec()
    data = driver.read_raw_sensors()
    assert data.step_id == 0 and data.remaining_steps == 40
    assert data.gripper_widths_by_arm["arm"] == pytest.approx(spec.max_jaw_width_m)
    assert len(data.joints_by_arm["arm"]) == spec.arm_dof
    assert [f.camera_id for f in data.frames] == list(spec.cameras)
    for frame in data.frames:
        np.testing.assert_array_equal(frame.rgb_u8, camera()["rgb"])
        np.testing.assert_array_equal(frame.depth_m, camera()["depth_m"])
        np.testing.assert_array_equal(frame.world_from_camera_4x4, pose())
    assert "oracle" not in str(data.to_robot_state_dict(spec))
    assert "subgoals" not in str(data.to_robot_state_dict(spec))
    if isinstance(driver, arena.LadderRobotArenaDriver):
        assert driver._env.cfg.object_positions[0] == pytest.approx((0.21, 0.12, 0.0))
        assert driver._env.cfg.object_positions[1] == (0.0, 0.0, 0.0)
    else:
        bus = driver._bus
        assert bus.requests[0]["seed"] == 5
        for task, seed in (("fixture", 3), ("other", 3), ("fixture", 5)):
            driver.reset(task, seed)
            assert driver._bus is bus and not bus.closed
            assert bus.requests[-1] == {
                "cmd": "reset",
                "task": task,
                "seed": seed,
                "return_images": False,
            }
            assert driver.read_raw_sensors().step_id == 0


@pytest.mark.parametrize("failed_request", ["reset", "step_action"])
def test_lab_discards_broken_transport_until_next_explicit_reset(
    monkeypatch, failed_request
):
    with LadderRoboLabDriver(process_factory=LabBus) as driver:
        driver.reset("fixture", 0)
        original = driver._bus
        send = original.call

        def lose_ack(request):
            send(request)
            raise TimeoutError("lost acknowledgement")

        monkeypatch.setattr(original, "call", lose_ack)
        if failed_request == "reset":
            with pytest.raises(TimeoutError):
                driver.reset("other", 1)
        else:
            assert driver.step_actuators(cmd("hold", "uncertain")).status == "unknown"
        assert original.requests[-1]["cmd"] == failed_request
        assert original.closed and driver._bus is None
        assert driver.step_actuators(cmd("hold", "blocked")).status == "unknown"
        driver.reset("other", 1)
        replacement = driver._bus
        assert replacement is not original and driver.read_raw_sensors().step_id == 0
    assert replacement.closed


def test_canonical_motion_and_scoring_boundary(driver):
    server = SiraCanonicalMcpHost(driver).build_mcp_server()

    def call(name, **arguments):
        request = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
        reply = server.handle_rpc(request)
        assert "error" not in reply, reply
        return reply["result"]["structuredContent"]

    assert "verify_task" not in str(server.list_tools_dicts())
    start = driver.read_raw_sensors().eef_poses_by_arm["arm"]["xyz_m"]
    target = [start[0] + 0.033, start[1], start[2], 0.2]
    assert (
        call("preview_motion", arm="arm", waypoints_xyz_m=[target])["physical_steps"]
        == 0
    )
    ack = call("move_arms", waypoints_by_arm={"arm": [target]}, command_id="a")
    assert ack["ok"] and ack["physical_steps"] >= 2
    assert ack["eef_poses_by_arm"]["arm"]["xyz_m"] == pytest.approx(target[:3])
    assert call("query_command_status", command_id="a")["found"]
    grip = call("set_gripper", arm="arm", preset="close", hold_steps=2)
    assert grip["gripper_widths_by_arm"]["arm"] == 0
    assert call("go_home")["ok"]
    assert driver.read_raw_sensors().eef_poses_by_arm["arm"]["xyz_m"] == pytest.approx(
        start
    )
    score = driver.verify_episode()
    assert score["any_step_done"] and not score["passed"]
    assert score["metrics"]["num_subgoals_complete"] == 0


def test_bounds_guard_and_atomic_path_validation(driver):
    spec = driver.get_embodiment_spec()
    invalid = [spec.workspace_bounds_m["x"][1] + 1, 0, 0.1]
    for point in (invalid, [float("nan"), 0, 0.1], [0.25, 0, 0.1, float("inf")]):
        assert (
            driver.step_actuators(cmd("preview_motion", waypoints_xyz_m=[point])).status
            == "limit_refusal"
        )
        result = driver.step_actuators(
            cmd("move_arms", waypoints_by_arm={"arm": [[0.25, 0, 0.1], point]})
        )
        assert result.status == "limit_refusal" and result.physical_steps == 0
    assert not driver.step_actuators(
        cmd(
            "move_arms",
            guard_mode="unknown",
            waypoints_by_arm={"arm": [[0.25, 0, 0.1]]},
        )
    ).ok
    assert not driver.step_actuators(cmd("set_gripper", arm="wrong", preset="open")).ok
    assert not driver.step_actuators(cmd("set_gripper", arm="arm", open_ratio=1.01)).ok
    assert driver.read_raw_sensors().step_id == 0


def test_budget_partial_receipt_and_command_identity(driver):
    ack = driver.step_actuators(cmd("hold", "one", steps=39))
    assert ack.ok and ack.physical_steps == 39
    assert driver.step_actuators(cmd("hold", "one", steps=39)) == ack
    assert not driver.step_actuators(cmd("hold", "one", steps=1)).ok
    partial = driver.step_actuators(cmd("hold", "two", steps=2))
    assert not partial.ok and partial.physical_steps == 1
    assert driver.read_raw_sensors().remaining_steps == 0
    assert driver.read_raw_sensors().extra_proprioception["episode_truncated"] is True


def test_lost_ack_blocks_redispatch_and_reset_recovers(driver, monkeypatch):
    original = driver._send
    calls = []

    def lose_second_ack(pose, grip):
        calls.append(original(pose, grip))
        if len(calls) == 2:
            raise TimeoutError("reply lost")
        return calls[-1]

    monkeypatch.setattr(driver, "_send", lose_second_ack)
    request = cmd("hold", "lost", steps=3)
    lost = driver.step_actuators(request)
    assert lost.status == "unknown" and lost.physical_steps == 1
    assert driver.step_actuators(request) == lost
    assert driver.step_actuators(cmd("hold", "new")).status == "unknown"
    assert len(calls) == 2 and driver.read_raw_sensors().frames == ()
    assert driver.read_raw_sensors().robot_link_capsules_world == ()
    with pytest.raises(RuntimeError):
        driver.verify_episode()
    driver.reset("fixture", 6)
    stale = driver.step_actuators(request)
    assert not stale.ok and stale.telemetry["reason"] == "stale_episode_command"
    assert driver.read_raw_sensors().step_id == 0


def test_lab_rejects_stale_image_reply():
    with LadderRoboLabDriver(process_factory=LabBus) as driver:
        driver.reset("fixture", 0)
        driver._bus.ticks += 1
        with pytest.raises(RuntimeError, match="different simulator state"):
            driver.read_raw_sensors()
        assert driver.step_actuators(cmd("hold")).status == "unknown"


def test_restart_requires_fresh_episode():
    with LadderRoboLabDriver(process_factory=LabBus) as first:
        first.reset("fixture", 0)
        assert first.step_actuators(cmd("hold", "abc")).ok
    with LadderRoboLabDriver(process_factory=LabBus) as second:
        assert second.step_actuators(cmd("hold", "abc")).status == "unknown"
        second.reset("fixture", 0)
        assert second.read_raw_sensors().step_id == 0


@pytest.mark.parametrize("guard", ["gentle_contact", "stop_on_stall"])
def test_stall_reports_measured_shortfall(driver, monkeypatch, guard):
    send = driver._send
    flange = driver._state.flange.copy()
    monkeypatch.setattr(driver, "_send", lambda target, grip: send(flange, grip))
    receipt = driver.step_actuators(
        cmd(
            "move_arms",
            waypoints_by_arm={"arm": [[0.4, 0.0, 0.1]]},
            guard_mode=guard,
        )
    )
    assert (
        receipt.status == "halted_contact"
        and not receipt.ok
        and receipt.physical_steps > 0
    )
    assert receipt.telemetry.get("guard_fallback") == (
        "stop_on_stall" if guard == "gentle_contact" else None
    )


def test_base_jaw_yaw_calibrates_from_each_reset(driver, monkeypatch):
    nominal = pose()
    nominal[:3, :3] = Rotation.from_euler("z", 0.37).as_matrix() @ nominal[:3, :3]
    monkeypatch.setattr(sys.modules[__name__], "pose", lambda: nominal.copy())
    driver.reset("fixture", 2)
    initial = driver.read_raw_sensors().eef_poses_by_arm["arm"]
    assert initial["neutral_jaw_axis_yaw_rad"] == pytest.approx(math.pi / 2 + 0.37)
    xyz = initial["xyz_m"]
    yaw = 0.15
    # Equivalent axis representatives must generate exactly the same flange target.
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("z", yaw + math.pi).as_matrix()
    matrix[:3, 3] = xyz
    rotations = []
    for wp in (
        [*xyz, yaw],
        {"xyz_m": xyz, "yaw_rad": yaw - math.pi},
        matrix.tolist(),
        xyz,
    ):
        receipt = driver.step_actuators(
            cmd(
                "move_arms", guard_mode="gentle_contact", waypoints_by_arm={"arm": [wp]}
            )
        )
        assert receipt.ok and receipt.telemetry["guard_fallback"] == "stop_on_stall"
        measured = driver.read_raw_sensors().eef_poses_by_arm["arm"]
        rot = np.asarray(measured["rot_3x3"])
        jaw_xy = -rot[:2, 1]
        assert abs(jaw_xy @ [math.cos(yaw), math.sin(yaw)]) == pytest.approx(1.0)
        assert (
            Rotation.from_matrix(rot @ nominal[:3, :3].T).magnitude()
            <= math.pi / 2 + 1e-6
        )
        rotations.append(rot)
    for rot in rotations[1:]:
        np.testing.assert_allclose(rot, rotations[0], atol=1e-6)


def test_undefined_projected_jaw_and_malformed_transform_are_refused(
    driver, monkeypatch
):
    vertical = pose()
    vertical[:3, :3] = Rotation.from_euler("x", 90, degrees=True).as_matrix()
    monkeypatch.setattr(sys.modules[__name__], "pose", lambda: vertical.copy())
    driver.reset("fixture", 0)
    xyz = [0.25, 0.0, 0.1]
    assert driver.step_actuators(cmd("preview_motion", waypoints_xyz_m=[xyz])).ok
    assert (
        driver.read_raw_sensors().eef_poses_by_arm["arm"]["neutral_jaw_axis_yaw_rad"]
        is None
    )
    invalid_transform = np.eye(4)
    invalid_transform[3, 3] = 0
    for wp in (
        xyz + [0.0],
        invalid_transform.tolist(),
        {"xyz_m": xyz, "yaw_rad": float("nan")},
    ):
        receipt = driver.step_actuators(
            cmd("move_arms", waypoints_by_arm={"arm": [xyz, wp]})
        )
        assert not receipt.ok and receipt.physical_steps == 0
    assert driver.read_raw_sensors().step_id == 0


def test_binary_gripper_threshold_and_invalid_ratios(driver):
    for ratio, applied in ((0.05, 0), (0.499, 0), (0.5, 1), (0.95, 1)):
        receipt = driver.step_actuators(cmd("set_gripper", arm="arm", open_ratio=ratio))
        assert receipt.ok and receipt.telemetry["quantized_binary_gripper"] is True
        assert receipt.telemetry["applied_open_ratio"] == applied
        width = driver.read_raw_sensors().gripper_widths_by_arm["arm"]
        assert width == pytest.approx(
            applied * driver.get_embodiment_spec().max_jaw_width_m
        )
    for ratio in (-0.01, 1.01, float("nan"), float("inf")):
        receipt = driver.step_actuators(cmd("set_gripper", arm="arm", open_ratio=ratio))
        assert receipt.status == "limit_refusal" and receipt.physical_steps == 0


def test_pad_tcp_and_nominal_table_clearance(driver):
    # Independent geometry references: WidowX distal working point and
    # nominal tilted finger overhang, or the open 2F-85 pad-face interval
    # and furthest link8-to-edge reach over its full 0..45 degree stroke.
    if isinstance(driver, arena.LadderRobotArenaDriver):
        offset = 0.010
        overhang = 0.00648
        floor = 0.007
        retained_clearance = 0.0
    else:
        offset = (0.12927 + 0.16727) / 2
        overhang = 0.181002 - offset
        floor = 0.038
        retained_clearance = 0.005
    assert floor - overhang > retained_clearance
    assert driver.get_embodiment_spec().workspace_bounds_m["z"][0] == floor
    actual = driver.read_raw_sensors().eef_poses_by_arm["arm"]["xyz_m"]
    np.testing.assert_allclose(actual, pose()[:3, 3] + pose()[:3, 2] * offset)

    below = [0.25, 0.0, floor - 0.0001]
    for request in (
        cmd("preview_motion", waypoints_xyz_m=[below]),
        cmd("move_arms", waypoints_by_arm={"arm": [[0.25, 0.0, floor], below]}),
    ):
        refusal = driver.step_actuators(request)
        assert refusal.status == "limit_refusal" and refusal.physical_steps == 0
    assert driver.step_actuators(
        cmd("move_arms", waypoints_by_arm={"arm": [[0.25, 0.0, floor]]})
    ).ok
    # Inspect the fixture bus independently of the driver's TCP readback.
    bus = (
        driver._env if isinstance(driver, arena.LadderRobotArenaDriver) else driver._bus
    )
    assert bus.flange[2, 3] == pytest.approx(floor + offset)
    assert driver.step_actuators(cmd("set_gripper", arm="arm", preset="close")).ok
    assert bus.flange[2, 3] == pytest.approx(floor + offset)


def _signed_clearance(point, starts, ends, radii):
    delta = ends - starts
    t = ((point - starts) * delta).sum(axis=1) / (delta**2).sum(axis=1)
    residual = point - (starts + np.clip(t, 0, 1)[:, None] * delta)
    return (np.linalg.norm(residual, axis=1) - radii).min()


def test_fk_capsules_and_open_pad_gap(driver, monkeypatch):
    # Golden transforms evaluated separately from the source URDF joint trees.
    # The fixture bus supplies the canonical flange just as each upstream bus does.
    widowx = isinstance(driver, arena.LadderRobotArenaDriver)
    if widowx:
        bus = ArenaBus
        joints = [
            -0.02014876,
            0.04723017,
            0.22625704,
            -0.00307271,
            1.365988,
            -0.00168102,
        ]
        xyz = [0.29125566, -0.00634640, 0.13229926]
        quat = [0.99937003, -0.00886438, -0.03434690, 0.00111781]
        proximal_endpoint = [0.06148519, -0.00123902, 0.35802239]  # elbow pivot
        flange_offset = 0.023 + 0.027575  # ee_arm to virtual ee_gripper
        # Separation of inner faces and axial center in the canonical tool frame.
        pad_samples = [
            (0.015 / 0.037, 0.01210, 0.010),
            (0.5, 0.01910, 0.010),
            (1, 0.05610, 0.010),
        ]
    else:
        bus = LabBus
        joints = [0.3, -0.72, 0.2, -2.2, -0.45, 1.54, 0.81]
        xyz = [0.29511150, 0.13632259, 0.65159850]
        quat = [0.94046674, -0.18153114, 0.18909337, 0.21636187]
        proximal_endpoint = [-0.01896087, 0.12196617, 0.67631437]  # link5 side cylinder
        flange_offset = 0.0  # link8 adapter endpoint
        # Independent USD mimic FK at drive joint 45, 22.5 and 0 degrees.
        pad_samples = [
            (0, 0.00182, 0.16183),
            (0.5, 0.04610, 0.15919),
            (1, 0.085, 0.14827),
        ]
    flange = np.eye(4)
    flange[:3, :3] = Rotation.from_quat(quat).as_matrix()
    flange[:3, 3] = xyz
    monkeypatch.setattr(sys.modules[__name__], "pose", lambda: flange.copy())
    monkeypatch.setattr(bus, "arm_joints", joints)
    for opening, gap, pad_z in pad_samples:
        monkeypatch.setattr(bus, "reset_openness", opening)
        driver.reset("fixture", 5)
        data = driver.read_raw_sensors()
        assert data.extra_proprioception == {
            "gripper_openness_ratio": round(opening, 4),
            "episode_truncated": False,
        }
        caps = data.robot_link_capsules_world
        assert caps
        for cap in caps:
            assert set(cap) == {"p0_xyz_m", "p1_xyz_m", "radius_m"}
            for key in ("p0_xyz_m", "p1_xyz_m"):
                assert isinstance(cap[key], list) and len(cap[key]) == 3
                assert np.isfinite(cap[key]).all()
            assert math.isfinite(cap["radius_m"]) and cap["radius_m"] > 0
        starts = np.array([cap["p0_xyz_m"] for cap in caps])
        ends = np.array([cap["p1_xyz_m"] for cap in caps])
        endpoints = np.vstack((starts, ends))
        assert np.linalg.norm(endpoints - proximal_endpoint, axis=1).min() < 1e-7
        # WidowX's flange is in air. Compare the fixed offset from its last
        # rigid palm endpoint, preserving the empty space between fingers.
        predicted = ends + flange_offset * flange[:3, 2]
        assert np.linalg.norm(predicted - xyz, axis=1).min() < 1e-7

        # Project every capsule into measured flange coordinates. Assert that a
        # contact surface reaches each jaw and no part masks the object center.
        local_a = (starts - xyz) @ flange[:3, :3]
        local_b = (ends - xyz) @ flange[:3, :3]
        radii = np.array([cap["radius_m"] for cap in caps])
        geometry = (local_a, local_b, radii)
        assert _signed_clearance([0, 0, pad_z], *geometry) > 0
        for side in (-1, 1):
            x = 0 if widowx else 0.003
            assert _signed_clearance(
                [x, side * gap / 2, pad_z], *geometry
            ) == pytest.approx(0, abs=1e-5)
            # Check the axial end too. In the USD the pad is 38 mm long,
            # and even its distal edge advances during linkage closure.
            distal_z = 0.015575 if widowx else pad_z + 0.019
            y = side * (gap / 2 + (0.004 if widowx else 0.00958))
            assert _signed_clearance([x, y, distal_z], *geometry) == pytest.approx(
                0, abs=1e-5
            )


def test_open_backdrop_far_plane_flag(driver):
    frames = driver.read_raw_sensors().frames
    assert frames
    expected = isinstance(driver, arena.LadderRobotArenaDriver)
    assert all(f.far_plane_is_free_space is expected for f in frames)


@pytest.mark.parametrize(
    "sample,certified,expected",
    [
        (0.2, True, True),
        (0.2, False, False),
        (0.0, True, False),
        (np.nan, True, False),
        (-np.inf, True, False),
        (-0.2, True, False),
    ],
)
def test_lab_only_certifies_renderer_misses_with_valid_foreground(
    monkeypatch, sample, certified, expected
):
    with LadderRoboLabDriver(process_factory=LabBus) as driver:
        driver.reset("fixture", 0)
        call = driver._bus.call
        depth = np.full((2, 3), np.inf, dtype=np.float32)
        depth[0, :2] = [0.2, sample]

        def images(request):
            reply = call(request)
            reply["scene_cam"] = {
                **reply["scene_cam"],
                "depth_m": packed(depth),
                "far_plane_is_free_space": certified,
            }
            reply["wrist_cam"]["depth_m"] = packed(np.full_like(depth, np.inf))
            reply["wrist_cam"]["far_plane_is_free_space"] = True
            return reply

        monkeypatch.setattr(driver._bus, "call", images)
        scene, wrist = driver.read_raw_sensors().frames
        np.testing.assert_array_equal(scene.depth_m, depth)
        assert scene.far_plane_is_free_space is expected
        assert not wrist.far_plane_is_free_space


def test_sira_5n40_cross_episode_deterministic_command_id_and_query_status(driver):
    """Deterministic episode-local command_ids succeed across resets on SingleArmDriver + SiraCanonicalMcpHost, while preserving direct stale_episode_command protection and truthful query_command_status."""
    from sira.canonical_mcp_host import SiraCanonicalMcpHost
    from sira.mcp_protocol import McpClient

    host = SiraCanonicalMcpHost(driver, include_harness_tools=True)
    client = McpClient(transport="local", local_server=host.build_mcp_server())
    client.rpc("initialize", {})

    def _call(name: str, arguments: dict) -> dict:
        _, resp, _ = client.rpc("tools/call", {"name": name, "arguments": arguments})
        res = resp.get("result") or {}
        assert not res.get("isError"), resp
        return dict(res["structuredContent"])

    # Episodes 0, 1, 2 on the same host reusing identical episode-local command_ids
    for ep_seed in (0, 1, 2):
        rst = _call("reset_task", {"task_id": "fixture", "seed": ep_seed})
        assert rst["ok"] is True
        h_rec = _call("go_home", {"command_id": "placement:0:home:1"})
        assert h_rec["ok"] is True and h_rec["status"] == "done", (ep_seed, h_rec)
        assert h_rec["command_id"] == "placement:0:home:1"
        q_rec = _call("query_command_status", {"command_id": "placement:0:home:1"})
        assert q_rec["found"] is True and q_rec["status"] == "done" and q_rec["command_id"] == "placement:0:home:1"
        # Intra-episode idempotent replay returns same receipt without error
        h_rep = _call("go_home", {"command_id": "placement:0:home:1"})
        assert h_rep["ok"] is True and h_rep["status"] == "done"

    # Brand-new host wrapping the SAME driver (Stage 1 -> Stage 2 --stage both handoff) also succeeds cleanly!
    host2 = SiraCanonicalMcpHost(driver, include_harness_tools=True)
    client2 = McpClient(transport="local", local_server=host2.build_mcp_server())
    client2.rpc("initialize", {})
    _, rst2, _ = client2.rpc("tools/call", {"name": "reset_task", "arguments": {"task_id": "fixture", "seed": 3}})
    assert rst2["result"]["structuredContent"]["ok"] is True
    _, h2, _ = client2.rpc("tools/call", {"name": "go_home", "arguments": {"command_id": "placement:0:home:1"}})
    h2_sc = h2["result"]["structuredContent"]
    assert h2_sc["ok"] is True and h2_sc["status"] == "done", h2_sc
    _, q2, _ = client2.rpc("tools/call", {"name": "query_command_status", "arguments": {"command_id": "placement:0:home:1"}})
    q2_sc = q2["result"]["structuredContent"]
    assert q2_sc["found"] is True and q2_sc["status"] == "done"

    # Direct driver query_command_status reports stale_episode_command for prior-episode direct IDs & not_found for unknown IDs
    driver.reset("fixture", 4)
    direct_ok = driver.step_actuators(cmd("hold", "direct-ep4", steps=1))
    assert direct_ok.ok is True
    assert driver.query_command_status("direct-ep4")["status"] == "done"
    assert driver.query_command_status("never-sent")["found"] is False
    driver.reset("fixture", 5)
    stale_q = driver.query_command_status("direct-ep4")
    assert stale_q["found"] is True and stale_q["status"] == "stale_episode_command"
    stale_step = driver.step_actuators(cmd("hold", "direct-ep4", steps=1))
    assert not stale_step.ok and stale_step.telemetry["reason"] == "stale_episode_command"


def test_sira_sklv_robolab_default_process_factory_uses_sim_server_without_legacy_bench(tmp_path, monkeypatch):
    """sira-sklv: default RoboLab process factory constructs RoboLabSimProcess from ladder_robolab_sim_server without legacy bench import, and call() fails fast on dead container."""
    import importlib, json, time
    from benchmarks.drivers import ladder_robolab_driver as rl_mod
    from benchmarks.ladder_robolab_sim_server import RoboLabSimProcess

    assert importlib.util.find_spec("benchmarks.ladder_robolab_bench") is None
    proc = rl_mod._start_process("comp_bin_1")
    try:
        assert isinstance(proc, RoboLabSimProcess)
        assert proc.tasks == ["all"]
        assert isinstance(proc.port, int) and proc.port >= 5577
    finally:
        proc.close()

    # Fail-fast poll check: dead container must abort immediately with exit code + log tail (never hang 300s)
    monkeypatch.setitem(sys.modules, "zmq", NS(POLLIN=1, NOBLOCK=1))
    monkeypatch.setitem(sys.modules, "msgpack", NS(packb=lambda o, **_kw: json.dumps(o).encode(), unpackb=lambda b, **_kw: json.loads(b.decode())))
    log_p = tmp_path / "sim_oom.log"
    log_p.write_text("[ROBOLAB_SIM] loading scene\n/isaac-sim/python.sh: line 86: 58 Killed\n", encoding="utf-8")

    class _DeadSock:
        def send(self, _data): pass
        def poll(self, _ms, _ev=None): return 0
        def close(self): pass
        def setsockopt(self, *_a): pass

    class _DeadProc:
        returncode = 137
        def poll(self): return 137
        def wait(self, timeout=None): return 137

    dead = RoboLabSimProcess(tasks=["all"], port=5999, robolab_cache_dir=tmp_path)
    dead._sock, dead._proc, dead._log_path = _DeadSock(), _DeadProc(), log_p
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match=r"(?s)exited rc=137.*Killed"):
        dead.call({"cmd": "reset", "task": "comp_bin_1", "seed": 0}, timeout_s=30.0)
    assert (time.monotonic() - t0) < 2.0


def test_robolab_zmq_inproc_timeout_late_reply_recovery_without_replay(tmp_path, monkeypatch):
    """ZMQ REQ/REP (real inproc when pyzmq installed, strict-EFSM threaded fallback otherwise): timeout_s=0.05 fails promptly (<0.25s), late reply drains cleanly without EFSM or stale reply leak, and timed-out actuation is never auto-replayed."""
    import json, queue, threading, time
    from benchmarks.ladder_robolab_sim_server import RoboLabSimProcess

    counts = {"ping": 0, "step_action": 0}
    stop_evt = threading.Event()
    proc = RoboLabSimProcess(tasks=["all"], port=5998, robolab_cache_dir=tmp_path)

    try:
        import msgpack, zmq
        has_zmq = True
    except ImportError:
        has_zmq = False

    if has_zmq:
        ctx = zmq.Context()
        endpoint = f"inproc://robolab-late-reply-{id(ctx)}"
        rep = ctx.socket(zmq.REP)
        rep.bind(endpoint)

        def _server() -> None:
            while not stop_evt.is_set():
                if not rep.poll(20, zmq.POLLIN):
                    continue
                msg = msgpack.unpackb(rep.recv(), raw=False)
                cmd = msg.get("cmd")
                if cmd == "shutdown":
                    rep.send(msgpack.packb({"ok": True}, use_bin_type=True))
                    return
                if cmd == "ping":
                    counts["ping"] += 1
                    seq = counts["ping"]
                    if seq == 1:
                        time.sleep(0.12)
                    rep.send(msgpack.packb({"ok": True, "cmd": "ping", "seq": seq}, use_bin_type=True))
                elif cmd == "step_action":
                    counts["step_action"] += 1
                    time.sleep(0.12)
                    rep.send(msgpack.packb({"ok": True, "cmd": "step_action", "seq": counts["step_action"]}, use_bin_type=True))

        srv_thr = threading.Thread(target=_server, daemon=True)
        srv_thr.start()
        req = ctx.socket(zmq.REQ)
        req.setsockopt(zmq.LINGER, 0)
        req.connect(endpoint)
        proc._sock = req
        teardown = lambda: (proc.close(), stop_evt.set(), srv_thr.join(timeout=2.0), rep.close(linger=0), ctx.term())
    else:
        req_q: queue.Queue[bytes] = queue.Queue()
        rep_q: queue.Queue[bytes] = queue.Queue()
        monkeypatch.setitem(sys.modules, "zmq", NS(POLLIN=1, NOBLOCK=1, RCVTIMEO=1))
        monkeypatch.setitem(sys.modules, "msgpack", NS(packb=lambda o, **_kw: json.dumps(o).encode(), unpackb=lambda b, **_kw: json.loads(b.decode())))

        class _StrictReqSock:
            def __init__(self) -> None:
                self._awaiting_reply = False
            def setsockopt(self, *_a) -> None:
                pass
            def send(self, data: bytes) -> None:
                if self._awaiting_reply:
                    raise RuntimeError("Operation cannot be accomplished in current state (EFSM)")
                self._awaiting_reply = True
                req_q.put(data)
            def poll(self, timeout_ms: int, _ev: int = 1) -> int:
                deadline = time.monotonic() + max(0.0, timeout_ms / 1000.0)
                while True:
                    if not rep_q.empty():
                        return 1
                    if time.monotonic() >= deadline:
                        return 0
                    time.sleep(min(0.005, max(0.0, deadline - time.monotonic())))
            def recv(self, _flags: int = 0) -> bytes:
                if not self._awaiting_reply:
                    raise RuntimeError("Operation cannot be accomplished in current state (EFSM)")
                data = rep_q.get(timeout=2.0)
                self._awaiting_reply = False
                return data
            def close(self) -> None:
                pass

        def _server_fallback() -> None:
            while not stop_evt.is_set():
                try:
                    raw = req_q.get(timeout=0.02)
                except queue.Empty:
                    continue
                msg = json.loads(raw.decode())
                cmd = msg.get("cmd")
                if cmd == "shutdown":
                    rep_q.put(json.dumps({"ok": True}).encode())
                    return
                if cmd == "ping":
                    counts["ping"] += 1
                    seq = counts["ping"]
                    if seq == 1:
                        time.sleep(0.12)
                    rep_q.put(json.dumps({"ok": True, "cmd": "ping", "seq": seq}).encode())
                elif cmd == "step_action":
                    counts["step_action"] += 1
                    time.sleep(0.12)
                    rep_q.put(json.dumps({"ok": True, "cmd": "step_action", "seq": counts["step_action"]}).encode())

        srv_thr = threading.Thread(target=_server_fallback, daemon=True)
        srv_thr.start()
        proc._sock = _StrictReqSock()
        teardown = lambda: (proc.close(), stop_evt.set(), srv_thr.join(timeout=2.0))

    try:
        # 1. Ping #1 times out cleanly near timeout_s=0.05 (NOT 1.0s!)
        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            proc.call({"cmd": "ping"}, timeout_s=0.05)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.25, f"timeout_s=0.05 took {elapsed:.3f}s"

        # 2. Wait for late valid reply #1 to arrive, then next read-only ping recovers without EFSM & returns fresh seq=2
        time.sleep(0.15)
        r2 = proc.call({"cmd": "ping"}, timeout_s=1.0)
        assert r2 == {"ok": True, "cmd": "ping", "seq": 2}

        # 3. Timed-out actuation followed by late reply + read-only ping drains stale reply and NEVER auto-replays actuation
        t1 = time.monotonic()
        with pytest.raises(TimeoutError):
            proc.call({"cmd": "step_action", "gripper": 0.0}, timeout_s=0.05)
        assert (time.monotonic() - t1) < 0.25
        time.sleep(0.15)
        r3 = proc.call({"cmd": "ping"}, timeout_s=1.0)
        assert r3 == {"ok": True, "cmd": "ping", "seq": 3}
        assert counts["step_action"] == 1
    finally:
        teardown()


def test_sira_n7no_ladder_drivers_publish_synchronized_camera_poses(driver):
    """sira-n7no: SingleArmDriver (RobotArena & RoboLab) publishes synchronized capture-bound camera_poses in get_robot_state."""
    from dataclasses import replace as dc_replace
    from sira.canonical_mcp_host import SiraCanonicalMcpHost

    spec = driver.get_embodiment_spec()
    host = SiraCanonicalMcpHost(driver, include_harness_tools=False)
    state = host._handle_get_robot_state({})
    poses = {row["camera_id"]: row for row in state["camera_poses"]}
    assert set(poses) == set(spec.cameras)
    bundle = host._latest_sensors
    for cam_id, row in poses.items():
        assert row["frame_id"] == spec.frame_id
        assert row["observation_ns"] == bundle.sensor_timestamp_ns
        assert row["sensor_clock_id"] == bundle.sensor_clock_id
        assert len(row["frame_from_camera_4x4"]) == 4
        if cam_id == "wrist_cam":
            assert row["parent_effector_id"] == "arm"
        else:
            assert row["parent_effector_id"] is None
    # Negative controls: unsynchronized timestamp or empty camera_poses fail closed
    assert dc_replace(bundle, camera_poses=()).to_robot_state_dict(spec)["camera_poses"] == []
    assert dc_replace(bundle, sensor_timestamp_ns=bundle.sensor_timestamp_ns + 1).to_robot_state_dict(spec)["camera_poses"] == []
