"""M1 Verification: WorkspaceRegistry, 5-method RobotDriver, SiraCanonicalMcpHost, and full Two-Phase CaP."""
from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
import time
from typing import Any

import pytest

from sira.agent_engine import SiraAgentEngine
from sira.canonical_mcp_host import (
    ALLOWED_EVIDENCESCENE_TOOLS,
    ALLOWED_ROBOT_PRIMITIVE_TOOLS,
    SiraCanonicalMcpHost,
)
from sira.mcp_protocol import McpClient, compute_mcp_tools_sha256, format_mcp_tools_for_prompt
from sira.robot_driver import (
    ActuatorCommand,
    ActuatorReceipt,
    EmbodimentSpec,
    RawSensorBundle,
    RobotDriver,
)
from sira.sandbox import check_mcp_policy_ast
from sira.universal_prompt import UNIVERSAL_CAP_SYSTEM_PROMPT
from sira.workspace_registry import WORKSPACE_SUBZONES, WorkspaceRegistry, validate_workspace_id


class _FixtureArmDriver:
    """Tiny pure-Python Plane-1 RobotDriver fixture simulating kinematic pick-and-place (zero macros)."""

    def __init__(self, *, has_mobile_base: bool = False, has_torso: bool = False, arms: tuple[str, ...] = ("arm",)) -> None:
        self._spec = EmbodimentSpec(
            embodiment_id="fixture_arm_6dof",
            frame_id="base_link",
            arms=arms,
            arm_dof=6,
            has_mobile_base=has_mobile_base,
            has_torso=has_torso,
            has_head=False,
            cameras=("overhead",),
            workspace_bounds_m={"x": [0.0, 0.8], "y": [-0.4, 0.4], "z": [0.0, 0.6]},
            preferred_reach_range_m=(0.15, 0.55),
            max_jaw_width_m=0.08,
            evidence_source="fixture",
        )
        self.instruction = ""
        self.seed = 0
        self.step_id = 0
        self.max_steps = 80
        self.eef_xyz = [0.20, 0.00, 0.25]
        self.gripper_open = 1.0
        self.obj_xyz = [0.35, 0.05, 0.02]
        self.goal_xyz = [0.50, -0.05, 0.02]
        self.holding = False
        self.frames: tuple[Any, ...] = ()
        self.reset("fixture_transport", seed=0)

    def get_embodiment_spec(self) -> EmbodimentSpec:
        return self._spec

    def get_episode_identity(self) -> tuple[str, int] | None:
        return getattr(self, "_loaded_episode", None)

    def reset(self, task_id: str, seed: int = 0) -> str:
        self._loaded_episode = None
        self.seed = int(seed)
        self.step_id = 0
        self.eef_xyz = [0.20, 0.00, 0.25]
        self.gripper_open = 1.0
        self.holding = False
        shift = 0.02 * (self.seed % 3)
        self.obj_xyz = [round(0.32 + shift, 4), round(0.06 - 0.5 * shift, 4), 0.02]
        self.goal_xyz = [round(0.52 - 0.5 * shift, 4), round(-0.08 + shift, 4), 0.02]
        if type(task_id) is str and task_id.strip() and type(seed) is int:
            self._loaded_episode = (task_id.strip(), seed)
        self.instruction = f"Relocate the block from ({self.obj_xyz[0]}, {self.obj_xyz[1]}) to ({self.goal_xyz[0]}, {self.goal_xyz[1]}) for {task_id}."
        return self.instruction

    def read_raw_sensors(self) -> RawSensorBundle:
        return RawSensorBundle(
            instruction=self.instruction,
            step_id=self.step_id,
            remaining_steps=max(0, self.max_steps - self.step_id),
            joints_by_arm={a: [0.0] * self._spec.arm_dof for a in self._spec.arms},
            eef_poses_by_arm={a: {"xyz_m": list(self.eef_xyz), "rpy_rad": [0.0, 0.0, 0.0]} for a in self._spec.arms},
            gripper_widths_by_arm={a: round(self.gripper_open * self._spec.max_jaw_width_m, 4) for a in self._spec.arms},
            base_pose_xyyaw=(0.0, 0.0, 0.0) if self._spec.has_mobile_base else None,
            torso_z_m=0.45 if self._spec.has_torso else None,
            frames=self.frames,
            extra_proprioception={
                "observed_object_xyz_m": list(self.obj_xyz),
                "observed_goal_xyz_m": list(self.goal_xyz),
            },
        )

    def _in_bounds(self, xyz: list[float]) -> bool:
        b = self._spec.workspace_bounds_m
        return (
            b["x"][0] <= xyz[0] <= b["x"][1]
            and b["y"][0] <= xyz[1] <= b["y"][1]
            and b["z"][0] <= xyz[2] <= b["z"][1]
        )

    def step_actuators(self, cmd: ActuatorCommand) -> ActuatorReceipt:
        if cmd.kind == "preview_motion":
            wps = cmd.payload.get("waypoints_xyz_m") or []
            for wp in wps:
                if not self._in_bounds([float(wp[0]), float(wp[1]), float(wp[2])]):
                    return ActuatorReceipt(ok=False, status="limit_refusal", violated_limit="workspace_bounds")
            return ActuatorReceipt(ok=True, status="done", physical_steps=0)

        if cmd.kind == "move_arms":
            by_arm = cmd.payload.get("waypoints_by_arm") or {}
            first_arm = self._spec.arms[0]
            wps = by_arm.get(first_arm) or []
            steps = 0
            for wp in wps:
                pt = [float(wp[0]), float(wp[1]), float(wp[2])]
                if not self._in_bounds(pt):
                    return ActuatorReceipt(
                        ok=False,
                        status="limit_refusal",
                        command_id=cmd.command_id,
                        physical_steps=steps,
                        violated_limit="workspace_bounds",
                    )
                self.eef_xyz = pt
                if self.holding:
                    self.obj_xyz = list(pt)
                steps += 1
                self.step_id += 1
            return ActuatorReceipt(ok=True, status="done", command_id=cmd.command_id, physical_steps=steps)

        if cmd.kind == "set_gripper":
            preset = cmd.payload.get("preset")
            ratio = cmd.payload.get("open_ratio")
            if preset == "close" or (ratio is not None and float(ratio) < 0.3):
                self.gripper_open = 0.0
                dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(self.eef_xyz, self.obj_xyz)))
                if dist <= 0.03:
                    self.holding = True
            else:
                self.gripper_open = 1.0
                if self.holding:
                    self.holding = False
                    self.obj_xyz = [self.eef_xyz[0], self.eef_xyz[1], 0.02]
            self.step_id += 1
            return ActuatorReceipt(ok=True, status="done", command_id=cmd.command_id, physical_steps=1)

        if cmd.kind in ("go_home", "hold", "move_base", "set_body"):
            if cmd.kind == "go_home":
                self.eef_xyz = [0.20, 0.00, 0.25]
            self.step_id += 1
            return ActuatorReceipt(ok=True, status="done", command_id=cmd.command_id, physical_steps=1)

        return ActuatorReceipt(ok=False, status="error", command_id=cmd.command_id)

    def verify_episode(self) -> dict[str, Any]:
        err_xy = math.hypot(self.obj_xyz[0] - self.goal_xyz[0], self.obj_xyz[1] - self.goal_xyz[1])
        passed = (not self.holding) and err_xy <= 0.025 and self.obj_xyz[2] <= 0.03
        return {
            "passed": passed,
            "error_xy_m": round(err_xy, 4),
            "holding": self.holding,
            "summary": "Object placed on goal and released." if passed else f"Placement error {err_xy:.3f}m (holding={self.holding}).",
        }


def test_workspace_registry_isolation_and_grouping(tmp_path: Path) -> None:
    reg = WorkspaceRegistry(tmp_path / "workspaces")
    spec1, dir1 = reg.create(
        "ladder-simpler-v01",
        name="LADDER SimplerEnv-Long",
        project_group="LADDER",
        sub_board="simplerenv_long",
        embodiment_id="widowx_6dof",
    )
    spec2, dir2 = reg.create(
        "robocoliseum-finemanip-v01",
        name="RoboColiseum FineManip",
        project_group="RoboColiseum",
        sub_board="finemanip",
        embodiment_id="dual_arm_mobile",
    )
    assert spec1.workspace_id == "ladder-simpler-v01"
    assert dir1 != dir2
    for sub in WORKSPACE_SUBZONES:
        assert (dir1 / sub).is_dir()
        assert (dir2 / sub).is_dir()
    assert (dir1 / "workspace.json").is_file()

    grouped = reg.grouped_workspaces()
    assert set(grouped.keys()) == {"LADDER", "RoboColiseum"}
    assert len(reg.list_workspaces(project_group="LADDER")) == 1
    assert reg.get("ladder-simpler-v01").sub_board == "simplerenv_long"

    with pytest.raises(FileExistsError):
        reg.create("ladder-simpler-v01", exist_ok=False)

    for bad_id in ("", "../escape", "a/b", "UPPERCASE", "-bad", "foo bar"):
        with pytest.raises(ValueError):
            validate_workspace_id(bad_id)


def test_canonical_mcp_host_pruning_allowlist_and_enum_validation() -> None:
    driver = _FixtureArmDriver(has_mobile_base=False, has_torso=False, arms=("arm",))
    assert isinstance(driver, RobotDriver)

    host_eval = SiraCanonicalMcpHost(driver, include_harness_tools=False)
    srv_eval = host_eval.build_mcp_server()
    client = McpClient(transport="local", local_server=srv_eval)
    client.rpc("initialize", {})
    _, tools_resp, _ = client.rpc("tools/list", {})
    tools_eval = list((tools_resp.get("result") or {}).get("tools") or [])
    names_eval = {t["name"] for t in tools_eval}

    assert names_eval.issubset(ALLOWED_ROBOT_PRIMITIVE_TOOLS)
    assert "move_base" not in names_eval
    assert "set_body" not in names_eval
    assert "reset_task" not in names_eval
    assert "verify_task" not in names_eval

    # Contract digest must be deterministic and invariant across Stage 1 (harness tools) vs Stage 2 (online eval)
    def _list_tools(srv: Any) -> list[dict[str, Any]]:
        c = McpClient(transport="local", local_server=srv)
        _, r, _ = c.rpc("tools/list", {})
        return list((r.get("result") or {}).get("tools") or [])

    sha1 = compute_mcp_tools_sha256(tools_eval)
    sha2 = compute_mcp_tools_sha256(_list_tools(SiraCanonicalMcpHost(driver, include_harness_tools=False).build_mcp_server()))
    sha_dev = compute_mcp_tools_sha256(_list_tools(SiraCanonicalMcpHost(driver, include_harness_tools=True).build_mcp_server()))
    assert sha1 == sha2 == sha_dev and len(sha1) == 64

    # sira-5wq enum validation fails closed on invalid preset or arm
    _, bad_preset, _ = client.rpc("tools/call", {"name": "set_gripper", "arguments": {"arm": "arm", "preset": "crush"}})
    assert "error" in bad_preset or (bad_preset.get("result") or {}).get("isError") is True
    assert "crush" in json.dumps(bad_preset).lower()

    # Command reconciliation ledger check
    _, move_res, _ = client.rpc(
        "tools/call",
        {"name": "move_arms", "arguments": {"waypoints_by_arm": {"arm": [[0.25, 0.0, 0.2]]}, "command_id": "cmd-001"}},
    )
    assert move_res["result"]["structuredContent"]["status"] == "done"
    _, status_res, _ = client.rpc("tools/call", {"name": "query_command_status", "arguments": {"command_id": "cmd-001"}})
    assert status_res["result"]["structuredContent"]["found"] is True
    assert status_res["result"]["structuredContent"]["status"] == "done"

    # Dual-arm mobile + torso embodiment exposes move_base and set_body
    dual = _FixtureArmDriver(has_mobile_base=True, has_torso=True, arms=("left", "right"))
    tools_dual = _list_tools(SiraCanonicalMcpHost(dual, include_harness_tools=False).build_mcp_server())
    names_dual = {t["name"] for t in tools_dual}
    assert {"move_base", "set_body"}.issubset(names_dual)
    assert names_dual.issubset(ALLOWED_ROBOT_PRIMITIVE_TOOLS)

    # Prompt sanity
    assert len(UNIVERSAL_CAP_SYSTEM_PROMPT.splitlines()) <= 60
    assert len(UNIVERSAL_CAP_SYSTEM_PROMPT) <= 4000


def test_canonical_mcp_host_live_evidencescene_passthrough() -> None:
    np = pytest.importorskip("numpy")
    from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
    from sira.evidencescene_bridge import SiraEvidenceSceneBridge

    h, w = 120, 160
    fx = fy = 160.0
    cx, cy = w / 2.0, h / 2.0
    intr = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Overhead camera at z=0.80m looking straight down onto table plane z=0.0m
    # OpenCV camera frame: +z forward (world -z), +x right (world +x), +y down (world -y)
    world_from_cam = np.array(
        [
            [1.0, 0.0, 0.0, 0.40],
            [0.0, -1.0, 0.0, 0.00],
            [0.0, 0.0, -1.0, 0.80],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    depth = np.full((h, w), 0.80, dtype=np.float32)
    rgb = np.full((h, w, 3), 210, dtype=np.uint8)
    # Place a 6cm x 4cm x 5cm block near x=0.35, y=0.05 on the table (depth = 0.75m)
    depth[45:65, 55:80] = 0.75
    rgb[45:65, 55:80] = (200, 50, 40)

    frame = CalibratedRGBDFrame(
        camera_id="overhead",
        rgb_u8=rgb,
        depth_m=depth,
        intrinsics_3x3=intr,
        world_from_camera_4x4=world_from_cam,
    )
    driver = _FixtureArmDriver()
    driver.frames = (frame,)
    bridge = SiraEvidenceSceneBridge()
    try:
        host = SiraCanonicalMcpHost(driver, es_bridge=bridge, include_harness_tools=False)
        client = McpClient(transport="local", local_server=host.build_mcp_server())
        client.rpc("initialize", {})
        _, tools_resp, _ = client.rpc("tools/list", {})
        tools = list((tools_resp.get("result") or {}).get("tools") or [])
        names = {t["name"] for t in tools}
        assert names.issubset(ALLOWED_ROBOT_PRIMITIVE_TOOLS | ALLOWED_EVIDENCESCENE_TOOLS)
        assert ALLOWED_EVIDENCESCENE_TOOLS.issubset(names)
        for t in tools:
            if t["name"].startswith("es_"):
                assert t["annotations"]["readOnlyHint"] is True

        # Live ES summary + affordances + receptacle registration + Minkowski drop slot proposal
        _, sum_resp, _ = client.rpc("tools/call", {"name": "es_get_scene_summary", "arguments": {}})
        summary = sum_resp["result"]["structuredContent"]
        assert "entity_states_3d" in summary and "obj_0" in summary["entity_states_3d"]
        assert summary.get("cursor") is not None

        _, aff_resp, _ = client.rpc(
            "tools/call",
            {"name": "es_query_affordances", "arguments": {"entity_id": "obj_0", "intent": "grasp"}},
        )
        aff_payload = aff_resp["result"]["structuredContent"]
        assert aff_payload.get("entity_id") == "obj_0"

        _, reg_resp, _ = client.rpc(
            "tools/call",
            {
                "name": "es_register_receptacle",
                "arguments": {
                    "receptacle_id": "goal_tray",
                    "mode": "container",
                    "bounds_xy_m": [0.42, 0.62, -0.14, 0.06],
                    "floor_z_m": 0.0,
                    "rim_z_m": 0.04,
                },
            },
        )
        assert not reg_resp["result"].get("isError")

        _, slots_resp, _ = client.rpc(
            "tools/call",
            {
                "name": "es_propose_drop_slots",
                "arguments": {
                    "region_id": "goal_tray",
                    "item_footprint_xy_m": [0.08, 0.04],
                    "item_yaw_rad": 0.25,
                    "max_slots": 2,
                },
            },
        )
        slots_payload = slots_resp["result"]["structuredContent"]
        assert slots_payload.get("slots"), f"Expected Minkowski drop slots, got {slots_payload}"
        assert "recommended_yaw_rad" in slots_payload["slots"][0]

        # Open-vocabulary concept prompt passthrough via Plane-2 concept_segmenter -> mask_hints -> ES
        seen_prompts: list[list[str]] = []

        class _FakeMaskResult:
            def to_mask_hints(self, *, camera_id: str = "overhead") -> list[Any]:
                from evidencescene.volumetric.graph_types import EntityMaskHint2D

                mask = np.zeros((h, w), dtype=np.bool_)
                mask[45:65, 55:80] = True
                return [
                    EntityMaskHint2D(
                        camera_id=camera_id,
                        mask_bool_hw=mask,
                        bbox_xyxy=(55.0, 45.0, 80.0, 65.0),
                        entity_id_hint="red_block",
                        hint_id="fake:red_block:0",
                        source_id="fake_seg",
                        confidence=0.95,
                    )
                ]

        class _FakeSegmenter:
            def segment_concepts(self, rgb_u8: Any, prompts: Any) -> Any:
                seen_prompts.append(list(prompts))
                return _FakeMaskResult()

        bridge._concept_segmenter = _FakeSegmenter()
        _, concept_resp, _ = client.rpc(
            "tools/call",
            {"name": "es_get_scene_summary", "arguments": {"concepts": ["red_block"]}},
        )
        assert seen_prompts == [["red_block"]]
        assert not concept_resp["result"].get("isError")

        # Swept clearance query (including 4-element [x, y, z, yaw_rad] waypoints from robo.waypoints!)
        _, clr_resp, _ = client.rpc(
            "tools/call",
            {
                "name": "es_check_swept_clearance",
                "arguments": {"waypoints": [[0.20, 0.0, 0.25, 0.3], [0.50, -0.05, 0.25, -0.4]]},
            },
        )
        clr = clr_resp["result"]["structuredContent"]
        assert clr.get("decision") in ("clear", "blocked", "unknown")

        _, prev_resp, _ = client.rpc(
            "tools/call",
            {
                "name": "preview_motion",
                "arguments": {"arm": "arm", "waypoints_xyz_m": [[0.20, 0.0, 0.25, 0.2], [0.40, 0.0, 0.20, 0.2]]},
            },
        )
        assert prev_resp["result"]["structuredContent"]["ok"] is True
        assert prev_resp["result"]["structuredContent"]["swept_clearance"]["decision"] in ("clear", "blocked", "unknown")

        # Precision mating alignment: optional MatingAlignmentQuery arguments must reach the bridge (sira-2ss).
        _, pf_resp, _ = client.rpc(
            "tools/call",
            {
                "name": "es_query_precision_feature",
                "arguments": {
                    "roi_center_xyz_m": [0.35, 0.05, 0.05],
                    "radius_m": 0.045,
                    "expected_kind": "bore_hole",
                    "camera_ids": ["overhead"],
                    "male_pose": {"center_xyz_m": [0.35, 0.05, 0.10], "axis_unit_xyz": [0.0, 0.0, -1.0]},
                    "target_insertion_depth_m": 0.01,
                    "max_radial_error_m": 0.004,
                    "max_tilt_deg": 6.0,
                },
            },
        )
        pf = pf_resp["result"]["structuredContent"]
        assert isinstance(pf.get("mating_alignment"), dict), pf
        assert pf["mating_alignment"].get("decision") in ("aligned", "misaligned", "unknown")
    finally:
        bridge.close()


@pytest.mark.parametrize("name", ["es_assess_local_roi_change", "es_query_precision_feature"])
@pytest.mark.parametrize("center", [[], [1, 2], [1, 2, 3, 4], "xyz", None, [False, 0, 0]])
def test_es_roi_center_rejects_invalid_arguments_before_dispatch(name: str, center: Any) -> None:
    host = SiraCanonicalMcpHost(_FixtureArmDriver(), es_bridge=_EpochStubBridge())
    client = McpClient(transport="local", local_server=host.build_mcp_server())
    client.rpc("initialize", {})
    _, response, _ = client.rpc("tools/call", {"name": name, "arguments": {"roi_center_xyz_m": center}})
    assert response["error"]["code"] == -32602
    assert "roi_center_xyz_m" in response["error"]["message"]


def test_es_query_precision_feature_forwards_mating_alignment_arguments() -> None:
    seen: dict[str, Any] = {}

    class _StubBridge:
        frame_id = "base_link"
        has_ingested = True
        latest_cursor = {"scene_id": "stub_scene", "epoch": 0, "revision": 1}

        def upsert_robot_spec(self, **_kwargs: Any) -> None:
            return None

        def query_precision_feature(self, **kwargs: Any) -> dict[str, Any]:
            seen.update(kwargs)
            return {
                "status": "ok",
                "bimodal": None,
                "precision_feature": None,
                "mating_alignment": {"decision": "aligned", "radial_offset_m": 0.0012, "axial_tilt_deg": 1.5},
                "roi_center_xyz_m": list(kwargs["roi_center_xyz_m"]),
                "radius_m": float(kwargs["radius_m"]),
                "cursor": dict(self.latest_cursor),
                "scene_cursor": dict(self.latest_cursor),
                "source": "stub",
            }

    host = SiraCanonicalMcpHost(_FixtureArmDriver(), es_bridge=_StubBridge(), include_harness_tools=False)
    server = host.build_mcp_server()
    spec, _handler = server._tools["es_query_precision_feature"]
    assert {
        "roi_center_xyz_m", "radius_m", "expected_kind", "camera_ids", "min_separation_m",
        "male_pose", "target_insertion_depth_m", "max_radial_error_m", "max_tilt_deg", "cursor",
    }.issubset(set(spec.input_schema["properties"]))

    client = McpClient(transport="local", local_server=server)
    client.rpc("initialize", {})
    _, resp, _ = client.rpc(
        "tools/call",
        {
            "name": "es_query_precision_feature",
            "arguments": {
                "roi_center_xyz_m": [0.3, 0.1, 0.6],
                "radius_m": 0.04,
                "expected_kind": "bore_hole",
                "camera_ids": ["overhead"],
                "min_separation_m": 0.005,
                "male_pose": {"center_xyz_m": [0.3, 0.1, 0.65], "axis_unit_xyz": [0.0, 0.0, -1.0]},
                "target_insertion_depth_m": 0.02,
                "max_radial_error_m": 0.003,
                "max_tilt_deg": 4.0,
            },
        },
    )
    payload = resp["result"]["structuredContent"]
    assert payload["mating_alignment"]["decision"] == "aligned"
    assert seen["expected_kind"] == "bore_hole"
    assert seen["camera_ids"] == ["overhead"]
    assert seen["min_separation_m"] == pytest.approx(0.005)
    assert seen["male_pose"]["center_xyz_m"] == [0.3, 0.1, 0.65]
    assert seen["target_insertion_depth_m"] == pytest.approx(0.02)
    assert seen["max_radial_error_m"] == pytest.approx(0.003)
    assert seen["max_tilt_deg"] == pytest.approx(4.0)


def test_es_tools_share_uniform_cursor_freshness_envelope_and_preflight() -> None:
    """sira-y98: every `es_*` receipt carries `cursor`/`scene_cursor`/`freshness_status`, and shared helpers pass preflight."""
    latest = {"scene_id": "sira_scene", "epoch": 2, "revision": 7}
    stale = {"scene_id": "sira_scene", "epoch": 2, "revision": 3}
    roi_calls = []

    class _StubBridge:
        frame_id = "base_link"
        has_ingested = True
        concept_segmenter_available = False
        latest_cursor = dict(latest)

        def upsert_robot_spec(self, **_kwargs: Any) -> None:
            return None

        def get_entity_states(self, **_kwargs: Any) -> dict[str, Any]:
            return {"status": "ok", "decision": "ok", "cursor": dict(latest), "entity_states_3d": {}, "source": "stub"}

        def query_pixels(self, _queries: Any) -> dict[str, Any]:
            return {"status": "ok", "decision": "ok", "cursor": dict(stale), "results": [], "valid_count": 0, "query_count": 0}

        def observe_roi(self, **_kwargs: Any) -> dict[str, Any]:
            roi_calls.append(_kwargs)
            return {"status": "unavailable", "reason": "stub_unavailable", "decision": "unknown"}

        def register_receptacle(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            return {"status": "ok", "decision": "registered", "receptacle_id": "plate", "region_id": "plate", "cursor": dict(latest)}

        def propose_drop_slots(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            return {"status": "ok", "decision": "ok", "region_id": "plate", "slots": [], "cursor": dict(latest)}

        def verify_relocation(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            return {"status": "ok", "decision": "passed", "passed": True, "entity_id": "carrot", "cursor": dict(latest)}

    host = SiraCanonicalMcpHost(_FixtureArmDriver(), es_bridge=_StubBridge(), include_harness_tools=False)
    server = host.build_mcp_server()
    client = McpClient(transport="local", local_server=server)
    client.rpc("initialize", {})
    _, listed, _ = client.rpc("tools/list", {})
    tools = list((listed.get("result") or {}).get("tools") or [])
    es_tools = {t["name"]: t for t in tools if t["name"].startswith("es_")}
    assert set(es_tools) == set(ALLOWED_EVIDENCESCENE_TOOLS)
    for name, tool in es_tools.items():
        props = set((tool.get("outputSchema") or {}).get("properties") or {})
        assert {"cursor", "scene_cursor", "freshness_status"}.issubset(props), name

    def _call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        _, resp, _ = client.rpc("tools/call", {"name": name, "arguments": arguments})
        assert "result" in resp, resp
        return resp["result"]["structuredContent"]

    scene = _call("es_get_scene_summary", {})
    assert scene["cursor"] == latest and scene["scene_cursor"] == latest
    assert scene["freshness_status"] == "fresh"

    stale_px = _call("es_query_pixels", {"queries": [{"camera_id": "overhead", "u": 1, "v": 2}]})
    assert stale_px["scene_cursor"] == stale and stale_px["freshness_status"] == "stale"

    unavailable_roi = _call("es_observe_roi", {"camera": "overhead"})
    assert unavailable_roi["cursor"] is None and unavailable_roi["scene_cursor"] is None
    assert unavailable_roi["freshness_status"] == "unknown"
    assert es_tools["es_observe_roi"]["inputSchema"]["required"] == ["camera"]
    assert roi_calls[-1] == {"camera": "overhead", "bbox_px": None, "zoom": 1.0}
    _call("es_observe_roi", {"camera": "overhead", "bbox_px": [0, 0, 20, 20], "cursor": stale})
    assert roi_calls[-1] == {"camera": "overhead", "bbox_px": [0, 0, 20, 20], "zoom": 2.0, "cursor": stale}

    for name, args in (
        ("es_register_receptacle", {"receptacle_id": "plate"}),
        ("es_propose_drop_slots", {"region_id": "plate"}),
        ("es_verify_relocation", {"entity_id": "carrot"}),
    ):
        receipt = _call(name, args)
        assert receipt["cursor"] == latest and receipt["scene_cursor"] == latest, name
        assert receipt["freshness_status"] == "fresh", name

    shared_helper = """\
def run_policy(mcp, params):
    def evidence(response):
        for key in ("status", "decision", "freshness_status"):
            value = response.get(key)
        cursor = response.get("scene_cursor")
        if cursor is None:
            cursor = response.get("cursor")
        return response
    scene = evidence(mcp.es_get_scene_summary(refresh=True))
    region = evidence(mcp.es_register_receptacle(receptacle_id="plate"))
    slots = evidence(mcp.es_propose_drop_slots(region_id="plate"))
    verification = evidence(mcp.es_verify_relocation(entity_id="carrot"))
    return {"status": "completed"}
"""
    chk = check_mcp_policy_ast(
        shared_helper,
        allowed_tools=[t["name"] for t in tools],
        entry_fn="run_policy",
        tools=tools,
    )
    assert chk["compliant"] is True, chk.get("violations") or chk.get("issues")

    undeclared = shared_helper.replace('for key in ("status", "decision", "freshness_status")', 'for key in ("status", "decision", "not_declared_anywhere")')
    bad = check_mcp_policy_ast(
        undeclared,
        allowed_tools=[t["name"] for t in tools],
        entry_fn="run_policy",
        tools=tools,
    )
    assert bad["compliant"] is False
    assert any("not_declared_anywhere" in str(v) for v in (bad.get("violations") or bad.get("issues") or []))


def test_es_roi_change_and_scene_delta_tools_are_cursor_pinned() -> None:
    """sira-uo7: non-relocating ROI change and cursor-to-cursor scene deltas are canonical MCP tools."""
    np = pytest.importorskip("numpy")
    from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
    from sira.evidencescene_bridge import SiraEvidenceSceneBridge

    h, w = 120, 160
    intr = np.array([[160.0, 0.0, w / 2.0], [0.0, 160.0, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    world_from_cam = np.array(
        [[1.0, 0.0, 0.0, 0.40], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.80], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    def _frame(*, with_block: bool) -> Any:
        depth = np.full((h, w), 0.80, dtype=np.float32)
        rgb = np.full((h, w, 3), 210, dtype=np.uint8)
        if with_block:
            depth[45:65, 55:80] = 0.75
            rgb[45:65, 55:80] = (200, 50, 40)
        return CalibratedRGBDFrame(
            camera_id="overhead", rgb_u8=rgb, depth_m=depth, intrinsics_3x3=intr, world_from_camera_4x4=world_from_cam
        )

    bridge = SiraEvidenceSceneBridge()
    try:
        host = SiraCanonicalMcpHost(_FixtureArmDriver(), es_bridge=bridge, include_harness_tools=False)
        client = McpClient(transport="local", local_server=host.build_mcp_server())
        client.rpc("initialize", {})
        bridge.ingest_bundle((_frame(with_block=True),), turn=1, evidence_source="fixture")
        bridge.ingest_bundle((_frame(with_block=False),), turn=2, evidence_source="fixture")

        def _call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
            _, resp, _ = client.rpc("tools/call", {"name": name, "arguments": arguments})
            assert "result" in resp, resp
            return resp["result"]["structuredContent"]

        delta = _call("es_query_scene_delta", {"before_turn": 1, "after_turn": 2})
        assert delta["changed_entity_ids"] == ["obj_0"]
        assert delta["before_cursor"]["revision"] < delta["after_cursor"]["revision"]
        assert delta["cursor"] == delta["scene_cursor"] == delta["after_cursor"]
        assert delta["freshness_status"] == "fresh"
        assert delta["entity_deltas"]["obj_0"]["delta_class"] == "disappeared_observed_free"

        changed = _call("es_assess_local_roi_change", {"roi_center_xyz_m": [0.35, 0.05, 0.05], "radius_m": 0.045, "before_turn": 1, "after_turn": 2})
        assert changed["decision"] == "changed"
        assert changed["geometric_change_confirmed"] is True
        assert changed["depth_delta_m"] == pytest.approx(0.05, abs=1e-4)
        assert changed["volume_change_direction"] == "removed_or_lowered"
        assert changed["cursor"] == changed["scene_cursor"] == changed["after_cursor"]
        assert changed["freshness_status"] == "fresh"

        static = _call("es_assess_local_roi_change", {"roi_center_xyz_m": [0.30, -0.10, 0.0], "radius_m": 0.03, "before_turn": 1, "after_turn": 2})
        assert static["decision"] == "unchanged"
        assert static["geometric_change_confirmed"] is False
        assert static["depth_delta_m"] == pytest.approx(0.0, abs=1e-5)
    finally:
        bridge.close()


def test_end_to_end_two_phase_cap_offline_evolution_and_zero_codegen_online_eval(tmp_path: Path) -> None:
    """Proves full Two-Phase CaP: Stage 1 SiraAgentEngine evolution -> EKB freeze -> Stage 2 0-codegen replay."""
    reg = WorkspaceRegistry(tmp_path / "workspaces")
    _, ws_dir = reg.create(
        "fixture-cap-v01",
        name="Fixture CaP Evolution",
        project_group="FixtureSuite",
        sub_board="tabletop",
        embodiment_id="fixture_arm_6dof",
        evidence_tier="fixture",
    )

    dev_driver = _FixtureArmDriver()
    dev_host = SiraCanonicalMcpHost(dev_driver, include_harness_tools=True)
    dev_server = dev_host.build_mcp_server()

    llm_calls_seen: list[str] = []

    def _fixture_llm(prompt: str) -> dict[str, Any]:
        llm_calls_seen.append(prompt[:80])
        if "def run_probe(" in prompt and "def run_policy(" not in prompt:
            code = """\
def run_probe(mcp):
    st = mcp.get_robot_state()
    return {"step_id": st["step_id"], "arms": st["embodiment"]["arms"], "obj": st["extra_proprioception"]["observed_object_xyz_m"]}
"""
        elif len(llm_calls_seen) == 2:
            # First synthesis intentionally stops short of goal to exercise 4-layer attribution + repair!
            code = """\
def run_policy(mcp, params):
    st = mcp.get_robot_state()
    arm = st["embodiment"]["arms"][0]
    obj = st["extra_proprioception"]["observed_object_xyz_m"]
    mcp.move_arms(waypoints_by_arm={arm: [[obj[0], obj[1], 0.12], [obj[0], obj[1], obj[2]]]})
    mcp.set_gripper(arm=arm, preset="close")
    mcp.move_arms(waypoints_by_arm={arm: [[obj[0], obj[1], 0.15]]})
    return {"status": "completed", "summary": "lifted object only"}
"""
        else:
            # Repaired CaP policy completes transport using pure math + atomic primitives only
            code = """\
def run_policy(mcp, params):
    st = mcp.get_robot_state()
    arm = st["embodiment"]["arms"][0]
    obj = st["extra_proprioception"]["observed_object_xyz_m"]
    goal = st["extra_proprioception"]["observed_goal_xyz_m"]
    dist_xy = math.hypot(goal[0] - obj[0], goal[1] - obj[1])
    mcp.preview_motion(arm=arm, waypoints_xyz_m=[[obj[0], obj[1], 0.12], [goal[0], goal[1], 0.12]])
    mcp.move_arms(waypoints_by_arm={arm: [[obj[0], obj[1], 0.12], [obj[0], obj[1], obj[2]]]})
    mcp.set_gripper(arm=arm, preset="close")
    mcp.move_arms(waypoints_by_arm={arm: [[obj[0], obj[1], 0.15], [goal[0], goal[1], 0.15], [goal[0], goal[1], goal[2]]]})
    mcp.set_gripper(arm=arm, preset="open")
    mcp.move_arms(waypoints_by_arm={arm: [[goal[0], goal[1], 0.18]]})
    return {"status": "completed", "summary": f"relocated {dist_xy:.3f}m"}
"""
        return {"source": code, "raw_output": f"```python\n{code}```", "model": "fixture-cap-llm", "wall_s": 0.01}

    engine = SiraAgentEngine(
        workspace_dir=ws_dir,
        resolve_mcp_client=lambda: (McpClient(transport="local", local_server=dev_server), "fixture-dev"),
        llm_fn=_fixture_llm,
    )
    started = engine.start_closed_loop_async(
        {
            "task_id": "fixture_transport",
            "task_instruction": "Relocate block from observed object position to observed goal position.",
            "explore_rounds": 1,
            "max_iters": 3,
            "seed": 0,
            "fresh": True,
        }
    )
    assert started["status"] == "started"

    deadline = time.monotonic() + 20.0
    while engine.busy and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not engine.busy, "Stage 1 offline evolution timed out"

    state = engine.get_state()
    assert state["phase"] == "verified", f"Expected verified phase, got {state['phase']}: {state.get('event_log')[-5:]}"
    assert len(state["iterations"]) == 2  # iter 0 failed -> attribution -> iter 1 repaired & passed!
    assert state["iterations"][0]["execution"]["task_passed"] is False
    assert state["iterations"][1]["execution"]["task_passed"] is True

    # Verify untruncated lineage and SQLite WAL journal inside isolated workspace
    llm_log = ws_dir / "traces" / "llm_calls.jsonl"
    assert llm_log.is_file()
    logged_calls = [json.loads(line) for line in llm_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(logged_calls) >= 3
    assert (ws_dir / "runtime" / "agent_journal.sqlite").is_file()

    # Load frozen promoted skill from EKB main
    kb_snap = engine.get_kb_snapshot()
    skills = kb_snap.get("skills") or []
    assert skills, f"Expected promoted skill in EKB main, got {kb_snap}"
    promoted_rel = skills[0]["skill_py_path"]
    promoted_path = ws_dir / "knowledge" / promoted_rel
    assert promoted_path.is_file()
    frozen_source = promoted_path.read_text(encoding="utf-8")

    # Stage 2 — Online Evaluation: 0 LLM calls, fresh unseen seed, NO harness tools exposed to policy!
    eval_driver = _FixtureArmDriver()
    eval_driver.reset("fixture_transport", seed=2)  # shifted unseen object & goal positions
    eval_host = SiraCanonicalMcpHost(eval_driver, include_harness_tools=False)
    eval_server = eval_host.build_mcp_server()
    llm_count_before_eval = len(llm_calls_seen)

    replay = SiraAgentEngine.execute_compiled_policy(
        source=frozen_source,
        journal_path=ws_dir / "runtime" / "online_eval_journal.sqlite",
        server=eval_server,
        params={"task_id": "fixture_transport", "seed": 2},
        run_tag="online-eval-seed2",
    )
    assert len(llm_calls_seen) == llm_count_before_eval  # STRICT 0 online code generation!
    assert replay["ast_compliant"] is True and replay["runtime_error"] is None, f"Frozen policy failed: {replay}"
    assert replay["return_value"]["status"] == "completed"
    # Harness-isolated post-episode verifier (never exposed on eval_server)
    verdict = eval_driver.verify_episode()
    assert verdict["passed"] is True, f"Unseen seed verification failed: {verdict}"


def test_canonical_mcp_camera_blob_and_6dof_waypoint_preservation(tmp_path: Path) -> None:
    """Regressions for sira-a1q (camera blob bytes) and sira-1oe (6-DoF waypoint & batch IK preservation)."""
    import base64
    from sira.canonical_mcp_host import _normalize_es_waypoints
    from sira.embodied_world import EmbodiedWorld

    # 1. _normalize_es_waypoints preserves orientation, rot_3x3, and pose_4x4 as right-handed 4x4 SE(3)
    norm = _normalize_es_waypoints([
        {"xyz_m": [0.5, 0.2, 0.95], "orientation": {"approach_axis_xyz": [1.0, 0.0, 0.0], "jaw_open_axis_xyz": [0.0, 1.0, 0.0]}},
        {"xyz_m": [0.5, -0.1, 0.98], "rot_3x3": [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]},
    ])
    assert len(norm) == 2 and all(len(m) == 4 and len(m[0]) == 4 for m in norm)
    # First matrix: +Z column = approach_axis_xyz = [1, 0, 0], +X column = jaw = [0, 1, 0]
    assert abs(norm[0][0][2] - 1.0) < 1e-6 and abs(norm[0][1][0] - 1.0) < 1e-6
    assert abs(norm[0][0][3] - 0.5) < 1e-6 and abs(norm[0][2][3] - 0.95) < 1e-6
    assert abs(norm[1][0][2] - 1.0) < 1e-6 and abs(norm[1][1][3] - (-0.1)) < 1e-6

    # 2. Camera MCP resources return binary `blob` (never `text` base64) and unavailable returns text/plain
    jpeg_stub = b"\xff\xd8\xff\xe0" + b"\x00" * 32 + b"\xff\xd9"
    seen_preview_wps: list[Any] = []

    class _CamAndIkDriver(_FixtureArmDriver):
        def get_embodiment_spec(self) -> EmbodimentSpec:
            base = super().get_embodiment_spec()
            return EmbodimentSpec(**{**base.__dict__, "cameras": ("cam_a", "cam_b", "cam_missing")})

        def fetch_camera_image(self, cam: str) -> tuple[bytes, str] | None:
            return None if cam == "cam_missing" else (jpeg_stub, "image/jpeg")

        def step_actuators(self, cmd: ActuatorCommand) -> ActuatorReceipt:
            if cmd.kind == "preview_motion":
                seen_preview_wps.extend(cmd.payload.get("waypoints_xyz_m") or ())
                return ActuatorReceipt(ok=True, status="done", physical_steps=0)
            return super().step_actuators(cmd)

    drv = _CamAndIkDriver()
    drv.reset("fixture_transport", seed=0)
    host = SiraCanonicalMcpHost(drv, include_harness_tools=False)
    srv = host.build_mcp_server()

    res_ok = srv.handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "resources/read", "params": {"uri": "sira://cameras/cam_a"}})
    c0 = res_ok["result"]["contents"][0]
    assert "blob" in c0 and "text" not in c0 and base64.b64decode(c0["blob"]) == jpeg_stub

    res_miss = srv.handle_rpc({"jsonrpc": "2.0", "id": 2, "method": "resources/read", "params": {"uri": "sira://cameras/cam_missing"}})
    cm = res_miss["result"]["contents"][0]
    assert "blob" not in cm and cm["mimeType"] == "text/plain"

    world = EmbodiedWorld(driver=drv, host=host, server=srv)
    saved = world.capture_camera_views(tmp_path / "views", "cap", max_views=1)
    assert len(saved) == 1 and saved[0].read_bytes() == jpeg_stub

    # 3. _filter_candidates_with_driver_ik preserves orientation + pose_4x4 alongside yaw_rad
    p4 = [[0.0, 0.0, 1.0, 0.5], [1.0, 0.0, 0.0, 0.25], [0.0, 1.0, 0.0, 0.96], [0.0, 0.0, 0.0, 1.0]]
    host._filter_candidates_with_driver_ik(
        [
            {"grasp_center_xyz_m": [0.5, 0.25, 0.96], "yaw_rad": 0.0, "approach_axis_xyz": [1.0, 0.0, 0.0], "jaw_axis_xyz": [0.0, 1.0, 0.0], "grasp_pose_4x4": p4},
            {"grasp_pose_4x4": p4},
        ],
        arm_id="arm",
    )
    assert len(seen_preview_wps) == 2
    assert seen_preview_wps[0]["orientation"]["approach_axis_xyz"] == [1.0, 0.0, 0.0]
    assert seen_preview_wps[0]["pose_4x4"] == p4
    assert seen_preview_wps[1]["orientation"]["approach_axis_xyz"] == [1.0, 0.0, 0.0]
    assert seen_preview_wps[1]["pose_4x4"] == p4


def test_canonical_mcp_receipt_key_completeness_quat_normalization_and_go_home_release() -> None:
    """Round-2 regressions: complete output keys on limit_refusal/not_found, quat normalization, and go_home release cleanup."""
    import math
    from sira.canonical_mcp_host import _normalize_es_waypoints

    # 1. _normalize_es_waypoints preserves quat_xyzw and quat_wxyz (90 deg Z rotation)
    s45 = math.sqrt(0.5)
    q_norm = _normalize_es_waypoints([
        {"xyz_m": [0.4, 0.1, 0.9], "quat_xyzw": [0.0, 0.0, s45, s45]},
        {"xyz_m": [0.4, 0.1, 0.9], "quat_wxyz": [s45, 0.0, 0.0, s45]},
    ])
    for m in q_norm:
        assert len(m) == 4 and len(m[0]) == 4
        assert abs(m[0][0]) < 1e-6 and abs(m[1][0] - 1.0) < 1e-6 and abs(m[0][1] + 1.0) < 1e-6

    # 2. move_arms limit_refusal & query_command_status not_found populate all declared schema keys; go_home clears held entity
    released: list[str] = []

    class _StubBridge:
        has_ingested = True
        def ingest_bundle(self, *a: Any, **kw: Any) -> dict[str, Any]:
            return {}
        def mark_effector_released(self, arm_id: str, **kw: Any) -> None:
            released.append(arm_id)

    drv = _FixtureArmDriver()
    drv.reset("fixture_transport", seed=0)
    host = SiraCanonicalMcpHost(drv, es_bridge=_StubBridge(), include_harness_tools=False)
    srv = host.build_mcp_server()

    ref = host._handle_move_arms({"waypoints_by_arm": {"arm": [[9.9, 9.9, 9.9]]}, "command_id": "bad-move"})
    assert ref["ok"] is False and ref["status"] == "limit_refusal"
    for k in ("command_id", "violated_limit", "telemetry", "eef_poses_by_arm", "gripper_widths_by_arm", "remaining_steps"):
        assert k in ref, f"Missing key {k} on limit_refusal receipt: {ref}"

    nf = host._handle_query_command_status({"command_id": "never-sent"})
    assert nf["found"] is False and nf["ok"] is False and nf["physical_steps"] == 0
    assert nf["violated_limit"] is None and isinstance(nf["telemetry"], dict)

    host._handle_go_home({"command_id": "home-1"})
    assert "arm" in released


class _MovingBaseDriver(_FixtureArmDriver):
    """Fixture driver whose measured base pose advances with successful `move_base` commands."""

    def __init__(self, *, base_known: bool = True) -> None:
        super().__init__(has_mobile_base=True)
        self.base_x = 0.0
        self.base_yaw = 0.0
        self._base_known = base_known

    def step_actuators(self, cmd: ActuatorCommand) -> ActuatorReceipt:
        receipt = super().step_actuators(cmd)
        if cmd.kind == "move_base" and receipt.ok:
            self.base_x += float(cmd.payload.get("dx_m") or 0.0)
            self.base_yaw += float(cmd.payload.get("dyaw_rad") or 0.0)
        return receipt

    def read_raw_sensors(self) -> RawSensorBundle:
        bundle = super().read_raw_sensors()
        pose = (self.base_x, 0.0, self.base_yaw) if self._base_known else None
        return replace(bundle, base_pose_xyyaw=pose, frames=("calibrated_frame",))


class _EpochStubBridge:
    frame_id = "base_link"
    has_ingested = True
    concept_segmenter_available = False
    latest_cursor = {"scene_id": "sira_scene", "epoch": 0, "revision": 1}

    def __init__(self) -> None:
        self.ingests: list[dict[str, Any]] = []
        self.resets: list[dict[str, Any]] = []

    def upsert_robot_spec(self, **_kwargs: Any) -> None:
        return None

    def ingest_bundle(self, frames: Any, **kwargs: Any) -> dict[str, Any]:
        self.ingests.append(dict(kwargs))
        self.has_ingested = True
        return {"status": "ok", "frames": len(frames)}

    def reset(self, **kwargs: Any) -> dict[str, Any]:
        self.resets.append(dict(kwargs))
        return {"status": "ok"}


def test_sira_u9k_move_base_advances_scene_epoch_with_measured_rebase() -> None:
    driver, bridge = _MovingBaseDriver(), _EpochStubBridge()
    host = SiraCanonicalMcpHost(driver, es_bridge=bridge)
    client = McpClient(transport="local", local_server=host.build_mcp_server())
    client.rpc("initialize", {})
    host._handle_get_robot_state({})
    assert bridge.ingests and "base_motion_epoch" not in bridge.ingests[0]

    _, resp, _ = client.rpc("tools/call", {"name": "move_base", "arguments": {"dx_m": 0.30, "dy_m": 0.0, "dyaw_rad": 0.0}})
    assert resp["result"]["structuredContent"]["status"] == "done"
    assert host._base_motion_epoch == 1
    ingest = bridge.ingests[-1]
    assert ingest["base_motion_epoch"] == 1
    transform = ingest["epoch_transform_4x4"]
    assert transform[0][3] == pytest.approx(-0.30, abs=1e-6)
    assert transform[1][3] == pytest.approx(0.0, abs=1e-6)
    assert [row[:2] for row in transform[:2]] == [[1.0, 0.0], [0.0, 1.0]]

    # A non-motion read reuses the same epoch; no new ingest or rebase is fabricated.
    before = len(bridge.ingests)
    host._handle_get_robot_state({})
    assert host._base_motion_epoch == 1 and len(bridge.ingests) == before


def test_sira_u9k_unmeasured_odometry_forces_clean_epoch_reset() -> None:
    driver, bridge = _MovingBaseDriver(base_known=False), _EpochStubBridge()
    host = SiraCanonicalMcpHost(driver, es_bridge=bridge)
    client = McpClient(transport="local", local_server=host.build_mcp_server())
    client.rpc("initialize", {})
    host._handle_get_robot_state({})
    _, resp, _ = client.rpc("tools/call", {"name": "move_base", "arguments": {"dx_m": 0.20}})
    assert resp["result"]["structuredContent"]["base_pose_xyyaw"] is None
    assert host._base_motion_epoch == 1
    ingest = bridge.ingests[-1]
    assert ingest["base_motion_epoch"] == 1
    assert "epoch_transform_4x4" not in ingest  # clean base_link reset, never a fabricated transform


def test_scene_summary_exposes_optional_concept_per_entity_in_discovery() -> None:
    host = SiraCanonicalMcpHost(_FixtureArmDriver(), es_bridge=_EpochStubBridge())
    tools = host.build_mcp_server().list_tools_dicts()
    summary = next(tool for tool in tools if tool["name"] == "es_get_scene_summary")
    properties = summary["outputSchema"]["properties"]
    entity = properties["entity_states_3d"]["additionalProperties"]
    assert entity["properties"] == properties["entity_state"]["properties"]
    assert "concept_label" not in entity.get("required", ())
    doc = format_mcp_tools_for_prompt([summary])
    assert '"entity_states_3d": {"*": {' in doc
    assert doc.count('"concept_label": "string|null"') == 2


def test_es_affordance_nested_contract_is_discoverable_and_preflight_checked() -> None:
    """Generated code must see the measured nested grasp keys, and guessed nested keys must fail before execution."""
    from tests.test_sira_zsv_spatial_failure_diagnostics import _SpatialStubBridge

    host = SiraCanonicalMcpHost(_FixtureArmDriver(), es_bridge=_SpatialStubBridge(), include_harness_tools=False)
    tools = host.build_mcp_server().list_tools_dicts()
    doc = format_mcp_tools_for_prompt(tools)
    start = doc.find("- `es_query_affordances`")
    end = doc.find("\n- `", start + 5)
    segment = doc[start:end]
    assert start >= 0 and end > start
    for key in ("grasp_pose_4x4", "pregrasp_pose_4x4", "jaw_axis_xyz", "grasp_frame_convention", "required_jaw_width_m"):
        assert key in segment, f"nested affordance key `{key}` missing from prompt contract"

    def _check(source: str) -> dict[str, Any]:
        return check_mcp_policy_ast(source, allowed_tools=[t["name"] for t in tools], entry_fn="run_policy", tools=tools)

    guessed = """\
def run_policy(mcp, params):
    response = mcp.es_query_affordances(entity_id="carafe")
    candidate = response.get("best_candidate") or {}
    pose = candidate.get("grasp_pose") or candidate.get("pose") or candidate
    return {"status": "completed" if pose else "paused_for_operator"}
"""
    chk = _check(guessed)
    assert chk["compliant"] is False
    assert any("grasp_pose" in str(v) and "best_candidate" in str(v) for v in chk["violations"])

    measured = guessed.replace('candidate.get("grasp_pose") or candidate.get("pose") or candidate', 'candidate.get("grasp_pose_4x4")')
    assert _check(measured)["compliant"] is True

    # Dynamic MCP callable dispatch (helper receives `mcp.preview_motion` / `mcp.move_arms`) must stay typed.
    dynamic = """\
def run_policy(mcp, params):
    def permitted(response):
        return response.get("decision") != "unknown"
    def preview(arm, path):
        return mcp.preview_motion(arm=arm, waypoints_xyz_m=path)
    def dispatch(tool, arguments):
        receipt = tool(**arguments)
        return permitted(receipt)
    ok = permitted(preview("left_arm", [[0.1, 0.0, 0.2]]))
    dispatch(mcp.move_arms, {"waypoints_by_arm": {"left_arm": [[0.1, 0.0, 0.2]]}})
    return {"status": "completed" if ok else "paused_for_operator"}
"""
    dyn_chk = _check(dynamic)
    assert dyn_chk["compliant"] is False
    assert any("decision" in str(v) and ("preview_motion" in str(v) or "move_arms" in str(v)) for v in dyn_chk["violations"])


@pytest.mark.parametrize(("separation_m", "expected"), [(0.06, "blocked"), (0.12, "clear")])
def test_intermediate_jaw_width_does_not_confirm_attachment(monkeypatch, separation_m, expected) -> None:
    import numpy as np
    from sira.evidencescene_bridge import CalibratedRGBDFrame, SiraEvidenceSceneBridge

    transform = np.diag([1.0, -1.0, -1.0, 1.0])
    transform[:3, 3] = [0.3, 0, 0.6]
    depth = np.full((60, 80), 0.6, np.float32)
    depth[24:36, 34:46] = 0.55
    frame = CalibratedRGBDFrame(
        camera_id="cam", depth_m=depth, rgb_u8=np.zeros((60, 80, 3), np.uint8),
        intrinsics_3x3=np.array([[100., 0, 40], [0, 100., 30], [0, 0, 1]]),
        world_from_camera_4x4=transform,
    )
    with SiraEvidenceSceneBridge() as bridge:
        bridge.ingest_bundle([frame], turn=0, stride=1)
        entities = bridge.get_entity_states()["entity_states_3d"]
        entity = min(entities.values(), key=lambda e: abs(e["obb"]["center_xyz_m"][2] - 0.05))
        tip = np.array(entity["obb"]["center_xyz_m"]) + [0, 0, separation_m]
        path = [tip, tip + [0, 0, 0.03]]
        driver = _FixtureArmDriver()
        host = SiraCanonicalMcpHost(driver, es_bridge=bridge)
        bundle = replace(driver.read_raw_sensors(), gripper_widths_by_arm={"arm": 0.035},
                         eef_poses_by_arm={"arm": {"xyz_m": tip.tolist(), "yaw_rad": 0}})
        receipt = ActuatorReceipt(ok=True, status="done", command_id="wrap", physical_steps=1)
        monkeypatch.setattr(host, "_step_and_refresh", lambda *args: (receipt, {"ok": True}, bundle))
        before = bridge.check_swept_clearance(path, effector_id="arm")
        result = host._handle_set_gripper({"arm": "arm", "preset": "wrap", "command_id": "wrap"})
        assert result["ok"] and result["gripper_widths_by_arm"] == {"arm": 0.035}
        after = bridge.check_swept_clearance(path, effector_id="arm")
        assert before["decision"] == after["decision"] == expected
        assert after["held_entity_ids_excluded"] == []
        assert after["metrics"]["excluded_held_voxel_count"] == 0
        assert all(s["state"] != "held_by_effector" for s in bridge.get_entity_states()["entity_lifecycles"].values())


def test_scene_delta_discovery_and_observed_comotion() -> None:
    import numpy as np
    from sira.evidencescene_bridge import CalibratedRGBDFrame, SiraEvidenceSceneBridge

    texture = np.random.default_rng(21).integers(20, 220, (9, 9, 3), dtype=np.uint8)
    camera = np.diag([1., -1., -1., 1.])
    camera[2, 3] = 0.65
    intrinsics = np.array([[100., 0., 40.], [0., 100., 30.], [0., 0., 1.]])
    with SiraEvidenceSceneBridge() as bridge:
        def ingest(tick, target_u, arm_u, full_rotation=True):
            depth = np.full((60, 80), 0.65, np.float32)
            rgb = np.zeros((60, 80, 3), np.uint8)
            if target_u is not None:
                depth[21:40, target_u-9:target_u+10] = 0.5
                rgb[26:35, target_u-4:target_u+5] = texture
            frame = CalibratedRGBDFrame(camera_id="fixed", rgb_u8=rgb, depth_m=depth,
                                        intrinsics_3x3=intrinsics, world_from_camera_4x4=camera,
                                        exclude_mask=np.zeros_like(depth, dtype=bool))
            pose = {"xyz_m": [(arm_u - 40) * 0.005, 0., 0.16], "rot_3x3": np.eye(3).tolist()}
            if not full_rotation:
                del pose["rot_3x3"]
            return bridge.ingest_bundle([frame], clock_id="rig", observation_ns=tick, stride=1,
                                        effector_poses_world={"arm": pose}, run_tracking=False)["cursor"]

        host = SiraCanonicalMcpHost(_FixtureArmDriver(), es_bridge=bridge, include_harness_tools=False)
        server = host.build_mcp_server()
        client = McpClient(transport="local", local_server=server)
        client.rpc("initialize", {})
        discovery = next(t for t in server.list_tools_dicts() if t["name"] == "es_query_scene_delta")
        assert discovery["annotations"]["readOnlyHint"]
        rendered = format_mcp_tools_for_prompt([discovery])
        for field in ("observed_comotion", "entity_id", "effector_id", "observation_ids", "max_patch_motion_residual_m"):
            assert field in rendered

        ingest(100, None, 32)
        ingest(200, 32, 32)
        # The fixture perception owner binds a real RGB-D pixel before the motion.
        baseline = bridge.bind_entity("observed-part", "fixed", (32, 30))["cursor"]
        selector = {"entity_id": "observed-part", "effector_id": "arm"}
        def query(after, selected=None):
            args = {"before_cursor": baseline, "after_cursor": after}
            if selected is not None:
                args["observed_comotion"] = selected
            _, reply, _ = client.rpc("tools/call", {"name": "es_query_scene_delta", "arguments": args})
            return reply

        moved = ingest(300, 40, 40)
        legacy = query(moved)["result"]["structuredContent"]
        assert "observed_comotion" not in legacy
        yes = query(moved, selector)["result"]["structuredContent"]
        assert yes["entity_deltas"] == legacy["entity_deltas"]
        check = yes["observed_comotion"]
        assert check["status"] == "yes" and check["metrics"]["observed_comotion"] == "yes", json.dumps(check, default=str)
        assert len(set(check["metrics"]["observation_ids"])) == 2
        fake = query(moved, {**selector, "entity_id": "fake-id"})["result"]["structuredContent"]
        assert fake["observed_comotion"]["status"] == "unknown"
        assert "error" in query(moved, {**selector, "reference_pose_xyz_m": [0, 0, 0]})
        stationary = ingest(400, 32, 40)
        no = query(stationary, selector)["result"]["structuredContent"]["observed_comotion"]
        assert no["status"] == "no" and no["metrics"]["observed_comotion"] == "no"
        for unmeasured in (ingest(500, 40, 40, full_rotation=False), ingest(None, 40, 40)):
            abstain = query(unmeasured, selector)["result"]["structuredContent"]["observed_comotion"]
            assert abstain["status"] == "unknown"
            assert abstain["reason"] == "synchronized_effector_pose_required", abstain
        assert bridge.held_entities == {}


def test_ik_rerank_publishes_only_selected_cursor_bound_approach(monkeypatch):
    from types import SimpleNamespace

    cursor = {"scene_id": "fixture", "revision": 7}
    old = {"candidate_id": "first", "decision": "clear", "scene_cursor": cursor, "target_xyz_m": [0.9, 0, 0.2]}
    segment = {"candidate_id": "second", "decision": "blocked", "scene_cursor": cursor,
               "start_xyz_m": [0.32, 0, 0.25], "target_xyz_m": [0.32, 0, 0.22]}
    first = {"candidate_id": "first", "pregrasp_xyz_m": [1.2, 0, 0.2], "approach_clearance": old}
    second = {"candidate_id": "second", "pregrasp_xyz_m": [0.33, 0, 0.24], "grasp_xyz_m": [0.33, 0, 0.18]}
    host = SiraCanonicalMcpHost(_FixtureArmDriver())
    def preview(command):
        reachable = all(host.driver._in_bounds(wp["xyz_m"]) for wp in command.payload["waypoints_xyz_m"])
        return ActuatorReceipt(ok=reachable, status="done" if reachable else "limit_refusal")

    monkeypatch.setattr(host.driver, "step_actuators", preview)
    for receipt, expected in [(segment, segment), (None, None), (old, None),
                              ({**segment, "scene_cursor": {**cursor, "revision": 6}}, None)]:
        candidate = dict(second)
        if receipt is not None:
            candidate["approach_clearance"] = receipt
        response = {"cursor": cursor, "candidates": [first, candidate], "approach_clearance": old}
        bridge = SimpleNamespace(query_entity_affordances=lambda *a, **kw: response)
        monkeypatch.setattr(host, "_ensure_es_ingested", lambda: bridge)
        result = host._handle_es_query_affordances({"entity_id": "fixture", "max_candidates": 2})
        chosen = result["best_candidate"]
        assert chosen["ik_feasible"] and chosen["grasp_xyz_m"] == second["grasp_xyz_m"]
        assert result["candidates"][1]["approach_clearance"] == old
        assert result["approach_clearance"] == chosen["approach_clearance"]
        if expected:
            assert result["approach_clearance"] == expected
        else:
            assert result["approach_clearance"]["decision"] == "unknown"


def test_sira_h6d_terminating_membership_guard_fallthrough_controls() -> None:
    """sira-h6d: flow-sensitive fallthrough from terminating membership guards on polymorphic MCP receipts,
    with positive/negative controls for early return vs conditional exit, De Morgan disjunctions,
    alias/variable reassignment, dict mutation, and loop-carried rebinding."""
    from tests.test_sira_zsv_spatial_failure_diagnostics import _SpatialStubBridge

    host = SiraCanonicalMcpHost(_FixtureArmDriver(), es_bridge=_SpatialStubBridge(), include_harness_tools=False)
    tools = host.build_mcp_server().list_tools_dicts()
    allowed = [t["name"] for t in tools]

    def _chk(helper_body: str) -> dict[str, Any]:
        src = (
            "def inspect_receipt(resp, alt, flag):\n"
            + helper_body
            + "\n"
            + "def run_policy(mcp, params):\n"
            + "    a = mcp.es_get_scene_summary(refresh=True)\n"
            + "    b = mcp.es_query_affordances(entity_id='obj')\n"
            + "    return {'a': inspect_receipt(a, a, True), 'b': inspect_receipt(b, a, False)}\n"
        )
        return check_mcp_policy_ast(src, allowed_tools=allowed, entry_fn="run_policy", tools=tools)

    # 1. Positive controls: early return, early raise, De Morgan `not in ... or ...`, else-return, and loop continue
    for label, body in (
        ("early_return", "    if 'reobservation_hint' not in resp:\n        return None\n    return resp['reobservation_hint']"),
        ("early_raise", "    if 'reobservation_hint' not in resp:\n        raise ValueError('missing')\n    return resp.get('reobservation_hint')"),
        ("demorgan_or", "    if flag or 'reobservation_hint' not in resp:\n        return None\n    return resp['reobservation_hint']"),
        ("else_return", "    if 'reobservation_hint' in resp:\n        x = 1\n    else:\n        return None\n    return resp['reobservation_hint']"),
        ("loop_continue", "    for _ in range(2):\n        if 'reobservation_hint' not in resp:\n            continue\n        return resp['reobservation_hint']\n    return None"),
    ):
        res = _chk(body)
        assert res["compliant"] is True, f"positive control `{label}` failed: {res['violations']}"

    # 2. Negative controls: conditional exit, `flag and key not in resp`, reassignment/alias overwrite,
    #    dict pop mutation, guard inside loop leaking after loop, and loop-carried reassignment
    for label, body in (
        ("unguarded", "    return resp.get('reobservation_hint')"),
        ("conditional_exit", "    if 'reobservation_hint' not in resp:\n        if flag:\n            return None\n    return resp['reobservation_hint']"),
        ("and_non_exhaustive", "    if flag and 'reobservation_hint' not in resp:\n        return None\n    return resp['reobservation_hint']"),
        ("non_terminating_if", "    if 'reobservation_hint' not in resp:\n        x = 1\n    return resp['reobservation_hint']"),
        ("reassigned_after_guard", "    if 'reobservation_hint' not in resp:\n        return None\n    resp = alt\n    return resp['reobservation_hint']"),
        ("conditional_reassign_after_guard", "    if 'reobservation_hint' not in resp:\n        return None\n    if flag:\n        resp = alt\n    return resp['reobservation_hint']"),
        ("dict_pop_after_guard", "    if 'reobservation_hint' not in resp:\n        return None\n    resp.pop('reobservation_hint', None)\n    return resp['reobservation_hint']"),
        ("loop_guard_leaks_after_loop", "    for _ in range(2):\n        if 'reobservation_hint' not in resp:\n            break\n    return resp['reobservation_hint']"),
        ("loop_carried_reassignment", "    if 'reobservation_hint' not in resp:\n        return None\n    for _ in range(2):\n        val = resp['reobservation_hint']\n        resp = alt\n    return val"),
    ):
        res = _chk(body)
        assert res["compliant"] is False, f"negative control `{label}` unexpectedly passed preflight!"
        assert any("reobservation_hint" in v for v in res["violations"]), res["violations"]

    # 3. Direct alias reassignment inside a single-function scope
    alias_bad = """\
def run_policy(mcp, params):
    r1 = mcp.es_query_affordances(entity_id="obj")
    r2 = mcp.es_get_scene_summary(refresh=True)
    alias = r1
    if "reobservation_hint" not in alias:
        return {"status": "paused"}
    alias = r2
    return {"hint": alias.get("reobservation_hint")}
"""
    res_alias = check_mcp_policy_ast(alias_bad, allowed_tools=allowed, entry_fn="run_policy", tools=tools)
    assert res_alias["compliant"] is False, f"alias reassignment negative control passed: {res_alias}"
    assert any("reobservation_hint" in v for v in res_alias["violations"]), res_alias["violations"]


def test_sira_tmvc_es_propose_drop_slots_fixed_yaw_lock_schema_and_receipt() -> None:
    """sira-tmvc: es_propose_drop_slots documents item_yaw_rad fixed lock and surfaces fixed_yaw_locked=True on rejection."""
    import math
    import numpy as np
    from sira.evidencescene_bridge import CalibratedRGBDFrame, SiraEvidenceSceneBridge

    # Build calibrated overhead RGB-D view over an empty rectangular bin [0.562..0.837] x [-0.090..0.091] (27.5cm x 18.0cm)
    w, h = 160, 120
    K = np.array([[180.0, 0.0, 80.0], [0.0, 180.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Camera above bin center (0.70, 0.0, 0.70) looking straight down (-Z world = +Z cam)
    T_wc = np.array([
        [1.0, 0.0, 0.0, 0.70],
        [0.0, -1.0, 0.0, 0.00],
        [0.0, 0.0, -1.0, 0.70],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    rgb = np.full((h, w, 3), (170, 165, 160), dtype=np.uint8)
    depth = np.full((h, w), 0.70, dtype=np.float32)
    frame = CalibratedRGBDFrame("cam_top", rgb, depth, K, T_wc, valid_mask=np.ones((h, w), dtype=np.bool_))

    driver = _FixtureArmDriver()
    orig_read = driver.read_raw_sensors
    def _read_with_frame():
        b = orig_read()
        return RawSensorBundle(**{**b.__dict__, "frames": (frame,)})
    driver.read_raw_sensors = _read_with_frame  # type: ignore[method-assign]

    with SiraEvidenceSceneBridge(scene_id="sira_tmvc_yaw_lock") as bridge:
        host = SiraCanonicalMcpHost(driver, es_bridge=bridge)
        client = McpClient(transport="local", local_server=host.build_mcp_server())
        client.rpc("initialize", {})
        _, tools_resp, _ = client.rpc("tools/list", {})
        tools_map = {t["name"]: t for t in (tools_resp["result"]["tools"])}

        # 1. MCP schema explicitly documents fixed-yaw lock vs omit-to-search (<= 200 chars tool description)
        slot_spec = tools_map["es_propose_drop_slots"]
        assert len(slot_spec["description"]) <= 200
        assert "item_yaw_rad" in slot_spec["description"].lower()
        yaw_desc = str((slot_spec["inputSchema"]["properties"]["item_yaw_rad"]).get("description") or "").lower()
        assert "lock" in yaw_desc and "omit" in yaw_desc and "search" in yaw_desc, yaw_desc

        def _call(name: str, arguments: dict) -> dict:
            _, resp, _ = client.rpc("tools/call", {"name": name, "arguments": arguments})
            assert not resp["result"].get("isError"), resp
            return dict(resp["result"]["structuredContent"])

        _call("es_get_scene_summary", {"refresh": True})
        reg = _call("es_register_receptacle", {
            "receptacle_id": "bin_rect", "mode": "container",
            "bounds_xy_m": [0.562, 0.837, -0.090, 0.091], "floor_z_m": 0.0, "rim_z_m": 0.08,
        })
        assert reg["status"] == "ok"

        # 2. Fixed misaligned yaw (pi/2 puts 17.1cm length across 18.0cm narrow axis with 1.5cm wall margin -> exceeds!)
        locked = _call("es_propose_drop_slots", {
            "region_id": "bin_rect",
            "item_footprint_xy_m": [0.171, 0.062],
            "item_yaw_rad": math.pi / 2.0,
        })
        assert locked["decision"] == "full" and locked["slots"] == [], locked
        assert locked["reason"] == "item_footprint_exceeds_receptacle_interior_at_fixed_yaw", locked
        assert locked["metrics"]["fixed_yaw_locked"] is True
        assert locked["metrics"]["fits_with_searched_yaw"] is True

        # 3. Omitting item_yaw_rad searches optimal yaw and finds collision-free interior slots!
        searched = _call("es_propose_drop_slots", {
            "region_id": "bin_rect",
            "item_footprint_xy_m": [0.171, 0.062],
        })
        assert searched["decision"] in ("ok", "ready") and len(searched["slots"]) >= 1, searched
        assert searched["metrics"]["fixed_yaw_locked"] is False


def test_sira_rebk_hardware_approval_non_blocking_uniform_es_envelope_and_compact_catalog() -> None:
    """sira-rebk + uniform es_* envelope + prompt catalog deduplication."""
    import numpy as np
    from sira.evidencescene_bridge import CalibratedRGBDFrame, SiraEvidenceSceneBridge
    from sira.robot_driver import RawSensorBundle

    h, w = 64, 64
    K = np.array([[90.0, 0.0, w / 2.0], [0.0, 90.0, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_wc = np.array([[1.0, 0.0, 0.0, 0.70], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.70], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
    frame = CalibratedRGBDFrame("cam_top", np.full((h, w, 3), 165, dtype=np.uint8), np.full((h, w), 0.70, dtype=np.float32), K, T_wc, valid_mask=np.ones((h, w), dtype=np.bool_))

    driver = _FixtureArmDriver()
    orig_read = driver.read_raw_sensors
    driver.read_raw_sensors = lambda: RawSensorBundle(**{**orig_read().__dict__, "frames": (frame,)})  # type: ignore[method-assign]

    with SiraEvidenceSceneBridge(scene_id="sira_rebk_contract") as bridge:
        host = SiraCanonicalMcpHost(driver, es_bridge=bridge, include_harness_tools=False)
        server = host.build_mcp_server()
        tools = server.list_tools_dicts()
        # 1. ALL 12 es_* tools share uniform {status, decision, cursor, scene_cursor, freshness_status}
        es_tools = [t for t in tools if t["name"].startswith("es_")]
        # 12 geometric/spatial tools plus the two semantic ones (evaluate / find) EvidenceScene asked us to
        # integrate; the catalog stays compact because every entry is a task-neutral Plane-3 passthrough.
        assert len(es_tools) == 14
        for t in es_tools:
            props = set((t.get("outputSchema") or {}).get("properties", {}).keys())
            assert {"status", "decision", "cursor", "scene_cursor", "freshness_status"} <= props, t["name"]
        # 2. Catalog deduplicates repeated affordance candidate schemas & explains hardware_approval
        doc = format_mcp_tools_for_prompt(tools)
        assert "<same_schema_as:best_candidate>" in doc
        assert "Perception disclaimer only (never true)" in doc

        client = McpClient(transport="local", local_server=server)
        client.rpc("initialize", {})

        def _call(name: str, arguments: dict) -> dict:
            _, resp, _ = client.rpc("tools/call", {"name": name, "arguments": arguments})
            assert not resp["result"].get("isError"), resp
            return dict(resp["result"]["structuredContent"])

        _call("es_get_scene_summary", {"refresh": True})
        _call("es_register_receptacle", {"receptacle_id": "tray_ok", "mode": "tray", "bounds_xy_m": [0.55, 0.85, -0.15, 0.15], "floor_z_m": 0.0, "rim_z_m": 0.02})
        # Certified drop slots emit hardware_approval=None (never False, never True)
        ok_slots = _call("es_propose_drop_slots", {"region_id": "tray_ok", "item_footprint_xy_m": [0.06, 0.06]})
        assert ok_slots["decision"] in ("ok", "ready") and len(ok_slots["slots"]) >= 1
        assert ok_slots["hardware_approval"] is None
        # Uncertified / full drop slots fail closed (hardware_approval is not True)
        full_slots = _call("es_propose_drop_slots", {"region_id": "tray_ok", "item_footprint_xy_m": [0.90, 0.90]})
        assert full_slots["decision"] != "ok" and full_slots["hardware_approval"] is not True
        # Relocation verification never emits hardware_approval=False or True
        reloc = _call("es_verify_relocation", {"entity_id": "missing_entity", "region_id": "tray_ok"})
        assert reloc["hardware_approval"] is None and reloc["hardware_approval"] is not True
        # Precision feature & swept clearance populate uniform decision & status
        pf = _call("es_query_precision_feature", {"roi_center_xyz_m": [0.70, 0.0, 0.02], "radius_m": 0.04})
        assert isinstance(pf["decision"], str) and pf["decision"]
        sw = _call("es_check_swept_clearance", {"waypoints": [[0.20, 0.0, 0.20], [0.25, 0.0, 0.20]]})
        assert isinstance(sw["status"], str) and sw["status"]
        # es-3c4 / es-u0z Plane-3 discoverability: shape_descriptors, part_of, mask_confidence, metrics declared on scene summary & observe_roi
        by_name = {t["name"]: t for t in tools}
        ent_props = by_name["es_get_scene_summary"]["outputSchema"]["properties"]["entity_states_3d"]["additionalProperties"]["properties"]
        assert {"shape_descriptors", "part_of", "mask_confidence", "visibility", "metrics"} <= set(ent_props)
        assert "shape_descriptors" in by_name["es_observe_roi"]["outputSchema"]["properties"]
        shape_pol = (
            "def run_policy(mcp, params):\n"
            "    s = mcp.es_get_scene_summary()\n"
            "    roi = mcp.es_observe_roi(camera='cam_top')\n"
            "    sd = roi.get('shape_descriptors')\n"
            "    return {'status': 'completed' if sd is not None or s.get('entity_states_3d') else 'paused_for_operator'}\n"
        )
        assert check_mcp_policy_ast(shape_pol, allowed_tools=[t["name"] for t in tools], entry_fn="run_policy", tools=tools)["compliant"] is True


def test_interprocedural_ast_preflight_catches_closed_schema_misses_across_or_and_extract_best_grasp() -> None:
    """AST preflight preserves closed MCP schemas through BoolOp(Or), extract_best_grasp, and observed_comotion."""
    from tests.test_sira_zsv_spatial_failure_diagnostics import _SpatialStubBridge

    host = SiraCanonicalMcpHost(_FixtureArmDriver(), es_bridge=_SpatialStubBridge(), include_harness_tools=False)
    tools = host.build_mcp_server().list_tools_dicts()
    bad_policy = """\
def run_policy(mcp, params):
    def usable(response):
        return response.get("status") != "unavailable" and response.get("decision") != "unknown" and response.get("freshness_status") != "stale"
    aff = mcp.es_query_affordances(entity_id="bowl")
    cand = robo.guards.extract_best_grasp(aff)
    clearance = cand.get("approach_clearance") or aff.get("approach_clearance") or {}
    prev = mcp.preview_motion(arm="arm", waypoints_xyz_m=[[0.2, 0.0, 0.2]])
    delta = mcp.es_query_scene_delta(before_turn=1, after_turn=1)
    comotion = delta.get("observed_comotion") or {}
    ok = usable(aff) and usable(clearance) and usable(prev) and usable(comotion)
    return {"status": "completed" if ok else "paused_for_operator"}
"""
    chk = check_mcp_policy_ast(bad_policy, allowed_tools=[t["name"] for t in tools], entry_fn="run_policy", tools=tools)
    assert chk["compliant"] is False
    joined = "\n".join(chk["violations"])
    assert "preview_motion" in joined and "decision" in joined
    assert "approach_clearance" in joined and "status" in joined

    guarded = bad_policy.replace(
        'return response.get("status") != "unavailable" and response.get("decision") != "unknown" and response.get("freshness_status") != "stale"',
        'return (not ("status" in response and response.get("status") == "unavailable")) and (not ("decision" in response and response.get("decision") == "unknown")) and (not ("freshness_status" in response and response.get("freshness_status") == "stale"))',
    )
    chk_ok = check_mcp_policy_ast(guarded, allowed_tools=[t["name"] for t in tools], entry_fn="run_policy", tools=tools)
    assert chk_ok["compliant"] is True, chk_ok["violations"]
