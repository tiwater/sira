"""Unit & fault-injection tests for SIRA + EvidenceScene 3.5.0 RoboColiseum ARX integration."""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import pytest
from scipy.spatial.transform import Rotation as R

from benchmarks.robocoliseum_arx_bench import (
    ARX_SIRA_MCP_POLICY_SOURCE,
    ArxEvidenceScenePerceptionOwner,
    arx_forward_kinematics,
    solve_arx_ik,
    solve_cup_grasp_and_rack_hang_plan,
)
from sira.attribution import classify_mcp_execution
from sira.mcp_protocol import McpClient, McpServer, McpToolSpec
from sira.sandbox import GovernedMcpProxy, check_mcp_policy_ast, execute_sandboxed_python


def _encode_jpeg_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _synthetic_corobot_payload(*, snapshot_id: str = "snap_ok_1", mismatch_depth_id: bool = False, cal_available: bool = True) -> dict[str, Any]:
    h, w = 120, 160
    rgb = np.full((h, w, 3), 160, dtype=np.uint8)
    dep_u16 = np.full((h, w), 822, dtype=np.uint16)
    T_head = [
        [0.0, -0.891, 0.454, 0.10],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -0.454, -0.891, 0.60],
        [0.0, 0.0, 0.0, 1.0],
    ]
    cal = {
        "available": cal_available,
        "snapshot_id": snapshot_id,
        "width": w,
        "height": h,
        "fx": 115.0,
        "fy": 154.0,
        "cx": 80.0,
        "cy": 60.0,
        "frame": "base_link",
        "units": "m",
        "optical_to_frame": T_head,
        "depth_scale_m": 0.001,
        "rgb_depth_aligned": cal_available,
    }
    images: dict[str, Any] = {}
    for idx, cam in enumerate(("head", "hand_left", "hand_right")):
        images[cam] = {
            "encoding": "JPEG",
            "width": w,
            "height": h,
            "image_data": _encode_jpeg_bytes(rgb),
            "calibration": dict(cal),
            "snapshot_id": snapshot_id,
        }
        d_sid = "mismatched_old_frame" if (mismatch_depth_id and idx == 0) else snapshot_id
        images[f"{cam}_depth"] = {
            "encoding": "RAW_UINT16",
            "width": w,
            "height": h,
            "image_data": dep_u16.tobytes(),
            "snapshot_id": d_sid,
        }
    return {
        "robot_type": "arx_sim",
        "ee_type": "arx_gripper",
        "prompt": "Pick up the cup by its handle and hook it onto the cup rack",
        "episode_idx": 0,
        "episode_done": False,
        "timestamps": {"head": 100_000_000, "states": 100_000_000},
        "images": images,
        "states": {
            "arm_joint_states": [0.0, 0.96, 0.85, -0.58, 0.0, 0.0] * 2,
            "gripper_states": [-3.5, -3.5],
            "end_pose": {
                "base_link": {
                    "left_arm": {"position": [0.1767, 0.25, 0.2461], "orientation": [0.002, 0.3365, -0.0009, 0.9417]},
                    "right_arm": {"position": [0.1767, -0.25, 0.2461], "orientation": [0.002, 0.3365, -0.0006, 0.9417]},
                }
            },
        },
    }


def test_arx_urdf_fk_and_ik_roundtrip_submillimeter() -> None:
    q_home = [-0.00016188, 0.95912266, 0.85301739, -0.58037072, 0.00012405, 0.00432177]
    T_l = arx_forward_kinematics(q_home, arm="left")
    assert np.allclose(T_l[:3, 3], [0.17673, 0.24997, 0.24608], atol=2e-4)
    q_sol, pos_err_mm, rot_err_deg = solve_arx_ik(T_l[:3, 3], T_l[:3, :3], arm="left")
    assert pos_err_mm < 0.2
    assert rot_err_deg < 0.2


def test_perception_owner_rejects_mismatched_snapshot_id_and_missing_calibration() -> None:
    owner = ArxEvidenceScenePerceptionOwner("test_arx_sync")
    bad_sync = owner.ingest_corobot_payload(_synthetic_corobot_payload(mismatch_depth_id=True))
    assert bad_sync["status"] == "unavailable_evidence"
    assert "snapshot_id mismatch" in bad_sync["detail"]

    no_cal = owner.ingest_corobot_payload(_synthetic_corobot_payload(cal_available=False))
    assert no_cal["status"] == "unavailable_evidence"
    assert "calibration unavailable" in no_cal["detail"]


def test_grasp_and_hang_planner_produces_collision_free_ik_verified_plan() -> None:
    scene = {
        "status": "ok",
        "table_z_m": -0.2217,
        "cup": {
            "center_xy_m": [0.34, -0.19],
            "rim_radius_m": 0.033,
            "z_top_m": -0.117,
            "handle_azimuth_rad": -0.65,
            "handle_grasp_xyz_m": [0.378, -0.219, -0.148],
        },
        "cup_rack": {
            "pole_xy_m": [0.314, 0.018],
            "z_pole_top_m": 0.133,
            "pegs": [
                {"peg_id": "peg_0", "base_xyz_m": [0.322, 0.045, 0.079], "tip_xyz_m": [0.328, 0.087, 0.090], "axis_unit_xyz": [0.14, 0.96, 0.24]},
                {"peg_id": "peg_1", "base_xyz_m": [0.315, -0.009, 0.079], "tip_xyz_m": [0.311, -0.050, 0.088], "axis_unit_xyz": [-0.09, -0.97, 0.22]},
            ],
        },
    }
    q_home = [0.0, 0.96, 0.85, -0.58, 0.0, 0.0]
    plan = solve_cup_grasp_and_rack_hang_plan(scene, left_q6=q_home, right_q6=q_home)
    assert plan["status"] == "ok"
    assert plan["active_arm"] == "right"
    assert plan["pole_clearance_m"] >= 0.032
    for key in ("pre_grasp", "grasp", "lift", "bridge", "pre_hang", "on_peg", "retract"):
        pose7 = plan["poses_base_link"][key]
        assert len(pose7) == 7
        assert np.isclose(np.linalg.norm(pose7[3:7]), 1.0, atol=1e-4)


def test_arx_sira_policy_abstains_on_empty_grasp_and_reconciles_hard_abort(tmp_path: Path) -> None:
    tool_names = [
        "observe_scene",
        "check_arm_ik",
        "move_arm_guarded",
        "move_arm_via_bridge",
        "set_gripper",
        "verify_contact",
        "query_command_status",
        "hold_pose",
    ]
    ast_res = check_mcp_policy_ast(ARX_SIRA_MCP_POLICY_SOURCE, allowed_tools=tool_names, entry_fn="run_policy")
    assert ast_res["compliant"] is True, f"AST issues: {ast_res}"

    q_home = [0.0, 0.96, 0.85, -0.58, 0.0, 0.0]
    scene_obs = {
        "status": "ok",
        "cursor": {"scene_id": "s", "epoch": 0, "revision": 1},
        "table_z_m": -0.2217,
        "cup": {
            "center_xy_m": [0.34, -0.19],
            "rim_radius_m": 0.033,
            "z_top_m": -0.117,
            "height_m": 0.105,
            "handle_azimuth_rad": -0.65,
            "handle_grasp_xyz_m": [0.378, -0.219, -0.148],
        },
        "cup_rack": {
            "pole_xy_m": [0.314, 0.018],
            "z_pole_top_m": 0.133,
            "pegs": [
                {"peg_id": "peg_0", "base_xyz_m": [0.322, 0.045, 0.079], "tip_xyz_m": [0.328, 0.087, 0.090], "axis_unit_xyz": [0.14, 0.96, 0.24]},
                {"peg_id": "peg_1", "base_xyz_m": [0.315, -0.009, 0.079], "tip_xyz_m": [0.311, -0.050, 0.088], "axis_unit_xyz": [-0.09, -0.97, 0.22]},
            ],
        },
        "robot_state": {
            "left_joints": list(q_home),
            "right_joints": list(q_home),
        },
    }

    def _mock_check_ik(args: dict[str, Any]) -> dict[str, Any]:
        arm = str(args["arm"])
        if args.get("joints") is not None:
            T_fk = arx_forward_kinematics(args["joints"], arm=arm)
            q_xyzw = R.from_matrix(T_fk[:3, :3]).as_quat()
            if q_xyzw[3] < 0.0:
                q_xyzw = -q_xyzw
            return {"status": "ok", "fk_pose": list(T_fk[:3, 3]) + list(q_xyzw)}
        seeds_list = args.get("seed_joints_list")
        default_seed = np.asarray(args.get("seed_joints") or q_home, dtype=np.float64)
        out = []
        for idx_p, p7 in enumerate(args.get("poses") or []):
            s_i = np.asarray(seeds_list[idx_p], dtype=np.float64) if (seeds_list and idx_p < len(seeds_list)) else default_seed
            qs, pe, re = solve_arx_ik(np.asarray(p7[:3], dtype=np.float64), R.from_quat(p7[3:7]).as_matrix(), arm=arm, q_seed=s_i)
            out.append({"reachable": bool(pe <= 2.5 and re <= 2.5), "pos_err_mm": round(pe, 4), "rot_err_deg": round(re, 4), "joints": list(qs)})
        return {"status": "ok", "results": out}

    # Fault case 1: Hard contact guard abort on descent -> policy calls query_command_status before halting
    queried: list[str] = []
    srv = McpServer("arx-fault-test")
    srv.register_tool(McpToolSpec("observe_scene", "", {"type": "object"}, read_only=True, idempotent=True), lambda _: scene_obs)
    srv.register_tool(McpToolSpec("check_arm_ik", "", {"type": "object"}, read_only=True, idempotent=True), _mock_check_ik)
    srv.register_tool(
        McpToolSpec("move_arm_guarded", "", {"type": "object"}, read_only=False, idempotent=True, destructive=False),
        lambda a: {"status": "hard_guard_aborted", "requires_reconciliation": True, "contact_receipt": {"post_stop_state": "hard_guard_aborted", "halt_reason": "jam"}}
        if a.get("command_id") == "arx-grasp-descend"
        else {"status": "ok", "contact_receipt": {"post_stop_state": "free_space"}},
    )
    srv.register_tool(McpToolSpec("move_arm_via_bridge", "", {"type": "object"}, read_only=False, idempotent=True, destructive=False), lambda _: {"status": "ok"})
    srv.register_tool(McpToolSpec("set_gripper", "", {"type": "object"}, read_only=False, idempotent=True, destructive=False), lambda _: {"status": "ok", "opening_readback": 0.0})
    srv.register_tool(McpToolSpec("verify_contact", "", {"type": "object"}, read_only=True, idempotent=True), lambda _: {"verdict": "expected_surface_contact", "consistent": True})
    srv.register_tool(McpToolSpec("query_command_status", "", {"type": "object"}, read_only=True, idempotent=True), lambda a: (queried.append(str(a["command_id"])) or {"command_id": str(a["command_id"]), "found": True, "ledger_state": "partial_halt"}))
    srv.register_tool(McpToolSpec("hold_pose", "", {"type": "object"}, read_only=False, idempotent=True), lambda _: {"status": "ok", "episode_done": True})

    cli = McpClient(transport="local", local_server=srv)
    tools = (cli.rpc("tools/list", {})[1].get("result") or {}).get("tools") or []
    proxy = GovernedMcpProxy(cli, tools, journal_path=tmp_path / "f1.db", run_tag="f1")
    ret, err = execute_sandboxed_python(ARX_SIRA_MCP_POLICY_SOURCE, proxy, entry_fn="run_policy", params={})
    assert err is None, f"Runtime error: {err}"
    assert ret["status"] == "reconciled_halt"
    assert queried == ["arx-grasp-descend"]
    attr = classify_mcp_execution(ast_check=ast_res, proxy=proxy, verify_result={"passed": False}, runtime_error=err)
    assert attr["layer"] == "control"
    assert attr["code"] == "hard_contact_guard_aborted"
