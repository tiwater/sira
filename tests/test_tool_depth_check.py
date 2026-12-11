"""Unit, fault-injection, and recorded-artifact parity tests for sira.tool_depth_check."""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
import struct
import sys

import pytest

_ROBOCOLISEUM_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "robocoliseum"
if str(_ROBOCOLISEUM_DIR) not in sys.path:
    sys.path.insert(0, str(_ROBOCOLISEUM_DIR))

from sira.evidencescene_bridge import CalibratedRGBDFrame, SiraEvidenceSceneBridge
from sira.kinematics_helpers import should_abort_empty_grasp_before_lift
from sira.manipulation_contract import triangulate_two_rays_3d
from tool_depth_check import (
    CalibratedDepthView,
    distort_normalized,
    project_point_to_view,
    sample_depth_patch_in_view,
    undistort_normalized,
    validate_calibrated_rgbd_view,
)


def _const_depth_u16(width: int, height: int, depth_mm: int) -> bytes:
    return struct.pack("<H", depth_mm) * (width * height)


def _make_payload(
    *,
    width: int = 80,
    height: int = 60,
    depth_mm: int = 500,
    cam_pos: tuple[float, float, float] = (0.0, 0.0, 0.5),
    snapshot_id: str = "snap-001",
    depth_snapshot_id: str | None = None,
    available: bool = True,
    rgb_depth_aligned: bool = True,
    pose_checked: bool = True,
    distortion: list[float] | None = None,
) -> tuple[dict, dict]:
    # Camera looking straight down (-Z in base_link): +x_cam = +x_base, +y_cam = -y_base, +z_cam = -z_base
    T = [
        [1.0, 0.0, 0.0, cam_pos[0]],
        [0.0, -1.0, 0.0, cam_pos[1]],
        [0.0, 0.0, -1.0, cam_pos[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]
    rgb = {
        "encoding": "JPEG",
        "width": width,
        "height": height,
        "snapshot_id": snapshot_id,
        "calibration": {
            "available": available,
            "snapshot_id": snapshot_id,
            "model": "opencv_pinhole",
            "width": width,
            "height": height,
            "fx": 100.0,
            "fy": 100.0,
            "cx": width / 2.0,
            "cy": height / 2.0,
            "distortion": distortion if distortion is not None else [0.0, 0.0, 0.0, 0.0],
            "frame": "base_link",
            "optical_to_frame": T,
            "depth_kind": "distance_to_image_plane",
            "depth_scale_m": 0.001,
            "rgb_depth_aligned": rgb_depth_aligned,
            "pose_checked_against_render": pose_checked,
        },
    }
    dep = {
        "encoding": "RAW_UINT16",
        "width": width,
        "height": height,
        "snapshot_id": snapshot_id if depth_snapshot_id is None else depth_snapshot_id,
        "image_data": _const_depth_u16(width, height, depth_mm),
    }
    return rgb, dep


def test_brown_conrady_distortion_roundtrip():
    coeffs = (-0.12, 0.03, 0.002, -0.0015, -0.005, 0.01, -0.002, 0.0005)
    for x, y in ((0.0, 0.0), (0.25, -0.18), (-0.4, 0.35), (0.5, 0.2)):
        xd, yd = distort_normalized(x, y, coeffs)
        xr, yr = undistort_normalized(xd, yd, coeffs)
        assert math.isclose(xr, x, abs_tol=1e-10)
        assert math.isclose(yr, y, abs_tol=1e-10)


def test_validate_calibrated_rgbd_view_rejects_faults():
    rgb, dep = _make_payload()
    view, meta = validate_calibrated_rgbd_view("hand_right", rgb, dep, require_pose_checked=True, camera_role="wrist")
    assert view is not None
    assert meta["available"] is True

    # Snapshot mismatch between RGB and depth
    rgb_bad, dep_bad = _make_payload(snapshot_id="s1", depth_snapshot_id="s2")
    v, m = validate_calibrated_rgbd_view("head", rgb_bad, dep_bad)
    assert v is None and "snapshot_id_mismatch" in m["reason"]

    # Cross-camera snapshot skew
    v, m = validate_calibrated_rgbd_view("head", rgb, dep, expected_snapshot_id="other-snap")
    assert v is None and "cross_camera_snapshot_id_skew" in m["reason"]

    # Calibration unavailable
    rgb_u, dep_u = _make_payload(available=False)
    v, m = validate_calibrated_rgbd_view("head", rgb_u, dep_u)
    assert v is None and m["status"] == "unavailable"

    # Unaligned RGB-D
    rgb_na, dep_na = _make_payload(rgb_depth_aligned=False)
    v, m = validate_calibrated_rgbd_view("head", rgb_na, dep_na)
    assert v is None and "not_aligned" in m["reason"]

    # Pose not checked against render
    rgb_np, dep_np = _make_payload(pose_checked=False)
    v, m = validate_calibrated_rgbd_view("head", rgb_np, dep_np)
    assert v is None and "pose_not_checked" in m["reason"]

    # Non-orthonormal extrinsics
    rgb_rot, dep_rot = _make_payload()
    rgb_rot["calibration"]["optical_to_frame"][0][0] = 2.0
    v, m = validate_calibrated_rgbd_view("head", rgb_rot, dep_rot)
    assert v is None and "not orthonormal" in m["reason"]


def _view_to_es_frame(view: CalibratedDepthView) -> CalibratedRGBDFrame:
    import numpy as np

    depth_m = np.frombuffer(view.depth_u16, dtype="<u2").reshape(view.height, view.width).astype(np.float32) * float(
        view.depth_scale_m
    )
    rgb = np.full((view.height, view.width, 3), 128, dtype=np.uint8)
    K = np.array([[view.fx, 0.0, view.cx], [0.0, view.fy, view.cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = np.asarray(view.optical_to_frame, dtype=np.float64).reshape(4, 4)
    return CalibratedRGBDFrame(
        camera_id=view.camera_id,
        rgb_u8=rgb,
        depth_m=depth_m,
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        mount=view.camera_role or view.camera_id,
        distortion_coeffs=tuple(view.distortion),
        already_rectified=bool(view.already_rectified),
    )


def test_evidencescene_tip_clearance_and_empty_grasp_guard():
    # Wrist camera at z=0.20 looking down; tool center at z=0.10 (expected depth = 0.10 m).
    # Surface at z=-0.02 (measured depth = 0.22 m) => +0.12 m free-space gap via EvidenceScene native API.
    rgb_w, dep_w = _make_payload(cam_pos=(0.30, -0.15, 0.20), depth_mm=220)
    wrist, _ = validate_calibrated_rgbd_view("hand_right", rgb_w, dep_w, camera_role="wrist")
    rgb_h, dep_h = _make_payload(cam_pos=(0.30, -0.15, 0.60), depth_mm=620)
    head, _ = validate_calibrated_rgbd_view("head", rgb_h, dep_h, camera_role="head")
    assert wrist is not None and head is not None

    br = SiraEvidenceSceneBridge(scene_id="test_tip_clear", frame_id="base_link")
    assert br.available
    br.ingest_bundle([_view_to_es_frame(head), _view_to_es_frame(wrist)], turn=0, enable_entity_graph=False, enable_clearance_field=False, run_tracking=False)
    res = br.verify_tool_tip_clearance((0.30, -0.15, 0.10), camera_ids=["head", "hand_right"], prefer_camera_roles=("wrist",))
    assert res.get("state") == "observed_free", res
    assert res.get("primary_camera") == "hand_right", res
    assert math.isclose(float(res["ray_gap_m"]), 0.12, abs_tol=5e-3)

    # Surface right at tool center (depth = 105 mm => +0.005 m gap) => occupied.
    rgb_w2, dep_w2 = _make_payload(cam_pos=(0.30, -0.15, 0.20), depth_mm=105, snapshot_id="s2")
    wrist2, _ = validate_calibrated_rgbd_view("hand_right", rgb_w2, dep_w2, camera_role="wrist")
    assert wrist2 is not None
    br.ingest_bundle([_view_to_es_frame(wrist2)], turn=1, enable_entity_graph=False, enable_clearance_field=False, run_tracking=False)
    res_ok = br.verify_tool_tip_clearance((0.30, -0.15, 0.10), camera_ids=["hand_right"], prefer_camera_roles=("wrist",))
    assert res_ok.get("state") == "occupied", res_ok

    # Core empty-grasp early-abort guard (sira.kinematics_helpers)
    empty = should_abort_empty_grasp_before_lift(closed_width_m=0.001, open_width_m=0.085, tip_clearance_state="free_space_gap")
    assert empty["abort_before_lift"] is True, empty
    held = should_abort_empty_grasp_before_lift(closed_width_m=0.032, open_width_m=0.085, tip_clearance_state="surface_at_tool_center")
    assert held["abort_before_lift"] is False, held


def test_evidencescene_lift_evacuation_confirmed_and_left_behind():
    ref = (0.30, -0.15, -0.12)
    rgb_pre, dep_pre = _make_payload(cam_pos=(0.30, -0.15, 0.60), depth_mm=720, snapshot_id="pre")
    v_pre, _ = validate_calibrated_rgbd_view("head", rgb_pre, dep_pre, camera_role="head")
    rgb_evac, dep_evac = _make_payload(cam_pos=(0.30, -0.15, 0.60), depth_mm=820, snapshot_id="post")
    v_evac, _ = validate_calibrated_rgbd_view("head", rgb_evac, dep_evac, camera_role="head")
    rgb_stay, dep_stay = _make_payload(cam_pos=(0.30, -0.15, 0.60), depth_mm=722, snapshot_id="post2")
    v_stay, _ = validate_calibrated_rgbd_view("head", rgb_stay, dep_stay, camera_role="head")
    assert v_pre is not None and v_evac is not None and v_stay is not None

    br = SiraEvidenceSceneBridge(scene_id="test_lift_evac", frame_id="base_link")
    r0 = br.ingest_bundle([_view_to_es_frame(v_pre)], turn=0, enable_entity_graph=False, enable_clearance_field=False, run_tracking=False)
    cur0 = r0["cursor"]
    br.ingest_bundle([_view_to_es_frame(v_evac)], turn=1, enable_entity_graph=False, enable_clearance_field=False, run_tracking=False)
    evac = br.verify_lift_evacuation(ref, before_cursor=cur0, camera_ids=["head"])
    assert evac.get("state") == "observed_free", evac

    br.ingest_bundle([_view_to_es_frame(v_stay)], turn=2, enable_entity_graph=False, enable_clearance_field=False, run_tracking=False)
    stay = br.verify_lift_evacuation(ref, before_cursor=cur0, camera_ids=["head"])
    assert stay.get("state") == "occupied", stay


def test_recorded_arx_before_first_close_auto_verifies_11cm_gap():
    msgpack = pytest.importorskip("msgpack")
    root = Path(__file__).resolve().parents[1] / "tests/fixtures/robocoliseum-arx-blind-start/paired-cli/results-20261206"
    replay_dir = root / "astra62-baseline-rgbd-replay"
    obs_path = replay_dir / "before-first-close.msgpack.gz"
    sensor_path = replay_dir / "sensor-check.json"
    desc_path = root / "astra62-tool-frames/robot-description.json"
    if not (obs_path.is_file() and sensor_path.is_file() and desc_path.is_file()):
        pytest.skip("recorded 20261206 ARX replay fixture not present")

    obs = msgpack.unpackb(gzip.decompress(obs_path.read_bytes()), raw=False)
    sensor_ref = json.loads(sensor_path.read_text())
    desc_manifest = json.loads(desc_path.read_text())

    # Compute URDF gripper center purely from recorded flange pose + manifest fixed transform.
    flange = obs["states"]["end_pose"]["base_link"]["right_arm"]
    t_local = desc_manifest["extra"]["tool_frames"]["right_arm"]["translation_m"]
    qx, qy, qz, qw = flange["orientation"]
    # Rotate t_local by flange quaternion (pure stdlib)
    rx = (1 - 2 * (qy * qy + qz * qz)) * t_local[0] + 2 * (qx * qy - qz * qw) * t_local[1] + 2 * (qx * qz + qy * qw) * t_local[2]
    ry = 2 * (qx * qy + qz * qw) * t_local[0] + (1 - 2 * (qx * qx + qz * qz)) * t_local[1] + 2 * (qy * qz - qx * qw) * t_local[2]
    rz = 2 * (qx * qz - qy * qw) * t_local[0] + 2 * (qy * qz + qx * qw) * t_local[1] + (1 - 2 * (qx * qx + qy * qy)) * t_local[2]
    tc = [flange["position"][0] + rx, flange["position"][1] + ry, flange["position"][2] + rz]
    ref_tc = sensor_ref["frames"][3]["right_center_m"]
    for a, b in zip(tc, ref_tc):
        assert math.isclose(a, b, abs_tol=1e-7)

    v_head, m_head = validate_calibrated_rgbd_view(
        "head", obs["images"]["head"], obs["images"]["head_depth"], require_pose_checked=True, camera_role="head"
    )
    v_wrist, m_wrist = validate_calibrated_rgbd_view(
        "hand_right",
        obs["images"]["hand_right"],
        obs["images"]["hand_right_depth"],
        expected_snapshot_id=m_head["snapshot_id"],
        require_pose_checked=True,
        camera_role="wrist",
    )
    assert v_head is not None and v_wrist is not None

    # 1. Exact parity against offline OpenCV manual sample in sensor-check.json (< 0.5 mm).
    s_head = sample_depth_patch_in_view(v_head, 419, 374, patch_radius=2, input_is_rectified=True)
    s_wrist = sample_depth_patch_in_view(v_wrist, 327, 300, patch_radius=2, input_is_rectified=True)
    assert s_head["valid"] and s_wrist["valid"]
    for got, ref in zip(s_head["surface_xyz_m"], sensor_ref["before_first_close"]["views"]["head"]["handle_surface_m"]):
        assert math.isclose(got, ref, abs_tol=5e-4)
    for got, ref in zip(s_wrist["surface_xyz_m"], sensor_ref["before_first_close"]["views"]["hand_right"]["handle_surface_m"]):
        assert math.isclose(got, ref, abs_tol=5e-4)

    tri = triangulate_two_rays_3d(
        s_head["ray_origin_m"], s_head["ray_dir_unit"], s_wrist["ray_origin_m"], s_wrist["ray_dir_unit"]
    )
    assert tri["valid"] is True
    assert tri["skew_distance_m"] < 0.001

    # 2. Automatic zero-annotation tool-center depth check via EvidenceScene native API reproduces ~11-12 cm free-space gap.
    br = SiraEvidenceSceneBridge(scene_id="arx_recorded_parity", frame_id="base_link")
    assert br.available
    br.ingest_bundle(
        [_view_to_es_frame(v_head), _view_to_es_frame(v_wrist)],
        turn=0,
        enable_entity_graph=False,
        enable_clearance_field=False,
        run_tracking=False,
    )
    auto = br.verify_tool_tip_clearance(tc, camera_ids=["head", "hand_right"], prefer_camera_roles=("wrist",))
    assert auto["state"] == "observed_free", auto
    assert auto["primary_camera"] == "hand_right"
    assert 0.110 <= float(auto["ray_gap_m"]) <= 0.125, auto
