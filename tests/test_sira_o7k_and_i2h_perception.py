"""End-to-end Plane 2/3 tests for sira-o7k (RGB-only multiview stereo) and sira-i2h (calibrated ROI/appearance MCP)."""

from __future__ import annotations

import math

import cv2
import numpy as np

from sira.canonical_mcp_host import SiraCanonicalMcpHost
from sira.evidencescene_bridge import CalibratedRGBDFrame, SiraEvidenceSceneBridge
from sira.mcp_protocol import McpClient
from sira.robot_driver import (
    ActuatorCommand,
    ActuatorReceipt,
    EmbodimentSpec,
    RawSensorBundle,
)
from sira.sandbox import check_mcp_policy_ast


def _look_at_opencv(cam_pos, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    c, t, u = np.asarray(cam_pos, float), np.asarray(target, float), np.asarray(up, float)
    z = (t - c) / np.linalg.norm(t - c)
    x = np.cross(z, u)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, np.array([0.0, 1.0, 0.0]))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, c
    return T


def _render_textured_rgb_only_view(camera_id: str, cam_pos, target, boxes, width: int = 160, height: int = 120):
    fx = fy = 165.0
    cx, cy = (width - 1) * 0.5, (height - 1) * 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_wc = _look_at_opencv(cam_pos, target)
    R_wc, o_w = T_wc[:3, :3], T_wc[:3, 3]
    us, vs = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_w = np.stack(((us - cx) / fx, (vs - cy) / fy, np.ones_like(us)), axis=-1).reshape(-1, 3) @ R_wc.T

    n = width * height
    best_t = np.full(n, np.inf, dtype=np.float64)
    best_rgb = np.full((n, 3), 20, dtype=np.uint8)
    best_id = np.full(n, -1, dtype=np.int32)

    def _tex(pts, base, s):
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        p1 = np.sin(s * x + 1.3 * np.cos(s * 0.7 * y)) * np.cos(s * y - 0.9 * np.sin(s * 0.6 * x))
        p2 = np.sin(s * 1.73 * x + s * 1.11 * y + s * 2.1 * z)
        p3 = np.cos(s * 2.41 * y - s * 1.37 * x + s * 1.9 * z)
        d = np.column_stack((42 * p1 + 24 * p2, 36 * p2 - 22 * p3, 38 * p3 + 20 * p1))
        return np.clip(np.asarray(base, float)[None, :] + d, 5, 250).astype(np.uint8)

    dz = dirs_w[:, 2]
    ht = np.where(np.abs(dz) > 1e-8, -o_w[2] / np.where(np.abs(dz) > 1e-8, dz, 1.0), -1.0)
    pt = o_w[None, :] + ht[:, None] * dirs_w
    on_tbl = (ht > 0.05) & (np.abs(pt[:, 0]) <= 0.95) & (np.abs(pt[:, 1]) <= 0.95)
    if np.any(on_tbl):
        idx = np.nonzero(on_tbl)[0]
        best_t[idx] = ht[idx]
        best_rgb[idx] = _tex(pt[idx], (155, 145, 130), 48.0)

    inv_d = np.where(np.abs(dirs_w) > 1e-9, 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1.0), 1e12)
    for bi, box in enumerate(boxes):
        bmin, bmax = np.array(box["bounds"][0::2], float), np.array(box["bounds"][1::2], float)
        t1, t2 = (bmin[None, :] - o_w[None, :]) * inv_d, (bmax[None, :] - o_w[None, :]) * inv_d
        tmin, tmax = np.max(np.minimum(t1, t2), axis=1), np.min(np.maximum(t1, t2), axis=1)
        hit = (tmax >= np.maximum(tmin, 0.05)) & (tmin < best_t)
        if np.any(hit):
            idx = np.nonzero(hit)[0]
            best_t[idx] = tmin[idx]
            best_rgb[idx] = _tex(o_w[None, :] + tmin[idx, None] * dirs_w[idx], box["rgb"], 72.0)
            best_id[idx] = bi

    masks = {box["id"]: (best_id.reshape(height, width) == i) for i, box in enumerate(boxes)}
    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=best_rgb.reshape(height, width, 3),
        depth_m=None,  # RGB-only!
        intrinsics_3x3=K,
        world_from_camera_4x4=T_wc,
        camera_convention="opencv",
    )
    return frame, masks


def test_sira_o7k_bridge_ingests_rgb_only_multiview_frames_and_fails_closed_outside_overlap() -> None:
    """SiraEvidenceSceneBridge.ingest_bundle populates metric depth from >=2 synchronized RGB-only frames (depth_m=None)."""
    from evidencescene import PlaneHint
    from evidencescene.volumetric.graph_types import EntityMaskHint2D

    boxes = [
        {"id": "target_red", "bounds": (-0.05, 0.05, -0.05, 0.05, 0.0, 0.08), "rgb": (210, 45, 45)},
        {"id": "out_of_fov_blue", "bounds": (-0.42, -0.32, -0.05, 0.05, 0.0, 0.08), "rgb": (45, 95, 210)},
    ]
    f_l, masks_l = _render_textured_rgb_only_view("cam_l", (-0.22, -0.52, 0.56), (-0.18, 0.0, 0.04), boxes)
    f_r, masks_r = _render_textured_rgb_only_view("cam_r", (0.08, -0.52, 0.56), (0.16, 0.0, 0.04), boxes)
    assert np.count_nonzero(masks_r["out_of_fov_blue"]) == 0

    with SiraEvidenceSceneBridge(scene_id="sira_o7k_e2e") as bridge:
        ing = bridge.ingest_bundle(
            [f_l, f_r],
            clock_id="sim",
            observation_ns=1_000_000_000,
            stride=1,
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_l", mask_bool_hw=masks_l["target_red"], entity_id_hint="target_red"),
                EntityMaskHint2D(camera_id="cam_r", mask_bool_hw=masks_r["target_red"], entity_id_hint="target_red"),
            ],
        )
        assert ing["status"] == "ok"
        assert "multiview_stereo" in ing
        assert ing["multiview_stereo"]["cam_l"]["valid_fraction"] > 0.20

        states = bridge.get_entity_states()["entity_states_3d"]
        assert "target_red" in states
        c = states["target_red"]["obb"]["center_xyz_m"]
        assert math.dist(c, [0.0, 0.0, 0.04]) < 0.03, f"expected ~[0,0,0.04], got {c}"

        # Out-of-overlap pixel MUST return invalid / uncorroborated (honest unknown)
        ys, xs = np.nonzero(masks_l["out_of_fov_blue"])
        qp = bridge.query_pixels([{"camera_id": "cam_l", "u": int(np.median(xs)), "v": int(np.median(ys))}])
        assert qp["results"][0]["validity"] != "valid"


def test_sira_o7k_bridge_and_mcp_public_ingestion_negative_controls() -> None:
    """Public SiraEvidenceSceneBridge.ingest_bundle and MCP ingestion fail closed on uncorroborated/skewed stereo."""
    from dataclasses import replace as _dc_replace
    from evidencescene import PlaneHint
    from evidencescene.volumetric.graph_types import EntityMaskHint2D
    from evidencescene.perception import FastFoundationStereoEstimator

    boxes = [
        {"id": "target_red", "bounds": (-0.05, 0.05, -0.05, 0.05, 0.0, 0.08), "rgb": (210, 45, 45)},
        {"id": "out_of_fov_blue", "bounds": (-0.42, -0.32, -0.05, 0.05, 0.0, 0.08), "rgb": (45, 95, 210)},
    ]
    f_l, masks_l = _render_textured_rgb_only_view("cam_l", (-0.22, -0.52, 0.56), (-0.18, 0.0, 0.04), boxes)
    f_r, masks_r = _render_textured_rgb_only_view("cam_r", (0.08, -0.52, 0.56), (0.16, 0.0, 0.04), boxes)
    ys_red, xs_red = np.nonzero(masks_l["target_red"])
    u_red, v_red = int(np.median(xs_red)), int(np.median(ys_red))
    hints = [
        EntityMaskHint2D(camera_id="cam_l", mask_bool_hw=masks_l["target_red"], entity_id_hint="target_red"),
        EntityMaskHint2D(camera_id="cam_r", mask_bool_hw=masks_r["target_red"], entity_id_hint="target_red"),
    ]

    neg_cases = [
        # 1. Untimestamped RGB-only frames without bundle observation_ns -> must NOT fabricate sync from wall clock
        ("untimestamped", [f_l, f_r], {}),
        # 2. Partner exclude_mask=True everywhere
        (
            "partner_all_excl",
            [f_l, _dc_replace(f_r, exclude_mask=np.ones(f_r.rgb_u8.shape[:2], dtype=np.bool_))],
            {"clock_id": "sim", "observation_ns": 1_000_000_000},
        ),
        # 3. Partner partial exclude_mask over target_red
        (
            "partner_target_excl",
            [f_l, _dc_replace(f_r, exclude_mask=masks_r["target_red"])],
            {"clock_id": "sim", "observation_ns": 1_000_000_000},
        ),
        # 4. Per-frame +10s skew preserved even when bundle clock_id/observation_ns is supplied
        (
            "partner_skew_10s",
            [
                _dc_replace(f_l, sensor_clock_id="sim", observation_ns=1_000_000_000),
                _dc_replace(f_r, sensor_clock_id="sim", observation_ns=11_000_000_000),
            ],
            {"clock_id": "sim", "observation_ns": 1_000_000_000},
        ),
        # 5. Per-frame clock mismatch preserved even when bundle clock_id is supplied
        (
            "clock_mismatch",
            [
                _dc_replace(f_l, sensor_clock_id="clk_l", observation_ns=1_000_000_000),
                _dc_replace(f_r, sensor_clock_id="clk_r", observation_ns=1_000_000_000),
            ],
            {"clock_id": "sim", "observation_ns": 1_000_000_000},
        ),
        # 6. Partially missing per-frame observation_ns -> partner stays untimestamped
        (
            "partial_missing_obs_ns",
            [
                _dc_replace(f_l, sensor_clock_id="sim", observation_ns=1_000_000_000),
                _dc_replace(f_r, sensor_clock_id="sim", observation_ns=None),
            ],
            {"clock_id": "sim", "observation_ns": 1_000_000_000},
        ),
    ]

    for tag, frames_case, extra_kw in neg_cases:
        with SiraEvidenceSceneBridge(scene_id=f"sira_o7k_neg_{tag}") as bridge:
            ing = bridge.ingest_bundle(
                frames_case,
                stride=1,
                plane_hint=PlaneHint.horizontal(0.0),
                mask_hints=hints,
                **extra_kw,
            )
            assert ing["status"] == "ok"
            if tag != "partner_target_excl":
                assert ing["multiview_stereo"]["cam_l"]["valid_fraction"] == 0.0, f"{tag}: {ing['multiview_stereo']}"
            states = bridge.get_entity_states()["entity_states_3d"]
            assert "target_red" not in states, f"{tag} fabricated target_red: {states}"
            qp = bridge.query_pixels([{"camera_id": "cam_l", "u": u_red, "v": v_red}])
            assert qp["results"][0]["validity"] != "valid", f"{tag} returned valid pixel on uncorroborated target"

    # 7. Rectified neural stereo path through public SiraEvidenceSceneBridge.ingest_bundle
    boxes_s = [{"id": "box", "bounds": (-0.05, 0.05, -0.05, 0.05, 0.0, 0.08), "rgb": (200, 70, 50)}]
    sf_l, sm_l = _render_textured_rgb_only_view("stereo_l", (-0.04, 0.0, 0.60), (-0.04, 0.0, 0.0), boxes_s, width=96, height=64)
    sf_r, sm_r = _render_textured_rgb_only_view("stereo_r", (0.04, 0.0, 0.60), (0.04, 0.0, 0.0), boxes_s, width=96, height=64)
    disp_val = float(sf_l.intrinsics_3x3[0, 0]) * 0.08 / 0.56

    class _MockOrt:
        def run(self, _out, feeds):
            b, _, h, w = feeds["left_image"].shape
            return [np.full((b, 1, h, w), disp_val, dtype=np.float32)]

    est = FastFoundationStereoEstimator(_session=_MockOrt(), check_lr_consistency=True)
    with SiraEvidenceSceneBridge(scene_id="sira_o7k_neural_ok", stereo_estimator=est) as bridge_ok:
        ing_ok = bridge_ok.ingest_bundle(
            [sf_l, sf_r], clock_id="stereo", observation_ns=1_000_000_000, stride=1, plane_hint=PlaneHint.horizontal(0.0)
        )
        assert ing_ok["multiview_stereo"]["stereo_l"]["method"] == "rectified_neural_stereo"
        assert ing_ok["multiview_stereo"]["stereo_l"]["valid_fraction"] > 0.5
    for tag, bad_r in (
        ("neural_excl", _dc_replace(sf_r, exclude_mask=np.ones((64, 96), dtype=np.bool_))),
        ("neural_skew", _dc_replace(sf_r, sensor_clock_id="stereo", observation_ns=11_000_000_000)),
    ):
        sf_l_in = _dc_replace(sf_l, sensor_clock_id="stereo", observation_ns=1_000_000_000) if tag == "neural_skew" else sf_l
        with SiraEvidenceSceneBridge(scene_id=f"sira_o7k_{tag}", stereo_estimator=est) as bridge_bad:
            ing_bad = bridge_bad.ingest_bundle(
                [sf_l_in, bad_r], clock_id="stereo", observation_ns=1_000_000_000, stride=1, plane_hint=PlaneHint.horizontal(0.0)
            )
            assert ing_bad["multiview_stereo"]["stereo_l"]["valid_fraction"] == 0.0, tag
            assert bridge_bad.get_entity_states()["entity_states_3d"] == {}, tag

    # 8. End-to-end public MCP surface (SiraCanonicalMcpHost) fails closed on excluded & skewed RGB-only partners
    class _StubStereoDriver:
        def __init__(self, frames_tuple):
            self._frames = frames_tuple
            self._spec = EmbodimentSpec(
                embodiment_id="stub_o7k_neg",
                arms=("arm0",),
                cameras=tuple(f.camera_id for f in frames_tuple),
                workspace_bounds_m={"x": [-0.6, 0.6], "y": [-0.6, 0.6], "z": [0.0, 0.8]},
            )

        def get_embodiment_spec(self):
            return self._spec

        def read_raw_sensors(self):
            return RawSensorBundle(
                instruction="inspect stereo negative controls",
                step_id=0,
                remaining_steps=10,
                joints_by_arm={"arm0": [0.0] * 6},
                eef_poses_by_arm={"arm0": {"xyz_m": [0.0, 0.0, 0.4]}},
                gripper_widths_by_arm={"arm0": 0.08},
                frames=self._frames,
                sensor_timestamp_ns=1_000_000_000,
                sensor_clock_id="sim",
            )

        def step_actuators(self, cmd):
            return ActuatorReceipt(ok=True, status="done", command_id=cmd.command_id)

        def reset(self, task_id, seed=0):
            return "inspect stereo negative controls"

        def verify_episode(self):
            return {"passed": True, "score": 1.0}

    # Positive MCP control: synchronized unmasked RGB-only pair yields valid 3D back-projection on target_red
    with SiraEvidenceSceneBridge(scene_id="sira_o7k_mcp_ok") as bridge_ok_m:
        host_ok = SiraCanonicalMcpHost(_StubStereoDriver((f_l, f_r)), es_bridge=bridge_ok_m)
        client_ok = McpClient(transport="local", local_server=host_ok.build_mcp_server())
        client_ok.rpc("initialize", {})
        client_ok.rpc("tools/call", {"name": "es_get_scene_summary", "arguments": {"refresh": True}})
        _, p_ok_resp, _ = client_ok.rpc(
            "tools/call",
            {"name": "es_query_pixels", "arguments": {"queries": [{"camera_id": "cam_l", "u": u_red, "v": v_red}]}},
        )
        p_ok = dict((p_ok_resp.get("result") or {})["structuredContent"])
        assert p_ok["results"][0]["validity"] == "valid", p_ok

    for tag, frames_pair in (
        ("mcp_excl", (f_l, _dc_replace(f_r, exclude_mask=np.ones(f_r.rgb_u8.shape[:2], dtype=np.bool_)))),
        (
            "mcp_skew",
            (
                _dc_replace(f_l, sensor_clock_id="sim", observation_ns=1_000_000_000),
                _dc_replace(f_r, sensor_clock_id="sim", observation_ns=11_000_000_000),
            ),
        ),
    ):
        with SiraEvidenceSceneBridge(scene_id=f"sira_o7k_{tag}") as bridge_m:
            host = SiraCanonicalMcpHost(_StubStereoDriver(frames_pair), es_bridge=bridge_m)
            client = McpClient(transport="local", local_server=host.build_mcp_server())
            client.rpc("initialize", {})
            _, s_resp, _ = client.rpc("tools/call", {"name": "es_get_scene_summary", "arguments": {"refresh": True}})
            summary = dict((s_resp.get("result") or {})["structuredContent"])
            assert summary["entity_states_3d"] == {}, f"{tag} fabricated MCP entity: {summary}"
            _, p_resp, _ = client.rpc(
                "tools/call",
                {"name": "es_query_pixels", "arguments": {"queries": [{"camera_id": "cam_l", "u": u_red, "v": v_red}]}},
            )
            p_res = dict((p_resp.get("result") or {})["structuredContent"])
            assert p_res["results"][0]["validity"] != "valid", f"{tag} returned valid MCP pixel: {p_res}"


class _StubCalibratedDriver:
    def __init__(self, frame: CalibratedRGBDFrame) -> None:
        self._frame = frame
        self._spec = EmbodimentSpec(
            embodiment_id="stub_i2h",
            arms=("arm0",),
            cameras=(frame.camera_id,),
            workspace_bounds_m={"x": [-0.6, 0.6], "y": [-0.6, 0.6], "z": [0.0, 0.8]},
        )

    def get_embodiment_spec(self) -> EmbodimentSpec:
        return self._spec

    def read_raw_sensors(self) -> RawSensorBundle:
        return RawSensorBundle(
            instruction="inspect calibrated appearance and surface corners",
            step_id=0,
            remaining_steps=50,
            joints_by_arm={"arm0": [0.0] * 6},
            eef_poses_by_arm={"arm0": {"xyz_m": [0.0, 0.0, 0.4]}},
            gripper_widths_by_arm={"arm0": 0.08},
            frames=(self._frame,),
            sensor_timestamp_ns=1_000_000_000,
            sensor_clock_id="sim",
        )

    def step_actuators(self, cmd: ActuatorCommand) -> ActuatorReceipt:
        return ActuatorReceipt(ok=True, status="done", command_id=cmd.command_id)

    def reset(self, task_id: str, seed: int = 0) -> str:
        return "inspect calibrated appearance and surface corners"

    def verify_episode(self) -> dict:
        return {"passed": True, "score": 1.0}


def test_sira_i2h_mcp_scene_summary_and_observe_roi_contract_and_preflight() -> None:
    """CanonicalMcpHost exposes mean_lab/dominant_color on scene summary and full ROI analysis on es_observe_roi."""
    w, h = 220, 160
    K = np.array([[210.0, 0.0, 110.0], [0.0, 210.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_wc = _look_at_opencv((0.0, 0.0, 0.68), (0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0))
    rgb = np.full((h, w, 3), (185, 180, 170), dtype=np.uint8)
    depth = np.full((h, w), 0.68, dtype=np.float32)
    vm = np.ones((h, w), dtype=np.bool_)

    # Green block entity on table
    rgb[20:70, 20:70] = (40, 180, 55)
    depth[20:70, 20:70] = 0.61
    # Printed label "7" in [135:205, 15:65]
    rgb[15:65, 135:205] = (248, 248, 248)
    cv2.putText(rgb, "7", (158, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (15, 15, 15), 3, cv2.LINE_AA)
    # Diamond cloth corner region in [75:155, 80:155]
    poly = np.array([[115, 84], [148, 116], [115, 148], [82, 116]], dtype=np.int32)
    cv2.fillPoly(rgb, [poly], (215, 42, 38))
    cm = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(cm, [poly], 1)
    depth[cm > 0] = 0.65
    # Occluded region in [165:215, 100:155]
    vm[100:155, 165:215] = False
    depth[100:155, 165:215] = 0.0

    frame = CalibratedRGBDFrame("cam_top", rgb, depth, K, T_wc, valid_mask=vm)
    driver = _StubCalibratedDriver(frame)
    with SiraEvidenceSceneBridge(scene_id="sira_i2h_mcp") as bridge:
        host = SiraCanonicalMcpHost(driver, es_bridge=bridge)
        client = McpClient(transport="local", local_server=host.build_mcp_server())
        client.rpc("initialize", {})
        _, tools_resp, _ = client.rpc("tools/list", {})
        tools = list((tools_resp.get("result") or {}).get("tools") or [])

        def _call(name: str, arguments: dict) -> dict:
            _, resp, _ = client.rpc("tools/call", {"name": name, "arguments": arguments})
            res = resp.get("result") or {}
            assert not res.get("isError"), resp
            return dict(res["structuredContent"])

        # 1. MCP es_get_scene_summary exposes mean_lab & dominant_color
        summary = _call("es_get_scene_summary", {"refresh": True})
        assert summary["status"] == "ok"
        assert len(summary["entity_states_3d"]) >= 1
        colors = {st["dominant_color"] for st in summary["entity_states_3d"].values()}
        assert "green" in colors or "red" in colors
        assert all(isinstance(st["mean_lab"], list) and len(st["mean_lab"]) == 3 for st in summary["entity_states_3d"].values())

        # 2. MCP es_observe_roi: appearance + reference similarity + cloth corners + printed symbol
        roi_green = _call("es_observe_roi", {
            "camera": "cam_top", "bbox_px": [22, 22, 68, 68],
            "reference_rgb_patch": [40, 180, 55],
        })
        assert roi_green["observability"] == "verified"
        assert roi_green["dominant_color"] == "green"
        assert roi_green["reference_similarity"]["status"] == "verified"
        assert roi_green["reference_similarity"]["score"] > 0.90

        roi_cloth = _call("es_observe_roi", {"camera": "cam_top", "bbox_px": [75, 78, 155, 154]})
        assert roi_cloth["keypoints_status"] == "verified"
        assert len(roi_cloth["surface_keypoints_3d_m"]) >= 4

        roi_sym = _call("es_observe_roi", {"camera": "cam_top", "bbox_px": [135, 15, 205, 65], "read_symbols": True})
        assert roi_sym["symbol_readout"]["status"] == "verified"
        assert roi_sym["symbol_readout"]["text"] == "7"

        # 3. Fail-closed occluded ROI over MCP
        roi_occ = _call("es_observe_roi", {
            "camera": "cam_top", "bbox_px": [168, 102, 212, 152],
            "reference_rgb_patch": [40, 180, 55], "read_symbols": True,
        })
        assert roi_occ["observability"] == "unknown"
        assert roi_occ["dominant_color"] == "unknown"
        assert roi_occ["surface_keypoints_3d_m"] == []
        assert roi_occ["reference_similarity"]["status"] == "unknown"
        assert roi_occ["symbol_readout"]["status"] == "unknown"

        # 4. AST preflight accepts legitimate reads of the new closed es_observe_roi & es_get_scene_summary keys
        policy_src = '''
def run_policy(mcp, params):
    s = mcp.es_get_scene_summary(refresh=True)
    col = None
    lab = None
    for eid, ent in (s.get("entity_states_3d") or {}).items():
        col = ent.get("dominant_color")
        lab = ent.get("mean_lab")
    r = mcp.es_observe_roi(camera="cam_top", bbox_px=[135, 15, 205, 65], read_symbols=True)
    if r.get("observability") == "unknown":
        return {"status": "paused_for_operator", "summary": "roi_unknown"}
    kps = r.get("surface_keypoints_3d_m")
    sym = r.get("symbol_readout")
    sim = r.get("reference_similarity")
    return {"status": "completed", "summary": str(r.get("dominant_color")) + str(bool(kps or sym or sim or col or lab))}
'''
        res = check_mcp_policy_ast(policy_src, allowed_tools={t["name"] for t in tools}, tools=tools)
        assert res["compliant"], res["violations"]
        bad_src = '''
def run_policy(mcp, params):
    r = mcp.es_observe_roi(camera="cam_top")
    return {"status": "completed", "summary": str(r.get("hallucinated_key"))}
'''
        bad = check_mcp_policy_ast(bad_src, allowed_tools={t["name"] for t in tools}, tools=tools)
        assert not bad["compliant"]
