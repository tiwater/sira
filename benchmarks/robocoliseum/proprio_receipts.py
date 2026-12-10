"""Proprioceptive action receipts, URDF 3D robot capsules, and thin RoboColiseum adapter onto `SiraEvidenceSceneBridge`.

Producer & State Ownership (`AGENTS.md`):
  - Proprioceptive receipts derive strictly from formal robot joint/gripper/flange readbacks
    and robot URDF forward kinematics (never claiming contact truth from encoder position alone).
  - All EvidenceScene 4.0+ perception state (Pillars 1-5: entity graph, swept clearance,
    bimodal precision geometry/mating, Schur-gated VO, 4D tracking, local ROI change,
    and pure-geometry 2D projection) is owned exclusively by SIRA's unified
    `sira.evidencescene_bridge.SiraEvidenceSceneBridge` (zero local shadow caches).
  - Measured URDF arm links + palm housings are passed natively as 3D `robot_link_capsules_world`
    into BOTH `ingest_bundle` and `check_swept_clearance` (stopping strictly behind the finger
    cavity so the open pinch pocket stays 100% unobstructed for Pillar 3 precision queries and
    held-object binding), complemented by slim 2D masks only for head VO feature hygiene and
    wrist lateral jaw rails / lens bezels.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

from sira.evidencescene_bridge import CalibratedRGBDFrame, SiraEvidenceSceneBridge
from tool_depth_check import CalibratedDepthView, project_point_to_view

from embodiments import EmbodimentSpec, assess_wuji_finger_contact
from urdf_kinematics import GenericUrdfKinematics


def assess_grasp_outcome(
    embodiment: EmbodimentSpec,
    *,
    arm: str,
    commanded_opening: float,
    measured_opening: float,
    held_rows: int,
    preset: str = "wrap",
    commanded_effector_vec: Sequence[float] | None = None,
    measured_effector_vec: Sequence[float] | None = None,
    held_effector_vec: Sequence[float] | None = None,
    native_runtime: str = "isaac",
) -> dict[str, Any]:
    """Compute an honest proprioceptive grasp-outcome receipt after a gripper/hand command."""
    if embodiment.ee_type == "wuji" and embodiment.effector_dof_per_arm == 20:
        return assess_wuji_finger_contact(
            arm=arm,
            preset=preset,
            opening_cmd=commanded_opening,
            commanded_q20=commanded_effector_vec or (),
            measured_q20=measured_effector_vec or (),
            held_q20=held_effector_vec,
            runtime=native_runtime,
        )

    cmd_op = float(max(0.0, min(1.0, commanded_opening)))
    meas_op = float(max(0.0, min(1.0, measured_opening)))
    gap_norm = meas_op - cmd_op
    settle_req = max(12, int(embodiment.grasp_settle_rows))
    closing = cmd_op <= 0.35

    if closing:
        if gap_norm <= embodiment.empty_close_gap_norm:
            status = "closed_to_limit_empty"
            note = (
                "Jaw closed to within empty_close_gap_norm of its closed limit; most likely empty "
                "(confirm visually for paper-thin items before lifting)."
            )
        elif int(held_rows) < int(0.6 * settle_req):
            status = "still_moving"
            note = "Gripper command held fewer rows than typical settle time; allow more settle rows before judging."
        elif gap_norm <= embodiment.thin_ambiguous_gap_norm:
            status = "thin_object_ambiguous"
            note = (
                "Jaw stopped slightly short of closed limit; may hold a thin/flat object or fingertip edge — "
                "confirm retention visually after a short lift."
            )
        else:
            status = "stalled_holding"
            note = "Jaw settled significantly short of closed target; object resistance detected (verify lift visually)."
    else:
        if abs(gap_norm) <= 0.08:
            status = "opened"
            note = "Jaw reached commanded open target."
        elif int(held_rows) < int(0.6 * settle_req):
            status = "still_moving"
            note = "Opening command still settling."
        else:
            status = "opening_blocked"
            note = "Jaw stopped short of open target; external contact may be blocking opening."

    return {
        "arm": arm,
        "status": status,
        "commanded_opening": round(cmd_op, 4),
        "measured_opening": round(meas_op, 4),
        "opening_gap_norm": round(gap_norm, 5),
        "held_rows": int(held_rows),
        "recommended_settle_rows": settle_req,
        "source_kind": "proprioceptive_jaw_position_only_not_contact_truth",
        "note": note,
    }


def assess_blocked_contact(
    kin: GenericUrdfKinematics,
    *,
    arm: str,
    last_commanded_q: Sequence[float],
    measured_flange_pos_base_m: Sequence[float],
    T_base_armbase: np.ndarray | None = None,
    threshold_m: float = 0.015,
) -> dict[str, Any]:
    """Compare FK of last commanded joint target vs measured flange position to detect contact stalls."""
    T_ba = T_base_armbase if T_base_armbase is not None else np.eye(4, dtype=np.float64)
    T_pred_abl = kin.flange_fk(arm, last_commanded_q)
    T_pred_bl = T_ba @ T_pred_abl
    pred_pos = T_pred_bl[:3, 3]
    meas_pos = np.asarray(measured_flange_pos_base_m[:3], dtype=np.float64)
    delta = meas_pos - pred_pos
    dist = float(np.linalg.norm(delta))
    blocked = dist > float(threshold_m)
    hint = "Target reached within tracking threshold."
    if blocked:
        if abs(float(delta[2])) >= max(abs(float(delta[0])), abs(float(delta[1]))):
            hint = (
                "Stopped HIGHER than target (vertical contact on table/object top)"
                if delta[2] > 0.0
                else "Stopped LOWER than target (downward load/sag or snag)"
            )
        else:
            hint = "Horizontal XY contact blocked arm from reaching target; lift/re-align before retrying."
    return {
        "arm": arm,
        "label": "blocked_by_contact_target_not_reached" if blocked else "not_blocked",
        "blocked": blocked,
        "flange_residual_m": round(dist, 5),
        "delta_xyz_m": [round(float(v), 5) for v in delta.tolist()],
        "threshold_m": float(threshold_m),
        "source_kind": "fk_of_last_commanded_joints_vs_measured_flange",
        "hint": hint,
    }


def build_arm_self_mask(
    view: CalibratedDepthView,
    arm_polylines_base_m: Sequence[Sequence[Sequence[float]]],
    *,
    radius_px: int = 20,
) -> np.ndarray:
    """Project measured arm link polylines onto a camera view to create a conservative robot self-mask."""
    mask = np.zeros((view.height, view.width), dtype=bool)
    r = max(4, int(radius_px))
    u8 = np.zeros((view.height, view.width), dtype=np.uint8)
    for poly in arm_polylines_base_m:
        pts_px: list[tuple[int, int] | None] = []
        for pt in poly:
            pr = project_point_to_view(view, pt)
            if pr.get("in_front") and pr.get("rectified_uv") is not None:
                u, v = pr["rectified_uv"]
                pts_px.append((int(round(float(u))), int(round(float(v)))))
            else:
                pts_px.append(None)
        for a, b in zip(pts_px, pts_px[1:]):
            if a is not None and b is not None:
                cv2.line(u8, a, b, 255, thickness=2 * r)
        for p in pts_px:
            if p is not None:
                cv2.circle(u8, p, r, 255, thickness=-1)
    mask[:] = u8 > 0
    return mask


def build_robot_link_capsules_world(
    *,
    arm_polylines_base_m: Sequence[Sequence[Sequence[float]]] = (),
    arm_polylines_by_side: Mapping[str, Sequence[Sequence[float]]] | None = None,
    finger_polylines_by_side: Mapping[str, Sequence[Sequence[Sequence[float]]]] | None = None,
    tool_centers_by_side: Mapping[str, Sequence[float]] | None = None,
    flange_poses_by_side: Mapping[str, Sequence[float]] | None = None,
    r_flange_tool_by_side: Mapping[str, np.ndarray] | None = None,
    tool_length_by_side: Mapping[str, float] | None = None,
    openings_by_side: Mapping[str, float] | None = None,
    max_jaw_width_m: float = 0.090,
    finger_cavity_depth_m: float = 0.060,
    is_dexterous: bool = False,
    proximal_radius_m: float = 0.080,
    distal_radius_m: float = 0.085,
    palm_radius_m: float | None = None,
    jaw_rail_radius_m: float = 0.020,
    finger_radius_m: float = 0.015,
    tool_center_clear_m: float = 0.032,
) -> list[dict[str, Any]]:
    """Build native 3D world-frame capsules from measured URDF arm links, wrist housings, palms, and open jaw rails.

    Returns ``[{"p0_xyz_m": [x0, y0, z0], "p1_xyz_m": [x1, y1, z1], "radius_m": float}, ...]``
    in the EvidenceScene 4.0+/4.1 ``robot_link_capsules_world`` contract.
    - Forearm/wrist segments use realistic hardware envelope radii (``0.080-0.090 m``) covering
      bulky wrist camera mounts and motor housings.
    - The palm housing capsule accounts for its hemispherical endcap radius so it stops strictly
      behind the open finger cavity (preserving ``tool_center`` and the pinch pocket for Pillar 1/3).
    - For open parallel-jaw grippers (``opening >= 0.35``), two lateral jaw-rail 3D capsules track
      the flared outer fingers along ``+-jaw_open`` in true 3D across head and wrist cameras while
      keeping the central pinch pocket ``>= 3 cm`` clear of ``tool_center``.
    - For open dexterous hands (``is_dexterous=True`` and ``opening >= 0.35``), adds a dorsal
      back-of-hand capsule behind the palm/thumb shell without intruding on the grasping pocket.
    """
    def _cap(a_pt: Sequence[float], b_pt: Sequence[float], rad_v: float, eff: str | None) -> dict[str, Any]:
        c: dict[str, Any] = {
            "p0_xyz_m": [round(float(v), 5) for v in a_pt],
            "p1_xyz_m": [round(float(v), 5) for v in b_pt],
            "radius_m": round(float(rad_v), 4),
        }
        if eff:
            c["effector_id"] = eff
        return c

    capsules: list[dict[str, Any]] = []
    polys: list[tuple[str | None, Sequence[Sequence[float]]]] = []
    if arm_polylines_by_side:
        for side in ("left", "right"):
            if side in arm_polylines_by_side:
                polys.append((str(side), arm_polylines_by_side[side]))
        for side, poly in arm_polylines_by_side.items():
            if side not in ("left", "right"):
                polys.append((str(side), poly))
    else:
        for poly in arm_polylines_base_m:
            polys.append((None, poly))

    r_prox = max(0.015, float(proximal_radius_m))
    r_dist = max(0.015, float(distal_radius_m))
    for side_tag, poly in polys:
        pts = [np.asarray(pt[:3], dtype=np.float64) for pt in poly if len(pt) >= 3]
        segs: list[tuple[np.ndarray, np.ndarray]] = []
        for a, b in zip(pts, pts[1:]):
            if np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and float(np.linalg.norm(b - a)) >= 1e-4:
                segs.append((a, b))
        n_segs = len(segs)
        if n_segs == 0:
            if len(pts) >= 1 and np.all(np.isfinite(pts[0])):
                capsules.append(_cap(pts[0].tolist(), pts[0].tolist(), r_dist, side_tag))
            continue
        split_idx = max(1, n_segs // 2)
        for idx, (a, b) in enumerate(segs):
            capsules.append(_cap(a.tolist(), b.tolist(), r_prox if idx < split_idx else r_dist, side_tag))

    if flange_poses_by_side:
        r_palm = (
            max(0.020, float(palm_radius_m))
            if palm_radius_m is not None
            else (0.068 if is_dexterous else 0.056)
        )
        r_jaw = max(0.012, min(0.028, float(jaw_rail_radius_m)))
        max_jw = max(0.040, float(max_jaw_width_m))
        cav = max(0.025, float(finger_cavity_depth_m))
        for side, pose7 in flange_poses_by_side.items():
            side_s = str(side)
            if pose7 is None or len(pose7) < 7:
                continue
            p_fl = np.asarray(pose7[:3], dtype=np.float64)
            q_fl = np.asarray(pose7[3:7], dtype=np.float64)
            if not (np.all(np.isfinite(p_fl)) and np.all(np.isfinite(q_fl)) and float(np.linalg.norm(q_fl)) > 1e-6):
                continue
            R_fl = R.from_quat(q_fl).as_matrix()
            r_ft = r_flange_tool_by_side.get(side) if r_flange_tool_by_side else None
            R_tool = R_fl @ r_ft if r_ft is not None else R_fl
            app_dir, jaw_dir, nrm_dir = R_tool[:, 0], R_tool[:, 1], R_tool[:, 2]
            t_len = float((tool_length_by_side or {}).get(side, 0.185))
            palm_end_m = max(0.025, t_len - cav)
            p1 = p_fl + max(0.0, palm_end_m - r_palm) * app_dir
            capsules.append(_cap(p_fl.tolist(), p1.tolist(), r_palm, side_s))
            op = float((openings_by_side or {}).get(side, 1.0)) if openings_by_side is not None else None
            side_fingers = (finger_polylines_by_side or {}).get(side) if finger_polylines_by_side else None
            if is_dexterous and side_fingers:
                r_f = max(0.010, min(0.024, float(finger_radius_m)))
                tc_raw = (tool_centers_by_side or {}).get(side)
                tc_pt = np.asarray(tc_raw[:3], dtype=np.float64) if (tc_raw is not None and len(tc_raw) >= 3) else None
                min_tc_dist = float(tool_center_clear_m) + r_f
                for fpoly in side_fingers:
                    fpts = [np.asarray(pt[:3], dtype=np.float64) for pt in fpoly if len(pt) >= 3]
                    for a, b in zip(fpts, fpts[1:]):
                        ab = b - a
                        ab2 = float(np.dot(ab, ab))
                        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))) or ab2 < 1e-8:
                            continue
                        if tc_pt is not None:
                            t = max(0.0, min(1.0, float(np.dot(tc_pt - a, ab) / ab2)))
                            if float(np.linalg.norm(tc_pt - (a + t * ab))) < min_tc_dist:
                                continue
                        capsules.append(_cap(a.tolist(), b.tolist(), r_f, side_s))
            elif op is not None and op >= 0.35:
                if is_dexterous:
                    dorsal_v = -0.064 * jaw_dir
                    s_f0, s_f1 = max(0.015, palm_end_m), t_len + 0.075
                    for sign in (-1.0, 1.0):
                        lat_n = sign * 0.038 * nrm_dir
                        capsules.append(_cap((p_fl + s_f0 * app_dir + dorsal_v + lat_n).tolist(), (p_fl + s_f1 * app_dir + dorsal_v + lat_n).tolist(), 0.028, side_s))
                else:
                    half_gap = 0.5 * max(0.35, min(1.0, op)) * max_jw
                    lat_off = max(0.056, half_gap + r_jaw)
                    s_j0, s_j1 = max(0.020, palm_end_m - 0.010), t_len + 0.020
                    for sign in (-1.0, 1.0):
                        lat_v = sign * lat_off * jaw_dir
                        capsules.append(_cap((p_fl + s_j0 * app_dir + lat_v).tolist(), (p_fl + s_j1 * app_dir + lat_v).tolist(), r_jaw, side_s))
    return capsules


def _rectified_depth_m(view: CalibratedDepthView) -> np.ndarray:
    depth_m = np.frombuffer(view.depth_u16, dtype="<u2").reshape(view.height, view.width).astype(np.float32) * float(
        view.depth_scale_m
    )
    if (not view.already_rectified) and view.distortion and any(abs(float(c)) > 0.0 for c in view.distortion):
        K = np.array(
            [[float(view.fx), 0.0, float(view.cx)], [0.0, float(view.fy), float(view.cy)], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        mx, my = cv2.initUndistortRectifyMap(
            K, np.asarray(view.distortion, dtype=np.float64), None, K, (view.width, view.height), cv2.CV_32FC1
        )
        depth_m = cv2.remap(depth_m, mx, my, cv2.INTER_NEAREST)
    return depth_m


def build_wrist_gripper_self_mask(
    view: CalibratedDepthView,
    *,
    depth_m: np.ndarray | None = None,
    own_flange_pose7_base: Sequence[float] | None = None,
    own_r_flange_tool: np.ndarray | None = None,
    tool_length_m: float = 0.185,
    finger_cavity_depth_m: float = 0.060,
    opposing_arm_polylines_base_m: Sequence[Sequence[Sequence[float]]] = (),
    pinch_pocket_half_width_m: float = 0.016,
    is_dexterous: bool = False,
) -> np.ndarray:
    """URDF-calibrated 3D self-mask for wrist RGB-D cameras (`hand_left`, `hand_right`).

    Masks:
      1. Opposing arm links projected onto this wrist camera.
      2. Own wrist housing & palm body (behind the finger cavity in tool coordinates).
      3. Own lateral jaw/finger rails outside the central pinch pocket (`|jaw_axis| > pinch_pocket_half_width_m`),
         so the robot's own black gripper fingers are NEVER fused into `VolumetricClearanceField`
         (preventing `safe_travel_fraction=0.0` self-collisions and false `intruder_interference`),
         while keeping the central pinch cavity between the jaws 100% unmasked for Pillar 3 queries!
    """
    mask = (
        build_arm_self_mask(view, opposing_arm_polylines_base_m, radius_px=20)
        if opposing_arm_polylines_base_m
        else np.zeros((view.height, view.width), dtype=bool)
    )
    dep = _rectified_depth_m(view) if depth_m is None else np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(dep) & (dep > 0.01) & (dep < 4.0)

    # Always mask ultra-close lens housing bezel (< 7 cm)
    mask |= valid & (dep < 0.07)
    if own_flange_pose7_base is None or len(own_flange_pose7_base) < 7:
        # Conservative near-field fallback when flange pose is unavailable
        mask |= valid & (dep < min(0.16, max(0.08, float(tool_length_m) - float(finger_cavity_depth_m))))
        return mask

    # Vectorized back-projection ONLY for near-gripper depth pixels (< tool_length + 0.12 m) -> < 0.5 ms!
    near_cut = float(tool_length_m) + 0.14
    near_mask = valid & (dep <= near_cut)
    vs, us = np.nonzero(near_mask)
    if len(vs) == 0:
        return mask

    z = dep[vs, us].astype(np.float64)
    xc = (us.astype(np.float64) - float(view.cx)) * z / max(float(view.fx), 1e-6)
    yc = (vs.astype(np.float64) - float(view.cy)) * z / max(float(view.fy), 1e-6)
    pts_cam = np.stack([xc, yc, z], axis=1)
    T_bc = np.asarray(view.optical_to_frame, dtype=np.float64).reshape(4, 4)
    pts_base = pts_cam @ T_bc[:3, :3].T + T_bc[:3, 3]

    p_flange = np.asarray(own_flange_pose7_base[:3], dtype=np.float64)
    R_flange = R.from_quat(np.asarray(own_flange_pose7_base[3:7], dtype=np.float64)).as_matrix()
    R_tool = R_flange @ own_r_flange_tool if own_r_flange_tool is not None else R_flange
    # Canonical tool axes: col 0 = approach (+forward from flange), col 1 = jaw_open, col 2 = normal
    rel = (pts_base - p_flange[None, :]) @ R_tool
    s_app = rel[:, 0]
    s_jaw = rel[:, 1]
    s_nrm = rel[:, 2]

    palm_end = max(0.03, float(tool_length_m) - max(0.02, float(finger_cavity_depth_m))) + 0.015
    tip_end = float(tool_length_m) + 0.035

    # (a) Wrist mount + solid palm housing behind the finger cavity
    in_palm = (s_app >= -0.06) & (s_app <= palm_end) & (np.hypot(s_jaw, s_nrm) <= (0.11 if is_dexterous else 0.095))
    # (b) Lateral jaw/finger rails (leaves central pinch pocket |s_jaw| <= pinch_pocket_half_width_m UNMASKED!)
    if is_dexterous:
        in_fingers = (s_app > palm_end) & (s_app <= tip_end) & (np.abs(s_nrm) <= 0.065) & (np.abs(s_jaw) <= 0.095)
    else:
        in_fingers = (
            (s_app > palm_end)
            & (s_app <= tip_end)
            & (np.abs(s_nrm) <= 0.048)
            & (np.abs(s_jaw) > float(pinch_pocket_half_width_m))
            & (np.abs(s_jaw) <= 0.115)
        )
    own_hit = in_palm | in_fingers
    if np.any(own_hit):
        mask[vs[own_hit], us[own_hit]] = True
    return mask


def _to_calibrated_rgbd_frame(
    cam_id: str,
    rgb: np.ndarray,
    view: CalibratedDepthView,
    *,
    exclude_mask: np.ndarray | None = None,
    pose_source: str = "calibrated_known",
) -> CalibratedRGBDFrame:
    # Delegate Brown-Conrady lens undistortion natively to EvidenceScene (es-12o cached remap).
    depth_m = np.frombuffer(view.depth_u16, dtype="<u2").reshape(view.height, view.width).astype(np.float32) * float(
        view.depth_scale_m
    )
    rgb_u8 = np.ascontiguousarray(rgb, dtype=np.uint8)
    if rgb_u8.shape[:2] != (view.height, view.width):
        rgb_u8 = cv2.resize(rgb_u8, (view.width, view.height), interpolation=cv2.INTER_AREA)
    K = np.array(
        [[float(view.fx), 0.0, float(view.cx)], [0.0, float(view.fy), float(view.cy)], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    T_wc = np.asarray(view.optical_to_frame, dtype=np.float64).reshape(4, 4)
    fovy_deg = float(math.degrees(2.0 * math.atan2(0.5 * float(view.height), max(float(view.fy), 1e-6))))
    aspect = float(view.width) / max(float(view.height), 1.0)
    return CalibratedRGBDFrame(
        camera_id=str(cam_id),
        rgb_u8=rgb_u8,
        depth_m=np.ascontiguousarray(depth_m, dtype=np.float32),
        intrinsics_3x3=K,
        world_from_camera_4x4=T_wc,
        mount=str(view.camera_role or cam_id),
        fovy_deg=fovy_deg,
        aspect=aspect,
        valid_mask=None,
        exclude_mask=None if exclude_mask is None else np.asarray(exclude_mask, dtype=np.bool_),
        pose_source=str(pose_source),
        distortion_coeffs=tuple(float(c) for c in (view.distortion or ())),
        already_rectified=bool(view.already_rectified),
    )


def _normalize_vo_receipt(vo: Mapping[str, Any]) -> dict[str, Any]:
    """Ensure consistent RoboColiseum VO receipt keys (`inliers`, `warning`, `source_kind`)."""
    out = dict(vo)
    out.setdefault("inliers", int(out.get("inlier_count", 0) or 0))
    out.setdefault("source_kind", "evidencescene_4.0.0_schur_vo")
    if out.get("valid"):
        if out.get("stalled_blocked") and "warning" not in out:
            out["warning"] = "Base barely moved despite drive command; wheels/arms likely blocked by obstacle or doorway."
        elif out.get("off_target") and "warning" not in out:
            out["warning"] = "Measured base displacement diverged significantly from commanded delta; re-verify scene alignment."
    return out


def estimate_visual_base_odometry(
    *,
    before_rgb: np.ndarray,
    before_view: CalibratedDepthView,
    after_rgb: np.ndarray,
    after_view: CalibratedDepthView,
    commanded_delta_xy_yaw_deg: Sequence[float] | None = None,
    robot_mask_before: np.ndarray | None = None,
    robot_mask_after: np.ndarray | None = None,
    seed: int = 0,
    min_inliers: int = 15,
) -> dict[str, Any]:
    """Estimate mobile-base SE(2) motion strictly via unified `SiraEvidenceSceneBridge.align_vo_frame`."""
    del seed, min_inliers
    bridge = SiraEvidenceSceneBridge(scene_id="rc_vo_pair", frame_id="base_link", max_retained_rgbd_revisions=4)
    if not bridge.available:
        return {
            "valid": False,
            "status": "unavailable",
            "reason": "evidencescene_4.0_unavailable",
            "source_kind": "evidencescene_4.0.0_schur_vo",
        }
    f_before = _to_calibrated_rgbd_frame(
        before_view.camera_id or "head",
        before_rgb,
        before_view,
        exclude_mask=robot_mask_before,
        pose_source="calibrated_known",
    )
    bridge.ingest_bundle(
        [f_before],
        turn=0,
        clock_id="sim_clock",
        observation_ns=1_000_000_000,
        evidence_source="simulator",
        enable_entity_graph=False,
        enable_clearance_field=False,
        run_tracking=False,
    )
    psrc = "noisy_odometry" if (commanded_delta_xy_yaw_deg is not None and len(commanded_delta_xy_yaw_deg) >= 3) else "unknown"
    f_after = _to_calibrated_rgbd_frame(
        after_view.camera_id or "head",
        after_rgb,
        after_view,
        exclude_mask=robot_mask_after,
        pose_source=psrc,
    )
    return _normalize_vo_receipt(
        bridge.align_vo_frame(f_after, commanded_delta_xy_yaw_deg=commanded_delta_xy_yaw_deg)
    )


class EvidenceSceneBridge:
    """Thin RoboColiseum adapter delegating 100% of EvidenceScene 4.0+ Pillars 1-5 to `SiraEvidenceSceneBridge`.

    Zero private RGB-D shadow caches; applies URDF-calibrated self-masks on BOTH head AND wrist cameras.
    """

    def __init__(self, scene_id: str, *, evidence_source: str = "simulator", clock_id: str = "sim_clock") -> None:
        self.scene_id = str(scene_id)
        self.evidence_source = str(evidence_source)
        self.clock_id = str(clock_id)
        self._last_sim_time_ns: int = 0
        self.bridge = SiraEvidenceSceneBridge(
            scene_id=self.scene_id,
            frame_id="base_link",
            max_retained_rgbd_revisions=48,
            auto_pin_baselines=True,
            clock_id=self.clock_id,
        )

    @property
    def available(self) -> bool:
        return self.bridge.available

    @property
    def version(self) -> str:
        return self.bridge.version

    @property
    def source_tag(self) -> str:
        return self.bridge.source_tag

    @property
    def held_entities(self) -> dict[str, str]:
        return self.bridge.held_entities

    def align_visual_odometry_before_reset(
        self,
        *,
        cam_id: str,
        rgb: np.ndarray,
        view: CalibratedDepthView,
        commanded_delta_xy_yaw_deg: Sequence[float] | None = None,
        arm_polylines_base_m: Sequence[Sequence[Sequence[float]]] = (),
    ) -> dict[str, Any]:
        """Run Pillar 4 Schur-gated RGB-D VO via `SiraEvidenceSceneBridge` BEFORE resetting mobile epoch."""
        excl = build_arm_self_mask(view, arm_polylines_base_m, radius_px=18) if arm_polylines_base_m else None
        psrc = "noisy_odometry" if (commanded_delta_xy_yaw_deg is not None and len(commanded_delta_xy_yaw_deg) >= 3) else "unknown"
        frame = _to_calibrated_rgbd_frame(cam_id, rgb, view, exclude_mask=excl, pose_source=psrc)
        return _normalize_vo_receipt(
            self.bridge.align_vo_frame(frame, commanded_delta_xy_yaw_deg=commanded_delta_xy_yaw_deg)
        )

    def ingest_turn(
        self,
        *,
        turn: int,
        rgb_by_cam: Mapping[str, np.ndarray],
        views: Mapping[str, CalibratedDepthView],
        arm_polylines_base_m: Sequence[Sequence[Sequence[float]]] = (),
        arm_polylines_by_side: Mapping[str, Sequence[Sequence[float]]] | None = None,
        flange_poses_by_side: Mapping[str, Sequence[float]] | None = None,
        r_flange_tool_by_side: Mapping[str, np.ndarray] | None = None,
        tool_length_by_side: Mapping[str, float] | None = None,
        openings_by_side: Mapping[str, float] | None = None,
        max_jaw_width_m: float = 0.090,
        finger_cavity_depth_m: float = 0.060,
        is_dexterous: bool = False,
        robot_link_capsules_world: Sequence[Mapping[str, Any]] | None = None,
        camera_fusion_policy: str = "auto",
        unmerge_crowded_clusters: str | bool = "auto",
        base_motion_epoch: int = 0,
        epoch_transform_4x4: Sequence[Sequence[float]] | np.ndarray | None = None,
        preserve_fixtures: bool = True,
        station_xyyaw: tuple[float, float, float] | None = None,
        effector_poses_world: Mapping[str, Sequence[float] | np.ndarray] | None = None,
        run_tracking: bool = True,
        sim_time_ns: int | None = None,
        evidence_source: str | None = None,
    ) -> dict[str, Any] | None:
        """Atomically ingest head + wrist calibrated RGB-D frames via unified `SiraEvidenceSceneBridge`."""
        if not self.bridge.available or not views:
            return None

        if robot_link_capsules_world is not None:
            norm_caps = [dict(c) for c in robot_link_capsules_world]
        elif arm_polylines_base_m or arm_polylines_by_side or flange_poses_by_side:
            norm_caps = build_robot_link_capsules_world(
                arm_polylines_base_m=arm_polylines_base_m,
                arm_polylines_by_side=arm_polylines_by_side,
                flange_poses_by_side=flange_poses_by_side,
                r_flange_tool_by_side=r_flange_tool_by_side,
                tool_length_by_side=tool_length_by_side,
                openings_by_side=openings_by_side,
                max_jaw_width_m=max_jaw_width_m,
                finger_cavity_depth_m=finger_cavity_depth_m,
                is_dexterous=is_dexterous,
            )
        else:
            norm_caps = []

        frames: list[CalibratedRGBDFrame] = []
        for cam_id, view in views.items():
            rgb = rgb_by_cam.get(cam_id)
            if rgb is None:
                continue
            excl: np.ndarray | None = None
            if cam_id == "head" and arm_polylines_base_m:
                # Slim 2D arm core mask keeps VO keypoints off moving arms and preserves honest
                # seam occlusion, while true 3D arm volumes are handled by robot_link_capsules_world.
                excl = build_arm_self_mask(view, arm_polylines_base_m, radius_px=14)
            elif cam_id in ("hand_left", "hand_right"):
                own_side = "left" if cam_id == "hand_left" else "right"
                opp_side = "right" if own_side == "left" else "left"
                # Opposing arm is excluded natively in 3D when robot_link_capsules_world is active;
                # keep only ultra-close lens bezel + own lateral jaw rails (pinch pocket stays open!).
                opp_polys = (
                    ()
                    if norm_caps
                    else (
                        [arm_polylines_by_side[opp_side]]
                        if (arm_polylines_by_side and opp_side in arm_polylines_by_side)
                        else ()
                    )
                )
                own_pose = flange_poses_by_side.get(own_side) if flange_poses_by_side else None
                own_rft = r_flange_tool_by_side.get(own_side) if r_flange_tool_by_side else None
                t_len = float((tool_length_by_side or {}).get(own_side, 0.185))
                excl = build_wrist_gripper_self_mask(
                    view,
                    own_flange_pose7_base=own_pose,
                    own_r_flange_tool=own_rft,
                    tool_length_m=t_len,
                    finger_cavity_depth_m=finger_cavity_depth_m,
                    opposing_arm_polylines_base_m=opp_polys,
                    is_dexterous=is_dexterous,
                )
            frames.append(_to_calibrated_rgbd_frame(cam_id, rgb, view, exclude_mask=excl, pose_source="calibrated_known"))

        if not frames:
            return None

        if sim_time_ns is not None:
            obs_ns = int(sim_time_ns)
        else:
            # Deterministic simulated step clock (never wall-clock across paused LLM inference!)
            obs_ns = max(self._last_sim_time_ns + 500_000_000, (max(0, int(turn)) + 1) * 1_000_000_000)
        if obs_ns <= self._last_sim_time_ns:
            obs_ns = self._last_sim_time_ns + 100_000_000
        self._last_sim_time_ns = obs_ns

        res = self.bridge.ingest_bundle(
            frames,
            turn=int(turn),
            clock_id=self.clock_id,
            observation_ns=obs_ns,
            evidence_source=str(evidence_source or self.evidence_source),
            enable_entity_graph=True,
            enable_clearance_field=True,
            station_xyyaw=station_xyyaw,
            base_motion_epoch=int(base_motion_epoch),
            epoch_transform_4x4=epoch_transform_4x4,
            preserve_fixtures=bool(preserve_fixtures),
            run_tracking=bool(run_tracking),
            effector_poses_world=effector_poses_world,
            detect_intruders=True,
            robot_link_capsules_world=norm_caps or None,
            camera_fusion_policy=str(camera_fusion_policy or "auto"),
            unmerge_crowded_clusters=unmerge_crowded_clusters,
        )
        if res.get("status") != "ok" or not res.get("cursor"):
            return None
        cur = res["cursor"]
        return {
            "scene_id": str(cur["scene_id"]),
            "epoch": int(cur["epoch"]),
            "revision": int(cur["revision"]),
            "ingest_cursor": res.get("ingest_cursor"),
            "support_plane_z_m": res.get("support_plane_z_m"),
            "entity_count": int(res.get("entity_count", 0)),
            "tracking_events": list(res.get("tracking_events") or ()),
            "settling_entities": list(res.get("settling_entities") or ()),
            "intruder_detected": bool(res.get("intruder_detected", False)),
            "ingest_timing_ms": dict(res.get("ingest_timing_ms") or {}),
            "robot_capsule_count": len(norm_caps),
            "source": self.source_tag,
        }

    def _views_to_frames(
        self,
        rgb_by_cam: Mapping[str, np.ndarray],
        views: Mapping[str, CalibratedDepthView],
        *,
        sim_time_ns: int | None = None,
    ) -> tuple[list[CalibratedRGBDFrame], int]:
        frames = [
            _to_calibrated_rgbd_frame(cam_id, rgb_by_cam[cam_id], view, pose_source="calibrated_known")
            for cam_id, view in views.items()
            if cam_id in rgb_by_cam
        ]
        obs_ns = int(sim_time_ns) if sim_time_ns is not None else self._last_sim_time_ns + 50_000_000
        if obs_ns <= self._last_sim_time_ns:
            obs_ns = self._last_sim_time_ns + 33_333_333
        self._last_sim_time_ns = obs_ns
        return frames, obs_ns

    def mark_arm_held_near(
        self,
        arm: str,
        tool_center_xyz_m: Sequence[float],
        *,
        effector_pose_se3: np.ndarray | Sequence[Any] | None = None,
        max_radius_m: float = 0.11,
    ) -> str | None:
        return self.bridge.mark_effector_held(
            str(arm), near_xyz_m=tool_center_xyz_m, effector_pose_se3=effector_pose_se3, max_radius_m=max_radius_m
        )

    def mark_arm_released(self, arm: str, release_xyz_m: Sequence[float] | None = None) -> str | None:
        return self.bridge.mark_effector_released(str(arm), release_xyz_m=release_xyz_m, settling=True)

    def check_swept_clearance(
        self,
        waypoints_flange_se3: Sequence[np.ndarray],
        *,
        arm: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if arm is not None and "effector_id" not in kwargs:
            kwargs["effector_id"] = arm
        return self.bridge.check_swept_clearance(waypoints_flange_se3, **kwargs)

    def track_step_fast(
        self,
        *,
        rgb_by_cam: Mapping[str, np.ndarray],
        views: Mapping[str, CalibratedDepthView],
        sim_time_ns: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """ES v4.1+ ephemeral fast sub-step ROI tracking delegated to `SiraEvidenceSceneBridge.track_step_fast`."""
        if not self.bridge.available or not views:
            return {"status": "unavailable", "reason": "evidencescene_unavailable_or_empty_views"}
        frames, obs_ns = self._views_to_frames(rgb_by_cam, views, sim_time_ns=sim_time_ns)
        if not frames:
            return {"status": "unavailable", "reason": "empty_frames"}
        kwargs.setdefault("retain_frames", False)
        return self.bridge.track_step_fast(frames, clock_id=self.clock_id, observation_ns=obs_ns, **kwargs)

    def merge_region_observation(
        self,
        region_id: str,
        *,
        rgb_by_cam: Mapping[str, np.ndarray],
        views: Mapping[str, CalibratedDepthView],
        sim_time_ns: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """ES v4.2.1+ persistent per-region multi-view interior fusion delegated to `SiraEvidenceSceneBridge`."""
        if not self.bridge.available or not views:
            return {"status": "unavailable", "reason": "evidencescene_unavailable_or_empty_views"}
        frames, obs_ns = self._views_to_frames(rgb_by_cam, views, sim_time_ns=sim_time_ns)
        if not frames:
            return {"status": "unavailable", "reason": "empty_frames"}
        kwargs.setdefault("update_entity_graph", True)
        kwargs.setdefault("update_clearance_field", True)
        return self.bridge.merge_region_observation(
            str(region_id), frames, clock_id=self.clock_id, observation_ns=obs_ns, **kwargs
        )

    def refine_entity_xy_from_overhead_rgb(
        self,
        *,
        rgb_by_cam: Mapping[str, np.ndarray],
        views: Mapping[str, CalibratedDepthView],
        sim_time_ns: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """ES v4.4 read-only calibrated overhead RGB ray-plane XY refinement delegated to `SiraEvidenceSceneBridge`."""
        if not self.bridge.available or not views:
            return {"status": "unavailable", "reason": "evidencescene_unavailable_or_empty_views"}
        frames, obs_ns = self._views_to_frames(rgb_by_cam, views, sim_time_ns=sim_time_ns)
        if not frames:
            return {"status": "unavailable", "reason": "empty_frames"}
        return self.bridge.refine_entity_xy_from_overhead_rgb(
            frames, clock_id=self.clock_id, observation_ns=obs_ns, **kwargs
        )

    def __getattr__(self, name: str) -> Any:
        # Delegate all remaining ES v4.0..v4.4.1+ methods directly to unified `SiraEvidenceSceneBridge`
        # (snapshot, get_entity_summary, compute_scene_delta, query_precision_feature, project_preview_points,
        # assess_local_roi_change, verify_tool_tip_clearance, verify_lift_evacuation, query_entity_affordances,
        # register_receptacle, propose_drop_slots, verify_relocation, verify_receptacle_stability,
        # register_revolute, assess_revolute, etc.).
        return getattr(self.bridge, name)
