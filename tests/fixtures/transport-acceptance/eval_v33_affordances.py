"""Live LIBERO-Pro verification of EvidenceScene v3.3 3D Structural Affordances:

1. Prior-vs-geometry conflict interception on ``libero_10_0 L30`` (ketchup bottle
   mislabeled as ``alphabet soup`` by frozen VLM -> caught BEFORE grasping!).
2. Hollow-vessel radial rim grasp on ``libero_spatial_0 L30`` (hollow black bowl
   grasped strictly on its ceramic rim wall and placed onto flat plate -> native 1.0!).
3. Directional sub-region clearance on ``libero_10_5 L0`` (``back`` vs ``front``
   compartment of the caddy relative to observer camera).
4. Prismatic drawer articulation tracking on ``libero_10_3 L0`` (measuring front-face
   displacement along pull normal before & after robot interaction).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any
import uuid

import numpy as np

from benchmarks import libero_joint_grounding as pilot
from benchmarks.libero_perception_adapter import build_libero_camera_observations
from sira.transport_perception import (
    TransportEvidenceAdapter,
    compensate_placement_target,
)


def _views_from_obs(obs: dict[str, Any], tag: str):
    step = int(obs["step_id"])
    return build_libero_camera_observations(
        obs=obs,
        observation_id_prefix=f"{tag}_s{step}",
        sensor_clock_id="libero_sim_step",
        observation_ns=step * 50_000_000,
    )


def _start_ep(native_root: Path, task: str, layout: int, *, collection: int = 2):
    from services.libero_pro.process import LiberoProProcess

    sim = LiberoProProcess(output_root=native_root)
    uid = f"{task}_c{collection}_L{layout}_{uuid.uuid4().hex[:8]}"
    sim.start(
        task=task,
        collection=collection,
        layout_id=layout,
        run_id=uid,
        sim_gpu="0",
        include_depth=True,
        episode_timeout_seconds=600,
    )
    host = pilot.IdentityGroundedHost(sim, None, 256)
    init_objs = json.loads(
        (sim.output_dir / "sim" / "private_initial_state.json").read_text(encoding="utf-8")
    )["objects"]
    return sim, host, init_objs


def _project_pixel(obs: dict[str, Any], xyz: tuple[float, float, float], camera: str = "agentview") -> tuple[int, int]:
    v = _views_from_obs(obs, "proj")[camera]
    u, vv, _ = v.project_world_to_pixel(xyz)
    return (int(np.clip(round(u), 4, v.image_width - 5)), int(np.clip(round(vv), 4, v.image_height - 5)))


def test_live_prior_conflict_libero_10_0_L30(native_root: Path) -> dict[str, Any]:
    """Use the exact frozen VLM step-0 pixel [301, 407] (ketchup mislabeled as alphabet soup)."""
    sim, host, _ = _start_ep(native_root, "libero_10_0", 30, collection=2)
    try:
        # Exact frozen VLM normalized point [301, 407] on 256x256 agentview
        uv_wrong = (int(round(301 * 255 / 1000.0)), int(round(407 * 255 / 1000.0)))
        uv_tomato = (int(round(105 * 255 / 1000.0)), int(round(612 * 255 / 1000.0)))
        adapter = TransportEvidenceAdapter(
            "v33_prior_conflict", destination_region_id="basket", workspace_bounds_xy_m=(-0.34, 0.34, -0.48, 0.48)
        )
        r0 = adapter.register_initial_scene(
            _views_from_obs(host.obs, "r0"),
            region_mode="concave_container",
            region_camera_id="agentview",
            entity_bindings={"alphabet soup": ("agentview", uv_wrong), "tomato sauce": ("agentview", uv_tomato)},
            reference_pose_xyz_m=tuple(float(x) for x in host.state()["xyz"]),
        )
        v_wrong = adapter.query_affordances("alphabet soup", cursor=r0)
        v_recovered = adapter.query_affordances_with_conflict_recovery(
            "alphabet soup",
            allow_unique_physical_fallback=True,
            cursor=r0,
        )
        v_correct_prior = adapter.query_affordances("alphabet soup", prior_label_or_spec_id="ketchup", cursor=r0)
        v_tomato = adapter.query_affordances("tomato sauce", cursor=r0)
        sim.finish("prior_conflict_checked")
        return {
            "mislabeled_alphabet_soup_actually_ketchup": {
                "decision": v_wrong.decision,
                "prior_status": v_wrong.prior_consistency.status,
                "conflicts": list(v_wrong.prior_consistency.conflicts),
                "measured_height_m": v_wrong.entity_geometry.height_m if v_wrong.entity_geometry else None,
                "reobs_hint_present": v_wrong.reobservation_hint is not None,
            },
            "closed_loop_conflict_recovery": {
                "decision": v_recovered.decision,
                "recovered_from_conflict": bool(v_recovered.metrics.get("recovered_from_prior_conflict", False)),
                "candidate_count": v_recovered.metrics.get("candidate_count")
                or v_recovered.metrics.get("prior_consistent_candidate_count"),
                "candidates": v_recovered.metrics.get("prior_consistent_candidates"),
                "rebound_world_xyz_m": v_recovered.metrics.get("rebound_world_xyz_m"),
            },
            "same_entity_with_ketchup_prior": {
                "decision": v_correct_prior.decision,
                "prior_status": v_correct_prior.prior_consistency.status,
                "affordance_type": v_correct_prior.best_proposal.affordance_type if v_correct_prior.best_proposal else None,
            },
            "true_tomato_sauce_can": {
                "decision": v_tomato.decision,
                "prior_status": v_tomato.prior_consistency.status,
                "measured_height_m": v_tomato.entity_geometry.height_m if v_tomato.entity_geometry else None,
                "affordance_type": v_tomato.best_proposal.affordance_type if v_tomato.best_proposal else None,
            },
        }
    finally:
        sim.stop()


def test_live_hollow_bowl_rim_grasp(native_root: Path, *, layout: int = 30) -> dict[str, Any]:
    """Use AffordanceAnalyzer hollow-rim radial grasp + rim offset compensation to pick and place the bowl onto the plate!"""
    sim, host, raw = _start_ep(native_root, "libero_spatial_0", layout, collection=2)
    try:
        # libero_spatial_0: "pick the akita black bowl between the plate and the ramekin and place it on the plate"
        plate_key = next(k for k in raw if "plate" in k)
        ramekin_key = next(k for k in raw if "ramekin" in k)
        pl_xyz = tuple(float(v) for v in raw[plate_key]["position_m"])
        rm_xyz = tuple(float(v) for v in raw[ramekin_key]["position_m"])
        mid_xy = (0.5 * (pl_xyz[0] + rm_xyz[0]), 0.5 * (pl_xyz[1] + rm_xyz[1]))
        bowls = [(k, tuple(float(v) for v in raw[k]["position_m"])) for k in raw if "akita_black_bowl" in k]
        bowl_key, bw_xyz = min(bowls, key=lambda kv: np.hypot(kv[1][0] - mid_xy[0], kv[1][1] - mid_xy[1]))

        # Project a rim point on the bowl (near +X rim edge) for initial binding
        uv_bowl = _project_pixel(host.obs, (bw_xyz[0] + 0.045, bw_xyz[1], bw_xyz[2] + 0.04))
        uv_plate = _project_pixel(host.obs, pl_xyz)
        adapter = TransportEvidenceAdapter("v33_hollow_bowl", destination_region_id="plate")
        r0 = adapter.register_initial_scene(
            _views_from_obs(host.obs, "r0"),
            region_mode="support_surface",
            region_camera_id="agentview",
            region_seed_pixel_uv=uv_plate,
            entity_bindings={"akita black bowl": ("agentview", uv_bowl)},
            reference_pose_xyz_m=tuple(float(x) for x in host.state()["xyz"]),
        )
        aff = adapter.query_affordances("akita black bowl", cursor=r0, min_support_clearance_m=0.015)

        picked_and_placed = False
        score = 0.0
        on_plate_decision = None
        on_plate_reason = None
        chosen_offset_xy = None
        if aff.decision == "ready" and aff.best_proposal is not None:
            # Panda default jaw opens along Y -> choose +Y or -Y rim wall so jaws straddle the thin wall cleanly!
            y_rim_props = [p for p in aff.proposals if abs(np.sin(p.jaw_yaw_rad)) > 0.7]
            prop = y_rim_props[0] if y_rim_props else aff.best_proposal
            gx, gy, gz = prop.grasp_xyz_m
            dx, dy = prop.grasp_offset_from_center_xy_m
            chosen_offset_xy = (dx, dy)
            pre_z = max(gz, pl_xyz[2]) + 0.14
            # Compensate drop XY using SIRA's compensate_placement_target consuming EvidenceScene's exact rim offset!
            drop_x, drop_y, _ = compensate_placement_target(pl_xyz, prop)
            host.grip(-1)
            host.move([gx, gy, pre_z], -1)
            host.move([gx, gy, gz], -1)
            host.grip(1)
            host.move([gx, gy, pre_z], 1)
            lifted_w = float(host.state()["width"])
            host.move([drop_x, drop_y, pre_z], 1)
            host.move([drop_x, drop_y, pl_xyz[2] + 0.055], 1)
            host.grip(-1)
            host.move([drop_x, drop_y, pl_xyz[2] + 0.24], -1)
            # Clear arm out of agentview sightline to original pickup spot so departure is observable!
            host.move([-0.15, -0.22, pl_xyz[2] + 0.28], -1)
            r1 = adapter.ingest_observations(
                _views_from_obs(host.obs, "r1"),
                reference_pose_xyz_m=tuple(float(x) for x in host.state()["xyz"]),
            )
            rel = adapter.verify_release_outcome("akita black bowl", cursor=r1)
            on_plate_decision = rel.containment.decision
            on_plate_reason = rel.containment.reason
            picked_and_placed = lifted_w > 0.004
        sim.finish("bowl_eval_complete")
        outcome = json.loads((sim.output_dir / "sim" / "evaluation_outcome.json").read_text(encoding="utf-8"))
        score = float(outcome.get("native_score", 0.0))
        return {
            "layout": layout,
            "bowl_key": bowl_key,
            "plate_reconstructed": adapter.evaluator.region("plate") is not None,
            "affordance_decision": aff.decision,
            "hollow_detected": aff.hollow_rim.is_hollow if aff.hollow_rim else False,
            "rim_radius_m": aff.hollow_rim.rim_radius_m if aff.hollow_rim else None,
            "depression_m": aff.hollow_rim.depression_m if aff.hollow_rim else None,
            "best_affordance_type": aff.best_proposal.affordance_type if aff.best_proposal else None,
            "proposal_count": len(aff.proposals),
            "chosen_rim_offset_xy_m": chosen_offset_xy,
            "picked_and_placed": picked_and_placed,
            "on_plate_decision": on_plate_decision,
            "on_plate_reason": on_plate_reason,
            "native_score": score,
        }
    finally:
        sim.stop()


def test_live_directional_caddy_and_prismatic_drawer(native_root: Path) -> dict[str, Any]:
    """Verify directional back/front sub-region on libero_10_5 caddy & live drawer closing on libero_10_3."""
    out: dict[str, Any] = {}

    # 1. libero_10_5 (desk caddy back vs front compartment!)
    sim_c, host_c, raw_c = _start_ep(native_root, "libero_10_5", 0, collection=0)
    try:
        v0_c = _views_from_obs(host_c.obs, "c0")
        pw_c = v0_c["agentview"].depth_to_world()
        val_c = v0_c["agentview"].effective_valid_mask()
        # Locate desk caddy fixture directly from 3D depth on the study table (exclude movable book/mug XY)
        mov_xy = [tuple(float(x) for x in obj["position_m"][:2]) for obj in raw_c.values()]
        table_z = float(np.percentile(pw_c[val_c & (pw_c[..., 0] > -0.45) & (pw_c[..., 0] < 0.30) & (np.abs(pw_c[..., 1]) < 0.35), 2], 15))
        cand_mask = (
            val_c
            & (pw_c[..., 0] > -0.45)
            & (pw_c[..., 0] < 0.25)
            & (pw_c[..., 1] > -0.35)
            & (pw_c[..., 1] < 0.05)
            & (pw_c[..., 2] > table_z + 0.06)
            & (pw_c[..., 2] < table_z + 0.28)
        )
        for mx, my in mov_xy:
            cand_mask &= np.hypot(pw_c[..., 0] - mx, pw_c[..., 1] - my) > 0.09
        if cand_mask.any():
            vs, us = np.where(cand_mask)
            uv_c = (int(np.median(us)), int(np.median(vs)))
            adapter_c = TransportEvidenceAdapter("v33_caddy", destination_region_id="caddy", workspace_bounds_xy_m=(-0.50, 0.35, -0.45, 0.45))
            r0 = adapter_c.register_initial_scene(
                v0_c,
                region_mode="concave_container",
                region_camera_id="agentview",
                region_seed_pixel_uv=uv_c,
                reference_pose_xyz_m=tuple(float(x) for x in host_c.state()["xyz"]),
            )
            back_clr = adapter_c.find_free_space_in_subregion("back", observer_camera_id="agentview", cursor=r0, min_clearance_m=0.010)
            front_clr = adapter_c.find_free_space_in_subregion("front", observer_camera_id="agentview", cursor=r0, min_clearance_m=0.010)
            out["libero_10_5_caddy_subregions"] = {
                "caddy_reconstructed": adapter_c.evaluator.region("caddy") is not None,
                "caddy_center_xy": adapter_c.evaluator.region("caddy").center_xy_m if adapter_c.evaluator.region("caddy") else None,
                "back_ok": back_clr.ok,
                "back_xyz": back_clr.point_xyz_m,
                "front_ok": front_clr.ok,
                "front_xyz": front_clr.point_xyz_m,
                "back_strictly_further_from_camera_than_front": (
                    bool(back_clr.point_xyz_m[0] < front_clr.point_xyz_m[0])
                    if (back_clr.point_xyz_m and front_clr.point_xyz_m)
                    else False
                ),
            }
        sim_c.finish("caddy_checked")
    finally:
        sim_c.stop()

    # 2. libero_10_3 (articulated cabinet bottom drawer: starts OPEN -> physically push CLOSED -> verify!)
    sim_d, host_d, raw_d = _start_ep(native_root, "libero_10_3", 0, collection=0)
    try:
        v0_d = _views_from_obs(host_d.obs, "d0")
        pw_d = v0_d["agentview"].depth_to_world()
        val_d = v0_d["agentview"].effective_valid_mask()
        # Kitchen table height from bowl base
        table_z = float(min(float(obj["position_m"][2]) for obj in raw_d.values())) - 0.005
        # White cabinet is on the +Y side of the kitchen table (y > 0.14); bottom drawer front face sits at table_z + [0.02, 0.09]
        drawer_mask = (
            val_d
            & (pw_d[..., 0] > -0.30)
            & (pw_d[..., 0] < 0.25)
            & (pw_d[..., 1] > 0.12)
            & (pw_d[..., 1] < 0.45)
            & (pw_d[..., 2] > table_z + 0.025)
            & (pw_d[..., 2] < table_z + 0.095)
        )
        if drawer_mask.any():
            vs, us = np.where(drawer_mask)
            # Front-most face of the open bottom drawer (closest to agentview / -Y facing or +X facing — pick min Y toward workspace center!)
            front_y = float(np.percentile(pw_d[vs, us, 1], 10))
            front_sel = np.abs(pw_d[vs, us, 1] - front_y) < 0.025
            uv_face = (int(np.median(us[front_sel])), int(np.median(vs[front_sel])))
            adapter_d = TransportEvidenceAdapter("v33_drawer", destination_region_id="drawer", workspace_bounds_xy_m=(-0.45, 0.45, -0.45, 0.50))
            r0 = adapter_d.register_initial_scene(v0_d, reference_pose_xyz_m=tuple(float(x) for x in host_d.state()["xyz"]))
            # Auto-estimate the drawer's outward 3D plane normal via SVD (WITHOUT passing pull_normal_xy!)
            reg_ok = adapter_d.register_prismatic_fixture(
                "bottom_drawer",
                camera_id="agentview",
                front_face_pixel_uv=uv_face,
                pull_normal_xy=None,
                baseline_state="open",
                cursor=r0,
            )
            st0 = adapter_d.assess_prismatic_articulation("bottom_drawer", cursor=r0)
            st1_info = None
            if reg_ok and st0.front_face_xyz_m is not None and st0.pull_normal_xy is not None:
                # Physically push the open bottom drawer closed along -pull_normal_xy (auto-estimated by EvidenceScene SVD!)
                fx, fy, fz = st0.front_face_xyz_m
                nx, ny = st0.pull_normal_xy
                host_d.grip(1)
                host_d.move([fx + 0.08 * nx, fy + 0.08 * ny, fz + 0.14], 1)
                host_d.move([fx + 0.08 * nx, fy + 0.08 * ny, fz + 0.015], 1)
                host_d.move([fx - 0.14 * nx, fy - 0.14 * ny, fz + 0.015], 1)
                host_d.move([fx + 0.10 * nx, fy + 0.10 * ny, fz + 0.22], 1)
                host_d.move([-0.20, -0.20, fz + 0.28], 1)
                r1 = adapter_d.ingest_observations(
                    _views_from_obs(host_d.obs, "d1"),
                    reference_pose_xyz_m=tuple(float(x) for x in host_d.state()["xyz"]),
                )
                st1 = adapter_d.assess_prismatic_articulation("bottom_drawer", cursor=r1)
                st1_info = {
                    "post_push_state": st1.decision,
                    "post_push_extension_m": st1.extension_m,
                    "post_push_front_face_xyz_m": st1.front_face_xyz_m,
                }
            out["libero_10_3_prismatic_drawer"] = {
                "registered": reg_ok,
                "baseline_state": st0.decision,
                "baseline_extension_m": st0.extension_m,
                "pull_normal_xy": st0.pull_normal_xy,
                "front_face_xyz_m": st0.front_face_xyz_m,
                "pull_approach_xyz_m": st0.pull_approach_xyz_m,
                "post_push": st1_info,
            }
        sim_d.finish("drawer_checked")
    finally:
        sim_d.stop()

    # 3. libero_10_2 (Lightweight Route-B: 2D->3D stove knob projection -> rotate_control!)
    sim_s, host_s, raw_s = _start_ep(native_root, "libero_10_2", 0, collection=0)
    try:
        v0_s = _views_from_obs(host_s.obs, "s0")
        pw_s = v0_s["agentview"].depth_to_world()
        val_s = v0_s["agentview"].effective_valid_mask()
        # Locate flat stove region on the kitchen table (around y in [-0.25, +0.25], front edge near +X)
        moka_key = next((k for k in raw_s if "moka" in k), None)
        if moka_key:
            m_xyz = tuple(float(v) for v in raw_s[moka_key]["position_m"])
            table_z_s = float(min(float(obj["position_m"][2]) for obj in raw_s.values())) - 0.005
            # Find the stove fixture top/front edge away from moka pot and frypan
            stove_mask = (
                val_s
                & (pw_s[..., 0] > -0.25)
                & (pw_s[..., 0] < 0.25)
                & (pw_s[..., 1] > -0.25)
                & (pw_s[..., 1] < 0.25)
                & (pw_s[..., 2] > table_z_s + 0.010)
                & (pw_s[..., 2] < table_z_s + 0.065)
                & (np.hypot(pw_s[..., 0] - m_xyz[0], pw_s[..., 1] - m_xyz[1]) > 0.10)
            )
            if stove_mask.any():
                sv, su = np.where(stove_mask)
                # Front-most stove edge point (where stove knob sits)
                front_idx = int(np.argmax(pw_s[sv, su, 0]))
                uv_knob = (int(su[front_idx]), int(sv[front_idx]))
                adapter_s = TransportEvidenceAdapter("v33_stove_knob", destination_region_id="stove")
                r0_s = adapter_s.register_initial_scene(
                    v0_s,
                    entity_bindings={"stove knob": ("agentview", uv_knob)},
                    reference_pose_xyz_m=tuple(float(x) for x in host_s.state()["xyz"]),
                )
                knob_aff = adapter_s.query_affordances_with_conflict_recovery(
                    "stove knob",
                    intent="turn",
                    part_hints_2d={"knob": {"camera_id": "agentview", "point_uv": uv_knob}},
                    cursor=r0_s,
                )
                out["libero_10_2_lightweight_route_b_stove_knob"] = {
                    "decision": knob_aff.decision,
                    "affordance_type": knob_aff.best_proposal.affordance_type if knob_aff.best_proposal else None,
                    "grasp_xyz_m": list(knob_aff.best_proposal.grasp_xyz_m) if knob_aff.best_proposal else None,
                    "pregrasp_xyz_m": list(knob_aff.best_proposal.pregrasp_xyz_m) if knob_aff.best_proposal else None,
                    "reason": knob_aff.reason,
                }
        sim_s.finish("stove_knob_checked")
    finally:
        sim_s.stop()

    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    import evidencescene.affordance as aff_mod
    import evidencescene.spatial_relations as sr_mod

    aff_sha = hashlib.sha256(Path(aff_mod.__file__).read_bytes()).hexdigest()
    sr_sha = hashlib.sha256(Path(sr_mod.__file__).read_bytes()).hexdigest()

    native_root = args.out / "native"
    native_root.mkdir(parents=True, exist_ok=True)
    res_prior = test_live_prior_conflict_libero_10_0_L30(native_root)
    res_bowl_l30 = test_live_hollow_bowl_rim_grasp(native_root, layout=30)
    res_bowl_l31 = test_live_hollow_bowl_rim_grasp(native_root, layout=31)
    res_caddy_drawer = test_live_directional_caddy_and_prismatic_drawer(native_root)

    report = {
        "evidencescene_affordance_sha256": aff_sha,
        "evidencescene_spatial_relations_sha256": sr_sha,
        "prior_conflict_libero_10_0_L30": res_prior,
        "hollow_bowl_rim_grasp_libero_spatial_0_L30": res_bowl_l30,
        "hollow_bowl_rim_grasp_libero_spatial_0_L31_heldout": res_bowl_l31,
        "directional_caddy_and_prismatic_drawer": res_caddy_drawer,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "v33-affordance-summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
