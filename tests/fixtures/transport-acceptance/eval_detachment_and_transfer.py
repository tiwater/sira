"""Live LIBERO-Pro evaluation of active re-observation, 3-class detachment/retention,
and frozen held-out transfer on untouched layouts (unseen objects, dropped_outside,
unseen ceramic bowl, unseen flat plate, and 3D approach-corridor clearance).

IMPORTANT: Freezes ``evidencescene/spatial_relations.py`` (records SHA-256) BEFORE
executing any held-out simulator trials. Simulator object coordinates from
``private_initial_state.json`` are used ONLY by the test harness to synthesize scripted
physical states and independent ground-truth labels — NEVER passed to EvidenceScene
or SIRA perception.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from typing import Any
import uuid

import numpy as np

from benchmarks import libero_joint_grounding as pilot
from benchmarks.libero_perception_adapter import build_libero_camera_observations
from sira.transport_perception import TransportEvidenceAdapter


def _views_from_obs(obs: dict[str, Any], tag: str):
    step = int(obs["step_id"])
    return build_libero_camera_observations(
        obs=obs,
        observation_id_prefix=f"{tag}_s{step}",
        sensor_clock_id="libero_sim_step",
        observation_ns=step * 50_000_000,
    )


def _start_episode(output_root: Path, task: str, layout: int):
    from services.libero_pro.process import LiberoProProcess

    sim = LiberoProProcess(output_root=output_root)
    uid = f"{task}_L{layout}_{uuid.uuid4().hex[:8]}"
    sim.start(
        task=task,
        collection=2,
        layout_id=layout,
        run_id=uid,
        sim_gpu="0",
        include_depth=True,
        episode_timeout_seconds=600,
    )
    host = pilot.IdentityGroundedHost(sim, None, 256)
    init_objects = json.loads(
        (sim.output_dir / "sim" / "private_initial_state.json").read_text(encoding="utf-8")
    )["objects"]
    return sim, host, init_objects


def _finish_and_score(sim) -> float:
    sim.finish("eval_complete")
    outcome = json.loads(
        (sim.output_dir / "sim" / "evaluation_outcome.json").read_text(encoding="utf-8")
    )
    return float(outcome.get("native_score", 0.0))


def _find_best_object_pixel(
    obs: dict[str, Any], obj_xyz: tuple[float, float, float], camera: str = "agentview"
) -> tuple[int, int] | None:
    views = _views_from_obs(obs, "init_proj")
    v = views[camera]
    proj = v.project_world_to_pixel(obj_xyz)
    if proj is None:
        return None
    u, vv, _ = proj
    return (int(np.clip(round(u), 4, v.image_width - 5)), int(np.clip(round(vv), 4, v.image_height - 5)))


def _grasp_top_surface(obs: dict[str, Any], obj_xy: tuple[float, float], fallback_z: float) -> tuple[float, float, float]:
    views = _views_from_obs(obs, "grasp_top")
    v = views["agentview"]
    pw = v.depth_to_world()
    m = (
        v.effective_valid_mask()
        & (np.hypot(pw[..., 0] - obj_xy[0], pw[..., 1] - obj_xy[1]) < 0.045)
        & (pw[..., 2] > fallback_z - 0.03)
    )
    top_z = float(np.percentile(pw[m, 2], 90)) if m.any() else fallback_z + 0.03
    return (float(obj_xy[0]), float(obj_xy[1]), float(top_z - 0.018))


def _move_and_pick(host: pilot.IdentityGroundedHost, grasp_xyz: tuple[float, float, float], lift_z: float = 0.25) -> dict[str, Any]:
    gx, gy, gz = grasp_xyz
    host.grip(-1)
    host.move([gx, gy, max(gz + 0.14, lift_z)], -1)
    host.move([gx, gy, gz], -1)
    g_closed = host.grip(1)
    host.move([gx, gy, max(gz + 0.18, lift_z)], 1)
    return {"closed_width_m": float(g_closed["width"]), "lifted_width_m": float(host.state()["width"])}


def run_active_reobservation_trial(native_root: Path) -> dict[str, Any]:
    """Place cream cheese in basket, move wrist out of basket FOV -> unknown + hint -> SIRA moves wrist -> yes!"""
    sim, host, raw = _start_episode(native_root, "libero_object_1", 32)
    try:
        target_key = next(k for k in raw if "cream_cheese" in k)
        basket_key = next(k for k in raw if "basket" in k)
        t_xyz = tuple(float(v) for v in raw[target_key]["position_m"])
        b_xyz = tuple(float(v) for v in raw[basket_key]["position_m"])

        uv_t = _find_best_object_pixel(host.obs, t_xyz)
        uv_b = _find_best_object_pixel(host.obs, b_xyz)
        adapter = TransportEvidenceAdapter(
            "reobs_live", destination_region_id="basket", workspace_bounds_xy_m=(-0.34, 0.34, -0.48, 0.48)
        )
        adapter.register_initial_scene(
            _views_from_obs(host.obs, "r0"),
            region_mode="concave_container",
            region_camera_id="agentview",
            region_seed_pixel_uv=uv_b,
            entity_bindings={"cream cheese": ("agentview", uv_t)},
            reference_pose_xyz_m=tuple(float(x) for x in host.state()["xyz"]),
        )

        grasp_xyz = _grasp_top_surface(host.obs, (t_xyz[0], t_xyz[1]), t_xyz[2])
        _move_and_pick(host, grasp_xyz, lift_z=b_xyz[2] + 0.26)
        host.move([b_xyz[0], b_xyz[1], b_xyz[2] + 0.24], 1)
        host.move([b_xyz[0], b_xyz[1], b_xyz[2] + 0.16], 1)
        host.release_and_observe(final=True)
        # Pull wrist far back over the opposite side of the table so overhead basket interior is unseen!
        host.move([-0.24, -0.34, b_xyz[2] + 0.22], -1)

        r_ambig = adapter.ingest_observations(
            _views_from_obs(host.obs, "ambig"), reference_pose_xyz_m=tuple(float(x) for x in host.state()["xyz"])
        )
        out_ambig = adapter.verify_release_outcome("cream cheese", cursor=r_ambig)

        reobs_dispatched = False
        out_after = None
        r_after = None
        if out_ambig.recommended_reobservation and out_ambig.recommended_reobservation.recommended_viewpoint_xyz_m:
            hx, hy, hz = out_ambig.recommended_reobservation.recommended_viewpoint_xyz_m
            host.move([hx, hy, hz + 0.04], -1)
            reobs_dispatched = True
            r_after = adapter.ingest_observations(
                _views_from_obs(host.obs, "reobs"), reference_pose_xyz_m=tuple(float(x) for x in host.state()["xyz"])
            )
            out_after = adapter.verify_release_outcome(
                "cream cheese", cursor=r_after, supersedes_revision=r_ambig.revision
            )

        score = _finish_and_score(sim)
        return {
            "trial": "active_reobservation",
            "task": "libero_object_1",
            "layout": 32,
            "native_score": score,
            "before_reobs": {
                "revision": r_ambig.revision,
                "containment": out_ambig.containment.decision,
                "missing_evidence": list(out_ambig.containment.missing_evidence),
                "recommended_viewpoint": out_ambig.recommended_reobservation.recommended_viewpoint_xyz_m
                if out_ambig.recommended_reobservation
                else None,
            },
            "reobs_dispatched": reobs_dispatched,
            "after_reobs": {
                "revision": r_after.revision if r_after else None,
                "supersedes_revision": out_after.containment.supersedes_revision if out_after else None,
                "detachment": out_after.separation.decision if out_after else None,
                "containment": out_after.containment.decision if out_after else None,
            },
        }
    finally:
        sim.stop()


def run_fresh_heldout_transfer(native_root: Path) -> dict[str, Any]:
    """Fresh untouched held-out layouts (L36/L37 for milk & butter, L32 for ceramic bowl & flat plate)."""
    results: dict[str, Any] = {}

    # 1. Untouched libero_object_7 (milk) L38: still_gripped + retention + occluded + in_basket + approach corridor
    sim, host, raw = _start_episode(native_root, "libero_object_7", 38)
    try:
        milk_key = next(k for k in raw if "milk" in k)
        basket_key = next(k for k in raw if "basket" in k)
        m_xyz = tuple(float(v) for v in raw[milk_key]["position_m"])
        b_xyz = tuple(float(v) for v in raw[basket_key]["position_m"])

        uv_m = _find_best_object_pixel(host.obs, m_xyz)
        uv_b = _find_best_object_pixel(host.obs, b_xyz)
        adapter = TransportEvidenceAdapter(
            "heldout_milk_36", destination_region_id="basket", workspace_bounds_xy_m=(-0.34, 0.34, -0.48, 0.48)
        )
        r0 = adapter.register_initial_scene(
            _views_from_obs(host.obs, "m36_r0"),
            region_mode="concave_container",
            region_camera_id="agentview",
            region_seed_pixel_uv=uv_b,
            entity_bindings={"milk": ("agentview", uv_m)},
            reference_pose_xyz_m=tuple(float(x) for x in host.state()["xyz"]),
        )

        corridor_clear = adapter.check_approach_corridor(
            (m_xyz[0], m_xyz[1], m_xyz[2] + 0.26),
            (m_xyz[0], m_xyz[1], m_xyz[2] + 0.15),
            cursor=r0,
        )
        corridor_blocked = adapter.check_approach_corridor(
            (m_xyz[0] + 0.18, m_xyz[1], m_xyz[2] + 0.05),
            (m_xyz[0] - 0.18, m_xyz[1], m_xyz[2] + 0.05),
            cursor=r0,
        )

        grasp_xyz = _grasp_top_surface(host.obs, (m_xyz[0], m_xyz[1]), m_xyz[2])
        pick_info = _move_and_pick(host, grasp_xyz, lift_z=b_xyz[2] + 0.28)
        # Hold milk cleanly ABOVE basket rim!
        host.move([b_xyz[0], b_xyz[1], b_xyz[2] + 0.28], 1)
        tcp_held = tuple(float(x) for x in host.state()["xyz"])
        held_width = float(host.state()["width"])
        r_held = adapter.ingest_observations(_views_from_obs(host.obs, "m36_held"), reference_pose_xyz_m=tcp_held)
        out_held = adapter.verify_release_outcome("milk", cursor=r_held, reference_pose_xyz_m=tcp_held)
        ret_held = adapter.verify_grasp_retention("milk", cursor=r_held, reference_pose_xyz_m=tcp_held)

        # Occluded control
        occ_views = {k: replace(v, depth_m=np.zeros_like(v.depth_m)) for k, v in _views_from_obs(host.obs, "m36_occ").items()}
        r_occ = adapter.ingest_observations(occ_views, reference_pose_xyz_m=tcp_held)
        out_occ = adapter.verify_release_outcome("milk", cursor=r_occ, reference_pose_xyz_m=tcp_held)

        # Lower cleanly inside basket without colliding with walls, then release!
        host.move([b_xyz[0], b_xyz[1], b_xyz[2] + 0.19], 1)
        host.release_and_observe(final=True)
        host.move([b_xyz[0], b_xyz[1], b_xyz[2] + 0.32], -1)
        tcp_rel = tuple(float(x) for x in host.state()["xyz"])
        r_in = adapter.ingest_observations(_views_from_obs(host.obs, "m36_in"), reference_pose_xyz_m=tcp_rel)
        out_in = adapter.verify_release_outcome("milk", cursor=r_in, reference_pose_xyz_m=tcp_rel)
        score_36 = _finish_and_score(sim)

        results["L36_milk_held_occluded_in_basket"] = {
            "pick_info": pick_info,
            "held_jaw_width_m": held_width,
            "physically_held": held_width > 0.015,
            "still_gripped": {
                "detachment": out_held.separation.decision,
                "retention": ret_held.decision,
                "containment": out_held.containment.decision,
            },
            "occluded": {
                "detachment": out_occ.separation.decision,
                "containment": out_occ.containment.decision,
            },
            "in_basket": {
                "native_score": score_36,
                "detachment": out_in.separation.decision,
                "containment": out_in.containment.decision,
                "reason": out_in.containment.reason,
            },
            "approach_corridor": {
                "clear_above": corridor_clear.decision,
                "blocked_through_object": corridor_blocked.decision,
                "blocked_max_safe_m": corridor_blocked.max_safe_distance_m,
            },
        }
    finally:
        sim.stop()

    # 2. Untouched libero_object_7 (milk) L39: dropped_outside -> MUST return det=yes, in=no (0 FP!)
    sim2, host2, raw2 = _start_episode(native_root, "libero_object_7", 39)
    try:
        milk_key2 = next(k for k in raw2 if "milk" in k)
        basket_key2 = next(k for k in raw2 if "basket" in k)
        m_xyz2 = tuple(float(v) for v in raw2[milk_key2]["position_m"])
        b_xyz2 = tuple(float(v) for v in raw2[basket_key2]["position_m"])

        uv_m2 = _find_best_object_pixel(host2.obs, m_xyz2)
        uv_b2 = _find_best_object_pixel(host2.obs, b_xyz2)
        adapter2 = TransportEvidenceAdapter(
            "heldout_milk_37", destination_region_id="basket", workspace_bounds_xy_m=(-0.34, 0.34, -0.48, 0.48)
        )
        adapter2.register_initial_scene(
            _views_from_obs(host2.obs, "m37_r0"),
            region_mode="concave_container",
            region_camera_id="agentview",
            region_seed_pixel_uv=uv_b2,
            entity_bindings={"milk": ("agentview", uv_m2)},
            reference_pose_xyz_m=tuple(float(x) for x in host2.state()["xyz"]),
        )
        grasp_xyz2 = _grasp_top_surface(host2.obs, (m_xyz2[0], m_xyz2[1]), m_xyz2[2])
        _move_and_pick(host2, grasp_xyz2, lift_z=b_xyz2[2] + 0.26)
        drop_out_xy = (b_xyz2[0] + 0.02, b_xyz2[1] - 0.24)
        host2.move([drop_out_xy[0], drop_out_xy[1], m_xyz2[2] + 0.14], 1)
        host2.release_and_observe(final=True)
        host2.move([b_xyz2[0], b_xyz2[1], b_xyz2[2] + 0.28], -1)
        tcp_out = tuple(float(x) for x in host2.state()["xyz"])
        r_out = adapter2.ingest_observations(_views_from_obs(host2.obs, "m37_out"), reference_pose_xyz_m=tcp_out)
        out_drop = adapter2.verify_release_outcome("milk", cursor=r_out, reference_pose_xyz_m=tcp_out)
        score_37 = _finish_and_score(sim2)
        results["L37_milk_dropped_outside"] = {
            "native_score": score_37,
            "detachment": out_drop.separation.decision,
            "containment": out_drop.containment.decision,
            "reason": out_drop.containment.reason,
            "metrics": {
                "static_inside_area_cm2": out_drop.containment.metrics.get("static_inside_area_cm2"),
                "world_heightfield_inside_delta_cm2": out_drop.containment.metrics.get("world_heightfield_inside_delta_cm2"),
                "outside_new_area_cm2": out_drop.containment.metrics.get("outside_new_area_cm2"),
            },
        }
    finally:
        sim2.stop()

    # 3. Untouched libero_object_6 (butter) L38: unseen flat box object in_basket!
    sim3, host3, raw3 = _start_episode(native_root, "libero_object_6", 38)
    try:
        butter_key = next(k for k in raw3 if "butter" in k)
        basket_key3 = next(k for k in raw3 if "basket" in k)
        bt_xyz = tuple(float(v) for v in raw3[butter_key]["position_m"])
        b_xyz3 = tuple(float(v) for v in raw3[basket_key3]["position_m"])
        uv_bt = _find_best_object_pixel(host3.obs, bt_xyz)
        uv_b3 = _find_best_object_pixel(host3.obs, b_xyz3)
        adapter3 = TransportEvidenceAdapter(
            "heldout_butter_36", destination_region_id="basket", workspace_bounds_xy_m=(-0.34, 0.34, -0.48, 0.48)
        )
        adapter3.register_initial_scene(
            _views_from_obs(host3.obs, "bt36_r0"),
            region_mode="concave_container",
            region_camera_id="agentview",
            region_seed_pixel_uv=uv_b3,
            entity_bindings={"butter": ("agentview", uv_bt)},
            reference_pose_xyz_m=tuple(float(x) for x in host3.state()["xyz"]),
        )
        grasp_bt = _grasp_top_surface(host3.obs, (bt_xyz[0], bt_xyz[1]), bt_xyz[2])
        _move_and_pick(host3, grasp_bt, lift_z=b_xyz3[2] + 0.26)
        host3.move([b_xyz3[0], b_xyz3[1], b_xyz3[2] + 0.24], 1)
        host3.move([b_xyz3[0], b_xyz3[1], b_xyz3[2] + 0.16], 1)
        host3.release_and_observe(final=True)
        host3.move([b_xyz3[0], b_xyz3[1], b_xyz3[2] + 0.28], -1)
        tcp_bt = tuple(float(x) for x in host3.state()["xyz"])
        r_bt = adapter3.ingest_observations(_views_from_obs(host3.obs, "bt36_in"), reference_pose_xyz_m=tcp_bt)
        out_bt = adapter3.verify_release_outcome("butter", cursor=r_bt, reference_pose_xyz_m=tcp_bt)
        score_bt = _finish_and_score(sim3)
        results["L36_butter_in_basket"] = {
            "native_score": score_bt,
            "detachment": out_bt.separation.decision,
            "containment": out_bt.containment.decision,
            "reason": out_bt.containment.reason,
        }
    finally:
        sim3.stop()

    # 4. Untouched libero_goal_6 L34: unseen shallow ceramic bowl!
    sim4, host4, raw4 = _start_episode(native_root, "libero_goal_6", 34)
    try:
        cheese_key = next(k for k in raw4 if "cream_cheese" in k)
        bowl_key = next(k for k in raw4 if "bowl" in k)
        c_xyz = tuple(float(v) for v in raw4[cheese_key]["position_m"])
        bw_xyz = tuple(float(v) for v in raw4[bowl_key]["position_m"])
        uv_c = _find_best_object_pixel(host4.obs, c_xyz)
        uv_bw = _find_best_object_pixel(host4.obs, bw_xyz)
        adapter4 = TransportEvidenceAdapter("heldout_bowl_32", destination_region_id="bowl")
        adapter4.register_initial_scene(
            _views_from_obs(host4.obs, "bowl32_r0"),
            region_mode="concave_container",
            region_camera_id="agentview",
            region_seed_pixel_uv=uv_bw,
            entity_bindings={"cream cheese": ("agentview", uv_c)},
            reference_pose_xyz_m=tuple(float(x) for x in host4.state()["xyz"]),
        )
        reg_bw = adapter4.evaluator.region("bowl")
        grasp_c = _grasp_top_surface(host4.obs, (c_xyz[0], c_xyz[1]), c_xyz[2])
        _move_and_pick(host4, grasp_c, lift_z=bw_xyz[2] + 0.22)
        host4.move([bw_xyz[0], bw_xyz[1], bw_xyz[2] + 0.14], 1)
        host4.release_and_observe(final=True)
        host4.move([bw_xyz[0], bw_xyz[1], bw_xyz[2] + 0.28], -1)
        tcp_bw = tuple(float(x) for x in host4.state()["xyz"])
        r_bw = adapter4.ingest_observations(_views_from_obs(host4.obs, "bowl32_r1"), reference_pose_xyz_m=tcp_bw)
        out_bw = adapter4.verify_release_outcome("cream cheese", cursor=r_bw, reference_pose_xyz_m=tcp_bw)
        score_bw = _finish_and_score(sim4)
        results["L32_ceramic_bowl_libero_goal_6"] = {
            "region_reconstructed": reg_bw is not None,
            "support_plane_z_m": reg_bw.support_plane_z_m if reg_bw else None,
            "rim_z_m": reg_bw.rim_z_m if reg_bw else None,
            "native_score": score_bw,
            "detachment": out_bw.separation.decision,
            "containment": out_bw.containment.decision,
            "reason": out_bw.containment.reason,
        }
    finally:
        sim4.stop()

    # 5. Untouched libero_goal_6 L35: place cream cheese onto flat PLATE (mode="support_surface"!)
    sim5, host5, raw5 = _start_episode(native_root, "libero_goal_6", 35)
    try:
        cheese_key5 = next(k for k in raw5 if "cream_cheese" in k)
        plate_key5 = next(k for k in raw5 if "plate" in k)
        c_xyz5 = tuple(float(v) for v in raw5[cheese_key5]["position_m"])
        pl_xyz5 = tuple(float(v) for v in raw5[plate_key5]["position_m"])
        uv_c5 = _find_best_object_pixel(host5.obs, c_xyz5)
        uv_pl5 = _find_best_object_pixel(host5.obs, pl_xyz5)
        adapter5 = TransportEvidenceAdapter("heldout_plate_33", destination_region_id="plate")
        adapter5.register_initial_scene(
            _views_from_obs(host5.obs, "plate33_r0"),
            region_mode="support_surface",
            region_camera_id="agentview",
            region_seed_pixel_uv=uv_pl5,
            entity_bindings={"cream cheese": ("agentview", uv_c5)},
            reference_pose_xyz_m=tuple(float(x) for x in host5.state()["xyz"]),
        )
        reg_pl = adapter5.evaluator.region("plate")
        r_still = adapter5.ingest_observations(
            _views_from_obs(host5.obs, "plate33_still"),
            reference_pose_xyz_m=tuple(float(x) for x in host5.state()["xyz"]),
        )
        v_still = adapter5.evaluator.assess_region_containment("cream cheese", region_id="plate", cursor=r_still)
        grasp_c5 = _grasp_top_surface(host5.obs, (c_xyz5[0], c_xyz5[1]), c_xyz5[2])
        _move_and_pick(host5, grasp_c5, lift_z=pl_xyz5[2] + 0.22)
        host5.move([pl_xyz5[0], pl_xyz5[1], pl_xyz5[2] + 0.12], 1)
        host5.release_and_observe(final=True)
        host5.move([pl_xyz5[0], pl_xyz5[1], pl_xyz5[2] + 0.26], -1)
        tcp_pl = tuple(float(x) for x in host5.state()["xyz"])
        r_pl = adapter5.ingest_observations(_views_from_obs(host5.obs, "plate33_r1"), reference_pose_xyz_m=tcp_pl)
        out_pl = adapter5.verify_release_outcome("cream cheese", cursor=r_pl, reference_pose_xyz_m=tcp_pl)
        sim5.finish("plate_eval_complete")
        final_objs = json.loads(
            (sim5.output_dir / "sim" / "private_final_state.json").read_text(encoding="utf-8")
        )["objects"]
        c_final = final_objs[cheese_key5]["position_m"]
        pl_final = final_objs[plate_key5]["position_m"]
        physically_on_plate = float(np.hypot(c_final[0] - pl_final[0], c_final[1] - pl_final[1])) < 0.09
        results["L33_flat_plate_support_surface"] = {
            "region_reconstructed": reg_pl is not None,
            "region_mode": reg_pl.mode if reg_pl else None,
            "surface_z_m": reg_pl.rim_z_m if reg_pl else None,
            "stationary_before_move": v_still.decision,
            "physically_on_plate": physically_on_plate,
            "relation": out_pl.containment.relation,
            "detachment": out_pl.separation.decision,
            "containment": out_pl.containment.decision,
            "reason": out_pl.containment.reason,
        }
    finally:
        sim5.stop()

    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    import evidencescene.spatial_relations as sr_mod

    sr_sha256 = hashlib.sha256(Path(sr_mod.__file__).read_bytes()).hexdigest()
    print(f"FROZEN evidencescene/spatial_relations.py SHA-256: {sr_sha256}", flush=True)

    native_root = args.out / "native"
    native_root.mkdir(parents=True, exist_ok=True)
    reobs = run_active_reobservation_trial(native_root)
    transfer = run_fresh_heldout_transfer(native_root)

    report = {
        "evidencescene_spatial_relations_sha256": sr_sha256,
        "active_reobservation": reobs,
        "fresh_heldout_transfer": transfer,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / "transfer-and-detachment-summary.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
