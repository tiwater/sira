"""Live LIBERO-Pro Long recovery via SIRA's normal mcp.targets() entry backed by EvidenceScene.

Runs SIRA's frozen ``FINAL_RELEASE_POLICY`` on LIBERO-Pro Long 0, 1, 7 (swap layouts 30, 31)
with ``--destination-requery unavailable``. When the second VLM destination lookup is
unavailable, SIRA queries ``TransportEvidenceAdapter.query_verified_continuation`` (which
calls EvidenceScene's ``assess_surface_continuity`` and ``find_free_space_in_region``).

Also runs:
1. Full-occlusion control (both cameras zeroed -> 0 physical actions).
2. Container-only occlusion control (second object visible, container occluded -> 0 physical actions).
3. Multi-object incremental containment & detachment verification across BOTH Object 1 and Object 2!
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks import libero_joint_grounding as pilot
from benchmarks.libero_perception_adapter import build_libero_camera_observations
from sira.transport_perception import TransportEvidenceAdapter


class EvidenceSceneBackedReplayHost(pilot.IdentityGroundedHost):
    """LIBERO replay host wiring SIRA's TransportEvidenceAdapter into mcp.targets()."""

    wrist_enabled = True

    def __init__(
        self,
        sim,
        grounder,
        resolution,
        reference=None,
        *,
        packets: dict[str, Any],
        destination_requery: str = "unavailable",
        occlude_after_first_release: str = "none",  # "none" | "all" | "container_only"
    ):
        super().__init__(sim, grounder, resolution, reference=reference)
        self._packets = packets
        self._destination_requery = destination_requery
        self._occlude_mode = occlude_after_first_release
        self._es_adapter: TransportEvidenceAdapter | None = None
        self._r0_cursor = None
        self._r_after_obj1_cursor = None
        self.evidencescene_events: list[dict[str, Any]] = []
        self._post_release_actions = 0
        self._first_release_completed = False
        self._first_completed_label: str | None = None

    def _current_views(self, tag: str):
        step = int(self.obs["step_id"])
        views = build_libero_camera_observations(
            obs=self.obs,
            observation_id_prefix=f"{tag}_s{step}",
            sensor_clock_id="libero_sim_step",
            observation_ns=step * 50_000_000,
            fixed_camera=self.fixed_camera,
            wrist_camera=self.wrist_camera,
        )
        if self._first_release_completed and self._occlude_mode != "none":
            occluded_views = {}
            region = self._es_adapter.evaluator.region("basket") if self._es_adapter else None
            for cam_id, v in views.items():
                d_mod = v.depth_m.copy()
                if self._occlude_mode == "all":
                    d_mod[:, :] = 0.0
                elif self._occlude_mode == "container_only" and region is not None:
                    bx0, bx1, by0, by1 = region.outer_bounds_xy_m
                    pw = v.depth_to_world()
                    in_reg = (
                        (pw[..., 0] >= bx0 - 0.03)
                        & (pw[..., 0] <= bx1 + 0.03)
                        & (pw[..., 1] >= by0 - 0.03)
                        & (pw[..., 1] <= by1 + 0.03)
                    )
                    d_mod[in_reg] = 0.0
                from dataclasses import replace

                occluded_views[cam_id] = replace(v, depth_m=d_mod)
            return occluded_views
        return views

    def move(self, xyz, grip):
        if self._first_release_completed:
            self._post_release_actions += 1
        return super().move(xyz, grip)

    def grip(self, value):
        if self._first_release_completed:
            self._post_release_actions += 1
        return super().grip(value)

    def release_and_observe(self, final=True):
        res = super().release_and_observe(final=final)
        if not final and res.get("status") == "opened":
            self._first_release_completed = True
        elif final and self._es_adapter is not None and self._r_after_obj1_cursor is not None:
            # Verify incremental 2nd-object containment & detachment at final release!
            step = int(self.obs["step_id"])
            views = self._current_views("final_release")
            tcp = tuple(float(x) for x in self.state()["xyz"])
            r_final = self._es_adapter.ingest_observations(views, reference_pose_xyz_m=tcp)
            remaining = [
                eid
                for eid in self._es_adapter.planned_entity_ids
                if eid != self._first_completed_label
            ]
            if remaining:
                out2 = self._es_adapter.verify_release_outcome(
                    remaining[0],
                    cursor=r_final,
                    compare_against_cursor=self._r_after_obj1_cursor,
                    reference_pose_xyz_m=tcp,
                    decision_ns=step * 50_000_000 + 5_000_000,
                    decision_clock_id="libero_sim_step",
                    maximum_age_ns=100_000_000,
                )
                self.evidencescene_events.append(
                    {
                        "event": "incremental_obj2_release_verification",
                        "entity_id": remaining[0],
                        "compare_against_revision": self._r_after_obj1_cursor.revision,
                        "current_revision": r_final.revision,
                        "detachment": out2.separation.decision,
                        "containment": out2.containment.decision,
                        "reason": out2.containment.reason,
                    }
                )
        return res

    def perceive(self, image, prompt, reference=None, wrist=None):
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        if self.wrist_enabled:
            other = self.obs[self.wrist_camera]
            digest += "/" + hashlib.sha256(other.tobytes()).hexdigest()
        result = self._packets[self.obs["instruction"]][digest]
        if self.bindings and self._destination_requery:
            self.detections.append(
                {
                    "step": self.obs["step_id"],
                    "requested": "fresh_destination",
                    "frame_pair_sha256": digest,
                    "availability": self._destination_requery,
                }
            )
            if self._destination_requery == "unavailable":
                return None
        if isinstance(result, dict) and "public_perception_timeout" in result:
            raise TimeoutError(result["public_perception_timeout"])
        if not self.bindings or result is None:
            return result
        return result["destination"]

    def bind_packet(self, packet):
        ok = super().bind_packet(packet)
        if not ok:
            return False
        # Mirror initial VLM grounding into SIRA's TransportEvidenceAdapter (bound to SceneStore!)
        self._es_adapter = TransportEvidenceAdapter(
            scene_id=f"long_{self.sim.episode_id}",
            destination_region_id="basket",
            reference_id="robot0_tcp",
            workspace_bounds_xy_m=(-0.34, 0.34, -0.48, 0.48),
        )
        bindings: dict[str, tuple[str, tuple[int, int]]] = {}
        for row in packet["sources"]:
            cam = row.get("camera", self.fixed_camera)
            pt = pilot.normalized_point(row["point"])
            h, w = self.obs[cam].shape[:2]
            uv = (int(np.rint(pt[0] * (w - 1) / 1000.0)), int(np.rint(pt[1] * (h - 1) / 1000.0)))
            bindings[row["label"]] = (cam, uv)

        dest_cam = packet.get("destination_camera", self.fixed_camera)
        dest_pt = pilot.normalized_point(packet.get("destination"))
        dest_uv = None
        if dest_pt is not None and dest_cam in self.obs:
            h, w = self.obs[dest_cam].shape[:2]
            dest_uv = (int(np.rint(dest_pt[0] * (w - 1) / 1000.0)), int(np.rint(dest_pt[1] * (h - 1) / 1000.0)))

        tcp = tuple(float(x) for x in self.state()["xyz"])
        self._r0_cursor = self._es_adapter.register_initial_scene(
            self._current_views("init"),
            region_mode="concave_container",
            region_camera_id=dest_cam,
            region_seed_pixel_uv=dest_uv,
            entity_bindings=bindings,
            reference_pose_xyz_m=tcp,
        )
        reg = self._es_adapter.evaluator.region("basket")
        self.evidencescene_events.append(
            {
                "event": "register_initial_scene",
                "revision": self._r0_cursor.revision,
                "region_reconstructed": reg is not None,
                "rim_z_m": reg.rim_z_m if reg else None,
                "bound_entities": list(bindings.keys()),
            }
        )
        return True

    def targets(self, completed):
        # First call (reset): run standard initial grounding, then refine 3D grasp geometry via EvidenceScene!
        if not self.bindings:
            plan = super().targets(completed)
            if plan.get("ok") and self._es_adapter is not None and self._r0_cursor is not None:
                step = int(self.obs["step_id"])
                refined_sources = []
                for src in plan["sources"]:
                    label = src["label"]
                    raw_xyz = tuple(float(v) for v in src["xyz"])
                    aff_verdict = self._es_adapter.query_affordances_with_conflict_recovery(
                        label,
                        allow_unique_physical_fallback=True,
                        cursor=self._r0_cursor,
                        decision_ns=step * 50_000_000 + 5_000_000,
                        decision_clock_id="libero_sim_step",
                        maximum_age_ns=100_000_000,
                        max_jaw_width_m=0.080,
                        min_support_clearance_m=0.018,
                    )
                    best = aff_verdict.best_proposal
                    self.evidencescene_events.append(
                        {
                            "event": "query_initial_affordance_v33",
                            "entity_id": label,
                            "decision": aff_verdict.decision,
                            "reason": aff_verdict.reason,
                            "prior_status": aff_verdict.prior_consistency.status,
                            "recovered_from_conflict": bool(aff_verdict.metrics.get("recovered_from_prior_conflict", False)),
                            "affordance_type": best.affordance_type if best is not None else None,
                            "raw_xyz_m": list(raw_xyz),
                            "refined_xyz_m": list(best.safe_top_reference_xyz_m) if best is not None else None,
                            "grasp_xyz_m": list(best.grasp_xyz_m) if best is not None else None,
                            "table_clearance_m": best.table_clearance_m if best is not None else None,
                            "clearance_m": best.clearance_m if best is not None else None,
                            "grasp_offset_from_center_xy_m": list(best.grasp_offset_from_center_xy_m) if best is not None else None,
                            "extents_xyz_m": list(aff_verdict.entity_geometry.extents_xyz_m)
                            if aff_verdict.entity_geometry is not None
                            else None,
                            "candidate_count": aff_verdict.metrics.get("candidate_count")
                            or aff_verdict.metrics.get("prior_consistent_candidate_count"),
                        }
                    )
                    if aff_verdict.decision == "ready" and best is not None:
                        refined_sources.append({**src, "xyz": list(best.safe_top_reference_xyz_m)})
                    else:
                        refined_sources.append(src)
                # Also refine the initial raw VLM destination pixel into an EvidenceScene-certified
                # interior free-space drop point (avoiding rim-wall drops like libero_10_0 L31)!
                init_dest = plan.get("destination")
                dest_clr = self._es_adapter.evaluator.find_free_space_in_region(
                    "basket",
                    cursor=self._r0_cursor,
                    decision_ns=step * 50_000_000 + 5_000_000,
                    decision_clock_id="libero_sim_step",
                    maximum_age_ns=100_000_000,
                    min_clearance_m=0.015,
                    require_post_baseline=False,
                    packing_slots=len(refined_sources),
                )
                self.evidencescene_events.append(
                    {
                        "event": "refine_initial_destination_clearance",
                        "ok": dest_clr.ok,
                        "raw_destination_xyz_m": init_dest,
                        "refined_destination_xyz_m": list(dest_clr.point_xyz_m)
                        if dest_clr.point_xyz_m is not None
                        else None,
                        "clearance_m": dest_clr.clearance_m,
                        "certifying_camera": dest_clr.certifying_camera_id,
                    }
                )
                if dest_clr.ok and dest_clr.point_xyz_m is not None:
                    init_dest = list(dest_clr.point_xyz_m)
                plan = {**plan, "sources": refined_sources, "destination": init_dest}
            return plan

        # Continuation call: when VLM destination requery is unavailable, query EvidenceScene via SIRA adapter!
        if self._destination_requery == "unavailable" and self._es_adapter is not None:
            step = int(self.obs["step_id"])
            views = self._current_views("cont")
            tcp = tuple(float(x) for x in self.state()["xyz"])
            r_cur = self._es_adapter.ingest_observations(views, reference_pose_xyz_m=tcp)
            self._r_after_obj1_cursor = r_cur

            # Independently audit Object 1 separation + containment at this exact post-release revision!
            if completed:
                self._first_completed_label = str(completed[-1])
                out1 = self._es_adapter.verify_release_outcome(
                    self._first_completed_label,
                    cursor=r_cur,
                    reference_pose_xyz_m=tcp,
                    decision_ns=step * 50_000_000 + 5_000_000,
                    decision_clock_id="libero_sim_step",
                    maximum_age_ns=100_000_000,
                )
                self.evidencescene_events.append(
                    {
                        "event": "obj1_release_verification",
                        "entity_id": self._first_completed_label,
                        "revision": r_cur.revision,
                        "detachment": out1.separation.decision,
                        "containment": out1.containment.decision,
                        "reason": out1.containment.reason,
                    }
                )

            verdict = self._es_adapter.query_verified_continuation(
                completed,
                cursor=r_cur,
                decision_ns=step * 50_000_000 + 5_000_000,
                decision_clock_id="libero_sim_step",
                maximum_age_ns=100_000_000,
                min_clearance_m=0.012,
                refine_grasp_geometry=True,
                max_jaw_width_m=0.080,
                grasp_depth_below_top_m=0.018,
                min_support_clearance_m=0.018,
            )
            self.evidencescene_events.append(
                {
                    "event": "query_verified_continuation",
                    "step": step,
                    "completed": list(completed),
                    "ok": verdict.ok,
                    "decision": verdict.decision,
                    "reason": verdict.reason,
                    "clearance_m": verdict.clearance_m,
                    "destination_xyz_m": verdict.destination_xyz_m,
                    "destination_camera": verdict.destination_camera,
                    "occlude_mode": self._occlude_mode,
                    "revision": verdict.scene_cursor.revision,
                }
            )
            return verdict.to_mcp_targets_payload()

        return super().targets(completed)


def run_panel(
    *,
    packets: dict[str, Any],
    out_dir: Path,
    destination_requery: str,
    occlude_mode: str = "none",
    tasks: tuple[str, ...] = ("libero_10_0", "libero_10_1", "libero_10_7"),
    layouts: tuple[int, ...] = (30, 31),
) -> list[dict[str, Any]]:
    import uuid
    from services.libero_pro.process import LiberoProProcess
    from sira.mcp_protocol import McpClient
    from sira.sandbox import (
        GovernedMcpProxy,
        check_mcp_policy_ast,
        execute_sandboxed_python,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for task in tasks:
        for layout in layouts:
            uid = uuid.uuid4().hex
            sim = LiberoProProcess(output_root=out_dir / "native")
            try:
                sim.start(
                    task=task,
                    collection=2,
                    layout_id=layout,
                    run_id=uid,
                    sim_gpu="0",
                    include_depth=True,
                    episode_timeout_seconds=600,
                )
                host = EvidenceSceneBackedReplayHost(
                    sim,
                    None,
                    256,
                    packets=packets,
                    destination_requery=destination_requery,
                    occlude_after_first_release=occlude_mode,
                )
                server = host.server()
                specs = server.list_tools_dicts()
                if not check_mcp_policy_ast(
                    pilot.FINAL_RELEASE_POLICY, allowed_tools=[s["name"] for s in specs]
                )["compliant"]:
                    raise ValueError("Policy preflight failed")
                proxy = GovernedMcpProxy(
                    McpClient(transport="local", local_server=server),
                    specs,
                    journal_path=out_dir / "intents.sqlite3",
                    run_tag=uid,
                )
                result, error = execute_sandboxed_python(
                    pilot.FINAL_RELEASE_POLICY, proxy, entry_fn="run_policy", params={}
                )
                sim.finish("policy_returned")
                outcome = json.loads(
                    (sim.output_dir / "sim" / "evaluation_outcome.json").read_text(encoding="utf-8")
                )
                row = {
                    "task": task,
                    "layout": layout,
                    "instruction": host.obs["instruction"],
                    "destination_requery": destination_requery,
                    "occlude_mode": occlude_mode,
                    "score": float(outcome.get("native_score", 0.0)),
                    "success": bool(outcome.get("native_success", False)),
                    "policy_result": result,
                    "policy_error": error,
                    "post_release_actions": host._post_release_actions,
                    "evidencescene_events": host.evidencescene_events,
                }
                results.append(row)
                print(
                    f"[{destination_requery}/{occlude_mode}] {task} L{layout}: "
                    f"score={row['score']} post_rel_acts={row['post_release_actions']} "
                    f"events={len(row['evidencescene_events'])}",
                    flush=True,
                )
            finally:
                sim.stop()
    (out_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--public-packets", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    import evidencescene.spatial_relations as sr_mod

    sr_sha256 = hashlib.sha256(Path(sr_mod.__file__).read_bytes()).hexdigest()
    packets = json.loads(args.public_packets.read_text(encoding="utf-8"))

    ev_rows = run_panel(
        packets=packets,
        out_dir=args.out / "evidencescene_unavailable",
        destination_requery="unavailable",
        occlude_mode="none",
    )
    occ_all = run_panel(
        packets=packets,
        out_dir=args.out / "occlusion_all_control",
        destination_requery="unavailable",
        occlude_mode="all",
        tasks=("libero_10_1",),
        layouts=(31,),
    )
    occ_cont = run_panel(
        packets=packets,
        out_dir=args.out / "occlusion_container_only_control",
        destination_requery="unavailable",
        occlude_mode="container_only",
        tasks=("libero_10_1",),
        layouts=(31,),
    )

    summary = {
        "evidencescene_spatial_relations_sha256": sr_sha256,
        "evidencescene_recovery_unavailable": ev_rows,
        "recovered_count": sum(1 for r in ev_rows if r["score"] >= 1.0),
        "total_count": len(ev_rows),
        "three_completable_recovered": all(
            any(r["task"] == t and r["layout"] == l and r["score"] >= 1.0 for r in ev_rows)
            for t, l in (("libero_10_1", 31), ("libero_10_7", 30), ("libero_10_7", 31))
        ),
        "occlusion_all_control": occ_all,
        "occlusion_container_only_control": occ_cont,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "long-recovery-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\nDONE: recovered {summary['recovered_count']}/{summary['total_count']}, "
        f"3/3 target tasks={summary['three_completable_recovered']}, "
        f"occ_all_acts={occ_all[0]['post_release_actions']}, "
        f"occ_cont_acts={occ_cont[0]['post_release_actions']}"
    )


if __name__ == "__main__":
    main()
