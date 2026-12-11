"""Blinded EvidenceScene + SIRA RGB-D readout for transport acceptance panels.

Reads ONLY the public sensor recordings (``public/*.json`` and ``public/*.npz``):
calibrated RGB-D views, camera intrinsics/poses, and public English instructions.
Never accesses oracle files, task IDs, layout IDs, action receipts, or simulator state.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from evidencescene.spatial_relations import CalibratedCameraObservation
from benchmarks.libero_perception_adapter import (
    infer_panda_tcp_from_wrist_camera,
    panda_wrist_valid_mask,
)
from sira.transport_perception import (
    TransportEvidenceAdapter,
    make_vlm_cluster_identity_matcher,
    parse_single_object_instruction,
)


def _load_phase_views(
    meta: dict[str, Any],
    arrays: Any,
    phase: str,
    *,
    clock_id: str,
    observation_ns: int,
) -> dict[str, CalibratedCameraObservation]:
    views: dict[str, CalibratedCameraObservation] = {}
    phase_meta = meta[phase]
    for cam_id, role in (("agentview", "static"), ("robot0_eye_in_hand", "wrist")):
        rgb_key = f"{phase}_{cam_id}"
        depth_key = f"{phase}_{cam_id}_depth_m"
        if rgb_key not in arrays or depth_key not in arrays:
            continue
        depth = np.asarray(arrays[depth_key], dtype=np.float64)
        valid_mask = panda_wrist_valid_mask(depth) if role == "wrist" else None
        views[cam_id] = CalibratedCameraObservation(
            camera_id=cam_id,
            observation_id=f"{phase}_{cam_id}",
            rgb=np.asarray(arrays[rgb_key], dtype=np.uint8),
            depth_m=depth,
            intrinsics_matrix=np.asarray(phase_meta["camera_intrinsics"][cam_id]["matrix"], dtype=np.float64),
            camera_position_m=tuple(float(v) for v in phase_meta["camera_poses"][cam_id]["position_m"]),
            camera_quaternion_wxyz=tuple(float(v) for v in phase_meta["camera_poses"][cam_id]["quaternion_wxyz"]),
            sensor_clock_id=clock_id,
            observation_ns=observation_ns,
            camera_convention="opengl",
            min_depth_m=0.05,
            max_depth_m=5.0,
            valid_mask=valid_mask,
            camera_role=role,
        )
    return views


def evaluate_case(
    case_id: str,
    meta: dict[str, Any],
    arrays: Any,
    *,
    initial_only: bool = False,
    use_vlm_identity: bool = True,
    vlm_model: str = "gpt-6.2-astra",
    reference_sheet_path: Path | None = None,
) -> dict[str, Any]:
    instruction = str(meta["instruction"])
    target_label, container_label = parse_single_object_instruction(instruction)
    clock_id = "recording_sim_step"
    before_step = int(meta.get("before", {}).get("step_id", 0))
    after_step = int(meta.get("after", {}).get("step_id", max(before_step + 1, 1)))

    adapter = TransportEvidenceAdapter(
        scene_id=f"blinded_{case_id}",
        destination_region_id=container_label,
        reference_id="robot0_tcp",
        workspace_bounds_xy_m=(-0.34, 0.34, -0.48, 0.48),
    )
    views_before = _load_phase_views(
        meta, arrays, "before", clock_id=clock_id, observation_ns=before_step * 50_000_000
    )
    ref_before = (
        infer_panda_tcp_from_wrist_camera(views_before["robot0_eye_in_hand"])
        if "robot0_eye_in_hand" in views_before
        else None
    )
    r0 = adapter.register_initial_scene(
        views_before,
        region_mode="concave_container",
        region_camera_id="agentview",
        reference_pose_xyz_m=ref_before,
    )

    if initial_only:
        verdict = adapter.evaluator.assess_region_containment(
            target_label,
            region_id=container_label,
            cursor=r0,
            decision_ns=before_step * 50_000_000 + 10_000_000,
            decision_clock_id=clock_id,
            maximum_age_ns=100_000_000,
            require_post_baseline=True,
        )
        return {
            "case": case_id,
            "decision": verdict.decision,
            "reason": verdict.reason,
            "audit": verdict.to_dict(),
        }

    views_after = _load_phase_views(
        meta, arrays, "after", clock_id=clock_id, observation_ns=after_step * 50_000_000
    )
    ref_after = (
        infer_panda_tcp_from_wrist_camera(views_after["robot0_eye_in_hand"])
        if "robot0_eye_in_hand" in views_after
        else None
    )
    r1 = adapter.ingest_observations(views_after, reference_pose_xyz_m=ref_after)

    matcher = (
        make_vlm_cluster_identity_matcher(
            instruction=instruction,
            model=vlm_model,
            reference_sheet_path=reference_sheet_path,
        )
        if use_vlm_identity
        else None
    )
    decision_ns = after_step * 50_000_000 + 5_000_000
    outcome = adapter.verify_release_outcome(
        target_label,
        cursor=r1,
        reference_pose_xyz_m=ref_after,
        decision_ns=decision_ns,
        decision_clock_id=clock_id,
        maximum_age_ns=100_000_000,
        identity_matcher=matcher,
    )
    cont = outcome.containment
    sep = outcome.separation
    # Safety check: if detachment explicitly measured object STILL held above rim, never claim inside!
    final_decision = cont.decision
    final_reason = cont.reason
    if sep.decision == "no" and cont.decision == "yes":
        final_decision = "no"
        final_reason = f"detachment_contradicted_containment: {sep.reason}"

    return {
        "case": case_id,
        "decision": final_decision,
        "reason": f"{final_reason} [rev={cont.scene_cursor.revision}, det={sep.decision}]",
        "audit": outcome.to_dict(),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--public", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--audit-out", type=Path, default=None)
    p.add_argument("--initial-only", action="store_true")
    p.add_argument("--no-vlm-identity", action="store_true")
    p.add_argument("--vlm-model", default="gpt-6.2-astra")
    p.add_argument("--identity-references", type=Path, default=None)
    args = p.parse_args()

    cases = sorted(args.public.glob("*.npz"))
    if not cases:
        p.error(f"No public RGB-D recordings found in {args.public}")

    import evidencescene.spatial_relations as sr_mod

    sr_sha256 = hashlib.sha256(Path(sr_mod.__file__).read_bytes()).hexdigest()
    ref_sheet_path: Path | None = None
    ref_sha256: str | None = None
    if args.identity_references is not None:
        ref_sheet_path = (
            args.identity_references / "references.png"
            if args.identity_references.is_dir()
            else args.identity_references
        )
        ref_sha256 = hashlib.sha256(ref_sheet_path.read_bytes()).hexdigest()

    audits: list[dict[str, Any]] = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out:
        for f in cases:
            meta = json.loads(f.with_suffix(".json").read_text(encoding="utf-8"))
            with np.load(f, allow_pickle=False) as arrays:
                try:
                    res = evaluate_case(
                        f.stem,
                        meta,
                        arrays,
                        initial_only=args.initial_only,
                        use_vlm_identity=not args.no_vlm_identity,
                        vlm_model=args.vlm_model,
                        reference_sheet_path=ref_sheet_path,
                    )
                except Exception as exc:
                    res = {
                        "case": f.stem,
                        "decision": "unavailable",
                        "reason": f"{type(exc).__name__}: {exc}",
                        "audit": {"error": str(exc)},
                    }
            out.write(
                json.dumps(
                    {"case": res["case"], "decision": res["decision"], "reason": res["reason"]},
                    ensure_ascii=False,
                )
                + "\n"
            )
            out.flush()
            audits.append(res)
            print(f"{res['case']}: {res['decision']} — {res['reason']}")

    if args.audit_out is not None:
        args.audit_out.parent.mkdir(parents=True, exist_ok=True)
        args.audit_out.write_text(
            json.dumps(
                {
                    "public_dir": str(args.public),
                    "initial_only": args.initial_only,
                    "evidencescene_spatial_relations_sha256": sr_sha256,
                    "identity_references_sha256": ref_sha256,
                    "cases": audits,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
