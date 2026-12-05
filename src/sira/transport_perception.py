"""SIRA transport-perception adapter consuming EvidenceScene's generic spatial API.

Architectural ownership:
- **EvidenceScene** (``evidencescene.spatial_relations``) owns calibrated RGB-D
  ingestion into ``SceneStore``, 3D region/surface reconstruction, entity
  surface continuity, separation/retention, region containment, free-space
  clearance, freshness/clock enforcement, and read-only ``ReobservationHint``.
- **SIRA** (this module) owns host camera/self-occlusion adaptation, task
  progress (``completed`` entities), VLM semantic identity verification,
  assembling continuation packets for ``mcp.targets(completed=...)``, and
  deciding whether to dispatch active re-observation moves.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
import tempfile
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

from evidencescene.affordance import (
    AffordanceAnalyzer,
    AffordanceProposal,
    AffordanceQueryVerdict,
    ObjectAffordanceSpec,
    ObjectKnowledgeRegistry,
    PriorConsistentCandidate3D,
    PrismaticArticulationVerdict,
    RevoluteArticulationVerdict,
    project_2d_part_hints_to_3d,
)
from evidencescene.dynamic_tracking import (
    DynamicEntityTracker,
    EntityTrackingVerdict,
    IntruderDetectionVerdict,
    TrackedEntityTemplate,
)
from evidencescene.spatial_relations import (
    ApproachClearanceVerdict,
    CalibratedCameraObservation,
    EntityGeometry3D,
    GraspGeometryVerdict,
    RegionClearanceVerdict,
    ReobservationHint,
    SpatialRelationEvaluator,
    SpatialRelationVerdict,
    SupportingObservation,
    SurfaceCluster3D,
    SurfaceContinuityVerdict,
    quat_wxyz_to_rotation_matrix,
)
from evidencescene.spatial_state import SceneCursor


def panda_wrist_valid_mask(
    depth_m: np.ndarray,
    *,
    mask_bottom_rows: int = 36,
    min_object_depth_m: float = 0.105,
) -> np.ndarray:
    """Host-specific self-occlusion mask for Panda eye-in-hand camera (excludes gripper fingers)."""
    d = np.asarray(depth_m, dtype=np.float64)
    mask = np.isfinite(d) & (d > min_object_depth_m) & (d < 5.0)
    if mask_bottom_rows > 0:
        h = d.shape[0]
        mask[max(0, h - mask_bottom_rows) :, :] = False
    return mask


def infer_panda_tcp_from_wrist_camera(
    wrist_obs: CalibratedCameraObservation,
    *,
    optical_axis_offset_m: float = 0.130,
) -> tuple[float, float, float]:
    """Host-specific fallback estimating Panda fingertip TCP from wrist camera mount extrinsics.

    Only used for offline recordings that omit explicit proprioceptive TCP pose;
    live hosts should pass ``host.state()["xyz"]`` directly.
    """
    rot = quat_wxyz_to_rotation_matrix(wrist_obs.camera_quaternion_wxyz)
    look_dir = -rot[:, 2] if wrist_obs.camera_convention == "opengl" else rot[:, 2]
    tcp = np.asarray(wrist_obs.camera_position_m, dtype=np.float64) + float(optical_axis_offset_m) * look_dir
    return (float(tcp[0]), float(tcp[1]), float(tcp[2]))


def build_libero_camera_observations(
    *,
    obs: Mapping[str, Any],
    observation_id_prefix: str,
    sensor_clock_id: str,
    observation_ns: int | None,
    fixed_camera: str = "agentview",
    wrist_camera: str = "robot0_eye_in_hand",
    wrist_mask_bottom_rows: int = 36,
    wrist_min_object_depth_m: float = 0.105,
) -> dict[str, CalibratedCameraObservation]:
    """Convert a live LIBERO-Pro observation dictionary into generic EvidenceScene views."""
    views: dict[str, CalibratedCameraObservation] = {}
    for cam_id, role in ((fixed_camera, "static"), (wrist_camera, "wrist")):
        if cam_id not in obs or f"{cam_id}_depth_m" not in obs:
            continue
        depth = np.asarray(obs[f"{cam_id}_depth_m"], dtype=np.float64)
        valid_mask = (
            panda_wrist_valid_mask(
                depth,
                mask_bottom_rows=wrist_mask_bottom_rows,
                min_object_depth_m=wrist_min_object_depth_m,
            )
            if role == "wrist"
            else None
        )
        views[cam_id] = CalibratedCameraObservation(
            camera_id=cam_id,
            observation_id=f"{observation_id_prefix}_{cam_id}",
            rgb=np.asarray(obs[cam_id], dtype=np.uint8),
            depth_m=depth,
            intrinsics_matrix=np.asarray(obs["camera_intrinsics"][cam_id]["matrix"], dtype=np.float64),
            camera_position_m=tuple(float(v) for v in obs["camera_poses"][cam_id]["position_m"]),
            camera_quaternion_wxyz=tuple(float(v) for v in obs["camera_poses"][cam_id]["quaternion_wxyz"]),
            sensor_clock_id=sensor_clock_id,
            observation_ns=observation_ns,
            camera_convention="opengl",
            min_depth_m=0.05,
            max_depth_m=5.0,
            valid_mask=valid_mask,
            camera_role=role,
        )
    return views


def parse_single_object_instruction(instruction: str) -> tuple[str, str]:
    """Parse a standard English single-object transport instruction into ``(target_label, destination_label)``."""
    cleaned = instruction.strip().rstrip(".")
    m = re.match(
        r"^(?:pick up|put|place|move)\s+(?:the\s+)?(.+?)\s+(?:and\s+(?:place|put)\s+it\s+)?(?:in|into|inside|on|onto)\s+(?:the\s+)?(.+)$",
        cleaned,
        flags=re.IGNORECASE,
    )
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return cleaned, "container"


def make_vlm_cluster_identity_matcher(
    *,
    instruction: str,
    model: str = "gpt-6.2-astra",
    reasoning_effort: str = "medium",
    backend: str = "codex_cli",
    timeout_s: int = 90,
    reference_sheet_path: Path | None = None,
) -> Callable[[SurfaceCluster3D, CalibratedCameraObservation, str], tuple[str, str]]:
    """Create a SIRA-owned VLM semantic identity matcher for unbound vacated 3D clusters."""

    def _matcher(
        cluster: SurfaceCluster3D,
        ref_view: CalibratedCameraObservation,
        target_label: str,
    ) -> tuple[str, str]:
        from sira.backends import invoke_backend

        if cluster.pixel_bbox is None:
            return "unknown", "vacated_cluster_has_no_image_projection"
        x0, y0, x1, y1 = cluster.pixel_bbox
        h, w = ref_view.rgb.shape[:2]
        pad = 12
        cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
        cx1, cy1 = min(w - 1, x1 + pad), min(h - 1, y1 + pad)

        with tempfile.TemporaryDirectory() as td:
            full_img = Image.fromarray(ref_view.rgb).resize((512, 512), Image.Resampling.NEAREST)
            sx, sy = 512.0 / w, 512.0 / h
            draw = ImageDraw.Draw(full_img)
            draw.rectangle(
                [int(x0 * sx) - 2, int(y0 * sy) - 2, int(x1 * sx) + 2, int(y1 * sy) + 2],
                outline=(0, 255, 0),
                width=3,
            )
            full_path = Path(td) / "initial_annotated.png"
            full_img.save(full_path)

            crop_img = Image.fromarray(ref_view.rgb[cy0 : cy1 + 1, cx0 : cx1 + 1]).resize(
                (256, 256), Image.Resampling.NEAREST
            )
            crop_path = Path(td) / "vacated_crop.png"
            crop_img.save(crop_path)

            images: list[Path] = [full_path, crop_path]
            ref_clause = ""
            if reference_sheet_path is not None and reference_sheet_path.is_file():
                images.append(reference_sheet_path)
                ref_clause = (
                    "Image 3 is a labeled training appearance reference sheet from public demonstrations. "
                    "Use Image 3 only to recognize the packaging category of the green-boxed object.\n"
                )

            prompt = (
                "Image 1 is the initial tabletop scene with a green bounding box marking the ONLY object "
                "that was physically removed from the table. Image 2 is a zoomed crop of that exact boxed object.\n"
                + ref_clause
                + f"Instruction: {instruction}\n"
                f"Requested target object: {target_label}\n"
                "Is the green-boxed object in Image 1 / Image 2 the requested target object?\n"
                'Reply ONLY JSON: {"decision": "yes" | "no" | "unknown", "reason": "short visual basis"}.\n'
                "Use yes when the packaging/appearance matches the requested target object (and differs from distractors). "
                "Use no only if it is clearly a different object. Use unknown if occluded or genuinely ambiguous."
            )
            try:
                res = invoke_backend(
                    backend,
                    prompt,
                    timeout_s,
                    model=model,
                    reasoning_effort=reasoning_effort,
                    images=tuple(images),
                )
                reply = json.loads(
                    res["raw_output"]
                    .strip()
                    .removeprefix("```json")
                    .removesuffix("```")
                    .strip()
                )
                dec = str(reply.get("decision", "unknown"))
                reason = str(reply.get("reason", "vlm_identity_check"))
                if dec not in ("yes", "no", "unknown"):
                    return "unknown", "malformed_identity_decision"
                return dec, reason
            except Exception as exc:  # pragma: no cover - external VLM transport failure
                return "unavailable", f"{type(exc).__name__}: {exc}"

    return _matcher


def compensate_placement_target(
    target_xyz_m: Sequence[float],
    proposal: AffordanceProposal | None,
) -> tuple[float, float, float]:
    """Compensate a placement target XY by an off-center grasp offset (e.g., bowl rim / mug handle)."""
    tx, ty, tz = float(target_xyz_m[0]), float(target_xyz_m[1]), float(target_xyz_m[2])
    if proposal is None:
        return (tx, ty, tz)
    dx, dy = proposal.grasp_offset_from_center_xy_m
    return (float(tx + dx), float(ty + dy), tz)


@dataclass(frozen=True)
class VerifiedContinuationSource:
    label: str
    camera: str
    pixel_uv: tuple[int, int]
    normalized_point: tuple[float, float]
    world_xyz_m: tuple[float, float, float]
    source_observation: SupportingObservation
    affordance_type: str | None = None
    jaw_yaw_rad: float | None = None
    grasp_offset_from_center_xy_m: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True)
class VerifiedContinuationResult:
    """SIRA-level transport continuation payload assembled from EvidenceScene queries."""

    ok: bool
    decision: str  # "yes" | "unknown" | "unavailable"
    sources: tuple[VerifiedContinuationSource, ...]
    destination_xyz_m: tuple[float, float, float] | None
    destination_camera: str | None
    destination_pixel_uv: tuple[int, int] | None
    destination_normalized_point: tuple[float, float] | None
    clearance_m: float | None
    scene_cursor: SceneCursor
    supporting_observations: tuple[SupportingObservation, ...]
    decision_ns: int | None
    decision_clock_id: str | None
    freshness_status: str
    reason: str
    missing_evidence: tuple[str, ...] = ()
    reobservation_hint: ReobservationHint | None = None
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_mcp_targets_payload(self) -> dict[str, Any]:
        """Format as SIRA's standard ``mcp.targets()`` dictionary."""
        if not self.ok or self.destination_xyz_m is None or not self.sources:
            return {"ok": False}
        return {
            "ok": True,
            "sources": [
                {
                    "label": s.label,
                    "xyz": list(s.world_xyz_m),
                    **(
                        {
                            "affordance_type": s.affordance_type,
                            "jaw_yaw_rad": s.jaw_yaw_rad,
                            "grasp_offset_from_center_xy_m": list(s.grasp_offset_from_center_xy_m),
                        }
                        if s.affordance_type is not None
                        else {}
                    ),
                }
                for s in self.sources
            ],
            "destination": list(self.destination_xyz_m),
            "evidence_source": "evidencescene_verified_continuation",
            "scene_cursor": {
                "scene_id": self.scene_cursor.scene_id,
                "epoch": self.scene_cursor.epoch,
                "revision": self.scene_cursor.revision,
            },
            "clearance_m": self.clearance_m,
            "certifying_camera": self.destination_camera,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReleaseOutcomeAssessment:
    """Joint SIRA post-release assessment combining EvidenceScene separation + containment."""

    entity_id: str
    region_id: str
    separation: SpatialRelationVerdict
    containment: SpatialRelationVerdict
    recommended_reobservation: ReobservationHint | None

    @property
    def confirmed_placed(self) -> bool:
        return self.separation.decision == "yes" and self.containment.decision == "yes"

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "region_id": self.region_id,
            "confirmed_placed": self.confirmed_placed,
            "separation": self.separation.to_dict(),
            "containment": self.containment.to_dict(),
            "recommended_reobservation": asdict(self.recommended_reobservation)
            if self.recommended_reobservation is not None
            else None,
        }


class TransportEvidenceAdapter:
    """SIRA orchestrator adapter over EvidenceScene's generic ``SpatialRelationEvaluator``."""

    def __init__(
        self,
        scene_id: str,
        *,
        destination_region_id: str = "destination",
        reference_id: str = "end_effector_tcp",
        workspace_bounds_xy_m: tuple[float, float, float, float] | None = None,
        patch_radius: int = 4,
    ) -> None:
        self.destination_region_id = destination_region_id
        self.reference_id = reference_id
        self.evaluator = SpatialRelationEvaluator(
            scene_id,
            workspace_bounds_xy_m=workspace_bounds_xy_m,
            patch_radius=patch_radius,
        )
        self.affordances = AffordanceAnalyzer(self.evaluator)
        self.tracker = DynamicEntityTracker(
            workspace_bounds_xy_m=workspace_bounds_xy_m or (-0.50, 0.50, -0.50, 0.50),
        )
        self._planned_entity_ids: list[str] = []
        self._last_views: dict[str, CalibratedCameraObservation] = {}

    @property
    def planned_entity_ids(self) -> tuple[str, ...]:
        return tuple(self._planned_entity_ids)

    def register_initial_scene(
        self,
        views: Mapping[str, CalibratedCameraObservation],
        *,
        region_mode: str = "concave_container",
        region_camera_id: str | None = None,
        region_seed_world_xyz: tuple[float, float, float] | None = None,
        region_seed_pixel_uv: tuple[int, int] | None = None,
        entity_bindings: Mapping[str, tuple[str, tuple[int, int]]] | None = None,
        reference_pose_xyz_m: tuple[float, float, float] | None = None,
        publication_ns_override: int | None = None,
    ) -> SceneCursor:
        self._last_views = dict(views)
        self._planned_entity_ids = list(entity_bindings.keys()) if entity_bindings else []
        region_spec: dict[str, Any] = {"mode": region_mode}
        if region_camera_id is not None:
            region_spec["camera_id"] = region_camera_id
        if region_seed_world_xyz is not None:
            region_spec["seed_world_xyz"] = region_seed_world_xyz
        if region_seed_pixel_uv is not None:
            region_spec["seed_pixel_uv"] = region_seed_pixel_uv
        refs = {self.reference_id: reference_pose_xyz_m} if reference_pose_xyz_m is not None else None
        return self.evaluator.register_baseline(
            views,
            regions={self.destination_region_id: region_spec},
            entity_bindings=entity_bindings,
            reference_poses_xyz_m=refs,
            publication_ns_override=publication_ns_override,
        )

    def ingest_observations(
        self,
        views: Mapping[str, CalibratedCameraObservation],
        *,
        reference_pose_xyz_m: tuple[float, float, float] | None = None,
        publication_ns_override: int | None = None,
    ) -> SceneCursor:
        self._last_views.update(views)
        refs = {self.reference_id: reference_pose_xyz_m} if reference_pose_xyz_m is not None else None
        return self.evaluator.ingest_observations(
            views,
            reference_poses_xyz_m=refs,
            publication_ns_override=publication_ns_override,
        )

    def query_verified_continuation(
        self,
        completed_labels: Sequence[str],
        *,
        cursor: SceneCursor | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
        min_clearance_m: float = 0.025,
        refine_grasp_geometry: bool = False,
        max_jaw_width_m: float = 0.080,
        grasp_depth_below_top_m: float = 0.018,
        min_support_clearance_m: float = 0.018,
    ) -> VerifiedContinuationResult:
        """Verify all remaining uncompleted targets + fresh destination drop clearance via EvidenceScene.

        SIRA owns the ``completed_labels`` task progress list; EvidenceScene is queried solely
        for generic entity surface continuity and generic region free-space clearance.
        """
        completed_set = set(completed_labels)
        remaining = [eid for eid in self._planned_entity_ids if eid not in completed_set]
        if not remaining:
            cur = cursor or self.evaluator.store.snapshot().cursor
            return VerifiedContinuationResult(
                ok=False,
                decision="unknown",
                sources=(),
                destination_xyz_m=None,
                destination_camera=None,
                destination_pixel_uv=None,
                destination_normalized_point=None,
                clearance_m=None,
                scene_cursor=cur,
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="no_remaining_planned_entities",
            )

        # 1. Verify region clearance first (enforces post-baseline revision + freshness!)
        clearance: RegionClearanceVerdict = self.evaluator.find_free_space_in_region(
            self.destination_region_id,
            cursor=cursor,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
            min_clearance_m=min_clearance_m,
            require_post_baseline=True,
        )

        # 2. Verify every remaining planned entity is freshly observed stationary!
        verified_sources: list[VerifiedContinuationSource] = []
        for eid in remaining:
            cont: SurfaceContinuityVerdict = self.evaluator.assess_surface_continuity(
                eid,
                cursor=cursor,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                maximum_age_ns=maximum_age_ns,
            )
            if cont.status != "stationary" or cont.camera_id is None or cont.pixel_uv is None or cont.world_xyz_m is None:
                return VerifiedContinuationResult(
                    ok=False,
                    decision="unknown" if cont.status != "unavailable" else "unavailable",
                    sources=(),
                    destination_xyz_m=None,
                    destination_camera=None,
                    destination_pixel_uv=None,
                    destination_normalized_point=None,
                    clearance_m=clearance.clearance_m,
                    scene_cursor=cont.scene_cursor,
                    supporting_observations=cont.supporting_observations,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    freshness_status=cont.freshness_status,
                    reason=f"remaining_entity_unverified:{eid}:{cont.status}:{cont.reason}",
                    missing_evidence=cont.missing_evidence,
                    reobservation_hint=cont.reobservation_hint,
                    metrics=cont.metrics,
                )
            view = self._last_views.get(cont.camera_id)
            h_v = view.image_height if view is not None else 256
            w_v = view.image_width if view is not None else 256
            u, v = cont.pixel_uv
            supp = next((s for s in cont.supporting_observations if s.camera_id == cont.camera_id), cont.supporting_observations[0])
            target_xyz = cont.world_xyz_m
            aff_type: str | None = None
            jaw_yaw: float | None = None
            grasp_offset = (0.0, 0.0)
            if refine_grasp_geometry:
                aff_verdict = self.affordances.query_entity_affordances(
                    eid,
                    cursor=cursor,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    maximum_age_ns=maximum_age_ns,
                    max_jaw_width_m=max_jaw_width_m,
                    min_support_clearance_m=min_support_clearance_m,
                )
                if aff_verdict.decision == "ready" and aff_verdict.best_proposal is not None:
                    prop = aff_verdict.best_proposal
                    target_xyz = prop.safe_top_reference_xyz_m
                    aff_type = prop.affordance_type
                    jaw_yaw = prop.jaw_yaw_rad
                    grasp_offset = prop.grasp_offset_from_center_xy_m
                elif aff_verdict.decision in ("blocked", "unknown"):
                    return VerifiedContinuationResult(
                        ok=False,
                        decision="unknown",
                        sources=(),
                        destination_xyz_m=None,
                        destination_camera=None,
                        destination_pixel_uv=None,
                        destination_normalized_point=None,
                        clearance_m=clearance.clearance_m,
                        scene_cursor=aff_verdict.scene_cursor,
                        supporting_observations=aff_verdict.supporting_observations,
                        decision_ns=decision_ns,
                        decision_clock_id=decision_clock_id,
                        freshness_status=aff_verdict.freshness_status,
                        reason=f"affordance_not_ready:{eid}:{aff_verdict.decision}:{aff_verdict.reason}",
                        missing_evidence=aff_verdict.missing_evidence,
                        reobservation_hint=aff_verdict.reobservation_hint,
                        metrics=aff_verdict.metrics,
                    )
            verified_sources.append(
                VerifiedContinuationSource(
                    label=eid,
                    camera=cont.camera_id,
                    pixel_uv=(u, v),
                    normalized_point=(float(u * 1000.0 / max(1, w_v - 1)), float(v * 1000.0 / max(1, h_v - 1))),
                    world_xyz_m=target_xyz,
                    source_observation=supp,
                    affordance_type=aff_type,
                    jaw_yaw_rad=jaw_yaw,
                    grasp_offset_from_center_xy_m=grasp_offset,
                )
            )

        if not clearance.ok or clearance.point_xyz_m is None or clearance.certifying_camera_id is None:
            return VerifiedContinuationResult(
                ok=False,
                decision=clearance.decision,
                sources=tuple(verified_sources),
                destination_xyz_m=None,
                destination_camera=None,
                destination_pixel_uv=None,
                destination_normalized_point=None,
                clearance_m=clearance.clearance_m,
                scene_cursor=clearance.scene_cursor,
                supporting_observations=clearance.supporting_observations,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=clearance.freshness_status,
                reason=clearance.reason,
                missing_evidence=clearance.missing_evidence,
                reobservation_hint=clearance.reobservation_hint,
                metrics=clearance.metrics,
            )

        cert_view = self._last_views.get(clearance.certifying_camera_id)
        h_c = cert_view.image_height if cert_view is not None else 256
        w_c = cert_view.image_width if cert_view is not None else 256
        u_d, v_d = clearance.pixel_uv or (0, 0)
        return VerifiedContinuationResult(
            ok=True,
            decision="yes",
            sources=tuple(verified_sources),
            destination_xyz_m=clearance.point_xyz_m,
            destination_camera=clearance.certifying_camera_id,
            destination_pixel_uv=(u_d, v_d),
            destination_normalized_point=(float(u_d * 1000.0 / max(1, w_c - 1)), float(v_d * 1000.0 / max(1, h_c - 1))),
            clearance_m=clearance.clearance_m,
            scene_cursor=clearance.scene_cursor,
            supporting_observations=clearance.supporting_observations,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=clearance.freshness_status,
            reason="verified_remaining_entity_identity_and_fresh_free_space_drop_clearance",
            metrics=clearance.metrics,
        )

    def verify_release_outcome(
        self,
        entity_id: str,
        *,
        cursor: SceneCursor | None = None,
        compare_against_cursor: SceneCursor | None = None,
        reference_pose_xyz_m: tuple[float, float, float] | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
        identity_matcher: Callable[[SurfaceCluster3D, CalibratedCameraObservation, str], tuple[str, str]] | None = None,
        supersedes_revision: int | None = None,
    ) -> ReleaseOutcomeAssessment:
        """Query EvidenceScene for independent post-release separation and region containment."""
        sep = self.evaluator.assess_entity_separation(
            entity_id,
            reference_id=self.reference_id,
            reference_pose_xyz_m=reference_pose_xyz_m,
            region_id=self.destination_region_id,
            cursor=cursor,
            compare_against_cursor=compare_against_cursor,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
            supersedes_revision=supersedes_revision,
        )
        cont = self.evaluator.assess_region_containment(
            entity_id,
            region_id=self.destination_region_id,
            cursor=cursor,
            compare_against_cursor=compare_against_cursor,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
            identity_matcher=identity_matcher,
            supersedes_revision=supersedes_revision,
        )
        hint = cont.reobservation_hint if cont.decision == "unknown" else (sep.reobservation_hint if sep.decision == "unknown" else None)
        return ReleaseOutcomeAssessment(
            entity_id=entity_id,
            region_id=self.destination_region_id,
            separation=sep,
            containment=cont,
            recommended_reobservation=hint,
        )

    def verify_grasp_retention(
        self,
        entity_id: str,
        *,
        cursor: SceneCursor | None = None,
        reference_pose_xyz_m: tuple[float, float, float] | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
    ) -> SpatialRelationVerdict:
        """Check during arm carry whether the grasped entity is still physically retained."""
        return self.evaluator.assess_grasp_retention(
            entity_id,
            reference_id=self.reference_id,
            reference_pose_xyz_m=reference_pose_xyz_m,
            region_id=self.destination_region_id,
            cursor=cursor,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
        )

    def refine_source_grasp(
        self,
        entity_id: str,
        *,
        cursor: SceneCursor | None = None,
        seed_world_xyz_m: tuple[float, float, float] | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
        max_jaw_width_m: float = 0.080,
        grasp_depth_below_top_m: float = 0.018,
        min_support_clearance_m: float = 0.018,
        approach_height_m: float = 0.085,
    ) -> GraspGeometryVerdict:
        """Refine a bound target entity into a certified, table-cleared 3D grasp geometry."""
        return self.evaluator.assess_grasp_geometry(
            entity_id,
            cursor=cursor,
            seed_world_xyz_m=seed_world_xyz_m,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
            max_jaw_width_m=max_jaw_width_m,
            grasp_depth_below_top_m=grasp_depth_below_top_m,
            min_support_clearance_m=min_support_clearance_m,
            approach_height_m=approach_height_m,
        )

    def register_object_prior(self, payload: Mapping[str, Any]) -> ObjectAffordanceSpec:
        """Register an open-vocabulary object prior (e.g. VLM-generated JSON schema) at runtime."""
        return self.affordances.register_prior_from_dict(payload)

    def project_part_hints_to_3d(
        self,
        part_hints_2d: Mapping[str, Any],
        *,
        cursor: SceneCursor | None = None,
        default_camera_id: str | None = None,
        patch_radius_px: int = 4,
    ) -> dict[str, np.ndarray]:
        """Lightweight Route-B bridge: project 2D VLM/segmenter part hints into denoised 3D world point clouds."""
        rec = self.evaluator._resolve_record(cursor)
        views = rec.views if rec is not None else self._last_views
        return project_2d_part_hints_to_3d(
            views,
            part_hints_2d,
            default_camera_id=default_camera_id,
            patch_radius_px=patch_radius_px,
        )

    def discover_prior_consistent_candidates(
        self,
        prior_label_or_spec_id: str,
        *,
        exclude_xy_m: Sequence[tuple[float, float]] = (),
        exclude_radius_m: float = 0.065,
        cursor: SceneCursor | None = None,
    ) -> list[PriorConsistentCandidate3D]:
        """Query EvidenceScene for tabletop 3D foreground clusters physically matching an object prior."""
        return self.affordances.discover_prior_consistent_candidates(
            prior_label_or_spec_id,
            exclude_xy_m=exclude_xy_m,
            exclude_radius_m=exclude_radius_m,
            cursor=cursor,
        )

    def query_affordances_with_conflict_recovery(
        self,
        entity_id: str,
        *,
        intent: str = "grasp",
        prior_label_or_spec_id: str | None = None,
        enforce_prior_consistency: bool = True,
        avoid_parts: Sequence[str] = (),
        part_hints_2d: Mapping[str, Any] | None = None,
        part_regions_3d: Mapping[str, np.ndarray] | None = None,
        external_part_scores: Mapping[str, float] | None = None,
        reverify_fn: Callable[[str, list[PriorConsistentCandidate3D], Mapping[str, CalibratedCameraObservation]], PriorConsistentCandidate3D | None] | None = None,
        allow_unique_physical_fallback: bool = False,
        cursor: SceneCursor | None = None,
        seed_world_xyz_m: tuple[float, float, float] | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
        max_jaw_width_m: float = 0.080,
        min_support_clearance_m: float = 0.018,
        approach_height_m: float = 0.085,
    ) -> AffordanceQueryVerdict:
        """Query 3D affordances with 2D->3D part projection and closed-loop prior-conflict recovery.

        When EvidenceScene flags ``prior_consistency.status == "conflict"`` (e.g., a VLM
        mislabeled a tall bottle as a short soup can), SIRA queries EvidenceScene for all
        unbound tabletop 3D clusters physically matching the requested object prior, invokes
        ``reverify_fn`` (or accepts a strictly unique physical match when
        ``allow_unique_physical_fallback=True``), re-binds the entity in EvidenceScene, and
        returns the newly certified 3D affordance verdict.
        """
        merged_parts: dict[str, np.ndarray] = {}
        if part_hints_2d:
            merged_parts.update(self.project_part_hints_to_3d(part_hints_2d, cursor=cursor))
        if part_regions_3d:
            merged_parts.update(part_regions_3d)

        verdict = self.query_affordances(
            entity_id,
            intent=intent,
            prior_label_or_spec_id=prior_label_or_spec_id,
            enforce_prior_consistency=enforce_prior_consistency,
            avoid_parts=avoid_parts,
            part_regions_3d=merged_parts or None,
            external_part_scores=external_part_scores,
            cursor=cursor,
            seed_world_xyz_m=seed_world_xyz_m,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
            max_jaw_width_m=max_jaw_width_m,
            min_support_clearance_m=min_support_clearance_m,
            approach_height_m=approach_height_m,
        )
        if verdict.prior_consistency.status != "conflict":
            return verdict

        # Gather all currently bound XY positions (including rejected entity) to exclude them
        exclude_xy: list[tuple[float, float]] = [
            (b.world_xyz_m[0], b.world_xyz_m[1]) for b in self.evaluator.bound_entities.values()
        ]
        if verdict.entity_geometry is not None:
            exclude_xy.append((verdict.entity_geometry.centroid_xyz_m[0], verdict.entity_geometry.centroid_xyz_m[1]))

        candidates = self.discover_prior_consistent_candidates(
            prior_label_or_spec_id or entity_id,
            exclude_xy_m=exclude_xy,
            cursor=cursor,
        )
        chosen: PriorConsistentCandidate3D | None = None
        if candidates:
            if reverify_fn is not None:
                rec = self.evaluator._resolve_record(cursor)
                views = rec.views if rec is not None else self._last_views
                chosen = reverify_fn(entity_id, candidates, views)
            elif allow_unique_physical_fallback and len(candidates) == 1:
                chosen = candidates[0]

        if chosen is not None:
            bound = self.evaluator.bind_entity(entity_id, chosen.camera_id, chosen.pixel_uv, cursor=cursor)
            if bound is not None:
                recovered = self.query_affordances(
                    entity_id,
                    intent=intent,
                    prior_label_or_spec_id=prior_label_or_spec_id,
                    enforce_prior_consistency=enforce_prior_consistency,
                    avoid_parts=avoid_parts,
                    part_regions_3d=merged_parts or None,
                    external_part_scores=external_part_scores,
                    cursor=cursor,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    maximum_age_ns=maximum_age_ns,
                    max_jaw_width_m=max_jaw_width_m,
                    min_support_clearance_m=min_support_clearance_m,
                    approach_height_m=approach_height_m,
                )
                recovered.metrics["recovered_from_prior_conflict"] = True
                recovered.metrics["original_conflicts"] = list(verdict.prior_consistency.conflicts)
                recovered.metrics["rebound_camera_id"] = chosen.camera_id
                recovered.metrics["rebound_pixel_uv"] = list(chosen.pixel_uv)
                recovered.metrics["rebound_world_xyz_m"] = list(chosen.world_xyz_m)
                recovered.metrics["candidate_count"] = len(candidates)
                return recovered

        verdict.metrics["prior_consistent_candidate_count"] = len(candidates)
        verdict.metrics["prior_consistent_candidates"] = [
            {
                "candidate_id": c.candidate_id,
                "camera_id": c.camera_id,
                "pixel_uv": list(c.pixel_uv),
                "world_xyz_m": list(c.world_xyz_m),
                "height_m": c.entity_geometry.height_m,
                "score": c.score,
            }
            for c in candidates
        ]
        return verdict

    def query_affordances(
        self,
        entity_id: str,
        *,
        intent: str = "grasp",
        prior_label_or_spec_id: str | None = None,
        enforce_prior_consistency: bool = True,
        avoid_parts: Sequence[str] = (),
        part_regions_3d: Mapping[str, np.ndarray] | None = None,
        external_part_scores: Mapping[str, float] | None = None,
        cursor: SceneCursor | None = None,
        seed_world_xyz_m: tuple[float, float, float] | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
        max_jaw_width_m: float = 0.080,
        min_support_clearance_m: float = 0.018,
        approach_height_m: float = 0.085,
    ) -> AffordanceQueryVerdict:
        """Query EvidenceScene for evidence-grounded 3D structural affordances and prior consistency."""
        return self.affordances.query_entity_affordances(
            entity_id,
            intent=intent,
            prior_label_or_spec_id=prior_label_or_spec_id,
            enforce_prior_consistency=enforce_prior_consistency,
            avoid_parts=avoid_parts,
            part_regions_3d=part_regions_3d,
            external_part_scores=external_part_scores,
            cursor=cursor,
            seed_world_xyz_m=seed_world_xyz_m,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
            max_jaw_width_m=max_jaw_width_m,
            min_support_clearance_m=min_support_clearance_m,
            approach_height_m=approach_height_m,
        )

    def find_free_space_in_subregion(
        self,
        direction: str,
        *,
        observer_camera_id: str | None = None,
        cursor: SceneCursor | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
        min_clearance_m: float = 0.015,
        require_post_baseline: bool = False,
    ) -> RegionClearanceVerdict:
        """Find certified free placement clearance inside a directional sub-region of destination."""
        return self.affordances.find_free_space_in_subregion(
            self.destination_region_id,
            direction,
            observer_camera_id=observer_camera_id,
            cursor=cursor,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
            min_clearance_m=min_clearance_m,
            require_post_baseline=require_post_baseline,
        )

    def register_prismatic_fixture(
        self,
        fixture_id: str,
        *,
        camera_id: str,
        front_face_pixel_uv: tuple[int, int],
        pull_normal_xy: tuple[float, float] | None = None,
        baseline_state: str = "closed",
        cursor: SceneCursor | None = None,
    ) -> bool:
        return self.affordances.register_prismatic_fixture(
            fixture_id,
            camera_id=camera_id,
            front_face_pixel_uv=front_face_pixel_uv,
            pull_normal_xy=pull_normal_xy,
            baseline_state=baseline_state,
            cursor=cursor,
        )

    def assess_prismatic_articulation(
        self,
        fixture_id: str,
        *,
        cursor: SceneCursor | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
    ) -> PrismaticArticulationVerdict:
        return self.affordances.assess_prismatic_articulation(
            fixture_id,
            cursor=cursor,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
        )

    def register_revolute_fixture(
        self,
        fixture_id: str,
        *,
        camera_id: str,
        panel_pixel_uv: tuple[int, int],
        hinge_xyz_m: tuple[float, float, float],
        hinge_axis: str = "z",
        baseline_state: str = "closed",
        cursor: SceneCursor | None = None,
    ) -> bool:
        return self.affordances.register_revolute_fixture(
            fixture_id,
            camera_id=camera_id,
            panel_pixel_uv=panel_pixel_uv,
            hinge_xyz_m=hinge_xyz_m,
            hinge_axis=hinge_axis,
            baseline_state=baseline_state,
            cursor=cursor,
        )

    def assess_revolute_articulation(
        self,
        fixture_id: str,
        *,
        cursor: SceneCursor | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
    ) -> RevoluteArticulationVerdict:
        return self.affordances.assess_revolute_articulation(
            fixture_id,
            cursor=cursor,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
        )

    def register_dynamic_entities(
        self,
        entity_ids: Sequence[str],
        *,
        cursor: SceneCursor | None = None,
        robot_ee_xyz_m: tuple[float, float, float] | None = None,
    ) -> dict[str, TrackedEntityTemplate]:
        """Seed EvidenceScene v3.4 fast-path dynamic tracking templates from current scene state."""
        return self.tracker.register_from_evaluator(
            self.evaluator,
            entity_ids,
            cursor=cursor,
            robot_ee_xyz_m=robot_ee_xyz_m,
        )

    def detect_dynamic_intruders(
        self,
        views: Mapping[str, CalibratedCameraObservation],
        *,
        robot_ee_xyz_m: tuple[float, float, float] | None = None,
        robot_arm_points_xyz_m: Sequence[tuple[float, float, float]] = (),
    ) -> IntruderDetectionVerdict:
        """Detect dynamic foreground intrusions (e.g. human hands) while excluding known robot & targets."""
        return self.tracker.detect_dynamic_intruders(
            views,
            robot_ee_xyz_m=robot_ee_xyz_m,
            robot_arm_points_xyz_m=robot_arm_points_xyz_m,
        )

    def track_entity_fast(
        self,
        entity_id: str,
        views: Mapping[str, CalibratedCameraObservation],
        *,
        robot_ee_xyz_m: tuple[float, float, float] | None = None,
        robot_arm_points_xyz_m: Sequence[tuple[float, float, float]] = (),
        gripper_width_m: float | None = None,
        min_grasp_width_m: float = 0.0025,
        search_radius_m: float = 0.16,
        intruder_verdict: IntruderDetectionVerdict | None = None,
    ) -> EntityTrackingVerdict:
        """Low-latency (< 5 ms) ROI 3D tracking for streaming disturbance-resilient execution."""
        return self.tracker.track_entity_fast(
            entity_id,
            views,
            robot_ee_xyz_m=robot_ee_xyz_m,
            robot_arm_points_xyz_m=robot_arm_points_xyz_m,
            gripper_width_m=gripper_width_m,
            min_grasp_width_m=min_grasp_width_m,
            search_radius_m=search_radius_m,
            intruder_verdict=intruder_verdict,
        )

    def check_approach_corridor(
        self,
        start_xyz_m: tuple[float, float, float],
        target_xyz_m: tuple[float, float, float],
        *,
        cursor: SceneCursor | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
        corridor_radius_m: float = 0.025,
    ) -> ApproachClearanceVerdict:
        """Query EvidenceScene for 3D approach-corridor clearance before dispatching motion."""
        return self.evaluator.assess_approach_clearance(
            start_xyz_m,
            target_xyz_m,
            cursor=cursor,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
            corridor_radius_m=corridor_radius_m,
        )


__all__ = [
    "ReleaseOutcomeAssessment",
    "TransportEvidenceAdapter",
    "VerifiedContinuationResult",
    "VerifiedContinuationSource",
    "build_libero_camera_observations",
    "compensate_placement_target",
    "infer_panda_tcp_from_wrist_camera",
    "make_vlm_cluster_identity_matcher",
    "panda_wrist_valid_mask",
    "parse_single_object_instruction",
]
