"""Pure-stdlib HTTP client for the standalone EvidenceScene v4 Spatial State Runtime Service.

Consumes the transport-independent EvidenceScene v4 Machine Spatial API (`/v1/*`)
without importing any EvidenceScene internal Python/NumPy/C11 modules into SIRA core.
"""
from __future__ import annotations

import json
from typing import Any, Mapping, Sequence
from urllib.parse import urlencode
import urllib.request


class EvidenceSceneClient:
    """Thin pure-stdlib HTTP client for EvidenceScene v3 (`/v1/*`)."""

    def __init__(self, base_url: str, *, timeout_s: float = 12.0) -> None:
        cleaned = (base_url or "").strip().rstrip("/")
        if not cleaned:
            raise ValueError("EvidenceScene base_url must be non-empty")
        self.base_url = cleaned
        self.timeout_s = float(timeout_s)
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _get_json(self, path: str, query: Mapping[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        if query:
            qs = urlencode({k: v for k, v in query.items() if v is not None})
            if qs:
                url = f"{url}?{qs}"
        with self._opener.open(url, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _get_bytes(self, path: str) -> tuple[bytes, str, str]:
        url = f"{self.base_url}{path}"
        with self._opener.open(url, timeout=self.timeout_s) as resp:
            data = resp.read()
            mime = resp.headers.get("Content-Type") or "application/octet-stream"
            etag = resp.headers.get("ETag") or ""
            return data, mime, etag

    def _post_json(self, path: str, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        raw = json.dumps(dict(body or {})).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=raw,
            method="POST",
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        with self._opener.open(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def health(self) -> dict[str, Any]:
        return self._get_json("/v1/health")

    def get_snapshot(self, *, refresh: bool = False) -> dict[str, Any]:
        return self._get_json("/v1/snapshot", {"refresh": "1" if refresh else "0"})

    def get_surfels(self) -> dict[str, Any]:
        return self._get_json("/v1/surfels")

    def changes_since(self, *, scene_id: str, epoch: int, revision: int) -> dict[str, Any]:
        return self._get_json("/v1/changes", {"scene_id": scene_id, "epoch": int(epoch), "revision": int(revision)})

    def sync(self) -> dict[str, Any]:
        return self._post_json("/v1/sync", {})

    def reset(self, *, reason: str = "host_reset") -> dict[str, Any]:
        return self._post_json("/v1/reset", {"reason": reason})

    def assess_spatial_requirements(
        self,
        *,
        entity_id: str = "",
        task_mode: str = "body_grasp",
        reference_clock_id: str | None = None,
        reference_ns: int | None = None,
        max_age_ms: float = 2000.0,
        max_stddev_m: float | None = None,
        entity_point_m: Sequence[float] | None = None,
        expected_cursor: Mapping[str, Any] | None = None,
        refresh: bool = True,
    ) -> dict[str, Any]:
        return self._post_json(
            "/v1/assess",
            {
                "expected_cursor": expected_cursor,
                "entity_id": entity_id,
                "task_mode": task_mode,
                "reference_clock_id": reference_clock_id,
                "reference_ns": reference_ns,
                "max_age_ms": float(max_age_ms),
                "max_stddev_m": max_stddev_m,
                "entity_point_m": list(entity_point_m) if entity_point_m is not None else None,
                "refresh": bool(refresh),
            },
        )

    def revalidate_spatial_requirements(
        self,
        assessment_id: str,
        *,
        reference_clock_id: str | None = None,
        reference_ns: int | None = None,
    ) -> dict[str, Any]:
        return self._post_json(
            "/v1/revalidate",
            {
                "assessment_id": str(assessment_id),
                "reference_clock_id": reference_clock_id,
                "reference_ns": reference_ns,
            },
        )

    def release_assessment(self, assessment_id: str) -> dict[str, Any]:
        return self._post_json("/v1/release_assessment", {"assessment_id": assessment_id})

    def evaluate_viewpoints(
        self,
        assessment_id: str,
        *,
        candidates_xyz_m: Sequence[Sequence[float]] | None = None,
        reference_xyz_m: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        return self._post_json(
            "/v1/evaluate_viewpoints",
            {
                "assessment_id": str(assessment_id),
                "candidates_xyz_m": [list(c) for c in candidates_xyz_m] if candidates_xyz_m is not None else None,
                "reference_xyz_m": list(reference_xyz_m) if reference_xyz_m is not None else None,
            },
        )

    def select_surface_target(
        self,
        *,
        entity_id: str = "auto",
        point_index: int | None = None,
        target_xyz_m: Sequence[float] | None = None,
        reviewer_id: str = "operator",
        expected_cursor: Mapping[str, Any] | None = None,
        reason: str = "trax_surface_selection",
    ) -> dict[str, Any]:
        return self._post_json(
            "/v1/select_surface",
            {
                "expected_cursor": expected_cursor,
                "entity_id": str(entity_id),
                "point_index": point_index,
                "target_xyz_m": list(target_xyz_m) if target_xyz_m is not None else None,
                "reviewer_id": str(reviewer_id),
                "reason": str(reason),
            },
        )

    def verify_contact_event(
        self,
        contact: Mapping[str, Any],
        *,
        surface_tol_m: float = 0.022,
        free_margin_m: float = 0.028,
        expected_cursor: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Cross-check a host `ContactActionReceipt` against read-only EvidenceScene 3D geometry."""
        return self._post_json(
            "/v1/contact/verify",
            {
                "contact": dict(contact),
                "surface_tol_m": float(surface_tol_m),
                "free_margin_m": float(free_margin_m),
                "expected_cursor": dict(expected_cursor) if expected_cursor is not None else None,
            },
        )

    def get_entity_states(self, *, entity_id: str | None = None) -> dict[str, Any]:
        """Fetch Pillar 1 volumetric 3D entity states (`entity_states_3d`)."""
        return self._get_json("/v1/entities", {"entity_id": entity_id} if entity_id else None)

    def compute_scene_delta(
        self,
        *,
        before_cursor: Mapping[str, Any],
        after_cursor: Mapping[str, Any] | None = None,
        entity_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Compute Pillar 1 occlusion-honest structured 3D scene delta between cursors."""
        return self._post_json(
            "/v1/scene_delta",
            {
                "before_cursor": dict(before_cursor),
                "after_cursor": dict(after_cursor) if after_cursor is not None else None,
                "entity_ids": list(entity_ids) if entity_ids is not None else None,
            },
        )

    def check_swept_clearance(
        self,
        waypoints: Sequence[Sequence[Any]],
        *,
        tool_radius_m: float = 0.026,
        tool_length_m: float = 0.085,
        held_entity_id: str | None = None,
        exclude_entity_ids: Sequence[str] = (),
        exclude_initial_tool_volume: bool = False,
        robot_link_capsules_world: Sequence[Mapping[str, Any]] | None = None,
        use_merged_region_memory: bool = True,
        exclude_goal_radius_m: float = 0.0,
        exclude_target_xyz_m: Sequence[float] | None = None,
        unknown_policy: str = "conservative",
        step_m: float = 0.015,
        safety_margin_m: float = 0.008,
    ) -> dict[str, Any]:
        """Query Pillar 2 tri-state 3D swept clearance (`blocked > unknown > clear`)."""
        return self._post_json(
            "/v1/swept_clearance",
            {
                "waypoints": [list(w) for w in waypoints],
                "tool_radius_m": float(tool_radius_m),
                "tool_length_m": float(tool_length_m),
                "held_entity_id": held_entity_id,
                "exclude_entity_ids": list(exclude_entity_ids),
                "exclude_initial_tool_volume": bool(exclude_initial_tool_volume),
                "robot_link_capsules_world": (
                    None if robot_link_capsules_world is None else [dict(c) for c in robot_link_capsules_world]
                ),
                "use_merged_region_memory": bool(use_merged_region_memory),
                "exclude_goal_radius_m": float(exclude_goal_radius_m),
                "exclude_target_xyz_m": None if exclude_target_xyz_m is None else [float(v) for v in exclude_target_xyz_m[:3]],
                "unknown_policy": str(unknown_policy),
                "step_m": float(step_m),
                "safety_margin_m": float(safety_margin_m),
            },
        )

    def query_precision_feature(
        self,
        *,
        roi_center_xyz_m: Sequence[float],
        radius_m: float = 0.045,
        expected_kind: str | None = None,
        camera_ids: Sequence[str] | None = None,
        male_pose: Mapping[str, Any] | None = None,
        target_insertion_depth_m: float | None = None,
    ) -> dict[str, Any]:
        """Query Pillar 3 sub-centimeter bimodal foreground, precision feature & mating alignment."""
        return self._post_json(
            "/v1/precision_feature",
            {
                "roi_center_xyz_m": [float(v) for v in roi_center_xyz_m[:3]],
                "radius_m": float(radius_m),
                "expected_kind": expected_kind,
                "camera_ids": list(camera_ids) if camera_ids is not None else None,
                "male_pose": dict(male_pose) if male_pose is not None else None,
                "target_insertion_depth_m": target_insertion_depth_m,
            },
        )
