"""Unified, embodiment-agnostic SIRA Perception Bridge onto the frozen EvidenceScene v0.13
Stateful Spatial State Service (`evidencescene.client.SceneClient`).

Architectural invariants (`AGENTS.md`):
- Single authoritative perception owner (`SceneService` / `SceneClient` over ONE MVCC `SceneStore`,
  zero private RGB-D shadow caches and zero split-brain evaluators).
- Dual deployment with ONE identical client API:
    * Embedded in-process (`SceneClient.in_process(SceneService())`): zero-copy sub-ms for
      simulators and tests (default).
    * Service daemon (`SceneClient.connect(service_url)` over TCP/UDS + POSIX SHM / binary + SSE):
      multi-client physical robots and decoupled viewers.
- Exposes all four frozen EvidenceScene v4 service planes:
    * Write (`scene.writer`): `ingest_bundle`, `bind_entity`, `register_region`,
      `mark_effector_held`/`mark_effector_released`, `mark_entity_relocated`,
      `register_prismatic`/`register_revolute`, `pin_cursor`/`unpin_cursor`.
    * Query (`scene.queries`): `snapshot`, `get_entity_states`, `get_entity_summary`,
      `compute_scene_delta`, `check_swept_clearance` (with `exclude_support_plane_m`,
      `held_obb="auto"`, `exclude_initial_tool_volume`, and monotonic `blocked > unknown > clear`),
      `query_precision_feature`, `align_vo_frame`, `get_entity_track`, `assess_local_roi_change`,
      `verify_contact`, `verify_tool_tip_clearance`, `verify_lift_evacuation`,
      `verify_containment`, `verify_grasp_retention`, `verify_separation`,
      `query_entity_affordances` (with `best_proposal`), `find_free_space`,
      `assess_prismatic`, `assess_revolute`.
    * View (`scene.viewer`): `project_preview_points`, `views_metadata`.
    * Watch (`scene.watcher`): `changes_since`, `wait_for_changes`.
- Optional adapter module: gracefully degrades (`available == False`) when `evidencescene` or `numpy`
  is absent, without polluting pure-stdlib SIRA core modules.
"""
from __future__ import annotations

from contextlib import contextmanager, suppress
from dataclasses import dataclass, fields as _dc_fields, is_dataclass as _is_dc
import inspect
import math
import time
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class CalibratedRGBDFrame:
    """Transport-neutral calibrated RGB-D frame accepted by `SiraEvidenceSceneBridge`."""

    camera_id: str
    rgb_u8: np.ndarray
    depth_m: np.ndarray | None
    intrinsics_3x3: np.ndarray
    world_from_camera_4x4: np.ndarray
    mount: str = "fixed_world"
    fovy_deg: float = 60.0
    aspect: float | None = None
    valid_mask: np.ndarray | None = None
    exclude_mask: np.ndarray | None = None
    pose_source: str = "calibrated_known"
    distortion_coeffs: Sequence[float] = ()
    already_rectified: bool = False
    camera_convention: str = "opencv"
    far_plane_is_free_space: bool = False
    sensor_clock_id: str | None = None
    observation_ns: int | None = None


_SUPPORTED_KW_CACHE: dict[Any, frozenset[str] | None] = {}


def _supported_kwarg_names(target: Any) -> frozenset[str] | None:
    """Return supported keyword parameter names for a callable/dataclass, or None if `**kwargs` is accepted (sira-ydy)."""
    key = target
    if key in _SUPPORTED_KW_CACHE:
        return _SUPPORTED_KW_CACHE[key]
    supported: frozenset[str] | None = None
    try:
        if isinstance(target, type) and _is_dc(target):
            supported = frozenset(f.name for f in _dc_fields(target))
        else:
            sig = inspect.signature(target)
            if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                supported = None
            else:
                supported = frozenset(sig.parameters.keys())
    except (TypeError, ValueError):
        supported = None
    _SUPPORTED_KW_CACHE[key] = supported
    return supported


def _measured_pad_loads_n(pl: Any) -> tuple[float, float] | None:
    """Non-negative finite pad loads, or None when the pair is not a measurement."""
    if isinstance(pl, (str, bytes, bytearray)) or not isinstance(pl, Sequence) or len(pl) != 2:
        return None
    parsed: list[float] = []
    for v in pl:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        fv = float(v)
        if not math.isfinite(fv) or fv < 0.0:
            return None
        parsed.append(fv)
    return (parsed[0], parsed[1])


def _filter_supported_kwargs(target: Any, kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Filter optional newer ES kwargs against the installed target's supported signature (sira-ydy)."""
    supported = _supported_kwarg_names(target)
    if supported is None:
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in supported}


def _scene_open_params(frame_id: str, revisions: int, rgbd_bytes: int, pinned: int) -> Any:
    """Scene construction options. Cursors are not part of this spec."""
    from evidencescene.protocol.requests import SceneOpenParams  # type: ignore[import-not-found]

    return SceneOpenParams(frame_id=str(frame_id), if_exists="attach", max_retained_rgbd_revisions=max(4, int(revisions)), max_retained_rgbd_bytes=int(rgbd_bytes), max_pinned_cursors=int(pinned))


def _field(obj: Any, name: str, default: Any = None) -> Any:
    """Read an attribute or mapping key uniformly across dataclass receipts and JSON dicts."""
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _cursor_to_dict(cursor: Any) -> dict[str, Any] | None:
    if cursor is None:
        return None
    if isinstance(cursor, Mapping):
        if "epoch" in cursor and "revision" in cursor:
            out: dict[str, Any] = {"epoch": int(cursor["epoch"]), "revision": int(cursor["revision"])}
            if cursor.get("scene_id") is not None:
                out["scene_id"] = str(cursor["scene_id"])
            return out
        return None
    if hasattr(cursor, "epoch") and hasattr(cursor, "revision"):
        out = {"epoch": int(cursor.epoch), "revision": int(cursor.revision)}
        if getattr(cursor, "scene_id", None) is not None:
            out["scene_id"] = str(cursor.scene_id)
        return out
    return None


def _to_json_value(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _to_json_value(obj.to_dict())
    if isinstance(obj, Mapping):
        return {str(k): _to_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_value(v) for v in obj]
    return str(obj)


def _se2_delta_to_4x4(delta_xy_yaw_deg: Sequence[float]) -> np.ndarray:
    dx = float(delta_xy_yaw_deg[0])
    dy = float(delta_xy_yaw_deg[1])
    yaw = math.radians(float(delta_xy_yaw_deg[2]))
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4, dtype=np.float64)
    T[0, 0], T[0, 1] = c, -s
    T[1, 0], T[1, 1] = s, c
    T[0, 3], T[1, 3] = dx, dy
    return T


def _rotation_yaw_deg(R: np.ndarray) -> float:
    return float(math.degrees(math.atan2(float(R[1, 0]), float(R[0, 0]))))


def _coerce_waypoint_se3(
    wp: np.ndarray | Sequence[Any],
    *,
    default_rotation_3x3: np.ndarray | Sequence[Sequence[float]] | None = None,
) -> np.ndarray:
    arr = np.asarray(wp, dtype=np.float64)
    if arr.shape == (4, 4):
        return arr
    if arr.size == 3:
        T = np.eye(4, dtype=np.float64)
        if default_rotation_3x3 is not None:
            rot = np.asarray(default_rotation_3x3, dtype=np.float64).reshape(3, 3)
            if np.all(np.isfinite(rot)):
                T[:3, :3] = rot
        T[:3, 3] = arr.reshape(3)
        return T
    raise ValueError(f"Waypoint must be 3D xyz or 4x4 SE(3), got shape {arr.shape}")


def _coerce_capsule_dict(cap: Any) -> dict[str, Any]:
    if isinstance(cap, Mapping):
        p0 = cap.get("p0_local_m") or cap.get("p0_world_m") or cap.get("p0_xyz_m") or cap.get("p0")
        p1 = cap.get("p1_local_m") or cap.get("p1_world_m") or cap.get("p1_xyz_m") or cap.get("p1")
        if p0 is None or p1 is None:
            raise KeyError("Capsule mapping requires p0_local_m/p1_local_m (or p0_world_m/p1_world_m)")
        out: dict[str, Any] = {
            "p0_local_m": [float(v) for v in p0[:3]],
            "p1_local_m": [float(v) for v in p1[:3]],
            "radius_m": float(cap["radius_m"]),
        }
        if cap.get("name"):
            out["name"] = str(cap["name"])
        return out
    return {
        "p0_local_m": [float(v) for v in cap.p0_local_m[:3]],
        "p1_local_m": [float(v) for v in cap.p1_local_m[:3]],
        "radius_m": float(cap.radius_m),
    }


def _coerce_world_capsule_dict(cap: Any) -> dict[str, Any]:
    if isinstance(cap, Mapping):
        p0 = cap.get("p0_world_m") or cap.get("p0_xyz_m") or cap.get("p0_local_m") or cap.get("p0")
        p1 = cap.get("p1_world_m") or cap.get("p1_xyz_m") or cap.get("p1_local_m") or cap.get("p1")
        if p0 is None or p1 is None:
            raise KeyError("World capsule mapping requires p0_world_m/p1_world_m (or p0_xyz_m/p1_xyz_m)")
        out: dict[str, Any] = {
            "p0_world_m": [float(v) for v in p0[:3]],
            "p1_world_m": [float(v) for v in p1[:3]],
            "p0_xyz_m": [float(v) for v in p0[:3]],
            "p1_xyz_m": [float(v) for v in p1[:3]],
            "radius_m": float(cap["radius_m"]),
        }
        for k in ("name", "link_name", "effector_id", "arm_id", "owner_role", "robot_id"):
            if cap.get(k):
                out[k] = str(cap[k])
        if "name" in out and not (out.get("effector_id") or out.get("arm_id") or out.get("owner_role")):
            if ":" in out["name"]:
                out["effector_id"] = out["name"].split(":", 1)[0].strip()
            elif out["name"].strip().lower() in ("torso", "base", "waist", "body", "chest"):
                out["owner_role"] = "base"
        return out
    p0_attr = getattr(cap, "p0_world_m", None) or getattr(cap, "p0_xyz_m", None) or getattr(cap, "p0_local_m")
    p1_attr = getattr(cap, "p1_world_m", None) or getattr(cap, "p1_xyz_m", None) or getattr(cap, "p1_local_m")
    out_obj: dict[str, Any] = {
        "p0_world_m": [float(v) for v in p0_attr[:3]],
        "p1_world_m": [float(v) for v in p1_attr[:3]],
        "p0_xyz_m": [float(v) for v in p0_attr[:3]],
        "p1_xyz_m": [float(v) for v in p1_attr[:3]],
        "radius_m": float(cap.radius_m),
    }
    for k in ("name", "link_name", "effector_id", "arm_id", "owner_role", "robot_id"):
        v = getattr(cap, k, None)
        if v:
            out_obj[k] = str(v)
    return out_obj


def _map_intent_to_contact_mode(intent_or_mode: str | None) -> tuple[str, bool]:
    """Plane-3 translation of legacy SIRA intent tokens into ES v0.13 pure geometric contact_mode + keep_upright."""
    tok = str(intent_or_mode or "auto").strip().lower()
    if tok in ("auto", "antipodal", "rim_pinch", "handle_wrap", "normal_press", "planar_push"):
        return tok, False
    words = set(tok.replace("-", " ").replace("_", " ").replace("/", " ").split())
    upright = bool(words & {"transport", "upright", "liquid", "carry"})
    if tok in ("rim", "grasp_rim", "pinch_rim", "lip") or bool(words & {"rim", "lip"}):
        return "rim_pinch", upright
    if tok in ("handle", "grasp_handle", "pull", "pull_open") or bool(words & {"handle", "knob", "pull"}):
        return "handle_wrap", upright
    if tok in ("press", "press_control", "toggle") or bool(words & {"press", "toggle", "button"}):
        return "normal_press", False
    if tok in ("push", "push_object", "slide", "nudge") or bool(words & {"slide", "nudge"}):
        return "planar_push", False
    if upright:
        return "auto", True
    if tok in ("antipodal_body", "body_grasp"):
        return "antipodal", False
    return "auto", False



def _is_domain_not_found(exc: BaseException) -> bool:
    """True when a perception exception means "this entity/region is not resolvable" rather than a transport fault."""
    t, m = type(exc).__name__.lower(), str(exc).lower()
    return ("notfound" in t or "not_found" in t or "unknownentity" in t or "missing" in t
            or ("entity" in m and ("not found" in m or "unknown entity" in m or "no such" in m))
            or ("region" in m and ("not found" in m or "unknown region" in m)))

def _unpack_receipt_dict(res: Any) -> dict[str, Any]:
    raw = _to_json_value(res)
    if not isinstance(raw, Mapping):
        return {"result": raw}
    out = dict(raw)
    if isinstance(out.get("data"), Mapping):
        for k, v in out["data"].items():
            out.setdefault(str(k), v)
    if isinstance(out.get("details"), Mapping):
        for k, v in out["details"].items():
            out.setdefault(str(k), v)
    if "status" in out and "decision" not in out:
        out["decision"] = out["status"]
    return out



def _pinned_cursor_items(receipt: Any) -> tuple[Any, ...]:
    """Extract the pinned-cursor list from `SceneHandle.pinned_cursors()` across its two shapes.

    It used to return a bare list; it now returns a typed receipt carrying `pinned_cursors`. Reading the wrong
    shape silently yields an empty live set, which disables eviction and lets the server raise SceneCapacityError
    in the middle of a scored episode.
    """
    if receipt is None:
        return ()
    if isinstance(receipt, Mapping):
        for k in ("pinned_cursors", "cursors"):
            v = receipt.get(k)
            if isinstance(v, Sequence) and not isinstance(v, (str, bytes)):
                return tuple(v)
        return ()
    items = getattr(receipt, "pinned_cursors", None)
    if isinstance(items, Sequence) and not isinstance(items, (str, bytes)):
        return tuple(items)
    if isinstance(receipt, Sequence) and not isinstance(receipt, (str, bytes)):
        return tuple(receipt)
    return ()


class SiraEvidenceSceneBridge:
    """Single-authority SIRA bridge onto the frozen EvidenceScene v4 `SceneClient` service.

    All perception state lives inside the authoritative `SceneService` / `SceneStore`. SIRA holds
    only lightweight cursor bookmarks (`_cursor_by_turn`) and effector-to-entity holding labels
    (`_held_entity_by_effector`), never copying or caching raw RGB-D tensors.
    """

    def __init__(
        self,
        scene_id: str = "sira_scene",
        *,
        frame_id: str = "world",
        workspace_bounds_xy_m: tuple[float, float, float, float] | None = None,
        max_retained_rgbd_revisions: int = 36,
        max_retained_rgbd_bytes: int | None = None,
        max_pinned_cursors: int = 8,
        auto_pin_baselines: bool | None = None,
        clock_id: str = "host_monotonic",
        runtime: Any | None = None,
        client: Any | None = None,
        service_url: str | None = None,
        use_shm: bool = True,
        concept_segmenter: Any | None = None,
        use_local_concepts: bool = False,
        stereo_estimator: Any | None = None,
        enable_multiview_stereo: bool = True,
    ) -> None:
        self.scene_id = str(scene_id)
        self.frame_id = str(frame_id)
        self.clock_id = str(clock_id)
        self._stereo_estimator: Any | None = stereo_estimator
        self._enable_multiview_stereo: bool = bool(enable_multiview_stereo)
        if use_local_concepts and concept_segmenter is None:
            try:
                from evidencescene.perception import SAM3ConceptSegmenter
                concept_segmenter = SAM3ConceptSegmenter(local_files_only=True)
            except ImportError:
                pass  # The geometry service can still ingest RGB-D.
        self._concept_segmenter: Any | None = concept_segmenter
        self._probed_segmenter: Any | None = concept_segmenter
        self._concept_segmenter_ready, self._concept_segmenter_error = self._probe_concept_segmenter(concept_segmenter)
        self._workspace_bounds_xy_m = workspace_bounds_xy_m
        self._max_pinned_cursors = max(1, int(max_pinned_cursors))
        self._auto_pin_baselines = (
            (self._max_pinned_cursors >= 4) if auto_pin_baselines is None else bool(auto_pin_baselines)
        )
        self._auto_pinned_cursors: list[dict[str, Any]] = []
        self._caller_pinned_cursors: list[tuple[dict[str, Any], str]] = []
        self._grasp_pin_by_entity: dict[str, dict[str, Any]] = {}
        self._auto_pinned_epochs: set[int] = set()
        self._last_reference_poses_xyz_m: dict[str, Any] = {}
        self._reference_pose_cursors = ()
        eff_rgbd_bytes = (
            max(16 * 1024 * 1024, int(max_retained_rgbd_bytes))
            if max_retained_rgbd_bytes is not None
            else min(512 * 1024 * 1024, max(256 * 1024 * 1024, max(4, int(max_retained_rgbd_revisions)) * 12 * 1024 * 1024))
        )
        self._max_retained_rgbd_bytes = eff_rgbd_bytes
        self._service: Any = None
        self._owns_service: bool = False
        self._client: Any = None
        self._owns_client: bool = False
        self._scene: Any = None
        self._is_remote: bool = False
        self._runtime: Any = None
        self._evaluator: Any = None
        self._affordance: Any = None
        self._available: bool = False
        self._version: str = "unavailable"
        self._has_ingested: bool = False
        self._last_base_epoch: int = 0
        self._last_obs_ns: int = 0
        self._cursor_by_turn: dict[int, dict[str, Any]] = {}
        self._ingest_cursor_by_turn: dict[int, dict[str, Any]] = {}
        self._latest_ingest_turn: int | None = None
        self._latest_cursor: dict[str, Any] | None = None
        self._robot_id: str = "default"
        self._held_entity_by_effector: dict[tuple[str, str], str] = {}
        self._held_effector_rot_by_robot: dict[tuple[str, str], np.ndarray] = {}
        self._latest_effector_rot_3x3: dict[tuple[str, str], np.ndarray] = {}
        self._held_has_local_obb: set[str] = set()
        self._last_ingested_robot_state_by_robot: dict[str, Any] = {}
        self._last_known_link_capsules_by_robot: dict[str, tuple[dict[str, Any], ...]] = {}

        try:
            import evidencescene as _es  # type: ignore[import-not-found]
            from evidencescene.client import SceneClient  # type: ignore[import-not-found]

            self._version = str(getattr(_es, "__version__", "4.0.0"))

            if client is not None:
                self._client = client
                self._owns_client = False
                self._is_remote = not bool(getattr(client, "is_local", False))
                self._scene = self._client.open_scene(self.scene_id, _scene_open_params(self.frame_id, max_retained_rgbd_revisions, eff_rgbd_bytes, self._max_pinned_cursors))
            elif service_url:
                self._client = SceneClient.connect(str(service_url), use_shm=bool(use_shm))
                self._owns_client = True
                self._is_remote = True
                self._scene = self._client.open_scene(self.scene_id, _scene_open_params(self.frame_id, max_retained_rgbd_revisions, eff_rgbd_bytes, self._max_pinned_cursors))
            else:
                from evidencescene.service.scene_service import SceneService  # type: ignore[import-not-found]

                service_options = {}
                if callable(getattr(self._concept_segmenter, "segment_text", None)) and "part_observer" in (_supported_kwarg_names(SceneService) or ()):
                    from evidencescene.perception.part_observations import ObservedPartResolver
                    service_options["part_observer"] = ObservedPartResolver(self._concept_segmenter)
                self._service = SceneService(**service_options)
                self._owns_service = True
                self._is_remote = False
                self._workspace_bounds_xy_m = workspace_bounds_xy_m
                if runtime is not None:
                    from evidencescene.service.scene_service import ManagedScene  # type: ignore[import-not-found]

                    self._runtime = runtime
                    self.frame_id = str(getattr(runtime, "frame_id", self.frame_id))
                    snap0 = runtime.store.snapshot()
                    self.scene_id = str(getattr(snap0.cursor, "scene_id", self.scene_id))
                    managed = ManagedScene(runtime, **service_options)
                    with self._service._lock:
                        self._service._scenes[self.scene_id] = managed
                    self._evaluator = managed.evaluator
                    self._affordance = managed.affordance
                    self._client = self._service.local_client()
                    self._owns_client = True
                    self._scene = self._client.get_scene(self.scene_id)
                else:
                    self._client = self._service.local_client()
                    self._owns_client = True
                    self._scene = self._client.open_scene(self.scene_id, _scene_open_params(self.frame_id, max_retained_rgbd_revisions, eff_rgbd_bytes, self._max_pinned_cursors))
                    self._runtime = self._service.get_runtime(self.scene_id)

                if workspace_bounds_xy_m is not None:
                    ev = self.evaluator
                    if ev is not None:
                        if hasattr(ev, "workspace_bounds_xy_m"):
                            ev.workspace_bounds_xy_m = workspace_bounds_xy_m
                        elif hasattr(ev, "_workspace_bounds_xy_m"):
                            ev._workspace_bounds_xy_m = workspace_bounds_xy_m

            info = self._scene.info()
            self.scene_id = str(info.scene_id)
            self.frame_id = str(info.frame_id)
            init_cur = _cursor_to_dict(info.cursor)
            if init_cur is not None and int(init_cur.get("revision", 0)) > 0:
                self._has_ingested = True
                self._latest_cursor = init_cur

            self._available = all(
                hasattr(self._scene, plane) for plane in ("writer", "queries", "viewer", "watcher")
            ) and all(
                hasattr(self._scene.queries, qname)
                for qname in (
                    "snapshot",
                    "entities",
                    "query_pixels",
                    "observe_roi",
                    "align_vo_frame",
                    "changes",
                    "check_clearance",
                    "propose_contacts",
                    "propose_drop_slots",
                    "query_articulation",
                    "verify",
                    "measure_precision",
                )
            )
        except Exception:
            self._available = False

    def close(self) -> None:
        """Close owned local client/service and concept segmenter resources cleanly."""
        seg, self._concept_segmenter = self._concept_segmenter, None
        self._concept_segmenter_ready = False
        if seg is not None:
            try:
                if hasattr(seg, "close"):
                    seg.close()
            except Exception:
                pass
        if self._owns_client and self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None
        if self._owns_service and self._service is not None:
            try:
                self._service.shutdown()
            except Exception:
                pass
            self._service = None

    def __enter__(self) -> SiraEvidenceSceneBridge:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Properties & introspection
    # ------------------------------------------------------------------
    @property
    def available(self) -> bool:
        return self._available

    @property
    def version(self) -> str:
        return self._version

    @property
    def source_tag(self) -> str:
        return f"evidencescene_{self._version}"

    @property
    def is_remote(self) -> bool:
        return self._is_remote

    @property
    def client(self) -> Any:
        return self._client

    @property
    def scene(self) -> Any:
        return self._scene

    @property
    def writer(self) -> Any:
        return None if self._scene is None else self._scene.writer

    @property
    def queries(self) -> Any:
        return None if self._scene is None else self._scene.queries

    @property
    def viewer(self) -> Any:
        return None if self._scene is None else self._scene.viewer

    @property
    def watcher(self) -> Any:
        return None if self._scene is None else self._scene.watcher

    @property
    def runtime(self) -> Any:
        return self._runtime

    @property
    def evaluator(self) -> Any:
        if self._evaluator is None and self._runtime is not None:
            self._evaluator = self._runtime.create_relation_evaluator()
        return self._evaluator

    @property
    def affordance(self) -> Any:
        if self._affordance is None:
            ev = self.evaluator
            if ev is not None:
                from evidencescene.affordance import AffordanceAnalyzer  # type: ignore[import-not-found]

                self._affordance = AffordanceAnalyzer(ev)
        return self._affordance

    @property
    def has_ingested(self) -> bool:
        return self._has_ingested

    @staticmethod
    def _probe_concept_segmenter(seg: Any | None) -> tuple[bool, str | None]:
        if seg is None:
            return False, None
        if getattr(seg, "_model", None) is None:
            check_fn = getattr(seg, "check_dependencies", None)
            if callable(check_fn):
                return tuple(check_fn())  # type: ignore[return-value]
            if type(seg).__name__ == "SAM3ConceptSegmenter":
                from sira.embodied_world import validate_sam3_dependencies

                return validate_sam3_dependencies(strict=False)
        return True, None

    @property
    def concept_segmenter_available(self) -> bool:
        if self._concept_segmenter is not self._probed_segmenter:
            self._probed_segmenter = self._concept_segmenter
            self._concept_segmenter_ready, self._concept_segmenter_error = self._probe_concept_segmenter(
                self._concept_segmenter
            )
        return bool(self._concept_segmenter is not None and self._concept_segmenter_ready)

    @property
    def concept_segmenter_error(self) -> str | None:
        return self._concept_segmenter_error

    @property
    def latest_cursor(self) -> dict[str, Any] | None:
        return None if self._latest_cursor is None else dict(self._latest_cursor)

    @property
    def held_entities(self) -> dict[str, str]:
        return {eff: eid for (rid, eff), eid in self._held_entity_by_effector.items() if rid == self._robot_id}

    @property
    def _held_effector_rot_3x3(self) -> dict[str, np.ndarray]:
        return {eff: rot for (rid, eff), rot in self._held_effector_rot_by_robot.items() if rid == self._robot_id}

    @staticmethod
    def _lifecycle_held_by(state: Mapping[str, Any], robot_id: str, effector_id: str) -> bool:
        if not isinstance(state, Mapping) or state.get("state") != "held_by_effector": return False
        return str(state.get("effector_id") or "") == str(effector_id) and str((state.get("metrics") or {}).get("robot_id") or "default") == str(robot_id)

    def cursor_for_turn(self, turn: int) -> dict[str, Any] | None:
        cur = self._cursor_by_turn.get(int(turn))
        return None if cur is None else dict(cur)

    def capabilities(self) -> dict[str, Any]:
        return {
            "available": self._available,
            "version": self._version,
            "transport": "remote_service" if self._is_remote else "in_process_service",
            "frame_id": self.frame_id,
            "scene_id": self.scene_id,
            "planes": ["writer", "queries", "viewer", "watcher"] if self._available else [],
            "pillars": (
                ["entity_graph_delta", "swept_clearance", "precision_mating", "tracking_4d_vo", "stateful_service_v4"]
                if self._available
                else []
            ),
        }

    def _next_obs_ns(self, observation_ns: int | None = None) -> int:
        if observation_ns is not None:
            return int(observation_ns)  # EvidenceScene handles stale captures in their own clock domain.
        now = time.monotonic_ns()
        if now <= self._last_obs_ns:
            now = self._last_obs_ns + 1000
        self._last_obs_ns = now
        return now

    def _to_es_frame(
        self,
        frame: CalibratedRGBDFrame | Any,
        *,
        clock_id: str | None = None,
        observation_ns: int | None = None,
        pose_source_override: str | None = None,
        world_from_camera_override: np.ndarray | None = None,
    ) -> Any:
        from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame as _ESCalibratedRGBDFrame  # type: ignore[import-not-found]

        if isinstance(frame, _ESCalibratedRGBDFrame):
            eff_clk = frame.sensor_clock_id or clock_id or ""
            eff_obs = frame.observation_ns if frame.observation_ns is not None else observation_ns
            if (
                pose_source_override is None
                and world_from_camera_override is None
                and eff_clk == frame.sensor_clock_id
                and eff_obs == frame.observation_ns
            ):
                return frame
            return _ESCalibratedRGBDFrame(
                **_filter_supported_kwargs(
                    _ESCalibratedRGBDFrame,
                    {
                        "camera_id": frame.camera_id,
                        "rgb_u8": frame.rgb_u8,
                        "depth_m": frame.depth_m,
                        "intrinsics_3x3": frame.intrinsics_3x3,
                        "world_from_camera_4x4": (
                            frame.world_from_camera_4x4
                            if world_from_camera_override is None
                            else np.asarray(world_from_camera_override, dtype=np.float64).reshape(4, 4)
                        ),
                        "distortion_coeffs": frame.distortion_coeffs,
                        "already_rectified": frame.already_rectified,
                        "camera_convention": frame.camera_convention,
                        "mount": frame.mount,
                        "valid_mask": frame.valid_mask,
                        "exclude_mask": frame.exclude_mask,
                        "robot_surface_masks": getattr(frame, "robot_surface_masks", None),
                        "observation_id": getattr(frame, "observation_id", ""),
                        "fovy_deg": frame.fovy_deg,
                        "aspect": frame.aspect,
                        "pose_source": str(pose_source_override or frame.pose_source),
                        "sensor_clock_id": eff_clk,
                        "observation_ns": eff_obs,
                        "far_plane_is_free_space": bool(getattr(frame, "far_plane_is_free_space", False)),
                    },
                )
            )

        if isinstance(frame, CalibratedRGBDFrame) or (
            hasattr(frame, "camera_id") and hasattr(frame, "rgb_u8") and hasattr(frame, "intrinsics_3x3")
        ):
            rgb = np.asarray(frame.rgb_u8, dtype=np.uint8)
            raw_depth = getattr(frame, "depth_m", None)
            vm = getattr(frame, "valid_mask", None)
            if raw_depth is None:
                depth = np.zeros(rgb.shape[:2], dtype=np.float32)
                if vm is None:
                    vm = np.zeros(rgb.shape[:2], dtype=np.bool_)
            else:
                depth = np.asarray(raw_depth, dtype=np.float32)
            K = np.asarray(frame.intrinsics_3x3, dtype=np.float64).reshape(3, 3)
            T = (
                np.asarray(frame.world_from_camera_4x4, dtype=np.float64).reshape(4, 4)
                if world_from_camera_override is None
                else np.asarray(world_from_camera_override, dtype=np.float64).reshape(4, 4)
            )
            h, w = depth.shape[:2]
            raw_aspect = getattr(frame, "aspect", None)
            aspect = float(raw_aspect) if raw_aspect is not None else float(w) / float(max(1, h))
            em = getattr(frame, "exclude_mask", None)
            dist = tuple(float(c) for c in (getattr(frame, "distortion_coeffs", ()) or ()))
            f_clk = getattr(frame, "sensor_clock_id", None)
            f_obs = getattr(frame, "observation_ns", None)
            eff_clk = str(f_clk) if f_clk is not None else (str(clock_id) if clock_id is not None else "")
            eff_obs = f_obs if f_obs is not None else observation_ns
            return _ESCalibratedRGBDFrame(
                **_filter_supported_kwargs(
                    _ESCalibratedRGBDFrame,
                    {
                        "camera_id": str(frame.camera_id),
                        "rgb_u8": rgb,
                        "depth_m": depth,
                        "intrinsics_3x3": K,
                        "world_from_camera_4x4": T,
                        "distortion_coeffs": dist,
                        "already_rectified": bool(getattr(frame, "already_rectified", False)),
                        "camera_convention": str(getattr(frame, "camera_convention", "opencv")),
                        "mount": str(getattr(frame, "mount", "fixed_world")),
                        "fovy_deg": float(getattr(frame, "fovy_deg", 60.0)),
                        "aspect": aspect,
                        "valid_mask": None if vm is None else np.asarray(vm, dtype=np.bool_),
                        "exclude_mask": None if em is None else np.asarray(em, dtype=np.bool_),
                        "pose_source": str(pose_source_override or getattr(frame, "pose_source", "calibrated_known")),
                        "sensor_clock_id": eff_clk,
                        "observation_ns": eff_obs,
                        "far_plane_is_free_space": bool(getattr(frame, "far_plane_is_free_space", False)),
                    },
                )
            )
        raise TypeError(f"Unsupported frame input type: {type(frame).__name__}")

    def _prepare_es_frames_for_ingest(
        self,
        frames: Sequence[CalibratedRGBDFrame | Any],
        *,
        clock_id: str | None = None,
        observation_ns: int | None = None,
    ) -> tuple[list[Any], dict[str, Any]]:
        """Convert frames preserving per-frame exposure timing/clocks, then run fail-closed stereo."""
        from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame as _ESCalibratedRGBDFrame  # type: ignore[import-not-found]

        has_frame_obs = any(getattr(f, "observation_ns", None) is not None for f in frames)
        has_frame_clk = any(
            (not isinstance(f, _ESCalibratedRGBDFrame)) and getattr(f, "sensor_clock_id", None) is not None
            for f in frames
        )
        bundle_obs = int(observation_ns) if (observation_ns is not None and not has_frame_obs) else None
        if has_frame_clk:
            bundle_clk = None
        elif clock_id is not None:
            bundle_clk = str(clock_id)
        elif bundle_obs is not None:
            bundle_clk = str(self.clock_id)
        else:
            bundle_clk = None
        es_frames = [self._to_es_frame(f, clock_id=bundle_clk, observation_ns=bundle_obs) for f in frames]
        multiview_stereo_meta: dict[str, Any] = {}
        if self._enable_multiview_stereo and len(es_frames) >= 2:
            try:
                from evidencescene.perception import populate_multiview_stereo_frames as _pop_mv_stereo  # type: ignore[import-not-found]

                es_frames, mv_res = _pop_mv_stereo(es_frames, stereo_estimator=self._stereo_estimator)
                multiview_stereo_meta = {
                    cid: {"method": r.method, "valid_fraction": round(float(r.valid_fraction), 4), "partners": list(r.partner_camera_ids)}
                    for cid, r in mv_res.items()
                }
            except ImportError:
                pass
        return es_frames, multiview_stereo_meta

    def _resolve_cursor(
        self,
        *,
        cursor: Mapping[str, Any] | None = None,
        turn: int | None = None,
    ) -> dict[str, Any] | None:
        if cursor is not None:
            return _cursor_to_dict(cursor)
        if turn is not None:
            return self.cursor_for_turn(turn)
        return self.latest_cursor

    def _record_cursor(self, payload: Any) -> dict[str, Any] | None:
        cur = _cursor_to_dict(_field(payload, "cursor") or _field(payload, "scene_cursor"))
        if cur is not None:
            self._latest_cursor = cur
        return cur

    # ------------------------------------------------------------------
    # Write Plane: Lifecycle, atomic ingestion & milestone cursor pinning
    # ------------------------------------------------------------------
    def upsert_robot_spec(
        self, *, robot_id: str = "default", arms: Sequence[str] = ("default",), max_jaw_width_m: float | None = None,
        preferred_reach_range_m: Sequence[float] | None = None, tool_capsules_local: Sequence[Any] = (),
        finger_thickness_m: float = 0.015, finger_pad_length_m: float = 0.045, min_grasp_depth_m: float = 0.012,
        wrist_to_tcp_m: float = 0.125, jaw_pad_calibration: Mapping[str, Any] | None = None,
        open_jaw_span_m: float | None = None,
    ) -> dict[str, Any]:
        """Register static physical RobotSpec once in EvidenceScene v0.13+ (survives scene.reset)."""
        if not self._available:
            return {"status": "unavailable", "reason": "evidencescene_unavailable"}
        from evidencescene import EffectorSpec, RobotSpec  # type: ignore[import-not-found]
        rid = str(robot_id or "default").strip() or "default"
        reach_rng = (float(preferred_reach_range_m[0]), float(preferred_reach_range_m[1])) if (preferred_reach_range_m is not None and len(preferred_reach_range_m) >= 2) else None
        caps = tuple(_coerce_capsule_dict(c) for c in tool_capsules_local) if tool_capsules_local else ({"p0_local_m": [0.0, 0.0, 0.0], "p1_local_m": [0.0, 0.0, -0.085], "radius_m": 0.026},)
        shared_pad = jaw_pad_calibration if (isinstance(jaw_pad_calibration, Mapping) and "pad_width_y_m" in jaw_pad_calibration) else None
        def _mk_eff(aid: str) -> Any:
            pad = shared_pad if shared_pad is not None else (jaw_pad_calibration.get(aid) if isinstance(jaw_pad_calibration, Mapping) else None)
            kw = {"tool_capsules_local": caps, "max_jaw_width_m": None if max_jaw_width_m is None else float(max_jaw_width_m), "finger_thickness_m": float(finger_thickness_m), "finger_pad_length_m": float(finger_pad_length_m), "min_grasp_depth_m": float(min_grasp_depth_m), "wrist_to_tcp_m": float(wrist_to_tcp_m), "preferred_reach_range_m": reach_rng, **({"jaw_pad_calibration": pad} if pad is not None else {}), **({"open_jaw_span_m": float(open_jaw_span_m)} if open_jaw_span_m is not None else {})}
            return EffectorSpec(**_filter_supported_kwargs(EffectorSpec, kw))
        arm_ids = [str(a) for a in (arms or ("default",)) if str(a).strip()] or ["default"]
        eff_map = {aid: _mk_eff(aid) for aid in arm_ids}
        if "default" not in eff_map:
            eff_map["default"] = eff_map[arm_ids[0]]
        self._robot_id = rid
        rec = self._scene.writer.upsert_robot(RobotSpec(robot_id=rid, effectors=eff_map))
        self._robot_spec_registered = True
        out = _unpack_receipt_dict(rec)
        if isinstance(out, dict):
            out["robot_spec_registered"] = True
            out["robot_id"] = rid
        return out

    def _build_es_robot_state(
        self,
        *,
        robot_id: str | None = None,
        robot_link_capsules_world: Sequence[Mapping[str, Any]] | None = None,
        effector_poses_world: Mapping[str, Any] | None = None,
        jaw_widths_by_arm: Mapping[str, float] | None = None,
        pad_contact_loads_by_arm: Mapping[str, Sequence[float]] | None = None,
        station_xyyaw: Sequence[float] | None = None,
        observation_ns: int | None = None,
        clock_id: str | None = None,
        capture_time_observed: bool = False,
    ) -> Any | None:
        eff_rid = str(robot_id or self._robot_id).strip() or "default"
        has_any = (
            robot_link_capsules_world is not None
            or bool(effector_poses_world)
            or bool(jaw_widths_by_arm)
            or bool(pad_contact_loads_by_arm)
            or station_xyyaw is not None
        )
        if not has_any:
            return None
        from evidencescene import EffectorState, RobotState  # type: ignore[import-not-found]

        eff_states: dict[str, Any] = {}
        arm_keys = set(effector_poses_world or ()) | set(jaw_widths_by_arm or ()) | set(pad_contact_loads_by_arm or ())
        for aid in arm_keys:
            pose_se3 = None
            orientation_observed = False
            raw_p = (effector_poses_world or {}).get(aid)
            if raw_p is not None:
                if isinstance(raw_p, Mapping):
                    xyz = raw_p.get("xyz_m")
                    if isinstance(xyz, Sequence) and len(xyz) >= 3:
                        rot = raw_p.get("rot_3x3")
                        app_ax = raw_p.get("approach_axis_xyz")
                        jaw_ax = raw_p.get("jaw_open_axis_xyz")
                        quat = raw_p.get("quat_xyzw")
                        if isinstance(rot, Sequence) and len(rot) == 3:
                            pose_se3 = [
                                [float(rot[0][0]), float(rot[0][1]), float(rot[0][2]), float(xyz[0])],
                                [float(rot[1][0]), float(rot[1][1]), float(rot[1][2]), float(xyz[1])],
                                [float(rot[2][0]), float(rot[2][1]), float(rot[2][2]), float(xyz[2])],
                                [0.0, 0.0, 0.0, 1.0],
                            ]
                        elif isinstance(app_ax, Sequence) and len(app_ax) == 3 and isinstance(jaw_ax, Sequence) and len(jaw_ax) == 3:
                            z_ax = np.asarray(app_ax, dtype=np.float64)
                            nz = float(np.linalg.norm(z_ax))
                            x_raw = np.asarray(jaw_ax, dtype=np.float64)
                            if nz > 1e-9:
                                z_ax = z_ax / nz
                                x_ax = x_raw - float(np.dot(x_raw, z_ax)) * z_ax
                                nx = float(np.linalg.norm(x_ax))
                                if nx > 1e-9:
                                    x_ax = x_ax / nx
                                    y_ax = np.cross(z_ax, x_ax)
                                    R_m = np.column_stack([x_ax, y_ax, z_ax])
                                    pose_se3 = [
                                        [float(R_m[0, 0]), float(R_m[0, 1]), float(R_m[0, 2]), float(xyz[0])],
                                        [float(R_m[1, 0]), float(R_m[1, 1]), float(R_m[1, 2]), float(xyz[1])],
                                        [float(R_m[2, 0]), float(R_m[2, 1]), float(R_m[2, 2]), float(xyz[2])],
                                        [0.0, 0.0, 0.0, 1.0],
                                    ]
                        elif isinstance(quat, Sequence) and len(quat) == 4:
                            qx, qy, qz, qw = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
                            qn = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
                            if qn > 1e-9:
                                qx, qy, qz, qw = qx / qn, qy / qn, qz / qn, qw / qn
                                pose_se3 = [
                                    [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw), float(xyz[0])],
                                    [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw), float(xyz[1])],
                                    [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy), float(xyz[2])],
                                    [0.0, 0.0, 0.0, 1.0],
                                ]
                        orientation_observed = pose_se3 is not None
                        if pose_se3 is None and raw_p.get("yaw_rad") is not None:
                            c, s = math.cos(float(raw_p["yaw_rad"])), math.sin(float(raw_p["yaw_rad"]))
                            pose_se3 = [
                                [c, -s, 0.0, float(xyz[0])],
                                [s, c, 0.0, float(xyz[1])],
                                [0.0, 0.0, 1.0, float(xyz[2])],
                                [0.0, 0.0, 0.0, 1.0],
                            ]
                        if pose_se3 is None:
                            pose_se3 = _coerce_waypoint_se3(xyz, default_rotation_3x3=self._latest_effector_rot_3x3.get((eff_rid, str(aid)))).tolist()
                else:
                    orientation_observed = np.shape(raw_p) == (4, 4)
                    pose_se3 = _coerce_waypoint_se3(raw_p, default_rotation_3x3=self._latest_effector_rot_3x3.get((eff_rid, str(aid)))).tolist()
            if pose_se3 is not None:
                self._latest_effector_rot_3x3[(eff_rid, str(aid))] = np.asarray(pose_se3, dtype=np.float64)[:3, :3].copy()
            jw, pl = (jaw_widths_by_arm or {}).get(aid), (pad_contact_loads_by_arm or {}).get(aid)
            eff_kw: dict[str, Any] = {
                "pose_se3": pose_se3,
                "pose_observed": capture_time_observed and orientation_observed,
                "jaw_width_m": None if jw is None else float(jw),
            }
            measured = _measured_pad_loads_n(pl)
            if measured is not None:
                eff_kw["pad_contact_loads_n"] = measured
            eff_states[str(aid)] = EffectorState(**_filter_supported_kwargs(EffectorState, eff_kw))
        caps = (
            None
            if robot_link_capsules_world is None
            else tuple(_coerce_world_capsule_dict(c) for c in robot_link_capsules_world)
        )
        b_pose = (float(station_xyyaw[0]), float(station_xyyaw[1]), float(station_xyyaw[2])) if station_xyyaw is not None else None
        return RobotState(
            robot_id=eff_rid,
            base_pose_xyyaw=b_pose,
            link_capsules_world=caps,
            effectors=eff_states,
            timestamp_ns=observation_ns,
            clock_id=clock_id,
        )

    @contextmanager
    def _ephemeral_robot_capsules(self, robot_link_capsules_world: Sequence[Mapping[str, Any]] | None, cursor: Mapping[str, Any] | None, *, robot_id: str | None = None):
        if robot_link_capsules_world is None or cursor is not None or not self._available:
            yield cursor
            return
        eff_rid = str(robot_id or self._robot_id).strip() or "default"
        last_rs = self._last_ingested_robot_state_by_robot.get(eff_rid)
        sync_ts, sync_clk = getattr(last_rs, "timestamp_ns", None), getattr(last_rs, "clock_id", None) or self.clock_id
        r_state = self._build_es_robot_state(robot_id=eff_rid, robot_link_capsules_world=robot_link_capsules_world, observation_ns=sync_ts, clock_id=sync_clk)
        prev_caps = self._last_known_link_capsules_by_robot.get(eff_rid, ())
        if r_state is None or (getattr(r_state, "link_capsules_world", None) == prev_caps and prev_caps):
            yield cursor
            return
        temp_cur, pushed, temp_pinned_full, full_cur = cursor, False, None, self._latest_cursor
        if full_cur is not None and (full_cur.get("epoch"), full_cur.get("revision")) not in self._live_pinned_keys():
            try:
                pin_res = _unpack_receipt_dict(self._scene.pin_cursor(full_cur, label="_ephemeral_guard"))
                if pin_res.get("status") == "ok" or pin_res.get("pinned"):
                    temp_pinned_full = dict(full_cur)
            except Exception:
                pass
        try:
            temp_cur = _cursor_to_dict(_unpack_receipt_dict(self._scene.writer.update_robot(r_state)).get("cursor")) or cursor
            pushed = True
        except Exception:
            pass
        try:
            yield temp_cur
        finally:
            if pushed:
                from evidencescene import RobotState  # type: ignore[import-not-found]

                with suppress(Exception):
                    self._scene.writer.update_robot(RobotState(robot_id=eff_rid, link_capsules_world=prev_caps, timestamp_ns=sync_ts, clock_id=sync_clk))
            if temp_pinned_full is not None:
                with suppress(Exception):
                    self._scene.unpin_cursor(temp_pinned_full)

    def reset(
        self,
        *,
        reason: str = "explicit_reset",
        epoch_transform_4x4: Sequence[Sequence[float]] | np.ndarray | None = None,
        preserve_fixtures: bool | None = None,
    ) -> dict[str, Any]:
        if not self._available:
            return {"status": "unavailable", "reason": "evidencescene_unavailable"}
        et_payload = (
            np.asarray(epoch_transform_4x4, dtype=np.float64).reshape(4, 4).tolist()
            if epoch_transform_4x4 is not None
            else None
        )
        out = _unpack_receipt_dict(
            self._scene.reset(
                reason=str(reason),
                epoch_transform_4x4=et_payload,
                preserve_fixtures=preserve_fixtures,
            )
        )
        self._has_ingested = False
        self._cursor_by_turn.clear()
        self._ingest_cursor_by_turn.clear()
        self._latest_ingest_turn = None
        self._latest_cursor = _cursor_to_dict(out.get("cursor"))
        self._held_entity_by_effector.clear()
        self._held_effector_rot_by_robot.clear()
        self._latest_effector_rot_3x3.clear()
        self._held_has_local_obb.clear()
        self._auto_pinned_cursors.clear()
        self._caller_pinned_cursors.clear()
        self._grasp_pin_by_entity.clear()
        self._last_ingested_robot_state_by_robot.clear()
        self._last_known_link_capsules_by_robot.clear()
        self._latest_ingest_cursor = None
        self._ephemeral_since_ingest = False
        return out

    def _is_cursor_evicted_error(self, exc: Exception) -> bool:
        cls_name = type(exc).__name__.lower()
        msg = str(exc).lower()
        return (
            "revisionconflict" in cls_name
            or "evicted" in msg
            or ("unavailable" in msg and ("cursor" in msg or "revision" in msg))
        )

    def _evicted_cursor_verdict(
        self,
        exc: Exception,
        *,
        before_cursor: Mapping[str, Any] | None = None,
        after_cursor: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        cur = after_cursor or self.latest_cursor
        return {
            "status": "unknown",
            "decision": "unknown",
            "state": "unknown",
            "reason": "before_cursor_evicted",
            "detail": str(exc),
            "missing_evidence": ["before_cursor_rgbd"],
            "before_cursor": None if before_cursor is None else dict(before_cursor),
            "cursor": cur,
            "scene_cursor": cur,
            "after_cursor": cur,
            "source": self.source_tag,
        }

    def _live_pinned_keys(self) -> set[tuple[Any, Any]]:
        keys: set[tuple[Any, Any]] = set()
        try:
            for item in _pinned_cursor_items(self._scene.pinned_cursors()):
                c = _cursor_to_dict(item.get("cursor") if isinstance(item, Mapping) else item)
                if c is not None:
                    keys.add((c.get("epoch"), c.get("revision")))
        except Exception:
            pass
        return keys

    def _auto_pin_cursor_bounded(self, cursor: Mapping[str, Any] | None, *, label: str) -> None:
        """Best-effort bounded auto-pinning of key episode/receptacle/grasp baseline cursors (sira-3bo/sira-lle)."""
        if not self._auto_pin_baselines or not self._available or cursor is None:
            return
        cur = _cursor_to_dict(cursor)
        if cur is None:
            return
        key = (cur.get("epoch"), cur.get("revision"))
        live_keys = self._live_pinned_keys()
        if key in live_keys or any((c.get("epoch"), c.get("revision")) == key for c in self._auto_pinned_cursors):
            return
        # Prune stale auto-pin entries no longer pinned on server
        if live_keys:
            self._auto_pinned_cursors = [
                c for c in self._auto_pinned_cursors if (c.get("epoch"), c.get("revision")) in live_keys
            ]
        # Reserve at least 1 slot for explicit caller pins so auto-pinning never hits max_pinned_cursors
        reserve_limit = max(1, self._max_pinned_cursors - 1)
        while len(live_keys) >= reserve_limit and self._auto_pinned_cursors:
            old = self._auto_pinned_cursors.pop(0)
            old_key = (old.get("epoch"), old.get("revision"))
            try:
                self._scene.unpin_cursor(old)
            except Exception:
                pass
            live_keys.discard(old_key)
        if len(live_keys) >= reserve_limit:
            return
        try:
            self._scene.pin_cursor(cur, label=label)
            self._auto_pinned_cursors.append(cur)
        except Exception:
            pass

    def pin_cursor(
        self,
        *,
        cursor: Mapping[str, Any] | None = None,
        turn: int | None = None,
        label: str | None = None,
    ) -> dict[str, Any]:
        """Pin a milestone cursor in EvidenceScene so it survives ring-buffer eviction."""
        if not self._available or not self._has_ingested:
            return {"status": "unavailable", "pinned": False, "reason": "evidencescene_not_ingested"}
        cur = self._resolve_cursor(cursor=cursor, turn=turn)
        if cur is None:
            return {"status": "unavailable", "pinned": False, "reason": "missing_scene_cursor"}
        key = (cur.get("epoch"), cur.get("revision"))
        live_keys = self._live_pinned_keys()
        if live_keys:
            self._auto_pinned_cursors = [
                c for c in self._auto_pinned_cursors if (c.get("epoch"), c.get("revision")) in live_keys
            ]
            self._caller_pinned_cursors = [
                (c, lbl) for c, lbl in self._caller_pinned_cursors if (c.get("epoch"), c.get("revision")) in live_keys
            ]
        if key in live_keys:
            self._auto_pinned_cursors = [
                c for c in self._auto_pinned_cursors if (c.get("epoch"), c.get("revision")) != key
            ]
            if not any((c.get("epoch"), c.get("revision")) == key for c, _ in self._caller_pinned_cursors):
                self._caller_pinned_cursors.append((cur, str(label or "")))
            out = _unpack_receipt_dict(self._scene.pin_cursor(cur, label=label))
            out.setdefault("pinned", out.get("status") == "ok")
            out.setdefault("status", "ok" if out.get("pinned", True) else "unknown")
            out["already_pinned"] = True
            out.setdefault("cursor", cur)
            out.setdefault("source", self.source_tag)
            return out
        while len(live_keys) >= self._max_pinned_cursors and self._auto_pinned_cursors:
            old = self._auto_pinned_cursors.pop(0)
            old_key = (old.get("epoch"), old.get("revision"))
            try:
                self._scene.unpin_cursor(old)
            except Exception:
                pass
            live_keys.discard(old_key)
        while len(live_keys) >= self._max_pinned_cursors and self._caller_pinned_cursors:
            evict_idx = next(
                (i for i, (_, lbl) in enumerate(self._caller_pinned_cursors) if "baseline" not in lbl.lower()),
                0,
            )
            old_c, _ = self._caller_pinned_cursors.pop(evict_idx)
            old_key = (old_c.get("epoch"), old_c.get("revision"))
            try:
                self._scene.unpin_cursor(old_c)
            except Exception:
                pass
            live_keys.discard(old_key)
        try:
            out = _unpack_receipt_dict(self._scene.pin_cursor(cur, label=label))
        except Exception as exc:  # noqa: BLE001 -- a capacity refusal must not abort a scored episode
            # A pin the server refuses is a receipt the policy can read, not an infrastructure abort: the caller
            # learns the cursor was not pinned and why, instead of the whole episode dying mid-run.
            return {"status": "unknown", "pinned": False, "reason": f"pin_rejected:{type(exc).__name__}:{str(exc)[:120]}",
                    "cursor": cur, "source": self.source_tag}
        if out.get("status") == "ok" or out.get("pinned"):
            self._caller_pinned_cursors.append((cur, str(label or "")))
        out.setdefault("pinned", out.get("status") == "ok")
        out.setdefault("status", "ok" if out.get("pinned") else "unknown")
        out.setdefault("cursor", cur)
        out.setdefault("source", self.source_tag)
        return out


    def unpin_cursor(
        self,
        *,
        cursor: Mapping[str, Any] | None = None,
        turn: int | None = None,
    ) -> dict[str, Any]:
        if not self._available:
            return {"status": "unavailable", "unpinned": False, "reason": "evidencescene_unavailable"}
        cur = self._resolve_cursor(cursor=cursor, turn=turn)
        if cur is None:
            return {"status": "unavailable", "unpinned": False, "reason": "missing_scene_cursor"}
        key = (cur.get("epoch"), cur.get("revision"))
        self._auto_pinned_cursors = [c for c in self._auto_pinned_cursors if (c.get("epoch"), c.get("revision")) != key]
        self._caller_pinned_cursors = [
            (c, lbl) for c, lbl in self._caller_pinned_cursors if (c.get("epoch"), c.get("revision")) != key
        ]
        out = _unpack_receipt_dict(self._scene.unpin_cursor(cur))
        out.setdefault("unpinned", out.get("status") == "ok")
        out.setdefault("status", "ok" if out.get("unpinned") else "unknown")
        out.setdefault("cursor", cur)
        out.setdefault("source", self.source_tag)
        return out


    def pinned_cursors(self) -> list[dict[str, Any]]:
        """The pinned cursors as a plain list, across the bare-list and typed-receipt shapes of the producer."""
        if not self._available:
            return []
        try:
            items = _pinned_cursor_items(self._scene.pinned_cursors())
        except Exception:  # noqa: BLE001 -- an unreadable pin state is an empty list, never an episode abort
            return []
        return [c for c in (_to_json_value(item) for item in items) if isinstance(c, dict)]

    def ingest_bundle(
        self,
        frames: Sequence[CalibratedRGBDFrame | Any],
        *,
        turn: int | None = None,
        observation_ns: int | None = None,
        clock_id: str | None = None,
        evidence_source: str = "sensor",
        stride: int = 3,
        roi_bounds_m: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None,
        plane_hint: Any | None = None,
        entity_hints: Sequence[Any] = (),
        mask_hints: Sequence[Any] = (),
        concept_prompts: Sequence[str] = (),
        enable_entity_graph: bool = True,
        enable_clearance_field: bool = True,
        entity_graph_voxel_size_m: float = 0.008,
        entity_graph_min_points: int = 16,
        entity_graph_max_entities: int = 32,
        entity_graph_mode: str = "auto",
        observation_tag: str | None = None,
        station_xyyaw: tuple[float, float, float] | None = None,
        base_motion_epoch: int | None = None,
        epoch_transform_4x4: Sequence[Sequence[float]] | np.ndarray | None = None,
        preserve_fixtures: bool | None = None,
        run_tracking: bool = True,
        effector_poses_world: Mapping[str, Sequence[float] | np.ndarray] | None = None,
        jaw_widths_by_arm: Mapping[str, float] | None = None,
        pad_contact_loads_by_arm: Mapping[str, Sequence[float]] | None = None,
        robot_id: str | None = None,
        detect_intruders: bool = True,
        tracking_entity_ids: Sequence[str] | None = None,
        robot_depth_references_by_effector: Mapping[str, Sequence[Any]] | None = None,
        robot_link_capsules_world: Sequence[Mapping[str, Any]] | None = None,
        camera_fusion_policy: str = "auto",
        unmerge_crowded_clusters: str | bool = "auto",
        far_plane_is_free_space: bool | None = None,
        receptacle_residual_min_height_m: float | None = None,
        anti_split_3d: str = "annotate",
        transaction_id: str | None = None,
    ) -> dict[str, Any]:
        """Atomically ingest calibrated RGB-D frames (Write plane) with optional 4D tracking."""
        if not self._available:
            return {"status": "unavailable", "reason": "evidencescene_unavailable", "source": self.source_tag}
        if not frames:
            return {"status": "unavailable", "reason": "empty_frame_bundle", "source": self.source_tag}

        if base_motion_epoch is not None and int(base_motion_epoch) != self._last_base_epoch:
            self.reset(
                reason="mobile_base_epoch_changed",
                epoch_transform_4x4=epoch_transform_4x4,
                preserve_fixtures=True if preserve_fixtures is None else bool(preserve_fixtures),
            )
            self._last_base_epoch = int(base_motion_epoch)

        clk = str(clock_id or self.clock_id)
        obs_ns = self._next_obs_ns(observation_ns)
        es_frames, multiview_stereo_meta = self._prepare_es_frames_for_ingest(
            frames, clock_id=clock_id, observation_ns=observation_ns
        )
        eff_rid = str(robot_id or self._robot_id).strip() or "default"
        if robot_id:
            self._robot_id = eff_rid
        if robot_depth_references_by_effector:
            by_camera = {f.camera_id: i for i, f in enumerate(es_frames)}
            for effector, references in robot_depth_references_by_effector.items():
                for reference in references:
                    index = by_camera.get(reference.camera_id)
                    if index is None:
                        continue
                    frame = es_frames[index]
                    attach = getattr(type(frame), "with_robot_depth_reference", None)
                    if attach is not None and "effector_id" in (_supported_kwarg_names(attach) or ()):
                        # A legacy global-only mask would incorrectly suppress the opposite arm.
                        es_frames[index] = attach(frame, reference, robot_id=eff_rid, effector_id=effector)
        merged_mask_hints: list[Any] = list(mask_hints)
        clean_prompts = [str(p).strip() for p in concept_prompts if str(p).strip()]
        if clean_prompts and self.concept_segmenter_available and self._concept_segmenter is not None:
            seg_by_cam: dict[str, Any] = {}
            multi_view = len(es_frames) >= 2
            for ef in es_frames:
                rgb_img = getattr(ef, "rgb_u8", None)
                if rgb_img is None:
                    continue
                try:
                    try:
                        kw = {"suppress_splits": True, **({"low_threshold": 0.14} if multi_view else {})}
                        seg_res = self._concept_segmenter.segment_concepts(rgb_img, clean_prompts, **kw)
                    except TypeError:
                        seg_res = self._concept_segmenter.segment_concepts(rgb_img, clean_prompts)
                except Exception as exc:
                    self._concept_segmenter_ready, self._concept_segmenter_error = False, f"{type(exc).__name__}: {exc}"
                    break
                seg_by_cam[str(getattr(ef, "camera_id", "main"))] = seg_res
            if seg_by_cam:
                try:
                    from evidencescene.perception import fuse_multiview_concept_mask_hints as _fuse_mv  # type: ignore[import-not-found]
                except Exception:
                    _fuse_mv = None
                if multi_view and callable(_fuse_mv) and all(hasattr(sr, "to_mask_hints") for sr in seg_by_cam.values()):
                    params = _supported_kwarg_names(_fuse_mv)
                    crop_args = {"segment_text": getattr(self._concept_segmenter, "segment_text", None)} if params and "segment_text" in params else {}
                    merged_mask_hints.extend(_fuse_mv(es_frames, seg_by_cam, **crop_args))
                else:
                    for cid_k, sr in seg_by_cam.items():
                        if hasattr(sr, "to_mask_hints"):
                            merged_mask_hints.extend(sr.to_mask_hints(camera_id=cid_k))
        from evidencescene import IngestConfig  # type: ignore[import-not-found]

        r_state = self._build_es_robot_state(
            robot_id=eff_rid,
            robot_link_capsules_world=robot_link_capsules_world,
            effector_poses_world=effector_poses_world,
            jaw_widths_by_arm=jaw_widths_by_arm,
            pad_contact_loads_by_arm=pad_contact_loads_by_arm,
            station_xyyaw=station_xyyaw,
            observation_ns=obs_ns,
            clock_id=clk,
            capture_time_observed=observation_ns is not None and bool(clock_id),
        )
        ing_cfg = IngestConfig(
            clock_id=clk,
            observation_ns=obs_ns,
            evidence_source=str(evidence_source),
            observation_tag=observation_tag,
            stride=max(1, int(stride)),
            enable_entity_graph=bool(enable_entity_graph),
            enable_clearance_field=bool(enable_clearance_field),
            enable_tracking=bool(run_tracking),
            detect_intruders=bool(detect_intruders),
            tracking_entity_ids=None if tracking_entity_ids is None else tuple(str(e) for e in tracking_entity_ids),
            entity_graph_mode=str(entity_graph_mode),
            far_plane_is_free_space=None if far_plane_is_free_space is None else bool(far_plane_is_free_space),
        )
        ingest_out = _unpack_receipt_dict(
            self._scene.writer.ingest_frames(
                es_frames,
                config=ing_cfg,
                robot_state=r_state,
                plane_hint=plane_hint,
                roi_bounds_m=roi_bounds_m,
                entity_hints=tuple(entity_hints),
                mask_hints=tuple(merged_mask_hints),
                transaction_id=transaction_id,
            )
        )
        ingest_cursor = _cursor_to_dict(ingest_out.get("cursor"))
        self._has_ingested = True
        self._latest_cursor = ingest_cursor
        self._latest_ingest_cursor = ingest_cursor
        self._ephemeral_since_ingest = False
        self._last_ingested_robot_state_by_robot[eff_rid] = r_state
        if r_state is not None and getattr(r_state, "link_capsules_world", None) is not None:
            self._last_known_link_capsules_by_robot[eff_rid] = tuple(r_state.link_capsules_world)

        vol_graph = ingest_out.get("volumetric_graph") or {}
        entity_count = int(vol_graph.get("entity_count", len(ingest_out.get("entity_states_3d") or {})))
        final_cursor = dict(ingest_cursor) if ingest_cursor is not None else None
        tracking_events: list[dict[str, Any]] = []
        settling_entities: list[str] = []
        intruder_detected = False
        intruder_count = 0

        tr_receipt = ingest_out.get("tracking") or ingest_out.get("tracking_receipt")
        if tr_receipt is not None:
            tr_cur = _cursor_to_dict(_field(tr_receipt, "cursor"))
            if tr_cur is not None:
                final_cursor = tr_cur
                self._latest_cursor = tr_cur
            for ev in _field(tr_receipt, "events") or ():
                disp = _field(ev, "displacement_m")
                spd = _field(ev, "speed_mps")
                loc = _field(ev, "location_xyz_m")
                tracking_events.append(
                    {
                        "entity_id": str(_field(ev, "entity_id", "")),
                        "kind": str(_field(ev, "kind", "")),
                        "displacement_m": None if disp is None else round(float(disp), 4),
                        "speed_mps": None if spd is None else round(float(spd), 4),
                        "location_xyz_m": None if loc is None else [round(float(x), 4) for x in loc],
                        "reason": str(_field(ev, "reason", "")),
                    }
                )
            for eid, tr in (_field(tr_receipt, "tracks") or {}).items():
                if bool(_field(tr, "is_settling", False)):
                    settling_entities.append(str(eid))
            iv = _field(tr_receipt, "intruder_verdict")
            if iv is not None:
                det = _field(iv, "detected", None)
                if det is None:
                    det = _field(iv, "intruder_detected", False)
                intruder_detected = bool(det)
                intruder_count = len(_field(iv, "intruders") or ())

        if turn is not None:
            if ingest_cursor is not None:
                self._ingest_cursor_by_turn[int(turn)] = dict(ingest_cursor)
            if final_cursor is not None:
                self._cursor_by_turn[int(turn)] = dict(final_cursor)
                self._latest_ingest_turn = int(turn)
        if ingest_cursor is not None:
            ep_idx = int(ingest_cursor.get("epoch", 0))
            if ep_idx not in self._auto_pinned_epochs:
                self._auto_pinned_epochs.add(ep_idx)
                self._auto_pin_cursor_bounded(ingest_cursor, label=f"epoch_{ep_idx}_baseline")

        # Echo the translation from the same normalized robot state sent with these frames.
        ref_poses = dict(ingest_out.get("reference_poses_xyz_m") or {})
        if not ref_poses and r_state is not None:
            ref_poses = {aid: [float(pose[i][3]) for i in range(3)] for aid, eff in r_state.effectors.items()
                         if (pose := eff.pose_se3) is not None}
        self._reference_pose_cursors = (ingest_cursor, final_cursor)
        self._last_reference_poses_xyz_m = ref_poses

        return {
            "status": "ok",
            "cursor": final_cursor,
            "scene_cursor": final_cursor,
            "ingest_cursor": ingest_cursor,
            "support_plane_z_m": ingest_out.get("support_plane_z_m"),
            "reference_poses_xyz_m": ref_poses,
            "entity_count": entity_count,
            "evicted_auto_entity_count": int(
                ingest_out.get("evicted_auto_entity_count", vol_graph.get("evicted_auto_entity_count", 0)) or 0
            ),
            "monocular_2d_table_contacts": list(vol_graph.get("monocular_2d_table_contacts") or ()),
            "tracking_events": tracking_events,
            "settling_entities": settling_entities,
            "intruder_detected": intruder_detected,
            "intruder_count": intruder_count,
            "ingest_timing_ms": dict(ingest_out.get("ingest_timing_ms") or {}),
            **({"multiview_stereo": multiview_stereo_meta} if multiview_stereo_meta else {}),
            "source": self.source_tag,
        }

    def track_step_fast(
        self,
        frames: Sequence[CalibratedRGBDFrame | Any],
        *,
        clock_id: str | None = None,
        observation_ns: int | None = None,
        entity_ids: Sequence[str] | None = None,
        effector_poses_world: Mapping[str, Sequence[float] | np.ndarray] | None = None,
        robot_link_capsules_world: Sequence[Mapping[str, Any]] | None = None,
        roi_radius_m: float = 0.18,
        stride: int = 4,
        retain_frames: bool = False,
        detect_intruders: bool = False,
        expected_cursor: Mapping[str, Any] | None = None,
        cursor: Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> dict[str, Any]:
        """Sub-step `<2ms` streaming 4D tracking update (skips surfel/clearance rebuild, preserves full snapshot)."""
        if not self._available or not self._has_ingested:
            return {"status": "unavailable", "reason": "evidencescene_not_ingested", "source": self.source_tag}
        if not frames:
            return {"status": "unavailable", "reason": "empty_frame_bundle", "source": self.source_tag}
        clk = str(clock_id or self.clock_id)
        obs_ns = self._next_obs_ns(observation_ns)
        es_frames, multiview_stereo_meta = self._prepare_es_frames_for_ingest(
            frames, clock_id=clock_id, observation_ns=observation_ns
        )
        from evidencescene import TrackConfig  # type: ignore[import-not-found]

        r_state = self._build_es_robot_state(
            robot_id=self._robot_id,
            robot_link_capsules_world=robot_link_capsules_world,
            effector_poses_world=effector_poses_world,
            observation_ns=obs_ns,
            clock_id=clk,
            capture_time_observed=observation_ns is not None and bool(clock_id),
        )
        if r_state is not None:
            self._last_ingested_robot_state_by_robot[self._robot_id] = r_state
            if getattr(r_state, "link_capsules_world", None) is not None:
                self._last_known_link_capsules_by_robot[self._robot_id] = tuple(r_state.link_capsules_world)
        tr_cfg = TrackConfig(
            clock_id=clk,
            observation_ns=obs_ns,
            entity_ids=None if entity_ids is None else tuple(str(e) for e in entity_ids),
            detect_intruders=bool(detect_intruders),
            fast=True,
            roi_radius_m=float(roi_radius_m),
            stride=max(1, int(stride)),
            retain_frames=bool(retain_frames),
        )
        try:
            res = _unpack_receipt_dict(
                self._scene.writer.track_step(
                    es_frames,
                    config=tr_cfg,
                    robot_state=r_state,
                    at_cursor=cursor,
                    expected_cursor=expected_cursor,
                    transaction_id=transaction_id,
                )
            )
        except ValueError as exc:
            if "at least one state mutation" in str(exc):
                return {
                    "status": "ok",
                    "events": [],
                    "tracked_entities": {},
                    "latency_ms": 0.0,
                    "reason": "no_tracked_entities",
                    "cursor": self.latest_cursor,
                    "scene_cursor": self.latest_cursor,
                    "source": self.source_tag,
                }
            raise
        if isinstance(res, dict):
            ent_tr = res.get("entity_tracks") if isinstance(res.get("entity_tracks"), Mapping) else {}
            res.setdefault("tracked_entities", ent_tr)
            res.setdefault("tracks", ent_tr)
            is_ephemeral = (res.get("pinnable") is False) or (str(res.get("cursor_kind") or "") == "ephemeral_substep")
            if is_ephemeral:
                self._ephemeral_since_ingest = True
                # ES v4.4 (es-dqy): NEVER overwrite latest full observation cursor with an ephemeral substep cursor!
                eph_cur = _cursor_to_dict(res.get("cursor") or res.get("scene_cursor"))
                if eph_cur is not None:
                    res.setdefault("cursor", eph_cur)
                    res.setdefault("scene_cursor", eph_cur)
                if self.latest_cursor is not None:
                    res.setdefault("full_observation_cursor", self.latest_cursor)
            else:
                cur = self._record_cursor(res) or self.latest_cursor
                if cur is not None:
                    res.setdefault("cursor", cur)
                    res.setdefault("scene_cursor", cur)
            res.setdefault("status", "ok")
            res.setdefault("source", self.source_tag)
            return res
        return {"status": "ok", "result": res, "cursor": self.latest_cursor, "source": self.source_tag}

    def committed_snapshot(self, cursor: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return _unpack_receipt_dict(self._scene.queries.snapshot(at_cursor=cursor))

    def snapshot(self, *, max_entities: int = 16, cursor: Mapping[str, Any] | None = None, robot_id: str | None = None) -> dict[str, Any]:
        if not self._available:
            return {"available": False, "version": self._version}
        snap = self.committed_snapshot(cursor)
        snap_cur = _cursor_to_dict(snap.get("cursor")) or self.latest_cursor
        eff_rid = str(robot_id or self._robot_id).strip() or "default"
        held_map = {str(st["effector_id"]): str(eid_k) for eid_k, st in (snap.get("entity_lifecycles") or {}).items() if self._lifecycle_held_by(st, eff_rid, str(st.get("effector_id") or ""))}
        for eff_id, eff_st in (((snap.get("robot_states") or {}).get(eff_rid) or {}).get("effectors") or {}).items():
            if isinstance(eff_st, Mapping) and eff_st.get("held_entity_id") and str(eff_id) not in held_map:
                held_map[str(eff_id)] = str(eff_st["held_entity_id"])
        return {
            "available": True, "version": self._version,
            "transport": "remote_service" if self._is_remote else "in_process_service",
            "scene_id": self.scene_id, "frame_id": self.frame_id,
            "cursor": snap_cur, "has_ingested": self._has_ingested, "held_entities": held_map,
            "entities": self.get_entity_summary(max_entities=max_entities, cursor=snap_cur if cursor is not None else None) if self._has_ingested else [],
            "source": self.source_tag,
        }

    # ------------------------------------------------------------------
    # Query Plane: Pillar 1 Volumetric 3D Entity Graph & Structured Delta
    # ------------------------------------------------------------------
    def get_entity_states(
        self,
        *,
        entity_id: str | None = None,
        include_projected_bboxes: bool = True,
        cursor: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self._available or not self._has_ingested:
            return {"status": "unavailable", "cursor": None, "entity_states_3d": {}, "entity_state": None, "source": self.source_tag}
        out = _unpack_receipt_dict(
            self._scene.queries.entities(
                entity_id=entity_id,
                include_projected_bboxes=bool(include_projected_bboxes),
                at_cursor=cursor,
            )
        )
        states_3d = out.get("entity_states_3d") if isinstance(out.get("entity_states_3d"), Mapping) else {}
        out.pop("entities", None)
        out["entity_state"] = states_3d.get(str(entity_id)) if entity_id else None
        out.setdefault("source", self.source_tag)
        return out

    def get_entity_summary(
        self,
        *,
        max_entities: int = 16,
        include_projected_bboxes: bool = True,
        cursor: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if not self._available or not self._has_ingested:
            return []
        st = _unpack_receipt_dict(
            self._scene.queries.entities(
                include_projected_bboxes=bool(include_projected_bboxes),
                at_cursor=cursor,
            )
        )
        raw_map = st.get("entity_states_3d") or {}
        out: list[dict[str, Any]] = []
        for eid, d in list(raw_map.items())[: max(1, int(max_entities))]:
            obb = d.get("obb") or {}
            center = obb.get("center_xyz_m")
            ext = obb.get("extents_xyz_m")
            axis = obb.get("principal_axis_xyz")
            entry: dict[str, Any] = {
                "entity_id": str(eid),
                "center_xyz_m": [round(float(v), 4) for v in center] if center is not None else None,
                "extents_xyz_m": [round(float(v), 4) for v in ext] if ext is not None else None,
                "principal_axis_xyz": [round(float(v), 3) for v in axis] if axis is not None else None,
                "visibility": str(d.get("visibility", "unknown")),
                "supported_by": list(d.get("supported_by") or ()),
                "contained_in": list(d.get("contained_in") or ()),
                "is_residual": bool(d.get("is_residual", False)),
                "support_zone": str(d.get("support_zone") or "table"),
                "mean_lab": [round(float(v), 3) for v in d["mean_lab"][:3]] if d.get("mean_lab") is not None else None,
                "dominant_color": str(d.get("dominant_color") or "unknown"),
            }
            if include_projected_bboxes and d.get("projected_bboxes_by_cam") is not None:
                entry["projected_bboxes_by_cam"] = _to_json_value(d.get("projected_bboxes_by_cam"))
            if d.get("base_contact_xy_m") is not None:
                entry["base_contact_xy_m"] = [round(float(v), 4) for v in d["base_contact_xy_m"][:2]]
            if d.get("standing_axis_xyz") is not None:
                entry["standing_axis_xyz"] = [round(float(v), 4) for v in d["standing_axis_xyz"][:3]]
            if "parallax_corrected" in d:
                entry["parallax_corrected"] = bool(d.get("parallax_corrected"))
            # A compact row that publishes the geometry must also publish whether that geometry is measured material
            # or conservative inferred space, plus the observed height it can be compared against (es-fph /
            # sira-s3vh). A legacy producer that publishes neither stays unspecified: nothing is invented here.
            for prov_key in ("obb_extent_provenance", "obb_extent_underdetermined"):
                prov_val = d.get(prov_key)
                if isinstance(prov_val, str) and prov_val.strip():
                    entry[prov_key] = prov_val.strip()[:80]
            height = d.get("height")
            if isinstance(height, Mapping):
                h_out = {str(hk): round(float(hv), 5) for hk, hv in list(height.items())[:8]
                         if isinstance(hv, (int, float)) and not isinstance(hv, bool)}
                if h_out:
                    entry["height"] = h_out
            prov_sources = d.get("provenance_sources")
            if isinstance(prov_sources, (list, tuple)) and not isinstance(prov_sources, (str, bytes)):
                texts = [str(v)[:80] for v in prov_sources if isinstance(v, str) and v.strip()]
                kept_sources = texts[:8]
                for src_text in texts[8:]:
                    if src_text not in kept_sources and any(
                            tok in src_text.lower() for tok in ("support_hypothesis", "inferred", "underdetermined")):
                        kept_sources.append(src_text)
                if kept_sources:
                    entry["provenance_sources"] = kept_sources
            out.append(entry)
        return out

    def compute_scene_delta(
        self,
        *,
        before_cursor: Mapping[str, Any] | None = None,
        after_cursor: Mapping[str, Any] | None = None,
        before_turn: int | None = None,
        after_turn: int | None = None,
        entity_ids: Sequence[str] | None = None,
        translation_threshold_m: float = 0.012,
        rotation_threshold_deg: float = 8.0,
        lift_threshold_m: float = 0.015,
        observed_comotion: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        if not self._available or not self._has_ingested:
            return {"status": "unavailable", "reason": "evidencescene_not_ingested", "source": self.source_tag}
        b_cur = self._resolve_cursor(cursor=before_cursor, turn=before_turn)
        a_cur = self._resolve_cursor(cursor=after_cursor, turn=after_turn if after_turn is not None else self._latest_ingest_turn)
        if b_cur is None or a_cur is None:
            return {
                "status": "unavailable",
                "reason": "missing_scene_cursor",
                "available_turns": sorted(self._cursor_by_turn.keys()),
                "source": self.source_tag,
            }
        if observed_comotion is not None and (
            not isinstance(observed_comotion, Mapping) or set(observed_comotion) != {"entity_id", "effector_id"}
            or not all(isinstance(v, str) and v.strip() for v in observed_comotion.values())
        ):
            raise ValueError("observed_comotion requires exactly two nonempty selectors: entity_id and effector_id")
        diff = _unpack_receipt_dict(
            self._scene.queries.changes(
                b_cur,
                a_cur,
                entity_ids=None if entity_ids is None else [str(e) for e in entity_ids],
                translation_threshold_m=float(translation_threshold_m),
                rotation_threshold_deg=float(rotation_threshold_deg),
                lift_threshold_m=float(lift_threshold_m),
            )
        )
        deltas_out: dict[str, Any] = {}
        for eid, od in (diff.get("entity_deltas") or {}).items():
            t_xyz = od.get("translation_xyz_m")
            t_norm = od.get("translation_norm_m")
            rot_deg = od.get("rotation_angle_deg")
            hp50 = od.get("height_p50_delta_m")
            deltas_out[str(eid)] = {
                "delta_class": str(od.get("delta_class", "unknown")),
                "translation_xyz_m": None if t_xyz is None else [round(float(v), 4) for v in t_xyz],
                "translation_norm_m": None if t_norm is None else round(float(t_norm), 4),
                "rotation_angle_deg": None if rot_deg is None else round(float(rot_deg), 2),
                "height_p50_delta_m": None if hp50 is None else round(float(hp50), 4),
                "metrics": dict(od.get("metrics") or {}),
                "before_visibility": str(od.get("before_visibility", "unknown")),
                "after_visibility": str(od.get("after_visibility", "unknown")),
            }
        result = {
            "status": "ok",
            "decision": str(diff.get("decision", "ok")),
            "before_cursor": b_cur,
            "after_cursor": a_cur,
            "cursor": _cursor_to_dict(diff.get("cursor")) or a_cur,
            "changed_entity_ids": list(diff.get("changed_entity_ids") or ()),
            "unobserved_entity_ids": list(diff.get("unobserved_entity_ids") or ()),
            "entity_deltas": deltas_out,
            "latency_ms": round(float(diff.get("latency_ms", 0.0)), 2),
            "source": self.source_tag,
        }

        if observed_comotion is not None:
            entity = observed_comotion["entity_id"]
            effector = observed_comotion["effector_id"]
            receipt = self.verify_grasp_retention(
                entity, reference_id=effector, cursor=a_cur, compare_against_cursor=b_cur,
                require_observed_comotion=True,
            )
            result["observed_comotion"] = {**receipt, "entity_id": entity, "effector_id": effector}
        return result

    # ------------------------------------------------------------------
    # Pillar 2: Held-entity lifecycle & tri-state swept clearance
    # ------------------------------------------------------------------
    def _find_nearest_entity_id(self, xyz_m: Sequence[float], *, max_radius_m: float = 0.09) -> str | None:
        if not self._available or not self._has_ingested:
            return None
        tc = np.asarray(xyz_m, dtype=np.float64).reshape(3)
        st = _unpack_receipt_dict(self._scene.queries.entities())
        best_eid: str | None = None
        best_dist = float(max_radius_m)
        for eid, d in (st.get("entity_states_3d") or {}).items():
            obb = d.get("obb") or {}
            c = obb.get("center_xyz_m")
            if c is None:
                continue
            dist = float(np.linalg.norm(np.asarray(c, dtype=np.float64) - tc))
            if dist <= best_dist:
                best_dist = dist
                best_eid = str(eid)
        return best_eid

    def mark_effector_held(
        self, effector_id: str, *, entity_id: str | None = None, near_xyz_m: Sequence[float] | None = None,
        effector_pose_se3: np.ndarray | Sequence[Any] | None = None, max_radius_m: float = 0.11,
        robot_id: str | None = None, transaction_id: str | None = None,
    ) -> str | None:
        """Bind a measured entity (by explicit ID or nearest OBB within `max_radius_m`) as held."""
        if not self._available or not self._has_ingested: return None
        from evidencescene import HoldEntity  # type: ignore[import-not-found]
        eff_rid, eff_key = str(robot_id or self._robot_id).strip() or "default", (str(robot_id or self._robot_id).strip() or "default", str(effector_id))
        eid = str(entity_id).strip() if entity_id else (self._find_nearest_entity_id(near_xyz_m, max_radius_m=max_radius_m) if near_xyz_m is not None else None)
        if not eid: return None
        eff_se3_arr = None if effector_pose_se3 is None else _coerce_waypoint_se3(effector_pose_se3)
        res = _unpack_receipt_dict(self._scene.writer.update_entity(eid, HoldEntity(robot_id=eff_rid, effector_id=str(effector_id), effector_pose_se3=None if eff_se3_arr is None else eff_se3_arr.tolist()), transaction_id=transaction_id))
        self._record_cursor(res)
        for old_k in [k for k, v in self._held_entity_by_effector.items() if v == eid and k != eff_key]:
            self._held_entity_by_effector.pop(old_k, None); self._held_effector_rot_by_robot.pop(old_k, None)
        self._held_entity_by_effector[eff_key] = eid
        if eff_se3_arr is not None: self._held_effector_rot_by_robot[eff_key] = eff_se3_arr[:3, :3].copy()
        elif eff_key in self._latest_effector_rot_3x3: self._held_effector_rot_by_robot[eff_key] = self._latest_effector_rot_3x3[eff_key].copy()
        else: self._held_effector_rot_by_robot.pop(eff_key, None)
        grasp_cur = self.latest_cursor
        self._auto_pin_cursor_bounded(grasp_cur, label=f"grasp_{eid}")
        if grasp_cur is not None: self._grasp_pin_by_entity[eid] = dict(grasp_cur)
        if "held_obb_tool_local" in ((res.get("lifecycle") or {}).get("metrics") or {}): self._held_has_local_obb.add(eid)
        else: self._held_has_local_obb.discard(eid)
        return eid

    def mark_effector_released(
        self, effector_id: str, *, entity_id: str | None = None, release_xyz_m: Sequence[float] | None = None,
        settling: bool = True, robot_id: str | None = None, transaction_id: str | None = None,
    ) -> str | None:
        if not self._available or not self._has_ingested: return None
        from evidencescene import ReleaseEntity  # type: ignore[import-not-found]
        eff_rid = str(robot_id or self._robot_id).strip() or "default"
        eff_key = (eff_rid, str(effector_id))
        ent_rec = _unpack_receipt_dict(self._scene.queries.entities())
        checked_cur = _cursor_to_dict(ent_rec.get("cursor"))
        if checked_cur is None or not str(checked_cur.get("scene_id") or "").strip(): return None
        live_owned = [str(k) for k, st in (ent_rec.get("entity_lifecycles") or {}).items() if self._lifecycle_held_by(st, eff_rid, str(effector_id))]
        req_eid, shadow_eid = (str(entity_id).strip() if entity_id else None), self._held_entity_by_effector.get(eff_key)
        if req_eid is not None: eid = req_eid if req_eid in live_owned else None
        elif shadow_eid is not None and shadow_eid in live_owned: eid = shadow_eid
        else: eid = live_owned[0] if len(live_owned) == 1 else None
        if not eid: return None
        rel_xyz = None if release_xyz_m is None else (float(release_xyz_m[0]), float(release_xyz_m[1]), float(release_xyz_m[2]))
        res = _unpack_receipt_dict(self._scene.writer.update_entity(eid, ReleaseEntity(robot_id=eff_rid, effector_id=str(effector_id), release_xyz_m=rel_xyz, settling=bool(settling)), expected_cursor=checked_cur, transaction_id=transaction_id))
        if str(res.get("status") or "").strip().lower() in ("conflict", "error", "refused", "rejected"): return None
        self._record_cursor(res)
        if self._held_entity_by_effector.get(eff_key) == eid:
            self._held_entity_by_effector.pop(eff_key, None); self._held_effector_rot_by_robot.pop(eff_key, None)
        self._held_has_local_obb.discard(eid)
        if (grasp_cur := self._grasp_pin_by_entity.pop(eid, None)) is not None:
            g_key = (grasp_cur.get("epoch"), grasp_cur.get("revision"))
            self._auto_pinned_cursors = [c for c in self._auto_pinned_cursors if (c.get("epoch"), c.get("revision")) != g_key]
            if not any((c.get("epoch"), c.get("revision")) == g_key for c, _ in self._caller_pinned_cursors):
                with suppress(Exception): self._scene.unpin_cursor(grasp_cur)
        return eid

    def replay_certified_candidate(self, contact_candidate: Mapping[str, Any], *, effector_id: str | None = None,
                                   cursor: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Exact certificate replay: clearance for the candidate's own certified corridor.

        EvidenceScene's unified check_clearance accepts a ContactCandidateBinding with no waypoints, which replays the
        candidate's pregrasp/grasp poses with the certified jaw and tool geometry. That is the only form in which a
        bound query can return `clear` with a non-empty certified exclusion, so it is the positive control for the
        exclusion path (es-dv6). A caller-supplied SE(3) segment stays a separate, unbound question.
        """
        if not self._available:
            return {"status": "unavailable", "decision": "unavailable", "reason": "evidencescene_unavailable", "source": self.source_tag}
        cid = str((contact_candidate or {}).get("candidate_id") or "").strip()
        cur = _cursor_to_dict((contact_candidate or {}).get("cursor")) or _cursor_to_dict(cursor)
        if not cid or cur is None:
            return {"status": "unknown", "decision": "unknown", "reason": "certificate_replay_requires_candidate_id_and_cursor",
                    "source": self.source_tag}
        try:
            from evidencescene.protocol.queries import ContactCandidateBinding  # type: ignore[import-not-found]
            from evidencescene.spatial_state import SceneCursor  # type: ignore[import-not-found]

            binding = ContactCandidateBinding(
                candidate_id=cid,
                cursor=SceneCursor(scene_id=str(cur.get("scene_id") or self.scene_id), epoch=int(cur.get("epoch") or 0),
                                   revision=int(cur.get("revision") or 0)),
                entity_id=str((contact_candidate or {}).get("entity_id")) if (contact_candidate or {}).get("entity_id") else None,
            )
            rec = self._scene.queries.check_clearance(binding, robot_id=str(self._robot_id or "default"),
                                                     effector_id=str(effector_id or "default"), at_cursor=binding.cursor)
        except Exception as exc:  # noqa: BLE001 -- an unusable replay is a receipt, never an episode abort
            return {"status": "unknown", "decision": "unknown", "reason": f"certificate_replay_unusable:{type(exc).__name__}:{str(exc)[:160]}",
                    "source": self.source_tag}
        out = _unpack_receipt_dict(rec)
        if not isinstance(out, dict):
            return {"status": "unknown", "decision": "unknown", "reason": "certificate_replay_receipt_unreadable", "source": self.source_tag}
        out.setdefault("decision", out.get("status"))
        out.setdefault("cursor", cur)
        out["source"] = self.source_tag
        return out

    def check_swept_clearance(
        self, waypoints: Sequence[np.ndarray | Sequence[Any]], *, capsules: Sequence[Any] | None = None,
        tool_offset_m: Sequence[float] | None = None, finger_cavity_depth_m: float = 0.06, tool_radius_m: float = 0.026,
        tool_length_m: float = 0.085, is_dexterous: bool = False, effector_id: str | None = None, held_entity_id: str | None = None,
        held_obb: Any = None, exclude_entity_ids: Sequence[str] = (), exclude_initial_tool_volume: bool = False,
        exclude_support_plane_m: float | None = None, support_plane_z_m: float | None = None,
        robot_link_capsules_world: Sequence[Mapping[str, Any]] | None = None, use_merged_region_memory: bool = True,
        exclude_goal_radius_m: float = 0.0, exclude_target_xyz_m: Sequence[float] | None = None,
        spatial_held_fallback_radius_m: float = 0.09, unknown_policy: str = "conservative", step_m: float = 0.015,
        safety_margin_m: float = 0.008, default_rotation_3x3: np.ndarray | Sequence[Sequence[float]] | None = None,
        robot_id: str | None = None, cursor: Mapping[str, Any] | None = None,
        contact_candidate: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Pillar 2 tri-state 3D swept clearance check (`blocked > unknown > clear`, scoped to `(robot_id, effector_id, cursor)`)."""
        binding_obj = None
        if contact_candidate is not None:
            try:
                from evidencescene.client.scene_client import ContactCandidateBinding  # type: ignore[import-not-found]
                from evidencescene.spatial_state import SceneCursor  # type: ignore[import-not-found]
                cid = str((contact_candidate or {}).get("candidate_id") or "").strip()
                cur_in = (contact_candidate or {}).get("cursor")
                if not cid:
                    return {"decision": "unknown", "reason": "contact_candidate_binding_incomplete", "unknown_cause": "binding_incomplete", "measured_collision_detected": False, "blocking_entity_id": None, "collision_phase": None, "distance_to_goal_m": None, "candidate_id": None, "excluded_contact_region": None, "source": self.source_tag}
                if not isinstance(cur_in, Mapping) or not cur_in:
                    return {"decision": "unknown", "reason": "contact_candidate_cursor_invalid", "unknown_cause": "cursor_invalid", "measured_collision_detected": False, "blocking_entity_id": None, "collision_phase": None, "distance_to_goal_m": None, "candidate_id": None, "excluded_contact_region": None, "source": self.source_tag}
                binding_obj = ContactCandidateBinding(candidate_id=cid, cursor=SceneCursor.from_any(dict(cur_in)), entity_id=(str(contact_candidate["entity_id"]) if contact_candidate.get("entity_id") else None))
            except Exception as exc:  # noqa: BLE001 - any binding failure must stay unknown
                return {"decision": "unknown", "reason": f"contact_candidate_binding_failed:{type(exc).__name__}",
                        "unknown_cause": "binding_failed", "measured_collision_detected": False, "blocking_entity_id": None,
                        "collision_phase": None, "distance_to_goal_m": None, "candidate_id": None,
                        "excluded_contact_region": None, "source": self.source_tag}
        if not self._available or not self._has_ingested or not waypoints:
            return {"decision": "unavailable", "reason": "evidencescene_not_ingested_or_empty_waypoints", "source": self.source_tag}
        eff_rid = str(robot_id or self._robot_id).strip() or "default"
        requested = str(held_entity_id) if held_entity_id else None
        eff_cursor = getattr(self, "_latest_ingest_cursor", None) if (cursor is None and getattr(self, "_ephemeral_since_ingest", False)) else cursor
        snapshot = _unpack_receipt_dict(self._scene.queries.entities(at_cursor=eff_cursor)) if (requested or cursor is not None or effector_id or self._held_entity_by_effector) else {}
        lifecycles = snapshot.get("entity_lifecycles") or {}
        held_ids = [eid for eid, state in lifecycles.items() if effector_id and self._lifecycle_held_by(state, eff_rid, effector_id)]
        confirmed, unresolved, resolved_held_obb = (held_ids[0] if len(held_ids) == 1 else None), None, held_obb
        eff_rot = default_rotation_3x3
        if eff_rot is None and effector_id is not None:
            if cursor is not None:
                snap_c = _unpack_receipt_dict(self._scene.queries.snapshot(at_cursor=eff_cursor))
                p_hist = (((snap_c.get("robot_states") or {}).get(eff_rid) or {}).get("effectors") or {}).get(str(effector_id), {}).get("pose_se3")
                if p_hist is None and confirmed: p_hist = (lifecycles[confirmed].get("metrics") or {}).get("effector_pose_se3")
                if p_hist is not None: eff_rot = np.asarray(p_hist, dtype=np.float64)[:3, :3]
            else:
                eff_key = (eff_rid, str(effector_id))
                if confirmed:
                    p_hc = (lifecycles[confirmed].get("metrics") or {}).get("effector_pose_se3")
                    eff_rot = self._held_effector_rot_by_robot.get(eff_key) if eff_key in self._held_effector_rot_by_robot else (np.asarray(p_hc, dtype=np.float64)[:3, :3] if p_hc is not None else None)
                if eff_rot is None: eff_rot = self._latest_effector_rot_3x3.get(eff_key)
        if capsules is not None and len(capsules) > 0 and eff_rot is None and any(np.asarray(w).shape == (3,) for w in waypoints):
            return {"decision": "unknown", "reason": "tool_orientation_unavailable", "unknown_cause": "tool_orientation_unavailable",
                    "measured_collision_detected": False, "blocking_entity_id": None, "collision_phase": None,
                    "distance_to_goal_m": None, "candidate_id": None, "excluded_contact_region": None, "source": self.source_tag}
        wps = [_coerce_waypoint_se3(wp, default_rotation_3x3=eff_rot) for wp in waypoints]
        if capsules is not None and len(capsules) > 0:
            cap_list = [_coerce_capsule_dict(c) for c in capsules]
        elif tool_offset_m is not None:
            off = np.asarray(tool_offset_m, dtype=np.float64).reshape(3)
            tlen = float(np.linalg.norm(off))
            if tlen > 1e-4:
                p_palm = [float(v) for v in ((off / tlen) * max(0.025, tlen - max(0.02, float(finger_cavity_depth_m))))]
                cap_list = [{"p0_local_m": [0.0, 0.0, 0.0], "p1_local_m": p_palm, "radius_m": 0.040 if is_dexterous else 0.036}, {"p0_local_m": p_palm, "p1_local_m": [float(v) for v in off], "radius_m": 0.032 if is_dexterous else 0.020}]
            else:
                cap_list = [{"p0_local_m": [0.0, 0.0, 0.0], "p1_local_m": [0.0, 0.0, 0.04], "radius_m": 0.035}]
        else:
            z_sign = 1.0 if float(wps[0][2, 2]) >= 0.99 else -1.0
            cap_list = [{"p0_local_m": [0.0, 0.0, 0.0], "p1_local_m": [0.0, 0.0, z_sign * max(0.02, float(tool_length_m))], "radius_m": max(0.008, float(tool_radius_m))}]
        if len(held_ids) > 1 or (confirmed and requested and requested != confirmed): unresolved = "held_entity_conflicts_with_owner"
        if resolved_held_obb is None and confirmed and lifecycles[confirmed].get("metrics", {}).get("held_obb_tool_local"): resolved_held_obb = "auto"
        elif resolved_held_obb is None and (confirmed or requested):
            od = ((snapshot.get("entity_states_3d") or {}).get(confirmed or requested) or {}).get("obb")
            if isinstance(od, Mapping):
                rot = wps[0][:3, :3].T
                resolved_held_obb = {**od, "center_xyz_m": (rot @ (np.asarray(od["center_xyz_m"]) - wps[0][:3, 3])).tolist(), "rotation_3x3": (rot @ np.asarray(od["rotation_3x3"])).tolist(), "principal_axis_xyz": (rot @ np.asarray(od["principal_axis_xyz"])).tolist()}
            else:
                unresolved = "held_entity_geometry_unavailable"
        from evidencescene import SweptPathQuery  # type: ignore[import-not-found]
        req_excl = tuple(dict.fromkeys(str(e).strip() for e in exclude_entity_ids if str(e).strip()))
        confirmed_set = set(held_ids)
        unconfirmed_excl = tuple(e for e in req_excl if e not in confirmed_set)
        q_extra = {"proposed_payload_entity_id": requested} if (requested and not confirmed and not unresolved and "proposed_payload_entity_id" in (_supported_kwarg_names(SweptPathQuery) or ())) else {}
        if binding_obj is not None:
            if "contact_candidate" not in (_supported_kwarg_names(SweptPathQuery) or ()):
                return {"decision": "unknown", "reason": "contact_candidate_unsupported_by_perception",
                        "unknown_cause": "unsupported_by_perception", "measured_collision_detected": False,
                        "blocking_entity_id": None, "collision_phase": None, "distance_to_goal_m": None,
                        "candidate_id": None, "excluded_contact_region": None, "source": self.source_tag}
            q_extra = {**q_extra, "contact_candidate": binding_obj}
        q_spec = SweptPathQuery(
            waypoints=tuple(wp.tolist() for wp in wps), tool_capsule=cap_list, held_obb="auto" if resolved_held_obb is None and held_ids else resolved_held_obb,
            step_m=float(step_m), safety_margin_m=float(safety_margin_m), held_entity_ids=tuple(held_ids),
            exclude_initial_held_volume=bool(confirmed or (not requested and isinstance(held_obb, Mapping))),
            exclude_entity_ids=tuple(e for e in req_excl if e in confirmed_set), exclude_initial_tool_volume=bool(exclude_initial_tool_volume),
            unknown_policy=str(unknown_policy), exclude_support_plane_m=None if exclude_support_plane_m is None else float(exclude_support_plane_m),
            support_plane_z_m=None if support_plane_z_m is None else float(support_plane_z_m), exclude_goal_radius_m=max(0.0, float(exclude_goal_radius_m)),
            exclude_target_xyz_m=None if exclude_target_xyz_m is None else (float(exclude_target_xyz_m[0]), float(exclude_target_xyz_m[1]), float(exclude_target_xyz_m[2])),
            **q_extra,
        )
        with self._ephemeral_robot_capsules(robot_link_capsules_world, eff_cursor, robot_id=eff_rid) as q_cur:
            ver = _unpack_receipt_dict(self._scene.queries.check_clearance(q_spec, robot_id=eff_rid, effector_id=str(effector_id or "default"), at_cursor=q_cur))
        raw_decision = str(ver.get("status") or ver.get("decision") or "unknown")
        decision, safe_frac, safe_dist, total_len = raw_decision, float(ver.get("safe_travel_fraction") or 0.0), float(ver.get("safe_travel_distance_m") or 0.0), float(ver.get("total_path_length_m") or 0.0)
        first_blk_seg, first_blk_xyz, blk_eid, reason, reobs_hint, segs = ver.get("first_blocking_segment"), ver.get("first_blocking_xyz_m"), ver.get("blocking_entity_id"), str(ver.get("reason") or ""), _to_json_value(ver.get("reobservation_hint")), list(ver.get("segments") or ())
        # sira-612w: pass the producer's own discriminators through verbatim. `attachment_dependent` separates
        # "blocked only because the contact attribution is unresolved" from "an independent collision witness
        # exists", and each raw segment localises a block with its own blocking_entity_id. Neither is derivable
        # from the fields we already returned.
        attachment_dependent = ver.get("attachment_dependent")
        coll_seg = next((s for s in segs if int(s.get("occupied_voxel_count", 0)) > 0), None)
        measured_collision = coll_seg is not None or raw_decision == "blocked"
        if coll_seg is not None and raw_decision != "blocked":
            decision, first_blk_seg, first_blk_xyz, blk_eid, reobs_hint = "blocked", int(coll_seg.get("segment_index", 0)), coll_seg.get("first_contact_xyz_m"), coll_seg.get("blocking_entity_id"), None
            safe_frac = min(safe_frac, float(first_blk_seg) / float(max(1, len(segs))))
            safe_dist, reason = min(safe_dist, safe_frac * total_len), f"swept_volume_collision_after_{raw_decision}_prefix"
        min_cl, cur_out, ver_metrics = ver.get("min_clearance_m"), _cursor_to_dict(ver.get("cursor")) or self.latest_cursor, dict(ver.get("metrics") or {})
        obs_free, lat_val, unknown_cause = ver.get("observed_free_ratio"), ver.get("latency_ms", ver_metrics.get("latency_ms", 0.0)), (ver.get("unknown_cause") if decision == "unknown" else None)
        if unresolved and decision != "blocked":
            decision, unknown_cause, reason, safe_frac, safe_dist = "unknown", unresolved, unresolved, 0.0, 0.0
        if unconfirmed_excl and decision == "clear":
            decision, unknown_cause, reason, safe_frac, safe_dist = "unknown", "hypothetical_exclusion_not_certified", "unconfirmed_exclude_entity_ids_cannot_certify_operational_motion", 0.0, 0.0
        dtg = ver.get("distance_to_goal_m", ver_metrics.get("distance_to_goal_m"))
        bound_cid = str(ver.get("candidate_id") or "") or None
        bound_region = _to_json_value(ver.get("excluded_contact_region"))
        if binding_obj is not None and decision == "clear" and not (bound_cid and bound_region is not None):
            decision, unknown_cause = "unknown", "unconfirmed_contact_exclusion"
            reason, safe_frac, safe_dist = "bound_candidate_not_certified_by_perception", 0.0, 0.0
            bound_cid, bound_region = None, None
        return {
            "decision": decision, "raw_decision": raw_decision, "unknown_cause": unknown_cause, "measured_collision_detected": measured_collision,
            "first_collision_path_distance_m": ver.get("first_collision_path_distance_m", ver_metrics.get("first_collision_path_distance_m")),
            "first_unobserved_path_distance_m": ver.get("first_unobserved_path_distance_m", ver_metrics.get("first_unobserved_path_distance_m")),
            "safe_travel_fraction": round(safe_frac, 4), "safe_travel_distance_m": round(safe_dist, 4), "total_path_length_m": round(total_len, 4),
            "min_clearance_m": None if min_cl is None else round(float(min_cl), 5), "observed_free_ratio": 0.0 if obs_free is None else round(float(obs_free), 4),
            "first_blocking_segment": first_blk_seg, "first_blocking_xyz_m": None if first_blk_xyz is None else [round(float(v), 4) for v in first_blk_xyz],
            "segments": [_to_json_value(seg) for seg in segs],
            "attachment_dependent": None if attachment_dependent is None else bool(attachment_dependent),
            "blocking_entity_id": blk_eid, "collision_phase": ver.get("collision_phase") or ver_metrics.get("collision_phase"),
            "distance_to_goal_m": None if dtg is None else round(float(dtg), 5), "reobservation_hint": reobs_hint, "held_entity_ids_excluded": held_ids,
            "spatial_excluded_held_entity_ids": list(ver.get("spatial_excluded_held_entity_ids") or ver_metrics.get("spatial_excluded_held_entity_ids") or ()),
            "used_merged_region_memory": bool(ver.get("used_merged_region_memory", ver_metrics.get("used_merged_region_memory", False))),
            "merged_region_free_probes": int(ver.get("merged_region_free_probes", ver_metrics.get("merged_region_free_probes", 0)) or 0),
            "merged_region_ids_used": list(ver.get("merged_region_ids_used") or ver_metrics.get("merged_region_ids_used") or ()),
            **({"operational_motion_certified": False, "unconfirmed_exclude_entity_ids": list(unconfirmed_excl)} if unconfirmed_excl else {}),
            "metrics": ver_metrics, "cursor": cur_out, "scene_cursor": cur_out, "latency_ms": round(float(lat_val or 0.0), 2), "reason": reason, "source": self.source_tag,
            **({"candidate_id": bound_cid, "excluded_contact_region": bound_region} if binding_obj is not None else {}),
        }

    def check_whole_arm_clearance(
        self, link_capsule_frames: Sequence[Sequence[Mapping[str, Any]]], *, held_obb: Any = None,
        effector_poses_world: Sequence[Any] | None = None, held_entity_ids: Sequence[str] = (), held_exclusion_radius_m: float = 0.0,
        exclude_initial_held_volume: bool = True, held_obb_frame: str = "world", auto_exclude_held_lifecycle: bool = True,
        max_link_rotation_rad: float = 0.65, step_m: float = 0.025, unknown_policy: str = "conservative",
        min_observed_free_ratio: float = 0.85, ray_free_margin_m: float = 0.012, support_plane_z_m: float | None = None,
        exclude_entity_ids: Sequence[str] = (), exclude_support_plane_m: float | None = 0.015, exclude_goal_radius_m: float = 0.0,
        exclude_target_xyz_m: Sequence[float] | None = None, safety_margin_m: float = 0.008, robot_id: str | None = None,
        effector_id: str = "default", cursor: Mapping[str, Any] | None = None, expected_cursor: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Whole-arm swept clearance over FK world-frame link-capsule trajectory frames (ES v0.13+)."""
        if not self._available or not self._has_ingested or not link_capsule_frames:
            return {"decision": "unavailable", "status": "unavailable", "reason": "evidencescene_not_ingested", "source": self.source_tag}
        from evidencescene import WholeArmTrajectoryQuery  # type: ignore[import-not-found]
        eff_rid = str(robot_id or self._robot_id).strip() or "default"
        req_excl = tuple(dict.fromkeys(str(e).strip() for e in exclude_entity_ids if str(e).strip()))
        lcs = (_unpack_receipt_dict(self._scene.queries.entities(at_cursor=cursor)).get("entity_lifecycles") or {}) if req_excl else {}
        confirmed_set = {eid for eid, st in lcs.items() if self._lifecycle_held_by(st, eff_rid, str(effector_id))}
        unconfirmed_excl = tuple(e for e in req_excl if e not in confirmed_set)
        q_spec = WholeArmTrajectoryQuery(
            link_capsule_frames=tuple(tuple(_coerce_world_capsule_dict(c) for c in fr) for fr in link_capsule_frames),
            held_obb=held_obb, effector_poses_world=None if effector_poses_world is None else tuple(effector_poses_world),
            held_entity_ids=tuple(str(e) for e in held_entity_ids if str(e) in confirmed_set) if req_excl else tuple(str(e) for e in held_entity_ids),
            held_exclusion_radius_m=float(held_exclusion_radius_m),
            exclude_initial_held_volume=bool(exclude_initial_held_volume), held_obb_frame=str(held_obb_frame),
            auto_exclude_held_lifecycle=bool(auto_exclude_held_lifecycle), max_link_rotation_rad=float(max_link_rotation_rad),
            step_m=float(step_m), unknown_policy=str(unknown_policy), min_observed_free_ratio=float(min_observed_free_ratio),
            ray_free_margin_m=float(ray_free_margin_m), support_plane_z_m=None if support_plane_z_m is None else float(support_plane_z_m),
            safety_margin_m=float(safety_margin_m), exclude_entity_ids=tuple(e for e in req_excl if e in confirmed_set),
            exclude_support_plane_m=None if exclude_support_plane_m is None else float(exclude_support_plane_m),
            exclude_goal_radius_m=float(exclude_goal_radius_m),
            exclude_target_xyz_m=None if exclude_target_xyz_m is None else (float(exclude_target_xyz_m[0]), float(exclude_target_xyz_m[1]), float(exclude_target_xyz_m[2])),
        )
        out = _unpack_receipt_dict(self._scene.queries.check_clearance(q_spec, robot_id=str(robot_id or self._robot_id), effector_id=str(effector_id), at_cursor=cursor, expected_cursor=expected_cursor))
        if unconfirmed_excl:
            out["operational_motion_certified"], out["unconfirmed_exclude_entity_ids"] = False, list(unconfirmed_excl)
            if str(out.get("status") or out.get("decision") or "") == "clear":
                out.update({"decision": "unknown", "status": "unknown", "unknown_cause": "hypothetical_exclusion_not_certified", "safe_travel_fraction": 0.0, "safe_travel_distance_m": 0.0})
        out.setdefault("source", self.source_tag)
        return out

    # ------------------------------------------------------------------
    # Pillar 3: Precision bimodal foreground, features & mating alignment
    # ------------------------------------------------------------------
    def query_precision_feature(
        self,
        *,
        roi_center_xyz_m: Sequence[float],
        radius_m: float = 0.045,
        expected_kind: str | None = None,
        camera_ids: Sequence[str] | None = None,
        min_separation_m: float = 0.004,
        male_pose: Mapping[str, Any] | None = None,
        target_insertion_depth_m: float | None = None,
        max_radial_error_m: float = 0.004,
        max_tilt_deg: float = 6.0,
        cursor: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self._available or not self._has_ingested:
            return {"status": "unavailable", "reason": "evidencescene_not_ingested", "source": self.source_tag}
        from evidencescene import ForegroundQuery, MatingAlignmentQuery, PrecisionFeatureQuery  # type: ignore[import-not-found]

        roi_c = (float(roi_center_xyz_m[0]), float(roi_center_xyz_m[1]), float(roi_center_xyz_m[2]))
        rad = float(max(0.008, min(0.25, radius_m)))
        cams = tuple(str(c) for c in camera_ids) if camera_ids else None

        bim_rec = _unpack_receipt_dict(
            self._scene.queries.measure_precision(
                ForegroundQuery(
                    roi_center_xyz_m=roi_c,
                    radius_m=rad,
                    camera_ids=cams,
                    min_separation_m=float(min_separation_m),
                ),
                at_cursor=cursor,
            )
        )
        bim = dict(bim_rec.get("foreground") or bim_rec)
        fg_centroid = bim.get("foreground_centroid_xyz_m")
        fg_top_z = bim.get("foreground_top_z_m")
        fg_pts_raw = bim.get("foreground_points_xyz_m") or ()
        if fg_centroid is None and len(fg_pts_raw) > 0:
            fg_pts = np.asarray(fg_pts_raw, dtype=np.float64)
            if fg_pts.ndim == 2 and len(fg_pts) > 0:
                fg_centroid = [round(float(v), 5) for v in np.mean(fg_pts, axis=0).tolist()]
                fg_top_z = round(float(np.percentile(fg_pts[:, 2], 95)), 5)

        feat_rec = _unpack_receipt_dict(
            self._scene.queries.measure_precision(
                PrecisionFeatureQuery(
                    roi_center_xyz_m=roi_c,
                    radius_m=rad,
                    expected_kind=str(expected_kind) if expected_kind else None,
                    camera_ids=cams,
                    min_separation_m=float(min_separation_m),
                ),
                at_cursor=cursor,
            )
        )
        feat = feat_rec.get("feature") if isinstance(feat_rec.get("feature"), Mapping) else feat_rec
        feat_out: dict[str, Any] | None = None
        if isinstance(feat, Mapping) and feat.get("kind") is not None and feat.get("center_xyz_m") is not None:
            sec_ax = feat.get("secondary_axis_xyz")
            sec_sz = feat.get("secondary_size_m")
            feat_out = {
                "kind": str(feat["kind"]),
                "center_xyz_m": [round(float(v), 5) for v in feat["center_xyz_m"]],
                "axis_unit_xyz": [round(float(v), 4) for v in feat["axis_unit_xyz"]],
                "secondary_axis_xyz": None if sec_ax is None else [round(float(v), 4) for v in sec_ax],
                "primary_size_m": round(float(feat["primary_size_m"]), 5),
                "secondary_size_m": None if sec_sz is None else round(float(sec_sz), 5),
                "fit_rmse_m": round(float(feat.get("fit_rmse_m", 0.0)), 5),
                "inlier_count": int(feat.get("inlier_count", 0)),
                "observability": str(feat.get("observability", "unknown")),
            }
        if fg_centroid is None and bool(bim.get("is_bimodal", False)):
            if feat_out is not None and feat_out.get("center_xyz_m") is not None:
                fg_centroid = list(feat_out["center_xyz_m"])
                if fg_top_z is None:
                    fg_top_z = round(float(fg_centroid[2]), 5)

        mating_out: dict[str, Any] | None = None
        if male_pose is not None:
            female_arg: Any = feat if feat_out is not None else [list(roi_c), rad]
            mv_rec = _unpack_receipt_dict(
                self._scene.queries.measure_precision(
                    MatingAlignmentQuery(
                        male_pose_or_feature=dict(male_pose),
                        female_feature_or_roi=female_arg,
                        max_radial_error_m=float(max_radial_error_m),
                        max_tilt_deg=float(max_tilt_deg),
                        target_insertion_depth_m=(
                            None if target_insertion_depth_m is None else float(target_insertion_depth_m)
                        ),
                        female_expected_kind=str(expected_kind or "bore_hole"),
                    ),
                    at_cursor=cursor,
                )
            )
            mv = dict(mv_rec.get("alignment") or mv_rec)
            rad_off = mv.get("radial_offset_m")
            lat_err = mv.get("lateral_error_xy_m")
            tilt = mv.get("axial_tilt_deg")
            ins_d = mv.get("insertion_depth_m")
            est_cl = mv.get("estimated_clearance_m")
            mating_out = {
                "decision": str(mv.get("decision") or mv_rec.get("status") or "unknown"),
                "radial_offset_m": None if rad_off is None else round(float(rad_off), 5),
                "lateral_error_xy_m": None if lat_err is None else [round(float(v), 5) for v in lat_err],
                "axial_tilt_deg": None if tilt is None else round(float(tilt), 2),
                "insertion_depth_m": None if ins_d is None else round(float(ins_d), 5),
                "estimated_clearance_m": None if est_cl is None else round(float(est_cl), 5),
                "reobservation_hint": _to_json_value(mv.get("reobservation_hint")),
                "latency_ms": round(float(mv.get("latency_ms", 0.0) or 0.0), 2),
                "reason": str(mv.get("reason") or mv_rec.get("reason") or ""),
            }

        fg_rng = bim.get("foreground_depth_range_m")
        bg_med = bim.get("background_depth_median_m")
        fg_sep = bim.get("fg_bg_separation_m")
        cur_out = _cursor_to_dict(bim_rec.get("cursor")) or self.latest_cursor
        return {
            "status": "ok",
            "roi_center_xyz_m": [round(v, 5) for v in roi_c],
            "radius_m": round(rad, 4),
            "bimodal": {
                "is_bimodal": bool(bim.get("is_bimodal", False)),
                "foreground_depth_range_m": None if fg_rng is None else [round(float(v), 5) for v in fg_rng],
                "background_depth_median_m": None if bg_med is None else round(float(bg_med), 5),
                "fg_bg_separation_m": None if fg_sep is None else round(float(fg_sep), 5),
                "foreground_pixel_count": int(bim.get("foreground_pixel_count", 0)),
                "foreground_centroid_xyz_m": fg_centroid,
                "foreground_top_z_m": fg_top_z,
                "observing_camera_ids": list(bim.get("observing_camera_ids") or ()),
                "observability": str(bim.get("observability", "unknown")),
                "reason": str(bim.get("reason", "")),
            },
            "precision_feature": feat_out,
            "mating_alignment": mating_out,
            "cursor": cur_out,
            "scene_cursor": cur_out,
            "source": self.source_tag,
        }

    # ------------------------------------------------------------------
    # Pillar 4: Schur-gated RGB-D visual odometry & 4D entity tracking
    # ------------------------------------------------------------------
    def align_vo_frame(
        self,
        frame: CalibratedRGBDFrame | Any,
        *,
        commanded_delta_xy_yaw_deg: Sequence[float] | None = None,
        cursor: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run Schur-gated RGB-D VO via `SceneQueries.align_vo_frame` (Local / SHM / Binary)."""
        if not self._available or not self._has_ingested:
            return {
                "valid": False,
                "status": "unavailable",
                "decision": "unavailable",
                "reason": "no_pre_move_evidencescene_reference_map",
                "source": self.source_tag,
            }
        base_frame = self._to_es_frame(frame)
        T_after = np.asarray(base_frame.world_from_camera_4x4, dtype=np.float64).reshape(4, 4)

        if commanded_delta_xy_yaw_deg is not None and len(commanded_delta_xy_yaw_deg) >= 3:
            T_prior = _se2_delta_to_4x4(commanded_delta_xy_yaw_deg) @ T_after
            vo_pose_source = "noisy_odometry"
        else:
            T_prior = T_after
            vo_pose_source = (
                str(base_frame.pose_source)
                if str(base_frame.pose_source) not in ("", "calibrated_known")
                else "unknown"
            )
        es_frame = self._to_es_frame(
            base_frame,
            pose_source_override=vo_pose_source,
            world_from_camera_override=T_prior,
        )
        vo = _unpack_receipt_dict(self._scene.queries.align_vo_frame(es_frame, at_cursor=cursor))
        raw_T = vo.get("aligned_world_from_camera_4x4") or vo.get("world_from_camera_4x4")
        obs_status = str(vo.get("observability_status", "insufficient"))
        obs_rank = vo.get("observability_rank")
        inliers = int(vo.get("inlier_count", 0))
        rmse = vo.get("residual_rmse_m")
        drift_bound = vo.get("drift_bound_m")
        latency_ms = float(vo.get("latency_ms", 0.0))
        reason = str(vo.get("reason", ""))
        method = str(vo.get("method", "evidencescene_schur_vo"))
        vo_decision = str(vo.get("status") or vo.get("decision") or "")
        cur_out = _cursor_to_dict(vo.get("cursor")) or self.latest_cursor

        valid = (
            raw_T is not None
            and method != "abstained"
            and vo_decision != "abstained"
            and obs_status in ("sufficient", "full")
            and (obs_rank is None or int(obs_rank) >= 6)
        )
        if not valid:
            return {
                "valid": False,
                "status": "abstained",
                "decision": "abstained",
                "method": method,
                "observability_status": obs_status,
                "observability_rank": None if obs_rank is None else int(obs_rank),
                "inlier_count": inliers,
                "residual_rmse_m": None if rmse is None else round(float(rmse), 5),
                "drift_bound_m": None if drift_bound is None else round(float(drift_bound), 5),
                "latency_ms": round(latency_ms, 2),
                "reason": reason or "vo_abstained_insufficient_observability",
                "cursor": cur_out,
                "scene_cursor": cur_out,
                "source": self.source_tag,
            }

        T_est = np.asarray(raw_T, dtype=np.float64).reshape(4, 4)
        T_delta = T_est @ np.linalg.inv(T_after)
        dx_m = float(T_delta[0, 3])
        dy_m = float(T_delta[1, 3])
        dz_m = float(T_delta[2, 3])
        dyaw_deg = _rotation_yaw_deg(T_delta[:3, :3])
        out: dict[str, Any] = {
            "valid": True,
            "status": "admitted",
            "decision": "aligned",
            "method": method,
            "forward_m": round(dx_m, 4),
            "left_m": round(dy_m, 4),
            "vertical_m": round(dz_m, 4),
            "yaw_deg": round(dyaw_deg, 2),
            "inlier_count": inliers,
            "residual_rmse_m": None if rmse is None else round(float(rmse), 5),
            "observability_status": obs_status,
            "observability_rank": None if obs_rank is None else int(obs_rank),
            "drift_bound_m": None if drift_bound is None else round(float(drift_bound), 5),
            "latency_ms": round(latency_ms, 2),
            "reason": reason,
            "estimated_world_from_camera_4x4": T_est.tolist(),
            "cursor": cur_out,
            "scene_cursor": cur_out,
            "source": self.source_tag,
        }
        if commanded_delta_xy_yaw_deg is not None and len(commanded_delta_xy_yaw_deg) >= 3:
            cmd_dx = float(commanded_delta_xy_yaw_deg[0])
            cmd_dy = float(commanded_delta_xy_yaw_deg[1])
            cmd_yaw = float(commanded_delta_xy_yaw_deg[2])
            cmd_dist = math.hypot(cmd_dx, cmd_dy)
            meas_dist = math.hypot(dx_m, dy_m)
            pos_err = math.hypot(dx_m - cmd_dx, dy_m - cmd_dy)
            yaw_err = abs(((dyaw_deg - cmd_yaw + 180.0) % 360.0) - 180.0)
            stalled = (cmd_dist > 0.10 or abs(cmd_yaw) > 8.0) and (meas_dist < 0.03 and abs(dyaw_deg) < 2.0)
            off_target = (pos_err > 0.08 + 0.20 * cmd_dist) or (yaw_err > 6.0 + 0.20 * abs(cmd_yaw))
            out.update(
                {
                    "commanded_delta_m_deg": [round(cmd_dx, 4), round(cmd_dy, 4), round(cmd_yaw, 2)],
                    "position_error_m": round(pos_err, 4),
                    "yaw_error_deg": round(yaw_err, 2),
                    "stalled_blocked": stalled,
                    "off_target": off_target,
                }
            )
        return out

    def get_entity_track(self, entity_id: str, *, cursor: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
        if not self._available or not self._has_ingested:
            return None
        ent_rec = _unpack_receipt_dict(
            self._scene.queries.entities(entity_id=str(entity_id), include_tracks=True, at_cursor=cursor)
        )
        tracks = ent_rec.get("entity_tracks") if isinstance(ent_rec.get("entity_tracks"), Mapping) else {}
        tr = tracks.get(str(entity_id))
        if not tr:
            return None
        return _to_json_value(tr)

    # ------------------------------------------------------------------
    # View & Watch Planes: Projection, view metadata & change streaming
    # ------------------------------------------------------------------
    def project_preview_points(
        self,
        camera_id: str,
        named_points_xyz_m: Mapping[str, Sequence[float]],
        *,
        include_affordances: bool = False,
        cursor: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        if not self._available or not self._has_ingested or not named_points_xyz_m:
            return None
        try:
            proj = _unpack_receipt_dict(
                self._scene.viewer.project_active_entities(
                    str(camera_id),
                    include_affordances=bool(include_affordances),
                    query_points_xyz_m={str(k): [float(x) for x in v] for k, v in named_points_xyz_m.items()},
                    at_cursor=cursor,
                )
            )
        except Exception:
            return None
        pts_out: dict[str, Any] = {}
        for p in proj.get("query_points") or ():
            uv = p.get("pixel_uv")
            pts_out[str(p["point_id"])] = {
                "in_frustum": bool(p.get("in_frustum")),
                "pixel_uv": [round(float(uv[0]), 1), round(float(uv[1]), 1)] if uv is not None else None,
                "camera_depth_m": None if p.get("camera_depth_m") is None else round(float(p["camera_depth_m"]), 4),
                "measured_depth_m": None
                if p.get("measured_depth_m") is None
                else round(float(p["measured_depth_m"]), 4),
                "occlusion_status": str(p.get("occlusion_status", "unknown")),
            }
        return {"camera_id": str(camera_id), "source": self.source_tag, "points": pts_out}

    def views_metadata(
        self,
        *,
        cursor: Mapping[str, Any] | None = None,
        turn: int | None = None,
    ) -> dict[str, Any]:
        """Public View-plane metadata (camera IDs, supporting observations, reference poses, support Z)."""
        if not self._available or not self._has_ingested:
            return {"status": "unavailable", "reason": "evidencescene_not_ingested", "source": self.source_tag}
        cur = self._resolve_cursor(cursor=cursor, turn=turn)
        q = getattr(self._scene, "queries", None)
        out = _unpack_receipt_dict(q.views_metadata(at_cursor=cur)) if hasattr(q, "views_metadata") else _unpack_receipt_dict(self._scene.viewer.views_metadata(at_cursor=cur))
        if not out.get("reference_poses_xyz_m") and cur is not None and cur in self._reference_pose_cursors:
            out["reference_poses_xyz_m"] = dict(self._last_reference_poses_xyz_m)
        out.setdefault("status", "ok")
        out.setdefault("source", self.source_tag)
        return out


    def changes_since(
        self,
        *,
        cursor: Mapping[str, Any] | None = None,
        turn: int | None = None,
    ) -> dict[str, Any]:
        if not self._available:
            return {"status": "unavailable", "reason": "evidencescene_unavailable"}
        cur = self._resolve_cursor(cursor=cursor, turn=turn)
        if cur is None:
            return {"status": "unavailable", "reason": "missing_scene_cursor"}
        batch = self._scene.watcher.changes_since(cur)
        return _to_json_value(batch)

    def wait_for_changes(
        self,
        *,
        cursor: Mapping[str, Any] | None = None,
        turn: int | None = None,
        timeout_s: float = 1.0,
    ) -> dict[str, Any]:
        if not self._available:
            return {"status": "unavailable", "reason": "evidencescene_unavailable"}
        cur = self._resolve_cursor(cursor=cursor, turn=turn)
        if cur is None:
            return {"status": "unavailable", "reason": "missing_scene_cursor"}
        batch = self._scene.watcher.wait_for_changes(cur, timeout_s=float(timeout_s))
        return _to_json_value(batch)

    # ------------------------------------------------------------------
    # Query Plane: ROI micro-change, contact, tool-tip & lift evacuation
    # ------------------------------------------------------------------
    def assess_local_roi_change(
        self,
        *,
        roi_center_xyz_m: Sequence[float],
        radius_m: float = 0.04,
        before_cursor: Mapping[str, Any] | None = None,
        after_cursor: Mapping[str, Any] | None = None,
        before_turn: int | None = None,
        after_turn: int | None = None,
        camera_ids: Sequence[str] | None = None,
        depth_change_threshold_m: float = 0.006,
        appearance_change_threshold: float = 0.14,
        normal_change_threshold_deg: float = 12.0,
    ) -> dict[str, Any]:
        if not self._available or not self._has_ingested:
            return {"decision": "unavailable", "reason": "evidencescene_unavailable_or_not_ingested"}
        b_cur = self._resolve_cursor(cursor=before_cursor, turn=before_turn)
        if b_cur is None:
            return {
                "decision": "unavailable",
                "reason": "missing_before_cursor",
                "available_turns": sorted(self._cursor_by_turn.keys()),
            }
        a_cur = self._resolve_cursor(
            cursor=after_cursor, turn=after_turn if after_turn is not None else self._latest_ingest_turn
        )
        from evidencescene import RoiChangeQuery  # type: ignore[import-not-found]

        try:
            chg = _unpack_receipt_dict(
                self._scene.queries.changes(
                    b_cur,
                    a_cur,
                    roi=RoiChangeQuery(
                        center_xyz_m=(float(roi_center_xyz_m[0]), float(roi_center_xyz_m[1]), float(roi_center_xyz_m[2])),
                        radius_m=float(radius_m),
                        camera_ids=tuple(str(c) for c in camera_ids) if camera_ids else None,
                        depth_change_threshold_m=float(depth_change_threshold_m),
                        appearance_change_threshold=float(appearance_change_threshold),
                        normal_change_threshold_deg=float(normal_change_threshold_deg),
                    ),
                )
            )
        except Exception as exc:
            if self._is_cursor_evicted_error(exc):
                return self._evicted_cursor_verdict(exc, before_cursor=b_cur, after_cursor=a_cur)
            raise
        verdict = dict(chg.get("roi_change") or chg)
        ac = _cursor_to_dict(chg.get("after_cursor") or chg.get("cursor")) or a_cur or b_cur
        v_metrics = verdict.get("metrics") or {}
        sh_delta = verdict.get("signed_height_delta_m")
        if sh_delta is None:
            sh_delta = v_metrics.get("signed_height_delta_m")
        vol_dir = verdict.get("volume_change_direction")
        if vol_dir is None:
            vol_dir = v_metrics.get("volume_change_direction")
        geom_ok = verdict.get("geometric_change_confirmed")
        if geom_ok is None:
            geom_ok = v_metrics.get("geometric_change_confirmed")
        return {
            "decision": str(verdict.get("decision") or verdict.get("status") or "unknown"),
            "roi_center_xyz_m": [round(float(v), 5) for v in (verdict.get("roi_center_xyz_m") or roi_center_xyz_m)],
            "radius_m": round(float(verdict.get("radius_m", radius_m)), 4),
            "before_visibility": str(verdict.get("before_visibility", "unknown")),
            "after_visibility": str(verdict.get("after_visibility", "unknown")),
            "depth_delta_m": None if verdict.get("depth_delta_m") is None else round(float(verdict["depth_delta_m"]), 5),
            "signed_height_delta_m": None if sh_delta is None else round(float(sh_delta), 5),
            "volume_change_direction": vol_dir,
            "geometric_change_confirmed": geom_ok,
            "appearance_delta": None
            if verdict.get("appearance_delta") is None
            else round(float(verdict["appearance_delta"]), 4),
            "normal_delta_deg": None
            if verdict.get("normal_delta_deg") is None
            else round(float(verdict["normal_delta_deg"]), 2),
            "corroborating_cameras": list(verdict.get("corroborating_cameras") or ()),
            "reobservation_hint": _to_json_value(verdict.get("reobservation_hint")),
            "reason": str(verdict.get("reason", "")),
            "cursor": ac,
            "scene_cursor": ac,
            "after_cursor": ac,
            "source": self.source_tag,
        }

    def _query_receipt(self, result: dict[str, Any], *, fallback_cursor: Mapping[str, Any] | None = None) -> dict[str, Any]:
        cursor = _cursor_to_dict(result.get("cursor")) or fallback_cursor or self.latest_cursor
        if cursor is not None:
            result.setdefault("cursor", cursor)
            result.setdefault("scene_cursor", cursor)
        result.setdefault("source", self.source_tag)
        return result

    def verify_contact(self, contact: Mapping[str, Any], *, surface_tol_m: float = 0.022, free_margin_m: float = 0.028, expected_cursor: Mapping[str, Any] | None = None, cursor: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if not self._available or not self._has_ingested:
            return {"status": "unavailable", "decision": "unavailable", "reason": "evidencescene_not_ingested", "source": self.source_tag}
        from evidencescene import ContactCheck  # type: ignore[import-not-found]
        raw = _unpack_receipt_dict(self._scene.queries.verify(ContactCheck(contact=dict(contact), surface_tol_m=float(surface_tol_m), free_margin_m=float(free_margin_m)), robot_id=self._robot_id, at_cursor=cursor if cursor is not None else expected_cursor))
        return self._query_receipt(raw)

    def verify_tool_tip_clearance(
        self,
        tool_center_xyz_m: Sequence[float],
        *,
        cursor: Mapping[str, Any] | None = None,
        expected_cursor: Mapping[str, Any] | None = None,
        turn: int | None = None,
        camera_ids: Sequence[str] | None = None,
        patch_radius_px: int = 2,
        surface_tol_m: float = 0.030,
        free_gap_threshold_m: float = 0.035,
        occluder_tol_m: float = 0.025,
        min_valid_fraction: float = 0.5,
        prefer_camera_roles: Sequence[str] = ("tool_facing", "wrist"),
        foreground_occupancy_mode: str = "center_median",
        jaw_span_m: float | None = None,
        jaw_axis_world: Sequence[float] | None = None,
        min_foreground_pixels: int = 3,
    ) -> dict[str, Any]:
        """Task-neutral tool-tip local depth-patch clearance check (`ToolTipQuery`)."""
        if not self._available or not self._has_ingested:
            return {
                "status": "unavailable",
                "decision": "unavailable",
                "state": "unavailable",
                "reason": "evidencescene_not_ingested",
                "source": self.source_tag,
            }
        from evidencescene import ToolTipQuery  # type: ignore[import-not-found]

        at_cur = self._resolve_cursor(cursor=cursor, turn=turn) if (cursor is not None or turn is not None) else None
        raw = _unpack_receipt_dict(
            self._scene.queries.check_clearance(
                ToolTipQuery(
                    tool_center_xyz_m=(float(tool_center_xyz_m[0]), float(tool_center_xyz_m[1]), float(tool_center_xyz_m[2])),
                    camera_ids=tuple(str(c) for c in camera_ids) if camera_ids else None,
                    patch_radius_px=int(patch_radius_px),
                    surface_tol_m=float(surface_tol_m),
                    free_gap_threshold_m=float(free_gap_threshold_m),
                    occluder_tol_m=float(occluder_tol_m),
                    min_valid_fraction=float(min_valid_fraction),
                    prefer_camera_roles=tuple(str(r) for r in prefer_camera_roles),
                    foreground_occupancy_mode=str(foreground_occupancy_mode or "center_median"),
                    jaw_span_m=None if jaw_span_m is None else float(jaw_span_m),
                    jaw_axis_world=(
                        None if jaw_axis_world is None else (float(jaw_axis_world[0]), float(jaw_axis_world[1]), float(jaw_axis_world[2]))
                    ),
                    min_foreground_pixels=int(min_foreground_pixels),
                ),
                robot_id=self._robot_id,
                at_cursor=at_cur,
                expected_cursor=expected_cursor,
            )
        )
        return self._query_receipt(raw)

    def verify_lift_evacuation(
        self,
        reference_point_xyz_m: Sequence[float],
        *,
        before_cursor: Mapping[str, Any] | None = None,
        after_cursor: Mapping[str, Any] | None = None,
        before_turn: int | None = None,
        after_turn: int | None = None,
        camera_ids: Sequence[str] | None = None,
        wrist_camera_id: str | None = None,
        tool_center_after_xyz_m: Sequence[float] | None = None,
        patch_radius_px: int = 2,
        evacuation_threshold_m: float = 0.025,
        stay_tolerance_m: float = 0.018,
        occlusion_threshold_m: float = 0.025,
        min_valid_fraction: float = 0.5,
    ) -> dict[str, Any]:
        """Task-neutral post-lift site evacuation check (`LiftEvacuationCheck`)."""
        if not self._available or not self._has_ingested:
            return {
                "status": "unavailable",
                "decision": "unavailable",
                "state": "unavailable",
                "reason": "evidencescene_not_ingested",
                "source": self.source_tag,
            }
        from evidencescene import LiftEvacuationCheck  # type: ignore[import-not-found]

        b_cur = self._resolve_cursor(cursor=before_cursor, turn=before_turn)
        if b_cur is None:
            return {"status": "unavailable", "decision": "unavailable", "state": "unavailable", "reason": "missing_before_cursor", "source": self.source_tag}
        a_cur = self._resolve_cursor(cursor=after_cursor, turn=after_turn if after_turn is not None else self._latest_ingest_turn)
        tc_after = None if tool_center_after_xyz_m is None else tuple(float(v) for v in tool_center_after_xyz_m[:3])
        try:
            raw = _unpack_receipt_dict(self._scene.queries.verify(LiftEvacuationCheck(
                reference_point_xyz_m=tuple(float(v) for v in reference_point_xyz_m[:3]), before_cursor=b_cur, after_cursor=a_cur,
                camera_ids=tuple(str(c) for c in camera_ids) if camera_ids else None, wrist_camera_id=wrist_camera_id,
                tool_center_after_xyz_m=tc_after, patch_radius_px=int(patch_radius_px), evacuation_threshold_m=float(evacuation_threshold_m),
                stay_tolerance_m=float(stay_tolerance_m), occlusion_threshold_m=float(occlusion_threshold_m), min_valid_fraction=float(min_valid_fraction),
            ), robot_id=self._robot_id, at_cursor=a_cur))
        except Exception as exc:
            if self._is_cursor_evicted_error(exc): return self._evicted_cursor_verdict(exc, before_cursor=b_cur, after_cursor=a_cur)
            raise
        return self._query_receipt(raw, fallback_cursor=a_cur)

    # ------------------------------------------------------------------
    # Spatial-relation & affordance operations via frozen Write/Query planes
    # ------------------------------------------------------------------
    def bind_entity(
        self,
        entity_id: str,
        camera_id: str,
        pixel_uv: tuple[int, int],
        *,
        cursor: Mapping[str, Any] | None = None,
        station_xyyaw: tuple[float, float, float] | None = None,
        transaction_id: str | None = None,
    ) -> dict[str, Any]:
        if not self._available:
            return {"status": "unavailable", "decision": "unavailable", "reason": "evidencescene_unavailable"}
        res = _unpack_receipt_dict(
            self._scene.writer.bind_entity(
                str(entity_id),
                str(camera_id),
                (int(pixel_uv[0]), int(pixel_uv[1])),
                at_cursor=cursor,
                station_xyyaw=station_xyyaw,
                transaction_id=transaction_id,
            )
        )
        cur = self._record_cursor(res) or self.latest_cursor
        bound = res.get("bound")
        if bound is None:
            return {
                "status": "unknown",
                "decision": "unknown",
                "entity_id": str(entity_id),
                "reason": "entity_binding_unavailable_at_pixel",
                "cursor": cur,
                "scene_cursor": cur,
                "source": self.source_tag,
            }
        out = {
            "status": "ok",
            "decision": "bound",
            "entity_id": str(entity_id),
            "bound": _to_json_value(bound),
            "cursor": cur,
            "scene_cursor": cur,
            "source": self.source_tag,
        }
        if res.get("promoted_from_residual_id") is not None:
            out["promoted_from_residual_id"] = str(res["promoted_from_residual_id"])
        return out

    def register_region(
        self,
        region: Any,
        *,
        mode: str | None = None,
        wall_peel_m: float | None = None,
        cursor: Mapping[str, Any] | None = None,
        expected_cursor: Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> dict[str, Any]:
        if not self._available:
            return {"status": "unavailable", "decision": "unavailable", "reason": "evidencescene_unavailable"}
        payload_reg = _to_json_value(region) if not isinstance(region, Mapping) else dict(region)
        rid = str(payload_reg.get("region_id") or payload_reg.get("receptacle_id") or "")
        bounds_xy = (
            payload_reg.get("bounds_xy_m")
            or payload_reg.get("interior_bounds_xy_m")
            or payload_reg.get("outer_bounds_xy_m")
        )
        center_xyz = payload_reg.get("center_world_xyz_m") or payload_reg.get("center_xyz_m")
        if center_xyz is None and payload_reg.get("center_xy_m") is not None:
            cxy = payload_reg["center_xy_m"]
            cz = float(
                payload_reg.get("floor_z_m")
                if payload_reg.get("floor_z_m") is not None
                else (payload_reg.get("support_plane_z_m") or 0.0)
            )
            center_xyz = [float(cxy[0]), float(cxy[1]), cz]
        return self.register_receptacle(
            rid,
            mode=str(mode or payload_reg.get("mode") or "surface"),
            bounds_xy_m=bounds_xy,
            center_world_xyz_m=center_xyz,
            half_extents_xy_m=payload_reg.get("half_extents_xy_m"),
            floor_z_m=payload_reg.get("floor_z_m"),
            rim_z_m=payload_reg.get("rim_z_m"),
            support_plane_z_m=payload_reg.get("support_plane_z_m"),
            entity_id=payload_reg.get("entity_id"),
            wall_peel_m=wall_peel_m,
            polygon_xy_m=payload_reg.get("polygon_xy_m"),
            cursor=cursor,
            expected_cursor=expected_cursor,
            transaction_id=transaction_id,
        )

    def register_receptacle(
        self,
        receptacle_id: str,
        *,
        mode: str = "container",
        bounds_xy_m: Sequence[float] | None = None,
        center_world_xyz_m: Sequence[float] | None = None,
        half_extents_xy_m: Sequence[float] | None = None,
        floor_z_m: float | None = None,
        rim_z_m: float | None = None,
        support_plane_z_m: float | None = None,
        entity_id: str | None = None,
        seed_world_xyz_m: Sequence[float] | None = None,
        wall_peel_m: float | None = None,
        mask_bool_hw: Any | None = None,
        camera_id: str | None = None,
        mask_hints: Sequence[Any] = (),
        polygon_xy_m: Sequence[Sequence[float]] | None = None,
        union_with_bounds: bool = False,
        expand_footprint: bool = False,
        cursor: Mapping[str, Any] | None = None,
        expected_cursor: Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> dict[str, Any]:
        """Register a first-class 3D receptacle via EvidenceScene v0.13 `upsert_receptacle`."""
        if not self._available:
            return {"status": "unavailable", "decision": "unavailable", "reason": "evidencescene_unavailable"}
        from evidencescene import ReceptacleSpec  # type: ignore[import-not-found]

        spec = ReceptacleSpec(
            receptacle_id=str(receptacle_id),
            mode=str(mode),
            bounds_xy_m=None if bounds_xy_m is None else (float(bounds_xy_m[0]), float(bounds_xy_m[1]), float(bounds_xy_m[2]), float(bounds_xy_m[3])),
            center_world_xyz_m=None if center_world_xyz_m is None else (float(center_world_xyz_m[0]), float(center_world_xyz_m[1]), float(center_world_xyz_m[2])),
            half_extents_xy_m=None if half_extents_xy_m is None else (float(half_extents_xy_m[0]), float(half_extents_xy_m[1])),
            floor_z_m=None if floor_z_m is None else float(floor_z_m),
            rim_z_m=None if rim_z_m is None else float(rim_z_m),
            support_plane_z_m=None if support_plane_z_m is None else float(support_plane_z_m),
            entity_id=None if entity_id is None else str(entity_id),
            seed_world_xyz_m=None if seed_world_xyz_m is None else (float(seed_world_xyz_m[0]), float(seed_world_xyz_m[1]), float(seed_world_xyz_m[2])),
            wall_peel_m=None if wall_peel_m is None else float(wall_peel_m),
            polygon_xy_m=None if polygon_xy_m is None else tuple((float(pt[0]), float(pt[1])) for pt in polygon_xy_m),
            camera_id=None if camera_id is None else str(camera_id),
            union_with_bounds=bool(union_with_bounds),
            expand_footprint=bool(expand_footprint),
        )
        res = _unpack_receipt_dict(
            self._scene.writer.upsert_receptacle(
                spec,
                mask_bool_hw=None if mask_bool_hw is None else np.asarray(mask_bool_hw, dtype=np.bool_),
                mask_hints=tuple(mask_hints),
                at_cursor=cursor,
                expected_cursor=expected_cursor,
                transaction_id=transaction_id,
            )
        )
        prev_ing_cur = getattr(self, "_latest_ingest_cursor", None)
        cur = self._record_cursor(res) or self.latest_cursor
        self._auto_pin_cursor_bounded(prev_ing_cur or cur, label=f"receptacle_{receptacle_id}")
        res.setdefault("status", "ok")
        res["decision"] = "registered"
        res.setdefault("receptacle_id", str(receptacle_id))
        res.setdefault("region_id", str(receptacle_id))
        if cur is not None:
            res.setdefault("cursor", cur)
            res.setdefault("scene_cursor", cur)
        res.setdefault("source", self.source_tag)
        return res


    def merge_region_observation(
        self,
        region_id: str,
        frames: Sequence[CalibratedRGBDFrame | Any],
        *,
        robot_link_capsules_world: Sequence[Mapping[str, Any]] | None = None,
        replace: bool = False,
        max_age_revisions: int | None = None,
        mask_hints: Sequence[Any] = (),
        update_entity_graph: bool = True,
        update_clearance_field: bool = True,
        unmerge_crowded_clusters: bool = True,
        plane_z_m: float | None = None,
        dedup_radius_m: float = 0.045,
        clock_id: str | None = None,
        observation_ns: int | None = None,
        expected_cursor: Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> dict[str, Any]:
        """Fuse close-up/wrist calibrated RGB-D or RGB-only frames persistently into a registered receptacle's interior."""
        if not self._available or not self._has_ingested:
            return {"ok": False, "status": "unavailable", "decision": "unavailable", "reason": "evidencescene_not_ingested"}
        if not frames:
            return {"ok": False, "status": "unavailable", "decision": "unavailable", "reason": "empty_frame_bundle"}
        clk = str(clock_id or self.clock_id)
        obs_ns = self._next_obs_ns(observation_ns)
        es_frames, multiview_stereo_meta = self._prepare_es_frames_for_ingest(
            frames, clock_id=clock_id, observation_ns=observation_ns
        )
        from evidencescene import RegionMergeParams  # type: ignore[import-not-found]

        r_state = self._build_es_robot_state(
            robot_link_capsules_world=robot_link_capsules_world,
            observation_ns=obs_ns,
            clock_id=clk,
        )
        res = _unpack_receipt_dict(
            self._scene.writer.update_region_memory(
                RegionMergeParams(
                    region_id=str(region_id),
                    replace=bool(replace),
                    max_age_revisions=None if max_age_revisions is None else int(max_age_revisions),
                    update_entity_graph=bool(update_entity_graph),
                    update_clearance_field=bool(update_clearance_field),
                    plane_z_m=None if plane_z_m is None else float(plane_z_m),
                    dedup_radius_m=float(dedup_radius_m),
                    clock_id=clk,
                    observation_ns=obs_ns,
                ),
                frames=es_frames,
                robot_state=r_state,
                mask_hints=tuple(mask_hints),
                expected_cursor=expected_cursor,
                transaction_id=transaction_id,
            )
        )
        cur = self._record_cursor(res) or self.latest_cursor
        if cur is not None:
            self._latest_ingest_cursor = cur
            self._ephemeral_since_ingest = False
            res.setdefault("cursor", cur)
            res.setdefault("scene_cursor", cur)
        raw_st = str(res.get("status") or "")
        is_ok = raw_st in ("ok", "merged") or bool(res.get("ok"))
        res["ok"] = is_ok
        res["decision"] = "merged" if is_ok else (raw_st or "error")
        res["status"] = "ok" if is_ok else (raw_st or "error")
        res.setdefault("source", self.source_tag)
        return res

    def clear_region_observation(
        self,
        region_id: str,
        *,
        expected_cursor: Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> dict[str, Any]:
        """Clear persistent merged interior memory for a registered receptacle/region."""
        if not self._available:
            return {"ok": False, "status": "unavailable", "decision": "unavailable", "reason": "evidencescene_unavailable"}
        from evidencescene import RegionClearParams  # type: ignore[import-not-found]

        res = _unpack_receipt_dict(
            self._scene.writer.update_region_memory(
                RegionClearParams(region_id=str(region_id)),
                expected_cursor=expected_cursor,
                transaction_id=transaction_id,
            )
        )
        cur = self._record_cursor(res) or self.latest_cursor
        if cur is not None:
            self._latest_ingest_cursor = cur
            self._ephemeral_since_ingest = False
            res.setdefault("cursor", cur)
            res.setdefault("scene_cursor", cur)
        raw_st = str(res.get("status") or "")
        is_ok = raw_st in ("ok", "cleared") or bool(res.get("ok"))
        res["ok"] = is_ok
        res["decision"] = "cleared" if is_ok else (raw_st or "error")
        res["status"] = "ok" if is_ok else (raw_st or "error")
        res.setdefault("source", self.source_tag)
        return res

    def verify_receptacle_stability(
        self,
        region_id: str | None = None,
        *,
        entity_id: str | None = None,
        robot_link_capsules_world: Sequence[Mapping[str, Any]] | None = None,
        mask_bool_hw: Any | None = None,
        camera_id: str | None = None,
        mask_hints: Sequence[Any] = (),
        displacement_threshold_m: float = 0.020,
        min_visible_envelope_fraction: float = 0.65,
        min_extent_consistency_ratio: float = 0.72,
        cursor: Mapping[str, Any] | None = None,
        expected_cursor: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Distinguish genuine rigid receptacle displacement from robot-link occlusion (`StabilityCheck`)."""
        if not self._available or not self._has_ingested:
            return {"status": "unavailable", "decision": "unavailable", "reason": "evidencescene_not_ingested"}
        from evidencescene import StabilityCheck  # type: ignore[import-not-found]

        with self._ephemeral_robot_capsules(robot_link_capsules_world, cursor) as q_cur:
            out = _unpack_receipt_dict(
                self._scene.queries.verify(
                    StabilityCheck(
                        region_id=None if region_id is None else str(region_id),
                        entity_id=None if entity_id is None else str(entity_id),
                        camera_id=None if camera_id is None else str(camera_id),
                        displacement_threshold_m=float(displacement_threshold_m),
                        min_visible_envelope_fraction=float(min_visible_envelope_fraction),
                        min_extent_consistency_ratio=float(min_extent_consistency_ratio),
                    ),
                    mask_bool_hw=None if mask_bool_hw is None else np.asarray(mask_bool_hw, dtype=np.bool_),
                    mask_hints=tuple(mask_hints),
                    robot_id=self._robot_id,
                    at_cursor=q_cur,
                    expected_cursor=expected_cursor,
                )
            )
        out.setdefault("status", "ok")
        return self._query_receipt(out)


    def propose_drop_slots(
        self,
        region_id: str,
        *,
        item_footprint_xy_m: Sequence[float] | None = None,
        item_yaw_rad: float | None = None,
        item_entity_id: str | None = None,
        max_slots: int = 4,
        min_wall_margin_m: float = 0.015,
        min_clearance_m: float = 0.02,
        allow_stable_stacking: bool = False,
        max_stack_height_m: float | None = None,
        packing_mode: str = "balanced",
        allow_tight_fallback: bool = False,
        use_merged_region_memory: bool = True,
        robot_link_capsules_world: Sequence[Mapping[str, Any]] | None = None,
        reachable_xy_bounds_m: Sequence[float] | None = None,
        reachable_circles_xy_m: Sequence[Mapping[str, Any]] | None = None,
        effector_id: str = "default",
        cursor: Mapping[str, Any] | None = None,
        expected_cursor: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Propose ranked collision-free interior drop slots via ES v0.13 `propose_drop_slots`."""
        if not self._available or not self._has_ingested:
            return {"status": "unavailable", "decision": "unavailable", "reason": "evidencescene_not_ingested"}
        from evidencescene import DropSlotQueryParams  # type: ignore[import-not-found]

        fp_xy = (
            None
            if item_footprint_xy_m is None
            else (float(item_footprint_xy_m[0]), float(item_footprint_xy_m[1]))
        )
        item_arg: str | tuple[float, float] | None = str(item_entity_id) if item_entity_id else fp_xy
        spec = DropSlotQueryParams(
            region_id=str(region_id),
            item_footprint_xy_m=fp_xy,
            item_entity_id=None if item_entity_id is None else str(item_entity_id),
            item_yaw_rad=None if item_yaw_rad is None else float(item_yaw_rad),
            max_slots=int(max_slots),
            min_wall_margin_m=float(min_wall_margin_m),
            min_clearance_m=float(min_clearance_m),
            allow_stable_stacking=bool(allow_stable_stacking),
            max_stack_height_m=None if max_stack_height_m is None else float(max_stack_height_m),
            packing_mode=str(packing_mode or "balanced"),
            allow_tight_fallback=bool(allow_tight_fallback),
            reachable_xy_bounds_m=(
                None
                if reachable_xy_bounds_m is None
                else (
                    float(reachable_xy_bounds_m[0]),
                    float(reachable_xy_bounds_m[1]),
                    float(reachable_xy_bounds_m[2]),
                    float(reachable_xy_bounds_m[3]),
                )
            ),
            reachable_circles_xy_m=(
                None if reachable_circles_xy_m is None else tuple(dict(c) for c in reachable_circles_xy_m)
            ),
        )
        with self._ephemeral_robot_capsules(robot_link_capsules_world, cursor) as q_cur:
            out = _unpack_receipt_dict(
                self._scene.queries.propose_drop_slots(
                    str(region_id), item=item_arg, spec=spec, robot_id=self._robot_id, effector_id=str(effector_id or "default"),
                    at_cursor=q_cur, expected_cursor=expected_cursor,
                )
            )
            metrics_out = dict(out.get("metrics") or {})
            metrics_out["fixed_yaw_locked"] = item_yaw_rad is not None
            if item_yaw_rad is not None:
                metrics_out["locked_item_yaw_rad"] = round(float(item_yaw_rad), 5)
                if out.get("decision") == "full" and str(out.get("reason") or "") == "item_footprint_exceeds_receptacle_interior":
                    from dataclasses import replace as _dc_replace
                    probe = _unpack_receipt_dict(
                        self._scene.queries.propose_drop_slots(
                            str(region_id), item=item_arg, spec=_dc_replace(spec, item_yaw_rad=None),
                            robot_id=self._robot_id, effector_id=str(effector_id or "default"), at_cursor=q_cur, expected_cursor=expected_cursor,
                        )
                    )
                    metrics_out["fits_with_searched_yaw"] = bool(probe.get("slots"))
                    out["reason"] = "item_footprint_exceeds_receptacle_interior_at_fixed_yaw"
            out["metrics"] = metrics_out
        out.setdefault("status", "ok")
        out.setdefault("missing_evidence", [])
        out.setdefault("supporting_observations", [])
        out.setdefault("visible_cavity_fraction", (out.get("metrics") or {}).get("visible_cavity_fraction"))
        out["hardware_approval"] = None
        out.setdefault("contract_version", "es.v0.13")
        out.setdefault("protocol_version", "es.service.v2")
        return self._query_receipt(out)


    def verify_relocation(
        self, entity_id: str, *, region_id: str | None = None, target_xyz_m: Sequence[float] | None = None,
        before_cursor: Mapping[str, Any] | None = None, before_turn: int | None = None, after_turn: int | None = None,
        min_added_volume_cm3: float = 3.0, allow_cross_id_association: bool = True, use_merged_region_memory: bool = True,
        robot_link_capsules_world: Sequence[Mapping[str, Any]] | None = None, cursor: Mapping[str, Any] | None = None,
        expected_cursor: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Verify whole-cavity volumetric relocation (`RelocationCheck`, fail-closed)."""
        if not self._available or not self._has_ingested:
            return {"status": "unavailable", "decision": "unavailable", "reason": "evidencescene_not_ingested"}
        from evidencescene import RelocationCheck  # type: ignore[import-not-found]
        b_cur = self._resolve_cursor(cursor=before_cursor, turn=before_turn) if (before_cursor is not None or before_turn is not None) else None
        a_cur = self._resolve_cursor(cursor=cursor, turn=after_turn) if (cursor is not None or after_turn is not None) else None
        try:
            out = _unpack_receipt_dict(self._scene.queries.verify(RelocationCheck(
                entity_id=str(entity_id), region_id=None if region_id is None else str(region_id),
                target_xyz_m=None if target_xyz_m is None else (float(target_xyz_m[0]), float(target_xyz_m[1]), float(target_xyz_m[2])),
                before_cursor=b_cur, min_added_volume_cm3=float(min_added_volume_cm3), allow_cross_id_association=bool(allow_cross_id_association),
            ), robot_id=self._robot_id, at_cursor=a_cur, expected_cursor=expected_cursor))
        except Exception as exc:
            if self._is_cursor_evicted_error(exc): return self._evicted_cursor_verdict(exc, before_cursor=b_cur, after_cursor=a_cur)
            if _is_domain_not_found(exc):
                # A policy-visible tri-state query must answer `unknown`, never fail the RPC: an unresolvable entity
                # or region is a legitimate negative observation, not a transport fault.
                return self._query_receipt({"status": "unknown", "decision": "unknown", "unknown_cause": "entity_or_region_not_found",
                                            "reason": f"{type(exc).__name__}: {exc}"[:200], "entity_id": str(entity_id), "region_id": region_id,
                                            "hardware_approval": None, "cursor": a_cur, "scene_cursor": a_cur, "source": self.source_tag})
            raise
        for k, v in (
            ("entity_id", str(entity_id)), ("region_id", region_id), ("matched_entity_id", None), ("matched_centroid_xyz_m", None),
            ("added_volume_cm3", None), ("cross_id_associated", bool(out.get("cross_id_associated", False))),
            ("visible_cavity_fraction", (out.get("metrics") or {}).get("visible_cavity_fraction")), ("before_cursor", b_cur),
            ("missing_evidence", []), ("supporting_observations", []),
            ("contract_version", "es.v0.13"), ("protocol_version", "es.service.v2"), ("status", "ok"),
        ):
            out.setdefault(k, v)
        out["hardware_approval"] = None
        return self._query_receipt(out, fallback_cursor=a_cur)

    def mark_entity_relocated(
        self, entity_id: str, world_xyz_m: Sequence[float] | None = None, *, camera_id: str | None = None,
        pixel_uv: tuple[int, int] | None = None, cursor: Mapping[str, Any] | None = None, station_xyyaw: Sequence[float] | None = None,
        verify: bool = True, region_id: str | None = None, before_cursor: Mapping[str, Any] | None = None, before_turn: int | None = None,
        whole_cavity_verify: bool = False, min_added_volume_cm3: float = 3.0,
        robot_link_capsules_world: Sequence[Mapping[str, Any]] | None = None, transaction_id: str | None = None,
    ) -> dict[str, Any]:
        if not self._available: return {"status": "unavailable", "decision": "unavailable", "reason": "evidencescene_unavailable"}
        from evidencescene import RelocateEntity  # type: ignore[import-not-found]
        b_cur = self._resolve_cursor(cursor=before_cursor, turn=before_turn) if (before_cursor is not None or before_turn is not None) else None
        try:
            res = _unpack_receipt_dict(self._scene.writer.update_entity(str(entity_id), RelocateEntity(
                world_xyz_m=None if world_xyz_m is None else (float(world_xyz_m[0]), float(world_xyz_m[1]), float(world_xyz_m[2])),
                camera_id=camera_id, pixel_uv=pixel_uv,
                station_xyyaw=None if station_xyyaw is None else (float(station_xyyaw[0]), float(station_xyyaw[1]), float(station_xyyaw[2])),
                verify=bool(verify), region_id=None if region_id is None else str(region_id),
                whole_cavity_verify=bool(whole_cavity_verify), min_added_volume_cm3=float(min_added_volume_cm3), robot_id=self._robot_id,
            ), before_cursor=b_cur, at_cursor=cursor, transaction_id=transaction_id))
        except Exception as exc:
            if self._is_cursor_evicted_error(exc): return self._evicted_cursor_verdict(exc, before_cursor=b_cur, after_cursor=cursor)
            raise
        cur = self._record_cursor(res) or self.latest_cursor
        out: dict[str, Any] = {"status": "ok", "record": _to_json_value(res.get("lifecycle") or res), "cursor": cur, "scene_cursor": cur, "source": self.source_tag}
        if "relocation_verdict" in res: out["relocation_verdict"] = _to_json_value(res.get("relocation_verdict"))
        return out

    def verify_containment(
        self, entity_id: str, *, region_id: str, cursor: Mapping[str, Any] | None = None,
        compare_against_cursor: Mapping[str, Any] | None = None, require_post_baseline: bool = True,
    ) -> dict[str, Any]:
        if not self._available: return {"status": "unavailable", "decision": "unavailable", "reason": "evidencescene_unavailable"}
        from evidencescene import ContainmentCheck  # type: ignore[import-not-found]
        return self._query_receipt(_unpack_receipt_dict(self._scene.queries.verify(ContainmentCheck(
            entity_id=str(entity_id), region_id=str(region_id), compare_against_cursor=compare_against_cursor, require_post_baseline=bool(require_post_baseline),
        ), robot_id=self._robot_id, at_cursor=cursor)))


    def verify_grasp_retention(
        self,
        entity_id: str,
        *,
        reference_id: str,
        reference_pose_xyz_m: tuple[float, float, float] | None = None,
        region_id: str | None = None,
        cursor: Mapping[str, Any] | None = None,
        compare_against_cursor: Mapping[str, Any] | None = None,
        require_observed_comotion: bool = False,
    ) -> dict[str, Any]:
        if not self._available:
            return {"status": "unavailable", "decision": "unavailable", "reason": "evidencescene_unavailable"}
        from evidencescene import GraspRetentionCheck  # type: ignore[import-not-found]

        options = {}
        if require_observed_comotion:
            from evidencescene import EffectorState
            if ("require_observed_comotion" not in (_supported_kwarg_names(GraspRetentionCheck) or ())
                    or "pose_observed" not in (_supported_kwarg_names(EffectorState) or ())):
                return {"status": "unknown", "reason": "observed_comotion_verifier_unavailable"}
            options["require_observed_comotion"] = True
        check = GraspRetentionCheck(
            entity_id=str(entity_id), reference_id=str(reference_id), reference_pose_xyz_m=reference_pose_xyz_m,
            region_id=region_id, compare_against_cursor=compare_against_cursor, **options,
        )
        out = _unpack_receipt_dict(self._scene.queries.verify(
            check, robot_id=self._robot_id, at_cursor=cursor, **({"effector_id": reference_id} if require_observed_comotion else {}),
        ))
        if (require_observed_comotion and out.get("status") in ("yes", "no")
                and (out.get("metrics") or {}).get("observed_comotion") not in ("yes", "no")):
            # Older remote services can accept a newer client's request while dropping its strict flag.
            return {"status": "unknown", "reason": "observed_comotion_evidence_missing", "cursor": out.get("cursor")}
        return self._query_receipt(out)


    def verify_separation(self, entity_id: str, *, reference_id: str, reference_pose_xyz_m: tuple[float, float, float] | None = None, region_id: str | None = None, cursor: Mapping[str, Any] | None = None, compare_against_cursor: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if not self._available:
            return {"status": "unavailable", "decision": "unavailable", "reason": "evidencescene_unavailable"}
        from evidencescene import SeparationCheck  # type: ignore[import-not-found]
        out = _unpack_receipt_dict(self._scene.queries.verify(SeparationCheck(entity_id=str(entity_id), reference_id=str(reference_id), reference_pose_xyz_m=reference_pose_xyz_m, region_id=region_id, compare_against_cursor=compare_against_cursor), robot_id=self._robot_id, at_cursor=cursor))
        return self._query_receipt(out)


    def query_entity_affordances(
        self, entity_id: str, *, intent: str | None = None, contact_mode: str | None = None,
        keep_upright: bool | None = None, max_tilt_rad: float | None = None, max_candidates: int = 8,
        effector_id: str = "default", prior_label_or_spec_id: str | None = None, avoid_parts: Sequence[str] = (),
        cursor: Mapping[str, Any] | None = None, expected_cursor: Mapping[str, Any] | None = None,
        seed_world_xyz_m: tuple[float, float, float] | None = None, max_jaw_width_m: float | None = None,
        finger_thickness_m: float = 0.015, min_grasp_depth_m: float = 0.012, check_neighbor_clearance: bool = True,
        use_merged_region_memory: bool = True, parallax_correction: bool = True,
        robot_link_capsules_world: Sequence[Mapping[str, Any]] | None = None, base_xy_m: Sequence[float] | None = None,
        r_vertical_max_m: float | None = None, preferred_reach_range_m: Sequence[float] | None = None,
        max_approach_tilt_rad: float = 0.0, open_jaw_span_m: float | None = None, finger_pad_length_m: float = 0.045,
        wrist_to_tcp_m: float = 0.125, tool_capsules_local: Sequence[Any] = (),
        entity_mask_by_camera: Mapping[str, np.ndarray] | None = None, mask_hints: Sequence[Any] = (),
        entity_obb: Any | None = None, support_plane_z_m: float | None = None,
    ) -> dict[str, Any]:
        if not self._available:
            return {"status": "unavailable", "decision": "unavailable", "reason": "evidencescene_unavailable"}
        from evidencescene import GripperSpec, ReachCapabilitySpec  # type: ignore[import-not-found]
        from evidencescene.protocol.requests import ContactProposalParams  # type: ignore[import-not-found]

        mapped_mode, mapped_upright = _map_intent_to_contact_mode(contact_mode or intent)
        eff_upright = mapped_upright if keep_upright is None else bool(keep_upright)
        eff_tilt = float(max_tilt_rad) if max_tilt_rad is not None else (float(max_approach_tilt_rad) if float(max_approach_tilt_rad) > 0.0 else None)
        tool_caps = tuple(_coerce_capsule_dict(c) for c in tool_capsules_local) if tool_capsules_local else ()
        g_override: Any = None
        # When the authoritative RobotSpec is registered, perception must certify against THAT geometry
        # (`gripper_geometry_source = robot_spec`). A caller override would silently certify candidates for a
        # gripper the robot does not have; it stays only as a fallback when nothing is registered.
        _registered = bool(getattr(self, "_robot_spec_registered", False))
        if not _registered and (max_jaw_width_m is not None or open_jaw_span_m is not None or tool_caps):
            g_override = GripperSpec(
                max_jaw_width_m=None if max_jaw_width_m is None else float(max_jaw_width_m),
                open_jaw_span_m=None if open_jaw_span_m is None else float(open_jaw_span_m),
                finger_thickness_m=float(finger_thickness_m), finger_pad_length_m=float(finger_pad_length_m),
                min_grasp_depth_m=float(min_grasp_depth_m), wrist_to_tcp_m=float(wrist_to_tcp_m),
                tool_capsules_local=tool_caps,
            )
        r_override: Any = None
        if base_xy_m is not None or r_vertical_max_m is not None or preferred_reach_range_m is not None:
            r_override = ReachCapabilitySpec(
                base_xy_m=None if base_xy_m is None else (float(base_xy_m[0]), float(base_xy_m[1])),
                r_vertical_max_m=None if r_vertical_max_m is None else float(r_vertical_max_m),
                preferred_reach_range_m=None if preferred_reach_range_m is None else (float(preferred_reach_range_m[0]), float(preferred_reach_range_m[1])),
                max_approach_tilt_rad=float(max_approach_tilt_rad),
                open_jaw_span_m=None if open_jaw_span_m is None else float(open_jaw_span_m),
                finger_pad_length_m=float(finger_pad_length_m), wrist_to_tcp_m=float(wrist_to_tcp_m),
            )
        eff_cursor = getattr(self, "_latest_ingest_cursor", None) if (cursor is None and getattr(self, "_ephemeral_since_ingest", False)) else cursor
        with self._ephemeral_robot_capsules(robot_link_capsules_world, eff_cursor) as q_cur:
            spec = ContactProposalParams(
                contact_mode=mapped_mode, keep_upright=eff_upright, max_tilt_rad=eff_tilt,
                max_candidates=max(1, int(max_candidates)), robot_id=self._robot_id, effector_id=str(effector_id or "default"),
                gripper_override=g_override, reach_override=r_override, include_grasp_geometry=True,
                seed_world_xyz_m=None if seed_world_xyz_m is None else tuple(float(v) for v in seed_world_xyz_m),
                entity_obb=entity_obb, support_plane_z_m=None if support_plane_z_m is None else float(support_plane_z_m),
                avoid_parts=tuple(str(p) for p in avoid_parts), entity_mask_by_camera=entity_mask_by_camera, mask_hints=tuple(mask_hints),
            )
            try:
                out = _unpack_receipt_dict(self._scene.queries.propose_contacts(str(entity_id), spec, at_cursor=q_cur, expected_cursor=expected_cursor))
            except Exception as exc:  # noqa: BLE001 - a policy-visible tri-state query must answer, never crash
                return {"status": "unknown", "decision": "unknown", "unknown_cause": "perception_backend_error",
                        "reason": f"{type(exc).__name__}: {exc}"[:240], "backend_error": True,
                        "entity_id": str(entity_id), "candidates": [], "candidate_count": 0,
                        "cursor": self.latest_cursor, "scene_cursor": self.latest_cursor, "source": self.source_tag}
        cands = list(out.get("candidates") or ())
        out["candidates"] = cands
        out["proposals"] = cands
        out["best_proposal"] = out.get("best_candidate")
        out["intent"] = str(intent or mapped_mode)
        canon_intent = (
            "grasp_rim"
            if mapped_mode == "rim_pinch"
            else ("grasp_handle" if mapped_mode == "handle_wrap" else ("transport" if eff_upright else "grasp"))
        )
        if isinstance(out.get("metrics"), dict):
            out["metrics"].setdefault("canonical_intent", canon_intent)
            out["metrics"].setdefault("intent", str(intent or mapped_mode))
        out["grasp_frame_convention"] = "plus_z_approach_plus_x_jaw"
        return self._spatial_query_receipt(out)


    def _spatial_query_receipt(self, out: dict[str, Any]) -> dict[str, Any]:
        out.setdefault("supporting_observations", [])
        out.setdefault("decision_clock_id", self.clock_id)
        out.setdefault("decision_ns", None)
        out.setdefault("contract_version", "es.v0.13")
        out.setdefault("protocol_version", "es.service.v2")
        return self._query_receipt(out)

    def find_free_space(
        self,
        region_id: str,
        *,
        direction: str | None = None,
        cursor: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if not self._available:
            return {"status": "unavailable", "decision": "unavailable", "reason": "evidencescene_unavailable"}
        from evidencescene import DropSlotQueryParams  # type: ignore[import-not-found]

        spec = DropSlotQueryParams(
            region_id=str(region_id),
            direction=None if direction is None else str(direction),
            include_free_space=True,
        )
        out = _unpack_receipt_dict(
            self._scene.queries.propose_drop_slots(str(region_id), spec=spec, robot_id=self._robot_id, at_cursor=cursor)
        )
        fs = out.get("free_space") if isinstance(out.get("free_space"), Mapping) else {}
        merged = {**dict(fs), **out}
        cur = _cursor_to_dict(merged.get("cursor")) or self.latest_cursor
        if cur is not None:
            merged.setdefault("cursor", cur)
            merged.setdefault("scene_cursor", cur)
        merged.setdefault("source", self.source_tag)
        return merged


    def register_prismatic(self, fixture_id: str, *, camera_id: str = "main", pixel_uv: Sequence[int] = (0, 0), pull_normal_xy: Sequence[float] = (1.0, 0.0), baseline_state: str = "closed", cursor: Mapping[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        if not self._available:
            return {"status": "unavailable", "decision": "unavailable", "reason": "evidencescene_unavailable"}
        from evidencescene import PrismaticFixtureSpec  # type: ignore[import-not-found]
        res = _unpack_receipt_dict(self._scene.writer.upsert_fixture(
            PrismaticFixtureSpec(fixture_id=str(fixture_id), camera_id=str(camera_id), pixel_uv=(int(pixel_uv[0]), int(pixel_uv[1])), pull_normal_xy=(float(pull_normal_xy[0]), float(pull_normal_xy[1])), baseline_state=str(baseline_state)),
            at_cursor=cursor, transaction_id=kwargs.get("transaction_id"),
        ))
        cur, ok = self._record_cursor(res) or self.latest_cursor, res.get("status") in ("ok", "registered")
        return {"status": "ok" if ok else "unknown", "decision": "registered" if ok else "unknown", "fixture_id": str(fixture_id), "cursor": cur, "scene_cursor": cur, "source": self.source_tag}

    def query_articulation(self, fixture_id: str, *, kind: str = "auto", hinge_xyz_m: Sequence[float] | None = None, axis_xyz: Sequence[float] | None = None, before_cursor: Mapping[str, Any] | None = None, cursor: Mapping[str, Any] | None = None, expected_cursor: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Unified read-only articulation query (`auto | revolute | prismatic`) via ES v0.13."""
        if not self._available:
            return {"status": "unavailable", "decision": "unavailable", "reason": "evidencescene_unavailable"}
        from evidencescene.protocol.requests import ArticulationQueryParams  # type: ignore[import-not-found]
        spec = ArticulationQueryParams(
            kind=str(kind or "auto"),
            hinge_xyz_m=None if hinge_xyz_m is None else tuple(float(v) for v in hinge_xyz_m[:3]),
            axis_xyz=None if axis_xyz is None else tuple(float(v) for v in axis_xyz[:3]),
            before_cursor=before_cursor, robot_id=self._robot_id,
        )
        out = _unpack_receipt_dict(self._scene.queries.query_articulation(str(fixture_id), spec, at_cursor=cursor, expected_cursor=expected_cursor))
        out.setdefault("panel_point_xyz_m", out.get("contact_xyz_m"))
        out.setdefault("swing_approach_xyz_m", out.get("approach_xyz_m"))
        return self._spatial_query_receipt(out)

    def assess_prismatic(self, fixture_id: str, *, cursor: Mapping[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        return self.query_articulation(fixture_id, kind="prismatic", axis_xyz=kwargs.get("axis_xyz"), before_cursor=kwargs.get("before_cursor"), cursor=cursor)

    def register_revolute(self, fixture_id: str, *, camera_id: str = "main", pixel_uv: Sequence[int] = (0, 0), panel_pixel_uv: Sequence[int] | None = None, hinge_xyz_m: Sequence[float] = (0.0, 0.0, 0.0), hinge_axis: str = "z", baseline_state: str = "closed", cursor: Mapping[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        if not self._available:
            return {"status": "unavailable", "decision": "unavailable", "reason": "evidencescene_unavailable"}
        from evidencescene import RevoluteFixtureSpec  # type: ignore[import-not-found]
        eff_uv = panel_pixel_uv if panel_pixel_uv is not None else pixel_uv
        res = _unpack_receipt_dict(self._scene.writer.upsert_fixture(
            RevoluteFixtureSpec(fixture_id=str(fixture_id), camera_id=str(camera_id), pixel_uv=(int(eff_uv[0]), int(eff_uv[1])), hinge_xyz_m=(float(hinge_xyz_m[0]), float(hinge_xyz_m[1]), float(hinge_xyz_m[2])), hinge_axis=str(hinge_axis), baseline_state=str(baseline_state)),
            at_cursor=cursor, transaction_id=kwargs.get("transaction_id"),
        ))
        cur, ok = self._record_cursor(res) or self.latest_cursor, res.get("status") in ("ok", "registered")
        return {"status": "ok" if ok else "unknown", "decision": "registered" if ok else "unknown", "fixture_id": str(fixture_id), "cursor": cur, "scene_cursor": cur, "source": self.source_tag}

    def reanchor_revolute_fixture(self, fixture_id: str, *, hinge_xyz_m: Sequence[float] | None = None, camera_id: str | None = None, panel_pixel_uv: Sequence[int] | None = None, panel_xyz_m: Sequence[float] | None = None, closed_panel_normal_xyz: Sequence[float] | None = None, hinge_axis: str | None = None, baseline_state: str | None = None, preserve_baseline_state: bool = True, cursor: Mapping[str, Any] | None = None, expected_cursor: Mapping[str, Any] | None = None, transaction_id: str | None = None) -> dict[str, Any]:
        """Re-anchor a registered revolute fixture via ES v0.13 `upsert_fixture(ReanchorFixtureSpec)`."""
        if not self._available:
            return {"status": "unavailable", "decision": "unavailable", "reason": "evidencescene_unavailable"}
        from evidencescene import ReanchorFixtureSpec  # type: ignore[import-not-found]
        res = _unpack_receipt_dict(self._scene.writer.upsert_fixture(
            ReanchorFixtureSpec(
                fixture_id=str(fixture_id),
                hinge_xyz_m=None if hinge_xyz_m is None else (float(hinge_xyz_m[0]), float(hinge_xyz_m[1]), float(hinge_xyz_m[2])),
                camera_id=None if camera_id is None else str(camera_id),
                panel_pixel_uv=None if panel_pixel_uv is None else (int(panel_pixel_uv[0]), int(panel_pixel_uv[1])),
                panel_xyz_m=None if panel_xyz_m is None else (float(panel_xyz_m[0]), float(panel_xyz_m[1]), float(panel_xyz_m[2])),
                closed_panel_normal_xyz=None if closed_panel_normal_xyz is None else (float(closed_panel_normal_xyz[0]), float(closed_panel_normal_xyz[1]), float(closed_panel_normal_xyz[2])),
                hinge_axis=hinge_axis, baseline_state=baseline_state, preserve_baseline_state=bool(preserve_baseline_state),
            ),
            at_cursor=cursor, expected_cursor=expected_cursor, transaction_id=transaction_id,
        ))
        if (cur := self._record_cursor(res) or self.latest_cursor) is not None:
            self._latest_ingest_cursor, self._ephemeral_since_ingest = cur, False
            res.setdefault("cursor", cur); res.setdefault("scene_cursor", cur)
        res.setdefault("status", "ok" if res.get("reanchored", True) else "unknown")
        res.setdefault("fixture_id", str(fixture_id)); res.setdefault("source", self.source_tag)
        return res

    def assess_revolute(self, fixture_id: str, *, robot_link_capsules_world: Sequence[Mapping[str, Any]] | None = None, cursor: Mapping[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        return self.query_articulation(fixture_id, kind=str(kwargs.get("kind") or "revolute"), hinge_xyz_m=kwargs.get("hinge_xyz_m"), axis_xyz=kwargs.get("axis_xyz"), before_cursor=kwargs.get("before_cursor"), cursor=cursor)

    def query_pixels(self, queries: Sequence[Mapping[str, Any]], *, cursor: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Backproject calibrated 2D camera pixels into 3D world coords & PCA surface normals."""
        if not self._available:
            return {"status": "unavailable", "reason": "evidencescene_unavailable", "results": [], "valid_count": 0, "query_count": 0}
        norm_queries: list[dict[str, Any]] = []
        for idx, raw_q in enumerate(queries or ()):
            if not isinstance(raw_q, Mapping):
                return {"status": "invalid_query", "decision": "unknown", "reason": f"query[{idx}]_not_mapping", "results": [], "valid_count": 0, "query_count": len(queries or ()), "cursor": self.latest_cursor, "source": self.source_tag}
            cam_val = str(raw_q.get("camera_id") or raw_q.get("camera") or "").strip()
            uv_pair = raw_q.get("uv") or raw_q.get("pixel_uv")
            u_val = raw_q.get("u", uv_pair[0] if isinstance(uv_pair, Sequence) and len(uv_pair) >= 2 else None)
            v_val = raw_q.get("v", uv_pair[1] if isinstance(uv_pair, Sequence) and len(uv_pair) >= 2 else None)
            if not cam_val or u_val is None or v_val is None:
                return {"status": "invalid_query", "decision": "unknown", "reason": f"query[{idx}]_missing_camera_id_or_uv", "results": [], "valid_count": 0, "query_count": len(queries or ()), "cursor": self.latest_cursor, "source": self.source_tag}
            norm_queries.append({**{k: v for k, v in raw_q.items() if k not in ("camera", "uv", "pixel_uv")}, "camera_id": cam_val, "u": float(u_val), "v": float(v_val)})
        out = _unpack_receipt_dict(self._scene.queries.query_pixels(norm_queries, at_cursor=cursor))
        if (cur := _cursor_to_dict(out.get("cursor")) or self.latest_cursor) is not None:
            out.setdefault("cursor", cur)
        out.setdefault("reason", "")
        out.setdefault("status", "ok")
        out.setdefault("source", self.source_tag)
        return out

    def observe_roi(self, *, camera: str | None = None, camera_id: str | None = None, bbox_px: Sequence[float] | None = None, zoom: float = 2.0, include_rgb_crop: bool = False, reference_rgb_patch: Any | None = None, reference_lab: Sequence[float] | None = None, read_symbols: bool = False, max_keypoints: int = 12, cursor: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Cursor-pinned calibrated ROI inspection (`SceneQueries.observe_roi`, ES v0.13+)."""
        cam = str(camera_id or camera or "").strip()
        if not self._available or not self._has_ingested or not cam:
            return {"status": "unavailable", "reason": "evidencescene_not_ingested_or_missing_camera", "camera": cam, "camera_id": cam, "bbox_px": list(bbox_px) if bbox_px is not None else [], "observability": "unknown", "mean_lab": None, "dominant_color": "unknown", "surface_keypoints_2d": [], "surface_keypoints_3d_m": [], "keypoints_status": "unknown", "cursor": self.latest_cursor, "source": self.source_tag}
        q_kwargs = _filter_supported_kwargs(self._scene.queries.observe_roi, {"bbox_px": bbox_px, "zoom": float(zoom), "include_rgb_crop": bool(include_rgb_crop), "reference_rgb_patch": reference_rgb_patch, "reference_lab": reference_lab, "read_symbols": bool(read_symbols), "max_keypoints": int(max_keypoints), "at_cursor": cursor})
        out = _unpack_receipt_dict(self._scene.queries.observe_roi(cam, **q_kwargs))
        if (cur := _cursor_to_dict(out.get("cursor")) or self.latest_cursor) is not None: out.setdefault("cursor", cur)
        out.setdefault("camera", out.get("camera_id") or cam); out.setdefault("reason", ""); out.setdefault("source", self.source_tag)
        if not include_rgb_crop: out.pop("rgb_png_b64", None)
        return out

    # ---- Semantic claims and enumerations on a cursor-pinned snapshot (EvidenceScene Snapshot.evaluate / find) ----

    def _semantic_snapshot(self, cursor: Mapping[str, Any] | None = None) -> Any:
        """Cursor-pinned Snapshot handle through the public wrapper.

        `Scene` accepts our existing SceneHandle and reuses the same store and cursor, so no private handle class
        and no private query callable is needed.
        """
        from evidencescene import Scene  # type: ignore[import-not-found]

        return Scene(self._scene).snapshot(cursor)

    def _semantic_refs(self, spec: Mapping[str, Any], *, snap: Any) -> dict[str, Any]:
        """Build the closed reference objects a predicate needs from the snapshot's own scene and epoch."""
        from evidencescene.protocol.claims import EffectorRef, EntityRef, RegionRef  # type: ignore[import-not-found]

        cur = getattr(snap, "cursor", None)
        scene_id = str(getattr(cur, "scene_id", "") or self.scene_id)
        epoch = int(getattr(cur, "epoch", 0) or 0)
        out: dict[str, Any] = {}
        ent = spec.get("entity_id")
        if ent is not None:
            out["entity"] = EntityRef(scene_id=scene_id, epoch=epoch, entity_id=str(ent))
        eff = spec.get("effector")
        if isinstance(eff, Mapping) and str(eff.get("effector_id") or "").strip():
            out["effector"] = EffectorRef(robot_id=str(eff.get("robot_id") or self._robot_id or "default"),
                                          effector_id=str(eff["effector_id"]))
        reg = spec.get("region_id")
        if reg is not None:
            out["region"] = RegionRef(scene_id=scene_id, epoch=epoch, region_id=str(reg))
        return out

    def _semantic_predicate(self, spec: Mapping[str, Any], *, snap: Any) -> Any:
        """Translate a closed JSON spec into an EvidenceScene predicate object.

        The vocabulary is closed on purpose: a policy may only name a supported predicate and its roles, and any
        other shape is refused with a readable receipt rather than reaching the producer.
        """
        from evidencescene.protocol import claims as C  # type: ignore[import-not-found]

        name = str(spec.get("predicate") or "").strip().lower()
        refs = self._semantic_refs(spec, snap=snap)
        ent = refs.get("entity", C.ENTITY)
        eff = refs.get("effector")
        reg = refs.get("region", C.REGION)
        value = spec.get("value")
        if name == "holds":
            if eff is None:
                raise ValueError("holds requires effector {effector_id, robot_id?}")
            return C.Holds(eff, ent)
        if name == "inside":
            return C.Inside(ent, reg)
        if name == "category":
            return C.Category(ent, C.CATEGORY if value is None else str(value))
        if name == "assigned_name":
            if refs.get("entity") is None:
                raise ValueError("assigned_name requires a closed entity_id")
            return C.AssignedName(refs["entity"], C.NAME if value is None else str(value))
        if name == "present":
            return C.Present(ent)
        if name == "retained":
            if eff is None or refs.get("entity") is None or not isinstance(spec.get("since"), Mapping):
                raise ValueError("retained requires effector, a closed entity_id and since cursor")
            from evidencescene.spatial_state import SceneCursor  # type: ignore[import-not-found]

            since = spec["since"]
            return C.Retained(eff, refs["entity"], SceneCursor(scene_id=str(since.get("scene_id") or self.scene_id),
                                                              epoch=int(since.get("epoch") or 0),
                                                              revision=int(since.get("revision") or 0)))
        raise ValueError(f"unsupported predicate {name!r}; expected one of holds, inside, category, assigned_name, present, retained")

    def evaluate_claim(self, spec: Mapping[str, Any], *, cursor: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Evaluate a closed proposition on a cursor-pinned snapshot; the tri-state verdict is preserved verbatim."""
        if not self._available:
            return {"status": "unavailable", "decision": "unavailable", "reason": "evidencescene_unavailable", "source": self.source_tag}
        try:
            snap = self._semantic_snapshot(cursor)
            pred = self._semantic_predicate(spec, snap=snap)
            from evidencescene.protocol.claims import Exists  # type: ignore[import-not-found]

            claim = Exists(pred) if bool(spec.get("exists")) else pred
            rec = snap.evaluate(claim)
        except Exception as exc:  # noqa: BLE001 -- an unusable claim is a receipt, never an episode abort
            return {"status": "unknown", "decision": "unknown", "is_unknown": True, "is_supported": False,
                    "is_refuted": False, "reason": f"claim_unusable:{type(exc).__name__}:{str(exc)[:160]}",
                    "source": self.source_tag}
        status = str(getattr(rec, "status", "unknown") or "unknown")
        return {
            # `unknown` is never collapsed into `refuted`: the named predicates are the supported branch points.
            "status": status, "decision": status,
            "is_supported": bool(getattr(rec, "is_supported", status == "supported")),
            "is_refuted": bool(getattr(rec, "is_refuted", status == "refuted")),
            "is_unknown": bool(getattr(rec, "is_unknown", status == "unknown")),
            "reason": str(getattr(rec, "reason", "") or ""),
            "cursor": _cursor_to_dict(getattr(rec, "cursor", None)),
            "scope": _unpack_receipt_dict(getattr(rec, "scope", None)),
            "claim": dict(getattr(rec, "claim", {}) or {}),
            "evidence": [_unpack_receipt_dict(e) for e in (getattr(rec, "evidence", ()) or ())],
            "reobservation_hint": _unpack_receipt_dict(getattr(rec, "reobservation_hint", None)),
            "source": self.source_tag,
        }

    def find_matches(self, spec: Mapping[str, Any], *, cursor: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Enumerate one open role on a snapshot, preserving the complete/partial tagged union.

        A partial result never exposes `matches`, so a known subset cannot be read as the whole domain; a partial
        enumeration with zero known matches stays partial and carries its reason.
        """
        if not self._available:
            return {"status": "unavailable", "decision": "unavailable", "reason": "evidencescene_unavailable", "source": self.source_tag}
        try:
            snap = self._semantic_snapshot(cursor)
            pattern = self._semantic_predicate(spec, snap=snap)
            rec = snap.find(pattern)
        except Exception as exc:  # noqa: BLE001
            return {"status": "unknown", "decision": "unknown", "result_kind": "unavailable",
                    "reason": f"pattern_unusable:{type(exc).__name__}:{str(exc)[:160]}", "source": self.source_tag}
        out: dict[str, Any] = {
            "cursor": _cursor_to_dict(getattr(rec, "cursor", None)),
            "scope": _unpack_receipt_dict(getattr(rec, "scope", None)),
            "evidence": [_unpack_receipt_dict(e) for e in (getattr(rec, "evidence", ()) or ())],
            "source": self.source_tag,
        }
        if bool(getattr(rec, "complete", False)):
            out.update(result_kind="complete", status="complete", decision="complete",
                       matches=[_unpack_receipt_dict(m) for m in (getattr(rec, "matches", ()) or ())])
        else:
            out.update(result_kind="partial", status="partial", decision="partial",
                       known_matches=[_unpack_receipt_dict(m) for m in (getattr(rec, "known_matches", ()) or ())],
                       partial_reason=str(getattr(rec, "partial_reason", "") or ""))
        return out

    def refine_entity_xy_from_overhead_rgb(self, frames: Sequence[CalibratedRGBDFrame | Any], *, mask_hints: Sequence[Any] = (), plane_z_m: float | None = None, region_id: str | None = None, entity_id: str | None = None, dedup_radius_m: float = 0.045, cursor: Mapping[str, Any] | None = None, expected_cursor: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Read-only calibrated RGB-only ray-plane XY refinement with cross-camera deduplication (zero fabricated depth)."""
        if not self._available: return {"status": "unavailable", "decision": "unavailable", "reason": "evidencescene_unavailable"}
        if not frames: return {"status": "unavailable", "decision": "unavailable", "reason": "empty_frame_bundle"}
        # EvidenceScene exposes this read as `query_pixels(mode="rgb_ray_plane")` (service/_query_dispatch.py
        # dispatches it to RegionOpsMixin.refine_entity_xy_from_overhead_rgb). Importing it from the package root
        # always failed and silently degraded the capability to `unavailable`, so call the real endpoint.
        query_frames, hints = [self._to_es_frame(frame) for frame in frames], []
        for hint in mask_hints:
            if isinstance(hint, Mapping):
                hint = dict(hint)
                if not hint.get("camera_id") and len(query_frames) == 1: hint["camera_id"] = query_frames[0].camera_id
                if not hint.get("entity_id_hint"): hint["entity_id_hint"] = hint.get("entity_id") or hint.get("label")
            hints.append(hint)
        try:
            raw = self._scene.queries.query_pixels((), mode="rgb_ray_plane", frames=query_frames, mask_hints=hints,
                                           plane_z_m=plane_z_m, region_id=region_id, entity_id=entity_id,
                                           dedup_radius_m=dedup_radius_m, at_cursor=cursor, expected_cursor=expected_cursor)
        except Exception as exc:  # noqa: BLE001 -- an unavailable read is a receipt, never an episode abort
            return {"status": "unavailable", "decision": "unavailable", "source": self.source_tag,
                    "reason": f"rgb_ray_plane_client_unavailable:{type(exc).__name__}:{str(exc)[:120]}"}
        out = _unpack_receipt_dict(raw)
        if not isinstance(out, dict):
            return {"status": "unavailable", "decision": "unavailable", "reason": "rgb_ray_plane_receipt_unreadable", "source": self.source_tag}
        # The service envelope carries the verdict in `status` and the projection under `ray_plane`. Flatten the
        # projection so callers keep the stable top-level contract (fabricated_depth, depth_source, entity ids,
        # dedup counts, ...) instead of having to know the envelope shape.
        projection = out.get("ray_plane") if isinstance(out.get("ray_plane"), Mapping) else {}
        decision = str(projection.get("decision") or out.get("status") or out.get("decision") or "")
        out = {**{k: v for k, v in projection.items() if k not in ("status", "decision", "reason", "cursor")}, **out}
        out["decision"] = decision
        out["source"] = self.source_tag
        if out["decision"] == "refined":
            # Caller-supplied RGB is independent of the scene snapshot used for region lookup.
            out.update(status="ok", reason="ok", cursor=None, cursor_bound=False)
        return out
