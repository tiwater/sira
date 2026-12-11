"""ONE canonical SIRA Plane-3 MCP encapsulation host (`SiraCanonicalMcpHost`).

Pure Python stdlib (optional Plane-2 EvidenceScene bridge injected at runtime).
Encapsulates:
  - Plane 1 (`RobotDriver`): closed allowlist of <= 9 task-neutral hardware primitives,
    automatically pruned to match `EmbodimentSpec` capabilities.
  - Plane 2 (`SiraEvidenceSceneBridge`, optional): closed allowlist of <= 12 read-only
    spatial perception services under ONE stable `mcp_tools_sha256` contract.

Strictly enforces AGENTS.md §§2-3: zero composite manipulation macros, zero task-shaped
vision tools, zero camera RGB reads inside actuation handlers, and concise (<= 200 char)
tool descriptions.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .mcp_protocol import McpResourceSpec, McpServer, McpToolSpec
from .robot_driver import ActuatorCommand, ActuatorReceipt, EmbodimentSpec, RawSensorBundle, RobotDriver

CANONICAL_HOST_VERSION = "0.1.0"

ALLOWED_ROBOT_PRIMITIVE_TOOLS: frozenset[str] = frozenset(
    {
        "get_robot_state",
        "preview_motion",
        "move_arms",
        "set_gripper",
        "move_base",
        "set_body",
        "go_home",
        "hold",
        "query_command_status",
    }
)

ALLOWED_EVIDENCESCENE_TOOLS: frozenset[str] = frozenset(
    {
        "es_get_scene_summary",
        "es_query_pixels",
        "es_observe_roi",
        "es_query_affordances",
        "es_register_receptacle",
        "es_propose_drop_slots",
        "es_verify_relocation",
        "es_assess_local_roi_change",
        "es_query_scene_delta",
        "es_check_swept_clearance",
        # Semantic claims and enumerations on a cursor-pinned snapshot (EvidenceScene Snapshot.evaluate / find).
        "es_evaluate_claim",
        "es_find_matches",
        "es_query_articulation",
        "es_query_precision_feature",
    }
)

# ONE canonical spatial-evidence envelope shared by every `es_*` read tool (sira-y98).
_ES_ENVELOPE_PROPERTIES: dict[str, dict[str, Any]] = {
    "status": {"type": "string"},
    "decision": {"type": "string"},
    "cursor": {"type": ["object", "null"]},
    "scene_cursor": {"type": ["object", "null"]},
    "freshness_status": {"type": "string"},
}
_HARDWARE_APPROVAL_SCHEMA: dict[str, Any] = {
    "type": ["boolean", "null"],
    "enum": [False, None],
    "description": "Perception disclaimer only (never true); motion authorization comes from preview_motion.",
}

def _nullable_props(*, nums: str = "", arrays: str = "", strings: str = "", bools: str = "") -> dict[str, Any]:
    """Nullable property groups for closed nested output contracts; prompt discovery and AST checks share them."""
    out = {k: {"type": ["number", "null"]} for k in nums.split()}
    out.update({k: {"type": ["array", "null"]} for k in arrays.split()})
    out.update({k: {"type": ["string", "null"]} for k in strings.split()})
    out.update({k: {"type": ["boolean", "null"]} for k in bools.split()})
    return out


def _nullable_closed_object(properties: Mapping[str, Any]) -> dict[str, Any]:
    """Closed nested object schema (nullable) so prompt discovery and AST key checks see its fields."""
    return {"type": ["object", "null"], "additionalProperties": False, "properties": dict(properties)}


# Nested `es_query_affordances` candidate contract (sira-0pd): the generated policy must see the real
# measured grasp keys (`grasp_pose_4x4`, `pregrasp_pose_4x4`, `jaw_axis_xyz`) instead of guessing
# `grasp_pose`/`pose` from a collapsed `any` field.
_APPROACH_CLEARANCE_SCHEMA: dict[str, Any] = _nullable_closed_object({
    **_nullable_props(
        nums="requested_distance_m max_safe_distance_m",
        arrays="start_xyz_m target_xyz_m first_obstacle_xyz_m missing_evidence supporting_observations",
        strings="candidate_id decision reason unknown_cause decision_clock_id freshness_status",
        bools="camera_repositioning_supported",
    ),
    "hardware_approval": _HARDWARE_APPROVAL_SCHEMA,
    "scene_cursor": {"type": ["object", "null"]}, "metrics": {"type": "object"},
    "reobservation_hint": {"type": ["object", "null"]}, "decision_ns": {"type": ["integer", "null"]},
})
_AFFORDANCE_CANDIDATE_SCHEMA: dict[str, Any] = _nullable_closed_object({
    "approach_clearance": _APPROACH_CLEARANCE_SCHEMA,
    **_nullable_props(
        nums="clearance_m grasp_depth_below_top_m jaw_yaw_rad neighbor_clearance_m pinch_z_m measured_contact_span_m required_jaw_width_m preferred_open_jaw_width_m suggested_open_jaw_width_m score support_clearance_m table_clearance_m top_surface_z_m wall_thickness_m",
        arrays="approach_axis_xyz base_contact_xy_m entity_center_xy_m grasp_offset_from_center_xy_m grasp_pose_4x4 grasp_xyz_m jaw_axis_xyz pregrasp_pose_4x4 pregrasp_xyz_m radial_inward_normal_xyz rim_tangent_xyz safe_top_reference_xyz_m standing_axis_xyz",
        strings="candidate_id affordance_type approach_mode grasp_frame_convention grasp_mode ik_refusal neighbor_clearance_decision reach_mode reason target_part",
        bools="ik_feasible parallax_corrected",
    ),
})
_AFFORDANCE_CANDIDATES_SCHEMA: dict[str, Any] = {"type": "array", "items": _AFFORDANCE_CANDIDATE_SCHEMA}
_GRASP_GEOMETRY_SCHEMA: dict[str, Any] = _nullable_closed_object({
    **_nullable_props(
        nums="grasp_yaw_rad jaw_clearance_m pinch_z_m support_clearance_m table_clearance_m top_surface_z_m refinement_shift_m",
        arrays="grasp_xyz_m pregrasp_xyz_m safe_top_reference_xyz_m standing_axis_xyz base_contact_xy_m missing_evidence supporting_observations",
        strings="entity_id status reach_mode reason decision_clock_id freshness_status protocol_version",
        bools="parallax_corrected",
    ),
    "hardware_approval": _HARDWARE_APPROVAL_SCHEMA,
    "approach_clearance": {"type": ["object", "null"]}, "entity_geometry": {"type": ["object", "null"]},
    "cursor": {"type": ["object", "null"]}, "metrics": {"type": "object"}, "reobservation_hint": {"type": ["object", "null"]},
    "decision_ns": {"type": ["integer", "null"]},
})
_ENTITY_GEOMETRY_SCHEMA: dict[str, Any] = _nullable_closed_object(_nullable_props(
    nums="area_cm2 base_z_m height_m major_length_m minor_width_m point_count principal_axis_yaw_rad support_plane_z_m top_z_m",
    arrays="bounds_xyz_m centroid_xyz_m extents_xyz_m top_centroid_xyz_m standing_axis_xyz base_contact_xy_m raw_seed_xyz_m",
    strings="entity_id", bools="parallax_corrected",
))


def _se2_epoch_transform_4x4(pre_pose: Any, post_pose: Any) -> list[list[float]] | None:
    """`T_new_base_from_old_base` from two measured planar base poses (x, y, yaw); `None` if unmeasured."""
    def _pose(p: Any) -> tuple[float, float, float] | None:
        if not (isinstance(p, Sequence) and not isinstance(p, (str, bytes)) and len(p) >= 3):
            return None
        try:
            x, y, yaw = float(p[0]), float(p[1]), float(p[2])
        except (TypeError, ValueError):
            return None
        return (x, y, yaw) if all(math.isfinite(v) for v in (x, y, yaw)) else None

    old, new = _pose(pre_pose), _pose(post_pose)
    if old is None or new is None:
        return None
    (x0, y0, yaw0), (x1, y1, yaw1) = old, new
    d_yaw, c1, s1 = yaw0 - yaw1, math.cos(yaw1), math.sin(yaw1)
    dx, dy = x0 - x1, y0 - y1
    c, s = math.cos(d_yaw), math.sin(d_yaw)
    return [
        [c, -s, 0.0, c1 * dx + s1 * dy],
        [s, c, 0.0, -s1 * dx + c1 * dy],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _se3_from_orientation(x: float, y: float, z: float, orient: Mapping[str, Any]) -> list[list[float]] | None:
    app = orient.get("approach_axis_xyz")
    if not (isinstance(app, Sequence) and not isinstance(app, (str, bytes)) and len(app) >= 3):
        return None
    zx, zy, zz = float(app[0]), float(app[1]), float(app[2])
    zn = math.sqrt(zx * zx + zy * zy + zz * zz)
    if zn <= 1e-9:
        return None
    zx, zy, zz = zx / zn, zy / zn, zz / zn
    raw_j = orient.get("jaw_open_axis_xyz") or orient.get("jaw_axis_xyz")
    rx, ry, rz = (float(raw_j[0]), float(raw_j[1]), float(raw_j[2])) if (isinstance(raw_j, Sequence) and not isinstance(raw_j, (str, bytes)) and len(raw_j) >= 3) else ((1.0, 0.0, 0.0) if abs(zx) < 0.9 else (0.0, 1.0, 0.0))
    dot = rx * zx + ry * zy + rz * zz
    xx, xy, xz = rx - dot * zx, ry - dot * zy, rz - dot * zz
    xn = math.sqrt(xx * xx + xy * xy + xz * xz)
    if xn <= 1e-9:
        rx, ry, rz = (0.0, 1.0, 0.0) if abs(zy) < 0.9 else (1.0, 0.0, 0.0)
        dot = rx * zx + ry * zy + rz * zz
        xx, xy, xz = rx - dot * zx, ry - dot * zy, rz - dot * zz
        xn = math.sqrt(xx * xx + xy * xy + xz * xz) or 1.0
    xx, xy, xz = xx / xn, xy / xn, xz / xn
    yx, yy, yz = zy * xz - zz * xy, zz * xx - zx * xz, zx * xy - zy * xx
    if (r_val := orient.get("roll_rad")) is not None and abs(float(r_val)) > 1e-9:
        c, s = math.cos(float(r_val)), math.sin(float(r_val))
        xx, xy, xz, yx, yy, yz = c * xx + s * yx, c * xy + s * yy, c * xz + s * yz, -s * xx + c * yx, -s * xy + c * yy, -s * xz + c * yz
    return [[xx, yx, zx, x], [xy, yy, zy, y], [xz, yz, zz, z], [0.0, 0.0, 0.0, 1.0]]


def _quat_wxyz_to_rot_3x3(qw: float, qx: float, qy: float, qz: float) -> list[list[float]] | None:
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n <= 1e-9:
        return None
    w, x, y, z = qw / n, qx / n, qy / n, qz / n
    return [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ]


def _extract_pose_rot_and_yaw(pose: Mapping[str, Any]) -> tuple[list[list[float]] | None, float | None, list[str]]:
    rot: list[list[float]] | None = None
    p4 = pose.get("pose_4x4") or pose.get("se3_4x4")
    r3 = pose.get("rot_3x3")
    q_xyzw, q_wxyz, orient = pose.get("quat_xyzw"), pose.get("quat_wxyz"), pose.get("orientation")
    if isinstance(p4, Sequence) and not isinstance(p4, (str, bytes)) and len(p4) == 4 and all(isinstance(r, Sequence) and len(r) >= 3 for r in p4[:3]):
        rot = [[float(p4[i][0]), float(p4[i][1]), float(p4[i][2])] for i in range(3)]
    elif isinstance(r3, Sequence) and not isinstance(r3, (str, bytes)) and len(r3) == 3 and all(isinstance(r, Sequence) and len(r) == 3 for r in r3):
        rot = [[float(r3[i][0]), float(r3[i][1]), float(r3[i][2])] for i in range(3)]
    elif isinstance(q_xyzw, Sequence) and not isinstance(q_xyzw, (str, bytes)) and len(q_xyzw) == 4:
        rot = _quat_wxyz_to_rot_3x3(float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]))
    elif isinstance(q_wxyz, Sequence) and not isinstance(q_wxyz, (str, bytes)) and len(q_wxyz) == 4:
        rot = _quat_wxyz_to_rot_3x3(float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3]))
    elif isinstance(orient, Mapping) and (m4 := _se3_from_orientation(0.0, 0.0, 0.0, orient)) is not None:
        rot = [r[:3] for r in m4[:3]]
    yaw = float(pose["yaw_rad"]) if pose.get("yaw_rad") is not None else (math.atan2(rot[1][0], rot[0][0]) if rot is not None else None)
    meas = ["xyz_m"] + (["rot_3x3", "yaw_rad"] if rot is not None else (["yaw_rad"] if yaw is not None else []))
    return rot, yaw, meas


def _classify_requested_waypoint_orientation(waypoints: Sequence[Any]) -> str:
    has_yaw = False
    for wp in waypoints:
        if isinstance(wp, Mapping):
            if any(wp.get(k) is not None for k in ("pose_4x4", "se3_4x4", "rot_3x3", "orientation", "quat_xyzw", "quat_wxyz", "pitch_rad", "roll_rad")):
                return "full_so3"
            if wp.get("yaw_rad") is not None:
                has_yaw = True
        elif isinstance(wp, Sequence) and not isinstance(wp, (str, bytes)):
            if len(wp) == 4 and all(isinstance(r, Sequence) and not isinstance(r, (str, bytes)) and len(r) == 4 for r in wp):
                return "full_so3"
            if len(wp) == 4:
                has_yaw = True
    return "planar_yaw" if has_yaw else "xyz_only"


def _yaw_to_se3(x: float, y: float, z: float, yaw: float, base_rot: Sequence[Sequence[float]] | None, base_yaw: float | None) -> list[list[float]]:
    if base_rot is not None:
        c, s = math.cos(yaw - (0.0 if base_yaw is None else float(base_yaw))), math.sin(yaw - (0.0 if base_yaw is None else float(base_yaw)))
        r = [[c * float(base_rot[0][j]) - s * float(base_rot[1][j]) for j in range(3)], [s * float(base_rot[0][j]) + c * float(base_rot[1][j]) for j in range(3)], [float(base_rot[2][j]) for j in range(3)]]
        return [[r[i][0], r[i][1], r[i][2], (x, y, z)[i]] for i in range(3)] + [[0.0, 0.0, 0.0, 1.0]]
    c, s = math.cos(yaw), math.sin(yaw)
    return [[c, -s, 0.0, x], [s, c, 0.0, y], [0.0, 0.0, 1.0, z], [0.0, 0.0, 0.0, 1.0]]


def _normalize_es_waypoints(waypoints: Sequence[Any], *, base_rot: Sequence[Sequence[float]] | None = None, base_yaw: float | None = None) -> list[Any]:
    out: list[Any] = []
    for wp in waypoints:
        if isinstance(wp, Mapping):
            p4 = wp.get("pose_4x4") or wp.get("se3_4x4")
            if isinstance(p4, Sequence) and not isinstance(p4, (str, bytes)) and len(p4) == 4 and all(isinstance(r, Sequence) and not isinstance(r, (str, bytes)) and len(r) == 4 for r in p4):
                out.append([[float(v) for v in r] for r in p4])
                continue
            xyz = wp.get("xyz_m") or wp.get("xyz") or wp.get("position")
            if isinstance(xyz, Sequence) and not isinstance(xyz, (str, bytes)) and len(xyz) >= 3:
                x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
                rot, yaw, _ = _extract_pose_rot_and_yaw(wp)
                if rot is not None:
                    out.append([[rot[i][0], rot[i][1], rot[i][2], (x, y, z)[i]] for i in range(3)] + [[0.0, 0.0, 0.0, 1.0]])
                elif yaw is not None:
                    out.append(_yaw_to_se3(x, y, z, yaw, base_rot, base_yaw))
                else:
                    out.append([x, y, z])
            continue
        if isinstance(wp, Sequence) and not isinstance(wp, (str, bytes)):
            if len(wp) == 4 and all(isinstance(r, Sequence) and not isinstance(r, (str, bytes)) and len(r) == 4 for r in wp):
                out.append([[float(v) for v in r] for r in wp])
            elif len(wp) == 4:
                out.append(_yaw_to_se3(float(wp[0]), float(wp[1]), float(wp[2]), float(wp[3]), base_rot, base_yaw))
            elif len(wp) >= 3:
                out.append([float(wp[0]), float(wp[1]), float(wp[2])])
    return out


def _rotate_cand_about_approach(c_dict: Mapping[str, Any], angle: float) -> dict[str, Any]:
    out, c, s = dict(c_dict), math.cos(angle), math.sin(angle)
    for key in ("grasp_pose_4x4", "pregrasp_pose_4x4"):
        m = out.get(key)
        if isinstance(m, Sequence) and len(m) == 4 and all(isinstance(r, Sequence) and len(r) == 4 for r in m):
            out[key] = [[c * float(m[i][0]) + s * float(m[i][1]), -s * float(m[i][0]) + c * float(m[i][1]), float(m[i][2]), float(m[i][3])] for i in range(3)] + [[0.0, 0.0, 0.0, 1.0]]
    app, jaw = out.get("approach_axis_xyz"), out.get("jaw_axis_xyz")
    if isinstance(app, Sequence) and len(app) >= 3 and isinstance(jaw, Sequence) and len(jaw) >= 3:
        ax, ay, az = float(app[0]), float(app[1]), float(app[2])
        an = math.sqrt(ax * ax + ay * ay + az * az) or 1.0
        ax, ay, az, jx, jy, jz = ax / an, ay / an, az / an, float(jaw[0]), float(jaw[1]), float(jaw[2])
        cx, cy, cz, dot = ay * jz - az * jy, az * jx - ax * jz, ax * jy - ay * jx, ax * jx + ay * jy + az * jz
        out["jaw_axis_xyz"] = [round(jx * c + cx * s + ax * dot * (1.0 - c), 6), round(jy * c + cy * s + ay * dot * (1.0 - c), 6), round(jz * c + cz * s + az * dot * (1.0 - c), 6)]
    if not (isinstance(app, Sequence) and len(app) >= 3) or abs(float(app[2])) >= 0.5:
        for yk in ("yaw_rad", "recommended_yaw_rad"):
            if out.get(yk) is not None: out[yk] = round(((float(out[yk]) + angle + math.pi) % (2.0 * math.pi)) - math.pi, 6)
    return out


class SiraCanonicalMcpHost:
    """Unified Plane-3 MCP server wrapping any 5-method RobotDriver + optional EvidenceScene bridge."""

    def __init__(
        self,
        driver: RobotDriver,
        *,
        es_bridge: Any | None = None,
        include_harness_tools: bool = False,
        server_name: str | None = None,
    ) -> None:
        self.driver = driver
        self.spec: EmbodimentSpec = driver.get_embodiment_spec()
        self.es_bridge = es_bridge
        self.include_harness_tools = bool(include_harness_tools)
        self._explicit_server_name = server_name
        self.server_name = str(server_name or f"sira-canonical-{self.spec.embodiment_id}")
        self.urdf_sha256: str = self._compute_urdf_sha256()
        self._server: McpServer | None = None
        self._command_ledger: dict[str, dict[str, Any]] = {}
        self._episode_seq: int = 0
        self._host_tag: str = f"{id(self) & 0xFFFF:04x}"
        self._seen_episode_cids: set[str] = set()
        self._prior_episode_cids: set[str] = set()
        self._driver_cid_by_local: dict[str, str] = {}
        self._latest_sensors: RawSensorBundle | None = None
        self._ingest_seq: int = 0
        self._base_motion_epoch: int = 0
        self._base_epoch_transform_4x4: list[list[float]] | None = None
        self._active_concepts: list[str] = []
        self._sync_es_robot_spec()

    def _effective_tool_capsules_local(self, arm_id: str | None = None) -> tuple[dict[str, Any], ...]:
        bounds = self._latest_sensors.tool_capsules_local_by_arm if self._latest_sensors else {}
        if arm_id and bounds.get(arm_id):
            return tuple(bounds[arm_id])
        t_len, t_rad = self.spec.effective_tool_capsule_dims()
        return ({"p0_local_m": [0.0, 0.0, 0.0], "p1_local_m": [0.0, 0.0, -t_len], "radius_m": t_rad},)

    def _sync_es_robot_spec(self) -> None:
        if self.es_bridge is None:
            return
        if getattr(self.es_bridge, "frame_id", None) in (None, "", "world") and self.spec.frame_id:
            try:
                self.es_bridge.frame_id = str(self.spec.frame_id)
            except Exception:
                pass
        if hasattr(self.es_bridge, "upsert_robot_spec"):
            try:
                spec_kw = {"jaw_pad_calibration": self.spec.jaw_pad_calibration} if self.spec.jaw_pad_calibration is not None else {}
                self.es_bridge.upsert_robot_spec(
                    robot_id=self.spec.embodiment_id,
                    arms=self.spec.arms,
                    max_jaw_width_m=self.spec.max_jaw_width_m,
                    preferred_reach_range_m=self.spec.preferred_reach_range_m,
                    tool_capsules_local=self._effective_tool_capsules_local(),
                    **spec_kw,
                )
            except Exception:
                pass

    def sync_embodiment_spec(self) -> EmbodimentSpec:
        """Synchronize cached EmbodimentSpec, URDF digest, ES frame/spec, and live MCP tools after driver reset."""
        latest = self.driver.get_embodiment_spec()
        if latest != self.spec:
            self.spec = latest
            if not self._explicit_server_name:
                self.server_name = f"sira-canonical-{self.spec.embodiment_id}"
            self.urdf_sha256 = self._compute_urdf_sha256()
            self._sync_es_robot_spec()
            if self._server is not None:
                self._server.name = self.server_name
                self._server._tools.clear()
                self._server._resources.clear()
                self._populate_mcp_server(self._server)
        return self.spec

    def _compute_urdf_sha256(self) -> str:
        xml_txt = str(getattr(self.spec, "urdf_xml", "") or "").strip()
        if xml_txt:
            return hashlib.sha256(xml_txt.encode("utf-8")).hexdigest()
        uri = str(getattr(self.spec, "urdf_uri", "") or "").strip()
        if uri:
            cand = Path(uri[7:]) if uri.startswith("file://") else (Path(uri) if "://" not in uri else None)
            if cand is not None and cand.is_file():
                try:
                    return hashlib.sha256(cand.read_bytes()).hexdigest()
                except OSError:
                    pass
        kin_manifest = {
            "embodiment_id": self.spec.embodiment_id,
            "frame_id": self.spec.frame_id,
            "arms": list(self.spec.arms),
            "arm_dof": int(self.spec.arm_dof),
            "effector_dof_per_arm": int(self.spec.effector_dof_per_arm),
            "max_jaw_width_m": round(float(self.spec.max_jaw_width_m), 6),
            "workspace_bounds_m": dict(self.spec.workspace_bounds_m),
            "urdf_uri": uri,
        }
        return hashlib.sha256(json.dumps(kin_manifest, sort_keys=True).encode("utf-8")).hexdigest()

    def reset_episode_state(self) -> None:
        """Reset per-episode host ledger, ingest sequence, and sticky open-vocabulary concepts."""
        self._prior_episode_cids.update(self._seen_episode_cids)
        self._prior_episode_cids.update(self._command_ledger.keys())
        self._seen_episode_cids.clear()
        self._driver_cid_by_local.clear()
        self._command_ledger.clear()
        self._episode_seq += 1
        self._ingest_seq = 0
        self._active_concepts.clear()

    def _merge_active_concepts(self, concepts: Sequence[str]) -> tuple[str, ...]:
        for raw in concepts:
            c = str(raw).strip()
            if c and c not in self._active_concepts:
                self._active_concepts.append(c)
        if len(self._active_concepts) > 24:
            self._active_concepts = self._active_concepts[-24:]
        return tuple(self._active_concepts)

    def _refresh_sensors_and_scene(
        self,
        *,
        ingest_scene: bool = True,
        concept_prompts: Sequence[str] = (),
        advance_base_epoch: bool = False,
    ) -> RawSensorBundle:
        self.sync_embodiment_spec()
        pre_base_pose = self._latest_sensors.base_pose_xyyaw if self._latest_sensors is not None else None
        bundle = self.driver.read_raw_sensors()
        self._latest_sensors = bundle
        if advance_base_epoch:
            # Advance the EvidenceScene epoch BEFORE ingesting post-drive frames so pre-drive
            # base_link voxels are rebased (or cleanly dropped) instead of smearing ghost walls.
            self._base_motion_epoch += 1
            self._base_epoch_transform_4x4 = _se2_epoch_transform_4x4(pre_base_pose, bundle.base_pose_xyyaw)
        if ingest_scene and self.es_bridge is not None and bundle.frames:
            self._ingest_seq += 1
            eff_concepts = self._merge_active_concepts(concept_prompts) if concept_prompts else tuple(self._active_concepts)
            extra_kw: dict[str, Any] = {}
            if getattr(bundle, "sensor_timestamp_ns", None) is not None:
                extra_kw.update(observation_ns=bundle.sensor_timestamp_ns, clock_id=bundle.sensor_clock_id)
            if bundle.robot_depth_references_by_effector:
                extra_kw["robot_depth_references_by_effector"] = bundle.robot_depth_references_by_effector
            if eff_concepts:
                extra_kw["concept_prompts"] = eff_concepts
            if self._base_motion_epoch > 0:
                extra_kw["base_motion_epoch"] = self._base_motion_epoch
                if self._base_epoch_transform_4x4 is not None:
                    extra_kw["epoch_transform_4x4"] = self._base_epoch_transform_4x4
            if bundle.gripper_widths_by_arm:
                extra_kw["jaw_widths_by_arm"] = bundle.gripper_widths_by_arm
            if bundle.pad_contact_loads_by_arm:
                extra_kw["pad_contact_loads_by_arm"] = bundle.pad_contact_loads_by_arm
            extra_kw["robot_id"] = self.spec.embodiment_id
            self.es_bridge.ingest_bundle(
                bundle.frames,
                turn=self._ingest_seq,
                evidence_source=self.spec.evidence_source,
                effector_poses_world=bundle.eef_poses_by_arm or None,
                station_xyyaw=bundle.base_pose_xyyaw,
                robot_link_capsules_world=bundle.robot_link_capsules_world or None,
                **extra_kw,
            )
        return bundle

    def _record_receipt(self, command_id: str | None, receipt: ActuatorReceipt) -> dict[str, Any]:
        out = receipt.to_dict()
        out.setdefault("violated_limit", None)
        out.setdefault("telemetry", {})
        cid = str(command_id or receipt.command_id or "").strip()
        out["command_id"] = cid or None
        if cid:
            self._command_ledger[cid] = dict(out)
        out["requires_reconciliation"] = receipt.status == "unknown"
        if receipt.status == "unknown":
            out["receipt"] = "unknown"
        return out

    def _resolve_driver_command_id(self, local_cid: str | None) -> str | None:
        if local_cid is None:
            return None
        cid = str(local_cid).strip()
        if not cid:
            return None
        if cid in self._driver_cid_by_local:
            return self._driver_cid_by_local[cid]
        needs_scope = cid in self._prior_episode_cids
        if not needs_scope:
            drv_q = getattr(self.driver, "query_command_status", None)
            if callable(drv_q):
                try:
                    q_res = drv_q(cid)
                    if isinstance(q_res, Mapping) and str(q_res.get("status") or "").strip().lower() == "stale_episode_command":
                        needs_scope = True
                except Exception:
                    pass
        wire_cid = f"ep{self._episode_seq}_{self._host_tag}:{cid}" if needs_scope else cid
        self._driver_cid_by_local[cid] = wire_cid
        self._seen_episode_cids.add(cid)
        return wire_cid

    def _step_and_refresh(self, kind: str, args: Mapping[str, Any]) -> tuple[ActuatorReceipt, dict[str, Any], RawSensorBundle]:
        cid = args.get("command_id")
        local_cid = None if cid is None else str(cid)
        wire_cid = self._resolve_driver_command_id(local_cid)
        payload = {**dict(args), **({"command_id": wire_cid} if wire_cid is not None else {})}
        receipt = self.driver.step_actuators(ActuatorCommand(kind=kind, payload=payload, command_id=wire_cid))
        out = self._record_receipt(local_cid, receipt)
        bundle = self._refresh_sensors_and_scene(
            ingest_scene=receipt.physical_steps > 0,
            advance_base_epoch=(kind == "move_base" and receipt.physical_steps > 0),
        )
        out["remaining_steps"] = int(bundle.remaining_steps)
        return receipt, out, bundle

    # ------------------------------------------------------------------
    # Plane-1 Atomic Hardware Primitive Handlers (zero RGB access!)
    # ------------------------------------------------------------------
    def _handle_get_robot_state(self, _args: Mapping[str, Any]) -> dict[str, Any]:
        bundle = self._refresh_sensors_and_scene(ingest_scene=self._ingest_seq == 0)
        return bundle.to_robot_state_dict(self.spec)

    def _tool_sweep_geometry(self, arm: str | None) -> dict[str, Any]:
        bounds = self._latest_sensors.tool_capsules_local_by_arm if self._latest_sensors else {}
        if bounds.get(arm):
            pose = self._latest_sensors.eef_poses_by_arm.get(arm) or {}
            rotation, _, _ = _extract_pose_rot_and_yaw(pose)
            # Enclosing bounds at the start may also contain real environmental surfaces.
            return {"capsules": bounds[arm], "default_rotation_3x3": rotation, "exclude_initial_tool_volume": False}
        return {"exclude_initial_tool_volume": True}

    def _handle_preview_motion(self, args: Mapping[str, Any]) -> dict[str, Any]:
        receipt = self.driver.step_actuators(ActuatorCommand(kind="preview_motion", payload=dict(args)))
        out = receipt.to_dict()
        out.setdefault("violated_limit", None)
        out.setdefault("telemetry", {})
        waypoints = args.get("waypoints_xyz_m")
        if self.es_bridge is not None and isinstance(waypoints, Sequence) and len(waypoints) > 0:
            self._ensure_es_ingested()
            arm_id = str(args.get("arm") or self.spec.arms[0])
            cur_pose = self._latest_sensors.eef_poses_by_arm.get(arm_id) if self._latest_sensors is not None else None
            cxyz = cur_pose.get("xyz_m") if isinstance(cur_pose, Mapping) else None
            cur_rot, cur_yaw, meas_comp = _extract_pose_rot_and_yaw(cur_pose) if isinstance(cur_pose, Mapping) else (None, None, [])
            yaw_ref = cur_yaw if (isinstance(cur_pose, Mapping) and cur_pose.get("yaw_rad") is not None) else (math.atan2(cur_rot[1][2], cur_rot[0][2]) if (cur_rot is not None and abs(cur_rot[2][2]) < 0.5) else cur_yaw)
            res_wps = receipt.telemetry.get("resolved_waypoints_4x4") if (receipt.ok and isinstance(receipt.telemetry, Mapping)) else None
            use_res = isinstance(res_wps, Sequence) and len(res_wps) == len(waypoints) and all(isinstance(m, Sequence) and len(m) == 4 and isinstance(m[0], Sequence) and len(m[0]) == 4 for m in res_wps)
            # A candidate changes which contact region ES may exclude, never the driver's path.
            req_orient = "full_so3" if use_res else _classify_requested_waypoint_orientation(waypoints)
            norm_wps = (_normalize_es_waypoints(res_wps) if use_res
                        else _normalize_es_waypoints(waypoints, base_rot=cur_rot, base_yaw=yaw_ref))
            unmeas_comp: list[str] = []
            if len(norm_wps) >= 1:
                if not (isinstance(cxyz, Sequence) and len(cxyz) >= 3):
                    unmeas_comp = ["xyz_m", *(["roll_rad", "pitch_rad", "yaw_rad"] if req_orient == "full_so3" else (["yaw_rad"] if req_orient == "planar_yaw" else []))]
                else:
                    cur_wp = [float(cxyz[0]), float(cxyz[1]), float(cxyz[2])]
                    if req_orient == "xyz_only" and cur_rot is None:
                        if cur_wp != norm_wps[0]: norm_wps = [cur_wp, *norm_wps]
                    else:
                        start_rot: list[list[float]] | None = cur_rot if cur_rot is not None else None
                        if start_rot is None and req_orient == "planar_yaw":
                            if cur_yaw is not None:
                                c, s = math.cos(cur_yaw), math.sin(cur_yaw)
                                start_rot = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
                            else: unmeas_comp = ["yaw_rad"]
                        elif start_rot is None:
                            if cur_yaw is not None:
                                c, s = math.cos(cur_yaw), math.sin(cur_yaw)
                                start_rot, unmeas_comp = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], ["roll_rad", "pitch_rad"]
                            else: unmeas_comp = ["roll_rad", "pitch_rad", "yaw_rad"]
                        if start_rot is not None:
                            act_r, promoted = start_rot, []
                            for w in norm_wps:
                                if isinstance(w, list) and len(w) == 3: promoted.append([[act_r[i][0], act_r[i][1], act_r[i][2], float(w[i])] for i in range(3)] + [[0.0, 0.0, 0.0, 1.0]])
                                else: act_r = [[float(w[i][j]) for j in range(3)] for i in range(3)]; promoted.append(w)
                            start_mat = [[*start_rot[i], cur_wp[i]] for i in range(3)] + [[0.0, 0.0, 0.0, 1.0]]
                            norm_wps = [start_mat, *promoted] if start_mat != promoted[0] else promoted
                        else:
                            t0 = norm_wps[0]
                            t_xyz = [float(t0[0][3]), float(t0[1][3]), float(t0[2][3])] if (isinstance(t0, list) and len(t0) == 4 and isinstance(t0[0], list)) else [float(t0[0]), float(t0[1]), float(t0[2])]
                            if cur_wp != t_xyz: norm_wps = [cur_wp, *norm_wps]
            if norm_wps:
                caps = self._latest_sensors.robot_link_capsules_world if self._latest_sensors is not None else ()
                ex_sup, (t_len, t_rad), eff_arm = args.get("exclude_support_plane_m", 0.015), self.spec.effective_tool_capsule_dims(), (args.get("arm") or self.spec.arms[0])
                _cc = args.get("contact_candidate")
                clr = self._adapt_clearance_for_embodiment(self.es_bridge.check_swept_clearance(
                    norm_wps, effector_id=eff_arm, tool_length_m=t_len, tool_radius_m=t_rad, held_entity_id=args.get("held_entity_id"),
                    exclude_entity_ids=(), **self._tool_sweep_geometry(eff_arm),
                    exclude_support_plane_m=None if ex_sup is None else float(ex_sup), exclude_goal_radius_m=float(args.get("exclude_goal_radius_m", 0.0)),
                    exclude_target_xyz_m=args.get("exclude_target_xyz_m"), robot_link_capsules_world=caps or None,
                    contact_candidate=dict(_cc) if isinstance(_cc, Mapping) else None,
                ))
                if (bad_excl := [str(e).strip() for e in (args.get("exclude_entity_ids") or ()) if str(e).strip()]):
                    clr["operational_motion_certified"], clr["unconfirmed_exclude_entity_ids"] = False, bad_excl
                    if clr.get("decision") == "clear":
                        clr.update({"decision": "unknown", "unknown_cause": "hypothetical_exclusion_not_certified", "safe_travel_fraction": 0.0, "safe_travel_distance_m": 0.0})
                if unmeas_comp:
                    pose_unc = {"status": "partial_initial_pose", "requested_orientation": req_orient, "measured_components": meas_comp, "unmeasured_components": unmeas_comp}
                    out["telemetry"] = {**dict(out.get("telemetry") or {}), "initial_pose_uncertainty": pose_unc}
                    clr["initial_pose_uncertainty"] = pose_unc
                    if clr.get("decision") == "clear":
                        clr.update({"decision": "unknown", "unknown_cause": "unmeasured_initial_orientation", "reason": f"Live EEF state lacks measured {unmeas_comp} required to certify SE(3) initial orientation clearance."})
                out["swept_clearance"] = clr
        return out

    def _adapt_clearance_for_embodiment(self, clr_raw: Mapping[str, Any]) -> dict[str, Any]:
        clr = dict(clr_raw)
        has_movable_cam = bool(self.spec.has_mobile_base or self.spec.has_head or any(("wrist" in c.lower() or "hand" in c.lower()) for c in self.spec.cameras))
        hint = clr.get("reobservation_hint")
        if not has_movable_cam and isinstance(hint, Mapping):
            h_out = dict(hint)
            if h_out.get("recommended_camera_role") in ("mobile", "wrist"):
                h_out["recommended_camera_role"], h_out["camera_repositioning_supported"] = "fixed_only", False
                if clr.get("unknown_cause") == "out_of_camera_fov":
                    h_out["reason"] = "Swept volume exits fixed camera frustum (out_of_camera_fov); lower transit/hover altitude into the observed workspace frustum (no mobile or wrist camera exists on this embodiment)."
            clr["reobservation_hint"] = h_out
        return clr

    def _handle_move_arms(self, args: Mapping[str, Any]) -> dict[str, Any]:
        _, out, bundle = self._step_and_refresh("move_arms", args)
        out["eef_poses_by_arm"] = dict(bundle.eef_poses_by_arm)
        out["gripper_widths_by_arm"] = {k: float(v) for k, v in bundle.gripper_widths_by_arm.items()}
        return out

    def _handle_set_gripper(self, args: Mapping[str, Any]) -> dict[str, Any]:
        cid = args.get("command_id")
        receipt, out, bundle = self._step_and_refresh("set_gripper", args)
        out["gripper_widths_by_arm"] = {k: float(v) for k, v in bundle.gripper_widths_by_arm.items()}
        if self.es_bridge is not None and receipt.ok:
            arm_id = str(args.get("arm") or self.spec.arms[0])
            width, pose = bundle.gripper_widths_by_arm.get(arm_id), bundle.eef_poses_by_arm.get(arm_id)
            xyz = pose.get("xyz_m") if isinstance(pose, Mapping) else None
            cap = max(1e-6, float(self.spec.max_jaw_width_m))
            preset, ratio = str(args.get("preset") or "").strip().lower(), args.get("open_ratio")
            is_open = (ratio is not None and float(ratio) >= 0.8) or preset in ("open", "flat")
            if isinstance(width, (int, float)) and isinstance(xyz, Sequence) and len(xyz) >= 3:
                frac, xyz3 = float(width) / cap, [float(xyz[0]), float(xyz[1]), float(xyz[2])]
                if is_open and frac >= 0.92 and hasattr(self.es_bridge, "mark_effector_released"):
                    try:
                        self.es_bridge.mark_effector_released(arm_id, release_xyz_m=xyz3, transaction_id=None if cid is None else str(cid))
                    except Exception:
                        pass
        return out

    def _handle_move_base(self, args: Mapping[str, Any]) -> dict[str, Any]:
        _, out, bundle = self._step_and_refresh("move_base", args)
        out["base_pose_xyyaw"] = None if bundle.base_pose_xyyaw is None else list(bundle.base_pose_xyyaw)
        return out

    def _handle_set_body(self, args: Mapping[str, Any]) -> dict[str, Any]:
        _, out, bundle = self._step_and_refresh("set_body", args)
        out["torso_z_m"] = bundle.torso_z_m
        out["head_pan_tilt_rad"] = None if bundle.head_pan_tilt_rad is None else list(bundle.head_pan_tilt_rad)
        return out

    def _handle_go_home(self, args: Mapping[str, Any]) -> dict[str, Any]:
        cid = args.get("command_id")
        receipt, out, bundle = self._step_and_refresh("go_home", args)
        out["eef_poses_by_arm"] = dict(bundle.eef_poses_by_arm)
        out["gripper_widths_by_arm"] = {k: float(v) for k, v in bundle.gripper_widths_by_arm.items()}
        if self.es_bridge is not None and receipt.ok and hasattr(self.es_bridge, "mark_effector_released"):
            cap = max(1e-6, float(self.spec.max_jaw_width_m))
            for arm_id, width in bundle.gripper_widths_by_arm.items():
                if isinstance(width, (int, float)) and float(width) / cap >= 0.92:
                    pose = bundle.eef_poses_by_arm.get(arm_id)
                    xyz = pose.get("xyz_m") if isinstance(pose, Mapping) else None
                    if isinstance(xyz, Sequence) and len(xyz) >= 3:
                        try:
                            self.es_bridge.mark_effector_released(arm_id, release_xyz_m=[float(xyz[0]), float(xyz[1]), float(xyz[2])], transaction_id=None if cid is None else str(cid))
                        except Exception:
                            pass
        return out

    def _handle_hold(self, args: Mapping[str, Any]) -> dict[str, Any]:
        _, out, bundle = self._step_and_refresh("hold", args)
        out["eef_poses_by_arm"] = dict(bundle.eef_poses_by_arm)
        out["gripper_widths_by_arm"] = {k: float(v) for k, v in bundle.gripper_widths_by_arm.items()}
        return out

    def _handle_query_command_status(self, args: Mapping[str, Any]) -> dict[str, Any]:
        cid = str(args.get("command_id") or "").strip()
        defaults = {"ok": False, "physical_steps": 0, "violated_limit": None, "telemetry": {}}
        drv_q = getattr(self.driver, "query_command_status", None)
        if callable(drv_q):
            wire_cid = self._driver_cid_by_local.get(cid, cid)
            try:
                drv_res = drv_q(wire_cid)
            except Exception:
                drv_res = None
            if not isinstance(drv_res, Mapping):
                return {**defaults, "command_id": cid, "status": "unknown", "found": False}
            ledger = drv_res.get("ledger")
            if drv_res.get("command_id") != wire_cid or (isinstance(ledger, Mapping) and ledger.get("command_id", wire_cid) != wire_cid):
                return {**defaults, "command_id": cid, "status": "id_mismatch", "found": False}
            found = drv_res.get("found", drv_res.get("status") not in (None, "", "not_found"))
            reply = {**defaults, **drv_res, "command_id": cid, "found": found}
            if isinstance(ledger, Mapping) and "command_id" in ledger:
                reply["ledger"] = {**ledger, "command_id": cid}
            return reply
        rec = self._command_ledger.get(cid)
        return {**defaults, "command_id": cid, "status": "not_found", "found": False} if rec is None else {**defaults, **dict(rec), "found": True}

    # ------------------------------------------------------------------
    # Plane-2 EvidenceScene Spatial Service Passthroughs (read-only)
    # ------------------------------------------------------------------
    def _ensure_es_ingested(self) -> Any:
        if self.es_bridge is None:
            raise RuntimeError("EvidenceScene bridge is not configured on SiraCanonicalMcpHost")
        if not getattr(self.es_bridge, "has_ingested", False):
            self._refresh_sensors_and_scene(ingest_scene=True)
        return self.es_bridge

    def _bind_es_evidence_envelope(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Bind every `es_*` receipt to ONE uniform cursor/freshness envelope.

        `cursor` and `scene_cursor` are aliases naming the SceneCursor the reading is valid at
        (EvidenceScene publishes `scene_cursor`; some receipts only carry `cursor`).
        `freshness_status` stays whatever EvidenceScene measured (`fresh`/`stale`/`unknown`)
        when present; otherwise it reports observable *cursor* freshness relative to the newest
        published revision: `fresh` (bound to newest revision), `stale` (explicitly pinned to an
        older revision), or `unknown` (no cursor observable). It never invents a sensor-age
        freshness claim when no cursor exists.
        """
        out = dict(payload)
        cur = out.get("scene_cursor") if isinstance(out.get("scene_cursor"), Mapping) else out.get("cursor")
        if isinstance(cur, Mapping):
            cur_d = dict(cur)
            out["cursor"] = dict(out["cursor"]) if isinstance(out.get("cursor"), Mapping) else dict(cur_d)
            out["scene_cursor"] = dict(out["scene_cursor"]) if isinstance(out.get("scene_cursor"), Mapping) else dict(cur_d)
        else:
            out.setdefault("cursor", None)
            out.setdefault("scene_cursor", None)
        if not (isinstance(out.get("freshness_status"), str) and str(out["freshness_status"]).strip()):
            out["freshness_status"] = self._cursor_freshness(out.get("scene_cursor"))
        if not (isinstance(out.get("status"), str) and str(out["status"]).strip()):
            out["status"] = "unavailable" if out.get("decision") == "unavailable" else "ok"
        if "decision" not in out or not (isinstance(out.get("decision"), str) and str(out["decision"]).strip()):
            ma = out.get("mating_alignment")
            ma_dec = ma.get("decision") if isinstance(ma, Mapping) and isinstance(ma.get("decision"), str) and ma.get("decision").strip() else None
            if ma_dec:
                out["decision"] = ma_dec
            elif out.get("status") == "unavailable":
                out["decision"] = "unavailable"
            elif "precision_feature" in out or "bimodal" in out:
                out["decision"] = "ok" if (out.get("status") == "ok" and (out.get("precision_feature") or out.get("bimodal"))) else "unknown"
            elif "decision" not in out:
                out["decision"] = "ok" if out.get("status") == "ok" else "unknown"
        return out

    def _cursor_freshness(self, cursor: Any) -> str:
        """`fresh` iff `cursor` is the newest published revision, else `stale`; `unknown` without a cursor."""
        if not isinstance(cursor, Mapping):
            return "unknown"
        latest = getattr(self.es_bridge, "latest_cursor", None) if self.es_bridge is not None else None
        if not isinstance(latest, Mapping):
            return "unknown"
        if all(str(cursor.get(k)) == str(latest.get(k)) for k in ("scene_id", "epoch", "revision") if k in latest):
            return "fresh"
        return "stale"

    def _wrap_es_handler(self, handler: Callable[[Mapping[str, Any]], dict[str, Any]]) -> Callable[[Mapping[str, Any]], dict[str, Any]]:
        """Wrap an `es_*` handler so every receipt carries the uniform cursor/freshness envelope."""
        def _governed(args: Mapping[str, Any]) -> dict[str, Any]:
            return self._bind_es_evidence_envelope(handler(args))
        return _governed

    def _handle_es_get_scene_summary(self, args: Mapping[str, Any]) -> dict[str, Any]:
        concepts = tuple(str(c) for c in (args.get("concepts") or ()) if str(c).strip())
        if concepts or args.get("refresh"):
            self._refresh_sensors_and_scene(ingest_scene=True, concept_prompts=concepts)
        es = self._ensure_es_ingested()
        seg_avail = bool(
            getattr(es, "concept_segmenter_available", getattr(es, "_concept_segmenter", None) is not None)
        )
        out = dict(es.get_entity_states(entity_id=args.get("entity_id")))
        out.pop("entities", None)
        out["frame_id"] = str(getattr(es, "frame_id", self.spec.frame_id) or self.spec.frame_id)
        out["concept_segmenter_available"] = seg_avail
        warnings = list(out.get("warnings") or [])
        if concepts and not seg_avail:
            seg_err = getattr(es, "concept_segmenter_error", None)
            err_detail = f" ({seg_err})" if seg_err else ""
            warnings.append(
                f"concept_segmenter_unavailable{err_detail}: open-vocabulary `concepts` prompts were ignored; "
                "match targets geometrically via `entity_states_3d` OBBs / `mean_lab` / `es_observe_roi`."
            )
            out["reason"] = "concept_segmenter_unavailable"
        out["warnings"] = warnings
        out.setdefault("entity_state", None)
        return out

    def _handle_es_query_pixels(self, args: Mapping[str, Any]) -> dict[str, Any]:
        es = self._ensure_es_ingested()
        if hasattr(es, "query_pixels"):
            return dict(es.query_pixels(args.get("queries") or ()))
        return {"status": "unavailable", "reason": "query_pixels_not_supported_by_bridge"}

    def _handle_es_observe_roi(self, args: Mapping[str, Any]) -> dict[str, Any]:
        es = self._ensure_es_ingested()
        if hasattr(es, "observe_roi"):
            bbox = args.get("bbox_px")
            kw = {k: args[k] for k in ("cursor", "reference_rgb_patch", "reference_lab", "read_symbols", "max_keypoints") if args.get(k) is not None}
            return dict(es.observe_roi(camera=args.get("camera"), bbox_px=bbox, zoom=float(args.get("zoom", 2.0 if bbox is not None else 1.0)), **kw))
        return {"status": "unavailable", "reason": "observe_roi_not_supported_by_bridge"}

    def _filter_candidates_with_driver_ik(
        self, candidates: Sequence[Mapping[str, Any]], *, arm_id: str, cursor: Mapping[str, Any] | None = None,
        support_plane_z_m: float | None = None, es_bridge: Any | None = None,
    ) -> list[dict[str, Any]]:
        """Plane-1 URDF/workspace batch-IK feasibility annotation over Plane-2 Top-K geometric candidates (pregrasp + grasp)."""
        def _build_wp(xyz_val: Any, pose_val: Any, c_dict: Mapping[str, Any]) -> dict[str, Any] | None:
            has_p4 = isinstance(pose_val, Sequence) and len(pose_val) == 4 and all(isinstance(r, Sequence) and len(r) == 4 for r in pose_val)
            p4_clean = [[float(v) for v in r] for r in pose_val] if has_p4 else None
            p4_orient = {"approach_axis_xyz": [p4_clean[i][2] for i in range(3)], "jaw_open_axis_xyz": [p4_clean[i][0] for i in range(3)]} if p4_clean else None
            wp = ({"xyz_m": [float(xyz_val[0]), float(xyz_val[1]), float(xyz_val[2])]} if isinstance(xyz_val, Sequence) and len(xyz_val) >= 3
                  else ({"xyz_m": [p4_clean[0][3], p4_clean[1][3], p4_clean[2][3]]} if p4_clean is not None else None))
            if wp is None: return None
            yaw_v = c_dict.get("yaw_rad") if c_dict.get("yaw_rad") is not None else c_dict.get("recommended_yaw_rad")
            if yaw_v is not None: wp["yaw_rad"] = float(yaw_v)
            if c_dict.get("approach_axis_xyz") is not None:
                wp["orientation"] = {"approach_axis_xyz": list(c_dict["approach_axis_xyz"]), **({"jaw_open_axis_xyz": list(c_dict["jaw_axis_xyz"])} if c_dict.get("jaw_axis_xyz") is not None else {})}
            elif p4_orient is not None: wp["orientation"] = p4_orient
            if p4_clean is not None: wp["pose_4x4"] = p4_clean
            return wp

        period = self.spec.jaw_symmetry_period_rad
        sym_angles = [k * float(period) for k in range(1, max(1, int(round(2.0 * math.pi / float(period)))))] if (period is not None and 1e-3 < float(period) < 2.0 * math.pi - 1e-3) else []
        es = es_bridge if es_bridge is not None else self.es_bridge
        enriched: list[dict[str, Any]] = []
        for cand in candidates:
            c_dict = dict(cand)
            xyz = c_dict.get("grasp_center_xyz_m") or c_dict.get("contact_xyz_m") or c_dict.get("center_xyz_m") or c_dict.get("drop_xyz_m")
            wps = [w for w in (_build_wp(c_dict.get("pregrasp_xyz_m"), c_dict.get("pregrasp_pose_4x4"), c_dict), _build_wp(xyz, c_dict.get("grasp_pose_4x4"), c_dict)) if w is not None]
            c_dict["ik_feasible"] = None; c_dict.pop("ik_refusal", None)
            if wps:
                try:
                    prev = self.driver.step_actuators(ActuatorCommand(kind="preview_motion", payload={"arm": arm_id, "waypoints_xyz_m": wps}))
                    c_dict["ik_feasible"] = bool(prev.ok)
                    if not prev.ok and sym_angles:
                        for ang in sym_angles:
                            alt = _rotate_cand_about_approach(c_dict, ang)
                            alt_wps = [w for w in (_build_wp(alt.get("pregrasp_xyz_m"), alt.get("pregrasp_pose_4x4"), alt), _build_wp(xyz, alt.get("grasp_pose_4x4"), alt)) if w is not None]
                            prev2 = self.driver.step_actuators(ActuatorCommand(kind="preview_motion", payload={"arm": arm_id, "waypoints_xyz_m": alt_wps}))
                            if prev2.ok:
                                orig_cid = c_dict.get("candidate_id")
                                new_cid = f"{orig_cid}:sym{int(round(math.degrees(ang)))}deg" if isinstance(orig_cid, str) and orig_cid else None
                                alt.pop("approach_clearance", None)
                                if new_cid is not None: alt["candidate_id"], alt["source_candidate_id"] = new_cid, orig_cid
                                alt["approach_clearance"] = {"decision": "unknown", "reason": "symmetry_rotated_approach_unverified", **({"candidate_id": new_cid} if new_cid else {}), **({"scene_cursor": dict(cursor)} if isinstance(cursor, Mapping) and cursor else {})}
                                if es is not None and callable(getattr(es, "check_swept_clearance", None)) and getattr(es, "has_ingested", False) and isinstance(cursor, Mapping) and cursor:
                                    res2 = prev2.telemetry.get("resolved_waypoints_4x4") if isinstance(prev2.telemetry, Mapping) else None
                                    es_wps = _normalize_es_waypoints(res2) if (isinstance(res2, Sequence) and len(res2) == len(alt_wps)) else _normalize_es_waypoints(alt_wps)
                                    caps = self._latest_sensors.robot_link_capsules_world if self._latest_sensors is not None else ()
                                    t_len, t_rad = self.spec.effective_tool_capsule_dims()
                                    rechk = self._adapt_clearance_for_embodiment(es.check_swept_clearance(es_wps, effector_id=arm_id, tool_length_m=t_len, tool_radius_m=t_rad, exclude_entity_ids=(), **self._tool_sweep_geometry(arm_id), exclude_support_plane_m=0.015 if support_plane_z_m is None else None, support_plane_z_m=support_plane_z_m, robot_link_capsules_world=caps or None, cursor=cursor))
                                    if new_cid is not None: rechk["candidate_id"] = new_cid
                                    alt["approach_clearance"] = rechk
                                c_dict, prev = {**alt, "ik_feasible": True, "jaw_symmetry_rotated_rad": round(ang, 6)}, prev2
                                break
                    if not prev.ok and prev.violated_limit: c_dict["ik_refusal"] = str(prev.violated_limit)
                except Exception: pass
            enriched.append(c_dict)
        return enriched

    def _camera_mount_binding(self, camera_id: str, bundle: Any) -> tuple[bool, str | None]:
        """Whether the contemporaneous calibration describes this camera, and the arm effector it is welded to.

        `parent_effector_id` is a Plane-1 calibration fact and `None` means the camera is fixed in the world. The
        hint's role label is advisory: a generic role such as `mobile` must not veto a camera the calibration binds
        to an arm, and the narrow `wrist` spelling must not invent a mount that is not there (sira-6tnz).
        """
        poses = getattr(bundle, "camera_poses", None)
        if not isinstance(poses, Sequence) or isinstance(poses, (str, bytes)):
            return (False, None)
        for cp in poses:
            if isinstance(cp, Mapping):
                cid, parent = cp.get("camera_id"), cp.get("parent_effector_id")
            else:
                cid, parent = getattr(cp, "camera_id", None), getattr(cp, "parent_effector_id", None)
            if str(cid or "") != camera_id:
                continue
            return (True, str(parent).strip() if isinstance(parent, str) and parent.strip() else None)
        return (False, None)

    def _camera_mount_offset_tcp(self, camera_id: str, arm: str | None = None) -> tuple[list[float], str] | None:
        """Camera offset expressed in the TCP frame (rigid, pose-independent) plus the arm it was measured against.

        A world-frame offset is NOT constant: a real wrist rotation moved it by 41 mm in an independent replay, so
        only the TCP-frame offset may be cached. The world vector is recomputed for the pose actually evaluated.
        When the calibration binds the camera to one arm, the offset is measured against THAT arm only.
        """
        cache = getattr(self, "_camera_mount_offsets_tcp", None)
        if cache is None:
            cache = self._camera_mount_offsets_tcp = {}
        key = (camera_id, arm)
        if key in cache:
            return cache[key]
        result = None
        try:
            bundle = self.driver.read_raw_sensors()
            cam_xyz = None
            for frame in (getattr(bundle, "frames", ()) or ()):
                if str(getattr(frame, "camera_id", "") or "") == camera_id:
                    mat = getattr(frame, "world_from_camera_4x4", None)
                    if mat is not None:
                        cam_xyz = [float(mat[i][3]) for i in range(3)]
                    break
            if cam_xyz is not None:
                best = None
                for arm_id, pose in (getattr(bundle, "eef_poses_by_arm", {}) or {}).items():
                    if arm is not None and str(arm_id) != arm:
                        continue
                    xyz, rot = (pose or {}).get("xyz_m"), (pose or {}).get("rot_3x3")
                    if not isinstance(xyz, (list, tuple)) or len(xyz) != 3 or not isinstance(rot, (list, tuple)) or len(rot) != 3:
                        continue
                    dist = sum((float(xyz[i]) - cam_xyz[i]) ** 2 for i in range(3)) ** 0.5
                    if best is None or dist < best[0]:
                        best = (dist, str(arm_id), [float(v) for v in xyz], [[float(v) for v in row] for row in rot])
                if best is not None and best[0] <= 0.25:
                    d_world = [cam_xyz[i] - best[2][i] for i in range(3)]
                    R = best[3]
                    # R^T * d_world -> offset in the TCP frame
                    off_tcp = [sum(R[r][i] * d_world[r] for r in range(3)) for i in range(3)]
                    result = ([round(v, 5) for v in off_tcp], best[1])
        except Exception:  # noqa: BLE001
            result = None
        cache[key] = result
        return result

    def _viewpoint_reachability(self, hint: Any) -> dict[str, Any] | None:
        """Plane-3 owns embodiment reachability; perception owns the geometric recommendation.

        A wrist-camera viewpoint is only actionable if the TCP can get there, which depends on the work box and the
        measured mount offset -- knowledge perception does not have. A world-frame offset is NOT constant (an
        independent replay moved it 41 mm after a real wrist rotation), so only the TCP-frame offset is cached and
        the world vector is recomputed for the pose actually evaluated. Three outcomes are reported instead of one
        boolean: definitely out of bounds for ANY orientation, inside the work box at the current pose, or
        undetermined because it depends on the orientation. The hint stays verbatim and no verdict changes.

        Applicability follows the CAPTURE-BOUND mount, not the role spelling: the calibration binds a camera id to
        an arm effector or to nothing (fixed in the world). A generic role label such as `mobile` therefore gets the
        same annotation as `wrist` for the same arm-mounted camera, while a fixed-world or unknown camera stays
        inapplicable whichever role the hint uses (sira-6tnz).
        """
        if not isinstance(hint, Mapping):
            return None
        vp, cam, role = hint.get("recommended_viewpoint_xyz_m"), hint.get("recommended_camera_id"), hint.get("recommended_camera_role")
        if not isinstance(vp, (list, tuple)) or len(vp) != 3 or not isinstance(cam, str) or not cam:
            return None
        state = getattr(self, "_reach_state", None)
        if state is None:
            try:
                state = self._reach_state = self.driver.read_raw_sensors()
            except Exception:  # noqa: BLE001
                state = None
        known, bound_arm = self._camera_mount_binding(cam, state) if state is not None else (False, None)
        role_note = {"recommended_camera_role": role} if role is not None else {}
        if not known:
            return {"applicable": False, "reason": "camera_mount_calibration_unavailable", **role_note}
        if bound_arm is None:
            return {"applicable": False, "reason": "camera_not_arm_mounted", **role_note}
        measured = self._camera_mount_offset_tcp(cam, arm=bound_arm)
        if measured is None:
            return {"applicable": False, "reason": "camera_mount_offset_unavailable", **role_note}
        off_tcp, arm = measured
        radius = sum(float(v) ** 2 for v in off_tcp) ** 0.5
        bounds = self.spec.workspace_bounds_m or {}
        point = [float(v) for v in vp]

        def _excess(vec: list[float]) -> float:
            worst = 0.0
            for i, axis in enumerate(("x", "y", "z")):
                lo, hi = (bounds.get(axis) or [None, None])[:2]
                if lo is not None and vec[i] < float(lo):
                    worst = max(worst, float(lo) - vec[i])
                if hi is not None and vec[i] > float(hi):
                    worst = max(worst, vec[i] - float(hi))
            return worst

        # Orientation-free: the TCP can only lie within `radius` of the viewpoint, so a viewpoint farther from the
        # work box than that is unreachable for EVERY wrist orientation.
        definitely_out = _excess(point) > radius + 1e-6
        out: dict[str, Any] = {"applicable": True, "arm": arm, "offset_radius_m": round(radius, 4),
                               "mount_offset_tcp_xyz_m": off_tcp, "definitely_out_of_bounds": definitely_out,
                               **role_note}
        pose = ((getattr(state, "eef_poses_by_arm", {}) or {}).get(arm) or {}) if state is not None else {}
        rot, xyz = pose.get("rot_3x3"), pose.get("xyz_m")
        if isinstance(rot, (list, tuple)) and len(rot) == 3 and isinstance(xyz, (list, tuple)) and len(xyz) == 3:
            off_world = [sum(float(rot[i][k]) * float(off_tcp[k]) for k in range(3)) for i in range(3)]
            required = [round(point[i] - off_world[i], 4) for i in range(3)]
            excess_now = _excess(required)
            in_box_now = excess_now <= 1e-6
            out.update(required_tcp_at_current_pose_xyz_m=required, in_work_box_at_current_pose=in_box_now,
                       excess_m_at_current_pose=round(excess_now, 4))
            out["reachability"] = ("definitely_unreachable" if definitely_out
                                   else ("reachable_at_current_pose" if in_box_now else "undetermined"))
        else:
            out.update(reachability="definitely_unreachable" if definitely_out else "undetermined",
                       reason="current_pose_unavailable")
        return out

    def _handle_es_query_affordances(self, args: Mapping[str, Any]) -> dict[str, Any]:
        es = self._ensure_es_ingested()
        arm_id = str(args.get("arm") or self.spec.arms[0])
        req_max = max(1, int(args.get("max_candidates", 8)))
        out = dict(es.query_entity_affordances(
            str(args["entity_id"]), intent=args.get("intent"), contact_mode=args.get("contact_mode"),
            keep_upright=args.get("keep_upright"), max_tilt_rad=args.get("max_tilt_rad"), max_candidates=max(24, min(32, req_max * 4)),
            effector_id=arm_id, prior_label_or_spec_id=args.get("prior_label_or_spec_id"),
            # Physical gripper/reach geometry is a Plane-1 fact: a policy-supplied value must never drive candidate
            # certification (it would certify contact for a gripper the robot does not have).
            max_jaw_width_m=self.spec.max_jaw_width_m,
            preferred_reach_range_m=self.spec.preferred_reach_range_m,
            support_plane_z_m=args.get("support_plane_z_m"), tool_capsules_local=self._effective_tool_capsules_local(arm_id),
        ))
        self._reach_state = None
        try:
            self._reach_state = self.driver.read_raw_sensors()
        except Exception:  # noqa: BLE001
            self._reach_state = None
        reach = self._viewpoint_reachability(out.get("reobservation_hint"))
        if reach is not None:
            out["recommended_viewpoint_reachability"] = reach
        raw_cands = out.get("candidates") or out.get("proposals") or ()
        # Candidate-level hints carry their own viewpoints; annotate each one under the same ownership rule so a
        # per-candidate recommendation cannot be mistaken for a reachable one.
        for cand in (raw_cands if isinstance(raw_cands, Sequence) else ()):
            if not isinstance(cand, Mapping):
                continue
            for holder in (cand.get("approach_clearance"), cand):
                if isinstance(holder, Mapping) and isinstance(holder.get("reobservation_hint"), Mapping):
                    cand_reach = self._viewpoint_reachability(holder["reobservation_hint"])
                    if cand_reach is not None:
                        holder["recommended_viewpoint_reachability"] = cand_reach
                        break
        if isinstance(raw_cands, Sequence) and len(raw_cands) > 0:
            cursor = out.get("cursor") or out.get("scene_cursor")
            filtered = self._filter_candidates_with_driver_ik(raw_cands, arm_id=arm_id, cursor=cursor if isinstance(cursor, Mapping) else None, support_plane_z_m=args.get("support_plane_z_m"), es_bridge=es)
            for candidate in filtered:
                receipt, candidate_id = candidate.get("approach_clearance"), candidate.get("candidate_id")
                if not (isinstance(candidate_id, str) and candidate_id and isinstance(receipt, Mapping) and receipt.get("candidate_id") == candidate_id and isinstance(cursor, Mapping) and cursor and receipt.get("scene_cursor") == cursor and receipt.get("cursor", cursor) == cursor and out.get("scene_cursor", cursor) == cursor):
                    candidate["approach_clearance"] = {"decision": "unknown", "reason": "candidate_approach_evidence_unbound"}
            dec_rank = {"clear": 0, "unknown": 1, "blocked": 2}
            ranked = sorted(filtered, key=lambda c: (c["ik_feasible"] is not True, dec_rank.get(str((c.get("approach_clearance") or {}).get("decision") or "unknown"), 1)))[:req_max]
            out["candidates"] = out["proposals"] = ranked
            chosen = ranked[0]
            out["best_candidate"] = out["best_proposal"] = chosen
            out["approach_clearance"] = chosen["approach_clearance"]
            if chosen["ik_feasible"] is not True:
                # Keep BOTH verdicts: perception's own answer (which may be `unknown` when the contact face is
                # unresolved) and our Plane-1 IK/path answer. Overwriting the top level hid the producer verdict
                # from the policy and from attribution, so the two are reported side by side instead.
                out["ik_path_verdict"] = {"decision": "blocked", "reason": "no_candidate_waypoint_path_verified",
                                          "arm": arm_id, "candidate_count": len(ranked),
                                          "ik_feasible_candidates": sum(1 for c in ranked if c.get("ik_feasible") is True)}
        return out

    def _handle_es_evaluate_claim(self, args: Mapping[str, Any]) -> dict[str, Any]:
        es = self._ensure_es_ingested()
        spec = {k: args.get(k) for k in ("predicate", "entity_id", "effector", "region_id", "value", "since", "exists") if k in args}
        out = dict(es.evaluate_claim(spec, cursor=args.get("cursor") if isinstance(args.get("cursor"), Mapping) else None))
        out.setdefault("contract_version", self.contract_version if hasattr(self, "contract_version") else "sira.mcp.v1")
        return out

    def _handle_es_find_matches(self, args: Mapping[str, Any]) -> dict[str, Any]:
        es = self._ensure_es_ingested()
        spec = {k: args.get(k) for k in ("predicate", "entity_id", "effector", "region_id", "value") if k in args}
        out = dict(es.find_matches(spec, cursor=args.get("cursor") if isinstance(args.get("cursor"), Mapping) else None))
        return out

    def _handle_es_register_receptacle(self, args: Mapping[str, Any]) -> dict[str, Any]:
        return dict(self._ensure_es_ingested().register_receptacle(str(args["receptacle_id"]), mode=str(args.get("mode") or "container"), bounds_xy_m=args.get("bounds_xy_m"), polygon_xy_m=args.get("polygon_xy_m"), floor_z_m=args.get("floor_z_m"), rim_z_m=args.get("rim_z_m"), entity_id=args.get("entity_id")))

    def _handle_es_propose_drop_slots(self, args: Mapping[str, Any]) -> dict[str, Any]:
        return dict(self._ensure_es_ingested().propose_drop_slots(str(args["region_id"]), item_entity_id=args.get("item_entity_id") or args.get("item"), item_footprint_xy_m=args.get("item_footprint_xy_m"), item_yaw_rad=args.get("item_yaw_rad"), max_slots=int(args.get("max_slots", 4)), packing_mode=str(args.get("packing_mode") or "balanced"), allow_stable_stacking=bool(args.get("allow_stable_stacking", False)), effector_id=str(args.get("arm") or self.spec.arms[0])))

    def _handle_es_verify_relocation(self, args: Mapping[str, Any]) -> dict[str, Any]:
        return dict(self._ensure_es_ingested().verify_relocation(str(args["entity_id"]), region_id=args.get("region_id"), before_cursor=args.get("before_cursor")))

    def _handle_es_assess_local_roi_change(self, args: Mapping[str, Any]) -> dict[str, Any]:
        kw: dict[str, Any] = {
            "roi_center_xyz_m": args["roi_center_xyz_m"],
            "radius_m": float(args.get("radius_m", 0.04)),
        }
        for key in (
            "before_cursor", "after_cursor", "before_turn", "after_turn", "camera_ids",
            "depth_change_threshold_m", "appearance_change_threshold", "normal_change_threshold_deg",
        ):
            if args.get(key) is not None:
                kw[key] = args[key]
        return dict(self._ensure_es_ingested().assess_local_roi_change(**kw))

    def _handle_es_query_scene_delta(self, args: Mapping[str, Any]) -> dict[str, Any]:
        kw: dict[str, Any] = {}
        for key in (
            "before_cursor", "after_cursor", "before_turn", "after_turn", "entity_ids",
            "translation_threshold_m", "rotation_threshold_deg", "lift_threshold_m", "observed_comotion",
        ):
            if args.get(key) is not None:
                kw[key] = args[key]
        return dict(self._ensure_es_ingested().compute_scene_delta(**kw))

    def _handle_es_check_swept_clearance(self, args: Mapping[str, Any]) -> dict[str, Any]:
        es = self._ensure_es_ingested()
        caps = self._latest_sensors.robot_link_capsules_world if self._latest_sensors is not None else ()
        ex_sup, (t_len, t_rad) = args.get("exclude_support_plane_m", 0.015), self.spec.effective_tool_capsule_dims()
        eff_id = args.get("effector_id") or (self.spec.arms[0] if len(self.spec.arms) == 1 else None)
        if self._latest_sensors and self._latest_sensors.tool_capsules_local_by_arm and eff_id not in self._latest_sensors.tool_capsules_local_by_arm:
            return {"decision": "unknown", "reason": "effector_geometry_unavailable", "unknown_cause": "effector_geometry_unavailable"}
        cur_pose = self._latest_sensors.eef_poses_by_arm.get(str(eff_id)) if (self._latest_sensors is not None and eff_id) else None
        cur_rot, cur_yaw, _ = _extract_pose_rot_and_yaw(cur_pose) if isinstance(cur_pose, Mapping) else (None, None, [])
        yaw_ref = cur_yaw if (isinstance(cur_pose, Mapping) and cur_pose.get("yaw_rad") is not None) else (math.atan2(cur_rot[1][2], cur_rot[0][2]) if (cur_rot is not None and abs(cur_rot[2][2]) < 0.5) else cur_yaw)
        cc = args.get("contact_candidate")
        return self._adapt_clearance_for_embodiment(es.check_swept_clearance(_normalize_es_waypoints(args.get("waypoints") or (), base_rot=cur_rot, base_yaw=yaw_ref), effector_id=eff_id, tool_length_m=t_len, tool_radius_m=t_rad, held_entity_id=args.get("held_entity_id"), exclude_entity_ids=tuple(str(e) for e in (args.get("exclude_entity_ids") or ()) if str(e).strip()), **self._tool_sweep_geometry(eff_id), exclude_support_plane_m=None if ex_sup is None else float(ex_sup), exclude_goal_radius_m=float(args.get("exclude_goal_radius_m", 0.0)), exclude_target_xyz_m=args.get("exclude_target_xyz_m"), robot_link_capsules_world=caps or None, contact_candidate=dict(cc) if isinstance(cc, Mapping) else None))

    def _handle_es_query_articulation(self, args: Mapping[str, Any]) -> dict[str, Any]:
        return dict(self._ensure_es_ingested().query_articulation(str(args["fixture_id"]), kind=str(args.get("kind") or "auto"), hinge_xyz_m=args.get("hinge_xyz_m"), axis_xyz=args.get("axis_xyz"), before_cursor=args.get("before_cursor")))

    def _handle_es_query_precision_feature(self, args: Mapping[str, Any]) -> dict[str, Any]:
        kw: dict[str, Any] = {
            "roi_center_xyz_m": args["roi_center_xyz_m"],
            "radius_m": float(args.get("radius_m", 0.045)),
            "expected_kind": args.get("expected_kind"),
        }
        for key in (
            "camera_ids", "min_separation_m", "male_pose", "target_insertion_depth_m",
            "max_radial_error_m", "max_tilt_deg", "cursor",
        ):
            if args.get(key) is not None:
                kw[key] = args[key]
        return dict(self._ensure_es_ingested().query_precision_feature(**kw))

    # ------------------------------------------------------------------
    # Harness-Isolated Dev Tools (Stage 1 Offline Evolution ONLY)
    # ------------------------------------------------------------------
    def _handle_reset_task(self, args: Mapping[str, Any]) -> dict[str, Any]:
        in_tid, in_sd = args.get("task_id"), args.get("seed")
        strict_in = type(in_tid) is str and bool(in_tid.strip()) and type(in_sd) is int
        task_id = in_tid.strip() if type(in_tid) is str and in_tid.strip() else str(in_tid or getattr(self, "_last_task_id", None) or "default")
        seed = in_sd if type(in_sd) is int else (int(in_sd) if in_sd is not None and type(in_sd) is not bool else int(getattr(self, "_last_seed", 0)))
        self._last_task_id = task_id
        self._last_seed = seed
        instruction = self.driver.reset(task_id=task_id, seed=seed)
        get_ep_id = getattr(self.driver, "get_episode_identity", None)
        ep_pair = get_ep_id() if callable(get_ep_id) else None
        raw_tid = ep_pair[0] if isinstance(ep_pair, tuple) and len(ep_pair) >= 2 else None
        raw_sd = ep_pair[1] if isinstance(ep_pair, tuple) and len(ep_pair) >= 2 else None
        ack_tid = raw_tid if type(raw_tid) is str and raw_tid.strip() else None
        ack_seed = raw_sd if type(raw_sd) is int else None
        id_verified = strict_in and ack_tid == task_id and ack_seed == seed
        self.sync_embodiment_spec()
        self.reset_episode_state()
        if self.es_bridge is not None:
            self.es_bridge.reset(reason=f"reset_task:{task_id}:s{seed}")
        self._refresh_sensors_and_scene(ingest_scene=True)
        return {
            "ok": True,
            "status": "reset",
            "task_id": ack_tid,
            "seed": ack_seed,
            "identity_verified": id_verified,
            "instruction": instruction,
        }

    def _handle_verify_task(self, _args: Mapping[str, Any]) -> dict[str, Any]:
        return dict(self.driver.verify_episode())

    # ------------------------------------------------------------------
    # Canonical McpServer Construction
    # ------------------------------------------------------------------
    def build_mcp_server(self) -> McpServer:
        """Build the single canonical McpServer pruned strictly to `EmbodimentSpec` capabilities."""
        self.sync_embodiment_spec()
        srv = McpServer(
            name=self.server_name,
            version=CANONICAL_HOST_VERSION,
            embodiment_meta={},
        )
        self._populate_mcp_server(srv)
        self._server = srv
        return srv

    def _populate_mcp_server(self, srv: McpServer) -> None:
        arm_enum = list(self.spec.arms)

        def tool_arguments(properties: dict[str, Any], *, required: list[str] | None = None) -> dict[str, Any]:
            schema: dict[str, Any] = {"type": "object"}
            if required is not None:
                schema["required"] = required
            return {**schema, "properties": properties, "additionalProperties": False}

        def command_receipt_schema(state: Mapping[str, Any]) -> dict[str, Any]:
            return {"type": "object", "additionalProperties": False, "properties": {
                "ok": {"type": "boolean"}, "status": {"type": "string"}, "command_id": {"type": ["string", "null"]},
                "physical_steps": {"type": "integer"}, "violated_limit": {"type": ["string", "null"]}, "telemetry": {"type": "object"},
                **state, "remaining_steps": {"type": "integer"}, "requires_reconciliation": {"type": "boolean"}, "receipt": {"type": "string"},
            }}

        arm_state = {"eef_poses_by_arm": {"type": "object"}, "gripper_widths_by_arm": {"type": "object"}}
        reobservation_hint = {"type": ["object", "null"], "properties": _nullable_props(
            strings="recommended_camera_id recommended_camera_role unknown_cause recovery_action reason",
            arrays="recommended_viewpoint_xyz_m unobserved_centroid_xyz_m missing_evidence",
            bools="camera_repositioning_supported",
        )}
        sweep_progress = {
            "safe_travel_fraction": {"type": "number", "description": "Fraction of TCP path length in the continuously certified safe prefix."},
            "safe_travel_distance_m": {"type": "number", "description": "Translation length of the continuously certified safe prefix."},
            "first_collision_path_distance_m": {"type": ["number", "null"], "description": "TCP translation length to the first sampled collision pose."},
            "first_unobserved_path_distance_m": {"type": ["number", "null"], "description": "TCP translation length to the first sample lacking enough measured free space."},
            "total_path_length_m": {"type": "number"},
        }
        measurements = {name: {"type": "number"} for name in self.spec.gripper_measurement_fields}
        gripper_telemetry = dict(measurements)
        if self.spec.gripper_completion_states:
            gripper_telemetry["gripper_completion"] = {"type": "string", "enum": list(self.spec.gripper_completion_states)}
        extra_proprioception = {"type": "object", **({"properties": {"gripper_proprioception_by_arm": {"type": "object", "additionalProperties": {"type": "object", "properties": measurements}}}} if measurements else {})}
        srv.set_embodiment_meta({"embodiment_id": self.spec.embodiment_id, "execution_authority": self.server_name, "perception_owner": "evidencescene" if self.es_bridge is not None else "proprioception", "evidence_source": self.spec.evidence_source, "urdf_uri": self.spec.urdf_uri, "urdf_sha256": self.urdf_sha256})

        # Plane-1 atomic robot primitives
        srv.register_tool(
            McpToolSpec(
                name="get_robot_state",
                description="Read live instruction, proprioception, step budget and available capture-bound camera poses with parent effector IDs.",
                input_schema={"type": "object", "properties": {}, "additionalProperties": False},
                output_schema={
                    "type": "object",
                    "properties": {
                        "camera_poses": {"type": "array", "items": _nullable_closed_object({
                            **_nullable_props(strings="camera_id frame_id parent_effector_id camera_convention observation_id sensor_clock_id",
                                              arrays="frame_from_camera_4x4"),
                            "observation_ns": {"type": "integer"},
                        })},
                        "instruction": {"type": "string"},
                        "step_id": {"type": "integer"},
                        "remaining_steps": {"type": "integer"},
                        "embodiment": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "embodiment_id": {"type": "string"},
                                "frame_id": {"type": "string"},
                                "arms": {"type": "array"},
                                "arm_dof": {"type": "integer"},
                                "effector_dof_per_arm": {"type": "integer"},
                                "has_mobile_base": {"type": "boolean"},
                                "has_torso": {"type": "boolean"},
                                "has_head": {"type": "boolean"},
                                "cameras": {"type": "array"},
                                "workspace_bounds_m": {"type": "object"},
                                "preferred_reach_range_m": {"type": ["array", "null"]},
                                "max_jaw_width_m": {"type": "number"},
                                "jaw_symmetry_period_rad": {"type": ["number", "null"]},
                                "steady_state_pos_tol_m": {"type": "number"}, "steady_state_ang_tol_rad": {"type": "number"}, "gripper_settle_ticks": {"type": "integer"},
                            },
                        },
                        "joints_by_arm": {"type": "object"},
                        "eef_poses_by_arm": {"type": "object"},
                        "gripper_widths_by_arm": {"type": "object"},
                        "base_pose_xyyaw": {"type": ["array", "null"]},
                        "torso_z_m": {"type": ["number", "null"]},
                        "head_pan_tilt_rad": {"type": ["array", "null"]},
                        "hardware_alarms": {"type": "array"},
                        "extra_proprioception": extra_proprioception,
                    },
                    "additionalProperties": False,
                },
                read_only=True,
                idempotent=True,
                initial_observation=True,
            ),
            self._handle_get_robot_state,
        )
        srv.register_tool(
            McpToolSpec(
                name="preview_motion",
                description="Dry-run IK, workspace limits, and 3D swept clearance check (0 physics steps).",
                input_schema=tool_arguments({
                    "arm": {"type": "string", "enum": arm_enum},
                    "waypoints_xyz_m": {
                        "type": "array",
                        "description": "List of [x,y,z], [x,y,z,yaw_rad], 4x4 SE(3) matrix, or {xyz_m, yaw_rad|rot_3x3|pose_4x4|orientation:{approach_axis_xyz,jaw_open_axis_xyz,roll_rad}} waypoints in frame_id meters.",
                    },
                    "held_entity_id": {"type": "string", "description": "Proposed payload to include in the sweep. Only a confirmed attachment permits held-entity occupancy exclusion."},
                    "exclude_support_plane_m": {"type": ["number", "null"]},
                    "exclude_goal_radius_m": {"type": "number"},
                    "exclude_target_xyz_m": {"type": "array"},
                    "contact_candidate": {"type": "object", "additionalProperties": False, "description": "Bind a certified affordance candidate for this path: candidate_id plus the cursor where it was registered. Any binding failure returns unknown.",
                                          "properties": {"candidate_id": {"type": "string"}, "cursor": {"type": "object"}, "entity_id": {"type": "string"}}, "required": ["candidate_id", "cursor"]},
                }),
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "ok": {"type": "boolean"},
                        "status": {"type": "string"},
                        "physical_steps": {"type": "integer"},
                        "violated_limit": {"type": ["string", "null"]},
                        "telemetry": {"type": "object"},
                        "swept_clearance": {"type": "object", "properties": {
                            "decision": {"type": "string"}, "reason": {"type": "string"},
                            "first_blocking_xyz_m": {"type": ["array", "null"]},
                            "blocking_entity_id": {"type": ["string", "null"]}, **sweep_progress,
                            "unknown_cause": {"type": ["string", "null"]}, "reobservation_hint": reobservation_hint,
                            "collision_phase": {"type": ["string", "null"]},
                            "distance_to_goal_m": {"type": ["number", "null"]},
                            "measured_collision_detected": {"type": "boolean"},
                            "candidate_id": {"type": ["string", "null"]},
                            "excluded_contact_region": {"type": ["object", "null"]},
                        }},
                    },
                },
                read_only=True,
                idempotent=True,
            ),
            self._handle_preview_motion,
        )
        srv.register_tool(
            McpToolSpec(
                name="move_arms",
                description=("Execute C1 waypoint motion. This driver does not support stopping on contact during motion."
                             if self.spec.arm_guard_modes == ("none",) else "Execute C1 waypoint motion for one or more arms using the selected guard mode."),
                input_schema=tool_arguments({
                    "waypoints_by_arm": {
                        "type": "object",
                        "description": "Map arm -> list of [x,y,z], [x,y,z,yaw_rad], 4x4 SE(3) matrix, or {xyz_m, yaw_rad|rot_3x3|pose_4x4|orientation:{approach_axis_xyz,jaw_open_axis_xyz,roll_rad}} waypoints in frame_id meters.",
                    },
                    "guard_mode": {"type": "string", "enum": list(self.spec.arm_guard_modes or ("none", "gentle_contact", "stop_on_stall"))},
                    "max_speed_scale": {"type": "number"},
                    "command_id": {"type": "string"},
                }, required=["waypoints_by_arm"]),
                output_schema=command_receipt_schema(arm_state),
                read_only=False,
                idempotent=True,
                requires_reconciliation=True,
            ),
            self._handle_move_arms,
        )
        srv.register_tool(
            McpToolSpec(
                name="set_gripper",
                description="Set gripper opening ratio [0..1], dexterous preset, or per-finger/joint targets; read encoder width.",
                input_schema=tool_arguments({
                    "arm": {"type": "string", "enum": arm_enum},
                    "open_ratio": {"type": "number"},
                    "preset": {"type": "string", "enum": ["open", "close", "pinch", "wrap", "flat", "point"]},
                    "joint_targets": {
                        "type": "array",
                        "description": "Per-joint effector targets (only when effector_dof_per_arm > 1); URDF-limit validated.",
                    },
                    "finger_ratios": {
                        "type": ["array", "object"],
                        "description": "Per-finger closure ratios [0..1] (array of 5 or {finger: ratio}); only for multi-DoF hands.",
                    },
                    "hold_steps": {"type": "integer"},
                    "command_id": {"type": "string"},
                }, required=["arm"]),
                output_schema=command_receipt_schema({
                        "telemetry": {"type": "object", "properties": gripper_telemetry} if gripper_telemetry else {"type": "object"},
                        "gripper_widths_by_arm": {"type": "object"},
                    }),
                read_only=False, idempotent=True, requires_reconciliation=True,
            ),
            self._handle_set_gripper,
        )
        if self.spec.has_mobile_base:
            srv.register_tool(
                McpToolSpec(
                    name="move_base",
                    description="Move mobile base by local (dx_m, dy_m, dyaw_rad) with chassis safety checks.",
                    input_schema={
                        "type": "object", "additionalProperties": False,
                        "properties": {"dx_m": {"type": "number"}, "dy_m": {"type": "number"}, "dyaw_rad": {"type": "number"}, "command_id": {"type": "string"}},
                    },
                    output_schema=command_receipt_schema({"base_pose_xyyaw": {"type": ["array", "null"]}}),
                    read_only=False, idempotent=True, requires_reconciliation=True,
                ),
                self._handle_move_base,
            )
        if self.spec.has_torso or self.spec.has_head:
            srv.register_tool(
                McpToolSpec(
                    name="set_body",
                    description="Move robot torso height and/or head camera pan-tilt within hardware limits.",
                    input_schema={
                        "type": "object", "additionalProperties": False,
                        "properties": {"torso_z_m": {"type": "number"}, "head_pan_tilt_rad": {"type": "array"}, "command_id": {"type": "string"}},
                    },
                    output_schema=command_receipt_schema({
                            "torso_z_m": {"type": ["number", "null"]},
                            "head_pan_tilt_rad": {"type": ["array", "null"]},
                        }),
                    read_only=False,
                    idempotent=True,
                ),
                self._handle_set_body,
            )
        srv.register_tool(
            McpToolSpec(
                name="go_home",
                description="Return robot actuators to declared neutral home posture.",
                input_schema={"type": "object", "properties": {"command_id": {"type": "string"}}, "additionalProperties": False},
                output_schema=command_receipt_schema(arm_state),
                read_only=False, idempotent=True,
            ),
            self._handle_go_home,
        )
        srv.register_tool(
            McpToolSpec(
                name="hold",
                description="Hold current actuator positions steady for N simulation steps.",
                input_schema={"type": "object", "properties": {"steps": {"type": "integer"}, "command_id": {"type": "string"}}, "additionalProperties": False},
                output_schema=command_receipt_schema(arm_state),
                read_only=False, idempotent=True,
            ),
            self._handle_hold,
        )
        srv.register_tool(
            McpToolSpec(
                name="query_command_status",
                description="Reconcile a previously dispatched command_id from the hardware receipt ledger.",
                input_schema={"type": "object", "required": ["command_id"], "properties": {"command_id": {"type": "string"}}, "additionalProperties": False},
                output_schema={
                    "type": "object", "additionalProperties": False,
                    "properties": {
                        "command_id": {"type": "string"}, "found": {"type": "boolean"}, "ok": {"type": "boolean"},
                        "status": {"type": "string"}, "physical_steps": {"type": "integer"},
                        "violated_limit": {"type": ["string", "null"]}, "telemetry": {"type": "object"},
                    },
                },
                read_only=True, idempotent=True,
            ),
            self._handle_query_command_status,
        )

        # Plane-2 EvidenceScene spatial services (strictly read-only, exposed only when bridge present)
        if self.es_bridge is not None:
            entity_properties = {
                "entity_id": {"type": "string"}, "visibility": {"type": "string"}, "is_residual": {"type": "boolean"},
                "observing_camera_ids": {"type": "array", "items": {"type": "string"}}, "obb": {"type": "object"},
                "mean_lab": {"type": ["array", "null"]}, "dominant_color": {"type": ["string", "null"]},
                "concept_label": {"type": ["string", "null"]}, "label_ambiguity": {"type": "boolean"},
                # `part_of` is a LIST of parent entity ids (evidencescene/volumetric/entity_graph.py builds
                # part_of_map: dict[str, list[str]]); declaring it as string|null made every summary response a
                # contract violation and halted scored episodes.
                "part_of": {"type": ["array", "null"], "items": {"type": "string"}},
                "mask_confidence": {"type": ["number", "null"]},
                "superseded_by_entity_id": {"type": ["string", "null"]},
                "shape_descriptors": {"type": ["object", "null"]}, "metrics": {"type": "object"},
                # A published OBB extent is not self-describing: schema discovery must expose whether it is measured
                # material or conservative inferred space, and the observed height it can be compared against
                # (es-fph / sira-s3vh). A legacy producer publishes null, which stays unspecified.
                "obb_extent_provenance": {"type": ["string", "null"]},
                "obb_extent_underdetermined": {"type": ["string", "null"]},
                "provenance_sources": {"type": ["array", "null"], "items": {"type": "string"}},
                "height": {"type": ["object", "null"]},
            }

            def register_es_tool(
                handler: Callable[..., dict[str, Any]], *, name: str, description: str,
                input_schema: dict[str, Any], output_properties: dict[str, Any], initial_observation: bool = False,
            ) -> None:
                for key, prop in _ES_ENVELOPE_PROPERTIES.items():
                    output_properties.setdefault(key, dict(prop))
                output = {"type": "object", "additionalProperties": False, "properties": output_properties}
                spec = McpToolSpec(
                    name=name, description=description, input_schema=input_schema,
                    output_schema=output,
                    read_only=True, idempotent=True, initial_observation=initial_observation,
                )
                srv.register_tool(spec, self._wrap_es_handler(handler))

            register_es_tool(
                self._handle_es_get_scene_summary,
                name="es_get_scene_summary",
                description="Read EvidenceScene 3D entity states, optional open-vocab concepts, and SceneCursor.",
                input_schema={
                    "type": "object", "additionalProperties": False,
                    "properties": {
                        "entity_id": {"type": "string"}, "refresh": {"type": "boolean"},
                        "concepts": {"type": "array", "description": "Optional list of open-vocabulary noun phrases to segment into 3D entities."},
                    },
                },
                output_properties={
                    "status": {"type": "string"}, "decision": {"type": "string"}, "frame_id": {"type": "string"},
                    "cursor": {"type": ["object", "null"]}, "entity_states_3d": {
                        "type": "object",
                        "additionalProperties": {"type": "object", "properties": entity_properties},
                    },
                    "entity_state": {"type": ["object", "null"], "properties": entity_properties},
                    "entity_lifecycles": {"type": "object"}, "entity_tracks": {"type": "object"}, "support_plane_z_m": {"type": ["number", "null"]},
                    "camera_ids": {"type": "array"}, "ambiguous_entity_ids": {"type": "array"}, "relation_edges": {"type": "array"},
                    "concept_segmenter_available": {"type": "boolean"},
                    "warnings": {"type": "array"},
                    "metrics": {"type": "object"},
                    "reason": {"type": "string"},
                    "source": {"type": "string"},
                    "contract_version": {"type": "string"},
                    "protocol_version": {"type": "string"},
                },
                initial_observation=True,
            )
            register_es_tool(
                self._handle_es_query_pixels,
                name="es_query_pixels",
                description="Back-project calibrated 2D camera pixels into 3D world surface coordinates.",
                input_schema=tool_arguments({"queries": {"type": "array"}}, required=["queries"]),
                output_properties={
                    "status": {"type": "string"},
                    "decision": {"type": "string"},
                    "reason": {"type": "string"},
                    "cursor": {"type": ["object", "null"]},
                    "results": {"type": "array"},
                    "valid_count": {"type": "integer"},
                    "query_count": {"type": "integer"},
                    "support_plane_z_m": {"type": ["number", "null"]},
                    "latency_ms": {"type": "number"},
                    "metrics": {"type": "object"},
                    "source": {"type": "string"},
                },
            )
            register_es_tool(
                self._handle_es_observe_roi,
                name="es_observe_roi",
                description="Inspect calibrated depth, appearance, reference similarity, surface keypoints, and optional symbol readout in a camera ROI.",
                input_schema=tool_arguments({
                    "camera": {"type": "string"},
                    "bbox_px": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4, "description": "Pixel bounds [u0, v0, u1, v1]."},
                    "zoom": {"type": "number"},
                    "reference_rgb_patch": {"type": ["array", "string", "null"], "description": "Optional RGB patch (H,W,3), [R,G,B], or base64 PNG for visual similarity."},
                    "reference_lab": {"type": ["array", "null"], "description": "Optional reference OpenCV Lab [L,a,b] vector."},
                    "read_symbols": {"type": "boolean", "description": "Optional deterministic printed-symbol/digit readout."},
                    "max_keypoints": {"type": "integer"},
                    "cursor": {"type": "object", "description": "Optional retained scene cursor for this observation."},
                }, required=["camera"]),
                output_properties={
                    "status": {"type": "string"}, "decision": {"type": "string"}, "reason": {"type": "string"},
                    "cursor": {"type": ["object", "null"]}, "camera": {"type": "string"}, "camera_id": {"type": "string"},
                    "image_size_hw": {"type": ["array", "null"]}, "bbox_px": {"type": ["array", "null"]},
                    "zoom": {"type": "number"}, "crop_size_hw": {"type": ["array", "null"]},
                    "crop_intrinsics_3x3": {"type": ["array", "null"]}, "valid_depth_fraction": {"type": "number"},
                    "depth_quantiles_m": {"type": ["object", "null"]}, "entities_in_roi": {"type": "array"},
                    "observability": {"type": "string"}, "mean_lab": {"type": ["array", "null"]},
                    "dominant_color": {"type": "string"}, "reference_similarity": {"type": ["object", "null"]},
                    "shape_descriptors": {"type": ["object", "null"]},
                    "surface_keypoints_2d": {"type": "array"}, "surface_keypoints_3d_m": {"type": "array"},
                    "keypoints_status": {"type": "string"}, "symbol_readout": {"type": ["object", "null"]},
                    "available_camera_ids": {"type": "array"}, "latency_ms": {"type": "number"},
                    "metrics": {"type": "object"}, "source": {"type": "string"},
                },
            )
            register_es_tool(
                self._handle_es_query_affordances,
                name="es_query_affordances",
                description=("Top-K 6-DoF contact proposals with IK feasibility. Candidates carry certified "
                             "pregrasp_pose_4x4 and grasp_pose_4x4; bind candidate_id with the receipt-level cursor "
                             "to exclude its contact region."),
                input_schema=tool_arguments({
                    "entity_id": {"type": "string"},
                    "contact_mode": {
                        "type": "string",
                        "enum": ["auto", "antipodal", "rim_pinch", "handle_wrap", "normal_press", "planar_push"],
                    },
                    "keep_upright": {"type": "boolean"},
                    "max_tilt_rad": {"type": "number"},
                    "max_candidates": {"type": "integer"},
                    "arm": {"type": "string", "enum": arm_enum},
                    "intent": {"type": "string"},
                    "prior_label_or_spec_id": {"type": "string"},
                    # Accepted for backward compatibility with existing policies, but IGNORED by the handler: the
                    # embodiment spec is authoritative and a policy must never drive candidate certification.
                    "max_jaw_width_m": {"type": "number"},
                    "preferred_reach_range_m": {"type": "array"},
                    "support_plane_z_m": {"type": "number"},
                }, required=["entity_id"]),
                output_properties={
                    "status": {"type": "string"},
                    "entity_id": {"type": "string"},
                    "contact_mode": {"type": ["string", "null"]},
                    "intent": {"type": ["string", "null"]},
                    "decision": {"type": ["string", "null"]},
                    "reason": {"type": ["string", "null"]},
                    # Plane-1 IK/path answer, reported next to perception's own verdict instead of replacing it.
                    "ik_path_verdict": {"type": ["object", "null"]},
                    # Whether the recommended wrist-camera viewpoint is inside this embodiment's reachable work box.
                    "recommended_viewpoint_reachability": {"type": ["object", "null"]},
                    "cursor": {"type": ["object", "null"]},
                    "scene_cursor": {"type": ["object", "null"]},
                    "best_candidate": _AFFORDANCE_CANDIDATE_SCHEMA,
                    "candidates": _AFFORDANCE_CANDIDATES_SCHEMA,
                    "best_proposal": _AFFORDANCE_CANDIDATE_SCHEMA,
                    "proposals": _AFFORDANCE_CANDIDATES_SCHEMA,
                    "grasp_geometry": _GRASP_GEOMETRY_SCHEMA,
                    "bimanual_candidates": {"type": "array"},
                    "entity_geometry": _ENTITY_GEOMETRY_SCHEMA,
                    "approach_clearance": _APPROACH_CLEARANCE_SCHEMA,
                    "hollow_rim": {"type": ["object", "null"]},
                    "protruding_handle": {"type": ["object", "null"]},
                    "tapered_neck": {"type": ["object", "null"]},
                    "prior_consistency": {"type": ["object", "null"]},
                    "grasp_frame_convention": {"type": ["string", "null"]},
                    "ungraspable_exceeds_jaw_width": {"type": "boolean"},
                    "freshness_status": {"type": ["string", "null"]},
                    "missing_evidence": {"type": "array"},
                    "reobservation_hint": {"type": ["object", "null"]},
                    "metrics": {"type": "object"},
                    "source": {"type": ["string", "null"]},
                    "supporting_observations": {"type": "array"},
                    "decision_clock_id": {"type": ["string", "null"]},
                    "decision_ns": {"type": ["integer", "null"]},
                    "contract_version": {"type": "string"},
                    "protocol_version": {"type": "string"},
                },
            )
            register_es_tool(
                self._handle_es_register_receptacle,
                name="es_register_receptacle",
                description="Register a 3D receptacle cavity or placement surface in EvidenceScene.",
                input_schema={
                    "type": "object", "required": ["receptacle_id"], "additionalProperties": False,
                    "properties": {
                        "receptacle_id": {"type": "string"}, "mode": {"type": "string", "enum": ["container", "tray", "surface"]},
                        "bounds_xy_m": {"type": "array"}, "polygon_xy_m": {"type": "array"},
                        "floor_z_m": {"type": "number"}, "rim_z_m": {"type": "number"}, "entity_id": {"type": "string"},
                    },
                },
                output_properties={
                    "status": {"type": "string"}, "decision": {"type": "string"}, "receptacle_id": {"type": "string"},
                    "region_id": {"type": "string"}, "receptacle": {"type": ["object", "null"]}, "cursor": {"type": ["object", "null"]},
                    "scene_cursor": {"type": ["object", "null"]}, "source": {"type": "string"},
                },
            )
            register_es_tool(
                self._handle_es_propose_drop_slots,
                name="es_propose_drop_slots",
                description="Compute Minkowski collision-free interior drop slots; omit item_yaw_rad to search optimal placement yaw.",
                input_schema={
                    "type": "object", "required": ["region_id"], "additionalProperties": False,
                    "properties": {
                        "region_id": {"type": "string"}, "item_entity_id": {"type": "string"}, "item_footprint_xy_m": {"type": "array"},
                        "item_yaw_rad": {"type": "number", "description": "Optional fixed placement yaw (rad) locking orientation; omit to search optimal yaw."},
                        "max_slots": {"type": "integer"}, "packing_mode": {"type": "string", "enum": ["balanced", "tight", "auto"]},
                        "allow_stable_stacking": {"type": "boolean"}, "arm": {"type": "string", "enum": arm_enum},
                    },
                },
                output_properties={
                    "status": {"type": "string"}, "decision": {"type": ["string", "null"]}, "reason": {"type": ["string", "null"]},
                    "region_id": {"type": ["string", "null"]}, "best_slot": {"type": ["object", "null"]},
                    "slots": {
                        "type": "array",
                        "items": {
                            "type": "object", "additionalProperties": False,
                            "properties": {
                                "slot_index": {"type": "integer"}, "drop_xyz_m": {"type": "array"}, "release_z_m": {"type": "number"},
                                "support_surface_z_m": {"type": "number"}, "recommended_yaw_rad": {"type": ["number", "null"]},
                                "clearance_m": {"type": "number"}, "wall_margin_m": {"type": "number"}, "footprint_wall_clearance_m": {"type": ["number", "null"]},
                                "score": {"type": "number"}, "slot_tier": {"type": "string"}, "placement_mode": {"type": "string"},
                                "is_stacked": {"type": "boolean"}, "visibility": {"type": "string"}, "certifying_camera_id": {"type": ["string", "null"]},
                            },
                        },
                    },
                    "receptacle": {"type": ["object", "null"]}, "free_space": {"type": ["object", "null"]},
                    "visible_cavity_fraction": {"type": ["number", "null"]}, "cursor": {"type": ["object", "null"]},
                    "scene_cursor": {"type": ["object", "null"]}, "missing_evidence": {"type": "array"},
                    "reobservation_hint": {"type": ["object", "null"]}, "metrics": {"type": "object"},
                    "hardware_approval": _HARDWARE_APPROVAL_SCHEMA, "supporting_observations": {"type": "array"},
                    "source": {"type": "string"}, "contract_version": {"type": "string"}, "protocol_version": {"type": "string"},
                },
            )
            register_es_tool(
                self._handle_es_verify_relocation,
                name="es_verify_relocation",
                description="Verify 3D volumetric object relocation between SceneCursors.",
                input_schema={
                    "type": "object", "required": ["entity_id"], "additionalProperties": False,
                    "properties": {"entity_id": {"type": "string"}, "region_id": {"type": "string"}, "before_cursor": {"type": "object"}},
                },
                output_properties={
                    "status": {"type": "string"}, "decision": {"type": "string"}, "kind": {"type": "string"},
                    "passed": {"type": "boolean"}, "confidence": {"type": ["number", "null"]}, "details": {"type": "object"},
                    "reason": {"type": "string"}, "entity_id": {"type": "string"}, "region_id": {"type": ["string", "null"]},
                    "matched_entity_id": {"type": ["string", "null"]}, "matched_centroid_xyz_m": {"type": ["array", "null"]},
                    "added_volume_cm3": {"type": ["number", "null"]}, "cross_id_associated": {"type": "boolean"},
                    "visible_cavity_fraction": {"type": ["number", "null"]}, "before_cursor": {"type": ["object", "null"]},
                    "cursor": {"type": ["object", "null"]}, "scene_cursor": {"type": ["object", "null"]},
                    "missing_evidence": {"type": "array"}, "reobservation_hint": {"type": ["object", "null"]},
                    "metrics": {"type": "object"}, "hardware_approval": _HARDWARE_APPROVAL_SCHEMA,
                    "supporting_observations": {"type": "array"}, "source": {"type": "string"},
                    "contract_version": {"type": "string"}, "protocol_version": {"type": "string"},
                },
            )
            register_es_tool(
                self._handle_es_evaluate_claim,
                name="es_evaluate_claim",
                description=("Evaluate a closed proposition on a cursor-pinned snapshot. status is supported/refuted/unknown; "
                             "unknown is never a pass, so branch on is_supported/is_refuted/is_unknown."),
                input_schema={
                    "type": "object", "required": ["predicate"], "additionalProperties": False,
                    "properties": {
                        "predicate": {"type": "string", "enum": ["holds", "inside", "category", "assigned_name", "present", "retained"]},
                        "entity_id": {"type": ["string", "null"]},
                        "effector": {"type": "object", "required": ["effector_id"], "additionalProperties": False,
                                     "properties": {"effector_id": {"type": "string"}, "robot_id": {"type": "string"}}},
                        "region_id": {"type": ["string", "null"]},
                        "value": {"type": ["string", "null"]},
                        "since": {"type": "object"},
                        "exists": {"type": "boolean"},
                        "cursor": {"type": "object"},
                    },
                },
                output_properties={
                    "reason": {"type": "string"}, "is_supported": {"type": "boolean"}, "is_refuted": {"type": "boolean"},
                    "is_unknown": {"type": "boolean"}, "scope": {"type": ["object", "null"]},
                    "claim": {"type": "object"}, "evidence": {"type": "array"},
                    "reobservation_hint": {"type": ["object", "null"]}, "source": {"type": ["string", "null"]},
                },
            )
            register_es_tool(
                self._handle_es_find_matches,
                name="es_find_matches",
                description=("Enumerate one open role on a snapshot. result_kind complete exposes matches; partial exposes "
                             "known_matches plus partial_reason and may be empty, so it never means 'nothing there'."),
                input_schema={
                    "type": "object", "required": ["predicate"], "additionalProperties": False,
                    "properties": {
                        "predicate": {"type": "string", "enum": ["holds", "inside", "category", "assigned_name", "present"]},
                        "entity_id": {"type": ["string", "null"]},
                        "effector": {"type": "object", "required": ["effector_id"], "additionalProperties": False,
                                     "properties": {"effector_id": {"type": "string"}, "robot_id": {"type": "string"}}},
                        "region_id": {"type": ["string", "null"]},
                        "value": {"type": ["string", "null"]},
                        "cursor": {"type": "object"},
                    },
                },
                output_properties={
                    "result_kind": {"type": "string"}, "reason": {"type": "string"},
                    "matches": {"type": "array"}, "known_matches": {"type": "array"}, "partial_reason": {"type": "string"},
                    "scope": {"type": ["object", "null"]}, "evidence": {"type": "array"},
                    "source": {"type": ["string", "null"]},
                },
            )
            register_es_tool(
                self._handle_es_assess_local_roi_change,
                name="es_assess_local_roi_change",
                description="Verify non-relocating 3D ROI change (buttons, knobs, fill level) between two SceneCursors.",
                input_schema={
                    "type": "object", "required": ["roi_center_xyz_m"], "additionalProperties": False,
                    "properties": {
                        "roi_center_xyz_m": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}, "radius_m": {"type": "number"},
                        "before_cursor": {"type": "object"}, "after_cursor": {"type": "object"},
                        "before_turn": {"type": "integer"}, "after_turn": {"type": "integer"},
                        "camera_ids": {"type": "array"}, "depth_change_threshold_m": {"type": "number"},
                        "appearance_change_threshold": {"type": "number"}, "normal_change_threshold_deg": {"type": "number"},
                    },
                },
                output_properties={
                    "status": {"type": "string"}, "decision": {"type": "string"},
                    "roi_center_xyz_m": {"type": "array"}, "radius_m": {"type": "number"},
                    "before_visibility": {"type": "string"}, "after_visibility": {"type": "string"},
                    "depth_delta_m": {"type": ["number", "null"]}, "signed_height_delta_m": {"type": ["number", "null"]},
                    "volume_change_direction": {"type": ["string", "null"]},
                    "geometric_change_confirmed": {"type": ["boolean", "null"]},
                    "appearance_delta": {"type": ["number", "null"]}, "normal_delta_deg": {"type": ["number", "null"]},
                    "corroborating_cameras": {"type": "array"}, "reobservation_hint": {"type": ["object", "null"]},
                    "reason": {"type": "string"}, "after_cursor": {"type": ["object", "null"]},
                    "available_turns": {"type": "array"}, "source": {"type": ["string", "null"]},
                },
            )
            register_es_tool(
                self._handle_es_query_scene_delta,
                name="es_query_scene_delta",
                description="Measure entity deltas and optional observed co-motion of a target and effector between two SceneCursors.",
                input_schema={
                    "type": "object", "additionalProperties": False,
                    "properties": {
                        "before_cursor": {"type": "object"}, "after_cursor": {"type": "object"},
                        "before_turn": {"type": "integer"}, "after_turn": {"type": "integer"},
                        "entity_ids": {"type": "array"}, "translation_threshold_m": {"type": "number"},
                        "rotation_threshold_deg": {"type": "number"}, "lift_threshold_m": {"type": "number"},
                        "observed_comotion": {
                            "type": "object", "additionalProperties": False,
                            "required": ["entity_id", "effector_id"],
                            "properties": {"entity_id": {"type": "string"}, "effector_id": {"type": "string", "enum": arm_enum}},
                        },
                    },
                },
                output_properties={
                    "status": {"type": "string"}, "decision": {"type": "string"},
                    "before_cursor": {"type": ["object", "null"]}, "after_cursor": {"type": ["object", "null"]},
                    "changed_entity_ids": {"type": "array"}, "unobserved_entity_ids": {"type": "array"},
                    "observed_comotion": _nullable_closed_object({
                        **_nullable_props(
                            strings="status decision kind reason entity_id effector_id freshness_status source",
                            nums="confidence",
                            bools="passed",
                            arrays="missing_evidence supporting_observations",
                        ),
                        "cursor": {"type": ["object", "null"]}, "scene_cursor": {"type": ["object", "null"]},
                        "reobservation_hint": {"type": ["object", "null"]}, "details": {"type": ["object", "null"]},
                        "metrics": {"type": "object", "properties": _nullable_props(
                            strings="observed_comotion camera_id",
                            nums="expected_surface_motion_m max_patch_motion_residual_m",
                            arrays="observation_ids",
                        )},
                    }),
                    "entity_deltas": {"type": "object"}, "latency_ms": {"type": ["number", "null"]},
                    "reason": {"type": "string"}, "available_turns": {"type": "array"},
                    "source": {"type": ["string", "null"]},
                },
            )
            register_es_tool(
                self._handle_es_check_swept_clearance,
                name="es_check_swept_clearance",
                description="Query tri-state 3D swept trajectory clearance (clear, blocked, unknown).",
                input_schema={
                    "type": "object", "required": ["waypoints"], "additionalProperties": False,
                    "properties": {
                        "waypoints": {"type": "array"}, "effector_id": {"type": "string"}, "held_entity_id": {"type": "string", "description": "Proposed payload to include in the sweep. Only a confirmed attachment permits held-entity occupancy exclusion."},
                        "exclude_entity_ids": {"type": "array", "description": "Diagnostic-only; unconfirmed exclusions never remove foreign occupancy or certify operational motion (cannot return clear)."}, "exclude_goal_radius_m": {"type": "number"}, "exclude_target_xyz_m": {"type": "array"},
                        "contact_candidate": {"type": "object", "additionalProperties": False, "description": "Bind a certified affordance candidate: candidate_id plus the cursor where it was registered. Any binding failure returns unknown.",
                                              "properties": {"candidate_id": {"type": "string"}, "cursor": {"type": "object"}, "entity_id": {"type": "string"}}, "required": ["candidate_id", "cursor"]},
                    },
                },
                output_properties={
                    "decision": {"type": "string"}, "raw_decision": {"type": "string"}, "unknown_cause": {"type": ["string", "null"]},
                    "reason": {"type": "string"}, "measured_collision_detected": {"type": "boolean"}, "blocking_entity_id": {"type": ["string", "null"]},
                    "collision_phase": {"type": ["string", "null"]}, "first_blocking_segment": {"type": ["integer", "null"]},
                    "segments": {"type": "array"}, "attachment_dependent": {"type": ["boolean", "null"]},
                    "first_blocking_xyz_m": {"type": ["array", "null"]}, "min_clearance_m": {"type": ["number", "null"]},
                    **sweep_progress,
                    "distance_to_goal_m": {"type": ["number", "null"]}, "observed_free_ratio": {"type": ["number", "null"]},
                    "cursor": {"type": ["object", "null"]}, "scene_cursor": {"type": ["object", "null"]}, "reobservation_hint": reobservation_hint,
                    "metrics": {"type": "object"}, "source": {"type": "string"}, "latency_ms": {"type": ["number", "null"]},
                    "held_entity_ids_excluded": {"type": "array"}, "spatial_excluded_held_entity_ids": {"type": "array"},
                    "used_merged_region_memory": {"type": "boolean"}, "merged_region_free_probes": {"type": "integer"}, "merged_region_ids_used": {"type": "array"},
                    "candidate_id": {"type": ["string", "null"]}, "excluded_contact_region": {"type": ["object", "null"]},
                },
            )
            register_es_tool(
                self._handle_es_query_articulation,
                name="es_query_articulation",
                description="Measure revolute or prismatic fixture articulation state and axes in 3D.",
                input_schema=tool_arguments({
                    "fixture_id": {"type": "string"},
                    "kind": {"type": "string", "enum": ["auto", "revolute", "prismatic"]},
                    "hinge_xyz_m": {"type": "array"},
                    "axis_xyz": {"type": "array"},
                    "before_cursor": {"type": "object"},
                }, required=["fixture_id"]),
                output_properties={
                    "status": {"type": "string"}, "fixture_id": {"type": "string"}, "kind": {"type": "string"},
                    "state": {"type": "string"}, "decision": {"type": "string"}, "reason": {"type": "string"},
                    **_nullable_props(
                        nums="opening_m opening_angle_rad opening_angle_deg confidence",
                        arrays="hinge_xyz_m axis_xyz contact_xyz_m pull_direction_xyz approach_xyz_m panel_point_xyz_m swing_approach_xyz_m",
                        strings="freshness_status source decision_clock_id",
                    ),
                    "registered": {"type": "boolean"}, "cursor": {"type": ["object", "null"]},
                    "scene_cursor": {"type": ["object", "null"]}, "missing_evidence": {"type": "array"},
                    "reobservation_hint": {"type": ["object", "null"]}, "metrics": {"type": "object"},
                    "supporting_observations": {"type": "array"}, "decision_ns": {"type": ["integer", "null"]},
                    "contract_version": {"type": "string"}, "protocol_version": {"type": "string"},
                },
            )
            register_es_tool(
                self._handle_es_query_precision_feature,
                name="es_query_precision_feature",
                description="Fit sub-centimeter bimodal foreground precision geometry in a 3D ROI.",
                input_schema=tool_arguments({
                    "roi_center_xyz_m": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                    "radius_m": {"type": "number"},
                    "expected_kind": {"type": "string"},
                    "camera_ids": {"type": "array"},
                    "min_separation_m": {"type": "number"},
                    "male_pose": {
                        "type": "object",
                        "description": "Measured male feature pose {center_xyz_m, axis_unit_xyz} for coaxial mating evaluation.",
                    },
                    "target_insertion_depth_m": {"type": "number"},
                    "max_radial_error_m": {"type": "number"},
                    "max_tilt_deg": {"type": "number"},
                    "cursor": {"type": "object", "description": "Optional SceneCursor to pin the measurement."},
                }, required=["roi_center_xyz_m"]),
                output_properties={
                    "status": {"type": "string"}, "decision": {"type": "string"},
                    "bimodal": {"type": ["object", "null"]}, "precision_feature": {"type": ["object", "null"]},
                    "mating_alignment": {"type": ["object", "null"]}, "roi_center_xyz_m": {"type": "array"},
                    "radius_m": {"type": "number"}, "cursor": {"type": ["object", "null"]},
                    "scene_cursor": {"type": ["object", "null"]}, "source": {"type": "string"},
                },
            )

        if self.include_harness_tools:
            srv.register_tool(
                McpToolSpec(
                    name="reset_task",
                    description="Harness-only dev tool: reset task episode and seed.",
                    input_schema=tool_arguments({"task_id": {"type": "string"}, "seed": {"type": "integer"}}),
                    output_schema={
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "ok": {"type": "boolean"},
                            "status": {"type": "string"},
                            "task_id": {"type": ["string", "null"]},
                            "seed": {"type": ["integer", "null"]},
                            "identity_verified": {"type": "boolean"},
                            "instruction": {"type": "string"},
                        },
                    },
                    read_only=False,
                    idempotent=True,
                ),
                self._handle_reset_task,
            )
            srv.register_tool(
                McpToolSpec(
                    name="verify_task",
                    description="Harness-only dev tool: run isolated post-episode verification.",
                    input_schema={"type": "object", "properties": {}, "additionalProperties": False},
                    output_schema={
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "passed": {"type": "boolean"},
                            "evidence_source": {"type": "string"},
                            "metrics": {"type": "object"},
                            "summary": {"type": "string"},
                            "detail": {"type": "string"},
                        },
                    },
                    read_only=True,
                    idempotent=True,
                ),
                self._handle_verify_task,
            )

        srv.register_resource(
            McpResourceSpec(
                uri=self.spec.urdf_uri,
                name="Robot Embodiment URDF",
                description="Hardware URDF XML declared by Plane-1 RobotDriver.",
                mime_type="application/xml",
            ),
            lambda: (
                "application/xml",
                self.spec.urdf_xml or f'<?xml version="1.0"?><robot name="{self.spec.embodiment_id}"/>',
            ),
        )
        srv.register_resource(
            McpResourceSpec(
                uri="sira://robot/embodiment",
                name="Robot Embodiment Spec",
                description="Structured hardware embodiment metadata JSON.",
                mime_type="application/json",
            ),
            lambda: ("application/json", json.dumps(self.spec.to_dict())),
        )
        fetch_cam = getattr(self.driver, "fetch_camera_image", None)
        if callable(fetch_cam):
            for cam_name in self.spec.cameras:
                def _make_cam_reader(cname: str = str(cam_name)) -> Callable[[], tuple[str, bytes | str]]:
                    def _read() -> tuple[str, bytes | str]:
                        f = fetch_cam(cname)
                        return ("text/plain", f"Camera {cname} unavailable") if (not f or not f[0]) else (str(f[1]), bytes(f[0]))
                    return _read
                srv.register_resource(McpResourceSpec(uri=f"sira://cameras/{cam_name}", name=f"Robot Camera ({cam_name})", description=f"Calibrated RGB camera view `{cam_name}`.", mime_type="image/jpeg"), _make_cam_reader())
