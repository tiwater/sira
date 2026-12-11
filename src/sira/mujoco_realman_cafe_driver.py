"""Standalone Plane-1 MuJoCo driver for the Dual-Arm RealMan RM75 Drip-Cafe workstation.

Plane-1 pure MuJoCo physics I/O, 7-DoF dual-arm Jacobian IK (`left_arm`, `right_arm`),
4-bar parallel-jaw gripper actuation, local safety interlocks, multi-camera rendering,
Three.js `sira.sim_scene.v1` export, and Plane-3 `SiraCanonicalMcpHost` delegation
(zero composite manipulation macros, zero custom vision/LLM code).
"""
from __future__ import annotations

import atexit, base64, hashlib, io, json, math, os, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

if not os.environ.get("MUJOCO_GL") and not os.environ.get("DISPLAY"):
    os.environ["MUJOCO_GL"] = "egl"

from .config import SceneConfig
from .contact_guard import ContactGuardSpec, ProprioceptiveContactMonitor, capture_contact_tare
from .contracts import digest
from .edge_adapter import (
    CapabilityCheckResult,
    DiscoveredCapabilities,
    ReconciliationResult,
    SceneObservationResult,
)
from .journal import Journal
from .robot_driver import ActuatorCommand, ActuatorReceipt, EmbodimentSpec, RawSensorBundle

REALMAN_ASSET_DIR = Path(__file__).resolve().parents[2] / "assets" / "robots" / "realman_rm75_dual"
REALMAN_SCENE_XML = REALMAN_ASSET_DIR / "scene.xml"
REALMAN_URDF_PATH = REALMAN_ASSET_DIR / "robot.urdf"

LEFT_READY_Q: tuple[float, ...] = (0.4432, -1.2798, -1.4674, -1.6361, -0.5495, -0.4257, -0.2883)
RIGHT_READY_Q: tuple[float, ...] = (0.2603, -0.9847, 0.0350, -1.6946, -1.3314, 1.4220, -2.0113)
WORKSPACE_BOUNDS_M: dict[str, list[float]] = {"x": [0.18, 0.72], "y": [-0.46, 0.46], "z": [0.86, 1.32]}

REALMAN_CAFE_TASKS: dict[str, dict[str, Any]] = {
    "pour_coffee_midair": {
        "task_id": "pour_coffee_midair", "title": "RealMan Dual-Arm · Mid-Air Coffee Pour (Left Carafe -> Right Cup)", "rounds": 2, "default_seed": 0,
        "instruction": "Use the left arm to grasp the glass coffee carafe from the drip coffee maker, use the right arm to extract the bottom kraft paper cup from the vertical cup dispenser, and hold both in mid-air while tilting the carafe spout over the cup rim to perform a steady coffee pour.",
    },
    "extract_cup_and_carafe": {
        "task_id": "extract_cup_and_carafe", "title": "RealMan Dual-Arm · Extract Paper Cup & Withdraw Coffee Carafe", "rounds": 2, "default_seed": 0,
        "instruction": "Use the right arm to extract the bottom kraft paper cup from the vertical cup dispenser onto the counter, and use the left arm to grasp the glass coffee carafe handle and withdraw it cleanly from the drip coffee maker.",
    },
    "extract_paper_cup": {
        "task_id": "extract_paper_cup", "title": "RealMan Right Arm · Extract Protruding Kraft Paper Cup", "rounds": 2, "default_seed": 0,
        "instruction": "Pull the bottom protruding kraft paper cup cleanly out of the vertical drop-down cup dispenser and set it upright on the workstation counter.",
    },
    "withdraw_coffee_carafe": {
        "task_id": "withdraw_coffee_carafe", "title": "RealMan Left Arm · Withdraw Glass Coffee Carafe from Brewer", "rounds": 2, "default_seed": 0,
        "instruction": "Grasp the vertical handle of the glass coffee carafe in the drip coffee maker and withdraw the carafe cleanly onto the open workstation counter.",
    },
}

_ARM_PREFIX = {"left_arm": "l", "right_arm": "r"}
_ARM_SITE = {"left_arm": "left_tcp", "right_arm": "right_tcp"}
_ARM_PAD_SITES = {"left_arm": ("left_left_pad", "left_right_pad"), "right_arm": ("right_left_pad", "right_right_pad")}
_ARM_CTRL_OFFSET = {"left_arm": 0, "right_arm": 8}
_ARM_GRIP_CTRL = {"left_arm": 7, "right_arm": 15}
_CAMERAS: tuple[str, ...] = ("overview", "head_cam", "left_wrist", "right_wrist", "front_view")
_RGBD_CAMERAS: tuple[str, ...] = ("head_cam", "overview", "left_wrist", "right_wrist")
_GRIPPER_PRESET_RATIO = {"open": 1.0, "flat": 1.0, "point": 0.45, "pinch": 0.35, "wrap": 0.15, "close": 0.0}
_TOOL_MESH_CACHE: dict[tuple[int, int, int], tuple[float, tuple[tuple[Any, Any, float], ...]]] = {}


def _mesh_contains_points(verts: Any, faces: Any, pts: Any) -> Any:
    import numpy as np
    tris, ray = verts[faces], np.array([1.0, 1.37e-4, 2.71e-4], dtype=np.float64)
    v0, e1, e2 = tris[:, 0], tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    h = np.cross(ray[None, :], e2); a = np.einsum("ij,ij->i", e1, h); valid = np.abs(a) > 1e-12
    v0, e1, e2, h, inv_a = v0[valid], e1[valid], e2[valid], h[valid], 1.0 / a[valid]
    vy, vz = np.stack([v0[:, 1], v0[:, 1] + e1[:, 1], v0[:, 1] + e2[:, 1]], axis=1), np.stack([v0[:, 2], v0[:, 2] + e1[:, 2], v0[:, 2] + e2[:, 2]], axis=1)
    pi, ti = np.nonzero((pts[:, 1:2] >= vy.min(1) - 1e-3) & (pts[:, 1:2] <= vy.max(1) + 1e-3) & (pts[:, 2:3] >= vz.min(1) - 1e-3) & (pts[:, 2:3] <= vz.max(1) + 1e-3))
    if len(pi) == 0: return np.zeros(len(pts), dtype=bool)
    s = pts[pi] - v0[ti]; u = inv_a[ti] * np.einsum("ij,ij->i", s, h[ti]); ok = (u >= 0.0) & (u <= 1.0)
    pi, ti, s, u = pi[ok], ti[ok], s[ok], u[ok]
    q = np.cross(s, e1[ti]); v = inv_a[ti] * (q @ ray); ok2 = (v >= 0.0) & (u + v <= 1.0)
    t = inv_a[ti[ok2]] * np.einsum("ij,ij->i", e2[ti[ok2]], q[ok2])
    return (np.bincount(pi[ok2][t > 1e-9], minlength=len(pts)) % 2) == 1


def _tool_mesh_geometry(model: Any, gid: int) -> tuple[float, tuple[tuple[Any, Any, float], ...]]:
    """Compute vertex-enclosing cross-section radius and strictly-interior core capsules for watertight tool meshes."""
    import numpy as np
    mid = int(model.geom_dataid[gid])
    vadr, vnum, fadr, fnum = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid]), int(model.mesh_faceadr[mid]), int(model.mesh_facenum[mid])
    key = (mid, vnum, fnum)
    if key in _TOOL_MESH_CACHE: return _TOOL_MESH_CACHE[key]
    verts, faces = np.asarray(model.mesh_vert[vadr:vadr + vnum], dtype=np.float64), np.asarray(model.mesh_face[fadr:fadr + fnum], dtype=np.int32)
    off, half = model.geom_aabb[gid, :3], model.geom_aabb[gid, 3:]
    small, mid_ax, long_ax = np.argsort(half)
    cyl_r = float(np.max(np.hypot(verts[:, small] - off[small], verts[:, mid_ax] - off[mid_ax])))
    edges = np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    if not bool(np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2)):
        _TOOL_MESH_CACHE[key] = (cyl_r, ()); return _TOOL_MESH_CACHE[key]
    lo, hi, rem = verts.min(axis=0), verts.max(axis=0), [i for i in range(3) if i != int(long_ax)]
    g0, g1, gl = np.linspace(lo[rem[0]] + 5e-4, hi[rem[0]] - 5e-4, 9), np.linspace(lo[rem[1]] + 5e-4, hi[rem[1]] - 5e-4, 9), np.linspace(lo[long_ax] + 1e-3, hi[long_ax] - 1e-3, 13)
    grid = np.stack(np.meshgrid(g0, g1, gl, indexing="ij"), axis=-1).reshape(-1, 3)
    pts = np.empty_like(grid); pts[:, rem[0]], pts[:, rem[1]], pts[:, long_ax] = grid[:, 0], grid[:, 1], grid[:, 2]
    ins, surf, cands = _mesh_contains_points(verts, faces, pts).reshape(9, 9, 13), np.vstack([verts, verts[faces].mean(axis=1)]), []
    for i in range(9):
        for j in range(9):
            k = 0
            while k < 13:
                if not ins[i, j, k]: k += 1; continue
                k0 = k
                while k < 13 and ins[i, j, k]: k += 1
                if k - k0 >= 3:
                    p0, p1 = np.zeros(3), np.zeros(3)
                    p0[rem[0]], p0[rem[1]], p0[long_ax], p1[rem[0]], p1[rem[1]], p1[long_ax] = g0[i], g1[j], gl[k0], g0[i], g1[j], gl[k - 1]
                    r = float(np.sqrt(np.min(np.sum((np.linspace(p0, p1, 7)[:, None, :] - surf[None, :, :]) ** 2, axis=2)))) * 0.75
                    if r >= 3e-4: cands.append((float(np.linalg.norm(p1 - p0)) * r, p0, p1, r))
    chosen, angs = [], np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False)
    for _, p0, p1, r in sorted(cands, key=lambda item: -item[0]):
        u = (p1 - p0) / max(float(np.linalg.norm(p1 - p0)), 1e-9)
        v1 = np.cross(u, np.array([1.0, 0.0, 0.0]) if abs(float(u[0])) < 0.9 else np.array([0.0, 1.0, 0.0]))
        v1 /= np.linalg.norm(v1); ring = r * (np.cos(angs)[:, None] * v1 + np.sin(angs)[:, None] * np.cross(u, v1))
        shell = np.vstack([p0 - u * r, p1 + u * r, (np.linspace(p0, p1, 5)[:, None, :] + ring[None, :, :]).reshape(-1, 3)])
        if not bool(np.all(_mesh_contains_points(verts, faces, shell))): continue
        if any(float(np.linalg.norm(0.5 * (p0 + p1) - 0.5 * (cp0 + cp1))) < 0.006 for cp0, cp1, _ in chosen): continue
        chosen.append((p0, p1, r))
        if len(chosen) >= 4: break
    _TOOL_MESH_CACHE[key] = (cyl_r, tuple(chosen))
    return _TOOL_MESH_CACHE[key]


def _axes_to_rot(app: Sequence[float], jaw: Sequence[float]) -> Any:
    import numpy as np
    tz = np.asarray(app, dtype=np.float64); tz = tz / max(1e-9, float(np.linalg.norm(tz)))
    tx = np.asarray(jaw, dtype=np.float64); tx = tx - float(np.dot(tx, tz)) * tz
    if float(np.linalg.norm(tx)) < 1e-6:
        tx = np.cross(tz, np.array([0.0, 0.0, 1.0]) if abs(float(tz[2])) < 0.9 else np.array([0.0, 1.0, 0.0]))
    tx = tx / max(1e-9, float(np.linalg.norm(tx)))
    return np.column_stack([tx, np.cross(tz, tx), tz])


def _so3_log(R_err: Any) -> Any:
    import numpy as np
    ang = math.acos(max(-1.0, min(1.0, 0.5 * (float(np.trace(R_err)) - 1.0))))
    if ang < 1e-6: return np.zeros(3, dtype=np.float64)
    if ang > math.pi - 1e-3:
        M = R_err + np.eye(3, dtype=np.float64)
        col = M[:, int(np.argmax(np.linalg.norm(M, axis=0)))]
        return ang * (col / max(1e-9, float(np.linalg.norm(col))))
    return (ang / (2.0 * math.sin(ang))) * np.array([R_err[2, 1] - R_err[1, 2], R_err[0, 2] - R_err[2, 0], R_err[1, 0] - R_err[0, 1]], dtype=np.float64)


def _so3_exp(w: Any) -> Any:
    import numpy as np
    ang = float(np.linalg.norm(w))
    if ang < 1e-9: return np.eye(3, dtype=np.float64)
    u = w / ang
    K = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)


def _rot_jaw_about_app(app: Sequence[float], jaw: Sequence[float], roll: float) -> list[float]:
    ax, ay, az = float(app[0]), float(app[1]), float(app[2])
    an = math.sqrt(ax * ax + ay * ay + az * az) or 1.0
    ax, ay, az = ax / an, ay / an, az / an
    jx, jy, jz = float(jaw[0]), float(jaw[1]), float(jaw[2])
    c, s = math.cos(roll), math.sin(roll)
    cx, cy, cz = ay * jz - az * jy, az * jx - ax * jz, ax * jy - ay * jx
    dot = ax * jx + ay * jy + az * jz
    return [jx * c + cx * s + ax * dot * (1.0 - c), jy * c + cy * s + ay * dot * (1.0 - c), jz * c + cz * s + az * dot * (1.0 - c)]


def _parse_waypoint(wp: Any, *, arm: str) -> tuple[list[float], list[float], list[float]]:
    sign = 1.0 if arm == "left_arm" else -1.0
    default_app, default_jaw = [1.0, 0.0, 0.0], [0.0, sign, 0.0]
    if isinstance(wp, Mapping):
        p4 = wp.get("pose_4x4") or wp.get("se3_4x4")
        if isinstance(p4, Sequence) and len(p4) == 4 and all(isinstance(r, Sequence) and len(r) == 4 for r in p4):
            return [float(p4[0][3]), float(p4[1][3]), float(p4[2][3])], [float(p4[0][2]), float(p4[1][2]), float(p4[2][2])], [float(p4[0][0]), float(p4[1][0]), float(p4[2][0])]
        raw_xyz = wp.get("xyz_m") or wp.get("xyz") or wp.get("position")
        if not isinstance(raw_xyz, Sequence) or len(raw_xyz) < 3:
            raise ValueError(f"Waypoint dict missing xyz_m: {wp!r}")
        xyz = [float(raw_xyz[0]), float(raw_xyz[1]), float(raw_xyz[2])]
        app, jaw = list(default_app), list(default_jaw)
        orient = wp.get("orientation")
        r3 = (orient.get("rot_3x3") if isinstance(orient, Mapping) else None) or wp.get("rot_3x3")
        if isinstance(r3, Sequence) and len(r3) == 3 and all(isinstance(r, Sequence) and len(r) == 3 for r in r3):
            app = [float(r3[0][2]), float(r3[1][2]), float(r3[2][2])]
            jaw = [float(r3[0][0]), float(r3[1][0]), float(r3[2][0])]
        elif isinstance(orient, Mapping):
            if isinstance(orient.get("approach_axis_xyz"), Sequence) and len(orient["approach_axis_xyz"]) >= 3:
                app = [float(orient["approach_axis_xyz"][i]) for i in range(3)]
            if isinstance(orient.get("jaw_open_axis_xyz"), Sequence) and len(orient["jaw_open_axis_xyz"]) >= 3:
                jaw = [float(orient["jaw_open_axis_xyz"][i]) for i in range(3)]
            if orient.get("roll_rad") is not None:
                jaw = _rot_jaw_about_app(app, jaw, float(orient["roll_rad"]))
        else:
            if wp.get("yaw_rad") is not None or wp.get("pitch_rad") is not None:
                yaw, pitch = float(wp.get("yaw_rad") or 0.0), float(wp.get("pitch_rad") or 0.0)
                cp, sp, cy, sy = math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
                app, jaw = [cp * cy, cp * sy, -sp], [-sign * sy, sign * cy, 0.0]
            if wp.get("roll_rad") is not None:
                jaw = _rot_jaw_about_app(app, jaw, float(wp["roll_rad"]))
        return xyz, app, jaw
    if isinstance(wp, Sequence) and not isinstance(wp, (str, bytes)):
        if len(wp) == 4 and all(isinstance(r, Sequence) and len(r) == 4 for r in wp):
            return [float(wp[0][3]), float(wp[1][3]), float(wp[2][3])], [float(wp[0][2]), float(wp[1][2]), float(wp[2][2])], [float(wp[0][0]), float(wp[1][0]), float(wp[2][0])]
        if len(wp) >= 3:
            xyz = [float(wp[0]), float(wp[1]), float(wp[2])]
            if len(wp) >= 4:
                yaw = float(wp[3])
                return xyz, [math.cos(yaw), math.sin(yaw), 0.0], [-sign * math.sin(yaw), sign * math.cos(yaw), 0.0]
            return xyz, default_app, default_jaw
    raise ValueError(f"Unsupported waypoint format: {wp!r}")


class MuJoCoRealManCafeHostDriver:
    """Thread-safe Plane-1 MuJoCo host driver for Dual-Arm RealMan RM75 Drip-Cafe."""

    driver_name = "mujoco_realman_cafe"
    evidence_source = "simulator"
    ALLOWED_METHODS: tuple[str, ...] = ("get_robot_state", "preview_motion", "move_arms", "set_gripper", "go_home", "hold", "query_command_status", "reset_task", "verify_task")

    def __init__(self, config: SceneConfig | None = None, *, default_task: str = "pour_coffee_midair", max_episode_steps: int = 80) -> None:
        self.config = config
        self._lock = threading.RLock()
        self._task_id = default_task if default_task in REALMAN_CAFE_TASKS else "pour_coffee_midair"
        self._seed, self._step_id, self._step_seq, self._max_episode_steps, self._confirmed_episode = 0, 0, 0, int(max_episode_steps), None
        self._contract_sha = digest(list(self.ALLOWED_METHODS))
        self._command_ledger: dict[str, dict[str, Any]] = {}
        self._command_payload_keys: dict[str, str] = {}
        self._last_command: dict[str, Any] = {"command_id": None, "status": "idle", "steps": []}
        self._local_mcp_host = None
        self._last_clearance = None
        self._sim_scene_cache: dict[str, Any] | None = None
        self._rgbd_cache: tuple[int, tuple[Any, ...], dict[str, tuple[Any, ...]]] | None = None
        self._urdf_xml = REALMAN_URDF_PATH.read_text(encoding="utf-8") if REALMAN_URDF_PATH.is_file() else ""
        self._urdf_sha = digest(self._urdf_xml) if self._urdf_xml else ""
        self._egl_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="realman-egl")
        self._mj = self._model = self._data = self._ik_data = self._cam_renderer = self._view_renderer = None
        self._arm_jids: dict[str, list[int]] = {}; self._arm_qadr: dict[str, list[int]] = {}; self._arm_vadr: dict[str, list[int]] = {}
        self._site_ids: dict[str, int] = {}; self._body_ids: dict[str, int] = {}
        self._init_carafe_pos, self._init_cup_pos = [0.568, 0.240, 0.890], [0.525, -0.145, 0.946]
        self._pour_steps, self._max_carafe_tilt_deg, self._min_spout_rim_xy_m = 0, 0.0, 9.99

        def _init_sim() -> None:
            import mujoco as mj
            if not REALMAN_SCENE_XML.is_file(): raise FileNotFoundError(f"RealMan scene MJCF missing: {REALMAN_SCENE_XML}")
            self._mj, self._model = mj, mj.MjModel.from_xml_path(str(REALMAN_SCENE_XML))
            self._data, self._ik_data = mj.MjData(self._model), mj.MjData(self._model)
            self._cam_renderer, self._view_renderer = mj.Renderer(self._model, height=360, width=480), mj.Renderer(self._model, height=360, width=640)
            self._tool_geom_ids = {arm: [g for g in range(self._model.ngeom)
                                         if self._model.geom(g).name.startswith((pref + "tool_", arm.split("_")[0] + "_d435_"))]
                                   for arm, pref in _ARM_PREFIX.items()}
            self._tool_mesh_info = {g: _tool_mesh_geometry(self._model, g) for gids in self._tool_geom_ids.values()
                                    for g in gids if int(self._model.geom_type[g]) == int(mj.mjtGeom.mjGEOM_MESH)}
            for arm, pref in _ARM_PREFIX.items():
                jids = [mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_JOINT, f"{pref}_joint_{i}") for i in range(1, 8)]
                self._arm_jids[arm], self._arm_qadr[arm], self._arm_vadr[arm] = jids, [int(self._model.jnt_qposadr[j]) for j in jids], [int(self._model.jnt_dofadr[j]) for j in jids]
            for sname in ("left_tcp", "right_tcp", "left_left_pad", "left_right_pad", "right_left_pad", "right_right_pad", "carafe_handle_grasp", "carafe_spout", "paper_cup_grasp", "pour_target_site"):
                self._site_ids[sname] = int(mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_SITE, sname))
            for bname in ("coffee_carafe", "paper_cup", "counter", "blue_drip_mat"):
                self._body_ids[bname] = int(mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_BODY, bname))
            self._verifier_grips = [
                [[frozenset((self._model.geom(f"{arm}tool_{side}_pad_col").id, self._model.geom(target).id))
                  for target in targets] for side in ("L", "R")]
                for arm, targets in (("l", ("carafe_handle_col",)), ("l", ("carafe_handle_col", "carafe_base_col")), ("r", ("cup_col_body", "cup_col_rim")))
            ]
            rb_root = int(mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_BODY, "base_link"))
            rb_bodies: set[int] = set()
            for b in range(1, self._model.nbody):
                cur = b
                while cur > 0:
                    if cur == rb_root: rb_bodies.add(b); break
                    cur = int(self._model.body_parentid[cur])
            self._robot_geom_ids = frozenset(g for g in range(self._model.ngeom) if int(self._model.geom_bodyid[g]) in rb_bodies)
            self._pad_geom_ids = {arm: (int(mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_GEOM, f"{pref}tool_R_pad_col")), int(mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_GEOM, f"{pref}tool_L_pad_col"))) for arm, pref in _ARM_PREFIX.items()}
            self._init_robot_depth_renderer()
            self._reset_sim_unlocked(seed=self._seed)

        self._egl_executor.submit(_init_sim).result(timeout=30.0)
        atexit.register(self.close)

    def _run_egl(self, fn: Callable[[], Any], *, timeout: float = 30.0) -> Any: return self._egl_executor.submit(fn).result(timeout=timeout)

    def close(self) -> None:
        def _cleanup() -> None:
            for attr in ("_cam_renderer", "_view_renderer", "_robot_renderer"):
                ren = getattr(self, attr, None)
                if ren is not None:
                    try: ren.close()
                    except Exception: pass  # noqa: BLE001
                    setattr(self, attr, None)
        try: self._egl_executor.submit(_cleanup).result(timeout=3.0)
        except Exception: pass  # noqa: BLE001
        self._egl_executor.shutdown(wait=False)
        if self._local_mcp_host is not None:
            self._local_mcp_host.es_bridge.close()
            self._local_mcp_host = None

    def new_verification_driver(self) -> MuJoCoRealManCafeHostDriver: return MuJoCoRealManCafeHostDriver(self.config, default_task=self._task_id)

    # ---- Pure-MJCF Physics & Dual-Arm Damped-Least-Squares IK ----

    def _reset_sim_unlocked(self, *, seed: int = 0) -> None:
        import numpy as np

        mj = self._mj
        with self._lock:
            mj.mj_resetData(self._model, self._data)
            for idx, val in enumerate(LEFT_READY_Q):
                self._data.qpos[self._arm_qadr["left_arm"][idx]] = val
                self._data.ctrl[idx] = val
            for idx, val in enumerate(RIGHT_READY_Q):
                self._data.qpos[self._arm_qadr["right_arm"][idx]] = val
                self._data.ctrl[8 + idx] = val
            self._data.ctrl[7] = 0.0
            self._data.ctrl[15] = 0.0
            if int(seed) != 0:
                rng = np.random.default_rng(int(seed))
                c_jid = mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_JOINT, "coffee_carafe_free")
                c_adr = int(self._model.jnt_qposadr[c_jid])
                self._data.qpos[c_adr + 0] += float(rng.uniform(-0.012, 0.012))
                self._data.qpos[c_adr + 1] += float(rng.uniform(-0.012, 0.012))
            mj.mj_forward(self._model, self._data)
            for _ in range(180):
                mj.mj_step(self._model, self._data)
            # A fixed warm-up is not enough: free bodies can still be sliding when the episode starts (measured:
            # the carafe drifted a further 37 mm with NO robot command). Settle until the free bodies are at rest
            # so the episode begins from a static world and only the robot can displace anything. Bounded and
            # unscored -- reset is not part of the episode.
            _free = [self._body_ids[n] for n in ("coffee_carafe", "paper_cup") if n in self._body_ids]
            _prev = [np.array(self._data.xpos[b], dtype=float) for b in _free]
            _still, _settled = 0, 0
            while _settled < 6000 and _still < 30:
                mj.mj_step(self._model, self._data); _settled += 1
                _cur = [np.array(self._data.xpos[b], dtype=float) for b in _free]
                _delta = max((float(np.max(np.abs(c - q))) for c, q in zip(_cur, _prev)), default=0.0)
                _prev = _cur
                _still = _still + 1 if _delta < 1e-5 else 0
            self._last_reset_settle_steps = 180 + _settled
            mj.mj_forward(self._model, self._data)
            self._init_carafe_pos = [float(x) for x in self._data.xpos[self._body_ids["coffee_carafe"]]]
            self._init_cup_pos = [float(x) for x in self._data.xpos[self._body_ids["paper_cup"]]]
            self._pour_streak, self._withdrew_with_handle, self._handle_engaged_in_brewer = 0, False, False
            self._pour_steps, self._max_carafe_tilt_deg, self._min_spout_rim_xy_m = 0, 0.0, 9.99
            self._step_id, self._step_seq, self._rgbd_cache = 0, self._step_seq + 1, None
            self._sensor_clock_id = f"mujoco_sim:{self._step_seq}"
            self._command_ledger.clear()
            self._command_payload_keys.clear()

    def _step_scored_physics_unlocked(self) -> None:
        self._mj.mj_step(self._model, self._data)
        self._update_pour_telemetry_unlocked()

    def _update_pour_telemetry_unlocked(self) -> None:
        cpos = self._data.xpos[self._body_ids["coffee_carafe"]]
        cR = self._data.xmat[self._body_ids["coffee_carafe"]].reshape(3, 3)
        spos = self._data.site_xpos[self._site_ids["carafe_spout"]]
        ppos = self._data.xpos[self._body_ids["paper_cup"]]
        pR = self._data.xmat[self._body_ids["paper_cup"]].reshape(3, 3)
        cup_rim = [float(ppos[i] + pR[i, 2] * 0.0955) for i in range(3)]
        cup_disp = math.hypot(float(ppos[0]) - self._init_cup_pos[0], float(ppos[1]) - self._init_cup_pos[1])
        carafe_air = float(cpos[2]) >= 0.935 and float(cpos[0]) < 0.515
        cup_air = float(ppos[2]) >= 0.890 and cup_disp >= 0.055 and float(pR[2, 2]) >= 0.72
        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(cR[2, 2])))))
        spout_xy = math.hypot(float(spos[0]) - cup_rim[0], float(spos[1]) - cup_rim[1])
        spout_dz = float(spos[2]) - cup_rim[2]
        contact_pairs = {frozenset((int(c.geom1), int(c.geom2))) for c in self._data.contact if c.dist <= 0 and c.efc_address >= 0}
        handle_held, carafe_held, cup_held = (all(any(pair in contact_pairs for pair in jaw) for jaw in grip) for grip in self._verifier_grips)
        displacement = math.hypot(cpos[0] - self._init_carafe_pos[0], cpos[1] - self._init_carafe_pos[1])
        self._handle_engaged_in_brewer = handle_held and (displacement < 0.065 or self._handle_engaged_in_brewer)
        if self._handle_engaged_in_brewer and cpos[0] < 0.505 and displacement >= 0.065:
            self._withdrew_with_handle = True
        qualifying = False
        if carafe_air and cup_air:
            self._max_carafe_tilt_deg = max(self._max_carafe_tilt_deg, tilt_deg)
            self._min_spout_rim_xy_m = min(self._min_spout_rim_xy_m, spout_xy)
            if tilt_deg >= 35.0 and float(spos[2]) < float(cpos[2]) + 0.132 and spout_xy <= 0.085 and 0.015 <= spout_dz <= 0.24:
                qualifying = carafe_held and cup_held
        self._pour_streak = self._pour_streak + 1 if qualifying else 0
        self._pour_steps = max(self._pour_steps, self._pour_streak)

    def _check_workspace(self, xyz: Sequence[float]) -> str | None:
        for ax, val in zip(("x", "y", "z"), xyz):
            lo, hi = WORKSPACE_BOUNDS_M[ax]
            if not (lo <= float(val) <= hi):
                return f"workspace_{ax}_out_of_bounds:{float(val):.3f}"
        return None

    def _solve_ik(self, arm: str, target_xyz: Sequence[float], approach_axis: Sequence[float], jaw_axis: Sequence[float], *, q_seed: Sequence[float] | None = None, iters: int = 160) -> tuple[list[float], float, float]:
        import numpy as np
        mj, m, d_ik = self._mj, self._model, self._ik_data
        jids, qadr, vadr, sid = self._arm_jids[arm], self._arm_qadr[arm], self._arm_vadr[arm], self._site_ids[_ARM_SITE[arm]]
        tgt, R_tgt = np.asarray(target_xyz, dtype=np.float64), _axes_to_rot(approach_axis, jaw_axis)
        q_nom = np.asarray(LEFT_READY_Q if arm == "left_arm" else RIGHT_READY_Q, dtype=np.float64)
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))

        def _run_seed(seed_vals: Sequence[float] | None) -> tuple[list[float], float, float]:
            with self._lock: d_ik.qpos[:] = self._data.qpos[:]
            if seed_vals is not None:
                for k, v in enumerate(seed_vals): d_ik.qpos[qadr[k]] = float(v)
            for _ in range(iters):
                mj.mj_forward(m, d_ik)
                R = d_ik.site_xmat[sid].reshape(3, 3)
                ep, w_err = tgt - d_ik.site_xpos[sid], _so3_log(R_tgt @ R.T)
                ang = float(np.linalg.norm(w_err))
                if float(np.linalg.norm(ep)) < 1e-3 and ang < 5e-3: break
                er = (min(ang, 0.7) / max(ang, 1e-9)) * 0.55 * w_err
                mj.mj_jacSite(m, d_ik, jacp, jacr, sid)
                J = np.vstack([jacp[:, vadr], jacr[:, vadr]])
                J_pinv = J.T @ np.linalg.solve(J @ J.T + 0.0025 * np.eye(6), np.eye(6))
                q_cur = np.array([float(d_ik.qpos[a]) for a in qadr])
                dq = J_pinv @ np.concatenate([ep, er]) + 0.03 * ((np.eye(7) - J_pinv @ J) @ (q_nom - q_cur))
                for k, j in enumerate(jids):
                    lo, hi = float(m.jnt_range[j, 0]), float(m.jnt_range[j, 1])
                    d_ik.qpos[qadr[k]] = float(np.clip(d_ik.qpos[qadr[k]] + 0.45 * float(dq[k]), lo + 0.03, hi - 0.03))
            mj.mj_forward(m, d_ik)
            R_fin = d_ik.site_xmat[sid].reshape(3, 3)
            return [float(d_ik.qpos[a]) for a in qadr], float(np.linalg.norm(tgt - d_ik.site_xpos[sid])), float(np.linalg.norm(_so3_log(R_tgt @ R_fin.T)))

        best = _run_seed(q_seed)
        if best[1] > 0.015 or best[2] > 0.25:
            alt = _run_seed(q_nom)
            if (alt[1] + 0.04 * alt[2]) < (best[1] + 0.04 * best[2]): best = alt
        return best

    def _read_eef_pose_unlocked(self, arm: str) -> dict[str, Any]:
        sid = self._site_ids[_ARM_SITE[arm]]
        pos, R = self._data.site_xpos[sid], self._data.site_xmat[sid].reshape(3, 3)
        return {
            "xyz_m": [round(float(pos[i]), 5) for i in range(3)],
            "rot_3x3": [[round(float(R[r, c]), 5) for c in range(3)] for r in range(3)],
            "approach_axis_xyz": [round(float(R[r, 2]), 4) for r in range(3)],
            "jaw_open_axis_xyz": [round(float(R[r, 0]), 4) for r in range(3)],
            "yaw_rad": round(math.atan2(float(R[1, 2]), float(R[0, 2])), 5),
        }

    def _gripper_proprioception_unlocked(self, arm: str) -> dict[str, float]:
        """Pad separation rate and actuated hinge effort at the current MuJoCo state."""
        import numpy as np

        actuator = _ARM_GRIP_CTRL[arm]
        joint = int(self._model.actuator_trnid[actuator, 0])
        lo, hi = self._model.actuator_ctrlrange[actuator]
        angle = self._data.qpos[self._model.jnt_qposadr[joint]]
        pad_ids = [self._site_ids[name] for name in _ARM_PAD_SITES[arm]]
        delta = self._data.site_xpos[pad_ids[1]] - self._data.site_xpos[pad_ids[0]]
        width = float(np.linalg.norm(delta))
        velocities = np.empty((2, 6))
        for i, site in enumerate(pad_ids):
            self._mj.mj_objectVelocity(self._model, self._data, self._mj.mjtObj.mjOBJ_SITE, site, velocities[i], 0)
        rate = float(delta @ (velocities[1, 3:] - velocities[0, 3:]) / width) if width else 0.0
        return {
            "measured_jaw_width_m": round(width, 5),
            "jaw_width_velocity_m_s": round(rate, 6),
            "measured_openness_ratio": round(float((angle - lo) / (hi - lo)), 5),
            "actuator_joint_torque_nm": round(float(self._data.qfrc_actuator[self._model.jnt_dofadr[joint]]), 6),
        }

    def _tool_geometry_unlocked(self) -> tuple[dict[str, tuple], list[dict]]:
        """Enclose each tool part for sweeps; self-masks use only strictly-interior solid tool volumes."""
        import numpy as np

        m, d = self._model, self._data
        box_t, cyl_t, mesh_t = int(self._mj.mjtGeom.mjGEOM_BOX), int(self._mj.mjtGeom.mjGEOM_CYLINDER), int(self._mj.mjtGeom.mjGEOM_MESH)
        bounds, masks = {}, []
        for arm in _ARM_PREFIX:
            tcp = self._site_ids[_ARM_SITE[arm]]
            tcp_rot, tcp_pos = d.site_xmat[tcp].reshape(3, 3), d.site_xpos[tcp]
            parts = []
            for gid in self._tool_geom_ids[arm]:
                name, pose, gtype = m.geom(gid).name, d.geom_xmat[gid].reshape(3, 3), int(m.geom_type[gid])
                offset, half = m.geom_aabb[gid, :3], m.geom_aabb[gid, 3:]
                center = d.geom_xpos[gid] + pose @ offset
                small, mid, long = np.argsort(half)
                if gtype == cyl_t:
                    long, radius, offsets = 2, float(m.geom_size[gid, 0]), (0.0,)
                elif gtype == mesh_t and float(half[small]) >= 0.85 * float(half[mid]):
                    radius, offsets = self._tool_mesh_info[gid][0], (0.0,)
                else:
                    # Two half-boxes reduce excess near flat faces while enclosing every corner.
                    radius = math.hypot(half[small], half[mid] / 2)
                    offsets = (-half[mid] / 2, half[mid] / 2)
                axis = pose[:, long]
                for shift in offsets:
                    c = center + shift * pose[:, mid] - tcp_pos
                    ends = [((c + sign * half[long] * axis) @ tcp_rot).tolist() for sign in (-1, 1)]
                    parts.append({"p0_local_m": ends[0], "p1_local_m": ends[1], "radius_m": radius})
                if gtype in (box_t, cyl_t) or m.geom_contype[gid] or m.geom_conaffinity[gid]:
                    r = min(float(m.geom_size[gid, 0]) if gtype == cyl_t else float(half[small]), float(half[long]))
                    delta = (float(half[long]) - r) * axis
                    masks.append({"name": f"{arm}:{name}", "p0_xyz_m": (center - delta).tolist(),
                                  "p1_xyz_m": (center + delta).tolist(), "radius_m": r})
                elif gtype == mesh_t:
                    gpos = d.geom_xpos[gid]
                    for idx_c, (p0_l, p1_l, rc) in enumerate(self._tool_mesh_info[gid][1]):
                        masks.append({"name": f"{arm}:{name}:core{idx_c}", "p0_xyz_m": (gpos + pose @ p0_l).tolist(),
                                      "p1_xyz_m": (gpos + pose @ p1_l).tolist(), "radius_m": rc})
            bounds[arm] = tuple(parts)
        return bounds, masks

    def _build_link_capsules_unlocked(self) -> tuple[dict[str, Any], ...]:
        mj, m, d, caps = self._mj, self._model, self._data, []
        for arm, pref in _ARM_PREFIX.items():
            for b_a, b_b, rad in ((f"{pref}_link_2", f"{pref}_link_4", 0.042), (f"{pref}_link_4", f"{pref}_link_6", 0.038), (f"{pref}_link_6", f"{pref}tool_base_link", 0.042)):
                ia, ib = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, b_a), mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, b_b)
                if ia >= 0 and ib >= 0:
                    caps.append({"name": f"{arm}:{b_a}->{b_b}", "p0_xyz_m": [round(float(v), 4) for v in d.xpos[ia]], "p1_xyz_m": [round(float(v), 4) for v in d.xpos[ib]], "radius_m": rad})
        for b_a, b_b, rad in (("dt_link", "jb_link", 0.16),):
            ia, ib = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, b_a), mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, b_b)
            if ia >= 0 and ib >= 0:
                caps.append({"name": "torso", "p0_xyz_m": [round(float(v), 4) for v in d.xpos[ia]], "p1_xyz_m": [round(float(v), 4) for v in d.xpos[ib]], "radius_m": rad})
        return tuple(caps)

    def _init_robot_depth_renderer(self) -> None:
        """A separate visual FK model with one draw group per arm and no environment in either group."""
        from copy import copy

        mj, model = self._mj, self._model
        self._robot_model = copy(model)
        self._robot_data = mj.MjData(self._robot_model)
        root = model.body("base_link").id
        self._robot_qpos_indices = [
            i for j in range(model.njnt) if model.body_rootid[model.jnt_bodyid[j]] == root
            for i in range(model.jnt_qposadr[j], model.jnt_qposadr[j+1] if j+1 < model.njnt else model.nq)
        ]
        self._robot_model.geom_group[:] = 3
        self._robot_draw_options = {}
        visible = mj.MjvOption().geomgroup.copy()
        for group, (arm, prefix) in enumerate(_ARM_PREFIX.items()):
            descendants = {model.body(prefix + "_link_1").id}
            for body, parent in enumerate(model.body_parentid):
                if parent in descendants:
                    descendants.add(body)
            for geom, body in enumerate(model.geom_bodyid):
                if body in descendants and visible[model.geom_group[geom]]:
                    self._robot_model.geom_group[geom] = group
            opt = mj.MjvOption()
            opt.geomgroup[:] = opt.sitegroup[:] = 0
            opt.geomgroup[group] = 1
            self._robot_draw_options[arm] = opt
        self._robot_renderer = mj.Renderer(self._robot_model, height=360, width=480)
        self._robot_renderer.enable_depth_rendering()

    def _capture_rgbd_frames_egl(self) -> tuple[tuple[Any, ...], dict[str, tuple[Any, ...]]]:
        from dataclasses import replace
        import numpy as np
        from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame

        with self._lock:
            if self._rgbd_cache is not None and self._rgbd_cache[0] == self._step_seq:
                return self._rgbd_cache[1:]
            mj, m, d, ren = self._mj, self._model, self._data, self._cam_renderer
            h, w, gl_to_cv, out = 360, 480, np.diag([1.0, -1.0, -1.0]), []
            obs_ns = round(d.time * 1_000_000_000)
            self._robot_data.qpos[self._robot_qpos_indices] = d.qpos[self._robot_qpos_indices]
            mj.mj_kinematics(self._robot_model, self._robot_data)
            mj.mj_camlight(self._robot_model, self._robot_data)
            refs = {arm: [] for arm in _ARM_PREFIX}
            for cname in _RGBD_CAMERAS:
                cid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, cname)
                if cid < 0:
                    continue
                fovy = float(m.cam_fovy[cid])
                fy = 0.5 * h / math.tan(math.radians(fovy) * 0.5)
                K = np.array([[fy, 0.0, 0.5 * w], [0.0, fy, 0.5 * h], [0.0, 0.0, 1.0]], dtype=np.float64)
                T = np.eye(4, dtype=np.float64)
                T[:3, :3], T[:3, 3] = d.cam_xmat[cid].reshape(3, 3) @ gl_to_cv, d.cam_xpos[cid]
                ren.disable_depth_rendering(); ren.update_scene(d, camera=cname); rgb = np.ascontiguousarray(ren.render(), dtype=np.uint8)
                ren.enable_depth_rendering(); ren.update_scene(d, camera=cname); dep = np.ascontiguousarray(ren.render(), dtype=np.float32)
                ren.disable_depth_rendering()
                dep = np.where((dep > 0.05) & (dep < 4.0), dep, 0.0).astype(np.float32)
                out.append(CalibratedRGBDFrame(camera_id=cname, rgb_u8=rgb, depth_m=dep, intrinsics_3x3=K, world_from_camera_4x4=T, mount="wrist" if "wrist" in cname else "fixed_world", observation_id=f"rgbd_{self._step_seq}_{cname}", sensor_clock_id=self._sensor_clock_id, observation_ns=obs_ns, fovy_deg=fovy, aspect=round(w / h, 4), far_plane_is_free_space=True))
                ref_T = np.eye(4)
                ref_T[:3, :3] = self._robot_data.cam_xmat[cid].reshape(3, 3) @ gl_to_cv
                ref_T[:3, 3] = self._robot_data.cam_xpos[cid]
                ref_fy = 0.5 * h / math.tan(math.radians(float(self._robot_model.cam_fovy[cid])) * 0.5)
                ref_K = np.array([[ref_fy, 0.0, 0.5*w], [0.0, ref_fy, 0.5*h], [0.0, 0.0, 1.0]])
                for arm, option in self._robot_draw_options.items():
                    self._robot_renderer.update_scene(self._robot_data, camera=cname, scene_option=option)
                    ref = self._robot_renderer.render()
                    ref = np.where((ref > 0.05) & (ref < 4.0), ref, np.nan).astype(np.float32)
                    refs[arm].append(replace(out[-1], rgb_u8=None, depth_m=ref, intrinsics_3x3=ref_K,
                                             world_from_camera_4x4=ref_T, far_plane_is_free_space=False))
            self._rgbd_cache = (self._step_seq, tuple(out), {arm: tuple(rows) for arm, rows in refs.items()})
            return self._rgbd_cache[1:]

    # ---- Plane-1 5-Method RobotDriver Protocol ----

    def get_embodiment_spec(self) -> EmbodimentSpec:
        return EmbodimentSpec(
            embodiment_id="realman-rm75-dual-drip-cafe", frame_id="base_link", arms=("left_arm", "right_arm"),
            arm_dof=7, effector_dof_per_arm=1, cameras=_CAMERAS, workspace_bounds_m=dict(WORKSPACE_BOUNDS_M),
            preferred_reach_range_m=(0.30, 0.72), max_jaw_width_m=0.090, jaw_symmetry_period_rad=math.pi,
            # Derived from MJCF ltool/rtool_{L,R}_pad_col (size 6x24x11mm, inner face -3.5mm from pad site, z_loc +0.002..+0.011m over closed stroke).
            jaw_pad_calibration={"pad_width_y_m": 0.022, "pad_length_z_m": 0.048, "finger_thickness_m": 0.012, "y_center_local_m": 0.0, "z_center_local_m": 0.007, "aperture_scale": 1.0, "aperture_offset_m": -0.0035, "contact_tol_m": 0.006},
            urdf_uri="sira://robot/urdf", urdf_xml=self._urdf_xml, evidence_source=self.evidence_source,
            gripper_measurement_fields=("measured_jaw_width_m", "jaw_width_velocity_m_s",
                                        "measured_openness_ratio", "actuator_joint_torque_nm"),
            gripper_completion_states=("target_reached", "tick_budget_reached"),
            arm_guard_modes=("none", "stop_on_stall", "gentle_contact"),
            control_hz=20.0, steady_state_pos_tol_m=0.012, steady_state_ang_tol_rad=0.10,
            arm_settle_ticks=140, gripper_settle_ticks=180,
        )

    def get_episode_identity(self) -> tuple[str, int] | None:
        return self._confirmed_episode

    def reset(self, task_id: str, seed: int = 0) -> str:
        tid = str(task_id or self._task_id).strip()
        known = tid in REALMAN_CAFE_TASKS
        self._task_id = tid if known else self._task_id
        self._seed = int(seed)
        self._run_egl(lambda: self._reset_sim_unlocked(seed=self._seed))
        if self._local_mcp_host is not None:
            self._last_clearance = None
            self._local_mcp_host.reset_episode_state()
            if self._local_mcp_host.es_bridge.has_ingested:
                self._local_mcp_host.es_bridge.reset(reason="simulator_reset")
        self._confirmed_episode = (self._task_id, self._seed) if known else None
        self._last_command = {"command_id": f"reset-{self._task_id}-s{self._seed}", "status": "idle", "steps": []}
        return str(REALMAN_CAFE_TASKS[self._task_id]["instruction"])

    def read_raw_sensors(self, *, include_frames: bool = True) -> RawSensorBundle:
        return self._run_egl(lambda: self._read_raw_sensors_egl(include_frames))

    def _read_pad_contact_loads_unlocked(self, arm: str) -> tuple[float, float]:
        """Inward TCP-+X clamp from the contact normal only (friction excluded; zero object IDs)."""
        import numpy as np
        g_neg, g_pos = self._pad_geom_ids[arm]
        x_tcp = self._data.site_xmat[self._site_ids[f"{arm.split('_')[0]}_tcp"]].reshape(3, 3)[:, 0]
        f_neg, f_pos, f6 = 0.0, 0.0, np.zeros(6, dtype=np.float64)
        for i in range(self._data.ncon):
            c = self._data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in self._robot_geom_ids and g2 in self._robot_geom_ids) or not (g1 in (g_neg, g_pos) or g2 in (g_neg, g_pos)):
                continue
            self._mj.mj_contactForce(self._model, self._data, i, f6)
            F_g2_w = c.frame.reshape(3, 3).T[:, 0] * float(f6[0])
            if g1 == g_neg or g2 == g_neg:
                f_neg += max(0.0, float(-np.dot(F_g2_w if g2 == g_neg else -F_g2_w, x_tcp)))
            if g1 == g_pos or g2 == g_pos:
                f_pos += max(0.0, float(np.dot(F_g2_w if g2 == g_pos else -F_g2_w, x_tcp)))
        return (round(f_neg, 4), round(f_pos, 4))

    def _read_raw_sensors_egl(self, include_frames: bool) -> RawSensorBundle:
        frames, depth_refs = self._capture_rgbd_frames_egl() if include_frames else ((), {})
        with self._lock:
            joints = {arm: [round(float(self._data.qpos[a]), 5) for a in self._arm_qadr[arm]] for arm in _ARM_PREFIX}
            eefs = {arm: self._read_eef_pose_unlocked(arm) for arm in _ARM_PREFIX}
            grippers = {arm: self._gripper_proprioception_unlocked(arm) for arm in _ARM_PREFIX}
            grips = {arm: state["measured_jaw_width_m"] for arm, state in grippers.items()}
            pad_loads = {arm: self._read_pad_contact_loads_unlocked(arm) for arm in _ARM_PREFIX}
            local_bounds, tool_masks = self._tool_geometry_unlocked()
            caps = self._build_link_capsules_unlocked() + tuple(tool_masks)
            step_id = int(self._step_id)
        return RawSensorBundle(
            instruction=str(REALMAN_CAFE_TASKS[self._task_id]["instruction"]), step_id=step_id,
            sensor_timestamp_ns=round(self._data.time * 1_000_000_000), sensor_clock_id=self._sensor_clock_id,
            remaining_steps=max(0, self._max_episode_steps - step_id), joints_by_arm=joints,
            eef_poses_by_arm=eefs, gripper_widths_by_arm=grips, pad_contact_loads_by_arm=pad_loads, frames=frames, robot_link_capsules_world=caps,
            tool_capsules_local_by_arm=local_bounds, robot_depth_references_by_effector=depth_refs,
            camera_poses=self._camera_poses(frames),
            extra_proprioception={
                "step_seq": int(self._step_seq),
                "gripper_proprioception_by_arm": grippers,
                "task_id": self._task_id,
                "waypoint_orientation_formats": [
                    "[x,y,z]",
                    "[x,y,z,yaw_rad]",
                    {"xyz_m": "[x,y,z]", "orientation": {"approach_axis_xyz": "[ux,uy,uz]", "jaw_open_axis_xyz": "[jx,jy,jz]", "roll_rad": "optional_rad"}},
                    "pose_4x4",
                ],
            },
        )

    def _camera_poses(self, frames: Sequence[Any]) -> tuple[dict[str, Any], ...]:
        model = self._model
        weld = model.body_weldid
        owners = {weld[model.site_bodyid[self._site_ids[site]]]: arm for arm, site in _ARM_SITE.items()}
        frame_id = self.get_embodiment_spec().frame_id
        poses = []
        for frame in frames:
            body = model.cam_bodyid[model.camera(frame.camera_id).id]
            poses.append({
                "camera_id": frame.camera_id, "frame_id": frame_id,
                "parent_effector_id": owners.get(weld[body]), "camera_convention": frame.camera_convention,
                "frame_from_camera_4x4": frame.world_from_camera_4x4.tolist(),
                "observation_id": frame.observation_id, "observation_ns": frame.observation_ns,
                "sensor_clock_id": frame.sensor_clock_id,
            })
        return tuple(poses)

    def _servo_site_unlocked(self, arm: str, xyz: Sequence[float], rot_3x3: Any, q_seed: Sequence[float], *, iters: int = 3) -> tuple[list[float], float]:
        import numpy as np
        mj, m, d = self._mj, self._model, self._ik_data
        qadr, vadr, jids = self._arm_qadr[arm], self._arm_vadr[arm], self._arm_jids[arm]
        sid, Rt = self._site_ids[_ARM_SITE[arm]], np.asarray(rot_3x3, dtype=np.float64)
        d.qpos[:], jacp, jacr = self._data.qpos[:], np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for k, val in enumerate(q_seed): d.qpos[qadr[k]] = float(val)
        for _ in range(iters):
            mj.mj_kinematics(m, d)
            ep, w = np.asarray(xyz, dtype=np.float64) - d.site_xpos[sid], _so3_log(Rt @ d.site_xmat[sid].reshape(3, 3).T)
            if float(np.linalg.norm(ep)) < 1e-3 and float(np.linalg.norm(w)) < 5e-3: break
            mj.mj_jacSite(m, d, jacp, jacr, sid)
            J = np.vstack((jacp[:, vadr], jacr[:, vadr]))
            dq = J.T @ np.linalg.solve(J @ J.T + 0.0025 * np.eye(6), np.concatenate((ep, 0.55 * w)))
            for k, j in enumerate(jids):
                lo, hi = float(m.jnt_range[j, 0]), float(m.jnt_range[j, 1]); d.qpos[qadr[k]] = float(np.clip(d.qpos[qadr[k]] + 0.6 * float(dq[k]), lo + 0.03, hi - 0.03))
        mj.mj_kinematics(m, d)
        return [float(d.qpos[a]) for a in qadr], float(np.linalg.norm(np.asarray(xyz, dtype=np.float64) - d.site_xpos[sid]))

    def step_actuators(self, cmd: ActuatorCommand) -> ActuatorReceipt:
        return self._run_egl(lambda: self._step_actuators_egl(cmd))

    def _plan_cartesian_q_path(self, arm: str, wps: Sequence[Any], *, pos_tol: float = 0.009, rot_tol: float = 0.08, resolved_out: list[Any] | None = None) -> tuple[list[list[float]], list[float], Any, float, str | None]:
        """Subdivide Cartesian SE(3) waypoints (<=35mm / <=0.35rad geodesic) via chained IK."""
        import numpy as np
        cur = self._read_eef_pose_unlocked(arm)
        p_cur, R_cur = list(cur["xyz_m"]), np.asarray(cur["rot_3x3"], dtype=np.float64)
        q_seed = [float(self._data.qpos[a]) for a in self._arm_qadr[arm]]
        q_path, max_err, last_tgt, last_R = [], 0.0, list(p_cur), R_cur
        for idx, wp in enumerate(wps):
            xyz, app, jaw = _parse_waypoint(wp, arm=arm)
            bad = self._check_workspace(xyz)
            if bad: return [], last_tgt, last_R, max_err, f"wp[{idx}]:{bad}"
            R_tgt = _axes_to_rot(app, jaw)
            if resolved_out is not None:
                resolved_out.append([[round(float(R_tgt[r, c]), 6) for c in range(3)] + [round(float(xyz[r]), 6)] for r in range(3)] + [[0.0, 0.0, 0.0, 1.0]])
            w_delta = _so3_log(R_cur.T @ R_tgt)
            dist = math.sqrt(sum((xyz[i] - p_cur[i]) ** 2 for i in range(3)))
            n_sub = max(1, min(16, int(math.ceil(max(dist / 0.035, float(np.linalg.norm(w_delta)) / 0.35)))))
            for si in range(1, n_sub + 1):
                t = si / float(n_sub)
                s_xyz = [(1.0 - t) * p_cur[i] + t * xyz[i] for i in range(3)]
                s_R = R_cur @ _so3_exp(t * w_delta)
                q_sol, pos_err, rot_err = self._solve_ik(arm, s_xyz, s_R[:, 2], s_R[:, 0], q_seed=q_seed)
                tol_p, tol_r = (pos_tol, rot_tol) if si == n_sub else (pos_tol + 0.008, rot_tol + 0.08)
                if pos_err > tol_p or rot_err > tol_r:
                    return [], last_tgt, last_R, max(max_err, pos_err), f"wp[{idx}]:sample[{si}/{n_sub}]:ik_tolerance_exceeded(err={pos_err*1000:.1f}mm,rot={rot_err:.2f}rad)"
                q_path.append(q_sol); q_seed = q_sol; max_err = max(max_err, pos_err)
            p_cur, R_cur, last_tgt, last_R = xyz, R_tgt, xyz, R_tgt
        return q_path, last_tgt, last_R, max_err, None

    @staticmethod
    def _command_payload_key(kind: str, payload: Mapping[str, Any]) -> str:
        """Stable payload identity for command-id idempotency (command_id itself excluded)."""
        return json.dumps([kind, {str(k): v for k, v in payload.items() if k != "command_id"}], sort_keys=True, default=str)

    _ROBOT_BODY_PREFIXES = ("l_", "r_", "ltool_", "rtool_", "left_", "right_", "base_link", "wl_link", "wr_link", "xt_", "dt_", "yb_", "xb_", "jb_", "tb_")

    def _arm_touches_scene_unlocked(self, arms: Sequence[str]) -> bool:
        """True iff a link of one of `arms` is in contact with a non-robot scene body (contact-induced tracking lag)."""
        mj, model, data = self._mj, self._model, self._data
        arm_prefixes = tuple({p for arm in arms for p in (f"{_ARM_PREFIX[arm]}_", f"{_ARM_PREFIX[arm]}tool_", f"{'left' if arm == 'left_arm' else 'right'}_")})
        for i in range(int(data.ncon)):
            contact = data.contact[i]
            names = [
                str(mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g])) or "")
                for g in (int(contact.geom1), int(contact.geom2))
            ]
            if any(n.startswith(arm_prefixes) for n in names) and any(n and not n.startswith(self._ROBOT_BODY_PREFIXES) for n in names):
                return True
        return False

    def _step_actuators_egl(self, cmd: ActuatorCommand) -> ActuatorReceipt:
        import numpy as np
        kind, payload, cid = str(cmd.kind or "").strip(), dict(cmd.payload or {}), cmd.command_id
        payload_key = self._command_payload_key(kind, payload)
        if cid and cid in self._command_ledger:
            previous = self._command_ledger[cid]
            if self._command_payload_keys.get(cid) != payload_key:
                return ActuatorReceipt(ok=False, status="error", command_id=cid, telemetry={"reason": "command_id_conflict"})
            return ActuatorReceipt(
                ok=bool(previous.get("ok")), status=str(previous.get("status") or "error"), command_id=cid,
                physical_steps=int(previous.get("physical_steps") or 0), violated_limit=previous.get("violated_limit"),
                telemetry=dict(previous.get("telemetry") or {}),
            )

        if kind == "preview_motion":
            arm = str(payload.get("arm") or "left_arm")
            if arm not in _ARM_PREFIX: return ActuatorReceipt(ok=False, status="limit_refusal", violated_limit=f"unknown_arm:{arm}")
            wps = payload.get("waypoints_xyz_m") or []
            if not isinstance(wps, Sequence) or not wps: return ActuatorReceipt(ok=False, status="limit_refusal", violated_limit="empty_waypoints")
            spec, res_4x4 = self.get_embodiment_spec(), []
            q_path, _, _, max_err, err_msg = self._plan_cartesian_q_path(arm, wps, pos_tol=round(spec.steady_state_pos_tol_m * 0.75, 5), rot_tol=round(spec.steady_state_ang_tol_rad * 0.80, 5), resolved_out=res_4x4)
            if err_msg: return ActuatorReceipt(ok=False, status="limit_refusal", violated_limit=err_msg, telemetry={"ik_error_m": round(max_err, 5)})
            return ActuatorReceipt(ok=True, status="done", physical_steps=0, telemetry={"max_ik_error_m": round(max_err, 5), "waypoints_checked": len(wps), "cartesian_substeps": len(q_path), "resolved_waypoints_4x4": res_4x4})

        if kind == "move_arms":
            guard_mode = str(payload.get("guard_mode") or "none").strip().lower()
            if guard_mode not in ("none", "stop_on_stall", "gentle_contact"):
                refusal = ActuatorReceipt(ok=False, status="limit_refusal", command_id=cid, violated_limit="unsupported_arm_guard_mode")
                self._record_local_ledger(cid, refusal, kind, payload_key=payload_key)
                return refusal
            by_arm = payload.get("waypoints_by_arm")
            if not isinstance(by_arm, Mapping) or not by_arm: return ActuatorReceipt(ok=False, status="limit_refusal", command_id=cid, violated_limit="missing_waypoints_by_arm")
            speed, spec = max(0.25, min(2.0, float(payload.get("max_speed_scale", 1.0)))), self.get_embodiment_spec()
            ik_pos_tol, ik_rot_tol = round(spec.steady_state_pos_tol_m * 0.75, 5), round(spec.steady_state_ang_tol_rad * 0.80, 5)
            arm_q_paths: dict[str, list[list[float]]] = {}; arm_targets: dict[str, tuple[list[float], Any]] = {}
            max_segs = 0
            for arm, wps in by_arm.items():
                if arm not in _ARM_PREFIX: return ActuatorReceipt(ok=False, status="limit_refusal", command_id=cid, violated_limit=f"unknown_arm:{arm}")
                if not isinstance(wps, Sequence) or not wps: continue
                q_list, last_tgt, last_R, _, err_msg = self._plan_cartesian_q_path(arm, wps, pos_tol=ik_pos_tol, rot_tol=ik_rot_tol)
                if err_msg: return ActuatorReceipt(ok=False, status="limit_refusal", command_id=cid, violated_limit=f"{arm}:{err_msg}")
                arm_q_paths[arm], arm_targets[arm] = q_list, (last_tgt, last_R)
                max_segs = max(max_segs, len(q_list))
            guarded = guard_mode in ("stop_on_stall", "gentle_contact")
            total_phys, halted_seg, guard_halted = 0, None, False
            sub_steps = max(120 if guarded else 24, int(round((140 if guarded else 60) / speed)))
            with self._lock:
                mons: dict[str, ProprioceptiveContactMonitor] = {}
                prev_des: dict[str, list[float]] = {}
                if guarded:
                    # Tared actuator_force. qfrc_passive cancels qfrc_bias, so gravity is not contact. Effort gate = min arm forcerange / 3 and that forcerange; lag = 2×/4× steady_state_pos_tol_m; preload 2 mm (ADR 0008).
                    for arm in arm_q_paths:
                        off = _ARM_CTRL_OFFSET[arm]
                        tare = capture_contact_tare([float(self._data.actuator_force[off + k]) for k in range(7)], joint_velocities=[float(self._data.qvel[v]) for v in self._arm_vadr[arm]])
                        if not tare.valid:
                            # A guarded move must not begin while the arm is moving: refusing is the safe outcome. The
                            # reason names the remedy so a policy can settle (e.g. `hold`) and retry.
                            refusal = ActuatorReceipt(ok=False, status="limit_refusal", command_id=cid, physical_steps=0,
                                                      violated_limit=tare.reason,
                                                      telemetry={"arm": arm, "joint_speed_norm": tare.joint_speed_norm,
                                                                 "remedy": "arm_not_at_rest_settle_before_contact_guarded_motion"})
                            self._record_local_ledger(cid, refusal, "move_arms", payload_key=payload_key)
                            return refusal
                        wrist = min(abs(float(x)) for k in range(7) for x in self._model.actuator_forcerange[off + k])
                        tol = float(spec.steady_state_pos_tol_m)
                        g_spec = ContactGuardSpec(mode=guard_mode, soft_lag_limit_m=(2.0 * tol,) * 3, hard_lag_limit_m=(4.0 * tol,) * 3, virtual_preload_m=0.002, soft_effort_limit=wrist / 3.0, hard_effort_limit=wrist, soft_wrench_limit_n=wrist / 3.0, hard_wrench_limit_n=wrist, preload_hold_policy="sustained_preload")
                        p0 = self._read_eef_pose_unlocked(arm)["xyz_m"]
                        mons[arm], prev_des[arm] = ProprioceptiveContactMonitor(p0, spec=g_spec, tare=tare, evidence_source=self.evidence_source), list(p0)
                exec_segs = 0
                for seg in range(max_segs):
                    exec_segs = seg + 1
                    starts = {arm: [float(self._data.ctrl[_ARM_CTRL_OFFSET[arm] + k]) for k in range(7)] for arm in arm_q_paths}
                    targets = {arm: ql[min(seg, len(ql) - 1)] for arm, ql in arm_q_paths.items()}
                    for s in range(1, sub_steps + 1):
                        a = 0.5 * (1.0 - math.cos(math.pi * s / sub_steps))
                        q_cmd: dict[str, list[float]] = {}
                        for arm, q_tgt in targets.items():
                            off, q_st = _ARM_CTRL_OFFSET[arm], starts[arm]
                            q_plan = [(1.0 - a) * q_st[k] + a * q_tgt[k] for k in range(7)]
                            if arm not in mons:
                                q_cmd[arm] = q_plan
                                continue
                            self._ik_data.qpos[:] = self._data.qpos[:]
                            for k, qa in enumerate(self._arm_qadr[arm]): self._ik_data.qpos[qa] = q_plan[k]
                            self._mj.mj_kinematics(self._model, self._ik_data)
                            sid = self._site_ids[_ARM_SITE[arm]]
                            d_xyz = [float(v) for v in self._ik_data.site_xpos[sid]]
                            rot = self._ik_data.site_xmat[sid].reshape(3, 3).copy()
                            if s == 1: prev_des[arm] = list(d_xyz)  # next segment restarts at the held joints; don't inherit the previous plan point
                            m_xyz = self._read_eef_pose_unlocked(arm)["xyz_m"]
                            eff = tuple(float(self._data.actuator_force[off + k]) for k in range(7))
                            step_g = mons[arm].step([d_xyz[i] - prev_des[arm][i] for i in range(3)], m_xyz, joint_effort=eff)
                            prev_des[arm] = d_xyz
                            clipped = list(step_g.get("clipped_axes") or [])
                            release = bool(step_g["halt"] or (guard_mode == "stop_on_stall" and clipped))
                            if guard_mode == "gentle_contact" and clipped and not release:
                                q_sol, err = self._servo_site_unlocked(arm, step_g["accepted_ref_xyz_m"], rot, [float(self._data.ctrl[off + k]) for k in range(7)])
                                if err > 0.008:
                                    release = True
                                    mons[arm]._aborted, mons[arm]._abort_reason, mons[arm]._x_ref = True, "accepted_reference_unrealized", [float(v) for v in m_xyz]
                                else:
                                    q_plan = q_sol
                            if release and not step_g["halt"] and not mons[arm]._aborted:
                                mons[arm]._aborted, mons[arm]._abort_reason, mons[arm]._x_ref = True, "stop_on_stall_released:" + ",".join(clipped), [float(v) for v in m_xyz]
                            if release:
                                guard_halted, halted_seg = True, seg; break
                            q_cmd[arm] = q_plan
                        if guard_halted:
                            for ha in arm_q_paths:
                                hoff = _ARM_CTRL_OFFSET[ha]
                                for k, qa in enumerate(self._arm_qadr[ha]): self._data.ctrl[hoff + k] = float(self._data.qpos[qa])
                            break
                        for arm, qv in q_cmd.items():
                            off = _ARM_CTRL_OFFSET[arm]
                            for k in range(7): self._data.ctrl[off + k] = qv[k]
                        self._step_scored_physics_unlocked(); total_phys += 1
                    if guard_halted: break
                if not guard_halted:
                    for _ in range(int(spec.arm_settle_ticks)):
                        self._step_scored_physics_unlocked(); total_phys += 1
                        if all(math.dist(self._read_eef_pose_unlocked(a)["xyz_m"], arm_targets[a][0]) < 0.006 and float(np.linalg.norm(_so3_log(arm_targets[a][1] @ np.asarray(self._read_eef_pose_unlocked(a)["rot_3x3"]).T))) < 0.04 for a in arm_targets): break
                self._step_seq += 1; self._step_id += 1
                per_arm_err = {a: round(math.dist(self._read_eef_pose_unlocked(a)["xyz_m"], arm_targets[a][0]), 5) for a in arm_targets}
                per_arm_rot = {a: round(float(np.linalg.norm(_so3_log(arm_targets[a][1] @ np.asarray(self._read_eef_pose_unlocked(a)["rot_3x3"]).T))), 5) for a in arm_targets}
                contact_detected = self._arm_touches_scene_unlocked(sorted(arm_q_paths))
                contact_receipts = {a: mon.finalize(self._read_eef_pose_unlocked(a)["xyz_m"], joint_effort=tuple(float(self._data.actuator_force[_ARM_CTRL_OFFSET[a] + k]) for k in range(7)), executed_segments=exec_segs, total_segments=max_segs, halted_segment_index=halted_seg).to_dict() for a, mon in mons.items()} if guarded else {}
            max_track_err = max(per_arm_err.values()) if per_arm_err else 0.0
            max_rot_err = max(per_arm_rot.values()) if per_arm_rot else 0.0
            pos_tol, ang_tol = float(spec.steady_state_pos_tol_m), float(spec.steady_state_ang_tol_rad)
            tel: dict[str, Any] = {"arms_moved": sorted(arm_q_paths), "guard_mode": guard_mode, "segments": max_segs, "final_pos_error_m": round(max_track_err, 5), "per_arm_pos_error_m": per_arm_err, "final_rot_error_rad": round(max_rot_err, 5), "per_arm_rot_error_rad": per_arm_rot, "steady_state_pos_tol_m": pos_tol, "steady_state_ang_tol_rad": ang_tol, "contact_observation_phase": "in_motion_guarded" if guarded else "terminal_only", "contact_detected": bool(contact_detected or guard_halted), "tracking_within_tolerance": bool(max_track_err <= pos_tol and max_rot_err <= ang_tol)}
            if contact_receipts:
                primary_cr = next((cr for cr in contact_receipts.values() if cr.get("status") != "ok"), next(iter(contact_receipts.values())))
                tel["contact_receipt"], tel["contact_receipts_by_arm"] = primary_cr, contact_receipts
            if guard_halted:
                rec = ActuatorReceipt(ok=True, status="halted_contact", command_id=cid, physical_steps=total_phys, violated_limit=(rel if (rel := str((tel.get("contact_receipt") or {}).get("halt_reason") or "")).startswith("stop_on_stall_released") else None), telemetry=tel)
            elif max_track_err <= pos_tol and max_rot_err <= ang_tol:
                rec = ActuatorReceipt(ok=True, status="done", command_id=cid, physical_steps=total_phys, telemetry=tel)
            elif contact_detected:
                rec = ActuatorReceipt(ok=True, status="halted_contact", command_id=cid, physical_steps=total_phys, telemetry=tel)
            else:
                rec = ActuatorReceipt(ok=False, status="error", command_id=cid, physical_steps=total_phys, violated_limit=f"tracking_error:{max_track_err*1000:.1f}mm,{max_rot_err:.4f}rad", telemetry=tel)
            self._record_local_ledger(cid, rec, "move_arms", payload_key=payload_key)
            return rec

        if kind == "set_gripper":
            arm = str(payload.get("arm") or "left_arm")
            if arm not in _ARM_GRIP_CTRL:
                return ActuatorReceipt(ok=False, status="limit_refusal", command_id=cid, violated_limit=f"unknown_arm:{arm}")
            ratio = payload.get("open_ratio")
            if ratio is None:
                ratio = _GRIPPER_PRESET_RATIO.get(str(payload.get("preset") or "open").strip().lower(), 1.0)
            ratio_f, hold_steps, g_idx = max(0.0, min(1.0, float(ratio))), max(60, min(400, int(payload.get("hold_steps", self.get_embodiment_spec().gripper_settle_ticks)))), _ARM_GRIP_CTRL[arm]
            lo, hi = self._model.actuator_ctrlrange[g_idx]
            ctrl_target = lo + ratio_f * (hi - lo)
            with self._lock:
                t0, start_val, ramp = float(self._data.time), float(self._data.ctrl[g_idx]), min(60, hold_steps)
                for s in range(1, hold_steps + 1):
                    a = min(1.0, s / max(1, ramp))
                    self._data.ctrl[g_idx] = (1.0 - a) * start_val + a * ctrl_target
                    self._step_scored_physics_unlocked()
                self._mj.mj_forward(self._model, self._data)
                elapsed_s = round(float(self._data.time) - t0, 6)
                state = self._gripper_proprioception_unlocked(arm)
                reached = abs(state["measured_openness_ratio"] - ratio_f) <= self.get_embodiment_spec().gripper_tol_ratio
                self._step_id += 1
                self._step_seq += 1
            rec = ActuatorReceipt(ok=True, status="done", command_id=cid, physical_steps=hold_steps, telemetry={
                "arm": arm, "open_ratio": round(ratio_f, 3), "gripper_completion": "target_reached" if reached else "tick_budget_reached",
                "physics_timestep_s": float(self._model.opt.timestep), "elapsed_sim_time_s": elapsed_s, **state,
            })
            self._record_local_ledger(cid, rec, "set_gripper", payload_key=payload_key)
            return rec

        if kind == "go_home":
            with self._lock:
                ql_s, qr_s = [float(self._data.ctrl[k]) for k in range(7)], [float(self._data.ctrl[8 + k]) for k in range(7)]
                gl_s, gr_s = float(self._data.ctrl[7]), float(self._data.ctrl[15])
                for s in range(1, 201):
                    a = 0.5 * (1.0 - math.cos(math.pi * s / 200))
                    for k in range(7):
                        self._data.ctrl[k], self._data.ctrl[8 + k] = (1.0 - a) * ql_s[k] + a * LEFT_READY_Q[k], (1.0 - a) * qr_s[k] + a * RIGHT_READY_Q[k]
                    self._data.ctrl[7], self._data.ctrl[15] = (1.0 - a) * gl_s, (1.0 - a) * gr_s
                    self._step_scored_physics_unlocked()
                self._step_id += 1
                self._step_seq += 1
            rec = ActuatorReceipt(ok=True, status="done", command_id=cid, physical_steps=200)
            self._record_local_ledger(cid, rec, "go_home", payload_key=payload_key)
            return rec

        if kind == "hold":
            steps = max(10, min(500, int(payload.get("steps", 60))))
            with self._lock:
                t0 = float(self._data.time)
                for s in range(1, steps + 1):
                    self._step_scored_physics_unlocked()
                elapsed_s = round(float(self._data.time) - t0, 6)
                self._step_id += 1
                self._step_seq += 1
            rec = ActuatorReceipt(ok=True, status="done", command_id=cid, physical_steps=steps, telemetry={
                "steps": steps, "physics_timestep_s": float(self._model.opt.timestep), "elapsed_sim_time_s": elapsed_s,
            })
            self._record_local_ledger(cid, rec, "hold", payload_key=payload_key)
            return rec

        return ActuatorReceipt(ok=False, status="limit_refusal", command_id=cid, violated_limit=f"unsupported_cmd:{kind}")

    def _record_local_ledger(self, cid: str | None, rec: ActuatorReceipt, action: str, *, payload_key: str) -> None:
        with self._lock:
            if rec.physical_steps:
                self._mj.mj_forward(self._model, self._data)
            if cid:
                self._command_ledger[cid] = rec.to_dict()
                self._command_payload_keys[cid] = payload_key
            self._last_command = {"command_id": cid, "status": rec.status, "steps": [action]}

    def verify_episode(self) -> dict[str, Any]:
        with self._lock:
            cpos = [float(v) for v in self._data.xpos[self._body_ids["coffee_carafe"]]]
            cR = self._data.xmat[self._body_ids["coffee_carafe"]].reshape(3, 3)
            spos = [float(v) for v in self._data.site_xpos[self._site_ids["carafe_spout"]]]
            ppos = [float(v) for v in self._data.xpos[self._body_ids["paper_cup"]]]
            pR = self._data.xmat[self._body_ids["paper_cup"]].reshape(3, 3)
            carafe_upright, cup_upright = float(cR[2, 2]) > 0.75, float(pR[2, 2]) > 0.65
            carafe_tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(cR[2, 2])))))
            cup_rim = [float(ppos[i] + pR[i, 2] * 0.0955) for i in range(3)]
            pour_duration_s = self._pour_steps * float(self._model.opt.timestep)
        carafe_disp = math.hypot(cpos[0] - self._init_carafe_pos[0], cpos[1] - self._init_carafe_pos[1])
        cup_disp = math.hypot(ppos[0] - self._init_cup_pos[0], ppos[1] - self._init_cup_pos[1])
        carafe_withdrawn = cpos[0] < 0.505 and carafe_disp >= 0.065 and cpos[2] >= 0.84 and carafe_upright
        cup_extracted = (ppos[2] < 0.925 or cup_disp >= 0.060) and ppos[2] >= 0.84
        spout_xy = math.hypot(spos[0] - cup_rim[0], spos[1] - cup_rim[1])
        spout_dz = spos[2] - cup_rim[2]
        if self._task_id == "pour_coffee_midair":
            passed = bool(pour_duration_s >= 0.20 and cpos[2] >= 0.84 and ppos[2] >= 0.84 and cup_upright)
            c_lifted = carafe_withdrawn or (cpos[0] < 0.515 and carafe_disp >= 0.065 and cpos[2] >= 0.92)
            prog = (30.0 if c_lifted else min(12.0, carafe_disp * 150.0)) + (30.0 if cup_extracted else min(12.0, cup_disp * 150.0)) + (15.0 if (c_lifted and cup_extracted and self._min_spout_rim_xy_m <= 0.14) else 0.0) + (min(10.0, self._max_carafe_tilt_deg * 0.25) if (c_lifted and cup_extracted) else 0.0)
            native_score = 100.0 if passed else round(min(85.0, prog), 1)
            detail = f"pour_duration={pour_duration_s:.2f}s (max_tilt={self._max_carafe_tilt_deg:.1f}deg, min_spout_xy={self._min_spout_rim_xy_m:.3f}m, cup_upright={cup_upright})"
        elif self._task_id == "extract_paper_cup":
            passed = bool(cup_extracted and cup_upright)
            native_score = 100.0 if passed else round(min(70.0, cup_disp * 900.0), 1)
            detail = f"cup_extracted={cup_extracted} (disp={cup_disp:.3f}m, upright={cup_upright})"
        elif self._task_id == "withdraw_coffee_carafe":
            passed = bool(carafe_withdrawn and self._withdrew_with_handle)
            native_score = 100.0 if passed else round(min(70.0, carafe_disp * 900.0), 1)
            detail = f"carafe_withdrawn={carafe_withdrawn} (disp={carafe_disp:.3f}m)"
        else:
            passed = bool(carafe_withdrawn and self._withdrew_with_handle and cup_extracted)
            native_score = 100.0 if passed else round((45.0 if carafe_withdrawn else min(20.0, carafe_disp * 250.0)) + (45.0 if cup_extracted else min(20.0, cup_disp * 250.0)), 1)
            detail = f"carafe_withdrawn={carafe_withdrawn} (disp={carafe_disp:.3f}m), cup_extracted={cup_extracted} (disp={cup_disp:.3f}m)"
        return {
            "verifier_revision": "rm75-cafe-v2", "passed": passed, "status": "passed" if passed else "unsatisfied", "evidence_source": self.evidence_source,
            "metrics": {
                "task_id": self._task_id, "native_score_100": native_score, "carafe_xyz_m": [round(v, 4) for v in cpos], "carafe_displacement_m": round(carafe_disp, 4),
                "carafe_withdrawn": carafe_withdrawn, "carafe_upright": carafe_upright, "carafe_tilt_deg": round(carafe_tilt_deg, 1),
                "paper_cup_xyz_m": [round(v, 4) for v in ppos], "paper_cup_displacement_m": round(cup_disp, 4),
                "cup_extracted": cup_extracted, "cup_upright": cup_upright, "pour_duration_s": pour_duration_s,
                "max_carafe_tilt_deg": round(self._max_carafe_tilt_deg, 1),
                "min_spout_rim_xy_m": round(self._min_spout_rim_xy_m, 4) if self._min_spout_rim_xy_m < 9.0 else None,
                "spout_to_rim_xy_m": round(spout_xy, 4), "spout_above_rim_m": round(spout_dz, 4),
            },
            "detail": detail,
        }

    # ---- SceneHostDriver Protocol & SIRA UI Integration ----

    def embodiment_manifest(self) -> Any:
        from .plugin import EmbodimentManifest
        return EmbodimentManifest(
            embodiment_id="realman-rm75-dual-drip-cafe", display_name="RealMan RM75 Dual-Arm · Drip Coffee & Cup Dispenser (MuJoCo)",
            evidence_source=self.evidence_source, execution_authority="sira-mujoco-realman-cafe",
            perception_owner="calibrated-multi-camera-rgbd", urdf_uri="sira://robot/urdf", urdf_sha256=self._urdf_sha, mesh_base_url="api/robot/assets",
            kinematics_notes="Dual 7-DoF RealMan RM75 arms with 4-bar parallel grippers, wrist D435 cameras, drip coffee maker + glass carafe, and vertical drop-down cup dispenser.",
        )

    def discover_capabilities(self, *, allow_busy: bool = False) -> CapabilityCheckResult:
        discovered = DiscoveredCapabilities(
            execution_authority="sira-mujoco-realman-cafe", perception_owner="calibrated-multi-camera-rgbd",
            sdk_version="realman-rm75-dual-0.1", allowed_methods=self.ALLOWED_METHODS, sdk_contract_sha256=self._contract_sha,
            device_bundle_id="realman-rm75-dual-drip-cafe", device_bundle_sha256=self._contract_sha, runtime_status=str(self._last_command.get("status", "idle")),
        )
        return CapabilityCheckResult(status="ready", discovered=discovered, detail=f"RealMan RM75 dual-arm drip-cafe sim ready (task={self._task_id})")

    def check_missing_capabilities(self, required_methods: Sequence[str]) -> dict[str, Any]:
        missing = [m for m in required_methods if m not in set(self.ALLOWED_METHODS)]
        return {"status": "missing_capabilities" if missing else "ready", "missing_methods": missing, "detail": f"Missing: {', '.join(missing)}" if missing else "All capabilities present"}

    def observe_scene(self) -> SceneObservationResult:
        now_ns = time.time_ns()
        snapshot = {"source": "MuJoCo-RealMan-RM75-Dual", "simulator_engine": "mujoco", "timestamp_ns": now_ns, "robot_state": self.read_raw_sensors(include_frames=False).to_robot_state_dict(self.get_embodiment_spec()), "cameras_available": list(_CAMERAS)}
        return SceneObservationResult(status="ok", evidence_source=self.evidence_source, snapshot_sha256=digest(snapshot), timestamp_ns=now_ns, age_ms=0.0, bound_objects={}, raw_snapshot=snapshot, detail=f"RealMan RM75 dual-arm drip-cafe observation (step_seq={self._step_seq})")

    def get_live_runtime(self) -> dict[str, Any]:
        return {"status": str(self._last_command.get("status", "idle")), "command_id": self._last_command.get("command_id"), "steps": list(self._last_command.get("steps") or []), "simulator_engine": "mujoco", "active_task": self._task_id, "seed": self._seed}

    def reset_task(self, task_id: str | None = None, seed: int = 0) -> dict[str, Any]:
        instr = self.reset(task_id or self._task_id, seed=int(seed))
        return {"ok": True, "status": "reset", "task_id": self._task_id, "seed": self._seed, "instruction": instr, "policy_params": {"task_id": self._task_id, "seed": self._seed}}

    def reset_scenario(self, scenario: Mapping[str, Any]) -> dict[str, Any]:
        return self.reset_task(task_id=str(scenario.get("task_id") or scenario.get("preset") or self._task_id), seed=int(scenario.get("seed", 0)))

    def verify_task(self, task_id: str | None = None) -> dict[str, Any]: return self.verify_episode()
    def low_level_task_catalog(self) -> list[dict[str, Any]]: return [dict(spec) for spec in REALMAN_CAFE_TASKS.values()]
    def list_cameras(self) -> tuple[str, ...]: return _CAMERAS
    def sim_view_available(self) -> bool: return True
    def sim_scene_available(self) -> bool: return True

    def query_command_status(self, command_id: str) -> dict[str, Any]:
        with self._lock:
            return dict(self._command_ledger.get(command_id) or {"status": "not_found", "command_id": command_id})

    def reconcile_command(self, command_id: str, *, journal: Journal | None = None) -> ReconciliationResult:
        rec = self._command_ledger.get(command_id)
        if rec is not None: return ReconciliationResult(status="reconciled_done" if rec.get("ok") else "reconciled_failed", command_id=command_id, host_runtime_status=str(rec.get("status") or "unknown"), detail=f"Command {command_id} confirmed")
        return ReconciliationResult(status="still_unknown", command_id=command_id, host_runtime_status="not_found", detail=f"Command {command_id} not found")

    def resolve_robot_asset(self, rel_path: str) -> tuple[bytes, str, str] | None:
        cleaned = (rel_path or "").strip().lstrip("/")
        if not cleaned or ".." in Path(cleaned).parts: return None
        cand = (REALMAN_ASSET_DIR / cleaned).resolve()
        try: cand.relative_to(REALMAN_ASSET_DIR.resolve())
        except ValueError: return None
        if not cand.is_file(): return None
        data = cand.read_bytes()
        return data, ("model/stl" if cand.suffix.lower() == ".stl" else "application/octet-stream"), hashlib.sha256(data).hexdigest()[:16]

    def fetch_camera_image(self, camera_name: str) -> tuple[bytes, str] | None:
        if camera_name not in _CAMERAS: return None
        def _render() -> bytes:
            from PIL import Image
            with self._lock:
                self._cam_renderer.disable_depth_rendering(); self._cam_renderer.update_scene(self._data, camera=camera_name); rgb = self._cam_renderer.render()
            buf = io.BytesIO(); Image.fromarray(rgb).save(buf, format="JPEG", quality=88)
            return buf.getvalue()
        return self._run_egl(_render, timeout=10.0), "image/jpeg"

    def render_sim_view(self, azimuth: float, elevation: float, distance: float) -> bytes:
        def _render_orbit() -> bytes:
            from PIL import Image
            with self._lock:
                cam = self._mj.MjvCamera(); cam.azimuth, cam.elevation, cam.distance = float(azimuth), float(elevation), max(0.35, min(3.2, float(distance)))
                cam.lookat[:] = [0.30, 0.02, 1.00]
                self._view_renderer.disable_depth_rendering(); self._view_renderer.update_scene(self._data, camera=cam); rgb = self._view_renderer.render()
            buf = io.BytesIO(); Image.fromarray(rgb).save(buf, format="JPEG", quality=88)
            return buf.getvalue()
        return self._run_egl(_render_orbit, timeout=10.0)

    def _ensure_sim_scene_cache(self) -> dict[str, Any]:
        from .mujoco_cafe_driver import build_mujoco_scene_cache

        with self._lock:
            if self._sim_scene_cache is None:
                self._sim_scene_cache = build_mujoco_scene_cache(
                    self._mj, self._model, visible_group=lambda group: group < 3, mesh_magic=b"SRSM",
                    default_camera={"lookat": [0.30, 0.02, 1.00], "azimuth": 112, "elevation": -15, "distance": 1.48},
                )
            return self._sim_scene_cache

    def get_sim_scene_manifest(self) -> dict[str, Any]: return self._ensure_sim_scene_cache()["manifest"]
    def get_sim_scene_mesh(self, mesh_id: int) -> tuple[bytes, str, str] | None: return self._ensure_sim_scene_cache()["mesh_blobs"].get(int(mesh_id))
    def get_sim_scene_texture(self, tex_id: int) -> tuple[bytes, str, str] | None: return self._ensure_sim_scene_cache()["tex_blobs"].get(int(tex_id))

    def get_sim_scene_poses(self) -> dict[str, Any]:
        import numpy as np

        cache = self._ensure_sim_scene_cache()
        mj, q = self._mj, np.zeros(4, dtype=np.float64)
        pos_flat, quat_flat, alpha_flat = [], [], []
        with self._lock:
            xpos, xmat = self._data.geom_xpos, self._data.geom_xmat
            geom_rgba, mat_rgba, geom_matid = self._model.geom_rgba, self._model.mat_rgba, self._model.geom_matid
            for gid in cache["geom_ids"]:
                p = xpos[gid]
                pos_flat.extend((round(float(p[0]), 5), round(float(p[1]), 5), round(float(p[2]), 5)))
                mj.mju_mat2Quat(q, xmat[gid])
                # ThreeSpatialCanvas calls quaternion.set(q[1], q[2], q[3], q[0]) -> expects MuJoCo [w, x, y, z]
                quat_flat.extend((round(float(q[0]), 5), round(float(q[1]), 5), round(float(q[2]), 5), round(float(q[3]), 5)))
                mid = int(geom_matid[gid])
                alpha_flat.append(round(float(mat_rgba[mid, 3]) if mid >= 0 else float(geom_rgba[gid, 3]), 3))
            step_seq = int(self._step_seq)
        return {"scene_hash": cache["scene_hash"], "step_seq": step_seq, "geom_ids": list(cache["geom_ids"]), "pos": pos_flat, "quat": quat_flat, "alpha": alpha_flat}

    # ---- Plane-3 Canonical MCP Registration (Zero Custom Manipulation Macros) ----

    def get_local_spatial_snapshot(self) -> dict[str, Any]:
        with self._lock:
            bridge = self._local_mcp_host.es_bridge if self._local_mcp_host else None
            cursor = bridge.latest_cursor if bridge and bridge.has_ingested else None
            receipt = self._last_clearance or {}
            snapshot = bridge.committed_snapshot(cursor) if cursor else {"cursor": None}
            bound = receipt.get("scene_cursor") or receipt.get("cursor")
            current = cursor and bound == cursor == snapshot.get("cursor") and receipt.get("cursor", bound) == bound
            return {**snapshot, "latest_clearance_verdict": receipt if current else None}

    def register_mcp(self, server: Any, lock: threading.RLock) -> None:
        from .canonical_mcp_host import SiraCanonicalMcpHost
        from .evidencescene_bridge import SiraEvidenceSceneBridge
        from .mcp_protocol import McpResourceSpec

        with self._lock:
            if self._local_mcp_host is None:
                self._local_mcp_host = SiraCanonicalMcpHost(
                    self, es_bridge=SiraEvidenceSceneBridge(use_local_concepts=True), include_harness_tools=True,
                )
            canonical_srv = self._local_mcp_host.build_mcp_server()
        server.set_embodiment_meta({"perception_owner": "evidencescene"})
        for spec, handler in canonical_srv._tools.values():
            def _make_handler(name: str, fn: Callable[[dict[str, Any]], Any]) -> Callable[[dict[str, Any]], Any]:
                def _wrapped(args: dict[str, Any]) -> Any:
                    with lock:
                        result = fn(args)
                        if name in ("preview_motion", "es_check_swept_clearance"):
                            with self._lock:
                                self._last_clearance = result.get("swept_clearance") if name == "preview_motion" else result
                        return result
                return _wrapped
            server.register_tool(spec, _make_handler(spec.name, handler))
        for rspec, reader in canonical_srv._resources.values():
            server.register_resource(rspec, reader)
        server.register_resource(
            McpResourceSpec(uri="sira://scene/state", name="Live RealMan Drip-Cafe Robot State", description="Live dual-arm proprioception and camera manifest (`evidence_source=simulator`).", mime_type="application/json"),
            lambda: ("application/json", json.dumps(self.observe_scene().raw_snapshot, indent=2)),
        )
