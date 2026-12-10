"""Plane-1 thin RobotDriver for RoboColiseum / Genie Sim (dual-arm, mobile-base & dexterous).
Implements ONLY the 5-method `RobotDriver` interface (AGENTS.md §2) with zero MCP/LLM/macro/privileged coupling.
"""
from __future__ import annotations

import asyncio, contextlib, io, json, math, os, queue, subprocess, sys, tempfile, threading, time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as R

from sira.robot_driver import ActuatorCommand, ActuatorReceipt, EmbodimentSpec, RawSensorBundle, camera_poses_from_frames

_BENCH_RC_DIR = Path(__file__).resolve().parents[1] / "robocoliseum"
if str(_BENCH_RC_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_RC_DIR))

from embodiments import (  # noqa: E402
    WUJI_FINGERS, WUJI_HAND_SHAPES, _WUJI_JOINT_LIMITS, _WUJI_SPREAD_INDICES,
    EmbodimentSpec as GenieSimEmbodiment, infer_base_from_arm_base_tf, normalize_wuji_shape, resolve_embodiment, urdf_path_for_embodiment,
)
from proprio_receipts import assess_blocked_contact, assess_grasp_outcome, build_robot_link_capsules_world  # noqa: E402
from tool_depth_check import CalibratedDepthView, validate_calibrated_rgbd_view  # noqa: E402
from urdf_kinematics import GenericUrdfKinematics, _eval_chain_fk, interpolate_pose7  # noqa: E402

DEFAULT_IMAGE, DEFAULT_EMBODIMENT_KEY = "docker.io/yonhdee/genie_sim:geniesim4", ("g2a_sim", "zhiyuan_gripper_ctek90d")
VALID_ARMS, VALID_PRESETS = ("left", "right"), frozenset({"open", "close", "pinch", "wrap", "flat", "point"})
MAX_BASE_LINEAR_M, MAX_BASE_YAW_RAD = 1.5, 2.36
TORSO_Z_BOUNDS_M, HEAD_YAW_BOUNDS_RAD, HEAD_PITCH_BOUNDS_RAD = (0.50, 1.35), (-0.75, 0.75), (-0.05, 0.52)
_TASK_PREFIX_EMB = {"agilex": "agilex", "arxone": "arx", "g1": "g1_omnipicker", "g1op": "g1_omnipicker", "g2crsb90d": "g2_crsb_90d", "g2crsbwuji": "g2_crsb_wuji", "g2op": "g2_omnipicker"}


def _embodiment_matches_task_slug(task_id: str, obs: Mapping[str, Any]) -> bool:
    exp_emb = _TASK_PREFIX_EMB.get(str(task_id or "").strip().split("_", 1)[0].lower())
    rt, et = str(obs.get("robot_type") or "").strip(), str(obs.get("ee_type") or "").strip()
    if exp_emb is None: return True
    if not (rt and et): return False
    try: return resolve_embodiment(rt, et).name.lower() == exp_emb
    except Exception: return False

def _detect_geniesim_task_runtime(task_id: str, repo_root: Path | None) -> tuple[str, dict[str, Any]]:
    tid = str(task_id or "").strip()
    if repo_root is None or not tid: return "isaac", {}
    cfg_p = repo_root / "source/geniesim_benchmark/src/geniesim_benchmark/config" / f"{tid}.yaml"
    if cfg_p.is_file():
        import yaml
        cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8")) or {}
        b_cfg, l_cfg = (cfg.get("benchmark") if isinstance(cfg.get("benchmark"), Mapping) else {}), (cfg.get("libuipc") if isinstance(cfg.get("libuipc"), Mapping) else {})
        rt = str(cfg.get("runtime") or b_cfg.get("backend") or "isaac").strip().lower()
        return rt, {"task_name": str(b_cfg.get("task_name") or cfg.get("task_name") or l_cfg.get("task") or "").strip(), "sub_task_name": str(b_cfg.get("sub_task_name") or "").strip(), "has_yaml": True}
    slug = tid.split("_", 2)[2] if len(tid.split("_", 2)) == 3 else tid
    eval_dir = repo_root / "source/geniesim_benchmark/src/geniesim_benchmark/benchmark/config/eval_tasks"
    hits = sorted(p.name for p in eval_dir.glob(f"{slug}*.json")) if (slug and eval_dir.is_dir()) else []
    return ("isaac", {"task_name": slug, "sub_task_name": "", "eval_json": hits[0]}) if hits else ("isaac", {})

def _build_geniesim_benchmark_cli(task_id: str, *, runtime: str, port: int, seed: int) -> str:
    base = f"python3 -um geniesim_cli benchmark run {task_id} --infer-host=127.0.0.1:{int(port)}"
    if str(runtime or "isaac").strip().lower() == "isaac":
        return f"{base} --benchmark.instance_ids={int(seed)} --benchmark.num_episode=1 --benchmark.pause_physics_during_inference=true --output-dir=/eval_out/native_bench --app.headless=true"
    return f"{base} --benchmark.num_instances=1 --benchmark.num_episode=1 --benchmark.seed={int(seed)} --output-dir=/eval_out/native_bench"

def _resolve_geniesim_backend_identity(task_id: str, obs: Mapping[str, Any], *, repo_root: Path | None, out_dir: Path | None) -> tuple[str | None, int | None]:
    if not _embodiment_matches_task_slug(task_id, obs): return None, None
    exp_rt, meta = _detect_geniesim_task_runtime(task_id, repo_root)
    btid, bseed = (obs.get("loaded_task_id") or obs.get("task_id")), obs.get("loaded_seed", obs.get("instance_id", obs.get("seed")))
    if (btid is None or bseed is None) and out_dir is not None:
        manifests = sorted((out_dir / "native_bench").rglob("checkpoint_manifest.json"))
        if manifests:
            m_doc, ep_raw = json.loads(manifests[-1].read_text(encoding="utf-8")), obs.get("episode_idx", 0)
            id_d, p_d = (m_doc.get("identity") if isinstance(m_doc.get("identity"), Mapping) else {}), {}
            if isinstance(id_d.get("parameters"), Mapping): p_d = id_d["parameters"]
            tc_d = m_doc.get("task_config") if isinstance(m_doc.get("task_config"), Mapping) else (id_d.get("task_config") if isinstance(id_d.get("task_config"), Mapping) else {})
            nc_d = id_d.get("config") if isinstance(id_d.get("config"), Mapping) else (m_doc.get("config") if isinstance(m_doc.get("config"), Mapping) else {})
            nb_d, nl_d = (nc_d.get("benchmark") if isinstance(nc_d.get("benchmark"), Mapping) else {}), (nc_d.get("libuipc") if isinstance(nc_d.get("libuipc"), Mapping) else {})
            m_rt = str(id_d.get("runtime") or nc_d.get("runtime") or nb_d.get("backend") or "isaac").strip().lower()
            if meta and m_rt != exp_rt: return None, None
            if type(ep_raw) is int and ep_raw >= 0 and bseed is None:
                mp = next((e for e in (m_doc.get("plan") or ()) if isinstance(e, Mapping) and e.get("episode_idx") == ep_raw), None)
                if m_rt != "isaac" and nb_d.get("num_instances") == 1 and type(nb_d.get("seed")) is int: bseed = nb_d["seed"]
                elif isinstance(mp, Mapping) and type(mp.get("instance_id")) is int: bseed = mp["instance_id"]
                elif type(nb_d.get("seed")) is int: bseed = nb_d["seed"]
            m_task = str(tc_d.get("specific_task_name") or p_d.get("task_name") or nb_d.get("task_name") or nc_d.get("task_name") or nl_d.get("task") or "").strip()
            m_sub, wire_sub = str(tc_d.get("sub_task_name") or p_d.get("sub_task_name") or nb_d.get("sub_task_name") or id_d.get("sub_task_name") or "").strip(), str(obs.get("task_name") or "").strip()
            if btid is None and meta:
                exp_t, exp_s = str(meta.get("task_name") or ""), str(meta.get("sub_task_name") or "")
                w_ok, m_ok = ((wire_sub == exp_s) if exp_s else (not wire_sub or wire_sub in (exp_t, task_id))), (bool(exp_t and m_task == exp_t) and (not exp_s or m_sub == exp_s))
                btid = task_id if (w_ok and m_ok) else (wire_sub or m_sub or m_task or None)
            elif btid is None:
                btid = wire_sub if (wire_sub and (not m_sub or wire_sub == m_sub)) else (m_sub or m_task or None)
    elif btid is None and out_dir is None:
        wire_t = str(obs.get("task_name") or "").strip()
        btid = (task_id if str(obs.get("runtime") or exp_rt).strip().lower() == exp_rt else None) if (meta and wire_t and wire_t in (meta.get("task_name"), meta.get("sub_task_name"), task_id)) else obs.get("task_name")
    return (btid.strip() if type(btid) is str and btid.strip() else None), (bseed if type(bseed) is int else None)

def _validate_rot3(mat_like: Any) -> np.ndarray:
    arr = np.asarray(mat_like, dtype=np.float64)
    if arr.shape != (3, 3) or not np.isfinite(arr).all() or not np.allclose(arr.T @ arr, np.eye(3), atol=1e-3) or abs(float(np.linalg.det(arr)) - 1.0) > 1e-3:
        raise ValueError("non_orthonormal_rotation_matrix")
    return arr

def _validate_se3_4x4(mat_like: Any) -> tuple[list[float], np.ndarray]:
    arr = np.asarray(mat_like, dtype=np.float64)
    if arr.shape != (4, 4) or not np.isfinite(arr).all() or not np.allclose(arr[3], [0.0, 0.0, 0.0, 1.0], atol=1e-3): raise ValueError("invalid_se3_4x4_matrix")
    return [float(arr[0, 3]), float(arr[1, 3]), float(arr[2, 3])], _validate_rot3(arr[:3, :3])

def _extract_waypoint(wp: Any, default_yaw: float | None) -> tuple[list[float], float | None, Any, str]:
    if isinstance(wp, Mapping):
        ref, p4 = str(wp.get("eef_reference") or "tool_center").strip().lower(), (wp.get("pose_4x4") if wp.get("pose_4x4") is not None else wp.get("se3_4x4"))
        raw_xyz = next((wp[k] for k in ("xyz_m", "target_xyz_m", "xyz", "position") if wp.get(k) is not None), None)
        if p4 is not None:
            p4_xyz, p4_rot = _validate_se3_4x4(p4)
            xyz = [float(raw_xyz[0]), float(raw_xyz[1]), float(raw_xyz[2])] if (isinstance(raw_xyz, Sequence) and not isinstance(raw_xyz, (str, bytes)) and len(raw_xyz) >= 3) else p4_xyz
            return xyz, None, {"_can_rot": p4_rot}, ref
        if not isinstance(raw_xyz, Sequence) or isinstance(raw_xyz, (str, bytes)) or len(raw_xyz) < 3: raise ValueError(f"Invalid waypoint mapping: {wp!r}")
        xyz = [float(raw_xyz[0]), float(raw_xyz[1]), float(raw_xyz[2])]
        if wp.get("rot_3x3") is not None: return xyz, None, {"_can_rot": _validate_rot3(wp["rot_3x3"])}, ref
        return xyz, (float(wp["yaw_rad"]) if wp.get("yaw_rad") is not None else default_yaw), wp.get("orientation"), ref
    if isinstance(wp, Sequence) and not isinstance(wp, (str, bytes)) and len(wp) >= 3:
        if len(wp) == 4 and isinstance(wp[0], Sequence) and not isinstance(wp[0], (str, bytes)):
            xyz, p4_rot = _validate_se3_4x4(wp)
            return xyz, None, {"_can_rot": p4_rot}, "tool_center"
        return [float(wp[0]), float(wp[1]), float(wp[2])], (float(wp[3]) if len(wp) >= 4 and wp[3] is not None else default_yaw), None, "tool_center"
    raise ValueError(f"Invalid waypoint format: {wp!r}")

def _check_workspace_bounds(xyz: Sequence[float], bounds: Mapping[str, Sequence[float]]) -> str | None:
    x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)): return "non_finite_waypoint"
    for axis, val in (("x", x), ("y", y), ("z", z)):
        lim = bounds.get(axis)
        if lim is not None and len(lim) >= 2 and not (float(lim[0]) <= val <= float(lim[1])): return f"{axis}={val:.4f} outside [{float(lim[0]):.3f}, {float(lim[1]):.3f}]"
    return None

def _unit_vec(v: Sequence[float]) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(arr))
    if not math.isfinite(n) or n < 1e-9: raise ValueError(f"Zero or non-finite 3D axis vector: {v!r}")
    return arr / n

def _resolve_flange_quat(*, yaw_rad: float | None, orientation: Any, cur_flange_quat: Sequence[float], r_flange_tool: np.ndarray) -> list[float]:
    if isinstance(orientation, Mapping):
        if "_can_rot" in orientation:
            rc = orientation["_can_rot"]
            q = R.from_matrix(np.column_stack([rc[:, 2], rc[:, 0], rc[:, 1]]) @ r_flange_tool.T).as_quat()
            return (-q if q[3] < 0 else q).tolist()
        if "quat_xyzw" in orientation:
            q = np.asarray(orientation["quat_xyzw"], dtype=np.float64).reshape(4)
            n = float(np.linalg.norm(q))
            if not math.isfinite(n) or n < 1e-9: raise ValueError("invalid_quat_xyzw")
            return (q / n).tolist()
        if "approach_axis_xyz" in orientation:
            app = _unit_vec(orientation["approach_axis_xyz"])
            raw_j = orientation.get("jaw_open_axis_xyz") if orientation.get("jaw_open_axis_xyz") is not None else orientation.get("jaw_axis_xyz")
            ref = _unit_vec(raw_j) if raw_j is not None else np.array([0.0, 1.0, 0.0] if abs(app[1]) < 0.9 else [1.0, 0.0, 0.0])
            jaw = ref - float(np.dot(ref, app)) * app
            if float(np.linalg.norm(jaw)) < 1e-6:
                alt = np.array([1.0, 0.0, 0.0]) if abs(app[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
                jaw = alt - float(np.dot(alt, app)) * app
            jaw = _unit_vec(jaw)
            norm = _unit_vec(np.cross(app, jaw))
            if orientation.get("roll_rad") is not None:
                rv = float(orientation["roll_rad"])
                if not math.isfinite(rv): raise ValueError("non_finite_roll_rad")
                c, s = math.cos(rv), math.sin(rv)
                jaw, norm = c * jaw + s * norm, -s * jaw + c * norm
            q = R.from_matrix(np.column_stack([app, jaw, norm]) @ r_flange_tool.T).as_quat()
            return (-q if q[3] < 0 else q).tolist()
    if yaw_rad is not None:
        app, jaw = np.array([0.0, 0.0, -1.0], dtype=np.float64), np.array([math.cos(float(yaw_rad)), math.sin(float(yaw_rad)), 0.0], dtype=np.float64)
        q = R.from_matrix(np.column_stack([app, jaw, np.cross(app, jaw)]) @ r_flange_tool.T).as_quat()
        return (-q if q[3] < 0 else q).tolist()
    return [float(v) for v in cur_flange_quat[:4]]

def _flange_pose_from_tip(tip_xyz: Sequence[float], quat_xyzw: Sequence[float], tool_offset_m: Sequence[float]) -> list[float]:
    rot = R.from_quat(np.asarray(quat_xyzw, dtype=np.float64)).as_matrix()
    return (np.asarray(tip_xyz[:3], dtype=np.float64) - rot @ np.asarray(tool_offset_m[:3], dtype=np.float64)).tolist() + [float(v) for v in quat_xyzw[:4]]

def _tip_from_flange(pose7: Sequence[float], offset_m: Sequence[float], r_flange_tool: np.ndarray) -> dict[str, Any]:
    rot_f = R.from_quat(np.asarray(pose7[3:7], dtype=np.float64)).as_matrix()
    tc, rot_t = np.asarray(pose7[:3], dtype=np.float64) + rot_f @ np.asarray(offset_m[:3], dtype=np.float64), rot_f @ r_flange_tool
    jaw, rot_can = rot_t[:, 1], np.column_stack([rot_t[:, 1], rot_t[:, 2], rot_t[:, 0]])
    return {
        "xyz_m": [round(float(v), 5) for v in tc], "quat_xyzw": [round(float(v), 5) for v in pose7[3:7]],
        "rot_3x3": [[round(float(v), 6) for v in row] for row in rot_can], "yaw_rad": round(float(math.atan2(float(jaw[1]), float(jaw[0]))), 4),
        "approach_axis_xyz": [round(float(v), 4) for v in rot_t[:, 0]], "jaw_open_axis_xyz": [round(float(v), 4) for v in jaw],
    }

def _pose7_base_to_ik(pose7: Sequence[float], T_base_armbase: np.ndarray) -> list[float]:
    T_inv = np.linalg.inv(T_base_armbase)
    p = T_inv[:3, :3] @ np.asarray(pose7[:3], dtype=np.float64) + T_inv[:3, 3]
    q = R.from_matrix(T_inv[:3, :3] @ R.from_quat(np.asarray(pose7[3:7], dtype=np.float64)).as_matrix()).as_quat()
    return p.tolist() + (-q if q[3] < 0 else q).tolist()

def _parse_openings(obs: Mapping[str, Any], emb: GenieSimEmbodiment, presets: Mapping[str, str]) -> dict[str, float]:
    g = [float(v) for v in (obs.get("states") or {}).get("gripper_states") or ()]
    if not g: return {"left": 1.0, "right": 1.0}
    n_half = max(1, len(g) // 2)
    return {"left": round(float(emb.opening_from_effector_vector(g[:n_half], preset=presets["left"], arm="left")), 5), "right": round(float(emb.opening_from_effector_vector(g[n_half:], preset=presets["right"], arm="right")), 5)}

def _parse_native_eval(eval_json: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(eval_json, Mapping): return {"passed": False, "pbw": 0.0, "average": 0.0, "e2e": 0.0, "steps": []}
    stats, details = (eval_json.get("statistics") or {}), (eval_json.get("details") or [])
    scores = (details[0].get("result") or {}).get("scores") if (details and isinstance(details[0], Mapping)) else {}
    pbw = float(stats.get("pbw") if stats.get("pbw") is not None else (scores.get("pbw") or scores.get("PBW") or 0.0))
    avg = float(stats.get("average") if stats.get("average") is not None else (scores.get("average") or 0.0))
    e2e = float(stats.get("e2e") if stats.get("e2e") is not None else (scores.get("e2e") or 0.0))
    return {"passed": bool(e2e >= 1.0), "pbw": round(pbw, 4), "average": round(avg, 4), "e2e": round(e2e, 4), "steps": (list(scores.get("steps") or ()) if isinstance(scores, Mapping) else [])}


class _GenieSimContainerBus:
    """Minimal msgpack-WebSocket bus managing one isolated Genie Sim benchmark episode container."""

    def __init__(self, *, geniesim_repo: Path, cache_root: Path, image: str = DEFAULT_IMAGE, timeout_s: float = 1800.0) -> None:
        self._repo, self._cache, self._image, self._timeout_s = Path(geniesim_repo).resolve(), Path(cache_root).resolve(), str(image), float(timeout_s)
        self._tmp_dir, self._obs_q, self._done_evt = None, queue.Queue(), threading.Event()
        self._ws_loop = self._ws_reply_q = self._ws_done = self._ws_thread = self._proc = self._container_name = self._log_fh = self._out_dir = None
        self._closing = False

    def _enqueue_ws_reply(self, payload: Any, *, signal_done: bool = False) -> None:
        loop, rq, done = self._ws_loop, self._ws_reply_q, self._ws_done
        if loop is None or loop.is_closed(): return
        with contextlib.suppress(RuntimeError):
            if rq is not None: loop.call_soon_threadsafe(rq.put_nowait, payload)
            if signal_done and done is not None: loop.call_soon_threadsafe(done.set)

    def _assets_subdir_for_task(self, task_id: str) -> Path:
        low = str(task_id).lower()
        return next((self._cache / b for b in ("finemanip", "dexmanip", "wbc", "crsemb") if (f"_{b}_" in low or low.startswith(b)) and (self._cache / b).is_dir()), self._cache)

    def reset(self, task_id: str, seed: int = 0) -> dict[str, Any]:
        import msgpack; from websockets.asyncio.server import serve
        self.close(); self._closing = False
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="sira-rc-driver-")
        self._out_dir, self._obs_q, self._done_evt = Path(self._tmp_dir.name), queue.Queue(), threading.Event()
        port_holder, port_ready = {}, threading.Event()
        async def _serve_one() -> None:
            reply_aq: asyncio.Queue[Any] = asyncio.Queue(); done_async = asyncio.Event()
            self._ws_loop, self._ws_reply_q, self._ws_done = asyncio.get_running_loop(), reply_aq, done_async
            async def _handle(ws: Any) -> None:
                closing_sent = False
                try:
                    async for raw in ws:
                        params = dict(msgpack.unpackb(raw, raw=False).get("params") or {})
                        if closing_sent or bool(params.get("episode_done")):
                            if not closing_sent: self._obs_q.put(params)
                            await ws.send(msgpack.packb({"result": {"episode_done": True, "need_depth": False}}, use_bin_type=True))
                            done_async.set(); return
                        self._obs_q.put(params); reply = await reply_aq.get()
                        if reply is None: done_async.set(); return
                        await ws.send(msgpack.packb(reply, use_bin_type=True))
                        if bool((reply.get("result") or {}).get("episode_done")): closing_sent = True
                except Exception:
                    if not closing_sent: self._obs_q.put(None)
                    done_async.set()
                finally:
                    if closing_sent: done_async.set()
            async with serve(_handle, "127.0.0.1", 0, max_size=128 * 1024**2, ping_interval=None, ping_timeout=None) as srv:
                port_holder["port"] = int(srv.sockets[0].getsockname()[1]); port_ready.set(); await done_async.wait()
                if not self._closing: await asyncio.sleep(0.25)

        self._ws_thread = threading.Thread(target=lambda: asyncio.run(_serve_one()), daemon=True); self._ws_thread.start()
        if not port_ready.wait(timeout=15.0): raise RuntimeError("Timed out starting RoboColiseum WebSocket bus")
        kit_dir, assets_dir = self._cache / "kit", self._assets_subdir_for_task(task_id)
        kit_dir.mkdir(parents=True, exist_ok=True)
        rt, _ = _detect_geniesim_task_runtime(task_id, self._repo)
        bench_cli = _build_geniesim_benchmark_cli(task_id, runtime=rt, port=port_holder["port"], seed=int(seed))
        inner = (
            "set -eo pipefail; source /opt/ros/jazzy/setup.bash; cd /workspace; "
            "export SIM_REPO_ROOT=/workspace GENIESIM_REPO_ROOT=/workspace GENIESIM_SKIP_AUTOBOOT=1 "
            "GENIESIM_ASSETS_PATH=/geniesim_assets SIM_ASSETS=/geniesim_assets GENIESIM_INFER_RECV_TIMEOUT_SEC=600 ROS_LOCALHOST_ONLY=1; "
            "export PYTHONPATH=/workspace/source/geniesim/src:/workspace/source/geniesim_ros/src:/mounts:"
            "/workspace/source/geniesim_cli/src:/workspace/source/geniesim_benchmark/src:"
            f"/workspace/source/geniesim_teleop/src:/workspace/source/geniesim_ros/src/ros_ws/src/genie_sim_client:${{PYTHONPATH:-}}; {bench_cli}"
        )
        self._container_name = f"sira-rc-drv-{os.getpid()}-{int(time.time() * 1000)}"
        cmd = [
            "podman", "run", "--rm", "--name", self._container_name, "--network=host", "--user=0:0", "--env", "HOME=/root",
            "--env", "OMNI_KIT_ALLOW_ROOT=1", "--env", "GENIESIM_KIT_RUNTIME_DIR=/kit-runtime", "--device=nvidia.com/gpu=all",
            "--security-opt=label=disable", "--shm-size=4g", "-v", f"{self._repo}:/workspace:rw", "-v", f"{self._out_dir}:/eval_out:rw",
            "-v", f"{assets_dir}:/mounts/geniesim_assets:ro", "-v", f"{assets_dir}:/geniesim_assets:ro", "-v", f"{kit_dir}:/kit-runtime:rw",
            "--entrypoint", "/bin/bash", self._image, "-c", inner,
        ]
        self._log_fh = (self._out_dir / "container.log").open("w", encoding="utf-8")
        self._proc = subprocess.Popen(cmd, stdout=self._log_fh, stderr=subprocess.STDOUT, text=True)
        obs = self._obs_q.get(timeout=min(300.0, self._timeout_s))
        if obs is None: raise RuntimeError("Genie Sim container disconnected before initial observation")
        out, (btid, bseed) = dict(obs), _resolve_geniesim_backend_identity(task_id, obs, repo_root=self._repo, out_dir=self._out_dir)
        if btid is not None: out["loaded_task_id"] = btid
        if bseed is not None: out["loaded_seed"] = bseed
        return out

    def step(self, reply_payload: dict[str, Any]) -> dict[str, Any] | None:
        self._enqueue_ws_reply(reply_payload); return self._obs_q.get(timeout=min(300.0, self._timeout_s))

    def _reap_container(self) -> None:
        cname, self._container_name = self._container_name, None
        if cname:
            with contextlib.suppress(Exception): subprocess.run(["podman", "rm", "-f", "-t", "2", cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15.0, check=False)
        if self._proc is not None and self._proc.poll() is None:
            try: self._proc.terminate(); self._proc.wait(timeout=5.0)
            except Exception: self._proc.kill()
        self._proc = None
        if self._log_fh is not None: self._log_fh.close(); self._log_fh = None

    def finish_and_read_eval(self, final_reply: dict[str, Any] | None) -> dict[str, Any] | None:
        if final_reply is not None and not self._done_evt.is_set():
            self._enqueue_ws_reply(final_reply); self._done_evt.set()
        if self._proc is not None:
            try: self._proc.wait(timeout=90.0)
            except subprocess.TimeoutExpired: self._reap_container()
        self._reap_container()
        if self._out_dir is None: return None
        files = sorted((self._out_dir / "native_bench").rglob("evaluate_ret_*.json"))
        return json.loads(files[-1].read_text(encoding="utf-8")) if files else None

    def close(self) -> None:
        self._closing = True; self._enqueue_ws_reply(None, signal_done=True); self._reap_container()
        if self._ws_thread is not None and self._ws_thread.is_alive(): self._ws_thread.join(timeout=5.0)
        self._ws_thread = self._ws_loop = self._ws_reply_q = self._ws_done = None
        if self._tmp_dir is not None: self._tmp_dir.cleanup(); self._tmp_dir = None


class RoboColiseumDriver:
    """Pure Plane-1 5-method RobotDriver wrapping Genie Sim bus I/O, URDF FK/IK, and safety interlocks."""

    def __init__(
        self, *, geniesim_repo: str | Path | None = None, cache_root: str | Path | None = None,
        container_image: str = DEFAULT_IMAGE, default_embodiment: tuple[str, str] | None = None,
        allow_mobile_base: bool | None = None, max_dispatches: int = 48, native_runtime: str = "isaac",
        transport: Any | None = None, bus_factory: Callable[[], Any] | None = None, kinematics: GenericUrdfKinematics | None = None,
    ) -> None:
        env_repo, env_cache = os.environ.get("GENIESIM_REPO", "").strip(), os.environ.get("SIRA_ROBOCOLISEUM_CACHE", "").strip()
        self._geniesim_repo = Path(geniesim_repo) if geniesim_repo else (Path(env_repo) if env_repo else None)
        self._cache_root = Path(cache_root) if cache_root else (Path(env_cache) if env_cache else (Path.home() / ".cache" / "sira-robocoliseum"))
        self._image, self._allow_mobile_base, self._max_dispatches = str(container_image), allow_mobile_base, max(1, int(max_dispatches))
        self._default_runtime = self._native_runtime = str(native_runtime or "isaac").strip().lower()
        self._transport, self._bus_factory, self._kin_cache = transport, bus_factory, {}
        emb_key = default_embodiment or self._embodiment_from_env()
        self._emb: GenieSimEmbodiment = resolve_embodiment(emb_key[0], emb_key[1])
        self._urdf_xml, self._kin = "", kinematics
        if self._kin is None: self._kin = self._ensure_kinematics(self._emb)
        if self._kin is not None: self._kin_cache[(self._emb.robot_type, self._emb.ee_type)] = self._kin
        if not self._urdf_xml: self._urdf_xml = self._try_read_urdf_xml(self._emb)
        rt_ok = self._native_runtime == "isaac"
        has_body = (self._kin is not None and self._kin.body is not None) or self._emb.ik_base_link != "base_link"
        self._has_mobile_base = bool(allow_mobile_base) if allow_mobile_base is not None else bool(rt_ok and self._emb.supports_mobile_base)
        self._has_torso, self._has_head = bool(rt_ok and has_body), bool(rt_ok and self._emb.ik_base_link != "base_link")
        self._head_dof, self._confirmed_episode, self._task_id, self._seed, self._instruction = (2 if self._has_head else 0), None, "", 0, ""
        self._obs, self._episode_done, self._dispatches, self._sim_steps, self._obs_seq = None, False, 0, 0, 0
        self._reset_epoch, self._obs0_ep_idx, self._last_wire_step = 0, None, -1
        self._chassis_engaged, self._base_xyyaw, self._last_chassis = False, None, None
        self._cur_q, self._home_q = {"left": [0.0] * self._emb.arm_dof, "right": [0.0] * self._emb.arm_dof}, {"left": [0.0] * self._emb.arm_dof, "right": [0.0] * self._emb.arm_dof}
        self._cur_flange = {"left": [0.35, 0.20, 0.90, 0.0, 1.0, 0.0, 0.0], "right": [0.35, -0.20, 0.90, 0.0, 1.0, 0.0, 0.0]}
        self._cur_open, self._cmd_open = {"left": 1.0, "right": 1.0}, {"left": 1.0, "right": 1.0}
        self._cur_raw_eff, self._last_cmd_eff, self._custom_eff = {"left": [], "right": []}, {"left": [], "right": []}, {"left": None, "right": None}
        self._raw_eff_meta, self._held_raw_eff, self._presets = None, {"left": None, "right": None}, {"left": "wrap", "right": "wrap"}
        self._cur_waist, self._cur_head, self._T_base_armbase = [], [], np.eye(4, dtype=np.float64)
        self._views, self._command_ledger, self._cached_eval = {}, {}, None

    @staticmethod
    def _embodiment_from_env() -> tuple[str, str]:
        raw = os.environ.get("SIRA_ROBOCOLISEUM_EMBODIMENT", "").strip()
        return tuple(p.strip() for p in raw.split(":", 1)) if ":" in raw else DEFAULT_EMBODIMENT_KEY  # type: ignore[return-value]

    def _try_read_urdf_xml(self, emb: GenieSimEmbodiment) -> str:
        if self._geniesim_repo is None or not self._geniesim_repo.is_dir(): return ""
        try: return urdf_path_for_embodiment(self._geniesim_repo, emb).read_text(encoding="utf-8")
        except Exception: return ""

    def _ensure_kinematics(self, emb: GenieSimEmbodiment) -> GenericUrdfKinematics | None:
        key = (emb.robot_type, emb.ee_type)
        if key in self._kin_cache: return self._kin_cache[key]
        if self._geniesim_repo is None or not self._geniesim_repo.is_dir(): return self._kin
        try:
            up = urdf_path_for_embodiment(self._geniesim_repo, emb)
            self._kin_cache[key] = kin = GenericUrdfKinematics.from_urdf(up, base_link=emb.ik_base_link, arm_endpoints=dict(emb.arm_endpoints))
            self._urdf_xml = up.read_text(encoding="utf-8")
            return kin
        except Exception: return self._kin

    def _ensure_transport(self) -> Any:
        if self._transport is None:
            if self._bus_factory is not None: self._transport = self._bus_factory()
            elif self._geniesim_repo is not None and self._geniesim_repo.is_dir():
                self._transport = _GenieSimContainerBus(geniesim_repo=self._geniesim_repo, cache_root=self._cache_root, image=self._image)
            else: raise RuntimeError("GENIESIM_REPO must point to a valid genie_sim checkout for live container transport")
        return self._transport

    def _tool_offset(self, arm: str, *, eef_reference: str = "tool_center") -> list[float]:
        urdf_off = self._kin.arms[arm].flange_to_center_pos.tolist() if (self._kin is not None and arm in self._kin.arms) else [0.0, 0.0, 0.15]
        return self._emb.tool_offset_for(arm, urdf_offset=urdf_off, eef_reference=eef_reference, grasp_preset=self._presets[arm])

    def _obs_matches_active_epoch(self, obs: Mapping[str, Any]) -> bool:
        wt, ws = (obs.get("loaded_task_id") or obs.get("task_id")), obs.get("loaded_seed", obs.get("instance_id", obs.get("seed")))
        if type(wt) is str and wt.strip() and self._task_id and wt.strip() != self._task_id: return False
        if type(ws) is int and ws != self._seed: return False
        if self._obs0_ep_idx is not None and obs.get("episode_idx") is not None and obs.get("episode_idx") != self._obs0_ep_idx: return False
        wst = obs.get("step_num")
        return not (type(wst) is int and self._last_wire_step >= 0 and wst < self._last_wire_step)

    def _ingest_obs(self, obs: Mapping[str, Any]) -> None:
        self._obs, self._obs_seq = dict(obs), self._obs_seq + 1
        ep_ok = self._obs_matches_active_epoch(obs)
        if ep_ok and type(obs.get("step_num")) is int: self._last_wire_step = int(obs["step_num"])
        rt, et = str(obs.get("robot_type") or "").strip(), str(obs.get("ee_type") or "").strip()
        if rt and et and (rt, et) != (self._emb.robot_type, self._emb.ee_type):
            self._emb = resolve_embodiment(rt, et); self._kin = self._ensure_kinematics(self._emb)
        elif self._kin is None: self._kin = self._ensure_kinematics(self._emb)
        states, dof, edof = obs.get("states") or {}, self._emb.arm_dof, int(self._emb.effector_dof_per_arm)
        raw_gs = states.get("gripper_states") if isinstance(states, Mapping) else None
        gs_ok = ep_ok and isinstance(raw_gs, Sequence) and not isinstance(raw_gs, (str, bytes)) and len(raw_gs) >= 2 * edof and all(not isinstance(v, bool) and isinstance(v, (int, float, np.number)) and math.isfinite(float(v)) for v in raw_gs[: 2 * edof])
        vals = [float(v) for v in raw_gs[: 2 * edof]] if gs_ok else []
        self._cur_raw_eff, self._raw_eff_meta = ({"left": vals[:edof], "right": vals[edof : 2 * edof]} if gs_ok else {"left": [], "right": []}), ((self._reset_epoch, self._obs_seq) if gs_ok else None)
        q_all = [float(v) for v in (states.get("arm_joint_states") or [0.0] * (2 * dof))]
        self._cur_q = {"left": q_all[:dof], "right": q_all[dof : 2 * dof]}
        if self._obs_seq == 1: self._home_q = {"left": list(self._cur_q["left"]), "right": list(self._cur_q["right"])}
        self._cur_waist, self._cur_head = [float(v) for v in (states.get("waist_joint_states") or ())], [float(v) for v in (states.get("head_joint_states") or ())]
        rt_ok = self._native_runtime == "isaac"
        self._head_dof, self._has_head = (len(self._cur_head) if rt_ok else 0), (len(self._cur_head) >= 2 if rt_ok else False)
        self._has_torso = bool(rt_ok and len(self._cur_waist) >= 5 and self._kin is not None and self._kin.body is not None)
        ch_raw = states.get("chassis_states") if isinstance(states, Mapping) else None
        has_chassis = isinstance(ch_raw, Sequence) and not isinstance(ch_raw, (str, bytes)) and len(ch_raw) >= 3
        self._last_chassis = [float(ch_raw[0]), float(ch_raw[1]), float(ch_raw[2])] if has_chassis else None
        self._base_xyyaw = self._last_chassis if obs.get("chassis_odometry_authoritative") is True and self._last_chassis and all(map(math.isfinite, self._last_chassis)) else None
        self._has_mobile_base = bool(rt_ok and self._emb.supports_mobile_base and has_chassis and (self._allow_mobile_base is not False))
        ep = states.get("end_pose")
        if not (isinstance(ep, Mapping) and isinstance(ep.get("base_link"), Mapping)) and self._kin is not None:
            ep = self._kin.local_base_flange_poses(self._cur_waist, self._cur_q["left"], self._cur_q["right"])
        if isinstance(ep, Mapping) and isinstance(ep.get("base_link"), Mapping):
            bl = ep["base_link"]
            for side, key in (("left", "left_arm"), ("right", "right_arm")):
                if key in bl: self._cur_flange[side] = [float(v) for v in bl[key]["position"]] + [float(v) for v in bl[key]["orientation"]]
            self._T_base_armbase = infer_base_from_arm_base_tf(ep) if self._emb.ik_base_link != "base_link" else np.eye(4, dtype=np.float64)
        self._cur_open = _parse_openings(obs, self._emb, self._presets)
        if self._obs_seq == 1: self._cmd_open = dict(self._cur_open)
        if bool(obs.get("episode_done")): self._episode_done = True
        views, images, exp_sid = {}, obs.get("images") or {}, None
        for cam, role in (("head", "head"), ("hand_left", "wrist_left"), ("hand_right", "wrist_right")):
            v, _ = validate_calibrated_rgbd_view(cam, images.get(cam), images.get(f"{cam}_depth"), expected_frame="base_link", expected_snapshot_id=exp_sid, require_pose_checked=False, camera_role=role)
            if v is not None: exp_sid, views[cam] = (exp_sid or v.snapshot_id), v
        self._views = views

    def _pack_reply(
        self, traj_l: Sequence[Sequence[float]], traj_r: Sequence[Sequence[float]], open_l: float, open_r: float, *,
        done: bool = False, wheels: Sequence[Sequence[float]] | None = None,
        waist: Sequence[Sequence[float]] | None = None, head: Sequence[Sequence[float]] | None = None,
    ) -> dict[str, Any]:
        n = len(traj_l)
        eff_l = self._custom_eff["left"] or self._emb.raw_effector_vector("left", open_l, preset=self._presets["left"])
        eff_r = self._custom_eff["right"] or self._emb.raw_effector_vector("right", open_r, preset=self._presets["right"])
        res: dict[str, Any] = {
            "left_arm": {"kind": "JOINT_ABS", "values": [[round(float(v), 5) for v in row] for row in traj_l]},
            "right_arm": {"kind": "JOINT_ABS", "values": [[round(float(v), 5) for v in row] for row in traj_r]},
            "left_effector": [list(eff_l) for _ in range(n)],
            "right_effector": [list(eff_r) for _ in range(n)],
            "episode_done": bool(done),
            "need_depth": not bool(done),
        }
        if self._native_runtime == "isaac":
            if wheels is not None: res["wheels"] = {"kind": "POSE_DELTA", "values": [list(row) for row in wheels]}
            if waist is not None: res["waist"] = {"kind": "JOINT_ABS", "values": [list(row) for row in waist]}
            if head is not None: res["head"] = [list(row) for row in head]
        return {"result": res}

    def _dispatch_chunk(
        self, cmd_id: str | None, traj_l: Sequence[Sequence[float]], traj_r: Sequence[Sequence[float]], open_l: float, open_r: float, *,
        wheels: Sequence[Sequence[float]] | None = None, waist: Sequence[Sequence[float]] | None = None,
        head: Sequence[Sequence[float]] | None = None, guard_mode: str = "none",
    ) -> ActuatorReceipt:
        if self._episode_done: return ActuatorReceipt(ok=False, status="error", command_id=cmd_id, physical_steps=0, telemetry={"reason": "episode_done"})
        if self._dispatches >= self._max_dispatches: return ActuatorReceipt(ok=False, status="limit_refusal", command_id=cmd_id, physical_steps=0, violated_limit="dispatch_budget_exhausted")
        n_rows, pre_ep, pre_seq = len(traj_l), self._reset_epoch, self._obs_seq
        wheels_eff = list(wheels) if wheels is not None else None
        if self._has_mobile_base and wheels_eff is None and not self._chassis_engaged:
            wheels_eff, self._chassis_engaged = [[0.0, 0.0, 0.0]] * n_rows, True
        reply = self._pack_reply(traj_l, traj_r, open_l, open_r, done=False, wheels=wheels_eff, waist=waist, head=head)
        self._last_cmd_eff = {"left": list(reply["result"]["left_effector"][-1]), "right": list(reply["result"]["right_effector"][-1])}
        self._cmd_open, self._dispatches, self._sim_steps = {"left": float(open_l), "right": float(open_r)}, self._dispatches + 1, self._sim_steps + n_rows
        try: next_obs = self._ensure_transport().step(reply)
        except Exception as exc:
            rec = ActuatorReceipt(ok=False, status="unknown", command_id=cmd_id, physical_steps=0, telemetry={"reason": f"transport_error:{type(exc).__name__}:{exc}"})
            if cmd_id: self._command_ledger[cmd_id] = rec
            return rec
        if next_obs is None:
            self._episode_done, self._raw_eff_meta = True, None
            rec = ActuatorReceipt(ok=True, status="done", command_id=cmd_id, physical_steps=n_rows, telemetry={"episode_done": True, "fresh_observation": False})
            if cmd_id: self._command_ledger[cmd_id] = rec
            return rec
        self._ingest_obs(next_obs)
        fresh_ok = self._reset_epoch == pre_ep and self._obs_seq > pre_seq and self._obs_matches_active_epoch(next_obs)
        status, telem = "done", {"dispatches_used": self._dispatches, "episode_done": self._episode_done, "fresh_observation": fresh_ok}
        if self._kin is not None and guard_mode in ("gentle_contact", "stop_on_stall"):
            contacts = {side: assess_blocked_contact(self._kin, arm=side, last_commanded_q=q_end, measured_flange_pos_base_m=self._cur_flange[side][:3], T_base_armbase=self._T_base_armbase) for side, q_end in (("left", traj_l[-1]), ("right", traj_r[-1]))}
            if any(bc.get("blocked") for bc in contacts.values()): status = "halted_contact"
            telem["blocked_contact"] = contacts
        rec = ActuatorReceipt(ok=True, status=status, command_id=cmd_id, physical_steps=n_rows, telemetry=telem)
        if cmd_id: self._command_ledger[cmd_id] = rec
        return rec

    def _resolve_arm_segments(self, arm: str, raw_wps: Sequence[Any], *, speed_scale: float = 1.0) -> tuple[list[tuple[list[float], list[float], int]] | None, str | None]:
        if arm not in VALID_ARMS: return None, f"invalid_arm:{arm}"
        if not raw_wps: return None, "empty_waypoints"
        scale, prev_fl, r_ft, segs = max(0.25, min(2.0, float(speed_scale))), list(self._cur_flange[arm]), self._emb.r_flange_tool(arm), []
        for raw_wp in raw_wps:
            try: xyz, yaw, orient, eef_ref = _extract_waypoint(raw_wp, None)
            except Exception as exc: return None, f"invalid_waypoint:{exc}"
            bad = _check_workspace_bounds(xyz, self._emb.workspace_bounds)
            if bad is not None: return None, bad
            try: q_fl = _resolve_flange_quat(yaw_rad=yaw, orientation=orient, cur_flange_quat=prev_fl[3:7], r_flange_tool=r_ft)
            except Exception as exc: return None, f"invalid_orientation:{exc}"
            fl_end = _flange_pose_from_tip(xyz, q_fl, self._tool_offset(arm, eef_reference=eef_ref))
            dist = float(np.linalg.norm(np.asarray(fl_end[:3]) - np.asarray(prev_fl[:3])))
            segs.append((prev_fl, fl_end, max(6, min(24, int(math.ceil(dist / (0.025 * scale))) + 4))))
            prev_fl = fl_end
        return segs, None

    def _plan_arm_waypoints(
        self, arm: str, raw_wps: Sequence[Any], *, speed_scale: float = 1.0,
        seg_steps: Sequence[int] | None = None, target_rows: int | None = None,
    ) -> tuple[list[list[float]] | None, str | None, dict[str, Any]]:
        segs, err = self._resolve_arm_segments(arm, raw_wps, speed_scale=speed_scale)
        if err is not None or segs is None: return None, err, {}
        seg_base: list[list[float]] = []
        for idx, (p0, p1, n_def) in enumerate(segs):
            seg_base.extend(interpolate_pose7(p0, p1, int(seg_steps[idx]) if (seg_steps is not None and idx < len(seg_steps)) else n_def))
        cap = int(target_rows) if target_rows is not None else (48 if len(seg_base) > 48 else 0)
        if cap > 1 and len(seg_base) != cap:
            seg_base = [seg_base[int(round(i * (len(seg_base) - 1) / float(cap - 1)))] for i in range(cap)]
        if self._kin is None:
            return [list(self._cur_q[arm]) for _ in seg_base], None, {"ik_backend": "passthrough", "planned_rows": len(seg_base)}
        seg_ik = [_pose7_base_to_ik(p, self._T_base_armbase) for p in seg_base] if self._emb.ik_base_link != "base_link" else seg_base
        seeds = [("measured", self._cur_q[arm]), ("episode_start", self._home_q[arm])]
        ik = self._kin.solve_flange_trajectory(arm, seg_ik, q_start=self._cur_q[arm], extra_seeds=seeds)
        if not ik.get("valid"):
            js = self._kin.solve_joint_space_fallback(
                arm, seg_ik[-1], q_start=self._cur_q[arm], steps=len(seg_ik),
                T_base_armbase=self._T_base_armbase if self._emb.ik_base_link != "base_link" else None, extra_seeds=seeds,
            )
            if js.get("valid"): ik = js
            else: return None, f"ik_unreachable:{ik.get('reason', 'unknown')}", {"arm": arm, "pos_err_mm": ik.get("pos_err_mm")}
        traj = [list(map(float, row)) for row in ik["joint_trajectory"]]
        return traj, None, {"arm": arm, "planned_rows": len(traj), "max_pos_err_mm": ik.get("max_pos_err_mm", 0.0)}

    def _resolve_custom_effector(self, arm: str, payload: Mapping[str, Any], default_open: float) -> tuple[list[float] | None, float, str | None]:
        jt, fr, edof = payload.get("joint_targets"), payload.get("finger_ratios"), int(self._emb.effector_dof_per_arm)
        if jt is None and fr is None: return None, default_open, None
        if edof <= 1: return None, default_open, "dexterous_controls_unsupported_on_1dof_gripper"
        if jt is not None:
            if not isinstance(jt, Sequence) or isinstance(jt, (str, bytes)) or len(jt) != edof:
                return None, default_open, f"joint_targets_len_mismatch:expected_{edof}"
            out_q: list[float] = []
            for i, raw_v in enumerate(jt):
                v = float(raw_v)
                if not math.isfinite(v): return None, default_open, f"non_finite_joint_target[{i}]"
                lo, hi = _WUJI_JOINT_LIMITS[i]
                if arm == "right" and i in _WUJI_SPREAD_INDICES: lo, hi = -hi, -lo
                if not (lo - 1e-4 <= v <= hi + 1e-4): return None, default_open, f"joint_targets[{i}]={v:.4f} outside [{lo:.3f},{hi:.3f}]"
                out_q.append(round(v, 5))
            return out_q, float(self._emb.opening_from_effector_vector(out_q, preset=self._presets[arm], arm=arm)), None
        ratios: list[float] = []
        if isinstance(fr, Mapping):
            unknown = [k for k in fr if str(k).strip().lower() not in WUJI_FINGERS]
            if unknown: return None, default_open, f"unknown_fingers:{unknown}"
            norm_m = {str(k).strip().lower(): fr[k] for k in fr}
            for fn in WUJI_FINGERS:
                rv = float(norm_m.get(fn, default_open))
                if not math.isfinite(rv) or not (0.0 <= rv <= 1.0): return None, default_open, f"finger_ratios[{fn}]={rv} outside [0,1]"
                ratios.append(rv)
        elif isinstance(fr, Sequence) and not isinstance(fr, (str, bytes)) and len(fr) == len(WUJI_FINGERS):
            for idx, raw_r in enumerate(fr):
                rv = float(raw_r)
                if not math.isfinite(rv) or not (0.0 <= rv <= 1.0): return None, default_open, f"finger_ratios[{idx}]={rv} outside [0,1]"
                ratios.append(rv)
        else:
            return None, default_open, "invalid_finger_ratios_expected_5_fingers"
        shape = normalize_wuji_shape(self._presets[arm])
        if shape.is_fixed_shape: shape = WUJI_HAND_SHAPES["wrap"]
        vec20: list[float] = []
        for f_i, r_f in enumerate(ratios):
            vec20.extend(shape.joints(r_f, arm=arm)[4 * f_i : 4 * f_i + 4])
        return vec20, round(sum(ratios) / len(ratios), 5), None

    def close(self) -> None:
        if self._transport is not None and hasattr(self._transport, "close"): self._transport.close()

    def get_embodiment_spec(self) -> EmbodimentSpec:
        return EmbodimentSpec(
            embodiment_id=self._emb.name.lower(), frame_id="base_link", arms=VALID_ARMS,
            arm_dof=int(self._emb.arm_dof), effector_dof_per_arm=int(self._emb.effector_dof_per_arm),
            has_mobile_base=bool(self._has_mobile_base), has_torso=bool(self._has_torso), has_head=bool(self._has_head),
            cameras=("head", "hand_left", "hand_right"),
            workspace_bounds_m={k: [float(v[0]), float(v[1])] for k, v in self._emb.workspace_bounds.items()},
            preferred_reach_range_m=(0.25, 0.85), max_jaw_width_m=float(self._emb.max_jaw_width_m),
            urdf_uri=f"sira://robot/{self._emb.name.lower()}/urdf", urdf_xml=self._urdf_xml,
            evidence_source="simulator", control_hz=30.0,
        )

    def get_episode_identity(self) -> tuple[str, int] | None: return self._confirmed_episode

    def reset(self, task_id: str, seed: int = 0) -> str:
        self._task_id, self._seed, self._confirmed_episode = str(task_id or "").strip(), int(seed), None
        det_rt, det_meta = _detect_geniesim_task_runtime(self._task_id, self._geniesim_repo)
        self._native_runtime = det_rt if det_meta else self._default_runtime
        self._reset_epoch += 1
        self._episode_done, self._dispatches, self._sim_steps, self._obs_seq = False, 0, 0, 0
        self._obs0_ep_idx, self._last_wire_step, self._raw_eff_meta = None, -1, None
        self._cur_raw_eff, self._last_cmd_eff, self._held_raw_eff = {"left": [], "right": []}, {"left": [], "right": []}, {"left": None, "right": None}
        self._custom_eff = {"left": None, "right": None}
        self._chassis_engaged, self._base_xyyaw, self._last_chassis = False, None, None
        self._presets, self._cached_eval = {"left": "wrap", "right": "wrap"}, None
        self._command_ledger.clear()
        obs0 = self._ensure_transport().reset(self._task_id, seed=self._seed)
        if not det_meta and obs0.get("runtime"):
            self._native_runtime = str(obs0["runtime"]).strip().lower()
        self._obs0_ep_idx = obs0.get("episode_idx")
        self._ingest_obs(obs0)
        btid, bseed = _resolve_geniesim_backend_identity(self._task_id, obs0, repo_root=self._geniesim_repo, out_dir=getattr(self._transport, "_out_dir", None))
        stale = bool(obs0.get("episode_done")) or (obs0.get("step_num") not in (None, 0))
        if not stale and type(task_id) is str and type(seed) is int and btid == self._task_id and bseed == self._seed:
            self._confirmed_episode = (self._task_id, self._seed)
        self._instruction = str(obs0.get("prompt") or "")
        return self._instruction

    def read_raw_sensors(self) -> RawSensorBundle:
        from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
        eef_poses = {a: _tip_from_flange(self._cur_flange[a], self._tool_offset(a), self._emb.r_flange_tool(a)) for a in VALID_ARMS}
        widths = {a: round(float(self._cur_open[a]) * float(self._emb.max_jaw_width_m), 5) for a in VALID_ARMS}
        frames, images = [], (self._obs or {}).get("images") or {}
        stamps = (self._obs or {}).get("timestamps")
        head = stamps.get("head") if isinstance(stamps, Mapping) else None
        obs_ns = head if type(head) is int and head >= 0 and type(stamps.get("states")) is int and stamps["states"] == head else None
        clock = f"geniesim_{self._native_runtime}_packet_wall_ns:{self._reset_epoch}" if obs_ns is not None else None
        for cam_id, view in self._views.items():
            raw_img = images.get(cam_id)
            pil_img = Image.open(io.BytesIO(raw_img["image_data"])).convert("RGB") if isinstance(raw_img, Mapping) and raw_img.get("image_data") else None
            if pil_img is not None and pil_img.size != (view.width, view.height): pil_img = pil_img.resize((view.width, view.height), Image.Resampling.BILINEAR)
            frames.append(CalibratedRGBDFrame(
                camera_id=cam_id, rgb_u8=(np.ascontiguousarray(pil_img, dtype=np.uint8) if pil_img is not None else None),
                depth_m=np.ascontiguousarray(np.frombuffer(view.depth_u16, dtype="<u2").reshape(view.height, view.width).astype(np.float32) * float(view.depth_scale_m), dtype=np.float32),
                intrinsics_3x3=np.array([[view.fx, 0.0, view.cx], [0.0, view.fy, view.cy], [0.0, 0.0, 1.0]], dtype=np.float64),
                world_from_camera_4x4=np.asarray(view.optical_to_frame, dtype=np.float64).reshape(4, 4),
                distortion_coeffs=tuple(float(c) for c in (view.distortion or ())), already_rectified=bool(view.already_rectified),
                mount="fixed_world" if cam_id == "head" else "wrist", observation_id=f"rgbd_{self._obs_seq}_{cam_id}",
                sensor_clock_id=clock or "capture_time_unavailable", observation_ns=obs_ns,
                fovy_deg=math.degrees(2.0 * math.atan(0.5 * float(view.height) / max(1.0, float(view.fy)))),
                aspect=round(float(view.width) / max(1.0, float(view.height)), 4), far_plane_is_free_space=True,
            ))
        capsules: tuple[dict[str, Any], ...] = ()
        if self._kin is not None:
            T_ba = self._T_base_armbase if self._emb.ik_base_link != "base_link" else None
            arm_polys = {s: self._kin.arm_link_positions_base(s, self._cur_q[s], T_ba) for s in VALID_ARMS}
            finger_polys = {s: self._kin.finger_polylines_base(s, self._cur_flange[s], self._cur_raw_eff[s]) for s in VALID_ARMS} if (self._emb.effector_dof_per_arm == 20 and self._kin.finger_chains and len(self._cur_raw_eff["left"]) == 20 and len(self._cur_raw_eff["right"]) == 20) else None
            arm_caps = build_robot_link_capsules_world(
                arm_polylines_by_side=arm_polys, flange_poses_by_side=self._cur_flange, r_flange_tool_by_side={s: self._emb.r_flange_tool(s) for s in VALID_ARMS},
                tool_length_by_side={s: float(np.linalg.norm(self._tool_offset(s))) for s in VALID_ARMS}, openings_by_side=self._cur_open,
                max_jaw_width_m=self._emb.max_jaw_width_m, finger_cavity_depth_m=self._emb.finger_cavity_depth_m, is_dexterous=(self._emb.effector_dof_per_arm > 1),
                proximal_radius_m=self._emb.arm_proximal_radius_m, distal_radius_m=max(float(self._emb.arm_distal_radius_m), 0.098),
                jaw_rail_radius_m=self._emb.jaw_rail_radius_m, finger_polylines_by_side=finger_polys,
            )
            body_caps: list[dict[str, Any]] = []
            if self._kin.body is not None and len(self._cur_waist) >= len(self._kin.body.joint_names):
                _, b_pts = _eval_chain_fk(self._kin.body.chain, np.asarray(self._cur_waist[: len(self._kin.body.joint_names)], dtype=np.float64))
                body_caps.extend({"p0_xyz_m": [round(float(v), 5) for v in p0], "p1_xyz_m": [round(float(v), 5) for v in p1], "radius_m": 0.17, "owner_role": "base"} for p0, p1 in zip(b_pts, b_pts[1:]) if float(np.linalg.norm(p1 - p0)) >= 1e-4)
            elif T_ba is not None and float(T_ba[2, 3]) > 0.35:
                top = [round(float(v), 5) for v in T_ba[:3, 3]]
                body_caps.append({"p0_xyz_m": [top[0], top[1], round(max(0.0, top[2] - 0.55), 5)], "p1_xyz_m": top, "radius_m": 0.16, "owner_role": "base"})
            if arm_polys.get("left") and arm_polys.get("right"):
                sl, sr = np.asarray(arm_polys["left"][0][:3], dtype=np.float64), np.asarray(arm_polys["right"][0][:3], dtype=np.float64)
                if float(np.linalg.norm(sr - sl)) >= 1e-3: body_caps.append({"p0_xyz_m": [round(float(v), 5) for v in sl], "p1_xyz_m": [round(float(v), 5) for v in sr], "radius_m": 0.14, "owner_role": "base"})
            capsules = tuple(list(arm_caps) + body_caps)
        torso_z = round(float(self._kin.body_fk(self._cur_waist)[2, 3]), 4) if (self._has_torso and self._kin is not None and len(self._cur_waist) >= 5) else None
        head_pt = (round(float(self._cur_head[0]), 4), round(float(self._cur_head[-1]), 4)) if (self._has_head and len(self._cur_head) >= 2) else None
        return RawSensorBundle(
            instruction=self._instruction, step_id=self._dispatches, remaining_steps=max(0, self._max_dispatches - self._dispatches),
            joints_by_arm={k: [round(float(x), 5) for x in v] for k, v in self._cur_q.items()}, eef_poses_by_arm=eef_poses, gripper_widths_by_arm=widths,
            base_pose_xyyaw=tuple(round(v, 4) for v in self._base_xyyaw) if self._has_mobile_base and self._base_xyyaw is not None else None,
            sensor_clock_id=clock, sensor_timestamp_ns=obs_ns, torso_z_m=torso_z, head_pan_tilt_rad=head_pt, frames=tuple(frames), camera_poses=camera_poses_from_frames(frames, "base_link", {"hand_left": "left", "hand_right": "right"}), robot_link_capsules_world=capsules,
            extra_proprioception={"openings_by_arm": dict(self._cur_open), "presets_by_arm": dict(self._presets), "sim_steps_used": self._sim_steps, "episode_done": self._episode_done},
        )

    def step_actuators(self, cmd: ActuatorCommand) -> ActuatorReceipt:
        cid = str(cmd.command_id).strip() if cmd.command_id else None
        if cid and cid in self._command_ledger: return self._command_ledger[cid]
        if cmd.kind == "preview_motion":
            _, err, info = self._plan_arm_waypoints(str(cmd.payload.get("arm") or "right").strip().lower(), cmd.payload.get("waypoints_xyz_m") or ())
            return ActuatorReceipt(ok=(err is None), status=("done" if err is None else "limit_refusal"), violated_limit=err, physical_steps=0, telemetry=info)
        if cmd.kind == "move_arms":
            by_arm = cmd.payload.get("waypoints_by_arm") or {}
            if not isinstance(by_arm, Mapping) or not by_arm: return ActuatorReceipt(ok=False, status="error", command_id=cid, telemetry={"reason": "empty_waypoints_by_arm"})
            speed_scale, guard_mode = float(cmd.payload.get("max_speed_scale") or 1.0), str(cmd.payload.get("guard_mode") or "none").strip().lower()
            norm_by_arm = {str(k).strip().lower(): v for k, v in by_arm.items()}
            seg_steps_map, target_rows = {k: None for k in norm_by_arm}, None
            if set(norm_by_arm) == {"left", "right"}:
                sl, el = self._resolve_arm_segments("left", norm_by_arm["left"], speed_scale=speed_scale)
                sr, er = self._resolve_arm_segments("right", norm_by_arm["right"], speed_scale=speed_scale)
                if el is None and er is None and sl is not None and sr is not None:
                    if len(sl) == len(sr):
                        raw_ns = [max(a[2], b[2]) for a, b in zip(sl, sr)]
                        sync_ns = [max(4, int(round(n * 48.0 / sum(raw_ns)))) for n in raw_ns] if sum(raw_ns) > 48 else raw_ns
                        seg_steps_map = {"left": sync_ns, "right": sync_ns}
                    else: target_rows = min(48, max(sum(s[2] for s in sl), sum(s[2] for s in sr)))
            planned: dict[str, list[list[float]]] = {}
            for arm, wps in norm_by_arm.items():
                traj, err, info = self._plan_arm_waypoints(arm, wps, speed_scale=speed_scale, seg_steps=seg_steps_map.get(arm), target_rows=target_rows)
                if err is not None or traj is None: return ActuatorReceipt(ok=False, status="limit_refusal", command_id=cid, violated_limit=err, physical_steps=0, telemetry=info)
                planned[arm] = traj
            n_max = max(len(t) for t in planned.values())
            trajs = {s: (list(planned[s]) + [list(planned[s][-1])] * (n_max - len(planned[s])) if s in planned else [list(self._cur_q[s])] * n_max) for s in VALID_ARMS}
            return self._dispatch_chunk(cid, trajs["left"], trajs["right"], self._cmd_open["left"], self._cmd_open["right"], guard_mode=guard_mode)
        if cmd.kind == "set_gripper":
            arm, preset = str(cmd.payload.get("arm") or "").strip().lower(), str(cmd.payload.get("preset") or "").strip().lower()
            if arm not in VALID_ARMS: return ActuatorReceipt(ok=False, status="limit_refusal", command_id=cid, violated_limit=f"invalid_arm:{arm}")
            if preset and preset not in VALID_PRESETS: return ActuatorReceipt(ok=False, status="limit_refusal", command_id=cid, violated_limit=f"invalid_preset:{preset}")
            ratio = cmd.payload.get("open_ratio")
            if ratio is not None:
                target_o = float(ratio)
                if not math.isfinite(target_o) or not (0.0 <= target_o <= 1.0): return ActuatorReceipt(ok=False, status="limit_refusal", command_id=cid, violated_limit=f"open_ratio={ratio} outside [0,1]")
            else: target_o = 0.0 if preset in ("close", "pinch", "wrap") else 1.0
            if preset in ("pinch", "wrap", "flat", "point"): self._presets[arm] = preset
            custom_vec, eff_o, c_err = self._resolve_custom_effector(arm, cmd.payload, target_o)
            if c_err is not None: return ActuatorReceipt(ok=False, status="limit_refusal", command_id=cid, violated_limit=c_err)
            self._custom_eff[arm], target_o = custom_vec, eff_o
            min_settle = max(12, int(self._emb.grasp_settle_rows))
            n_rows = max(min_settle, min(60, int(cmd.payload.get("hold_steps") or min_settle)))
            open_l, open_r = (target_o if arm == "left" else self._cmd_open["left"]), (target_o if arm == "right" else self._cmd_open["right"])
            pre_ep, pre_seq = self._reset_epoch, self._obs_seq
            rec = self._dispatch_chunk(cid, [list(self._cur_q["left"])] * n_rows, [list(self._cur_q["right"])] * n_rows, open_l, open_r)
            if rec.ok:
                has_fresh = bool(rec.telemetry.get("fresh_observation")) and self._raw_eff_meta == (pre_ep, self._obs_seq) and self._obs_seq > pre_seq
                cmd_vec, meas_vec = (self._last_cmd_eff.get(arm) or ()), ((self._cur_raw_eff.get(arm) or ()) if has_fresh else ())
                g_out = ({"arm": arm, "status": "unavailable", "holding": None, "source_kind": "proprioception_missing"} if (self._emb.effector_dof_per_arm == 1 and not meas_vec) else assess_grasp_outcome(self._emb, arm=arm, commanded_opening=target_o, measured_opening=self._cur_open[arm], held_rows=n_rows, preset=self._presets[arm], commanded_effector_vec=cmd_vec, measured_effector_vec=meas_vec, held_effector_vec=self._held_raw_eff.get(arm), native_runtime=self._native_runtime))
                self._held_raw_eff[arm] = list(meas_vec) if (g_out.get("holding") is True and len(meas_vec) >= 20) else (None if target_o > 0.45 or g_out.get("dropped") else self._held_raw_eff.get(arm))
                rec = ActuatorReceipt(ok=rec.ok, status=rec.status, command_id=rec.command_id, physical_steps=rec.physical_steps, telemetry={**rec.telemetry, "grasp_outcome": g_out})
                if cid: self._command_ledger[cid] = rec
            return rec
        if cmd.kind == "move_base":
            if not self._has_mobile_base: return ActuatorReceipt(ok=False, status="limit_refusal", command_id=cid, violated_limit="mobile_base_unsupported")
            dx, dy, dyaw = float(cmd.payload.get("dx_m") or 0.0), float(cmd.payload.get("dy_m") or 0.0), float(cmd.payload.get("dyaw_rad") or 0.0)
            if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dyaw)): return ActuatorReceipt(ok=False, status="limit_refusal", command_id=cid, violated_limit="non_finite_base_delta")
            if abs(dx) > MAX_BASE_LINEAR_M or abs(dy) > MAX_BASE_LINEAR_M or abs(dyaw) > MAX_BASE_YAW_RAD: return ActuatorReceipt(ok=False, status="limit_refusal", command_id=cid, violated_limit=f"base_delta_exceeds_limit:({dx:.3f},{dy:.3f},{dyaw:.3f})")
            n_rows, self._chassis_engaged = max(24, min(120, int(math.ceil(max(math.hypot(dx, dy) / 0.45, abs(dyaw) / 0.70) * 30.0)) + 12)), True
            pre_pose = self._base_xyyaw
            rec = self._dispatch_chunk(cid, [list(self._cur_q["left"])] * n_rows, [list(self._cur_q["right"])] * n_rows, self._cmd_open["left"], self._cmd_open["right"], wheels=[[dx, dy, dyaw]] * n_rows)
            if not rec.telemetry.get("fresh_observation"):
                self._base_xyyaw = None
            if not rec.ok: return rec
            post_pose = self._base_xyyaw
            stalled = None
            if pre_pose is not None and post_pose is not None:
                travel = math.hypot(post_pose[0] - pre_pose[0], post_pose[1] - pre_pose[1]) + 0.35 * abs(math.remainder(post_pose[2] - pre_pose[2], 2 * math.pi))
                commanded = math.hypot(dx, dy) + 0.35 * abs(dyaw)
                stalled = commanded >= 0.04 and travel < 0.20 * commanded
            st = "halted_contact" if stalled and cmd.payload.get("guard_mode") in ("gentle_contact", "stop_on_stall") else rec.status
            rec = ActuatorReceipt(ok=rec.ok, status=st, command_id=rec.command_id, physical_steps=rec.physical_steps, telemetry={**rec.telemetry, "base_stalled": stalled, "odometry_source": "chassis_states" if post_pose is not None else "unavailable", "base_pose_xyyaw": post_pose})
            if cid: self._command_ledger[cid] = rec
            return rec
        if cmd.kind == "set_body":
            torso_z, lean_raw, tyaw_raw, head_pt = cmd.payload.get("torso_z_m"), cmd.payload.get("lean_deg"), cmd.payload.get("torso_yaw_deg"), cmd.payload.get("head_pan_tilt_rad")
            if torso_z is None and lean_raw is None and tyaw_raw is None and head_pt is None: return ActuatorReceipt(ok=False, status="error", command_id=cid, telemetry={"reason": "empty_set_body"})
            waist_traj, head_traj, n_rows = None, None, 16
            if torso_z is not None or lean_raw is not None or tyaw_raw is not None:
                if not self._has_torso or self._kin is None: return ActuatorReceipt(ok=False, status="limit_refusal", command_id=cid, violated_limit="torso_unsupported")
                tz, lean, tyaw = (float(torso_z) if torso_z is not None else float(self._kin.body_fk(self._cur_waist)[2, 3])), (float(lean_raw) if lean_raw is not None else 0.0), (float(tyaw_raw) if tyaw_raw is not None else None)
                if not (math.isfinite(tz) and math.isfinite(lean) and (tyaw is None or math.isfinite(tyaw))): return ActuatorReceipt(ok=False, status="limit_refusal", command_id=cid, violated_limit="non_finite_torso_target")
                if not (TORSO_Z_BOUNDS_M[0] <= tz <= TORSO_Z_BOUNDS_M[1]): return ActuatorReceipt(ok=False, status="limit_refusal", command_id=cid, violated_limit=f"torso_z_m={tz:.3f} outside {TORSO_Z_BOUNDS_M}")
                sol = self._kin.solve_body_posture(lean_deg=lean, shoulder_z_m=tz, torso_yaw_deg=tyaw, q_waist_now=self._cur_waist, arm_q_left=self._cur_q["left"], arm_q_right=self._cur_q["right"])
                if not sol.get("valid"): return ActuatorReceipt(ok=False, status="limit_refusal", command_id=cid, violated_limit=f"body_ik_rejected:{sol.get('reason')}")
                w0, w1, n_rows = self._cur_waist[:5], list(sol["waist_target"]), (48 if self._emb.has_slow_waist else 30)
                waist_traj = [[round(w0[j] + (w1[j] - w0[j]) * ((k + 1) / float(n_rows)), 5) for j in range(5)] for k in range(n_rows)]
            if head_pt is not None:
                if not self._has_head or not isinstance(head_pt, Sequence) or len(head_pt) < 2: return ActuatorReceipt(ok=False, status="limit_refusal", command_id=cid, violated_limit="head_unsupported_or_invalid")
                hy, hp = float(head_pt[0]), float(head_pt[1])
                if not (HEAD_YAW_BOUNDS_RAD[0] <= hy <= HEAD_YAW_BOUNDS_RAD[1] and HEAD_PITCH_BOUNDS_RAD[0] <= hp <= HEAD_PITCH_BOUNDS_RAD[1]): return ActuatorReceipt(ok=False, status="limit_refusal", command_id=cid, violated_limit=f"head_pan_tilt_out_of_bounds:({hy:.3f},{hp:.3f})")
                tgt_h, h0 = ([hy, 0.0, hp] if self._head_dof >= 3 else [hy, hp]), self._cur_head[: (3 if self._head_dof >= 3 else 2)]
                head_traj = [[round(h0[j] + (tgt_h[j] - h0[j]) * ((k + 1) / float(n_rows)), 5) for j in range(len(tgt_h))] for k in range(n_rows)]
            return self._dispatch_chunk(cid, [list(self._cur_q["left"])] * n_rows, [list(self._cur_q["right"])] * n_rows, self._cmd_open["left"], self._cmd_open["right"], waist=waist_traj, head=head_traj)
        if cmd.kind == "go_home":
            self._custom_eff, n_rows, dof = {"left": None, "right": None}, 24, self._emb.arm_dof
            tl = [[self._cur_q["left"][j] + (self._home_q["left"][j] - self._cur_q["left"][j]) * ((k + 1) / float(n_rows)) for j in range(dof)] for k in range(n_rows)]
            tr = [[self._cur_q["right"][j] + (self._home_q["right"][j] - self._cur_q["right"][j]) * ((k + 1) / float(n_rows)) for j in range(dof)] for k in range(n_rows)]
            return self._dispatch_chunk(cid, tl, tr, 1.0, 1.0)
        if cmd.kind == "hold":
            n_rows = max(1, min(120, int(cmd.payload.get("steps") or 12)))
            return self._dispatch_chunk(cid, [list(self._cur_q["left"])] * n_rows, [list(self._cur_q["right"])] * n_rows, self._cmd_open["left"], self._cmd_open["right"])
        return ActuatorReceipt(ok=False, status="error", command_id=cid, telemetry={"reason": f"unsupported:{cmd.kind}"})

    def verify_episode(self) -> dict[str, Any]:
        if self._cached_eval is None and self._transport is not None and hasattr(self._transport, "finish_and_read_eval"):
            final_reply = self._pack_reply([list(self._cur_q["left"])] * 6, [list(self._cur_q["right"])] * 6, self._cmd_open["left"], self._cmd_open["right"], done=True) if not self._episode_done else None
            self._episode_done, self._cached_eval = True, self._transport.finish_and_read_eval(final_reply)
        parsed = _parse_native_eval(self._cached_eval)
        return {
            "passed": parsed["passed"], "evidence_source": "simulator", "official_submission": False, "hardware_approval": False,
            "metrics": {"task_id": self._task_id, "seed": self._seed, "pbw": parsed["pbw"], "average": parsed["average"], "e2e": parsed["e2e"], "steps": parsed["steps"], "dispatches_used": self._dispatches, "max_dispatches": self._max_dispatches, "sim_steps_used": self._sim_steps, "episode_done": self._episode_done},
            "summary": f"task={self._task_id}: passed={parsed['passed']}, pbw={parsed['pbw']:.4f}, avg={parsed['average']:.4f}, e2e={parsed['e2e']:.4f}, dispatches={self._dispatches}/{self._max_dispatches}",
        }
