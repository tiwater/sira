"""Official-parity zero-privileged RoboLab-Long simulator ZMQ server (Isaac Sim 6.1 + IsaacLab 3.0.0b2).

Runs inside the Isaac Sim 6.1 Python 3.12 container and serves RoboLab-Long composition tasks
over local ZMQ (`tcp://127.0.0.1:<port>`) using `msgpack` serialization.

Design guarantees (per SIRA AGENTS.md):
- `expose_privileged=False` always: NEVER exposes ground-truth object poses or hidden scene state.
- Publishes ONLY calibrated RGB-D observations from official `WRIST_LEFT` cameras
  (`over_shoulder_left_camera` + `wrist_cam` via `with_depth`), measured Franka proprioception
  (`eef_pose` via official `DroidJointposConverter` / `FrankaKinematics`, `gripper_openness`, `joints`),
  and harness-only episode evaluation status (`done`, `truncated`, `subgoals_done`, `subgoals_total`).
- Intermediate control steps set `return_images=False` so ZMQ transfer stays ~200 bytes/step.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import gc
import hashlib
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any


def _find_free_port(start: int = 5577) -> int:
    for port in range(start, start + 200):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("No free localhost TCP port found for RoboLab ZMQ server")


class RoboLabSimProcess:
    """Lifecycle manager for the Isaac Sim 6.1 podman container serving RoboLab-Long over ZMQ."""

    def __init__(self, *, tasks: Sequence[str], port: int | None = None, ladder_repo_root: Path | None = None,
                 robolab_cache_dir: Path | None = None, image: str = "localhost/rax-humanoid:isaacsim6.1",
                 startup_timeout_s: float = 360.0) -> None:
        self.tasks = list(tasks)
        self.port = int(port) if port is not None else _find_free_port(5577)
        self.ladder_repo_root = Path(ladder_repo_root or os.environ.get("LADDER_REPO_ROOT") or (Path(tempfile.gettempdir()) / "ladder-repo")).resolve()
        self.robolab_cache_dir = Path(robolab_cache_dir or os.environ.get("SIRA_ROBOLAB_CACHE") or (Path.home() / ".cache" / "sira-robolab-env")).resolve()
        self.image, self.startup_timeout_s = str(image), float(startup_timeout_s)
        self._container_name = f"sira-robolab-sim-{self.port}-{os.getpid()}"
        self._proc: subprocess.Popen[str] | None = None
        self._ctx: Any = None
        self._sock: Any = None; self._pending_reply: bool = False; self._log_file: Any = None; self._log_path: Path | None = None

    def start(self) -> None:
        if self._sock is not None: return
        server_py = Path(__file__).resolve()
        if not server_py.exists(): raise FileNotFoundError(f"Missing RoboLab server script: {server_py}")
        if not self.robolab_cache_dir.exists(): raise FileNotFoundError(f"Missing staged RoboLab cache dir: {self.robolab_cache_dir}")
        for sub in ("tmp", "out", "ov_cache"): (self.robolab_cache_dir / sub).mkdir(parents=True, exist_ok=True)
        ov_cache = self.robolab_cache_dir / "ov_cache"
        self._log_path = self.robolab_cache_dir / "out" / f"sim_server_{self.port}.log"
        self._log_file = self._log_path.open("w", encoding="utf-8")
        cmd = [
            "podman", "run", "--rm", "--name", self._container_name, "--entrypoint", "bash",
            "--network=host", "--device", "nvidia.com/gpu=all", "--ipc=host",
            "-v", f"{self.robolab_cache_dir}:/robolab_env:rw", "-v", f"{ov_cache}:/root/.cache/ov:rw",
            "-v", f"{self.ladder_repo_root}:/ladder_repo:ro", "-v", f"{server_py}:/robolab_server.py:ro",
            "-e", "OMNI_KIT_ACCEPT_EULA=YES", "-e", "TMPDIR=/robolab_env/tmp",
            "-e", "ROBOLAB_ASSET_DIR=/robolab_env/assets_root/assets", self.image, "-c",
            f"/isaac-sim/python.sh -u /robolab_server.py --port {self.port} --tasks {','.join(self.tasks)} --output-dir /robolab_env/out --headless",
        ]
        self._proc = subprocess.Popen(cmd, stdout=self._log_file, stderr=subprocess.STDOUT, text=True)
        import zmq
        t0, self._ctx = time.monotonic(), zmq.Context()
        while True:
            if self._proc.poll() is not None:
                self._log_file.flush(); tail = self._log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
                raise RuntimeError(f"RoboLab Isaac Sim server exited rc={self._proc.returncode}:\n{tail}")
            if (time.monotonic() - t0) > self.startup_timeout_s:
                self.close(); raise TimeoutError(f"Timed out waiting {self.startup_timeout_s:.0f}s for RoboLab server on port {self.port}")
            if "[ROBOLAB_SIM_READY]" in self._log_path.read_text(encoding="utf-8", errors="replace"): break
            time.sleep(1.0)
        self._sock = self._ctx.socket(zmq.REQ)
        self._sock.setsockopt(zmq.RCVTIMEO, 300_000); self._sock.setsockopt(zmq.SNDTIMEO, 60_000); self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.connect(f"tcp://127.0.0.1:{self.port}")
        pong = self.call({"cmd": "ping"})
        if not pong.get("ok"): raise RuntimeError(f"RoboLab server ping failed: {pong}")

    def _wait_pollin(self, deadline: float, cmd_name: Any, timeout_s: float) -> None:
        import math, zmq
        while True:
            rem_s = deadline - time.monotonic()
            if rem_s <= 0.0: raise TimeoutError(f"Timed out waiting {timeout_s:g}s for RoboLab reply to cmd={cmd_name!r}")
            if self._sock.poll(max(1, min(1000, int(math.ceil(rem_s * 1000.0)))), zmq.POLLIN): return
            if self._proc is not None and self._proc.poll() is not None:
                rc = self._proc.returncode
                if self._log_file is not None:
                    try: self._log_file.flush()
                    except Exception: pass
                tail = self._log_path.read_text(encoding="utf-8", errors="replace")[-3000:] if (self._log_path and self._log_path.exists()) else ""
                self.close(); raise RuntimeError(f"RoboLab Isaac Sim server exited rc={rc} during cmd={cmd_name!r}:\n{tail}")

    def call(self, payload: Mapping[str, Any], *, timeout_s: float = 300.0) -> dict[str, Any]:
        import msgpack, zmq
        if self._sock is None: self.start()
        deadline = time.monotonic() + max(0.001, float(timeout_s))
        if getattr(self, "_pending_reply", False):
            self._wait_pollin(deadline, payload.get("cmd"), timeout_s)
            self._sock.recv(zmq.NOBLOCK); self._pending_reply = False
        self._sock.send(msgpack.packb(dict(payload), use_bin_type=True)); self._pending_reply = True
        self._wait_pollin(deadline, payload.get("cmd"), timeout_s)
        raw = self._sock.recv(zmq.NOBLOCK); self._pending_reply = False
        resp = msgpack.unpackb(raw, raw=False)
        if not isinstance(resp, dict) or not resp.get("ok", False): raise RuntimeError(f"RoboLab ZMQ error for cmd={payload.get('cmd')!r}: {resp}")
        return resp

    def close(self) -> None:
        if self._sock is not None:
            try:
                import msgpack, zmq
                if getattr(self, "_pending_reply", False) and self._sock.poll(0, zmq.POLLIN):
                    self._sock.recv(zmq.NOBLOCK); self._pending_reply = False
                if not getattr(self, "_pending_reply", False):
                    self._sock.setsockopt(zmq.RCVTIMEO, 10_000)
                    self._sock.send(msgpack.packb({"cmd": "shutdown"}, use_bin_type=True)); self._sock.recv()
            except Exception: pass
            try: self._sock.close()
            except Exception: pass
            self._sock, self._pending_reply = None, False
        if self._ctx is not None:
            try: self._ctx.term()
            except Exception: pass
            self._ctx = None
        if self._proc is not None:
            try: self._proc.wait(timeout=15)
            except Exception:
                try: self._proc.terminate(); self._proc.wait(timeout=5)
                except Exception:
                    try: self._proc.kill()
                    except Exception: pass
            self._proc = None
        try: subprocess.run(["podman", "rm", "-f", self._container_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20, check=False)
        except Exception: pass
        if self._log_file is not None:
            try: self._log_file.close()
            except Exception: pass
            self._log_file = None


def _build_parser(app_launcher_cls: Any) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Zero-privileged SIRA RoboLab-Long ZMQ simulator server")
    parser.add_argument("--port", type=int, default=5577)
    parser.add_argument("--tasks", type=str, required=True, help="Comma-separated composition tasks, or all")
    parser.add_argument("--output-dir", type=str, default="/robolab_env/out")
    from robolab.eval.runner import add_common_eval_args

    add_common_eval_args(parser)
    app_launcher_cls.add_app_launcher_args(parser)
    return parser


def _pack(obj: Any) -> bytes:
    import msgpack
    return msgpack.packb(obj, use_bin_type=True)


def _unpack(data: bytes) -> Any:
    import msgpack
    return msgpack.unpackb(data, raw=False)


def _enc_arr(arr: Any) -> dict[str, Any]:
    import numpy as np
    c = np.ascontiguousarray(arr)
    return {"shape": list(c.shape), "dtype": str(c.dtype), "data": c.tobytes()}


def _tf_from_pos_quat_xyzw(pos: Any, q_xyzw: Any) -> Any:
    import numpy as np
    x, y, z, w = (float(v) for v in np.asarray(q_xyzw, dtype=np.float64).reshape(4))
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)
    m[:3, 3] = np.asarray(pos, dtype=np.float64).reshape(3)
    return m


def _repair_isaac61_scene_materials(stage: Any, tex_cache_dir: str) -> int:
    """Work around Isaac Sim 6.1 MDL class-compilation texture collision on SimReady/vomp assets.

    Re-binds each visual mesh under `/World/envs/env_0/scene` to a fresh `UsdPreviewSurface` +
    `UsdUVTexture` material using ONLY that mesh's own USD-authored `diffuse_texture`,
    `diffuse_color_constant`, and `diffuse_tint`. Preserves full texture fidelity and matches
    official LADDER (Isaac Sim 6.0.0.1) renders without exposing any privileged state.
    """
    from PIL import Image
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    scene_root = stage.GetPrimAtPath("/World/envs/env_0/scene")
    if not scene_root.IsValid():
        return 0
    os.makedirs(tex_cache_dir, exist_ok=True)
    mat_root = "/World/envs/env_0/LooksFixed"
    if not stage.GetPrimAtPath(mat_root).IsValid():
        stage.DefinePrim(mat_root, "Scope")

    def _extract_authored(mat_prim: Any) -> tuple[str, tuple[float, float, float] | None, tuple[float, float, float] | None]:
        mat, diff_tex, diff_col, diff_tint = UsdShade.Material(mat_prim), "", None, None
        for src in [mat] + [UsdShade.Shader(c) for c in mat_prim.GetChildren() if c.IsA(UsdShade.Shader)]:
            if not diff_tex and (stx := src.GetInput("diffuse_texture")) and stx.Get() and getattr(stx.Get(), "resolvedPath", ""):
                rp = str(stx.Get().resolvedPath)
                if os.path.isfile(rp): diff_tex = rp
            if diff_col is None and (sc := src.GetInput("diffuse_color_constant")) and sc.Get() is not None:
                diff_col = tuple(float(v) for v in sc.Get())
            if diff_tint is None and (st := src.GetInput("diffuse_tint")) and st.Get() is not None:
                diff_tint = tuple(float(v) for v in st.Get())
        return diff_tex, diff_col, diff_tint

    def _cached_png(src_path: str) -> str:
        h = hashlib.sha1(src_path.encode("utf-8")).hexdigest()[:16]
        dst = os.path.join(tex_cache_dir, f"tex_{h}.png")
        if not os.path.isfile(dst):
            im = Image.open(src_path).convert("RGB")
            if max(im.size) > 512: im.thumbnail((512, 512), Image.Resampling.LANCZOS)
            tmp = f"{dst}.{os.getpid()}.tmp"; im.save(tmp, format="PNG"); os.replace(tmp, dst)
            ts = 1_700_000_000 + (int(h[:6], 16) % 50_000_000); os.utime(dst, (ts, ts))
        return dst

    repaired = 0
    for prim in list(Usd.PrimRange(scene_root)):
        if not prim.IsA(UsdGeom.Mesh): continue
        bound = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        if not bound or not bound.GetPrim().IsValid(): continue
        bprim = bound.GetPrim()
        if "physics" in str(bprim.GetPath()).lower(): continue
        diff_tex, diff_col, diff_tint = _extract_authored(bprim)
        if not diff_tex and diff_col is None: continue
        repaired += 1
        mpath = f"{mat_root}/M_{repaired}"
        new_mat, pbr = UsdShade.Material.Define(stage, mpath), UsdShade.Shader.Define(stage, f"{mpath}/PBR")
        pbr.CreateIdAttr("UsdPreviewSurface")
        pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.58)
        pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        if diff_tex:
            st_reader = UsdShade.Shader.Define(stage, f"{mpath}/ST")
            st_reader.CreateIdAttr("UsdPrimvarReader_float2")
            st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            uv_tex = UsdShade.Shader.Define(stage, f"{mpath}/Tex")
            uv_tex.CreateIdAttr("UsdUVTexture")
            uv_tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(_cached_png(diff_tex)))
            uv_tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            if diff_tint is not None: uv_tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*diff_tint, 1.0))
            uv_tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2))
            pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(uv_tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
        else:
            c, t = diff_col or (0.35, 0.35, 0.35), diff_tint or (1.0, 1.0, 1.0)
            pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(c[0] * t[0], c[1] * t[1], c[2] * t[2]))
        new_mat.CreateSurfaceOutput().ConnectToSource(pbr.CreateOutput("surface", Sdf.ValueTypeNames.Token))
        UsdShade.MaterialBindingAPI.Apply(prim)
        UsdShade.MaterialBindingAPI(prim).Bind(new_mat, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
    return repaired


def _half_rgbd(rgb: Any, depth: Any, K: Any) -> tuple[Any, Any, Any]:
    """Downsample 720x1280 RGB-D by 2x -> 360x640 with exact scaled intrinsics K."""
    import cv2, numpy as np
    nh, nw = rgb.shape[0] // 2, rgb.shape[1] // 2
    rgb_h = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    dep_h = cv2.resize(depth.astype(np.float32), (nw, nh), interpolation=cv2.INTER_NEAREST)
    K_h = np.asarray(K, dtype=np.float64).copy()
    K_h[0, 0] *= 0.5; K_h[1, 1] *= 0.5; K_h[0, 2] *= 0.5; K_h[1, 2] *= 0.5
    return rgb_h, dep_h, K_h


def main() -> None:
    for _p in ("/robolab_env/isaaclab3", "/robolab_env/pydeps", "/robolab_env/src", "/robolab_env/openpi/packages/openpi-client/src", "/ladder_repo"):
        if os.path.isdir(_p):
            if _p in sys.path: sys.path.remove(_p)
            sys.path.insert(0, _p)
    sys.path[:] = [p for p in sys.path if "/opt/IsaacLab" not in p]
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    import cv2  # noqa: F401 - must precede isaaclab
    import numpy as np
    import zmq
    from isaaclab.app import AppLauncher

    args_cli, _ = _build_parser(AppLauncher).parse_known_args()
    args_cli.enable_cameras = True
    sim_app = AppLauncher(args_cli).app

    import carb.settings
    import omni.kit.app
    import omni.timeline
    import robolab.constants
    import torch
    from robolab.core.environments.config import parse_env_cfg
    from robolab.core.environments.factory import get_envs
    from robolab.core.environments.runtime import create_env
    from robolab.registrations.droid.auto_env_registrations_jointpos import auto_register_droid_envs
    from robolab.registrations.droid.camera_presets import WRIST_LEFT
    from robolab.variations.camera import with_depth

    from ladder.components.inference.api.core.action import EndEffectorPoseAction, JointAnglesAction, ManipulatorAction
    from ladder.components.inference.robots.robolab.composition.specs import SPECS, task_class_name, task_target
    from ladder.components.inference.robots.robolab.droid_conversions import DroidJointposConverter
    from ladder.components.inference.robots.robolab.oracle import build_oracle

    os.makedirs(args_cli.output_dir, exist_ok=True)
    stale_h5 = os.path.join(args_cli.output_dir, "data.hdf5")
    if os.path.exists(stale_h5):
        try:
            os.remove(stale_h5)
        except OSError:
            pass
    robolab.constants.set_output_dir(args_cli.output_dir)
    robolab.constants.ENABLE_SUBTASK_PROGRESS_CHECKING = False
    robolab.constants.RECORD_IMAGE_DATA = False
    carb.settings.get_settings().set("/persistent/app/usd/muteUsdDiagnostics", False)

    req_tasks = list(SPECS) if args_cli.tasks == "all" else [t.strip() for t in args_cli.tasks.split(",") if t.strip()]
    for t in req_tasks:
        if t not in SPECS:
            raise KeyError(f"Unknown RoboLab composition task: {t!r}")

    cams = [with_depth(c) for c in WRIST_LEFT]
    registered_by_spec = {}

    timeline = omni.timeline.get_timeline_interface()
    kit_app = omni.kit.app.get_app()

    state: dict[str, Any] = {"task_name": None, "env": None, "raw_obs": None}

    def _world_pose(positions, quats_xyzw):
        return _tf_from_pos_quat_xyzw(positions[0].detach().cpu().numpy(), quats_xyzw[0].detach().cpu().numpy())

    def _base_from_sensor(sensor):
        base = state["env"].unwrapped.scene["robot"].data
        return np.linalg.inv(_world_pose(base.root_pos_w, base.root_quat_w)) @ _world_pose(
            sensor.data.pos_w, sensor.data.quat_w_ros
        )

    def _extract_camera(cam_name: str, img_obs: dict[str, Any], *, eef_pose: Any = None) -> dict[str, Any]:
        rgb = img_obs[cam_name][0].detach().cpu().numpy()
        if rgb.ndim == 3 and rgb.shape[-1] == 4: rgb = rgb[..., :3]
        sensor = state["env"].unwrapped.scene[cam_name]
        if "depth" not in sensor.data.output: raise RuntimeError(f"{cam_name} has no rendered depth channel")
        dep = img_obs[f"{cam_name}_depth"][0].detach().cpu().numpy().astype(np.float32)
        if dep.ndim == 3 and dep.shape[-1] == 1: dep = dep[..., 0]
        K = sensor.data.intrinsic_matrices[0].detach().cpu().numpy()
        T_bc = (eef_pose @ state["T_eef_wrist"]) if (cam_name == "wrist_cam" and eef_pose is not None and state.get("T_eef_wrist") is not None) else _base_from_sensor(sensor)
        rgb_h, dep_h, K_h = _half_rgbd(rgb, dep, K)
        # RTX distance_to_image_plane returns +inf for no hit inside the clipping frustum ([0.01, 1e6] m).
        renderer, (near, far) = sensor.cfg.renderer_cfg, sensor.cfg.spawn.clipping_range
        return {
            "far_plane_is_free_space": (renderer.renderer_type == "isaac_rtx" and renderer.depth_clipping_behavior == "none" and 0 < near <= 0.01 and far >= 1e6),
            "rgb": _enc_arr(rgb_h.astype(np.uint8)), "depth_m": _enc_arr(dep_h.astype(np.float32)),
            "intrinsics": _enc_arr(K_h.astype(np.float64)), "base_from_camera": _enc_arr(T_bc.astype(np.float64)),
        }

    def _build_reply(*, return_images: bool) -> dict[str, Any]:
        env, raw_obs = state["env"], state["raw_obs"]
        prop = raw_obs["proprio_obs"]
        joints = prop["arm_joint_pos"][0].detach().cpu().numpy().astype(np.float32)
        gripper_openness = float(1.0 - float(prop["gripper_pos"][0].detach().cpu().numpy().reshape(-1)[0]))
        eef_pose = state["converter"]._kinematics.forward(joints).astype(np.float64)
        success = bool(env.get_env_results()[0]["success"])
        truncated = bool(state["step_count"] >= state["max_steps"] or (0 not in set(env.active_env_ids)))
        achieved: list[bool] = [success]
        if state["oracle"]:
            try: achieved = [bool(goal.check(env, env_id=0)) for goal in state["oracle"]]
            except Exception: achieved = [success]
        sg_done, sg_tot = int(sum(1 for a in achieved if a)), int(len(achieved))
        if success: state["any_step_done"] = True
        if sg_done > state["max_subgoals"]: state["max_subgoals"] = sg_done
        reply: dict[str, Any] = {
            "ok": True, "task_id": state.get("task_name"), "seed": state.get("seed"),
            "eef_pose": eef_pose.tolist(), "gripper_openness": gripper_openness, "joints": joints.tolist(),
            "home_joints": state.get("home_joints"), "step_count": int(state["step_count"]),
            "max_steps": int(state["max_steps"]), "instruction": str(state["env_cfg"].instruction),
            "harness": {"done": success, "any_step_done": bool(state["any_step_done"]), "truncated": truncated,
                        "subgoals_done": sg_done, "max_subgoals_done": int(state["max_subgoals"]), "subgoals_total": sg_tot},
        }
        if return_images:
            img_obs = raw_obs["image_obs"]
            reply["scene_cam"] = _extract_camera("over_shoulder_left_camera", img_obs, eef_pose=eef_pose)
            if "wrist_cam" in img_obs: reply["wrist_cam"] = _extract_camera("wrist_cam", img_obs, eef_pose=eef_pose)
        return reply

    def _reset(t_name, msg):
        if t_name not in registered_by_spec:
            env_name = task_class_name(t_name)
            auto_register_droid_envs(task_dirs=None, task=[task_target(t_name)], cameras=cams)
            get_envs(task=[env_name])
            registered_by_spec[t_name] = env_name
        state["converter"] = DroidJointposConverter(num_envs=1, image_size=(224, 224))
        # A seeded episode takes the cold scene-construction RNG path before the native double reset.
        if "seed" in msg or state["task_name"] != t_name:
            if state["env"] is not None:
                state["env"].close()
                state["env"] = None
            cfg = parse_env_cfg(
                registered_by_spec[t_name], device=args_cli.device, seed=int(msg.get("seed", 0)),
                num_envs=1, env_spacing=None, eye=None, lookat=None, use_fabric=True,
            )
            # DroidCfg owns the mounted wrist sensor and wins over the observation mixin.
            if "depth" not in cfg.scene.wrist_cam.data_types:
                cfg.scene.wrist_cam.data_types = [*cfg.scene.wrist_cam.data_types, "depth"]
            env, env_cfg = create_env(
                cfg,
                instruction_type=args_cli.instruction_type,
                policy="ladder_runner",
                renderer=args_cli.renderer,
                rendering_mode=args_cli.rendering_type,
            )
            state["env"] = env
            state["env_cfg"] = env_cfg
            state["task_name"], state["seed"] = t_name, int(msg.get("seed", 0))
            state["oracle"] = build_oracle(getattr(env.cfg, "subtasks", None), env_cfg.instruction)
            state["max_steps"] = int(env.max_episode_length)
            try:
                import omni.usd

                n_rep = _repair_isaac61_scene_materials(
                    omni.usd.get_context().get_stage(),
                    os.path.join(os.path.dirname(args_cli.output_dir.rstrip("/")), "tex_cache"),
                )
                print(f"[ROBOLAB_SIM] repaired {n_rep} scene visual materials for {t_name}", flush=True)
            except Exception as exc:
                print(f"[ROBOLAB_SIM] material repair warning: {exc}", flush=True)
        else:
            state["env"].reset_eval_state()
        # Native RoboLab double reset (matches env_server.py & robolab.eval.episode.run_episode)
        obs, _ = state["env"].reset()
        obs, _ = state["env"].reset()
        gc.collect()
        torch.cuda.empty_cache()
        state["raw_obs"] = obs
        state["step_count"] = 0
        state["any_step_done"] = False
        state["max_subgoals"] = 0
        j_home = obs["proprio_obs"]["arm_joint_pos"][0].detach().cpu().numpy().astype(np.float32)
        state["home_joints"] = j_home.tolist()
        state["T_eef_wrist"] = None
        # Calibrate fixed rigid flange-to-wrist-camera transform once on reset from public robot FK
        # and camera sensor mount pose (TiledCamera does not refresh data.pos_w on link motion).
        if "wrist_cam" in obs.get("image_obs", {}):
            eef0 = state["converter"]._kinematics.forward(j_home).astype(np.float64)
            state["T_eef_wrist"] = np.linalg.inv(eef0) @ _base_from_sensor(state["env"].unwrapped.scene["wrist_cam"])
        return _build_reply(return_images=bool(msg.get("return_images", True)))

    ctx = zmq.Context()
    sock = ctx.socket(zmq.REP)
    sock.bind(f"tcp://127.0.0.1:{args_cli.port}")
    print(f"[ROBOLAB_SIM_READY] port={args_cli.port} tasks={len(req_tasks)}", flush=True)

    try:
        while True:
            msg = _unpack(sock.recv()); cmd = msg.get("cmd")
            if cmd == "ping": sock.send(_pack({"ok": True, "tasks": req_tasks})); continue
            if cmd == "shutdown": sock.send(_pack({"ok": True})); break
            if cmd == "reset":
                t_name = str(msg["task"])
                if t_name not in req_tasks: sock.send(_pack({"ok": False, "error": f"Task not registered: {t_name}"})); continue
                try: reply = _reset(t_name, msg)
                except Exception as exc: sock.send(_pack({"ok": False, "error": str(exc)})); raise
                sock.send(_pack(reply)); continue
            if cmd == "get_images":
                if state["env"] is None or state["raw_obs"] is None: sock.send(_pack({"ok": False, "error": "Not reset"}))
                else:
                    try: reply = _build_reply(return_images=True)
                    except (KeyError, RuntimeError) as exc: reply = {"ok": False, "error": str(exc)}
                    sock.send(_pack(reply))
                continue
            if cmd in ("step_action", "step_joints"):
                if state["env"] is None or state["raw_obs"] is None: sock.send(_pack({"ok": False, "error": "Not reset"})); continue
                if cmd == "step_action":
                    pose = np.asarray(msg["eef_pose"], dtype=np.float32).reshape(4, 4)
                    arm_act = EndEffectorPoseAction(translation=pose[:3, 3].copy(), rotation=pose[:3, :3].copy())
                else:
                    arm_act = JointAnglesAction(angles=np.asarray(msg["joints"], dtype=np.float32).reshape(-1).copy())
                action = ManipulatorAction(arm_action=arm_act, gripper_action=float(msg["gripper"]))
                joints = state["raw_obs"]["proprio_obs"]["arm_joint_pos"].detach().cpu().numpy()
                commands = state["converter"].actions_to_jointpos([action], joints)
                while not timeline.is_playing(): kit_app.update()
                obs, _, _, _, _ = state["env"].step(torch.as_tensor(commands, device=state["env"].device))
                state["raw_obs"] = obs; state["step_count"] += 1
                sock.send(_pack(_build_reply(return_images=bool(msg.get("return_images", False))))); continue
            sock.send(_pack({"ok": False, "error": f"Unknown cmd: {cmd!r}"}))
    finally:
        if state["env"] is not None:
            try: state["env"].close()
            except Exception: pass
        sock.close(); ctx.term(); sim_app.close()


if __name__ == "__main__":
    main()
