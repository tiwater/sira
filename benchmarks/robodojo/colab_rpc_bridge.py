"""Remote Colab RoboDojo RPC bridge for offloading Isaac Sim 5.1 physics/rendering.

Runs ONLY the upstream native `hybrid_rollout.robodojo.robodojo_server.server` process
inside a Colab GPU session (`colab --auth=adc exec -s <session>`), executing full
trajectory chunk batches over Colab's local loopback TCP socket (1 RTT per motion segment)
while keeping Perception (`CalibratedVisionOwner` + optional SAM3), Policy/Governance
(`sira_agent_runner` / `GovernedMcpProxy`), and Host Kinematics/Contact Guarding
(`RoboDojoBimanualMcpHost`) local with zero OAuth token forwarding and zero host GPU contention.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
from pathlib import Path
import select
import shutil
import subprocess
import time
from typing import Any, Callable, Mapping

import numpy as np
from PIL import Image

from .mcp_embodiment import RoboDojoEpisodeHandle

RESULT_MARKER = "__SIRA_COLAB_RPC_JSON__:"
BRIDGE_VERSION = "v6"
BRIDGE_INSTALLED_TOKEN = "__SIRA_COLAB_BRIDGE_INSTALLED_V6__"

FATAL_COLAB_INFRA_TOKENS: tuple[str, ...] = (
    "robodojo_no_active_server",
    "robodojo_loopback_closed",
    "WebSocketConnectionClosedException",
    "Connection was lost",
    "Persistent ColabRuntime worker exited",
    "Persistent ColabRuntime worker failed to connect",
    "NameError: name '_SIRA_MGR' is not defined",
    "No such kernel",
    "Kernel died",
)


class ColabInfraDisconnectError(ConnectionError):
    """Raised when the Colab WebSocket or remote RoboDojo server is fatally disconnected."""


def is_fatal_colab_infra_error(text: str) -> bool:
    s = str(text or "")
    return any(tok in s for tok in FATAL_COLAB_INFRA_TOKENS)

# Resident Python helper installed once into the Colab IPython kernel (persists across `colab exec`)
COLAB_KERNEL_BRIDGE_CODE = r'''
import base64, io, json, math, os, socket, subprocess, sys, threading, time
from pathlib import Path
import numpy as np
from PIL import Image

_ROOT = Path("/content/robodojo-work")
_RT = json.loads((_ROOT / "runtime_env.json").read_text())
_PY = str(_RT["python"])
_DOJO = str(_RT["dojo"])
_ENV = dict(os.environ, **{k: str(v) for k, v in (_RT.get("env_overrides") or {}).items()})
for _p in _ENV.get("PYTHONPATH", "").split(os.pathsep):
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)

from hybrid_rollout.robodojo.robodojo_server.protocol import RPCClient as _ColabRPCClient
from benchmarks.robodojo.joint_prefix import check_ack as _check_ack, parked_at_rest as _parked_at_rest

def _find_free_port(start: int = 19200) -> int:
    for cand in range(start, start + 300):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", cand)) != 0:
                return cand
    raise RuntimeError("No free localhost TCP port on Colab VM")

def _encode_value(val):
    if isinstance(val, np.ndarray):
        if val.ndim == 3 and val.shape[2] == 3 and val.dtype == np.uint8:
            buf = io.BytesIO()
            Image.fromarray(val).save(buf, format="JPEG", quality=94)
            return {"__jpeg_rgb__": base64.b64encode(buf.getvalue()).decode("ascii")}
        return {"__ndarray__": True, "dtype": str(val.dtype), "shape": list(val.shape), "b64": base64.b64encode(val.tobytes()).decode("ascii")}
    if isinstance(val, (np.floating,)):
        return float(val)
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.bool_,)):
        return bool(val)
    if isinstance(val, dict):
        return {str(k): _encode_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_encode_value(v) for v in val]
    return val

def _decode_value(val):
    if isinstance(val, dict):
        if val.get("__ndarray__"):
            raw = base64.b64decode(val["b64"])
            return np.frombuffer(raw, dtype=np.dtype(val["dtype"])).reshape(val["shape"]).copy()
        return {k: _decode_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_decode_value(v) for v in val]
    return val

class _SiraColabSimManagerV2:
    def __init__(self):
        self.proc = None
        self.client = None
        self.log_file = None
        self.sim_dir = None
        self.port = None
        self.ep_count = 0

    def _with_heartbeat(self, fn, interval_s: float = 12.0):
        stop_ev = threading.Event()
        def _beat():
            while not stop_ev.wait(interval_s):
                try:
                    print(".", flush=True)
                except Exception:
                    break
        th = threading.Thread(target=_beat, daemon=True)
        th.start()
        try:
            return fn()
        finally:
            stop_ev.set()
            th.join(timeout=1.0)

    def _require_client(self):
        if self.client is None:
            raise ConnectionError("robodojo_no_active_server: no active RoboDojo server on Colab")
        if getattr(self.client, "sock", None) is None:
            raise ConnectionError("robodojo_loopback_closed: RoboDojo loopback TCP socket closed")
        return self.client

    def close_current(self):
        if self.client is not None:
            try:
                self.client.close()
            except Exception:
                pass
            self.client = None
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=3)
            except Exception:
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
                except Exception:
                    pass
            self.proc = None
        # Ensure no orphaned Isaac Sim server lingers and OOMs 12 GiB Colab Standard VMs
        try:
            subprocess.run(["pkill", "-9", "-f", "robodojo_server.server"], check=False, timeout=5)
        except Exception:
            pass
        if self.log_file is not None:
            try:
                self.log_file.close()
            except Exception:
                pass
            self.log_file = None

    def spawn(self, task_id: str, eval_seed: int = 0):
        self.close_current()
        self.ep_count += 1
        ep_root = _ROOT / "runs" / f"ep_{self.ep_count:03d}_{task_id}_{int(time.time())}"
        self.sim_dir = ep_root / "sim"
        self.sim_dir.mkdir(parents=True, exist_ok=True)
        self.port = _find_free_port(19200 + (self.ep_count * 7) % 200)
        log_path = ep_root / "server.log"
        self.log_file = log_path.open("w", encoding="utf-8")
        cmd = [
            _PY, "-u", "-m", "hybrid_rollout.robodojo.robodojo_server.server",
            "--task", str(task_id),
            "--eval-seed", str(int(eval_seed)),
            "--output", str(self.sim_dir),
            "--port", str(self.port),
            "--no-gripper-contact",
            "--no-pi-force-hold",
            "--experience", "isaaclab.python.headless.rendering.kit",
            "--kit_args= --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera "
            "--/physics/updateToUsd=true --/app/useFabricSceneDelegate=false "
            "--/rtx/hydra/readTransformsFromFabricInRenderDelegate=false",
        ]
        t0 = time.monotonic()
        self.proc = subprocess.Popen(cmd, cwd=_DOJO, env=_ENV, stdout=self.log_file, stderr=subprocess.STDOUT)
        deadline = t0 + 360.0
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                self.log_file.flush()
                tail = log_path.read_text(errors="replace")[-3000:]
                raise RuntimeError(f"Colab RoboDojo server exited early (code={self.proc.returncode}):\n{tail}")
            txt = log_path.read_text(errors="replace")
            if '"event": "ready"' not in txt:
                print(".", flush=True)
                time.sleep(1.5)
                continue
            try:
                c = _ColabRPCClient("127.0.0.1", self.port, timeout=480)
                meta = self._with_heartbeat(lambda: c.request("metadata"))
                self.client = c
                return {"ok": True, "port": self.port, "sim_dir": str(self.sim_dir), "boot_s": round(time.monotonic() - t0, 2), "gpu": _RT.get("gpu", ""), "metadata": meta}
            except Exception:
                time.sleep(0.5)
        self.close_current()
        raise TimeoutError("Timed out waiting for Colab RoboDojo server startup")

    def rpc(self, op: str, kwargs: dict):
        client = self._require_client()
        dec = _decode_value(kwargs)
        res = self._with_heartbeat(lambda: client.request(op, **dec))
        out = {"result": res}
        if op == "finish_pilot" and self.sim_dir is not None:
            t_end = time.monotonic() + 30.0
            ev_p = self.sim_dir / "evaluation_outcome.json"
            sum_p = self.sim_dir / "summary.json"
            while time.monotonic() < t_end and not (ev_p.is_file() and sum_p.is_file()):
                time.sleep(0.3)
            if ev_p.is_file():
                out["evaluation_outcome"] = json.loads(ev_p.read_text())
            if sum_p.is_file():
                out["summary"] = json.loads(sum_p.read_text())
        return out

    def dispatch_batch(self, episode_id: str, start_tick: int, max_steps: int, actions: np.ndarray, request_prefix: str, chunk_size: int = 15, slip_arm_side: int = -1, slip_min_width_m: float = 0.0012):
        client = self._require_client()
        arr = np.asarray(actions, dtype=np.float32)
        stride = max(1, min(15, int(chunk_size)))
        tick = int(start_tick)
        total_sent = 0
        executed_chunks = 0
        total_chunks = int(math.ceil(len(arr) / float(stride)))
        terminated = False
        truncated = False
        halted_early = False
        halt_reason = ""
        halted_chunk_index = None
        chunk_summaries = []
        for c_idx, off in enumerate(range(0, len(arr), stride)):
            if terminated or truncated:
                break
            rem = int(max_steps) - tick
            if rem <= 0:
                truncated = True
                break
            sent = arr[off : off + min(stride, rem)]
            req_id = f"{episode_id}-{request_prefix}-{tick}-{c_idx}"
            res = self._with_heartbeat(
                lambda: client.request("chunk_step", episode_id=episode_id, step_id=tick, actions=sent, student_prediction_id=req_id)
            )
            rows = _check_ack(res, episode_id, tick, sent)
            tick = int(res["step_id"])
            total_sent += len(rows)
            executed_chunks += 1
            last_row = rows[-1]
            terminated = bool(last_row["terminated"])
            truncated = bool(last_row["truncated"])
            row_obs = last_row.get("obs") or {}
            # Keep only lightweight proprioceptive fields per chunk (skip 3x RGB JPEG encoding on intermediate ticks)
            light_obs = {
                k: row_obs[k]
                for k in ("states", "joint_efforts", "efforts", "finger_positions_available", "finger_positions_m")
                if k in row_obs
            }
            chunk_summaries.append({
                "chunk_idx": c_idx,
                "cmd_last": sent[-1].copy(),
                "obs": light_obs,
            })
            print(".", flush=True)
            if slip_arm_side in (0, 1) and float(slip_min_width_m) > 0.0 and bool(row_obs.get("finger_positions_available", False)) and "finger_positions_m" in row_obs:
                fpos = np.asarray(row_obs["finger_positions_m"], dtype=float)
                if fpos.shape == (2, 2) and np.isfinite(fpos).all():
                    fw = float(np.sum(np.abs(fpos[slip_arm_side])))
                    if fw <= float(slip_min_width_m):
                        halted_early = True
                        halt_reason = f"held_object_slipped_mid_carry:finger_width_m={fw:.4f}"
                        halted_chunk_index = c_idx
                        break
        obs = self._with_heartbeat(lambda: client.request("teacher_observation", episode_id=episode_id, step_id=tick))
        return {
            "executed_steps": total_sent,
            "step_id": tick,
            "terminated": terminated,
            "truncated": truncated,
            "halted_early": halted_early,
            "halt_reason": halt_reason,
            "executed_chunks": executed_chunks,
            "total_chunks": total_chunks,
            "halted_chunk_index": halted_chunk_index,
            "chunk_summaries": chunk_summaries,
            "obs": obs,
        }

    def park_and_finish(self, episode_id: str, start_tick: int, max_steps: int, home_cmd: np.ndarray, home_state: np.ndarray, reason: str):
        client = self._require_client()
        tick = int(start_tick)
        stationary_ticks = 0
        obs = self._with_heartbeat(lambda: client.request("teacher_observation", episode_id=episode_id, step_id=tick))
        state = np.asarray(obs["states"], dtype=np.float32)
        terminated = False
        truncated = False
        final_reason = str(reason)
        while tick < int(max_steps) and _parked_at_rest(state, home_cmd, home_state):
            count = min(15, int(max_steps) - tick)
            sent = np.repeat(home_cmd[None, :], count, axis=0)
            req_id = f"{episode_id}-park-{tick}"
            res = self._with_heartbeat(
                lambda: client.request("chunk_step", episode_id=episode_id, step_id=tick, actions=sent, student_prediction_id=req_id)
            )
            rows = _check_ack(res, episode_id, tick, sent)
            tick = int(rows[-1]["step_id"])
            stationary_ticks += len(rows)
            state = np.asarray(rows[-1]["obs"]["states"], dtype=np.float32)
            terminated = bool(rows[-1]["terminated"])
            truncated = bool(rows[-1]["truncated"])
            print(".", flush=True)
            if terminated or truncated:
                final_reason = "terminal"
                break
        final = self._with_heartbeat(lambda: client.request("finish_pilot", episode_id=episode_id, step_id=tick, reason=final_reason))
        t_end = time.monotonic() + 30.0
        ev_p = self.sim_dir / "evaluation_outcome.json"
        sum_p = self.sim_dir / "summary.json"
        while time.monotonic() < t_end and not (ev_p.is_file() and sum_p.is_file()):
            time.sleep(0.3)
        out = {
            "tick": tick,
            "stationary_ticks": stationary_ticks,
            "terminated": terminated,
            "truncated": truncated,
            "final_reason": final_reason,
            "final": final,
        }
        if ev_p.is_file():
            out["evaluation_outcome"] = json.loads(ev_p.read_text())
        if sum_p.is_file():
            out["summary"] = json.loads(sum_p.read_text())
        return out

if globals().get("_SIRA_BRIDGE_VER") != "v6":
    if "_SIRA_MGR" in globals():
        try:
            _SIRA_MGR.close_current()
        except Exception:
            pass
    _SIRA_MGR = _SiraColabSimManagerV2()
    _SIRA_BRIDGE_VER = "v6"
print("__SIRA_COLAB_BRIDGE_INSTALLED_V6__")
'''


def _encode_local(val: Any) -> Any:
    if isinstance(val, np.ndarray):
        return {
            "__ndarray__": True,
            "dtype": str(val.dtype),
            "shape": list(val.shape),
            "b64": base64.b64encode(val.tobytes()).decode("ascii"),
        }
    if isinstance(val, (np.floating,)):
        return float(val)
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.bool_,)):
        return bool(val)
    if isinstance(val, Mapping):
        return {str(k): _encode_local(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_encode_local(v) for v in val]
    return val


def _decode_local(val: Any) -> Any:
    if isinstance(val, dict):
        if "__jpeg_rgb__" in val:
            im = Image.open(io.BytesIO(base64.b64decode(val["__jpeg_rgb__"]))).convert("RGB")
            return np.asarray(im, dtype=np.uint8)
        if val.get("__ndarray__"):
            raw = base64.b64decode(val["b64"])
            return np.frombuffer(raw, dtype=np.dtype(val["dtype"])).reshape(val["shape"]).copy()
        return {k: _decode_local(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_decode_local(v) for v in val]
    return val


_PERSISTENT_WORKER_SCRIPT = r'''
import json, sys, traceback
from colab_cli.auth import AuthProvider
from colab_cli.common import state
from colab_cli.runtime import ColabRuntime

session_arg = sys.argv[1]
auth_arg = sys.argv[2].lower()
state.auth_provider = AuthProvider.ADC if auth_arg == "adc" else AuthProvider.OAUTH2

runtime = None

def _connect():
    global runtime
    name = state.resolve_session(session_arg)
    s = state.get_session(name)
    def on_started(kid):
        s.kernel_id = kid
        state.store.add(s)
    def on_sess_started(sid):
        s.session_id = sid
        state.store.add(s)
    rt = ColabRuntime(
        s.url,
        s.token,
        kernel_id=s.kernel_id,
        session_id=s.session_id,
        on_kernel_started=on_started,
        on_session_started=on_sess_started,
    )
    rt.execute_code("import os; os.makedirs('/content', exist_ok=True); os.chdir('/content')", timeout=45.0)
    runtime = rt

_connect()
sys.stdout.write(json.dumps({"ready": True}) + "\n")
sys.stdout.flush()

for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    req = json.loads(raw)
    if req.get("op") == "close":
        break
    code = str(req["code"])
    t_idle = float(req.get("idle_timeout_s") or 90.0)
    try:
        if runtime is None:
            _connect()
        outs = runtime.execute_code(code, timeout=t_idle)
        stdout_parts = []
        err_parts = []
        for o in outs:
            ot = o.get("output_type")
            if ot == "stream":
                txt = o.get("text", "")
                if isinstance(txt, list):
                    txt = "".join(txt)
                if o.get("name") == "stderr":
                    err_parts.append(txt)
                else:
                    stdout_parts.append(txt)
            elif ot == "error":
                tb = "\n".join(o.get("traceback") or [])
                err_parts.append(f"{o.get('ename')}: {o.get('evalue')}\n{tb}")
        if err_parts and not any("__SIRA_COLAB_RPC_JSON__:" in p or "__SIRA_COLAB_BRIDGE_INSTALLED_V6__" in p for p in stdout_parts):
            resp = {"ok": False, "stdout": "".join(stdout_parts), "error": "".join(err_parts)}
        else:
            resp = {"ok": True, "stdout": "".join(stdout_parts), "stderr": "".join(err_parts)}
    except Exception as exc:
        runtime = None
        resp = {"ok": False, "stdout": "", "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1000:]}"}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
'''


def _resolve_colab_python() -> str | None:
    """Resolve the Python interpreter installed with `colab` CLI from its shebang (no hard-coded paths)."""
    colab_bin = shutil.which("colab")
    if not colab_bin:
        return None
    try:
        first = Path(colab_bin).read_text(encoding="utf-8", errors="ignore").splitlines()[0].strip()
        if first.startswith("#!"):
            cand = first[2:].strip().split()[0]
            if Path(cand).is_file():
                return cand
    except Exception:
        return None
    return None


def _read_line_with_timeout(stream: Any, *, timeout_s: float, leftover: bytearray | None = None) -> str:
    """Read one newline-terminated UTF-8 line from a subprocess pipe with a hard wall-clock deadline."""
    buf = leftover if leftover is not None else bytearray()
    nl0 = buf.find(b"\n")
    if nl0 >= 0:
        line = bytes(buf[: nl0 + 1])
        del buf[: nl0 + 1]
        return line.decode("utf-8", errors="replace")
    deadline = time.monotonic() + max(0.05, float(timeout_s))
    fd = stream.fileno()
    while True:
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            raise TimeoutError(f"Colab persistent worker wall-clock timeout after {timeout_s:.1f}s")
        ready, _, _ = select.select([fd], [], [], min(rem, 0.5))
        if not ready:
            continue
        chunk = os.read(fd, 65536)
        if not chunk:
            out = bytes(buf)
            buf.clear()
            return out.decode("utf-8", errors="replace")
        buf.extend(chunk)
        nl = buf.find(b"\n")
        if nl >= 0:
            line = bytes(buf[: nl + 1])
            del buf[: nl + 1]
            return line.decode("utf-8", errors="replace")


class ColabExecClient:
    """Persistent single-WebSocket RPC client against `_SIRA_MGR` in a live Colab kernel."""

    def __init__(self, session_name: str, *, auth: str = "adc") -> None:
        self.session_name = str(session_name)
        self.auth = str(auth)
        self._installed = False
        self._worker: subprocess.Popen[bytes] | None = None
        self._worker_buf = bytearray()
        self._colab_py = _resolve_colab_python()

    def _stop_worker(self) -> None:
        self._worker_buf.clear()
        if self._worker is not None:
            try:
                if self._worker.stdin is not None:
                    self._worker.stdin.close()
                self._worker.terminate()
                self._worker.wait(timeout=3)
            except Exception:
                try:
                    self._worker.kill()
                    self._worker.wait(timeout=2)
                except Exception:
                    pass
            self._worker = None

    def close(self) -> None:
        self._stop_worker()
        self._installed = False

    def reconnect(self) -> None:
        """Reset local persistent worker and reinstall the Colab kernel bridge cleanly."""
        self._stop_worker()
        self._installed = False
        self.ensure_installed()

    def _ensure_worker(self, *, connect_timeout_s: float = 90.0) -> subprocess.Popen[bytes] | None:
        if not self._colab_py:
            return None
        if self._worker is not None and self._worker.poll() is None:
            return self._worker
        self._stop_worker()
        proc = subprocess.Popen(
            [self._colab_py, "-u", "-c", _PERSISTENT_WORKER_SCRIPT, self.session_name, self.auth],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        assert proc.stdout is not None
        try:
            ready_line = _read_line_with_timeout(proc.stdout, timeout_s=connect_timeout_s, leftover=self._worker_buf)
        except TimeoutError as exc:
            proc.kill()
            proc.wait(timeout=2)
            raise TimeoutError(f"Persistent ColabRuntime worker timed out connecting ({connect_timeout_s:.0f}s)") from exc
        if not ready_line or '"ready": true' not in ready_line:
            err_tail = proc.stderr.read().decode("utf-8", errors="replace")[-1000:] if proc.stderr is not None else ""
            proc.kill()
            raise RuntimeError(f"Persistent ColabRuntime worker failed to connect: {ready_line!r} {err_tail}")
        self._worker = proc
        return proc

    def _exec(
        self,
        code: str,
        *,
        timeout_s: float = 0.0,
        wall_timeout_s: float = 0.0,
        retry_on_ws_close: bool = False,
    ) -> str:
        idle_t = float(timeout_s) if float(timeout_s) > 0.0 else 90.0
        wall_t = float(wall_timeout_s) if float(wall_timeout_s) > 0.0 else max(idle_t + 90.0, 300.0)
        max_attempts = 3 if retry_on_ws_close else 1
        last_err = ""
        for attempt in range(max_attempts):
            worker = self._ensure_worker(connect_timeout_s=min(90.0, wall_t))
            if worker is not None:
                assert worker.stdin is not None and worker.stdout is not None
                try:
                    payload = (json.dumps({"code": code, "idle_timeout_s": idle_t}) + "\n").encode("utf-8")
                    worker.stdin.write(payload)
                    worker.stdin.flush()
                    line = _read_line_with_timeout(worker.stdout, timeout_s=wall_t, leftover=self._worker_buf)
                    if not line:
                        self._stop_worker()
                        self._installed = False
                        raise ColabInfraDisconnectError("Persistent ColabRuntime worker exited unexpectedly (EOF)")
                    resp = json.loads(line)
                    if resp.get("ok"):
                        return str(resp.get("stdout") or "")
                    err_txt = str(resp.get("error") or "unknown worker error")
                    ws_drop = any(
                        tok in err_txt
                        for tok in (
                            "WebSocketConnectionClosedException",
                            "Connection was lost",
                            "TimeoutError",
                            "NameError: name '_SIRA_MGR'",
                            "No such kernel",
                            "Kernel died",
                        )
                    )
                    if ws_drop:
                        self._stop_worker()
                        self._installed = False
                    last_err = f"colab persistent exec failed: {err_txt[-1500:]}"
                    if retry_on_ws_close and ws_drop and attempt + 1 < max_attempts:
                        time.sleep(1.5)
                        continue
                    if is_fatal_colab_infra_error(last_err):
                        raise ColabInfraDisconnectError(last_err)
                    raise RuntimeError(last_err)
                except TimeoutError as exc:
                    self._stop_worker()
                    last_err = str(exc)
                    if retry_on_ws_close and attempt + 1 < max_attempts:
                        time.sleep(1.5)
                        continue
                    raise TimeoutError(last_err) from exc
                except Exception as exc:
                    last_err = str(exc)
                    ws_drop = any(
                        tok in last_err
                        for tok in (
                            "WebSocketConnectionClosedException",
                            "Connection was lost",
                            "EOF",
                            "BrokenPipe",
                            "NameError: name '_SIRA_MGR'",
                            "No such kernel",
                            "Kernel died",
                        )
                    )
                    if ws_drop:
                        self._stop_worker()
                        self._installed = False
                    if retry_on_ws_close and ws_drop and attempt + 1 < max_attempts:
                        time.sleep(1.5)
                        continue
                    if isinstance(exc, ColabInfraDisconnectError) or is_fatal_colab_infra_error(last_err):
                        raise ColabInfraDisconnectError(last_err) from exc
                    raise RuntimeError(last_err) from exc

            # Fallback to subprocess `colab exec` if `colab` Python interpreter cannot be resolved
            cmd = ["colab", f"--auth={self.auth}", "exec", "-s", self.session_name, "--timeout", str(idle_t)]
            hard_timeout = wall_t
            try:
                proc = subprocess.run(cmd, input=code, text=True, capture_output=True, timeout=hard_timeout)
            except subprocess.TimeoutExpired as exc:
                last_err = f"colab exec timed out locally after {hard_timeout:.0f}s"
                if retry_on_ws_close and attempt + 1 < max_attempts:
                    time.sleep(2.0)
                    continue
                raise TimeoutError(last_err) from exc
            if proc.returncode == 0:
                return proc.stdout
            last_err = f"colab exec failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout[-1200:]}\nSTDERR:\n{proc.stderr[-1200:]}"
            ws_drop = any(
                tok in (proc.stderr + proc.stdout)
                for tok in ("WebSocketConnectionClosedException", "Connection was lost")
            )
            if retry_on_ws_close and ws_drop and attempt + 1 < max_attempts:
                time.sleep(2.0)
                continue
            raise RuntimeError(last_err)
        raise RuntimeError(last_err)

    def ensure_installed(self) -> None:
        if self._installed:
            return
        out = self._exec(COLAB_KERNEL_BRIDGE_CODE, timeout_s=60.0, wall_timeout_s=120.0, retry_on_ws_close=True)
        if BRIDGE_INSTALLED_TOKEN not in out:
            raise RuntimeError(f"Failed to install Colab bridge {BRIDGE_VERSION}:\n{out[-1500:]}")
        self._installed = True

    def call_json(
        self,
        python_expr: str,
        payload: Mapping[str, Any],
        *,
        timeout_s: float = 0.0,
        wall_timeout_s: float = 0.0,
        retry_on_ws_close: bool = False,
    ) -> dict[str, Any]:
        self.ensure_installed()
        enc = json.dumps(_encode_local(payload))
        code = (
            "import json\n"
            f"_req = json.loads({enc!r})\n"
            f"_resp = {python_expr}\n"
            f"print({RESULT_MARKER!r} + json.dumps(_encode_value(_resp)))\n"
        )
        try:
            out = self._exec(
                code,
                timeout_s=timeout_s,
                wall_timeout_s=wall_timeout_s,
                retry_on_ws_close=retry_on_ws_close,
            )
        except Exception as exc:
            # If the Colab kernel restarted on an idempotent call (`retry_on_ws_close=True`),
            # reinstall `_SIRA_MGR` cleanly and retry once.
            if retry_on_ws_close and "NameError: name '_SIRA_MGR'" in str(exc):
                self.reconnect()
                out = self._exec(
                    code,
                    timeout_s=timeout_s,
                    wall_timeout_s=wall_timeout_s,
                    retry_on_ws_close=retry_on_ws_close,
                )
            else:
                raise
        for line in reversed(out.splitlines()):
            if line.startswith(RESULT_MARKER):
                return _decode_local(json.loads(line[len(RESULT_MARKER) :]))
        raise RuntimeError(f"Missing {RESULT_MARKER} in colab exec output:\n{out[-2000:]}")


class ColabEpisodeRPC:
    """Drop-in RPC client for `RoboDojoEpisodeHandle` backed by a Colab Isaac Sim 5.1 server."""

    def __init__(self, bridge: ColabExecClient, *, sim_dir: Path) -> None:
        self.bridge = bridge
        self.sim_dir = Path(sim_dir)
        self.sim_dir.mkdir(parents=True, exist_ok=True)
        self.gpu_info: str = ""

    def request(self, op: str, **kwargs: Any) -> dict[str, Any]:
        # Only idempotent read-only RPCs may retry on transient WebSocket drops (AGENTS.md)
        read_only = op in ("metadata", "teacher_observation")
        idle_s = 45.0 if read_only else 90.0
        wall_s = 90.0 if read_only else 360.0
        resp = self.bridge.call_json(
            "_SIRA_MGR.rpc(_req['op'], _req['kwargs'])",
            {"op": op, "kwargs": kwargs},
            timeout_s=idle_s,
            wall_timeout_s=wall_s,
            retry_on_ws_close=read_only,
        )
        if "evaluation_outcome" in resp:
            (self.sim_dir / "evaluation_outcome.json").write_text(
                json.dumps(resp["evaluation_outcome"], indent=2) + "\n", encoding="utf-8"
            )
        if "summary" in resp:
            (self.sim_dir / "summary.json").write_text(
                json.dumps(resp["summary"], indent=2) + "\n", encoding="utf-8"
            )
        return dict(resp["result"])

    def close(self) -> None:
        try:
            self.bridge.call_json("(_SIRA_MGR.close_current(), {'closed': True})[1]", {}, timeout_s=60.0)
        except Exception:
            pass


class ColabFastParkEpisodeHandle(RoboDojoEpisodeHandle):
    """`RoboDojoEpisodeHandle` that batches action segments & stationary parking on Colab (1 RTT/segment)."""

    def dispatch_actions(
        self,
        actions: np.ndarray,
        *,
        request_prefix: str,
        chunk_size: int = 15,
        on_chunk: Callable[[np.ndarray, list[dict[str, Any]], int], tuple[bool, str]] | None = None,
    ) -> dict[str, Any]:
        if self.finished or self.terminated or self.truncated:
            raise RuntimeError("Episode has already ended; further actuation is forbidden")
        if not isinstance(self.client, ColabEpisodeRPC):
            return super().dispatch_actions(actions, request_prefix=request_prefix, chunk_size=chunk_size, on_chunk=on_chunk)
        arr = np.asarray(actions, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 14 or len(arr) == 0:
            raise ValueError("Expected non-empty (N, 14) float32 action array")

        # Execute the entire segment in ONE Colab round-trip over local loopback TCP!
        # Detect arm side for in-Colab mid-carry slip abort (adaptive thin-wall threshold)
        slip_side = -1
        slip_min_w = 0.0012
        if on_chunk is not None and any(tag in request_prefix for tag in ("-carry", "-halfturn", "-realign")):
            if "-left-" in request_prefix or request_prefix.startswith("place-left"):
                slip_side = 0
            elif "-right-" in request_prefix or request_prefix.startswith("place-right"):
                slip_side = 1
            if slip_side in (0, 1) and bool(self.obs.get("finger_positions_available", False)) and "finger_positions_m" in self.obs:
                fpos0 = np.asarray(self.obs["finger_positions_m"], dtype=float)
                if fpos0.shape == (2, 2) and np.isfinite(fpos0).all():
                    fw0 = float(np.sum(np.abs(fpos0[slip_side])))
                    slip_min_w = 0.0 if fw0 <= 0.0020 else min(0.0012, 0.35 * fw0)
        resp = self.client.bridge.call_json(
            "_SIRA_MGR.dispatch_batch(_req['episode_id'], _req['start_tick'], _req['max_steps'], "
            "_decode_value(_req['actions']), _req['request_prefix'], _req['chunk_size'], _req['slip_arm_side'], _req['slip_min_width_m'])",
            {
                "episode_id": self.episode_id,
                "start_tick": self.tick,
                "max_steps": int(self.meta["max_episode_steps"]),
                "actions": arr,
                "request_prefix": str(request_prefix),
                "chunk_size": int(max(5, min(15, chunk_size))),
                "slip_arm_side": slip_side,
                "slip_min_width_m": float(slip_min_w),
            },
            timeout_s=90.0,
            wall_timeout_s=360.0,
            retry_on_ws_close=False,
        )
        self.tick = int(resp["step_id"])
        self.last_skill_tick = self.tick
        self.terminated = bool(resp["terminated"])
        self.truncated = bool(resp["truncated"])
        self.obs = dict(resp["obs"])
        self.dispatch_index += int(resp.get("executed_chunks", 1))

        # Replay recorded chunk observations through local on_chunk monitor so ProprioceptiveContactMonitor
        # computes exact ContactActionReceipt telemetry without per-chunk WebSocket overhead!
        halted_early = bool(resp.get("halted_early", False))
        halt_reason = str(resp.get("halt_reason") or "")
        halted_chunk_index = resp.get("halted_chunk_index")
        if on_chunk is not None:
            for cs in resp.get("chunk_summaries") or []:
                c_idx = int(cs["chunk_idx"])
                cmd_last = np.asarray(cs["cmd_last"], dtype=np.float32).reshape(1, 14)
                c_halt, c_reason = on_chunk(cmd_last, [{"obs": cs["obs"]}], c_idx)
                if c_halt and not halted_early:
                    halted_early = True
                    halt_reason = str(c_reason or "chunk_monitor_halted")
                    halted_chunk_index = c_idx
                    break
        return {
            "executed_steps": int(resp["executed_steps"]),
            "step_id": self.tick,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "halted_early": halted_early,
            "halt_reason": halt_reason,
            "executed_chunks": int(resp.get("executed_chunks", 1)),
            "total_chunks": int(resp.get("total_chunks", 1)),
            "halted_chunk_index": halted_chunk_index,
        }

    def finish(self, *, park_at_home: bool = True, reason: str = "policy_completed") -> dict[str, Any]:
        if self.finished:
            return {"episode_id": self.episode_id, "step_id": self.tick, "already_finished": True}
        if not park_at_home or self.terminated or self.truncated or not isinstance(self.client, ColabEpisodeRPC):
            return super().finish(park_at_home=park_at_home, reason=reason)

        self.last_skill_tick = self.tick
        home_cmd = self.home_state.copy()
        home_cmd[[6, 13]] = 1.0
        resp = self.client.bridge.call_json(
            "_SIRA_MGR.park_and_finish(_req['episode_id'], _req['start_tick'], _req['max_steps'], "
            "_decode_value(_req['home_cmd']), _decode_value(_req['home_state']), _req['reason'])",
            {
                "episode_id": self.episode_id,
                "start_tick": self.tick,
                "max_steps": int(self.meta["max_episode_steps"]),
                "home_cmd": home_cmd,
                "home_state": self.home_state,
                "reason": reason,
            },
            timeout_s=90.0,
            wall_timeout_s=300.0,
            retry_on_ws_close=False,
        )
        self.tick = int(resp["tick"])
        self.stationary_ticks += int(resp["stationary_ticks"])
        self.terminated = bool(resp["terminated"])
        self.truncated = bool(resp["truncated"])
        self.finished = True
        if "evaluation_outcome" in resp:
            (self.sim_dir / "evaluation_outcome.json").write_text(
                json.dumps(resp["evaluation_outcome"], indent=2) + "\n", encoding="utf-8"
            )
        if "summary" in resp:
            (self.sim_dir / "summary.json").write_text(
                json.dumps(resp["summary"], indent=2) + "\n", encoding="utf-8"
            )
        final = dict(resp["final"])
        if self.controller_dir is not None:
            from .eef_development import save_new

            save_new(
                self.controller_dir / "result.json",
                {
                    "episode_id": self.episode_id,
                    "native_ticks": self.tick,
                    "wall_seconds": time.monotonic() - self.started_monotonic,
                    "reason": str(resp.get("final_reason") or reason),
                    "last_skill_tick": self.last_skill_tick,
                    "stationary_ticks": self.stationary_ticks,
                    "result": final,
                },
            )
        return final


def make_colab_episode_factory(
    *,
    session_name: str,
    output_root: Path,
    eval_seed: int = 0,
    auth: str = "adc",
    policy_version: str = "sira-robodojo-separate/v1",
) -> Callable[[str, int], RoboDojoEpisodeHandle]:
    """Return an `episode_factory(task_id, seed)` running Isaac Sim 5.1 on a Colab GPU session."""
    bridge = ColabExecClient(session_name, auth=auth)
    out_root = Path(output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    counter = {"n": 0}

    def _spawn(task_id: str, seed: int) -> RoboDojoEpisodeHandle:
        counter["n"] += 1
        ep_root = out_root / f"ep_{counter['n']:03d}_{task_id}_s{seed}_{int(time.time() * 1000) % 1000000}"
        sim_dir = ep_root / "sim"
        ctrl_dir = ep_root / "controller"
        sim_dir.mkdir(parents=True, exist_ok=True)
        try:
            spawn_info = bridge.call_json(
                "_SIRA_MGR.spawn(_req['task_id'], _req['eval_seed'])",
                {"task_id": str(task_id), "eval_seed": int(eval_seed)},
                timeout_s=90.0,
                wall_timeout_s=420.0,
                retry_on_ws_close=True,
            )
        except Exception as exc:
            if not is_fatal_colab_infra_error(str(exc)):
                raise
            # Fresh episode spawn before any actuation is idempotent: reconnect worker & bridge once.
            bridge.reconnect()
            spawn_info = bridge.call_json(
                "_SIRA_MGR.spawn(_req['task_id'], _req['eval_seed'])",
                {"task_id": str(task_id), "eval_seed": int(eval_seed)},
                timeout_s=90.0,
                wall_timeout_s=420.0,
                retry_on_ws_close=True,
            )
        print(
            f"[colab-sim] Ready {task_id} s={seed} on {spawn_info.get('gpu')} "
            f"(boot={spawn_info.get('boot_s')}s, port={spawn_info.get('port')})",
            flush=True,
        )
        rpc = ColabEpisodeRPC(bridge, sim_dir=sim_dir)
        rpc.gpu_info = str(spawn_info.get("gpu") or "")
        return ColabFastParkEpisodeHandle(
            rpc,
            sim_dir=sim_dir,
            controller_dir=ctrl_dir,
            task_id=task_id,
            layout_seed=seed,
            policy_version=policy_version,
            cleanup_fn=rpc.close,
        )

    return _spawn
