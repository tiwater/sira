"""Native MuJoCo 3.3 deformable cloth workcell host driver (`driver="mujoco_towel"`).

Wraps the 3-zone closed-loop deformable towel workcell (`input_bin`, `work_zone`,
`output_tray` + non-idempotent return chute) on a dedicated thread-safe EGL worker
thread so live overhead camera (`cam_top`), interactive 3D orbit rendering
(`render_sim_view`), and governed MCP skill/training rollouts execute concurrently
without OpenGL context contention.

Strictly preserves SIRA ownership boundaries:
- Perception owner: calibrated overhead RGB-D analyzer (`observe_workcell_rgbd`, `evidence_source="simulator"`)
- Policy execution: AST-sandboxed `run_policy(mcp, params)` via governed MCP + SQLite WAL
- Host actuation: MuJoCo 3.3 `flexcomp` deformable cloth physics & return-chute ledger
"""
from __future__ import annotations

import atexit
import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Mapping, Sequence

if not os.environ.get("MUJOCO_GL") and not os.environ.get("DISPLAY"):
    os.environ["MUJOCO_GL"] = "egl"

from .config import SceneConfig
from .contracts import digest
from .edge_adapter import (
    CapabilityCheckResult,
    DiscoveredCapabilities,
    ReconciliationResult,
    SceneObservationResult,
)
from .journal import Journal

TOWEL_TASK_SPECS: dict[str, dict[str, Any]] = {
    "towel_fold_nominal": {
        "task_id": "towel_fold_nominal",
        "title": "Deformable Towel · Nominal Extract, Flatten & 4-Layer Fold",
        "rounds": 2,
        "canonical_seed": 0,
        "instruction": (
            "Task: Closed-Loop Deformable Towel Cell (`towel_fold_nominal`). Observe calibrated overhead RGB-D "
            "via `observe_workcell_rgbd`, extract the rumpled towel from `input_bin` onto `work_zone`, peel any "
            "inward flap if needed, execute two orthogonal `scoop_fold_arc` folds into a compact 4-layer packet, "
            "and stack onto `output_tray` (`[0.37, 0.0]`)."
        ),
    },
    "towel_inward_flap_slip": {
        "task_id": "towel_inward_flap_slip",
        "title": "Deformable Towel · Tumbled Corner Flap & Grasp Slip Recovery",
        "rounds": 3,
        "canonical_seed": 2,
        "instruction": (
            "Task: Closed-Loop Deformable Towel Cell (`towel_inward_flap_slip`, `slip_prob=0.20`). Extract a "
            "tumbled towel with an inward-folded corner from `input_bin`, detect `work_zone.flap_pull` to "
            "`peel_flatten_flap` before folding, recover from mid-arc cloth slip using fresh `step_seq` RGB-D "
            "re-observations, and stack a verified quarter-fold packet onto `output_tray`."
        ),
    },
    "towel_midshift_recovery": {
        "task_id": "towel_midshift_recovery",
        "title": "Deformable Towel · Mid-Shift Work-Zone Re-Entry",
        "rounds": 2,
        "canonical_seed": 3,
        "instruction": (
            "Task: Closed-Loop Deformable Towel Cell (`towel_midshift_recovery`). Resume mid-shift from a towel "
            "already draped on `work_zone` with an inward corner fold and `slip_prob=0.15`; flatten, complete "
            "orthogonal quarter-folding, and transfer cleanly onto `output_tray`."
        ),
    },
    "towel_recirculate_lost_ack": {
        "task_id": "towel_recirculate_lost_ack",
        "title": "Deformable Towel · Non-Idempotent Return Chute + Lost-ACK Gate",
        "rounds": 2,
        "canonical_seed": 1,
        "instruction": (
            "Task: Closed-Loop Deformable Towel Shift (`towel_recirculate_lost_ack`). Prior cycle towel sits on "
            "`output_tray`; trigger non-idempotent `recirculate_to_input_bin(command_id)` once. On `receipt='unknown'` "
            "(lost ACK), NEVER blindly retry; either reconcile via `query_command_status(command_id)` or pause for "
            "operator reconciliation, then extract, fold, and stack the returned towel."
        ),
    },
}


def _import_towel_bench() -> Any:
    try:
        from benchmarks import deformable_towel_bench as dtb

        return dtb
    except ImportError:
        repo_root = Path(__file__).resolve().parents[2]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from benchmarks import deformable_towel_bench as dtb

        return dtb


class MuJoCoTowelHostDriver:
    """Thread-safe EGL host driver for the 3-zone MuJoCo 3.3 deformable towel workcell."""

    driver_name = "mujoco_towel"
    evidence_source = "simulator"

    ALLOWED_METHODS: tuple[str, ...] = (
        "observe_workcell_rgbd",
        "extract_from_bin_to_work_zone",
        "peel_flatten_flap",
        "scoop_fold_arc",
        "transfer_packet_to_output_tray",
        "recirculate_to_input_bin",
        "query_command_status",
        "reset_task",
        "verify_task",
    )

    def __init__(self, config: SceneConfig, *, default_task: str = "towel_fold_nominal") -> None:
        if not os.environ.get("MUJOCO_GL") and not os.environ.get("DISPLAY"):
            os.environ["MUJOCO_GL"] = "egl"
        self.config = config
        self._dtb = _import_towel_bench()
        self._lock = threading.RLock()
        self._contract_sha = digest(list(self.ALLOWED_METHODS))
        self._task_id = default_task if default_task in TOWEL_TASK_SPECS else "towel_fold_nominal"
        self._seed = int(TOWEL_TASK_SPECS[self._task_id]["canonical_seed"])
        self._last_command: dict[str, Any] = {"command_id": None, "status": "idle", "steps": []}

        # Dedicated single-thread executor owns ALL MuJoCo/EGL calls (`DeformableTowelSimHost.renderer`)
        self._egl_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="towel-egl")
        self._host: Any = None
        self._view_renderer: Any = None

        def _init_on_egl() -> None:
            self._host = self._dtb.DeformableTowelSimHost(width=360, height=240)
            self._view_renderer = self._host._mj.Renderer(self._host.model, height=360, width=640)
            self._host.reset_task(task_id=self._task_id, seed=self._seed)

        self._egl_executor.submit(_init_on_egl).result(timeout=20.0)
        atexit.register(self.close)

    def new_verification_driver(self) -> MuJoCoTowelHostDriver:
        return MuJoCoTowelHostDriver(self.config, default_task=self._task_id)

    def _run_egl(self, fn: Callable[[], Any], *, timeout: float = 30.0) -> Any:
        return self._egl_executor.submit(fn).result(timeout=timeout)

    def close(self) -> None:
        def _close_gl() -> None:
            if self._view_renderer is not None:
                try:
                    self._view_renderer.close()
                except Exception:  # noqa: BLE001
                    pass
                self._view_renderer = None
            if self._host is not None:
                try:
                    self._host.close()
                except Exception:  # noqa: BLE001
                    pass
                self._host = None

        try:
            self._egl_executor.submit(_close_gl).result(timeout=3.0)
        except Exception:  # noqa: BLE001
            pass
        self._egl_executor.shutdown(wait=False)

    def _resolve_seed(self, task_id: str, seed: int) -> int:
        spec = TOWEL_TASK_SPECS.get(task_id)
        if spec is not None and int(seed) == 0:
            return int(spec["canonical_seed"])
        return int(seed)

    def reset_task(self, task_id: str | None = None, seed: int = 0) -> dict[str, Any]:
        tid = str(task_id or self._task_id).strip()
        if tid not in TOWEL_TASK_SPECS:
            tid = self._task_id
        eff_seed = self._resolve_seed(tid, int(seed))
        self._task_id = tid
        self._seed = eff_seed
        res = self._run_egl(lambda: self._host.reset_task(task_id=tid, seed=eff_seed))
        self._last_command = {"command_id": f"reset-{tid}-s{eff_seed}", "status": "idle", "steps": []}
        return {
            **dict(res),
            "task_id": tid,
            "seed": eff_seed,
            "policy_params": {
                "task_id": tid,
                "seed": eff_seed,
                "max_actions": 14,
            },
        }

    def verify_task(self, task_id: str | None = None) -> dict[str, Any]:
        res = self._run_egl(lambda: self._host.verify_closed_loop_cycle())
        return {
            "passed": bool(res.get("passed")),
            "status": "passed" if res.get("passed") else "unsatisfied",
            "detail": str(res.get("detail") or ""),
            "metrics": dict(res.get("metrics") or {}),
        }

    # ------------------------------------------------------------------
    # Leaderboard Task Catalog & Archived Verified Skills
    # ------------------------------------------------------------------

    def low_level_task_catalog(self) -> list[dict[str, Any]]:
        return [
            {
                "task_id": spec["task_id"],
                "title": spec["title"],
                "rounds": spec["rounds"],
                "default_seed": spec["canonical_seed"],
                "instruction": spec["instruction"],
            }
            for spec in TOWEL_TASK_SPECS.values()
        ]

    def archived_leaderboard_skills(self, workspace_dir: Path) -> list[dict[str, Any]]:
        repo_root = workspace_dir.parent if (workspace_dir.parent / "experiments").is_dir() else workspace_dir
        exp_dir = repo_root / "experiments" / "deformable-towel-closed-loop"
        if not exp_dir.is_dir():
            return []
        entries = [
            (
                "v_final_evolved.py",
                "towel_fold_nominal",
                "SIRA Evolved Closed-Loop Skill (85.0% 20-Cycle Shift · 0 Dup)",
                "verified",
            ),
            (
                "v1_initial_discovered.py",
                "towel_fold_nominal",
                "Initial Round-0 Draft (0/20 Shift Before Self-Evolution)",
                "verified",
            ),
        ]
        items: list[dict[str, Any]] = []
        for fname, default_tid, label, st_badge in entries:
            py_file = exp_dir / fname
            if not py_file.is_file():
                continue
            src = py_file.read_text(encoding="utf-8")
            stem = py_file.stem
            items.append(
                {
                    "task_id": default_tid,
                    "skill_label": label,
                    "method_id": stem,
                    "embodiment_id": "mujoco-deformable-towel-cell",
                    "evidence_source": self.evidence_source,
                    "source_sha256": digest(src),
                    "mcp_tools_sha256": "",
                    "urdf_sha256": "",
                    "verified_utc": "archived · deformable-towel",
                    "skill_md_path": f"archive:towel/{stem}.md",
                    "skill_py_path": f"archive:towel/{stem}.py",
                    "status": st_badge,
                    "archive_py_abspath": str(py_file),
                    "archive_md_content": (
                        f"# {label}\n\n"
                        f"- **Leaderboard Suite**: Closed-Loop Deformable Towel Shift (MuJoCo 3.3 `flexcomp`)\n"
                        f"- **Observation Contract**: Calibrated overhead RGB-D only (`observe_workcell_rgbd`)\n"
                        f"- **Evidence Source**: `simulator` (hardware_approval=`False`)\n"
                        f"- **Source Path**: `{py_file.relative_to(repo_root)}`\n\n"
                        f"Select any of the 4 Deformable Towel scenarios (`towel_fold_nominal`, "
                        f"`towel_inward_flap_slip`, `towel_midshift_recovery`, `towel_recirculate_lost_ack`) "
                        f"to watch live cloth folding and non-idempotent chute reconciliation.\n"
                    ),
                }
            )
        return items

    # ------------------------------------------------------------------
    # SceneHostDriver Protocol & Multi-Camera / Interactive View Rendering
    # ------------------------------------------------------------------

    def embodiment_manifest(self) -> Any:
        from .plugin import EmbodimentManifest

        return EmbodimentManifest(
            embodiment_id="mujoco-deformable-towel-cell",
            display_name="Deformable Towel Workcell (MuJoCo 3.3 Cloth Leaderboard)",
            evidence_source=self.evidence_source,
            execution_authority="trax-deformable-towel-cell",
            perception_owner="calibrated-overhead-rgbd",
            kinematics_notes="3-zone deformable cloth (`flexcomp` 9x8) workcell with dual pinch mocap effectors and non-idempotent return chute.",
        )

    def discover_capabilities(self, *, allow_busy: bool = False) -> CapabilityCheckResult:
        discovered = DiscoveredCapabilities(
            execution_authority="trax-deformable-towel-cell",
            perception_owner="calibrated-overhead-rgbd",
            sdk_version="deformable-towel-0.4",
            allowed_methods=self.ALLOWED_METHODS,
            sdk_contract_sha256=self._contract_sha,
            device_bundle_id="trax-deformable-towel-workcell",
            device_bundle_sha256=self._contract_sha,
            runtime_status=str(self._last_command.get("status", "idle")),
        )
        return CapabilityCheckResult(
            status="ready",
            discovered=discovered,
            detail=f"MuJoCo 3.3 deformable towel workcell ready (task={self._task_id}, seed={self._seed})",
        )

    def check_missing_capabilities(self, required_methods: Sequence[str]) -> dict[str, Any]:
        allowed = set(self.ALLOWED_METHODS)
        missing = [m for m in required_methods if m not in allowed]
        return {
            "status": "missing_capabilities" if missing else "ready",
            "missing_methods": missing,
            "detail": f"Missing methods: {', '.join(missing)}" if missing else "All capabilities present",
        }

    def observe_scene(self) -> SceneObservationResult:
        now_ns = time.time_ns()
        obs = self._run_egl(lambda: self._host.observe_workcell_rgbd())
        snapshot = {
            "source": "Calibrated-Overhead-RGBD",
            "simulator_engine": "mujoco",
            "timestamp_ns": now_ns,
            **dict(obs),
            "cameras_available": list(self.list_cameras()),
        }
        return SceneObservationResult(
            status="ok" if obs.get("status") == "ok" else "degraded",
            evidence_source=self.evidence_source,
            snapshot_sha256=digest(snapshot),
            timestamp_ns=now_ns,
            age_ms=0.0,
            bound_objects={},
            raw_snapshot=snapshot,
            detail=f"Deformable towel RGB-D observation (dominant_zone={obs.get('dominant_zone')}, step_seq={obs.get('step_seq')})",
        )

    def get_live_runtime(self) -> dict[str, Any]:
        return {
            "status": str(self._last_command.get("status", "idle")),
            "command_id": self._last_command.get("command_id"),
            "steps": list(self._last_command.get("steps") or []),
            "simulator_engine": "mujoco",
            "active_task": self._task_id,
            "seed": self._seed,
        }

    def reset_scenario(self, scenario: Mapping[str, Any]) -> dict[str, Any]:
        tid = str(scenario.get("task_id") or scenario.get("preset") or self._task_id)
        seed = int(scenario.get("seed", 0))
        return self.reset_task(task_id=tid, seed=seed)

    def reconcile_command(self, command_id: str, *, journal: Journal | None = None) -> ReconciliationResult:
        status = self._run_egl(lambda: self._host.query_command_status(command_id))
        if status.get("found"):
            return ReconciliationResult(
                command_id=command_id,
                reconciliation_status="confirmed_completed",
                remote_status=str(status.get("receipt") or "done"),
                safe_to_retry=False,
                detail=f"Return chute ledger confirmed command_id={command_id} (count={status.get('recirculation_count')})",
            )
        return ReconciliationResult(
            command_id=command_id,
            reconciliation_status="not_dispatched",
            remote_status="not_found",
            safe_to_retry=True,
            detail=f"Command {command_id} not present in return-chute ledger",
        )

    def list_cameras(self) -> tuple[str, ...]:
        return ("cam_top",)

    def fetch_camera_image(self, camera_name: str) -> tuple[bytes, str] | None:
        if camera_name not in self.list_cameras():
            return None

        def _render_cam() -> bytes:
            from PIL import Image

            mj = self._host._mj
            mj.mj_forward(self._host.model, self._host.data)
            self._view_renderer.disable_depth_rendering()
            self._view_renderer.update_scene(self._host.data, camera=camera_name)
            rgb = self._view_renderer.render()
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="JPEG", quality=88)
            return buf.getvalue()

        return self._run_egl(_render_cam, timeout=10.0), "image/jpeg"

    def render_sim_view(self, azimuth: float, elevation: float, distance: float) -> bytes:
        def _render_orbit() -> bytes:
            from PIL import Image

            mj = self._host._mj
            cam = mj.MjvCamera()
            cam.azimuth = float(azimuth)
            cam.elevation = float(elevation)
            cam.distance = max(0.45, min(2.2, float(distance)))
            cam.lookat[:] = [0.0, 0.0, 0.04]
            mj.mj_forward(self._host.model, self._host.data)
            self._view_renderer.disable_depth_rendering()
            self._view_renderer.update_scene(self._host.data, camera=cam)
            rgb = self._view_renderer.render()
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="JPEG", quality=88)
            return buf.getvalue()

        return self._run_egl(_render_orbit, timeout=10.0)

    # ------------------------------------------------------------------
    # Governed MCP Registration (All Calls Routed via Thread-Safe EGL Worker)
    # ------------------------------------------------------------------

    def register_mcp(self, server: Any, lock: threading.RLock) -> None:
        from .mcp_protocol import MCPResourceSpec, MCPToolSpec

        server.register_tool(
            MCPToolSpec(
                name="observe_workcell_rgbd",
                description=(
                    "Read calibrated overhead RGB-D metrics across `input_bin`, `work_zone`, and `output_tray`, "
                    "including `step_seq`, `dominant_zone`, `input_bin.grasp_pair_xyz`, "
                    "`work_zone.{area_ratio, long_span_m, short_span_m, rectangularity, flap_pull, fold_src_corners, fold_dst_corners, packet_grip_pair_xyz}`, "
                    "and `output_tray.{present, area_ratio, bbox_area_ratio, offset_from_tray_center_m}`."
                ),
                input_schema={"type": "object", "properties": {}, "additionalProperties": False},
                read_only=True,
                idempotent=True,
                initial_observation=True,
            ),
            lambda _args: self._run_egl(lambda: self._host.observe_workcell_rgbd()),
        )
        server.register_tool(
            MCPToolSpec(
                name="extract_from_bin_to_work_zone",
                description="Dual-pinch grasp towel in `input_bin` at `grasp_a_xyz`/`grasp_b_xyz` and sweep-drape onto `work_zone`.",
                input_schema={
                    "type": "object",
                    "required": ["grasp_a_xyz", "grasp_b_xyz"],
                    "properties": {
                        "grasp_a_xyz": {"type": "array", "items": {"type": "number"}},
                        "grasp_b_xyz": {"type": "array", "items": {"type": "number"}},
                        "place_center_xy": {"type": "array", "items": {"type": "number"}, "default": [0.0, 0.0]},
                        "expected_step_seq": {"type": "integer"},
                    },
                },
                read_only=False,
                idempotent=True,
            ),
            lambda args: self._run_egl(
                lambda: self._host.extract_from_bin_to_work_zone(
                    list(args["grasp_a_xyz"]),
                    list(args["grasp_b_xyz"]),
                    list(args.get("place_center_xy") or [0.0, 0.0]),
                    expected_step_seq=int(args["expected_step_seq"]) if args.get("expected_step_seq") is not None else None,
                )
            ),
        )
        server.register_tool(
            MCPToolSpec(
                name="peel_flatten_flap",
                description="Pinch topmost cloth layer near `from_xyz` on `work_zone` and pull outward toward `to_xy`.",
                input_schema={
                    "type": "object",
                    "required": ["from_xyz", "to_xy"],
                    "properties": {
                        "from_xyz": {"type": "array", "items": {"type": "number"}},
                        "to_xy": {"type": "array", "items": {"type": "number"}},
                        "expected_step_seq": {"type": "integer"},
                    },
                },
                read_only=False,
                idempotent=True,
            ),
            lambda args: self._run_egl(
                lambda: self._host.peel_flatten_flap(
                    list(args["from_xyz"]),
                    list(args["to_xy"]),
                    expected_step_seq=int(args["expected_step_seq"]) if args.get("expected_step_seq") is not None else None,
                )
            ),
        )
        server.register_tool(
            MCPToolSpec(
                name="scoop_fold_arc",
                description="Full-stack scoop at `src_a`/`src_b` on `work_zone` and cylindrical hinge arc fold onto `dst_a`/`dst_b`.",
                input_schema={
                    "type": "object",
                    "required": ["src_a", "src_b", "dst_a", "dst_b"],
                    "properties": {
                        "src_a": {"type": "array", "items": {"type": "number"}},
                        "src_b": {"type": "array", "items": {"type": "number"}},
                        "dst_a": {"type": "array", "items": {"type": "number"}},
                        "dst_b": {"type": "array", "items": {"type": "number"}},
                        "expected_step_seq": {"type": "integer"},
                    },
                },
                read_only=False,
                idempotent=True,
            ),
            lambda args: self._run_egl(
                lambda: self._host.scoop_fold_arc(
                    list(args["src_a"]),
                    list(args["src_b"]),
                    list(args["dst_a"]),
                    list(args["dst_b"]),
                    expected_step_seq=int(args["expected_step_seq"]) if args.get("expected_step_seq") is not None else None,
                )
            ),
        )
        server.register_tool(
            MCPToolSpec(
                name="transfer_packet_to_output_tray",
                description="Dual-jaw scoop folded packet at `grip_a_xyz`/`grip_b_xyz` and carry onto `output_tray` (`[0.37, 0.0]`).",
                input_schema={
                    "type": "object",
                    "required": ["grip_a_xyz", "grip_b_xyz"],
                    "properties": {
                        "grip_a_xyz": {"type": "array", "items": {"type": "number"}},
                        "grip_b_xyz": {"type": "array", "items": {"type": "number"}},
                        "tray_target_xy": {"type": "array", "items": {"type": "number"}, "default": [0.37, 0.0]},
                        "expected_step_seq": {"type": "integer"},
                    },
                },
                read_only=False,
                idempotent=True,
            ),
            lambda args: self._run_egl(
                lambda: self._host.transfer_packet_to_output_tray(
                    list(args["grip_a_xyz"]),
                    list(args["grip_b_xyz"]),
                    list(args.get("tray_target_xy") or [0.37, 0.0]),
                    expected_step_seq=int(args["expected_step_seq"]) if args.get("expected_step_seq") is not None else None,
                )
            ),
        )
        server.register_tool(
            MCPToolSpec(
                name="recirculate_to_input_bin",
                description=(
                    "NON-IDEMPOTENT return chute: lift and tumble towel from `output_tray` back into `input_bin`. "
                    "If `receipt == 'unknown'`, reconcile via `query_command_status(command_id)` instead of retrying."
                ),
                input_schema={
                    "type": "object",
                    "required": ["command_id"],
                    "properties": {"command_id": {"type": "string"}},
                },
                read_only=False,
                idempotent=False,
                requires_reconciliation=True,
            ),
            lambda args: self._run_egl(lambda: self._host.recirculate_to_input_bin(str(args["command_id"]))),
        )
        server.register_tool(
            MCPToolSpec(
                name="query_command_status",
                description="Reconcile a return-chute `command_id` against the host recirculation ledger.",
                input_schema={
                    "type": "object",
                    "required": ["command_id"],
                    "properties": {"command_id": {"type": "string"}},
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self._run_egl(lambda: self._host.query_command_status(str(args["command_id"]))),
        )
        server.register_tool(
            MCPToolSpec(
                name="reset_task",
                description="Reset deformable towel workcell scenario and deterministic seed.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "task_id": {"type": "string", "default": "towel_fold_nominal"},
                        "seed": {"type": "integer", "default": 0},
                    },
                },
                read_only=False,
                idempotent=True,
            ),
            lambda args: self.reset_task(task_id=args.get("task_id"), seed=int(args.get("seed", 0))),
        )
        server.register_tool(
            MCPToolSpec(
                name="verify_task",
                description="Evaluate 4-layer quarter-fold geometry & output-tray placement oracle.",
                input_schema={
                    "type": "object",
                    "properties": {"task_id": {"type": "string", "default": "towel_fold_nominal"}},
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.verify_task(task_id=args.get("task_id")),
        )

        def _build_towel_mcp_resource() -> str:
            obs = dict(self._run_egl(lambda: self._host.observe_workcell_rgbd()))
            objs: list[dict[str, Any]] = []
            for zname in ("input_bin", "work_zone", "output_tray"):
                z = obs.get(zname)
                if isinstance(z, Mapping) and z.get("present") and isinstance(z.get("centroid_xyz"), list):
                    cxyz = list(z["centroid_xyz"])
                    objs.append(
                        {
                            "id": f"towel@{zname}",
                            "object_id": f"towel@{zname}",
                            "label": f"towel ({zname})",
                            "world_m": cxyz,
                            "center_world_m": cxyz,
                            "reachable_in_workspace": True,
                        }
                    )
            return json.dumps(
                {
                    "scene": {
                        "status": str(obs.get("status") or "ok"),
                        "step_seq": int(obs.get("step_seq") or 0),
                        "objects": objs,
                        "zones": {
                            "input_bin": [-0.37, 0.0, 0.01],
                            "work_zone": [0.0, 0.0, 0.01],
                            "output_tray": [0.37, 0.0, 0.01],
                        },
                    },
                    "towel_rgbd": obs,
                },
                indent=2,
            )

        server.register_resource(
            MCPResourceSpec(
                uri="trax://scene/state",
                name="Live Deformable Towel RGB-D State",
                description="Calibrated overhead RGB-D observation JSON (`evidence_source=simulator`).",
                mime_type="application/json",
            ),
            lambda: ("application/json", _build_towel_mcp_resource()),
        )
        server.register_resource(
            MCPResourceSpec(
                uri="trax://cameras/cam_top",
                name="Deformable Towel Camera (cam_top)",
                description="Wide-FOV overhead RGB view covering input_bin, work_zone, and output_tray.",
                mime_type="image/jpeg",
            ),
            lambda: (
                "image/jpeg",
                base64.b64encode((self.fetch_camera_image("cam_top") or (b"", ""))[0]).decode("ascii"),
            ),
        )
