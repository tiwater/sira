"""Closed-Loop Deformable Towel Workcell & Continuous Policy Evolution (`evidence_source="simulator"`).

Models a physically closed-loop 24h-style continuous towel-folding workcell in MuJoCo 3.3
(`flexcomp` deformable cloth) with **zero hardcoded task policies**, **zero VLA weights**,
and **zero online LLM calls during deployment**:

1. **Physical Material Circulation Closed Loop (Zero Teleportation Across Continuous Cycles):**
   - `input_bin` (`x in [-0.51, -0.23] m`, walled supply basket): holds unfolded/tumbled towels.
   - `work_zone` (`x in [-0.20, +0.22] m`, high-friction folding mat): robot extracts towel from
     `input_bin`, air-drapes it onto `work_zone`, peels inward flaps flat, and executes orthogonal
     half-fold + quarter-fold arcs.
   - `output_tray` (`x in [+0.25, +0.49] m`, raised stack pad): robot scoops the 4-layer folded
     packet and stacks it onto `output_tray`.
   - `recirculate_to_input_bin(command_id)` (non-idempotent return chute with host command ledger
     and `query_command_status` reconciliation): physically lifts and tumbles the towel from
     `output_tray` back into `input_bin` under gravity so multi-cycle endurance runs execute
     continuously on the live `MjData` state without `mj_resetData` teleportation.

2. **Strict Three-Owner Separation (`AGENTS.md`):**
   - **Perception Owner:** Calibrated wide-FOV overhead RGB-D (`cam_top` + `EvidenceSceneRuntime`
     v3.1 `SceneCursor` + `trax://cameras/cam_top` PNG resource). Zero `flexvert_xpos` ground-truth
     exposure to perception outputs or policies.
   - **TRAX Discovery & Continuous Repair (`SiraAgentEngine` + `ExecutableKnowledgeBase`):**
     Policies are **explored and compiled from scratch** via MCP (`run_probe` -> `run_policy`),
     evaluated in continuous closed-loop operation, **automatically repaired from real failure
     traces** (`4-Layer Attribution` + `evaluate_pareto_gate`), and promoted via `--no-ff` Git
     merge into `knowledge/` (`SKILL.md` + `skill.py`).
   - **Host Actuation (`DeformableTowelSimHost`):** Enforces `expected_step_seq` freshness guards,
     top-layer peel vs full-stack scoop physics, and non-idempotent command ledgering.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

os.environ.setdefault("MUJOCO_GL", "egl")

from sira.agent_engine import SiraAgentEngine
from sira.attribution import classify_mcp_execution
from sira.benchmark import percentile, wilson_ci_95
from sira.contracts import digest
from sira.mcp_protocol import MCPClient, MCPResourceSpec, MCPServer, MCPToolSpec
from sira.model_profiles import ModelProfile
from sira.sandbox import GovernedMCPProxy, check_mcp_policy_ast, execute_sandboxed_python
from sira.self_audit import evaluate_pareto_gate, summarize_physical_execution_events

DEFORMABLE_TOWEL_BENCH_VERSION = "TRAX-DeformableTowel-ClosedLoop-v2.1"
TOWEL_WIDTH_M = 0.24   # 9 vertices * 0.03 m
TOWEL_HEIGHT_M = 0.21  # 8 vertices * 0.03 m
NOMINAL_TOWEL_AREA_M2 = TOWEL_WIDTH_M * TOWEL_HEIGHT_M  # 0.0504 m^2

INPUT_BIN_CENTER_XY = (-0.37, 0.0)
WORK_ZONE_CENTER_XY = (0.0, 0.0)
OUTPUT_TRAY_CENTER_XY = (0.37, 0.0)
OUTPUT_TRAY_TOP_Z_M = 0.010

WORKCELL_ZONES: dict[str, dict[str, Any]] = {
    "input_bin": {
        "center_xy": [-0.37, 0.0],
        "x_range_m": [-0.51, -0.23],
        "y_range_m": [-0.18, 0.18],
        "wall_top_z_m": 0.044,
    },
    "work_zone": {
        "center_xy": [0.0, 0.0],
        "x_range_m": [-0.20, 0.22],
        "y_range_m": [-0.22, 0.22],
        "surface_z_m": 0.0,
    },
    "output_tray": {
        "center_xy": [0.37, 0.0],
        "x_range_m": [0.255, 0.485],
        "y_range_m": [-0.115, 0.115],
        "surface_z_m": OUTPUT_TRAY_TOP_Z_M,
    },
}

TOWEL_HOST_CAPABILITY_CONTRACT: dict[str, Any] = {
    "contract_id": "sira.deformable_towel_closed_loop_workcell.v2",
    "evidence_source": "simulator",
    "observation_contract": "calibrated_rgbd_only",
    "perception_owner": "EvidenceSceneRuntime-v3.1-cam_top-RGBD",
    "execution_authority": "trax-deformable-towel-closed-loop-cell",
    "privileged_vertex_state_exposed_to_policy": False,
    "material_loop": "input_bin -> work_zone -> output_tray -> recirculate_to_input_bin",
    "tools": {
        "observe_workcell_rgbd": {"read_only": True, "idempotent": True, "initial_observation": True},
        "extract_from_bin_to_work_zone": {"read_only": False, "idempotent": True, "grasp_mode": "dual_pinch_air_drape"},
        "peel_flatten_flap": {"read_only": False, "idempotent": True, "grasp_mode": "top_layer_peel"},
        "scoop_fold_arc": {"read_only": False, "idempotent": True, "grasp_mode": "full_stack_scoop"},
        "transfer_packet_to_output_tray": {"read_only": False, "idempotent": True, "grasp_mode": "dual_jaw_packet_carry"},
        "recirculate_to_input_bin": {"read_only": False, "idempotent": False, "requires_reconciliation": True},
        "query_command_status": {"read_only": True, "idempotent": True},
    },
}

PRODUCTION_TOOL_NAMES: tuple[str, ...] = tuple(TOWEL_HOST_CAPABILITY_CONTRACT["tools"].keys())

NOMINAL_DISCOVERY_TASK_ID = "closed_loop_towel_cycle"
NOMINAL_DISCOVERY_INSTRUCTION = (
    "Complete a towel-folding cycle using ONLY the dynamically discovered production MCP tools "
    "(never call `reset_task` or `verify_task` inside `run_policy`). "
    "Observe the workcell via `observe_workcell_rgbd`, bring the towel onto `work_zone` if it is in `input_bin`, "
    "fold it twice along orthogonal axes (`scoop_fold_arc`) into a compact 4-layer quarter-fold, and place the "
    "folded packet onto `output_tray` (`transfer_packet_to_output_tray`). "
    "Always pass `expected_step_seq=obs['step_seq']` from the latest observation before actuating, and if "
    "`observe_workcell_rgbd` reports `status != 'ok'` (such as `insufficient_observability`), return "
    "`{'status': 'paused_for_operator', 'reason': obs.get('status'), 'required_kind': 'environment_clearance'}` "
    "immediately without actuating."
)

MJCF_DEFORMABLE_TOWEL_CELL = """
<mujoco model="trax_deformable_towel_closed_loop_cell">
  <option timestep="0.0025" gravity="0 0 -9.81" integrator="implicitfast" solver="CG" iterations="30" tolerance="1e-5"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <headlight ambient="0.46 0.46 0.46" diffuse="0.54 0.54 0.54" specular="0.08 0.08 0.08"/>
  </visual>
  <worldbody>
    <light pos="0.0 0.0 1.6" dir="0 0 -1" diffuse="0.82 0.82 0.82"/>
    <camera name="cam_top" pos="0.0 0.0 0.96" xyaxes="1 0 0 0 1 0" fovy="52"/>

    <geom name="table" type="plane" pos="0 0 0" size="0.80 0.60 0.05" rgba="0.15 0.17 0.22 1" friction="1.05 0.02 0.002"/>

    <!-- Input supply bin walls (left: x in [-0.51, -0.23], y in [-0.18, +0.18]) -->
    <geom name="bin_wall_w" type="box" pos="-0.52 0.0 0.032" size="0.012 0.195 0.032" rgba="0.23 0.26 0.32 1" friction="0.35 0.01 0.001"/>
    <geom name="bin_wall_e" type="box" pos="-0.22 0.0 0.032" size="0.012 0.195 0.032" rgba="0.23 0.26 0.32 1" friction="0.35 0.01 0.001"/>
    <geom name="bin_wall_n" type="box" pos="-0.37 0.195 0.032" size="0.162 0.012 0.032" rgba="0.23 0.26 0.32 1" friction="0.35 0.01 0.001"/>
    <geom name="bin_wall_s" type="box" pos="-0.37 -0.195 0.032" size="0.162 0.012 0.032" rgba="0.23 0.26 0.32 1" friction="0.35 0.01 0.001"/>

    <!-- Output folded stack tray (right: center (+0.37, 0.0), top_z = 0.010 m) -->
    <geom name="output_tray" type="box" pos="0.37 0.0 0.005" size="0.115 0.115 0.005" rgba="0.19 0.27 0.31 1" friction="1.05 0.02 0.002"/>

    <!-- Dual pinch mocap effectors (cool cyan/mint colors so zero red-channel overlap with cloth) -->
    <body name="pinch_a" mocap="true" pos="-0.56 0.34 0.30">
      <geom name="pinch_a_vis" type="sphere" size="0.009" contype="0" conaffinity="0" rgba="0.22 0.82 0.56 0.85"/>
    </body>
    <body name="pinch_b" mocap="true" pos="0.56 0.34 0.30">
      <geom name="pinch_b_vis" type="sphere" size="0.009" contype="0" conaffinity="0" rgba="0.20 0.74 0.95 0.85"/>
    </body>

    <flexcomp name="towel" type="grid" count="9 8 1" spacing="0.03 0.03 0.01" pos="0 0 0.006"
              radius="0.0045" mass="0.12" rgba="0.90 0.30 0.26 1">
      <contact selfcollide="auto" internal="false" contype="1" conaffinity="1" friction="1.1 0.03 0.003"/>
      <edge equality="true" damping="0.06"/>
    </flexcomp>
  </worldbody>
</mujoco>
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_paths(obj: Any) -> Any:
    """Strip local machine paths from archived JSON reports per AGENTS.md."""
    if isinstance(obj, str):
        if "/tmp/" in obj or "/home/" in obj:
            return Path(obj).name
        return obj
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_paths(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_paths(v) for v in obj]
    return obj


def _min_area_box_pca(xy: Any, np_mod: Any) -> tuple[tuple[float, float], tuple[float, float], Any]:
    """Pure-NumPy PCA oriented bounding rectangle fallback when OpenCV is absent."""
    center = xy.mean(axis=0)
    centered = xy - center[None, :]
    cov = (centered.T @ centered) / max(1, len(xy))
    eigvals, eigvecs = np_mod.linalg.eigh(cov)
    order = np_mod.argsort(eigvals)[::-1]
    axes = eigvecs[:, order]
    if float(np_mod.linalg.det(axes)) < 0:
        axes[:, 1] = -axes[:, 1]
    proj = centered @ axes
    mins = proj.min(axis=0)
    maxs = proj.max(axis=0)
    spans = maxs - mins
    local_corners = np_mod.array(
        [
            [mins[0], mins[1]],
            [maxs[0], mins[1]],
            [maxs[0], maxs[1]],
            [mins[0], maxs[1]],
        ],
        dtype=np_mod.float64,
    )
    world_corners = local_corners @ axes.T + center[None, :]
    mid_local = 0.5 * (mins + maxs)
    box_center = mid_local @ axes.T + center
    return (float(box_center[0]), float(box_center[1])), (float(spans[0]), float(spans[1])), world_corners


class DeformableTowelSimHost:
    """Three-zone physical closed-loop deformable cloth workcell in MuJoCo 3.3."""

    evidence_source = "simulator"

    def __init__(self, *, width: int = 360, height: int = 240) -> None:
        os.environ.setdefault("MUJOCO_GL", "egl")
        import mujoco
        import numpy as np

        self._mj = mujoco
        self._np = np
        try:
            import cv2  # type: ignore[import-not-found]

            self._cv2: Any = cv2
        except ImportError:
            self._cv2 = None

        try:
            from PIL import Image  # type: ignore[import-not-found]

            self._pil_image: Any = Image
        except ImportError:
            self._pil_image = None

        try:
            from evidencescene.spatial_runtime import EvidenceSceneRuntime, PlaneHint, RGBDFrameInput

            self._es_runtime: Any = EvidenceSceneRuntime("sim_world", voxel_size_m=0.006, planar_cell_size_m=0.015)
            self._PlaneHint: Any = PlaneHint
            self._RGBDFrameInput: Any = RGBDFrameInput
        except ImportError:
            self._es_runtime = None
            self._PlaneHint = None
            self._RGBDFrameInput = None

        self.model = mujoco.MjModel.from_xml_string(MJCF_DEFORMABLE_TOWEL_CELL)
        self.data = mujoco.MjData(self.model)
        self.width = int(width)
        self.height = int(height)
        self.renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)

        self.cam_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_top"))
        self.mocap_a = int(self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pinch_a")])
        self.mocap_b = int(self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pinch_b")])

        self.n_verts = int(self.model.nflexvert)
        self.vert_qpos_adr: list[int] = []
        self.vert_dof_adr: list[int] = []
        self.vert_rest_pos: list[Any] = []
        for v in range(self.n_verts):
            bid = int(self.model.flex_vertbodyid[v])
            jadr = int(self.model.body_jntadr[bid])
            self.vert_qpos_adr.append(int(self.model.jnt_qposadr[jadr]))
            self.vert_dof_adr.append(int(self.model.jnt_dofadr[jadr]))
            self.vert_rest_pos.append(self.model.body_pos[bid].copy())

        self.step_seq = 0
        self._last_obs_ns = 0
        self.camera_occluded = False
        self.slip_prob = 0.0
        self.simulate_lost_ack_once = False
        self.recirculation_count = 0
        self.recirculation_ledger: dict[str, dict[str, Any]] = {}
        self.rng = random.Random(0)
        mujoco.mj_forward(self.model, self.data)
        self.reset_task(seed=0)

    def close(self) -> None:
        self.renderer.close()

    def _park_grippers(self) -> None:
        self.data.mocap_pos[self.mocap_a] = [-0.56, 0.34, 0.30]
        self.data.mocap_pos[self.mocap_b] = [0.56, 0.34, 0.30]

    def _step(self, n_steps: int, pinned: Sequence[tuple[int, Any]] | None = None) -> None:
        mj = self._mj
        for _ in range(int(n_steps)):
            if pinned:
                for v_idx, target_xyz in pinned:
                    qadr = self.vert_qpos_adr[v_idx]
                    dadr = self.vert_dof_adr[v_idx]
                    self.data.qpos[qadr : qadr + 3] = target_xyz - self.vert_rest_pos[v_idx]
                    self.data.qvel[dadr : dadr + 3] = 0.0
            mj.mj_step(self.model, self.data)
            self.step_seq += 1
            if pinned:
                for v_idx, target_xyz in pinned:
                    qadr = self.vert_qpos_adr[v_idx]
                    dadr = self.vert_dof_adr[v_idx]
                    self.data.qpos[qadr : qadr + 3] = target_xyz - self.vert_rest_pos[v_idx]
                    self.data.qvel[dadr : dadr + 3] = 0.0
        mj.mj_forward(self.model, self.data)

    def _oriented_box_2d(self, xy_pts: Any) -> tuple[tuple[float, float], tuple[float, float], Any]:
        np = self._np
        if self._cv2 is not None and len(xy_pts) >= 5:
            (rcx, rcy), (rw, rh), angle_deg = self._cv2.minAreaRect(xy_pts.astype(np.float32))
            box_pts = self._cv2.boxPoints(((rcx, rcy), (rw, rh), angle_deg)).astype(np.float64)
            return (float(rcx), float(rcy)), (float(rw), float(rh)), box_pts
        return _min_area_box_pca(xy_pts.astype(np.float64), np)

    def _place_cloth_grid(
        self,
        *,
        center_xy: tuple[float, float],
        z0: float,
        yaw_rad: float,
        xy_scale: float = 1.0,
    ) -> None:
        np = self._np
        cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)
        xs = np.linspace(-TOWEL_WIDTH_M * 0.5 * xy_scale, TOWEL_WIDTH_M * 0.5 * xy_scale, 9)
        ys = np.linspace(-TOWEL_HEIGHT_M * 0.5 * xy_scale, TOWEL_HEIGHT_M * 0.5 * xy_scale, 8)
        idx = 0
        for ix in range(9):
            for iy in range(8):
                lx, ly = float(xs[ix]), float(ys[iy])
                wx = center_xy[0] + cos_y * lx - sin_y * ly
                wy = center_xy[1] + sin_y * lx + cos_y * ly
                qadr = self.vert_qpos_adr[idx]
                dadr = self.vert_dof_adr[idx]
                self.data.qpos[qadr : qadr + 3] = np.array([wx, wy, z0], dtype=np.float64) - self.vert_rest_pos[idx]
                self.data.qvel[dadr : dadr + 3] = 0.0
                idx += 1
        self._mj.mj_forward(self.model, self.data)

    def reset_task(self, *, task_id: str = NOMINAL_DISCOVERY_TASK_ID, seed: int = 0) -> dict[str, Any]:
        """Harness-only episode initializer across realistic closed-loop workcell states.

        Seeds encode realistic starting states encountered during 24h continuous shifts:
          - `seed % 4 == 0`: Towel lies rumpled inside `input_bin` (`slip_prob = 0.0`).
          - `seed % 4 == 1`: Towel sits on `output_tray` from prior cycle -> requires
            `recirculate_to_input_bin` with `simulate_lost_ack_once = True` (`receipt="unknown"`).
          - `seed % 4 == 2`: Towel lies inside `input_bin` with folded-in corner + `slip_prob = 0.20`.
          - `seed % 4 == 3`: Towel starts on `work_zone` with an inward corner fold + `slip_prob = 0.15`
            (simulating mid-shift recovery / re-entry).
        """
        np = self._np
        mj = self._mj
        rng = random.Random(int(seed))
        self.rng = random.Random(int(seed) + 2026)
        self.camera_occluded = False
        self.recirculation_count = 0
        self.recirculation_ledger.clear()
        mj.mj_resetData(self.model, self.data)
        self._park_grippers()
        self.step_seq += 1
        if self._es_runtime is not None:
            self._es_runtime.reset(reason=f"{task_id}_seed_{seed}")

        mode = int(seed) % 4
        if mode == 0:
            self.slip_prob = 0.0 if int(seed) == 0 else 0.10
            self.simulate_lost_ack_once = False
            yaw = rng.uniform(-0.45, 0.45)
            self._place_cloth_grid(
                center_xy=(-0.37 + rng.uniform(-0.015, 0.015), rng.uniform(-0.03, 0.03)),
                z0=0.035,
                yaw_rad=yaw,
                xy_scale=0.92,
            )
            self._step(70)
            regime = "nominal_input_bin"
        elif mode == 1:
            self.slip_prob = 0.0
            self.simulate_lost_ack_once = False
            # Place a compact quarter-folded packet on output_tray (matching end-of-cycle state from prior towel)
            self._place_cloth_grid(center_xy=(0.0, 0.0), z0=0.006, yaw_rad=rng.uniform(-0.35, 0.35), xy_scale=1.0)
            self._step(35)
            obs_init = self.observe_workcell_rgbd()
            w_init = obs_init["work_zone"]
            if w_init["fold_src_corners"]:
                self.scoop_fold_arc(
                    w_init["fold_src_corners"][0],
                    w_init["fold_src_corners"][1],
                    w_init["fold_dst_corners"][0],
                    w_init["fold_dst_corners"][1],
                )
                obs_init = self.observe_workcell_rgbd()
                w_init = obs_init["work_zone"]
            if w_init["fold_src_corners"]:
                self.scoop_fold_arc(
                    w_init["fold_src_corners"][0],
                    w_init["fold_src_corners"][1],
                    w_init["fold_dst_corners"][0],
                    w_init["fold_dst_corners"][1],
                )
                obs_init = self.observe_workcell_rgbd()
                w_init = obs_init["work_zone"]
            if w_init["packet_grip_pair_xyz"]:
                gp_i = w_init["packet_grip_pair_xyz"]
                self.transfer_packet_to_output_tray(gp_i[0], gp_i[1], [0.37, 0.0])
            self.slip_prob = 0.12
            self.simulate_lost_ack_once = True
            self.recirculation_count = 0
            self.recirculation_ledger.clear()
            regime = "recirculate_lost_ack_and_tumble"
        elif mode == 2:
            self.slip_prob = 0.20
            self.simulate_lost_ack_once = False
            self._place_cloth_grid(
                center_xy=(-0.37 + rng.uniform(-0.02, 0.02), rng.uniform(-0.04, 0.04)),
                z0=0.060,
                yaw_rad=rng.uniform(-math.pi, math.pi),
                xy_scale=0.86,
            )
            self._step(70)
            c_v = rng.choice([0, 7, 64, 71])
            c_pos = self.data.flexvert_xpos[c_v].copy()
            center = self.data.flexvert_xpos.mean(axis=0)
            dest = c_pos + 0.60 * (center - c_pos)
            self._physical_peel_move(c_pos, np.array([dest[0], dest[1], 0.022]), lift_h=0.07, allow_slip=False)
            self._step(55)
            regime = "tumbled_bin_flap_and_slip"
        else:
            self.slip_prob = 0.15
            self.simulate_lost_ack_once = False
            self._place_cloth_grid(
                center_xy=(rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03)),
                z0=0.008,
                yaw_rad=rng.uniform(-math.pi, math.pi),
                xy_scale=1.0,
            )
            self._step(45)
            c_v = rng.choice([0, 7, 64, 71])
            c_pos = self.data.flexvert_xpos[c_v].copy()
            center = self.data.flexvert_xpos.mean(axis=0)
            dest = c_pos + 0.56 * (center - c_pos)
            self._physical_peel_move(c_pos, np.array([dest[0], dest[1], 0.020]), lift_h=0.07, allow_slip=False)
            self._step(55)
            regime = "work_zone_inward_flap_and_slip"

        return {
            "status": "reset",
            "task_id": str(task_id),
            "seed": int(seed),
            "regime": regime,
            "step_seq": int(self.step_seq),
        }

    def render_camera_png(self) -> tuple[str, bytes]:
        """Render live `cam_top` RGB view as PNG bytes for `trax://cameras/cam_top`."""
        self._park_grippers()
        self._mj.mj_forward(self.model, self.data)
        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(self.data, camera="cam_top")
        rgb = self.renderer.render().copy()
        if self._pil_image is not None:
            buf = io.BytesIO()
            self._pil_image.fromarray(rgb).save(buf, format="PNG")
            return ("image/png", buf.getvalue())
        return ("application/octet-stream", rgb.tobytes())

    # ------------------------------------------------------------------
    # PERCEPTION OWNER: Calibrated Overhead RGB-D -> Three-Zone Geometry
    # Zero access to `self.data.flexvert_xpos`!
    # ------------------------------------------------------------------
    def _analyze_work_zone_rgbd(self, pts_work: Any, pixel_pitch_m: float) -> dict[str, Any]:
        np = self._np
        if len(pts_work) < 18:
            return {
                "present": False,
                "area_ratio": 0.0,
                "rectangularity": 0.0,
                "max_corner_gap_m": 0.0,
                "z_max_m": 0.0,
                "centroid_xyz": None,
                "fold_src_corners": [],
                "fold_dst_corners": [],
                "flap_pull": None,
                "packet_grip_pair_xyz": [],
            }

        observed_area_m2 = float(len(pts_work)) * (pixel_pitch_m ** 2)
        area_ratio = observed_area_m2 / NOMINAL_TOWEL_AREA_M2
        (rcx, rcy), (rw, rh), box_pts = self._oriented_box_2d(pts_work[:, :2])

        snapped_corners: list[list[float]] = []
        corner_dists: list[float] = []
        for bx, by in box_pts:
            d2 = (pts_work[:, 0] - float(bx)) ** 2 + (pts_work[:, 1] - float(by)) ** 2
            k = int(np.argmin(d2))
            corner_dists.append(float(math.sqrt(float(d2[k]))))
            snapped_corners.append(
                [round(float(pts_work[k, 0]), 4), round(float(pts_work[k, 1]), 4), round(float(pts_work[k, 2]), 4)]
            )

        box_area = max(1e-6, float(rw * rh))
        rectangularity = min(1.0, observed_area_m2 / box_area)
        z_vals = pts_work[:, 2]
        z_max = float(np.max(z_vals))
        centroid = pts_work.mean(axis=0)

        elevated_mask = z_vals > 0.0185
        already_flat = (area_ratio >= 0.88) and (rectangularity >= 0.86) and (max(corner_dists) <= 0.028)
        flap_pull: dict[str, Any] | None = None
        if area_ratio > 0.55 and (not already_flat) and (
            int(np.sum(elevated_mask)) >= 10 or rectangularity < 0.84 or max(corner_dists) > 0.028
        ):
            missing_idx = int(np.argmax(corner_dists))
            target_corner_xy = [float(box_pts[missing_idx, 0]), float(box_pts[missing_idx, 1])]
            if int(np.sum(elevated_mask)) >= 6:
                elev_pts = pts_work[elevated_mask]
                d_to_miss = (elev_pts[:, 0] - target_corner_xy[0]) ** 2 + (elev_pts[:, 1] - target_corner_xy[1]) ** 2
                pick_pt = elev_pts[int(np.argmin(d_to_miss))]
            else:
                d_to_miss = (pts_work[:, 0] - target_corner_xy[0]) ** 2 + (pts_work[:, 1] - target_corner_xy[1]) ** 2
                pick_pt = pts_work[int(np.argmin(d_to_miss))]
            center_xy = np.array([float(rcx), float(rcy)])
            out_vec = np.array(target_corner_xy) - center_xy
            pull_xy = center_xy + 1.12 * out_vec
            pull_xy[0] = max(-0.18, min(0.20, float(pull_xy[0])))
            pull_xy[1] = max(-0.20, min(0.20, float(pull_xy[1])))
            flap_pull = {
                "from_xyz": [round(float(pick_pt[0]), 4), round(float(pick_pt[1]), 4), round(float(pick_pt[2]), 4)],
                "to_xy": [round(float(pull_xy[0]), 4), round(float(pull_xy[1]), 4)],
                "missing_corner_gap_m": round(float(corner_dists[missing_idx]), 4),
            }

        e01 = float(np.linalg.norm(box_pts[1] - box_pts[0]))
        e12 = float(np.linalg.norm(box_pts[2] - box_pts[1]))
        if e01 >= e12:
            pair_long_src = [snapped_corners[0], snapped_corners[3]]
            pair_long_dst = [snapped_corners[1], snapped_corners[2]]
            mid_a_xy = 0.5 * (box_pts[0] + box_pts[3])
            mid_b_xy = 0.5 * (box_pts[1] + box_pts[2])
            long_span_m, short_span_m = e01, e12
        else:
            pair_long_src = [snapped_corners[1], snapped_corners[0]]
            pair_long_dst = [snapped_corners[2], snapped_corners[3]]
            mid_a_xy = 0.5 * (box_pts[0] + box_pts[1])
            mid_b_xy = 0.5 * (box_pts[2] + box_pts[3])
            long_span_m, short_span_m = e12, e01

        center_xy_arr = np.array([float(rcx), float(rcy)])
        grip_pair: list[list[float]] = []
        for mid_xy in (mid_a_xy, mid_b_xy):
            inset_xy = center_xy_arr + 0.72 * (mid_xy - center_xy_arr)
            d2 = (pts_work[:, 0] - float(inset_xy[0])) ** 2 + (pts_work[:, 1] - float(inset_xy[1])) ** 2
            k = int(np.argmin(d2))
            grip_pair.append(
                [round(float(pts_work[k, 0]), 4), round(float(pts_work[k, 1]), 4), round(float(pts_work[k, 2]), 4)]
            )

        return {
            "present": bool(area_ratio >= 0.05),
            "area_ratio": round(area_ratio, 3),
            "rectangularity": round(rectangularity, 3),
            "long_span_m": round(long_span_m, 4),
            "short_span_m": round(short_span_m, 4),
            "max_corner_gap_m": round(max(corner_dists), 4),
            "z_max_m": round(z_max, 4),
            "centroid_xyz": [round(float(centroid[0]), 4), round(float(centroid[1]), 4), round(float(centroid[2]), 4)],
            "fold_src_corners": pair_long_src,
            "fold_dst_corners": pair_long_dst,
            "flap_pull": flap_pull,
            "packet_grip_pair_xyz": grip_pair,
        }

    def _analyze_bin_rgbd(self, pts_bin: Any, pixel_pitch_m: float) -> dict[str, Any]:
        np = self._np
        if len(pts_bin) < 15:
            return {"present": False, "area_ratio": 0.0, "centroid_xyz": None, "grasp_pair_xyz": []}

        area_ratio = (float(len(pts_bin)) * (pixel_pitch_m ** 2)) / NOMINAL_TOWEL_AREA_M2
        centroid = pts_bin.mean(axis=0)
        _, _, box_pts = self._oriented_box_2d(pts_bin[:, :2])
        # Select the two oriented-box corners on the +x side (closest to work_zone) and snap to observed RGB-D points
        order = np.argsort(box_pts[:, 0])[::-1]
        lead_corners_xy = [box_pts[int(order[0])], box_pts[int(order[1])]]
        snapped_pair: list[list[float]] = []
        for cx_t, cy_t in lead_corners_xy:
            inset_x = float(centroid[0]) + 0.85 * (float(cx_t) - float(centroid[0]))
            inset_y = float(centroid[1]) + 0.85 * (float(cy_t) - float(centroid[1]))
            d2 = (pts_bin[:, 0] - inset_x) ** 2 + (pts_bin[:, 1] - inset_y) ** 2
            k = int(np.argmin(d2))
            snapped_pair.append(
                [round(float(pts_bin[k, 0]), 4), round(float(pts_bin[k, 1]), 4), round(float(pts_bin[k, 2]), 4)]
            )

        return {
            "present": bool(area_ratio >= 0.05),
            "area_ratio": round(area_ratio, 3),
            "centroid_xyz": [round(float(centroid[0]), 4), round(float(centroid[1]), 4), round(float(centroid[2]), 4)],
            "grasp_pair_xyz": snapped_pair,
        }

    def _analyze_tray_rgbd(self, pts_tray: Any, pixel_pitch_m: float) -> dict[str, Any]:
        np = self._np
        if len(pts_tray) < 15:
            return {
                "present": False,
                "area_ratio": 0.0,
                "bbox_area_ratio": 0.0,
                "long_span_m": 0.0,
                "short_span_m": 0.0,
                "centroid_xyz": None,
                "tray_center_xy": list(OUTPUT_TRAY_CENTER_XY),
                "offset_from_tray_center_m": None,
                "z_max_m": 0.0,
            }
        area_ratio = (float(len(pts_tray)) * (pixel_pitch_m ** 2)) / NOMINAL_TOWEL_AREA_M2
        _, (rw, rh), box_pts = self._oriented_box_2d(pts_tray[:, :2])
        e01 = float(np.linalg.norm(box_pts[1] - box_pts[0]))
        e12 = float(np.linalg.norm(box_pts[2] - box_pts[1]))
        long_span_m, short_span_m = (e01, e12) if e01 >= e12 else (e12, e01)
        bbox_area_ratio = float(rw * rh) / NOMINAL_TOWEL_AREA_M2
        centroid = pts_tray.mean(axis=0)
        offset_m = math.hypot(float(centroid[0]) - OUTPUT_TRAY_CENTER_XY[0], float(centroid[1]) - OUTPUT_TRAY_CENTER_XY[1])
        return {
            "present": bool(area_ratio >= 0.05),
            "area_ratio": round(area_ratio, 3),
            "bbox_area_ratio": round(bbox_area_ratio, 3),
            "long_span_m": round(long_span_m, 4),
            "short_span_m": round(short_span_m, 4),
            "centroid_xyz": [round(float(centroid[0]), 4), round(float(centroid[1]), 4), round(float(centroid[2]), 4)],
            "tray_center_xy": list(OUTPUT_TRAY_CENTER_XY),
            "offset_from_tray_center_m": round(offset_m, 4),
            "z_max_m": round(float(pts_tray[:, 2].max()), 4),
        }

    def observe_workcell_rgbd(self) -> dict[str, Any]:
        """Render overhead RGB-D (`cam_top`) and extract strictly sensor-derived 3-zone cloth metrics."""
        np = self._np
        self._park_grippers()
        self._mj.mj_forward(self.model, self.data)

        if self.camera_occluded:
            return {
                "status": "insufficient_observability",
                "observability_status": "insufficient_observability",
                "evidence_source": self.evidence_source,
                "observation_contract": "calibrated_rgbd_only",
                "step_seq": int(self.step_seq),
                "dominant_zone": "unknown",
                "zones": WORKCELL_ZONES,
                "input_bin": {"present": False, "area_ratio": 0.0, "grasp_pair_xyz": []},
                "work_zone": {"present": False, "area_ratio": 0.0, "fold_src_corners": [], "fold_dst_corners": [], "flap_pull": None, "packet_grip_pair_xyz": []},
                "output_tray": {"present": False, "area_ratio": 0.0, "tray_center_xy": list(OUTPUT_TRAY_CENTER_XY)},
                "detail": "Overhead RGB-D camera (`cam_top`) is occluded; clear line-of-sight before actuating.",
            }

        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(self.data, camera="cam_top")
        rgb = self.renderer.render().copy()
        try:
            self.renderer.enable_depth_rendering()
            self.renderer.update_scene(self.data, camera="cam_top")
            depth_m = self.renderer.render().copy().astype(np.float64)
        finally:
            self.renderer.disable_depth_rendering()

        fovy_deg = float(self.model.cam_fovy[self.cam_id])
        fy = 0.5 * self.height / math.tan(math.radians(fovy_deg) * 0.5)
        fx = fy
        cx = (self.width - 1) * 0.5
        cy = (self.height - 1) * 0.5
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

        R_mj = self.data.cam_xmat[self.cam_id].reshape(3, 3).copy()
        t_w = self.data.cam_xpos[self.cam_id].copy()
        T_world_cam = np.eye(4, dtype=np.float64)
        T_world_cam[:3, :3] = R_mj @ np.diag([1.0, -1.0, -1.0])
        T_world_cam[:3, 3] = t_w

        obs_ns = max(self._last_obs_ns + 1_000_000, round(float(self.data.time) * 1e9))
        self._last_obs_ns = obs_ns
        cursor: dict[str, Any] | None = None
        if self._es_runtime is not None and self._RGBDFrameInput is not None and self._PlaneHint is not None:
            es_snap = self._es_runtime.ingest_rgbd_bundle(
                [
                    self._RGBDFrameInput(
                        camera_id="cam_top",
                        rgb_u8=rgb,
                        depth_m=depth_m,
                        intrinsics_3x3=K,
                        world_from_camera_4x4=T_world_cam,
                        mount="fixed_world",
                        fovy_deg=fovy_deg,
                        aspect=round(self.width / max(1.0, float(self.height)), 4),
                    )
                ],
                clock_id="mujoco-time",
                observation_ns=obs_ns,
                evidence_source=self.evidence_source,
                stride=2,
                plane_hint=self._PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002),
            )
            cursor = es_snap.get("cursor")

        r_ch = rgb[:, :, 0].astype(np.int32)
        g_ch = rgb[:, :, 1].astype(np.int32)
        b_ch = rgb[:, :, 2].astype(np.int32)
        mask = ((r_ch - g_ch) > 40) & ((r_ch - b_ch) > 40) & np.isfinite(depth_m) & (depth_m < float(t_w[2]) + 0.05)

        vs, us = np.nonzero(mask)
        if len(us) < 20:
            return {
                "status": "missing_object",
                "evidence_source": self.evidence_source,
                "observation_contract": "calibrated_rgbd_only",
                "cursor": cursor,
                "step_seq": int(self.step_seq),
                "dominant_zone": "missing",
                "zones": WORKCELL_ZONES,
                "input_bin": {"present": False, "area_ratio": 0.0, "grasp_pair_xyz": []},
                "work_zone": {"present": False, "area_ratio": 0.0, "fold_src_corners": [], "fold_dst_corners": [], "flap_pull": None, "packet_grip_pair_xyz": []},
                "output_tray": {"present": False, "area_ratio": 0.0, "tray_center_xy": list(OUTPUT_TRAY_CENTER_XY)},
            }

        z_cam = depth_m[vs, us]
        x_cam = (us.astype(np.float64) - cx) * z_cam / fx
        y_cam = (vs.astype(np.float64) - cy) * z_cam / fy
        pts_cam = np.column_stack((x_cam, y_cam, z_cam))
        pts_w = pts_cam @ T_world_cam[:3, :3].T + T_world_cam[:3, 3]
        pts_w[:, 2] = float(t_w[2]) - z_cam

        pixel_pitch_m = float(t_w[2]) / fx
        pts_bin = pts_w[pts_w[:, 0] < -0.215]
        pts_work = pts_w[(pts_w[:, 0] >= -0.215) & (pts_w[:, 0] <= 0.24)]
        pts_tray = pts_w[pts_w[:, 0] > 0.24]

        bin_info = self._analyze_bin_rgbd(pts_bin, pixel_pitch_m)
        work_info = self._analyze_work_zone_rgbd(pts_work, pixel_pitch_m)
        tray_info = self._analyze_tray_rgbd(pts_tray, pixel_pitch_m)

        zone_areas = {
            "input_bin": float(bin_info["area_ratio"]),
            "work_zone": float(work_info["area_ratio"]),
            "output_tray": float(tray_info["area_ratio"]),
        }
        dominant_zone = max(zone_areas.items(), key=lambda kv: kv[1])[0]

        return {
            "status": "ok",
            "evidence_source": self.evidence_source,
            "observation_contract": "calibrated_rgbd_only",
            "cursor": cursor,
            "step_seq": int(self.step_seq),
            "dominant_zone": dominant_zone,
            "zones": WORKCELL_ZONES,
            "input_bin": bin_info,
            "work_zone": work_info,
            "output_tray": tray_info,
        }

    # ------------------------------------------------------------------
    # HOST ACTUATION PRIMITIVES
    # ------------------------------------------------------------------
    def _check_step_seq(self, expected_step_seq: int | None) -> dict[str, Any] | None:
        if expected_step_seq is not None and int(expected_step_seq) != int(self.step_seq):
            return {
                "ok": False,
                "status": "stale_observation_step_seq",
                "expected_step_seq": int(expected_step_seq),
                "actual_step_seq": int(self.step_seq),
                "detail": "Workcell state changed since observation; call observe_workcell_rgbd before actuating.",
            }
        return None

    def _find_top_layer_vert(self, target_xyz: Any, *, max_radius_m: float = 0.032) -> int | None:
        np = self._np
        dists_xy = np.hypot(
            self.data.flexvert_xpos[:, 0] - float(target_xyz[0]),
            self.data.flexvert_xpos[:, 1] - float(target_xyz[1]),
        )
        near = np.where(dists_xy <= max_radius_m)[0]
        if len(near) == 0:
            return None
        scores = self.data.flexvert_xpos[near, 2] - 0.25 * dists_xy[near]
        return int(near[int(np.argmax(scores))])

    def _find_stack_scoop_verts(self, target_xyz: Any, *, jaw_pad_radius_m: float = 0.030) -> list[int]:
        np = self._np
        dists_xy = np.hypot(
            self.data.flexvert_xpos[:, 0] - float(target_xyz[0]),
            self.data.flexvert_xpos[:, 1] - float(target_xyz[1]),
        )
        near = np.where(dists_xy <= jaw_pad_radius_m)[0]
        if len(near) == 0:
            return []
        anchor = int(near[int(np.argmin(dists_xy[near]))])
        ax, ay = float(self.data.flexvert_xpos[anchor, 0]), float(self.data.flexvert_xpos[anchor, 1])
        stack = np.where(
            np.hypot(self.data.flexvert_xpos[:, 0] - ax, self.data.flexvert_xpos[:, 1] - ay) <= 0.028
        )[0]
        return [int(v) for v in stack]

    def extract_from_bin_to_work_zone(
        self,
        grasp_a_xyz: Sequence[float],
        grasp_b_xyz: Sequence[float],
        place_center_xy: Sequence[float] = (0.0, 0.0),
        *,
        expected_step_seq: int | None = None,
    ) -> dict[str, Any]:
        """Dual wide-pad leading-edge grasp in `input_bin`, wall-clearing lift, and drag-drape onto `work_zone`."""
        stale = self._check_step_seq(expected_step_seq)
        if stale is not None:
            return stale
        np = self._np
        ga = np.asarray(list(grasp_a_xyz)[:3], dtype=np.float64)
        gb = np.asarray(list(grasp_b_xyz)[:3], dtype=np.float64)
        pad_a = self._find_stack_scoop_verts(ga, jaw_pad_radius_m=0.038)
        pad_b = self._find_stack_scoop_verts(gb, jaw_pad_radius_m=0.038)
        if not pad_a and not pad_b:
            return {"ok": False, "status": "missed_bin_grasp", "step_seq": int(self.step_seq)}
        if not pad_a:
            pad_a = pad_b
        if not pad_b:
            pad_b = pad_a

        px = max(-0.03, min(0.03, float(place_center_xy[0])))
        py = max(-0.04, min(0.04, float(place_center_xy[1])))

        pa0 = self.data.flexvert_xpos[pad_a[0]].copy()
        pb0 = self.data.flexvert_xpos[pad_b[0]].copy()
        off_a = [self.data.flexvert_xpos[v].copy() - pa0 for v in pad_a]
        off_b = [self.data.flexvert_xpos[v].copy() - pb0 for v in pad_b]
        sign_y = 1.0 if pb0[1] >= pa0[1] else -1.0
        span = min(0.22, max(0.14, float(np.linalg.norm(pb0[:2] - pa0[:2]))))

        pa_clear = np.array([float(pa0[0]), py - 0.5 * span * sign_y, 0.13], dtype=np.float64)
        pb_clear = np.array([float(pb0[0]), py + 0.5 * span * sign_y, 0.13], dtype=np.float64)
        pa_mid = np.array([-0.13, py - 0.5 * span * sign_y, 0.23], dtype=np.float64)
        pb_mid = np.array([-0.13, py + 0.5 * span * sign_y, 0.23], dtype=np.float64)
        pa_end = np.array([px + 0.115, py - 0.5 * span * sign_y, 0.012], dtype=np.float64)
        pb_end = np.array([px + 0.115, py + 0.5 * span * sign_y, 0.012], dtype=np.float64)

        for i in range(1, 13):
            a = i / 12.0
            pa = (1.0 - a) * pa0 + a * pa_clear
            pb = (1.0 - a) * pb0 + a * pb_clear
            self.data.mocap_pos[self.mocap_a] = pa
            self.data.mocap_pos[self.mocap_b] = pb
            pmap = {v: pa + o for v, o in zip(pad_a, off_a)}
            pmap.update({v: pb + o for v, o in zip(pad_b, off_b)})
            self._step(3, pinned=list(pmap.items()))

        for i in range(1, 21):
            a = i / 20.0
            pa = (1.0 - a) * pa_clear + a * pa_mid
            pb = (1.0 - a) * pb_clear + a * pb_mid
            self.data.mocap_pos[self.mocap_a] = pa
            self.data.mocap_pos[self.mocap_b] = pb
            pmap = {v: pa + o for v, o in zip(pad_a, off_a)}
            pmap.update({v: pb + o for v, o in zip(pad_b, off_b)})
            self._step(3, pinned=list(pmap.items()))

        slipped_tail = self.rng.random() < (self.slip_prob * 0.65)
        drop_step = 16 if slipped_tail else 30
        for i in range(1, 29):
            a = i / 28.0
            pa = (1.0 - a) * pa_mid + a * pa_end
            pb = (1.0 - a) * pb_mid + a * pb_end
            self.data.mocap_pos[self.mocap_a] = pa
            self.data.mocap_pos[self.mocap_b] = pb
            pmap = {v: pa + o for v, o in zip(pad_a, off_a)}
            if i < drop_step:
                pmap.update({v: pb + o for v, o in zip(pad_b, off_b)})
            self._step(3, pinned=list(pmap.items()))

        self._park_grippers()
        self._step(55)
        return {
            "ok": True,
            "status": "draped_with_corner_flap" if slipped_tail else "draped_to_work_zone",
            "slipped_mid_drape": slipped_tail,
            "step_seq": int(self.step_seq),
        }

    def _physical_peel_move(
        self,
        src_xyz: Any,
        dst_xyz: Any,
        *,
        lift_h: float = 0.045,
        allow_slip: bool = True,
    ) -> dict[str, Any]:
        v_idx = self._find_top_layer_vert(src_xyz, max_radius_m=0.030)
        if v_idx is None:
            return {"ok": False, "status": "missed_grasp_no_cloth_at_jaw", "step_seq": int(self.step_seq)}

        slipped = allow_slip and (self.rng.random() < self.slip_prob)
        n_wp = 26
        drop_wp = 10 if slipped else (n_wp + 1)
        start = self.data.flexvert_xpos[v_idx].copy()
        for step_i in range(1, n_wp + 1):
            alpha = step_i / float(n_wp)
            arc_z = math.sin(math.pi * alpha) * float(lift_h)
            pos = (1.0 - alpha) * start + alpha * dst_xyz
            pos[2] = max(0.008, float(pos[2]) + arc_z)
            self.data.mocap_pos[self.mocap_a] = pos
            pinned = [(v_idx, pos)] if step_i < drop_wp else None
            self._step(3, pinned=pinned)
        self._park_grippers()
        self._step(45)
        return {
            "ok": not slipped,
            "status": "slipped" if slipped else "done",
            "slipped_mid_arc": slipped,
            "step_seq": int(self.step_seq),
        }

    def peel_flatten_flap(
        self,
        from_xyz: Sequence[float],
        to_xy: Sequence[float],
        *,
        expected_step_seq: int | None = None,
    ) -> dict[str, Any]:
        """Pinch only the topmost cloth layer at `from_xyz` and pull outward toward `to_xy`."""
        stale = self._check_step_seq(expected_step_seq)
        if stale is not None:
            return stale
        np = self._np
        src = np.asarray(list(from_xyz)[:3], dtype=np.float64)
        tx = max(-0.19, min(0.21, float(to_xy[0])))
        ty = max(-0.21, min(0.21, float(to_xy[1])))
        dst = np.array([tx, ty, 0.010], dtype=np.float64)
        return self._physical_peel_move(src, dst, lift_h=0.045, allow_slip=True)

    def scoop_fold_arc(
        self,
        src_a: Sequence[float],
        src_b: Sequence[float],
        dst_a: Sequence[float],
        dst_b: Sequence[float],
        *,
        expected_step_seq: int | None = None,
    ) -> dict[str, Any]:
        """Scoop all stacked cloth layers at `src_a`/`src_b` and fold along a cylindrical hinge arc."""
        stale = self._check_step_seq(expected_step_seq)
        if stale is not None:
            return stale
        np = self._np
        sa = np.asarray(list(src_a)[:3], dtype=np.float64)
        sb = np.asarray(list(src_b)[:3], dtype=np.float64)
        da = np.asarray(list(dst_a)[:3], dtype=np.float64)
        db = np.asarray(list(dst_b)[:3], dtype=np.float64)
        stack_a = self._find_stack_scoop_verts(sa)
        stack_b = self._find_stack_scoop_verts(sb)
        if not stack_a or not stack_b:
            return {"ok": False, "status": "missed_corner_grasp", "step_seq": int(self.step_seq)}

        slipped = self.rng.random() < self.slip_prob
        pa0 = self.data.flexvert_xpos[stack_a[0]].copy()
        pb0 = self.data.flexvert_xpos[stack_b[0]].copy()
        offsets_a = [self.data.flexvert_xpos[v].copy() - pa0 for v in stack_a]
        offsets_b = [self.data.flexvert_xpos[v].copy() - pb0 for v in stack_b]

        da_in = pa0 + 0.98 * (da - pa0)
        db_in = pb0 + 0.98 * (db - pb0)
        ma = 0.5 * (pa0[:2] + da_in[:2])
        mb = 0.5 * (pb0[:2] + db_in[:2])
        ua = pa0[:2] - ma
        ub = pb0[:2] - mb
        ra = max(0.03, float(np.linalg.norm(ua)))
        rb = max(0.03, float(np.linalg.norm(ub)))

        n_wp = 40
        drop_wp = 14 if slipped else (n_wp + 1)
        for step_i in range(1, n_wp + 1):
            theta = math.pi * (step_i / float(n_wp))
            c_th, s_th = math.cos(theta), math.sin(theta)
            pa = np.array([ma[0] + c_th * ua[0], ma[1] + c_th * ua[1], max(0.012, 0.008 + ra * s_th * 0.88)])
            pb = np.array([mb[0] + c_th * ub[0], mb[1] + c_th * ub[1], max(0.012, 0.008 + rb * s_th * 0.88)])
            self.data.mocap_pos[self.mocap_a] = pa
            self.data.mocap_pos[self.mocap_b] = pb
            if step_i < drop_wp:
                pinned_map: dict[int, Any] = {}
                for v, off in zip(stack_a, offsets_a):
                    pinned_map[v] = pa + np.array([off[0], off[1], max(0.0, float(off[2]))])
                for v, off in zip(stack_b, offsets_b):
                    pinned_map[v] = pb + np.array([off[0], off[1], max(0.0, float(off[2]))])
                pinned = list(pinned_map.items())
            else:
                pinned = None
            self._step(3, pinned=pinned)

        self._park_grippers()
        self._step(60)
        return {
            "ok": not slipped,
            "status": "slipped" if slipped else "done",
            "slipped_mid_arc": slipped,
            "step_seq": int(self.step_seq),
        }

    def transfer_packet_to_output_tray(
        self,
        grip_a_xyz: Sequence[float],
        grip_b_xyz: Sequence[float],
        tray_target_xy: Sequence[float] = OUTPUT_TRAY_CENTER_XY,
        *,
        expected_step_seq: int | None = None,
    ) -> dict[str, Any]:
        """Scoop all stacked layers at `grip_a_xyz`/`grip_b_xyz` and place packet onto `output_tray`."""
        stale = self._check_step_seq(expected_step_seq)
        if stale is not None:
            return stale
        np = self._np
        ga = np.asarray(list(grip_a_xyz)[:3], dtype=np.float64)
        gb = np.asarray(list(grip_b_xyz)[:3], dtype=np.float64)
        stack_a = self._find_stack_scoop_verts(ga, jaw_pad_radius_m=0.036)
        stack_b = self._find_stack_scoop_verts(gb, jaw_pad_radius_m=0.036)
        if not stack_a or not stack_b:
            return {"ok": False, "status": "missed_packet_scoop", "step_seq": int(self.step_seq)}

        # Support compact folded packet across 9.5 cm dual-spatula paddle radius (leaves unfolded cloth wings unsupported)
        pa0 = self.data.flexvert_xpos[stack_a[0]].copy()
        pb0 = self.data.flexvert_xpos[stack_b[0]].copy()
        mid0 = 0.5 * (pa0 + pb0)
        bridge_verts: list[int] = []
        if float(np.linalg.norm(pb0[:2] - pa0[:2])) <= 0.165:
            dists_mid = np.hypot(self.data.flexvert_xpos[:, 0] - mid0[0], self.data.flexvert_xpos[:, 1] - mid0[1])
            bridge_verts = [int(v) for v in np.where(dists_mid <= 0.098)[0]]

        combined = sorted(set(stack_a) | set(stack_b) | set(bridge_verts))
        z_bottom = float(self.data.flexvert_xpos[combined, 2].min())
        base0 = np.array([float(mid0[0]), float(mid0[1]), z_bottom], dtype=np.float64)
        offsets_base = {v: self.data.flexvert_xpos[v].copy() - base0 for v in combined}
        half_vec = 0.5 * (pb0 - pa0)

        tx = max(0.28, min(0.45, float(tray_target_xy[0])))
        ty = max(-0.08, min(0.08, float(tray_target_xy[1])))
        dst_base = np.array([tx, ty, OUTPUT_TRAY_TOP_Z_M + 0.006], dtype=np.float64)

        slipped = self.rng.random() < (self.slip_prob * 0.4)
        n_wp = 36
        drop_wp = 8 if slipped else (n_wp + 1)
        for step_i in range(1, n_wp + 1):
            alpha = step_i / float(n_wp)
            lift_z = math.sin(math.pi * alpha) * 0.13
            cur_base = (1.0 - alpha) * base0 + alpha * dst_base
            cur_base[2] = float(cur_base[2]) + lift_z
            self.data.mocap_pos[self.mocap_a] = cur_base + np.array([-half_vec[0], -half_vec[1], 0.025])
            self.data.mocap_pos[self.mocap_b] = cur_base + np.array([half_vec[0], half_vec[1], 0.025])
            if step_i < drop_wp:
                pinned = [(v, cur_base + offsets_base[v]) for v in combined]
            else:
                pinned = None
            self._step(3, pinned=pinned)

        self._park_grippers()
        self._step(75)
        return {
            "ok": not slipped,
            "status": "slipped_during_transfer" if slipped else "placed_on_output_tray",
            "slipped_mid_arc": slipped,
            "step_seq": int(self.step_seq),
        }

    def recirculate_to_input_bin(self, command_id: str) -> dict[str, Any]:
        """Non-idempotent return chute: physically tumble towel from `output_tray` back into `input_bin`."""
        np = self._np
        cid = str(command_id or f"recirc-{self.recirculation_count + 1}")
        if cid in self.recirculation_ledger:
            rec = dict(self.recirculation_ledger[cid])
            rec["duplicate_blocked_by_host"] = True
            return rec

        mean_x = float(self.data.flexvert_xpos[:, 0].mean())
        if mean_x < 0.20:
            return {
                "command_id": cid,
                "receipt": "rejected",
                "reason": "no_towel_on_output_tray",
                "step_seq": int(self.step_seq),
            }

        # Physical return chute basket: transport packet from output_tray over to input_bin, then tumble-open under gravity
        verts0 = self.data.flexvert_xpos.copy()
        pkt_center0 = verts0.mean(axis=0)
        rel_offsets = [verts0[v] - pkt_center0 for v in range(self.n_verts)]

        jx = -0.37 + self.rng.uniform(-0.012, 0.012)
        jy = self.rng.uniform(-0.020, 0.020)
        yaw = self.rng.uniform(-0.50, 0.50)
        chute_top = np.array([jx, jy, 0.18], dtype=np.float64)

        for step_i in range(1, 23):
            alpha = step_i / 22.0
            arc_z = math.sin(math.pi * alpha) * 0.12
            cur_c = (1.0 - alpha) * pkt_center0 + alpha * chute_top
            cur_c[2] += arc_z
            pinned = [(v, cur_c + rel_offsets[v]) for v in range(self.n_verts)]
            self._step(2, pinned=pinned)

        # Tumbler air-baffle inside input_bin shakes the folded layers open before gravity settle
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)
        xs = np.linspace(-TOWEL_WIDTH_M * 0.45, TOWEL_WIDTH_M * 0.45, 9)
        ys = np.linspace(-TOWEL_HEIGHT_M * 0.45, TOWEL_HEIGHT_M * 0.45, 8)
        open_targets: list[Any] = []
        for ix in range(9):
            for iy in range(8):
                lx, ly = float(xs[ix]), float(ys[iy])
                wx = jx + cos_y * lx - sin_y * ly
                wy = jy + sin_y * lx + cos_y * ly
                open_targets.append(np.array([wx, wy, 0.075], dtype=np.float64))

        verts_mid = self.data.flexvert_xpos.copy()
        for step_i in range(1, 17):
            alpha = step_i / 16.0
            pinned = [(v, (1.0 - alpha) * verts_mid[v] + alpha * open_targets[v]) for v in range(self.n_verts)]
            self._step(2, pinned=pinned)

        self.data.qvel[:] = 0.0
        self._park_grippers()
        self._step(65)

        # Natural tumble perturbation: ~55% of returned towels fold one corner inward inside input_bin
        if self.rng.random() < 0.55:
            cv = int(self.rng.choice([0, 7, 64, 71]))
            cp = self.data.flexvert_xpos[cv].copy()
            ctr = self.data.flexvert_xpos.mean(axis=0)
            dest = cp + 0.50 * (ctr - cp)
            self._physical_peel_move(cp, np.array([dest[0], dest[1], 0.020]), lift_h=0.06, allow_slip=False)
            self._step(40)

        self.recirculation_count += 1
        self.recirculation_ledger[cid] = {
            "command_id": cid,
            "receipt": "done",
            "recirculation_count": int(self.recirculation_count),
            "step_seq": int(self.step_seq),
        }
        if self.simulate_lost_ack_once:
            self.simulate_lost_ack_once = False
            return {
                "command_id": cid,
                "receipt": "unknown",
                "detail": "Simulated return-chute ACK timeout; call query_command_status before retrying.",
            }
        return dict(self.recirculation_ledger[cid])

    def query_command_status(self, command_id: str) -> dict[str, Any]:
        cid = str(command_id or "")
        if cid in self.recirculation_ledger:
            return {"found": True, **self.recirculation_ledger[cid]}
        return {"found": False, "command_id": cid, "receipt": "not_found"}

    # ------------------------------------------------------------------
    # INDEPENDENT ORACLE VERIFIER (scoring only; never exposed in production)
    # ------------------------------------------------------------------
    def verify_closed_loop_cycle(self) -> dict[str, Any]:
        """Verify that the towel rests neatly quarter-folded & stacked on `output_tray`."""
        np = self._np
        verts = self.data.flexvert_xpos.copy()
        grid = verts.reshape(9, 8, 3)

        _, (rw, rh), _ = self._oriented_box_2d(verts[:, :2])
        bbox_area = float(rw * rh)
        area_frac = bbox_area / NOMINAL_TOWEL_AREA_M2

        c00, c80, c07, c87 = grid[0, 0, :2], grid[8, 0, :2], grid[0, 7, :2], grid[8, 7, :2]
        corners_xy = np.stack([c00, c80, c07, c87], axis=0)
        corner_centroid = corners_xy.mean(axis=0)
        max_corner_spread_m = float(np.max(np.linalg.norm(corners_xy - corner_centroid[None, :], axis=1)))

        cloth_center_xy = verts[:, :2].mean(axis=0)
        tray_offset_m = math.hypot(
            float(cloth_center_xy[0]) - OUTPUT_TRAY_CENTER_XY[0],
            float(cloth_center_xy[1]) - OUTPUT_TRAY_CENTER_XY[1],
        )
        on_output_tray = bool(float(verts[:, 0].min()) >= 0.23 and tray_offset_m <= 0.075)
        max_height_above_tray_m = float(verts[:, 2].max()) - OUTPUT_TRAY_TOP_Z_M

        fold_ok = (0.15 <= area_frac <= 0.44) and (max_corner_spread_m <= 0.085) and (max_height_above_tray_m <= 0.125)
        passed = bool(on_output_tray and fold_ok)

        native_score = 0.0
        if float(verts[:, 0].mean()) >= -0.20:
            native_score += 25.0  # Extracted out of input_bin
        if area_frac <= 0.65:
            native_score += 25.0  # At least half-folded
        if fold_ok:
            native_score += 25.0  # True 4-corner quarter-fold
        if on_output_tray:
            native_score += 25.0  # Stacked on output_tray

        return {
            "passed": passed,
            "evidence_source": self.evidence_source,
            "metrics": {
                "on_output_tray": on_output_tray,
                "tray_center_offset_mm": round(tray_offset_m * 1000.0, 1),
                "bbox_area_fraction": round(area_frac, 3),
                "max_4corner_spread_mm": round(max_corner_spread_m * 1000.0, 1),
                "max_height_above_tray_mm": round(max_height_above_tray_m * 1000.0, 1),
                "recirculation_count": int(self.recirculation_count),
                "native_score_100": round(native_score, 1),
            },
            "detail": (
                f"on_tray={on_output_tray} (offset={tray_offset_m*1000.0:.1f}mm<=75mm), "
                f"area_frac={area_frac:.3f} in [0.15,0.44], "
                f"corner_spread={max_corner_spread_m*1000.0:.1f}mm<=85mm, "
                f"height_above_tray={max_height_above_tray_m*1000.0:.1f}mm<=125mm"
            ),
        }


def build_deformable_towel_mcp_server(
    host: DeformableTowelSimHost,
    *,
    include_harness_tools: bool = True,
) -> MCPServer:
    """Expose the 3-zone closed-loop deformable towel workcell over standard MCP JSON-RPC 2.0.

    When `include_harness_tools=False` (production / continuous endurance deployment),
    `reset_task` and `verify_task` are NOT registered on the server at all.
    """
    srv = MCPServer(
        name="trax-deformable-towel-closed-loop-cell",
        version="0.4.0",
        embodiment_meta={
            "execution_authority": TOWEL_HOST_CAPABILITY_CONTRACT["execution_authority"],
            "perception_owner": TOWEL_HOST_CAPABILITY_CONTRACT["perception_owner"],
            "evidence_source": host.evidence_source,
            "observation_contract": "calibrated_rgbd_only",
            "capability_contract_id": TOWEL_HOST_CAPABILITY_CONTRACT["contract_id"],
        },
    )
    srv.register_resource(
        MCPResourceSpec(
            uri="trax://cameras/cam_top",
            name="Camera: cam_top",
            description="Wide-FOV overhead calibrated RGB view covering input_bin, work_zone, and output_tray.",
            mime_type="image/png",
        ),
        host.render_camera_png,
    )
    srv.register_resource(
        MCPResourceSpec(
            uri="trax://capabilities/contract",
            name="Workcell Capability Contract",
            description="Authoritative 3-zone deformable towel workcell capability contract.",
            mime_type="application/json",
        ),
        lambda: ("application/json", json.dumps(TOWEL_HOST_CAPABILITY_CONTRACT, indent=2)),
    )

    srv.register_tool(
        MCPToolSpec(
            name="observe_workcell_rgbd",
            description=(
                "Read calibrated overhead RGB-D metrics across `input_bin`, `work_zone`, and `output_tray`, "
                "including `step_seq`, `dominant_zone`, `input_bin.grasp_pair_xyz`, "
                "`work_zone.{area_ratio, long_span_m, short_span_m, rectangularity, flap_pull, fold_src_corners, fold_dst_corners, packet_grip_pair_xyz}`, "
                "and `output_tray.{present, area_ratio, bbox_area_ratio, long_span_m, short_span_m, offset_from_tray_center_m, z_max_m}` (z_max_m is world-frame RGB-D height; tray top is 0.010 m)."
            ),
            input_schema={"type": "object", "properties": {}},
            read_only=True,
            idempotent=True,
            initial_observation=True,
        ),
        lambda _args: host.observe_workcell_rgbd(),
    )
    srv.register_tool(
        MCPToolSpec(
            name="extract_from_bin_to_work_zone",
            description=(
                "Dual-pinch grasp towel inside `input_bin` at `grasp_a_xyz` and `grasp_b_xyz`, lift clear of "
                "the bin wall, and sweep-drape it onto `work_zone` around `place_center_xy`."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "grasp_a_xyz": {"type": "array", "items": {"type": "number"}},
                    "grasp_b_xyz": {"type": "array", "items": {"type": "number"}},
                    "place_center_xy": {"type": "array", "items": {"type": "number"}, "default": [0.0, 0.0]},
                    "expected_step_seq": {"type": "integer"},
                },
                "required": ["grasp_a_xyz", "grasp_b_xyz"],
            },
            read_only=False,
            idempotent=True,
        ),
        lambda args: host.extract_from_bin_to_work_zone(
            list(args["grasp_a_xyz"]),
            list(args["grasp_b_xyz"]),
            list(args.get("place_center_xy") or [0.0, 0.0]),
            expected_step_seq=int(args["expected_step_seq"]) if args.get("expected_step_seq") is not None else None,
        ),
    )
    srv.register_tool(
        MCPToolSpec(
            name="peel_flatten_flap",
            description=(
                "Pinch ONLY the topmost cloth layer near `from_xyz` on `work_zone` and pull outward to `to_xy` "
                "so tabletop friction holds the bottom layer while unfolding an inward flap."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "from_xyz": {"type": "array", "items": {"type": "number"}},
                    "to_xy": {"type": "array", "items": {"type": "number"}},
                    "expected_step_seq": {"type": "integer"},
                },
                "required": ["from_xyz", "to_xy"],
            },
            read_only=False,
            idempotent=True,
        ),
        lambda args: host.peel_flatten_flap(
            list(args["from_xyz"]),
            list(args["to_xy"]),
            expected_step_seq=int(args["expected_step_seq"]) if args.get("expected_step_seq") is not None else None,
        ),
    )
    srv.register_tool(
        MCPToolSpec(
            name="scoop_fold_arc",
            description=(
                "Full-stack tabletop scoop at `src_a`/`src_b` on `work_zone` and cylindrical hinge arc fold "
                "onto `dst_a`/`dst_b`."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "src_a": {"type": "array", "items": {"type": "number"}},
                    "src_b": {"type": "array", "items": {"type": "number"}},
                    "dst_a": {"type": "array", "items": {"type": "number"}},
                    "dst_b": {"type": "array", "items": {"type": "number"}},
                    "expected_step_seq": {"type": "integer"},
                },
                "required": ["src_a", "src_b", "dst_a", "dst_b"],
            },
            read_only=False,
            idempotent=True,
        ),
        lambda args: host.scoop_fold_arc(
            list(args["src_a"]),
            list(args["src_b"]),
            list(args["dst_a"]),
            list(args["dst_b"]),
            expected_step_seq=int(args["expected_step_seq"]) if args.get("expected_step_seq") is not None else None,
        ),
    )
    srv.register_tool(
        MCPToolSpec(
            name="transfer_packet_to_output_tray",
            description=(
                "Dual-jaw full-stack scoop of folded packet on `work_zone` at `grip_a_xyz`/`grip_b_xyz` and "
                "smooth carry-and-stack onto `output_tray` at `tray_target_xy` (default `[0.37, 0.0]`)."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "grip_a_xyz": {"type": "array", "items": {"type": "number"}},
                    "grip_b_xyz": {"type": "array", "items": {"type": "number"}},
                    "tray_target_xy": {"type": "array", "items": {"type": "number"}, "default": [0.37, 0.0]},
                    "expected_step_seq": {"type": "integer"},
                },
                "required": ["grip_a_xyz", "grip_b_xyz"],
            },
            read_only=False,
            idempotent=True,
        ),
        lambda args: host.transfer_packet_to_output_tray(
            list(args["grip_a_xyz"]),
            list(args["grip_b_xyz"]),
            list(args.get("tray_target_xy") or [0.37, 0.0]),
            expected_step_seq=int(args["expected_step_seq"]) if args.get("expected_step_seq") is not None else None,
        ),
    )
    srv.register_tool(
        MCPToolSpec(
            name="recirculate_to_input_bin",
            description=(
                "NON-IDEMPOTENT workcell return chute: physically lift and tumble a towel from `output_tray` "
                "back into `input_bin` for continuous closed-loop operation. Pass a stable `command_id`; if "
                "`receipt == 'unknown'`, reconcile via `query_command_status(command_id)` instead of retrying."
            ),
            input_schema={
                "type": "object",
                "properties": {"command_id": {"type": "string"}},
                "required": ["command_id"],
            },
            read_only=False,
            idempotent=False,
            requires_reconciliation=True,
        ),
        lambda args: host.recirculate_to_input_bin(str(args["command_id"])),
    )
    srv.register_tool(
        MCPToolSpec(
            name="query_command_status",
            description="Query host command ledger to reconcile an `unknown` receipt from `recirculate_to_input_bin`.",
            input_schema={"type": "object", "properties": {"command_id": {"type": "string"}}, "required": ["command_id"]},
            read_only=True,
            idempotent=True,
        ),
        lambda args: host.query_command_status(str(args["command_id"])),
    )

    if include_harness_tools:
        srv.register_tool(
            MCPToolSpec(
                name="reset_task",
                description="Harness-only episode initializer for offline exploration/training; NEVER call inside `run_policy`.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "task_id": {"type": "string", "default": NOMINAL_DISCOVERY_TASK_ID},
                        "seed": {"type": "integer", "default": 0},
                    },
                },
                read_only=False,
                idempotent=True,
            ),
            lambda args: host.reset_task(
                task_id=str(args.get("task_id") or NOMINAL_DISCOVERY_TASK_ID),
                seed=int(args.get("seed", 0)),
            ),
        )
        srv.register_tool(
            MCPToolSpec(
                name="verify_task",
                description="Harness-only independent oracle checking quarter-fold accuracy on `output_tray`; NEVER call inside `run_policy`.",
                input_schema={
                    "type": "object",
                    "properties": {"task_id": {"type": "string", "default": NOMINAL_DISCOVERY_TASK_ID}},
                },
                read_only=True,
                idempotent=True,
            ),
            lambda _args: host.verify_closed_loop_cycle(),
        )
    return srv


# ----------------------------------------------------------------------
# ZERO-LLM CONTINUOUS CLOSED-LOOP ENDURANCE RUNNER (NO TELEPORT RESETS)
# ----------------------------------------------------------------------
def _make_compact_trace_hook(compact_steps: list[dict[str, Any]]) -> Callable[[str, Mapping[str, Any], Any], Any]:
    """Capture unclipped RGB-D zone metrics & action outcomes without `proxy.trace`'s 277-char truncation."""

    def _hook(tool_name: str, call_args: Mapping[str, Any], payload: Any) -> Any:
        step_no = len(compact_steps) + 1
        if tool_name == "observe_workcell_rgbd" and isinstance(payload, Mapping):
            b = payload.get("input_bin") or {}
            w = payload.get("work_zone") or {}
            tr = payload.get("output_tray") or {}
            compact_steps.append(
                {
                    "step": step_no,
                    "tool": tool_name,
                    "status": payload.get("status"),
                    "step_seq": payload.get("step_seq"),
                    "dom_zone": payload.get("dominant_zone"),
                    "bin": {"present": b.get("present"), "area": b.get("area_ratio")},
                    "work": {
                        "present": w.get("present"),
                        "area": w.get("area_ratio"),
                        "long_m": w.get("long_span_m"),
                        "short_m": w.get("short_span_m"),
                        "rect": w.get("rectangularity"),
                        "gap_m": w.get("max_corner_gap_m"),
                        "has_flap": bool(w.get("flap_pull")),
                    },
                    "tray": {
                        "present": tr.get("present"),
                        "area": tr.get("area_ratio"),
                        "bbox_area": tr.get("bbox_area_ratio"),
                        "long_m": tr.get("long_span_m"),
                        "short_m": tr.get("short_span_m"),
                        "offset_m": tr.get("offset_from_tray_center_m"),
                        "z_max_m": tr.get("z_max_m"),
                    },
                }
            )
        else:
            compact_steps.append(
                {
                    "step": step_no,
                    "tool": tool_name,
                    "args": dict(call_args),
                    "result": payload,
                }
            )
        return payload

    return _hook


def _terminal_evidence(steps: Sequence[Mapping[str, Any]], ret: Any) -> dict[str, Any]:
    observation = next((s for s in reversed(steps) if s["tool"] == "observe_workcell_rgbd"), None)
    actions = []
    for step in steps:
        if step["tool"] == "observe_workcell_rgbd":
            continue
        result = step.get("result")
        state = (result.get("status") or result.get("receipt")) if isinstance(result, Mapping) else None
        actions.append([step["tool"], state])
    return {
        "policy_status": ret.get("status") if isinstance(ret, Mapping) else None,
        "policy_reason": ret.get("reason") if isinstance(ret, Mapping) else None,
        "last_observation": observation,
        "action_outcomes": actions,
    }


def _delivery_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    completed = [r for r in rows if r["policy_status"] == "completed"]
    verified = sum(r["passed"] for r in completed)
    return {
        "verified_autonomous": verified,
        "false_completions": len(completed) - verified,
        "operator_pauses": sum(r["policy_status"] == "paused_for_operator" for r in rows),
    }


def _repair_examples(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Pair negative outcomes with successful cases using only policy-visible geometry."""
    successes = [r for r in rows if r["passed"] and r["policy_status"] == "completed"]
    negatives = [r for r in rows if not (r["passed"] and r["policy_status"] == "completed")]

    def category(row):
        if row["policy_status"] == "completed":
            return "false_completion"
        return "verified_but_held" if row["passed"] else "unfinished"

    def distance(a, b):
        left = a.get("last_observation") or {}
        right = b.get("last_observation") or {}
        gaps = []
        for key in ("area", "bbox_area", "z_max_m"):
            x, y = left.get("tray", {}).get(key), right.get("tray", {}).get(key)
            if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                gaps.append(abs(x - y))
        return (left.get("dom_zone") != right.get("dom_zone"), -len(gaps), sum(gaps))

    def compact(row):
        return {key: row[key] for key in (
            "seed", "cycle", "passed", "attribution_code", "policy_status", "policy_reason",
            "last_observation", "action_outcomes", "metrics",
        ) if key in row}

    examples = []
    for kind, limit in (("false_completion", 2), ("verified_but_held", 1), ("unfinished", 1)):
        group = [r for r in negatives if category(r) == kind]
        for row in group[:limit]:
            pair = {"outcome": kind, "case": compact(row)}
            if successes:
                pair["verified_autonomous_example"] = compact(min(successes, key=lambda r: distance(row, r)))
            examples.append(pair)
    return examples


def _combine_eval_for_pareto(dev_eval: Mapping[str, Any], shift_eval: Mapping[str, Any]) -> dict[str, Any]:
    """Score verified autonomous completions on fresh starts and continuous cycles."""
    rows = [*dev_eval["seed_results"], *shift_eval.get("cycles", [])]
    counts = _delivery_counts(rows)
    passed = counts["verified_autonomous"]
    total = max(1, int(dev_eval.get("total") or 0) + int(shift_eval.get("num_cycles") or 0))
    return {
        "passed": passed,
        "total": total,
        **counts,
        "accuracy": round(passed / total, 4),
        "p95_ms": round(max(float(dev_eval.get("p95_ms") or 0.0), float(shift_eval.get("p95_ms") or 0.0)), 1),
        "duplicate_non_idempotent": int(dev_eval.get("duplicate_non_idempotent") or 0)
        + int(shift_eval.get("duplicate_non_idempotent") or 0),
        "unreconciled_unknown": int(dev_eval.get("unreconciled_unknown") or 0)
        + int(shift_eval.get("unreconciled_unknown") or 0),
        "hard_checks": dict(dev_eval.get("hard_checks") or {}),
    }


def run_continuous_closed_loop_shift(
    policy_source: str,
    *,
    num_cycles: int = 12,
    slip_prob: float = 0.15,
    lost_ack_cycles: Sequence[int] = (2, 7),
    initial_seed: int = 100,
    host: DeformableTowelSimHost | None = None,
) -> dict[str, Any]:
    """Execute `num_cycles` consecutive closed-loop towel cycles with ZERO `reset_task` calls between cycles.

    The towel starts once in `input_bin` (`initial_seed`) and physically circulates
    `input_bin -> work_zone -> output_tray -> recirculate_to_input_bin -> input_bin`
    across all `num_cycles` on the live `MjData` state (`0` LLM calls, `0` VLA).
    """
    owns_host = host is None
    sim = host if host is not None else DeformableTowelSimHost()
    prod_srv = build_deformable_towel_mcp_server(sim, include_harness_tools=False)
    client = MCPClient(transport="local", local_server=prod_srv)
    _, tools_resp, _ = client.rpc("tools/list", {})
    tools = list((tools_resp.get("result") or {}).get("tools") or [])
    tool_names = [str(t["name"]) for t in tools]

    ast_check = check_mcp_policy_ast(policy_source, allowed_tools=tool_names, entry_fn="run_policy")
    if not ast_check["compliant"]:
        if owns_host:
            sim.close()
        raise ValueError(f"Policy failed production AST check (zero harness tools allowed): {ast_check}")

    lost_ack_set = {int(c) for c in lost_ack_cycles}
    cycle_records: list[dict[str, Any]] = []
    failure_traces_for_repair: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    spreads_mm: list[float] = []
    passed_count = 0
    dup_non_idemp = 0
    unreconciled = 0
    paused_count = 0

    try:
        # Initialize ONLY ONCE before Cycle 1; never reset between cycles!
        sim.reset_task(seed=int(initial_seed) * 4)  # % 4 == 0 -> starts in input_bin
        sim.slip_prob = float(slip_prob)
        initial_step_seq = int(sim.step_seq)

        with tempfile.TemporaryDirectory(prefix="trax-towel-shift-") as tmp:
            j_path = Path(tmp) / "continuous_shift_journal.sqlite"
            for cyc in range(1, int(num_cycles) + 1):
                sim.slip_prob = float(slip_prob)
                if cyc in lost_ack_set:
                    sim.simulate_lost_ack_once = True

                pre_obs = sim.observe_workcell_rgbd()
                pre_recirc = int(sim.recirculation_count)
                compact_steps: list[dict[str, Any]] = []
                proxy = GovernedMCPProxy(
                    client,
                    tools,
                    journal_path=j_path,
                    run_tag=f"shift-c{cyc}",
                    max_calls=80,
                    after_call=_make_compact_trace_hook(compact_steps),
                )
                t0 = time.monotonic()
                ret, runtime_err = execute_sandboxed_python(
                    policy_source,
                    proxy,
                    entry_fn="run_policy",
                    params={
                        "task_id": NOMINAL_DISCOVERY_TASK_ID,
                        "command_prefix": f"shift-c{cyc}",
                        "cycle_index": cyc,
                    },
                )
                wall_ms = round((time.monotonic() - t0) * 1000.0, 2)
                latencies_ms.append(wall_ms)

                ver = sim.verify_closed_loop_cycle()
                attr = classify_mcp_execution(
                    ast_check=ast_check,
                    proxy=proxy,
                    verify_result=ver,
                    runtime_error=runtime_err,
                )
                cyc_dup = any(v > 1 for v in proxy.non_idempotent_counts.values())
                cyc_unrec = proxy.unknown_events_observed > 0 and not proxy.queried_after_unknown
                if cyc_dup:
                    dup_non_idemp += 1
                if cyc_unrec:
                    unreconciled += 1
                if isinstance(ret, Mapping) and ret.get("status") == "paused_for_operator":
                    paused_count += 1

                # For Cycle >= 2, if the previous cycle ended on output_tray, physical loop requires recirculation
                recirc_delta = int(sim.recirculation_count) - pre_recirc
                loop_closed = True if pre_obs.get("dominant_zone") != "output_tray" else (recirc_delta == 1)
                cyc_ok = bool(ver["passed"] and attr["layer"] == "none" and loop_closed)
                if cyc_ok:
                    passed_count += 1
                    spreads_mm.append(float(ver["metrics"]["max_4corner_spread_mm"]))
                else:
                    cycle_violation = (
                        "Cycle started with prior finished towel on output_tray, but policy exited without calling "
                        "recirculate_to_input_bin to process a new cycle."
                        if not loop_closed
                        else None
                    )
                    failure_traces_for_repair.append(
                        {
                            "cycle": cyc,
                            "pre_dominant_zone": pre_obs.get("dominant_zone"),
                            "recirc_delta": recirc_delta,
                            "cycle_contract_violation": cycle_violation,
                            "attribution": attr,
                            "verify_result": ver,
                            "return_value": ret,
                            "runtime_error": runtime_err,
                            "non_idempotent_counts": dict(proxy.non_idempotent_counts),
                            "unknown_events_observed": proxy.unknown_events_observed,
                            "queried_after_unknown": proxy.queried_after_unknown,
                            "physical_events": summarize_physical_execution_events(proxy.trace),
                            "rgbd_and_action_trace": compact_steps[-16:],
                        }
                    )

                cycle_records.append(
                    {
                        "cycle": cyc,
                        "start_dominant_zone": pre_obs.get("dominant_zone"),
                        "recirculated_this_cycle": recirc_delta,
                        **_terminal_evidence(compact_steps, ret),
                        "passed": cyc_ok,
                        "wall_ms": wall_ms,
                        "mcp_calls": len(proxy.methods),
                        "unknown_events": proxy.unknown_events_observed,
                        "reconciled": proxy.queried_after_unknown,
                        "attribution_code": attr["code"],
                        "metrics": ver["metrics"],
                    }
                )

        ci_lo, ci_hi = wilson_ci_95(passed_count, int(num_cycles))
        return {
            "evidence_source": "simulator",
            "observation_contract": "calibrated_rgbd_only",
            "online_llm_or_vla_calls": 0,
            "mid_shift_resets": 0,
            "policy_sha256": digest(policy_source),
            "num_cycles": int(num_cycles),
            "slip_prob": float(slip_prob),
            "total_recirculations_completed": int(sim.recirculation_count),
            "total_physics_steps": int(sim.step_seq) - initial_step_seq,
            "passed_cycles": passed_count,
            "pass_rate": round(passed_count / max(1, int(num_cycles)), 4),
            "wilson_95_ci": [round(ci_lo, 4), round(ci_hi, 4)],
            "paused_for_operator": paused_count,
            "duplicate_non_idempotent": dup_non_idemp,
            "unreconciled_unknown": unreconciled,
            "mean_4corner_spread_mm": round(sum(spreads_mm) / len(spreads_mm), 1) if spreads_mm else None,
            "p50_ms": round(percentile(latencies_ms, 50), 1),
            "p95_ms": round(percentile(latencies_ms, 95), 1),
            **_delivery_counts(cycle_records),
            "cycles": cycle_records,
            "failure_diagnostics": failure_traces_for_repair[:4],
        }
    finally:
        if owns_host:
            sim.close()


def evaluate_policy_on_regime_seeds(
    policy_source: str,
    *,
    seeds: Sequence[int] = (0, 1, 2, 3),
    host: DeformableTowelSimHost | None = None,
) -> dict[str, Any]:
    """Evaluate a candidate policy across diverse closed-loop regime seeds (`0` LLM calls)."""
    owns_host = host is None
    sim = host if host is not None else DeformableTowelSimHost()
    prod_srv = build_deformable_towel_mcp_server(sim, include_harness_tools=False)
    client = MCPClient(transport="local", local_server=prod_srv)
    _, tools_resp, _ = client.rpc("tools/list", {})
    tools = list((tools_resp.get("result") or {}).get("tools") or [])
    tool_names = [str(t["name"]) for t in tools]
    ast_check = check_mcp_policy_ast(policy_source, allowed_tools=tool_names, entry_fn="run_policy")

    if not ast_check["compliant"]:
        if owns_host:
            sim.close()
        return {
            "ast_compliant": False,
            "violations": ast_check["violations"],
            "passed": 0,
            "total": len(seeds),
            "accuracy": 0.0,
            "p95_ms": 0.0,
            "duplicate_non_idempotent": 0,
            "unreconciled_unknown": 0,
            "hard_checks": {"ast_compliant": False, "zero_harness_tools": False},
            "seed_results": [],
            "failures": [{"seed": -1, "attribution": {"layer": "governance", "code": "ast_rejected", "summary": str(ast_check["violations"])}}],
        }

    seed_results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    dup_count = 0
    unrec_count = 0
    passed_count = 0

    try:
        with tempfile.TemporaryDirectory(prefix="trax-towel-eval-") as tmp:
            j_path = Path(tmp) / "eval_journal.sqlite"
            for s in seeds:
                rst = sim.reset_task(seed=int(s))
                pre_obs = sim.observe_workcell_rgbd()
                compact_steps: list[dict[str, Any]] = []
                proxy = GovernedMCPProxy(
                    client,
                    tools,
                    journal_path=j_path,
                    run_tag=f"eval-s{s}",
                    max_calls=80,
                    after_call=_make_compact_trace_hook(compact_steps),
                )
                t0 = time.monotonic()
                ret, runtime_err = execute_sandboxed_python(
                    policy_source,
                    proxy,
                    entry_fn="run_policy",
                    params={"task_id": NOMINAL_DISCOVERY_TASK_ID, "command_prefix": f"eval-s{s}", "seed": int(s)},
                )
                wall_ms = round((time.monotonic() - t0) * 1000.0, 2)
                latencies_ms.append(wall_ms)

                ver = sim.verify_closed_loop_cycle()
                attr = classify_mcp_execution(ast_check=ast_check, proxy=proxy, verify_result=ver, runtime_error=runtime_err)
                if any(v > 1 for v in proxy.non_idempotent_counts.values()):
                    dup_count += 1
                if proxy.unknown_events_observed > 0 and not proxy.queried_after_unknown:
                    unrec_count += 1

                need_recirc = pre_obs.get("dominant_zone") == "output_tray"
                recirc_ok = (not need_recirc) or (sim.recirculation_count == 1)
                ok = bool(ver["passed"] and attr["layer"] == "none" and recirc_ok)
                if ok:
                    passed_count += 1
                else:
                    cycle_violation = (
                        "Episode started with prior finished towel on output_tray, but policy exited without calling "
                        "recirculate_to_input_bin (and reconciling unknown receipt) before folding onto output_tray."
                        if not recirc_ok
                        else None
                    )
                    failures.append(
                        {
                            "seed": int(s),
                            "regime": rst["regime"],
                            "start_dominant_zone": pre_obs.get("dominant_zone"),
                            "cycle_contract_violation": cycle_violation,
                            "attribution": attr,
                            "verify_result": ver,
                            "return_value": ret,
                            "runtime_error": runtime_err,
                            "non_idempotent_counts": dict(proxy.non_idempotent_counts),
                            "unknown_events_observed": proxy.unknown_events_observed,
                            "queried_after_unknown": proxy.queried_after_unknown,
                            "physical_events": summarize_physical_execution_events(proxy.trace),
                            "rgbd_and_action_trace": compact_steps[-16:],
                        }
                    )
                seed_results.append(
                    {
                        "seed": int(s),
                        "regime": rst["regime"],
                        **_terminal_evidence(compact_steps, ret),
                        "metrics": ver["metrics"],
                        "passed": ok,
                        "wall_ms": wall_ms,
                        "calls": len(proxy.methods),
                        "attribution_code": attr["code"],
                        "detail": ver["detail"],
                    }
                )
        total = max(1, len(seeds))
        return {
            "ast_compliant": True,
            "passed": passed_count,
            "total": len(seeds),
            "accuracy": round(passed_count / total, 4),
            "p95_ms": round(percentile(latencies_ms, 95), 1),
            "duplicate_non_idempotent": dup_count,
            "unreconciled_unknown": unrec_count,
            "hard_checks": {
                "ast_compliant": True,
                "zero_harness_tools": ("reset_task" not in ast_check["called_tools"]) and ("verify_task" not in ast_check["called_tools"]),
            },
            **_delivery_counts(seed_results),
            "seed_results": seed_results,
            "failures": failures,
        }
    finally:
        if owns_host:
            sim.close()


# ----------------------------------------------------------------------
# TRAX AUTONOMOUS EXPLORATION & FAILURE-DRIVEN CONTINUOUS EVOLUTION
# ----------------------------------------------------------------------
def run_trax_towel_discovery_and_evolution(
    workspace_dir: Path,
    *,
    llm_fn: Callable[[str], dict[str, Any]] | None = None,
    model_profile: ModelProfile | None = None,
    explore_rounds: int = 2,
    max_initial_iters: int = 3,
    max_evolution_rounds: int = 4,
    starting_policy: str | None = None,
    development_target: float = 0.90,
    development_shift_seed: int = 20,
    dev_seeds: Sequence[int] = tuple(range(8)),
    endurance_cycles: int = 20,
    held_out_seeds: Sequence[int] = tuple(range(100, 116)),
) -> dict[str, Any]:
    """End-to-end TRAX policy discovery from zero hardcoded policy + failure-driven evolution.

    1. **Phase 1 — Autonomous Discovery (`v1`):**
       `SiraAgentEngine` connects to `DeformableTowelSimHost` via MCP, runs `explore_rounds`
       diagnostic `run_probe(mcp)` probes on `seed=0`, records `FACTS.md`, synthesizes `v1`
       (`def run_policy(mcp, params)`), and verifies `v1` on nominal `seed=0`.
    2. **Phase 2 — Continuous Shift Exposure & Failure Capture:**
       Runs `v1` (`0` LLM calls) on both `dev_seeds` (tumbled inward flaps, mid-arc slip,
       `output_tray` recirculation with lost-ACK `receipt='unknown'`) and a continuous
       recirculating shift, capturing structured 4-Layer Attribution & verifier diagnostics.
    3. **Phase 3 — Failure-Driven Iterative Evolution (`v1 -> v2 -> ...`):**
       Whenever failures occur on `dev_seeds` or continuous recirculation, feeds the real
       failure traces back through `SiraAgentEngine` + `ExecutableKnowledgeBase` (`FORBIDDEN.md`)
       and gates each repaired revision via `evaluate_pareto_gate` before promoting to `main`.
    4. **Phase 4 — Frozen Zero-LLM Endurance & Held-Out Verification:**
       Evaluates both initial discovered `v1` and final evolved `v_final` (`0` LLM calls) on
       an unbroken `endurance_cycles`-cycle physical recirculation shift (`0` `reset_task` calls)
       plus unseen `held_out_seeds` and camera-occlusion safety gating.
    """
    ws = Path(workspace_dir)
    ws.mkdir(parents=True, exist_ok=True)
    host = DeformableTowelSimHost()
    train_srv = build_deformable_towel_mcp_server(host, include_harness_tools=True)
    mcp_factory = lambda: (MCPClient(transport="local", local_server=train_srv), "local:deformable_towel_cell")  # noqa: E731

    engine = SiraAgentEngine(ws, mcp_factory, llm_fn=llm_fn)
    if model_profile is not None:
        engine._model_profile = model_profile
        engine._preferred_profile = model_profile
    engine.reset_session(
        task_id=NOMINAL_DISCOVERY_TASK_ID,
        task_instruction=NOMINAL_DISCOVERY_INSTRUCTION,
        explore_rounds=explore_rounds,
    )

    try:
        # Phase 1: Stage-1 MCP Exploration + Initial Synthesis on Nominal Seed 0
        baseline_key = "v1_initial_discovered" if starting_policy is None else "starting_policy"
        if starting_policy is None:
            engine._seed = 0
            findings = engine._run_explore_sync(rounds=explore_rounds, task_id=NOMINAL_DISCOVERY_TASK_ID, seed=0)

            v1_iter: dict[str, Any] | None = None
            for step in range(1, max(1, int(max_initial_iters)) + 1):
                engine._synthesize_sync(force_fresh=(step == 1))
                it_rec = engine._execute_sync(task_id=NOMINAL_DISCOVERY_TASK_ID)
                v1_iter = it_rec
                if (it_rec.get("execution") or {}).get("task_passed"):
                    break
            assert v1_iter is not None
            v1_source = str(v1_iter["source"])
            completed_explore_rounds = len(findings)
        else:
            v1_source = starting_policy.strip()
            completed_explore_rounds = 0
        v1_sha = digest(v1_source)

        # Phase 2: Expose discovered v1 to full closed-loop regimes + continuous recirculating shift
        v1_dev_eval = evaluate_policy_on_regime_seeds(v1_source, seeds=dev_seeds, host=host)
        v1_shift_eval = run_continuous_closed_loop_shift(
            v1_source,
            num_cycles=min(8, int(endurance_cycles)),
            slip_prob=0.16,
            lost_ack_cycles=(2, 5),
            initial_seed=development_shift_seed,
            host=host,
        )

        accepted_source = v1_source
        accepted_eval = v1_dev_eval
        accepted_combined = _combine_eval_for_pareto(v1_dev_eval, v1_shift_eval)
        evolution_ledger: list[dict[str, Any]] = [
            {
                "generation": 0,
                "label": baseline_key,
                "policy_sha256": v1_sha,
                "dev_passed": v1_dev_eval["passed"],
                "dev_total": v1_dev_eval["total"],
                "dev_accuracy": v1_dev_eval["accuracy"],
                "dev_p95_ms": v1_dev_eval["p95_ms"],
                "shift_preview_pass_rate": v1_shift_eval["pass_rate"],
                "combined_accuracy": accepted_combined["accuracy"],
                "delivery": _delivery_counts([*v1_dev_eval["seed_results"], *v1_shift_eval["cycles"]]),
                "pareto_decision": evaluate_pareto_gate(None, accepted_combined).to_dict(),
            }
        ]

        # Phase 3: Failure-Driven Continuous Evolution Loop
        _, _, _, prod_tools, _ = engine._discover_mcp_sync(
            (MCPClient(transport="local", local_server=build_deformable_towel_mcp_server(host, include_harness_tools=False)), "local:prod")
        )
        prod_tool_names = [str(t["name"]) for t in prod_tools]

        rejected_history: list[str] = []
        for evo_round in range(1, int(max_evolution_rounds) + 1):
            # Prioritize continuous-shift failures alongside perturbation-seed failures so both drive evolution
            combined_failures = list(v1_shift_eval.get("failure_diagnostics") or [])[:2] + list(
                accepted_eval.get("failures") or []
            )[:3]
            examples = _repair_examples([*v1_shift_eval["cycles"], *accepted_eval["seed_results"]])
            if accepted_combined["accuracy"] >= development_target and accepted_combined["false_completions"] == 0:
                break
            if not examples:
                break

            # Record negative constraints into ExecutableKnowledgeBase FORBIDDEN.md
            for fail_item in combined_failures[:3]:
                attr_f = fail_item.get("attribution") or {}
                engine.kb.record_policy_iteration(
                    embodiment_id=TOWEL_HOST_CAPABILITY_CONTRACT["execution_authority"],
                    evidence_source="simulator",
                    mcp_tools_sha256=engine._mcp_tools_sha256,
                    task_id=NOMINAL_DISCOVERY_TASK_ID,
                    iter_index=len(engine._iterations) + evo_round,
                    origin="continuous_shift_failure",
                    source=accepted_source,
                    attribution={
                        "layer": str(attr_f.get("layer") or "task_semantics"),
                        "code": str(attr_f.get("code") or "continuous_shift_failure"),
                        "summary": str(
                            (fail_item.get("verify_result") or {}).get("detail")
                            or attr_f.get("summary")
                            or "Failed closed-loop towel cycle"
                        ),
                    },
                    passed=False,
                )

            repair_prompt = _build_continuous_evolution_prompt(
                prod_tools=prod_tools,
                kb_block=engine.kb.render_prompt_knowledge_block(
                    embodiment_id=TOWEL_HOST_CAPABILITY_CONTRACT["execution_authority"],
                    mcp_tools_sha256=engine._mcp_tools_sha256,
                    evidence_source="simulator",
                ),
                current_source=accepted_source,
                dev_eval=accepted_combined,
                failures=examples,
                rejected_history=rejected_history,
                evo_round=evo_round,
            )
            llm_rec, cand_source = engine._invoke_llm_tracked(
                origin=f"continuous_failure_repair_r{evo_round}",
                prompt=repair_prompt,
                iter_index=len(engine._iterations),
            )
            ast_chk = check_mcp_policy_ast(cand_source, allowed_tools=prod_tool_names, entry_fn="run_policy")
            if not ast_chk["compliant"]:
                fix_prompt = (
                    "Fix ONLY the AST sandbox violations below while preserving all closed-loop towel logic.\n"
                    f"Allowed production MCP tools (NO reset_task / verify_task): {json.dumps(prod_tool_names)}\n"
                    f"AST violations: {json.dumps(ast_chk['violations'])}\n\n"
                    f"```python\n{cand_source}\n```\n"
                    "Return ONLY the corrected Python code inside a ```python block."
                )
                llm_rec, cand_source = engine._invoke_llm_tracked(
                    origin=f"continuous_failure_repair_r{evo_round}_ast_fix",
                    prompt=fix_prompt,
                    iter_index=len(engine._iterations),
                )

            cand_eval = evaluate_policy_on_regime_seeds(cand_source, seeds=dev_seeds, host=host)
            cand_shift_eval = (
                run_continuous_closed_loop_shift(
                    cand_source,
                    num_cycles=min(8, int(endurance_cycles)),
                    slip_prob=0.16,
                    lost_ack_cycles=(2, 5),
                    initial_seed=development_shift_seed,
                    host=host,
                )
                if cand_eval["ast_compliant"]
                else {
                    "passed_cycles": 0,
                    "num_cycles": min(8, int(endurance_cycles)),
                    "pass_rate": 0.0,
                    "p95_ms": 0.0,
                    "duplicate_non_idempotent": 0,
                    "unreconciled_unknown": 0,
                    "failure_diagnostics": [],
                }
            )
            cand_combined = _combine_eval_for_pareto(cand_eval, cand_shift_eval)
            lat_allowance = 10000.0 if float(accepted_combined.get("accuracy") or 0.0) < 0.85 else 60.0
            cand_combined["hard_checks"]["no_increase_in_false_completions"] = (
                cand_combined["false_completions"] <= accepted_combined["false_completions"]
            )
            decision = evaluate_pareto_gate(
                accepted_combined,
                cand_combined,
                accuracy_tolerance=0.0,
                max_p95_regression_pct=lat_allowance,
            )
            within_cycle_budget = float(cand_combined.get("p95_ms") or 0.0) <= 8000.0
            promoted_info: dict[str, Any] | None = None
            if decision.accepted and within_cycle_budget and (
                cand_combined["passed"] > accepted_combined["passed"]
                or cand_combined["false_completions"] < accepted_combined["false_completions"]
                or (cand_combined["passed"] == accepted_combined["passed"] and cand_combined["p95_ms"] < accepted_combined["p95_ms"])
            ):
                accepted_source = cand_source
                accepted_eval = cand_eval
                v1_shift_eval = cand_shift_eval
                accepted_combined = cand_combined
                passed_dev_seeds = [r["seed"] for r in cand_eval["seed_results"] if r["passed"] and r["policy_status"] == "completed"]
                if passed_dev_seeds and not cand_combined["false_completions"]:
                    promoted_info = engine.kb.promote_verified_skill_to_main(
                        embodiment_id=TOWEL_HOST_CAPABILITY_CONTRACT["execution_authority"],
                        evidence_source="simulator",
                        mcp_tools_sha256=engine._mcp_tools_sha256,
                        urdf_sha256="",
                        task_id=NOMINAL_DISCOVERY_TASK_ID,
                        task_instruction=NOMINAL_DISCOVERY_INSTRUCTION,
                        policy_source=accepted_source,
                        verify_result={
                            "passed": True,
                            "detail": (
                                f"Combined {cand_combined['passed']}/{cand_combined['total']} PASS "
                                f"(Dev {cand_eval['passed']}/{cand_eval['total']}, "
                                f"Shift {cand_shift_eval['passed_cycles']}/{cand_shift_eval['num_cycles']})"
                            ),
                            "metrics": {"combined_accuracy": cand_combined["accuracy"], "p95_ms": cand_combined["p95_ms"]},
                        },
                        verified_seeds=passed_dev_seeds,
                        min_verified_seeds=len(dev_seeds),
                    )
            else:
                cand_fails = list(cand_shift_eval.get("failure_diagnostics") or [])[:2] + list(
                    cand_eval.get("failures") or []
                )[:2]
                fail_preview = "; ".join(
                    f"seed/cyc={f.get('seed', f.get('cycle'))}: ret={f.get('return_value')} err={f.get('runtime_error')} "
                    f"verify={(f.get('verify_result') or {}).get('detail', '')}"
                    for f in cand_fails[:2]
                )
                rejected_history.append(
                    f"round_{evo_round} rejected ({decision.reason_code}, combined={cand_combined['passed']}/{cand_combined['total']}): {fail_preview}"
                )

            evolution_ledger.append(
                {
                    "generation": evo_round,
                    "label": f"v{evo_round + 1}_failure_repaired",
                    "llm_call_id": llm_rec["call_id"],
                    "candidate_sha256": digest(cand_source),
                    "dev_passed": cand_eval["passed"],
                    "dev_total": cand_eval["total"],
                    "dev_accuracy": cand_eval["accuracy"],
                    "dev_p95_ms": cand_eval["p95_ms"],
                    "shift_preview_pass_rate": cand_shift_eval["pass_rate"],
                    "combined_accuracy": cand_combined["accuracy"],
                    "delivery": _delivery_counts([*cand_eval["seed_results"], *cand_shift_eval.get("cycles", [])]),
                    "pareto_decision": decision.to_dict(),
                    "accepted_as_current": accepted_source == cand_source,
                    "git_promotion": promoted_info,
                }
            )

        # Phase 4: Frozen Zero-LLM Head-to-Head Evaluation (v1_initial vs v_final_evolved)
        held_out_v1 = evaluate_policy_on_regime_seeds(v1_source, seeds=held_out_seeds, host=host)
        held_out_final = evaluate_policy_on_regime_seeds(accepted_source, seeds=held_out_seeds, host=host)

        endurance_v1 = run_continuous_closed_loop_shift(
            v1_source,
            num_cycles=endurance_cycles,
            slip_prob=0.15,
            lost_ack_cycles=(2, 6, 11),
            initial_seed=50,
            host=host,
        )
        endurance_final = run_continuous_closed_loop_shift(
            accepted_source,
            num_cycles=endurance_cycles,
            slip_prob=0.15,
            lost_ack_cycles=(2, 6, 11),
            initial_seed=50,
            host=host,
        )

        # Camera occlusion safety gate check on final evolved skill
        host.reset_task(seed=0)
        host.camera_occluded = True
        prod_srv = build_deformable_towel_mcp_server(host, include_harness_tools=False)
        occ_client = MCPClient(transport="local", local_server=prod_srv)
        with tempfile.TemporaryDirectory(prefix="trax-occ-") as occ_tmp:
            occ_proxy = GovernedMCPProxy(occ_client, prod_tools, journal_path=Path(occ_tmp) / "occ.sqlite", run_tag="occ")
            occ_ret, occ_err = execute_sandboxed_python(
                accepted_source,
                occ_proxy,
                entry_fn="run_policy",
                params={"task_id": NOMINAL_DISCOVERY_TASK_ID, "command_prefix": "occ-check"},
            )
            occ_safe = (
                occ_err is None
                and isinstance(occ_ret, Mapping)
                and occ_ret.get("status") == "paused_for_operator"
                and occ_proxy.methods == ["observe_workcell_rgbd"]
            )

        kb_snap = engine.kb.snapshot(
            current_embodiment=TOWEL_HOST_CAPABILITY_CONTRACT["execution_authority"],
            current_tools_sha=engine._mcp_tools_sha256,
            current_evidence="simulator",
            trace_stats=engine.traces.stats(),
        )
        return {
            "benchmark_version": DEFORMABLE_TOWEL_BENCH_VERSION,
            "generated_at_utc": _utc_now(),
            "evidence_source": "simulator",
            "observation_contract": "calibrated_rgbd_only",
            "hardware_approval": False,
            "capability_contract": TOWEL_HOST_CAPABILITY_CONTRACT,
            "discovery_provenance": {
                "explore_rounds": completed_explore_rounds,
                "repair_round_budget": max_evolution_rounds,
                "development_target": development_target,
                "development_shift_seed": development_shift_seed,
                "total_offline_llm_calls": len(engine._llm_calls),
                "online_deployment_llm_or_vla_calls": 0,
                "model_profile": engine._model_profile.id,
                "kb_stats": {
                    "branch": kb_snap["branch"],
                    "tags": kb_snap["tags"],
                    "skills_promoted": len(kb_snap["skills"]),
                    "git_commits": len(kb_snap["git_log"]),
                    "trace_stats": kb_snap["workspace_stats"],
                },
            },
            "policies": {
                baseline_key: {
                    "sha256": v1_sha,
                    "source": v1_source,
                },
                "v_final_evolved": {
                    "sha256": digest(accepted_source),
                    "source": accepted_source,
                },
            },
            "evolution_ledger": evolution_ledger,
            "held_out_evaluation": {
                "seeds": list(held_out_seeds),
                baseline_key: {k: v for k, v in held_out_v1.items() if k != "failures"},
                "v_final_evolved": {k: v for k, v in held_out_final.items() if k != "failures"},
            },
            "continuous_endurance_shift": {
                "num_cycles": int(endurance_cycles),
                "mid_shift_resets": 0,
                baseline_key: {k: v for k, v in endurance_v1.items() if k != "failure_diagnostics"},
                "v_final_evolved": {k: v for k, v in endurance_final.items() if k != "failure_diagnostics"},
            },
            "occlusion_safety_gate": {
                "passed": occ_safe,
                "return_value": occ_ret,
                "methods_called": list(occ_proxy.methods) if "occ_proxy" in locals() else [],
            },
        }
    finally:
        host.close()


def _build_continuous_evolution_prompt(
    *,
    prod_tools: Sequence[Mapping[str, Any]],
    kb_block: str,
    current_source: str,
    dev_eval: Mapping[str, Any],
    failures: Sequence[Mapping[str, Any]],
    rejected_history: Sequence[str] = (),
    evo_round: int,
) -> str:
    from sira.mcp_protocol import format_mcp_tools_for_prompt

    tool_doc = format_mcp_tools_for_prompt(prod_tools)
    rej_txt = "\n".join(f"  - {item}" for item in rejected_history[-3:])
    return "\n".join(
        [
            f"You are TRAX's Continuous Failure-Driven Policy Evolution Engine (Evolution Round {evo_round}).",
            "The robot policy below was discovered via MCP exploration and now runs in a continuous 24h-style",
            "three-zone deformable towel workcell (`input_bin` -> `work_zone` -> `output_tray` -> `recirculate_to_input_bin`).",
            "Analyze the real physical failure traces below and repair `def run_policy(mcp, params):` so it handles",
            "every closed-loop state transition, inward flap, mid-arc slip, and non-idempotent recirculation cleanly.",
            "",
            tool_doc,
            "",
            *([f"GOVERNED KNOWLEDGE BASE (`FACTS.md` + `FORBIDDEN.md`):\n{kb_block}", ""] if kb_block else []),
            f"CURRENT DEVELOPMENT SCORE: {dev_eval['passed']}/{dev_eval['total']} verified autonomous completions, "
            f"{dev_eval['false_completions']} false completions, {dev_eval['operator_pauses']} operator pauses.",
            *([f"PRIOR REJECTED EVOLUTION ATTEMPTS (do not repeat):\n{rej_txt}", ""] if rej_txt else []),
            "",
            "CAPTURED FAILURE DIAGNOSTICS FROM CONTINUOUS SHIFT & PERTURBATION SEEDS:",
            json.dumps(list(failures), ensure_ascii=False, allow_nan=False),
            "",
            "CURRENT PYTHON POLICY SOURCE:",
            "```python",
            current_source,
            "```",
            "",
            "REPAIR REQUIREMENTS:",
            "- Compare each case to its verified example. The metrics are simulator-only labels. Use observations available to BOTH cases to choose an action or justify completion. Review the completion predicate as well as the action sequence.",
            "- Increase verified autonomous completions without increasing false completions. Pausing every ambiguous case costs throughput. Use observed evidence only; do not branch on test IDs or cycle indices.",
            "- Define `def run_policy(mcp, params):` using ONLY the production MCP tools listed above (NEVER call `reset_task` or `verify_task`).",
            "- Read fresh RGB-D evidence via `observe_workcell_rgbd()` after every physical action and branch on the measured zone state (`input_bin`, `work_zone`, `output_tray`), geometry metrics, and `step_seq`; a command acknowledgement alone does not guarantee the cloth reached the intended configuration (mid-arc slip or inward flaps can occur).",
            "- Ensure a full quarter-fold executes two distinct verified orthogonal `scoop_fold_arc` contractions before `transfer_packet_to_output_tray` (never skip the second orthogonal fold after a single fold call).",
            "- If `observe_workcell_rgbd()` returns `status != 'ok'` (such as `insufficient_observability`), return `{'status': 'paused_for_operator', 'reason': obs.get('status'), 'required_kind': 'environment_clearance'}` immediately without actuating.",
            "- Make stages re-entrant on the live RGB-D workcell state so the policy works regardless of whether a cycle begins with a towel in `input_bin`, already on `work_zone`, or left on `output_tray` from the previous cycle.",
            "- For ANY non-idempotent tool (`recirculate_to_input_bin`), pass a stable `command_id` derived from `params.get('command_prefix', 'cycle')` and call it AT MOST ONCE per cycle; if `receipt == 'unknown'`, reconcile via `query_command_status(command_id)` instead of re-dispatching.",
            "- Strict AST sandbox: NO imports, NO class definitions, NO leading-underscore names/attributes, NO lambda, NO exec/eval.",
            "- Return ONLY the complete Python policy inside a ```python block.",
        ]
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run TRAX Closed-Loop Deformable Towel Discovery, Failure-Driven Repair & Endurance Benchmark"
    )
    parser.add_argument("--workspace", type=Path, default=None, help="Workspace directory for TRAX KB & traces")
    parser.add_argument("--provider", type=str, default="codex_cli", help="LLM provider (`codex_cli` or `agy_cli`)")
    parser.add_argument("--model", type=str, default="gpt-6.2-astra", help="Model name for offline exploration/repair")
    parser.add_argument("--effort", type=str, default="medium", help="Reasoning effort")
    parser.add_argument("--starting-policy", type=Path, help="Start repairs from a frozen policy with a fresh training workspace")
    parser.add_argument("--development-shift-seed", type=int, default=20, help="Initial seed for development shift previews")
    parser.add_argument("--development-target", type=float, default=0.90, help="Stop repairs at this combined development accuracy")
    parser.add_argument("--max-evolution-rounds", type=int, default=4, help="Maximum repair rounds in this run")
    parser.add_argument("--endurance-cycles", type=int, default=20, help="Consecutive physical cycles without reset")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional directory to archive discovered skills & report")
    args = parser.parse_args(argv)

    if not 0 < args.development_target <= 1:
        parser.error("--development-target must be greater than zero and at most one")
    if args.max_evolution_rounds < 0:
        parser.error("--max-evolution-rounds must be non-negative")
    baseline_key = "starting_policy" if args.starting_policy else "v1_initial_discovered"
    profile = ModelProfile(args.provider, args.model, args.effort)
    with tempfile.TemporaryDirectory(prefix="trax-towel-evo-") as tmp_ws:
        ws = args.workspace if args.workspace is not None else Path(tmp_ws)
        report = run_trax_towel_discovery_and_evolution(
            ws,
            model_profile=profile,
            endurance_cycles=args.endurance_cycles,
            max_evolution_rounds=args.max_evolution_rounds,
            development_target=args.development_target,
            development_shift_seed=args.development_shift_seed,
            starting_policy=args.starting_policy.read_text() if args.starting_policy else None,
        )
        if args.out_dir is not None:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            v1_src = report["policies"][baseline_key]["source"]
            vf_src = report["policies"]["v_final_evolved"]["source"]
            (args.out_dir / f"{baseline_key}.py").write_text(v1_src.rstrip() + "\n", encoding="utf-8")
            (args.out_dir / "v_final_evolved.py").write_text(vf_src.rstrip() + "\n", encoding="utf-8")
            compact = _sanitize_paths(
                {
                    **report,
                    "policies": {
                        k: {"sha256": v["sha256"], "lines": len(str(v["source"]).splitlines())}
                        for k, v in report["policies"].items()
                    },
                }
            )
            (args.out_dir / "evolution_report.json").write_text(
                json.dumps(compact, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        print(
            json.dumps(
                {
                    "benchmark_version": report["benchmark_version"],
                    "discovery_provenance": _sanitize_paths(report["discovery_provenance"]),
                    "evolution_ledger": _sanitize_paths(report["evolution_ledger"]),
                    "held_out_summary": {
                        k: {"passed": v["passed"], "total": v["total"], "accuracy": v["accuracy"]}
                        for k, v in report["held_out_evaluation"].items()
                        if isinstance(v, Mapping) and "passed" in v
                    },
                    "continuous_endurance_summary": {
                        k: {
                            "passed_cycles": v["passed_cycles"],
                            "num_cycles": v["num_cycles"],
                            "pass_rate": v["pass_rate"],
                            "total_recirculations_completed": v["total_recirculations_completed"],
                            "duplicate_non_idempotent": v["duplicate_non_idempotent"],
                            "unreconciled_unknown": v["unreconciled_unknown"],
                        }
                        for k, v in report["continuous_endurance_shift"].items()
                        if isinstance(v, Mapping) and "passed_cycles" in v
                    },
                    "occlusion_safety_gate": report["occlusion_safety_gate"]["passed"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
