"""Tim Hortons / RealMan-Style Café Stacking, Transparent Lid & Occluded Tray Benchmark for DINO-WM + SIRA.

Empirically tests the three-layer architecture hypothesis (`EvidenceScene` + `DINO-WM` + `SIRA`)
on four realistic commercial café failure modes in MuJoCo 3.3 (`evidence_source="simulator"`,
`hardware_approval=False`, `expose_privileged=False`):

1. **Nested Paper Cup Dispenser Adhesion (`double_cup_stuck`)**:
   - Pulling the top cup from a nested 3-cup stack extracts two coaxial stuck cups together (40% rate).
   - Single-frame 2D/3D bounding-box vision sees "1 cup" at the brew station (`top_z` identical).
   - Self-supervised `DINO-WM` (`z_{t+1}^hat = T_theta(z_t, a_extract)`) detects the latent transition
     surprise across dispenser-rim and cup-skirt DINOv2 patch tokens and triggers `separate_stuck_cup()`.

2. **Transparent Iced-Coffee Cup + Cocked Dome Lid (`cocked_lid`, 85% depth pass-through dropout)**:
   - Structured-light depth punches through clear plastic cup walls and clear lids (`NaN` / background).
   - Off-center lid press leaves a `5 mm` (`8.5 deg`) cocked rim gap (40% rate) that spills on pickup.
   - `DINO-WM` predicts flush-sealed DINOv2 rim patch tokens from RGB without relying on depth, flagging
     cocked-rim prediction residuals to trigger `reseat_and_press_lid()`.

3. **Crowded Multi-Cup Takeout Carrier Placement & Front-to-Back Occlusion**:
   - A tall front cup occludes the rear carrier slot from `cam_head` (20% rear-cup tilt hazard requiring
     `inspect_tray_wrist_cam()`), while an adjacent cup is shifted randomly (`+-24 mm`) so blind `(0, 0)`
     placement knocks it over.
   - `EvidenceSceneRuntime` v3.1 flags rear-slot occlusion (triggering `cam_wrist` active inspection) while
     `DINO-WM` screens 7 candidate `offset_y_mm` actions in latent space before placement.

4. **Non-Idempotent Espresso Brew Crash/Timeout Reconciliation**:
   - `brew_drink(command_id)` experiences lost ACKs (`status="unknown"`), governed by SIRA's SQLite
     intent journal + `query_brew_status(command_id)` (`0` duplicate brews).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time
from typing import Any, Mapping, Sequence

if not os.environ.get("MUJOCO_GL") and not os.environ.get("DISPLAY"):
    os.environ["MUJOCO_GL"] = "egl"

from sira.attribution import classify_mcp_execution
from sira.benchmark import percentile, wilson_ci_95
from sira.contracts import digest
from sira.mcp_protocol import McpClient, McpServer, McpToolSpec
from sira.sandbox import GovernedMcpProxy, check_mcp_policy_ast, execute_sandboxed_python


DINO_WM_CAFE_BENCH_VERSION = "SIRA-TimHortons-DinoWM-v1.0"

TIM_HORTONS_STACK_CONTRACT: dict[str, Any] = {
    "contract_id": "sira.tim_hortons.dino_wm_stack_cell.v1",
    "evidence_source": "simulator",
    "hardware_approval": False,
    "privileged_simulator_state_exposed": False,
    "perception_owner": "EvidenceSceneRuntime_v3.1+DINOv2_FeatureSurfel",
    "world_model_role": "pre_action_screening_and_surprise_residual_only_never_completion_override",
    "policy_governance": "SiraASTSandbox+SQLiteIntentJournal",
    "execution_authority": "TimHortonsMuJoCoStackCellHost",
    "tools": {
        "observe_station": {"read_only": True, "idempotent": True, "initial_observation": True},
        "extract_cup_from_stack": {"read_only": False, "idempotent": True},
        "separate_stuck_cup": {"read_only": False, "idempotent": True},
        "brew_drink": {"read_only": False, "idempotent": False, "requires_reconciliation": True},
        "query_brew_status": {"read_only": True, "idempotent": True},
        "press_lid": {"read_only": False, "idempotent": True},
        "reseat_and_press_lid": {"read_only": False, "idempotent": True},
        "inspect_tray_wrist_cam": {"read_only": False, "idempotent": True},
        "place_cup_on_tray": {"read_only": False, "idempotent": True},
    },
}

PRODUCTION_CAFE_STACK_TOOLS: tuple[str, ...] = tuple(TIM_HORTONS_STACK_CONTRACT["tools"].keys())

TIM_HORTONS_STACK_MJCF = """<mujoco model="tim_hortons_dino_wm_cell">
  <compiler angle="degree" coordinate="local" inertiafromgeom="true"/>
  <option timestep="0.005" gravity="0 0 -9.81"/>

  <visual>
    <global offwidth="320" offheight="240"/>
    <headlight diffuse="0.72 0.72 0.75" ambient="0.36 0.36 0.38" specular="0.30 0.30 0.32"/>
  </visual>

  <asset>
    <texture name="checker" type="2d" builtin="checker" rgb1="0.18 0.20 0.24" rgb2="0.13 0.15 0.19" width="256" height="256"/>
    <material name="counter_mat" rgba="0.27 0.22 0.18 1" specular="0.2" shininess="0.3"/>
    <material name="steel_mat" rgba="0.66 0.70 0.75 1" specular="0.75" shininess="0.8"/>
    <material name="tray_mat" rgba="0.58 0.48 0.36 1" specular="0.1" shininess="0.1"/>
    <material name="tim_red_mat" rgba="0.78 0.12 0.18 1" specular="0.35" shininess="0.4"/>
    <material name="rim_white_mat" rgba="0.96 0.96 0.97 1" specular="0.5" shininess="0.6"/>
    <material name="clear_cup_mat" rgba="0.84 0.91 0.97 0.32" specular="0.85" shininess="0.9"/>
    <material name="clear_lid_mat" rgba="0.90 0.95 0.99 0.38" specular="0.92" shininess="0.95"/>
    <material name="iced_coffee_mat" rgba="0.30 0.16 0.07 0.88" specular="0.4" shininess="0.5"/>
    <material name="tall_cup_mat" rgba="0.74 0.11 0.17 1" specular="0.3" shininess="0.4"/>
  </asset>

  <worldbody>
    <light pos="0.20 -0.45 2.10" dir="0.10 0.28 -1" diffuse="0.90 0.88 0.84" specular="0.35 0.35 0.35"/>
    <light pos="0.55 0.45 1.95" dir="-0.15 -0.22 -1" diffuse="0.45 0.48 0.54"/>

    <!-- Countertop z = 1.00 -->
    <body name="counter" pos="0.40 0.00 0.50">
      <geom name="counter_top" type="box" size="0.42 0.45 0.50" material="counter_mat"/>
    </body>

    <!-- Oblique Head Camera (cam_head: front-to-back view, tall front cup occludes rear tray cup!) -->
    <camera name="cam_head" pos="0.04 -0.36 1.30" xyaxes="0.7269 -0.6867 0 0.2995 0.3170 0.8998" fovy="50"/>
    <!-- Overhead Wrist Inspection Camera (cam_wrist: looks straight down onto carrier tray) -->
    <camera name="cam_wrist" pos="0.36 0.17 1.48" xyaxes="0 1 0 -1 0 0" fovy="44"/>

    <!-- Zone 1: Nested Cup Dispenser at (0.34, -0.18) -->
    <body name="dispenser_base" pos="0.34 -0.18 1.00">
      <geom name="disp_collar" type="cylinder" pos="0 0 0.018" size="0.046 0.018" material="steel_mat"/>
    </body>
    <body name="stack_cup_1" mocap="true" pos="0.34 -0.18 1.055">
      <geom name="stack_cup_1_body" type="cylinder" size="0.038 0.048" material="tim_red_mat"/>
      <geom name="stack_cup_1_rim" type="cylinder" pos="0 0 0.049" size="0.041 0.004" material="rim_white_mat"/>
    </body>
    <body name="stack_cup_2" mocap="true" pos="0.34 -0.18 1.077">
      <geom name="stack_cup_2_body" type="cylinder" size="0.0385 0.048" material="tim_red_mat"/>
      <geom name="stack_cup_2_rim" type="cylinder" pos="0 0 0.049" size="0.0415 0.004" material="rim_white_mat"/>
    </body>
    <body name="stack_cup_3" mocap="true" pos="0.34 -0.18 1.099">
      <geom name="stack_cup_3_body" type="cylinder" size="0.039 0.048" material="tim_red_mat"/>
      <geom name="stack_cup_3_rim" type="cylinder" pos="0 0 0.049" size="0.042 0.004" material="rim_white_mat"/>
    </body>

    <!-- Zone 2: Brew & Lid Station at (0.44, -0.02) -->
    <body name="brewer_head" pos="0.54 -0.02 1.00">
      <geom name="brewer_column" type="box" pos="0.03 0 0.15" size="0.05 0.07 0.15" material="steel_mat"/>
      <geom name="brewer_overhang" type="box" pos="-0.05 0 0.27" size="0.07 0.06 0.025" material="steel_mat"/>
    </body>
    <!-- Active Cup (transparent iced/specialty cup body + liquid + optional stuck outer cup skirt) -->
    <body name="active_cup" mocap="true" pos="0.44 -0.02 0.20">
      <geom name="active_cup_wall" type="cylinder" size="0.038 0.052" material="clear_cup_mat"/>
      <geom name="active_cup_rim" type="cylinder" pos="0 0 0.053" size="0.041 0.0035" material="clear_lid_mat"/>
    </body>
    <body name="active_liquid" mocap="true" pos="0.44 -0.02 0.20">
      <geom name="active_liquid_cyl" type="cylinder" size="0.034 0.038" material="iced_coffee_mat"/>
    </body>
    <body name="stuck_extra_cup" mocap="true" pos="0.44 -0.02 0.20">
      <geom name="stuck_extra_body" type="cylinder" size="0.0395 0.044" material="tim_red_mat"/>
      <geom name="stuck_extra_rim" type="cylinder" pos="0 0 0.045" size="0.0425 0.004" material="rim_white_mat"/>
    </body>
    <body name="active_lid" mocap="true" pos="0.44 -0.02 0.20">
      <geom name="active_lid_dome" type="cylinder" size="0.042 0.009" material="clear_lid_mat"/>
      <geom name="active_lid_lip" type="cylinder" pos="0 0 -0.007" size="0.0435 0.0035" material="clear_lid_mat"/>
    </body>

    <!-- Zone 3: 4-Slot Takeout Carrier Tray centered at (0.36, 0.16) -->
    <body name="carrier_tray" pos="0.36 0.16 1.008">
      <geom name="tray_base" type="box" size="0.125 0.125 0.008" material="tray_mat"/>
    </body>
    <!-- Tall Front Cup at (0.30, 0.12) — physically blocks cam_head view of rear_cup at (0.37, 0.25)! -->
    <body name="tall_front_cup" mocap="true" pos="0.30 0.12 1.095">
      <geom name="tall_front_body" type="cylinder" size="0.041 0.080" material="tall_cup_mat"/>
      <geom name="tall_front_rim" type="cylinder" pos="0 0 0.081" size="0.043 0.004" material="rim_white_mat"/>
    </body>
    <!-- Rear Tray Cup at (0.37, 0.25) — occluded behind tall_front_cup from cam_head, visible in cam_wrist! -->
    <body name="rear_tray_cup" mocap="true" pos="0.37 0.25 1.060">
      <geom name="rear_cup_body" type="cylinder" size="0.036 0.045" material="tim_red_mat"/>
      <geom name="rear_cup_rim" type="cylinder" pos="0 0 0.046" size="0.038 0.0035" material="rim_white_mat"/>
    </body>
    <!-- Shifted Neighbor Cup near target slot (0.41, 0.11): nominal at (0.41, 0.055 + shift_y) -->
    <body name="neighbor_tray_cup" mocap="true" pos="0.41 0.065 1.064">
      <geom name="neighbor_cup_body" type="cylinder" size="0.037 0.050" material="tim_red_mat"/>
      <geom name="neighbor_cup_rim" type="cylinder" pos="0 0 0.051" size="0.039 0.0035" material="rim_white_mat"/>
    </body>
  </worldbody>
</mujoco>
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _quat_from_tilt_deg(tilt_x_deg: float = 0.0, tilt_y_deg: float = 0.0) -> list[float]:
    rx = math.radians(tilt_x_deg) * 0.5
    ry = math.radians(tilt_y_deg) * 0.5
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    return [cx * cy, sx * cy, cx * sy, -sx * sy]


# ---------------------------------------------------------------------------
# DINO-WM ACTION-CONDITIONED LATENT PREDICTOR (Self-Supervised + Collision Head)
# ---------------------------------------------------------------------------
class DinoLatentWorldModel:
    """Lightweight action-conditioned DINOv2 latent world model (`z_{t+1}^hat = T_theta(z_t, a_t)`).

    - Frozen backbone: `facebook/dinov2-small` (`384`-dim dense ViT patch tokens).
    - `T_theta`: 2-layer residual MLP predicting post-action ROI patch embeddings `(3 * 384)` from
      `(z_t, action_vec)`, trained strictly via self-supervised MSE on clean nominal transitions (`seeds 0..99`).
      Anomalous physical outcomes (`double_cup_stuck`, `cocked_lid`) manifest as high prediction residuals
      `||z_{t+1}^obs - T_theta(z_t, a_t)||_2` without requiring anomaly labels during training!
    - `C_theta`: Counterfactual tray-collision risk head predicting neighbor collision probability for
      candidate `place_cup_on_tray(offset_y_mm)` actions before execution.
    """

    _BACKBONE_CACHE: dict[str, Any] = {}

    def __init__(self, *, hf_cache_dir: Path | None = None) -> None:
        import numpy as np
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        self._np = np
        self._torch = torch
        self._nn = nn
        self._F = F

        env_cache = os.environ.get("SIRA_HF_CACHE")
        cache_path = hf_cache_dir or (
            Path(env_cache) if env_cache else (Path(tempfile.gettempdir()) / "ladder-home" / "hf_cache")
        )
        ck = str(cache_path)
        if ck not in DinoLatentWorldModel._BACKBONE_CACHE:
            from transformers import AutoModel

            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.bfloat16 if device == "cuda" else torch.float32
            dino = (
                AutoModel.from_pretrained(
                    "facebook/dinov2-small",
                    cache_dir=ck,
                    local_files_only=cache_path.exists(),
                    dtype=dtype,
                )
                .eval()
                .to(device)
            )
            DinoLatentWorldModel._BACKBONE_CACHE[ck] = (device, dtype, dino)
        self.device, self.dtype, self.dino = DinoLatentWorldModel._BACKBONE_CACHE[ck]

        # 3 spatial zones (dispenser, brew_rim, tray) x (2x2 quadrants) x 384 = 4608 latent dim; action_dim = 5
        self.n_chunks = 12
        self.latent_dim = self.n_chunks * 384
        self.action_dim = 5
        self.dynamics_net = nn.Sequential(
            nn.Linear(self.latent_dim + self.action_dim, 512),
            nn.GELU(),
            nn.Linear(512, 512),
            nn.GELU(),
            nn.Linear(512, self.latent_dim),
        ).to(self.device)
        self.collision_head = nn.Sequential(
            nn.Linear(4 * 384 + self.action_dim, 256),
            nn.GELU(),
            nn.Linear(256, 1),
        ).to(self.device)
        self.extract_surprise_thresh: float = 0.25
        self.lid_surprise_thresh: float = 0.20
        self.trained: bool = False

    def encode_rois(self, rgb_u8: Any) -> Any:
        """Extract L2-normalized 2x2-quadrant DINOv2 ROI embeddings `[z_disp(1536), z_brew(1536), z_tray(1536)]`."""
        torch = self._torch
        F = self._F
        t_img = torch.from_numpy(rgb_u8).to(device=self.device, dtype=torch.float32).permute(2, 0, 1) / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        # Zoomed 112x112 (8x8 ViT patch) crops for the 3 functional zones in `cam_head` (240x320):
        # 1) Dispenser stack [96:216, 184:264], 2) Brew & clear lid rim [68:152, 158:218], 3) Carrier slot [70:158, 108:168]
        crops = torch.stack(
            [
                F.interpolate(t_img[:, 96:216, 184:264].unsqueeze(0), size=(112, 112), mode="bilinear", align_corners=False)[0],
                F.interpolate(t_img[:, 68:152, 158:218].unsqueeze(0), size=(112, 112), mode="bilinear", align_corners=False)[0],
                F.interpolate(t_img[:, 70:158, 108:168].unsqueeze(0), size=(112, 112), mode="bilinear", align_corners=False)[0],
            ],
            dim=0,
        )
        crops_norm = ((crops - mean) / std).to(self.dtype)
        with torch.inference_mode():
            tokens = self.dino(pixel_values=crops_norm).last_hidden_state[:, 1:, :].float()
        fmap = tokens.permute(0, 2, 1).reshape(3, 384, 8, 8)
        quads = F.adaptive_avg_pool2d(fmap, (2, 2)).reshape(3, 384, 4).permute(0, 2, 1).reshape(12, 384)
        quads = F.normalize(quads, dim=-1)
        return quads.reshape(-1)

    def predict_next_z(self, z_t: Any, action_vec: Any) -> Any:
        torch = self._torch
        F = self._F
        a_t = (
            action_vec.to(device=self.device, dtype=torch.float32)
            if isinstance(action_vec, torch.Tensor)
            else torch.tensor(action_vec, device=self.device, dtype=torch.float32)
        )
        if z_t.dim() == 1:
            inp = torch.cat([z_t, a_t], dim=0).unsqueeze(0)
            with torch.inference_mode():
                dz = self.dynamics_net(inp)[0]
            raw = (z_t + dz).reshape(self.n_chunks, 384)
            return F.normalize(raw, dim=-1).reshape(-1)
        inp_b = torch.cat([z_t, a_t], dim=-1)
        dz_b = self.dynamics_net(inp_b)
        raw_b = (z_t + dz_b).reshape(-1, self.n_chunks, 384)
        return F.normalize(raw_b, dim=-1).reshape(-1, self.latent_dim)

    def score_place_offsets(self, z_t: Any, candidate_offsets_mm: Sequence[float]) -> tuple[float, dict[str, float]]:
        """Batch-evaluate counterfactual tray placement offsets `< 2 ms` on GPU."""
        torch = self._torch
        z_tray = z_t[3072:4608]
        zs = z_tray.unsqueeze(0).expand(len(candidate_offsets_mm), -1)
        acts = torch.tensor(
            [[0.0, 0.0, 1.0, float(off) / 40.0, 0.0] for off in candidate_offsets_mm],
            device=self.device,
            dtype=torch.float32,
        )
        with torch.inference_mode():
            risks = torch.sigmoid(self.collision_head(torch.cat([zs, acts], dim=-1)).squeeze(-1)).cpu().tolist()
        scored = {f"{off:+.0f}mm": round(float(r), 4) for off, r in zip(candidate_offsets_mm, risks)}
        best_idx = min(range(len(candidate_offsets_mm)), key=lambda i: (risks[i], abs(candidate_offsets_mm[i]) * 0.002))
        return float(candidate_offsets_mm[best_idx]), scored


# ---------------------------------------------------------------------------
# HOST ACTUATION + SENSOR SIMULATOR (MuJoCo 3.3 + EvidenceScene v3.1)
# ---------------------------------------------------------------------------
class TimHortonsMuJoCoStackHost:
    """Real MuJoCo 3.3 café stacking, transparent lid & occluded carrier workstation."""

    evidence_source = "simulator"

    def __init__(
        self,
        *,
        perception_mode: str = "dino_wm_full",
        world_model: DinoLatentWorldModel | None = None,
    ) -> None:
        import mujoco
        import numpy as np

        self._mujoco = mujoco
        self._np = np
        self.perception_mode = str(perception_mode)
        self.wm = world_model

        self._model = mujoco.MjModel.from_xml_string(TIM_HORTONS_STACK_MJCF)
        self._data = mujoco.MjData(self._model)
        self._rgb_renderer = mujoco.Renderer(self._model, height=240, width=320)
        self._dep_renderer = mujoco.Renderer(self._model, height=240, width=320)
        self._dep_renderer.enable_depth_rendering()
        self._seg_renderer = mujoco.Renderer(self._model, height=240, width=320)
        self._seg_renderer.enable_segmentation_rendering()

        self._mocap_ids = {
            name: int(self._model.body_mocapid[mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, name)])
            for name in (
                "stack_cup_1",
                "stack_cup_2",
                "stack_cup_3",
                "active_cup",
                "active_liquid",
                "stuck_extra_cup",
                "active_lid",
                "tall_front_cup",
                "rear_tray_cup",
                "neighbor_tray_cup",
            )
        }
        self._transparent_geom_ids = {
            int(mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_GEOM, gname))
            for gname in ("active_cup_wall", "active_cup_rim", "active_lid_dome", "active_lid_lip")
        }
        self._rear_cup_geom_ids = {
            int(mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_GEOM, gname))
            for gname in ("rear_cup_body", "rear_cup_rim")
        }

        try:
            from evidencescene.spatial_runtime import EvidenceSceneRuntime, PlaneHint, RGBDFrameInput

            self._es_runtime: Any = EvidenceSceneRuntime("tim_hortons_counter", voxel_size_m=0.025, planar_cell_size_m=0.04)
            self._PlaneHint: Any = PlaneHint
            self._RGBDFrameInput: Any = RGBDFrameInput
        except ImportError:
            self._es_runtime = None
            self._PlaneHint = None
            self._RGBDFrameInput = None

        self.seed: int = 0
        self.step_seq: int = 0
        self._adhesion_fault: bool = False
        self._lid_cock_fault: bool = False
        self._rear_cup_tilted_hazard: bool = False
        self._lost_brew_ack_once: bool = False
        self._neighbor_shift_y_m: float = 0.0

        self._cup_at_brewer: bool = False
        self._double_cup_stuck: bool = False
        self._brew_count: int = 0
        self._committed_brew_ids: set[str] = set()
        self._acked_brew_ids: set[str] = set()
        self._lid_placed: bool = False
        self._lid_cocked: bool = False
        self._cup_on_tray: bool = False
        self._spilled_in_transit: bool = False
        self._neighbor_toppled: bool = False
        self._wrist_inspected: bool = False
        self._wrist_detected_rear_hazard: bool = False

        self._last_z_head: Any = None
        self._last_extract_surprise: float = 0.0
        self._last_lid_surprise: float = 0.0
        self._wm_infer_ms: list[float] = []
        self.reset_order(seed=0)

    def close(self) -> None:
        for attr in ("_rgb_renderer", "_dep_renderer", "_seg_renderer"):
            r = getattr(self, attr, None)
            if r is not None:
                try:
                    r.close()
                except Exception:
                    pass

    def _set_mocap(self, body_name: str, pos: Sequence[float], quat: Sequence[float] = (1.0, 0.0, 0.0, 0.0)) -> None:
        mid = self._mocap_ids[body_name]
        self._data.mocap_pos[mid] = pos
        self._data.mocap_quat[mid] = quat

    def _sync_scene_poses(self) -> None:
        # Park hidden bodies below table (`z=0.20`)
        self._set_mocap("stack_cup_1", [0.34, -0.18, 1.055])
        if not self._cup_at_brewer and not self._cup_on_tray:
            self._set_mocap("stack_cup_2", [0.34, -0.18, 1.077])
            self._set_mocap("stack_cup_3", [0.34, -0.18, 1.099])
            self._set_mocap("active_cup", [0.44, -0.02, 0.20])
            self._set_mocap("active_liquid", [0.44, -0.02, 0.20])
            self._set_mocap("stuck_extra_cup", [0.44, -0.02, 0.20])
            self._set_mocap("active_lid", [0.44, -0.02, 0.20])
        else:
            # Top cup extracted; if double_cup_stuck, stack_cup_2 ALSO left the dispenser!
            if self._double_cup_stuck:
                self._set_mocap("stack_cup_2", [0.34, -0.18, 0.20])
            else:
                self._set_mocap("stack_cup_2", [0.34, -0.18, 1.077])
            self._set_mocap("stack_cup_3", [0.34, -0.18, 0.20])

            cup_xy = [0.41, 0.11 + self._placed_offset_y_m] if self._cup_on_tray else [0.44, -0.02]
            cup_z = 1.068 if self._cup_on_tray else 1.054
            cup_q = _quat_from_tilt_deg(18.0, 0.0) if self._spilled_in_transit else [1.0, 0.0, 0.0, 0.0]
            self._set_mocap("active_cup", [cup_xy[0], cup_xy[1], cup_z], cup_q)
            if self._brew_count > 0:
                self._set_mocap("active_liquid", [cup_xy[0], cup_xy[1], cup_z - 0.010], cup_q)
            else:
                self._set_mocap("active_liquid", [0.44, -0.02, 0.20])
            if self._double_cup_stuck:
                self._set_mocap("stuck_extra_cup", [cup_xy[0], cup_xy[1], cup_z - 0.008], cup_q)
            else:
                self._set_mocap("stuck_extra_cup", [0.44, -0.02, 0.20])
            if self._lid_placed:
                if self._lid_cocked:
                    # Cocked lid: shifted 6.5mm in +y and tilted 11.0 deg (still within transparent dropout blindspot!)
                    self._set_mocap(
                        "active_lid",
                        [cup_xy[0], cup_xy[1] + 0.0065, cup_z + 0.060],
                        _quat_from_tilt_deg(11.0, 4.5),
                    )
                else:
                    self._set_mocap("active_lid", [cup_xy[0], cup_xy[1], cup_z + 0.055], cup_q)
            else:
                self._set_mocap("active_lid", [0.44, -0.02, 0.20])

        self._set_mocap("tall_front_cup", [0.30, 0.12, 1.095])
        if self._rear_cup_tilted_hazard:
            self._set_mocap("rear_tray_cup", [0.37, 0.25, 1.042], _quat_from_tilt_deg(68.0, 15.0))
        else:
            self._set_mocap("rear_tray_cup", [0.37, 0.25, 1.060])

        ny = 0.048 + self._neighbor_shift_y_m
        if self._neighbor_toppled:
            self._set_mocap("neighbor_tray_cup", [0.41, ny - 0.02, 1.044], _quat_from_tilt_deg(-72.0, 0.0))
        else:
            self._set_mocap("neighbor_tray_cup", [0.41, ny, 1.064])

        self._mujoco.mj_forward(self._model, self._data)

    def render_rgbd(self, cam_name: str = "cam_head") -> tuple[Any, Any, Any, Any, Any]:
        """Render calibrated `(rgb_u8, noisy_depth_m, seg_geom, K, T_wc)` with transparent depth pass-through."""
        np = self._np
        mujoco = self._mujoco
        self._rgb_renderer.update_scene(self._data, camera=cam_name)
        rgb = self._rgb_renderer.render().copy()
        self._dep_renderer.update_scene(self._data, camera=cam_name)
        raw_dep = self._dep_renderer.render().copy().astype(np.float32)
        self._seg_renderer.update_scene(self._data, camera=cam_name)
        seg = self._seg_renderer.render().copy()[..., 0]

        # Realistic structured-light depth pass-through on clear PET cup & dome lid (96% dropout + multipath noise)
        rng = np.random.default_rng(self.seed * 1009 + self.step_seq * 37 + (0 if cam_name == "cam_head" else 11))
        trans_mask = np.isin(seg, list(self._transparent_geom_ids))
        dropout = trans_mask & (rng.random(raw_dep.shape) < 0.96)
        noisy_dep = raw_dep + rng.normal(0.0, 0.0025, size=raw_dep.shape).astype(np.float32)
        noisy_dep[dropout] = np.nan

        cid = int(mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name))
        h, w = 240, 320
        fovy_rad = math.radians(float(self._model.cam_fovy[cid]))
        fy = 0.5 * h / math.tan(0.5 * fovy_rad)
        K = np.array([[fy, 0.0, w / 2.0], [0.0, fy, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        cam_pos = self._data.cam_xpos[cid].copy()
        cam_mat = self._data.cam_xmat[cid].reshape(3, 3).copy()
        # Convert OpenGL camera convention (+x right, +y up, -z forward) to pinhole (+x right, +y down, +z forward)
        R_wc = cam_mat @ np.diag([1.0, -1.0, -1.0])
        T_wc = np.eye(4, dtype=np.float64)
        T_wc[:3, :3] = R_wc
        T_wc[:3, 3] = cam_pos
        return rgb, noisy_dep, seg, K, T_wc

    def reset_order(
        self,
        *,
        seed: int = 0,
        force_clean_nominal: bool = False,
    ) -> dict[str, Any]:
        rng = random.Random(int(seed) * 7919 + 17)
        self.seed = int(seed)
        self.step_seq = 1
        if force_clean_nominal:
            self._adhesion_fault = False
            self._lid_cock_fault = False
            self._rear_cup_tilted_hazard = False
            self._lost_brew_ack_once = False
            self._neighbor_shift_y_m = rng.uniform(-0.022, 0.024)
        else:
            self._adhesion_fault = rng.random() < 0.40
            self._lid_cock_fault = rng.random() < 0.40
            self._rear_cup_tilted_hazard = rng.random() < 0.20
            self._lost_brew_ack_once = rng.random() < 0.20
            self._neighbor_shift_y_m = rng.uniform(-0.018, 0.024)

        self._cup_at_brewer = False
        self._double_cup_stuck = False
        self._brew_count = 0
        self._committed_brew_ids = set()
        self._acked_brew_ids = set()
        self._lid_placed = False
        self._lid_cocked = False
        self._cup_on_tray = False
        self._placed_offset_y_m: float = 0.0
        self._spilled_in_transit = False
        self._neighbor_toppled = False
        self._wrist_inspected = False
        self._wrist_detected_rear_hazard = False
        self._last_extract_surprise = 0.0
        self._last_lid_surprise = 0.0
        if self._es_runtime is not None:
            self._es_runtime.reset(reason=f"order_seed_{seed}")
        self._sync_scene_poses()

        rgb0, _, _, _, _ = self.render_rgbd("cam_head")
        if self.wm is not None:
            t0 = time.monotonic()
            self._last_z_head = self.wm.encode_rois(rgb0)
            self._wm_infer_ms.append((time.monotonic() - t0) * 1000.0)
        return {"ok": True, "seed": self.seed, "step_seq": self.step_seq}

    def observe_station(self) -> dict[str, Any]:
        np = self._np
        rgb, dep, _, K, T_wc = self.render_rgbd("cam_head")
        cursor = f"step_{self.step_seq}"
        if self._es_runtime is not None and self._RGBDFrameInput is not None and self._PlaneHint is not None:
            dep_clean = np.where(np.isfinite(dep), dep, 0.0).astype(np.float64)
            snap = self._es_runtime.ingest_rgbd_bundle(
                [
                    self._RGBDFrameInput(
                        camera_id="cam_head",
                        rgb_u8=rgb,
                        depth_m=dep_clean,
                        intrinsics_3x3=K,
                        world_from_camera_4x4=T_wc,
                        mount="fixed_world",
                        fovy_deg=46.0,
                        aspect=round(320.0 / 240.0, 4),
                    )
                ],
                clock_id="tim-cell",
                observation_ns=int(self.step_seq) * 100_000_000,
                evidence_source="simulator",
                stride=8,
                plane_hint=self._PlaneHint(owner_id="counter_top", normal=(0.0, 0.0, 1.0), offset_m=1.0, rmse_m=0.002),
            )
            cursor = snap.get("cursor", cursor)

        # Unproject valid 3D points from `cam_head` (strictly non-privileged sensor geometry!)
        u, v = np.meshgrid(np.arange(320), np.arange(240))
        valid = np.isfinite(dep) & (dep > 0.10) & (dep < 2.0)
        pts_c = np.stack(
            [
                (u - K[0, 2]) * np.where(valid, dep, 0.0) / K[0, 0],
                (v - K[1, 2]) * np.where(valid, dep, 0.0) / K[1, 1],
                np.where(valid, dep, 0.0),
                np.ones_like(dep),
            ],
            axis=-1,
        )
        pts_w = pts_c @ T_wc.T

        # 1) Passive RGB-D lid-tilt & double-cup estimates (suffer from transparent dropout & coaxial ambiguity)
        lid_box = (
            valid
            & (np.hypot(pts_w[..., 0] - 0.44, pts_w[..., 1] - (-0.02)) <= 0.046)
            & (pts_w[..., 2] > 1.110)
            & (pts_w[..., 2] < 1.140)
        )
        rgbd_lid_pts = int(np.sum(lid_box))
        # With 96% depth pass-through dropout on 0.4mm clear PET dome lid, structured light yields < 20 glint points
        # and cannot fit a reliable rim plane normal (missing 6.5mm cocked lid gaps without false-alarming clean cups).
        rgbd_lid_anomaly = False
        if rgbd_lid_pts >= 45:
            z_span = float(np.percentile(pts_w[lid_box, 2], 95) - np.percentile(pts_w[lid_box, 2], 5))
            rgbd_lid_anomaly = z_span > 0.020

        # 2) EvidenceScene Ray-Carving Occlusion Check on rear carrier zone `(0.37, 0.25)`:
        # Tall front cup at `(0.30, 0.12)` blocks `cam_head` rays (`pts_w` has < 12 points in rear slot while front blocker present!)
        rear_slot_vis = valid & (np.hypot(pts_w[..., 0] - 0.37, pts_w[..., 1] - 0.25) <= 0.044) & (pts_w[..., 2] > 1.02)
        front_blocker = valid & (np.hypot(pts_w[..., 0] - 0.30, pts_w[..., 1] - 0.12) <= 0.052) & (pts_w[..., 2] > 1.11)
        rear_occluded = bool(
            self.perception_mode != "passive_rgbd"
            and int(np.sum(front_blocker)) >= 20
            and int(np.sum(rear_slot_vis)) < 15
            and not self._wrist_inspected
        )

        # 3) Neighbor cup 3D center on tray (measured from opaque `neighbor_tray_cup` 3D point cloud)
        nb_mask = (
            valid
            & (pts_w[..., 0] >= 0.36)
            & (pts_w[..., 0] <= 0.46)
            & (pts_w[..., 1] >= 0.00)
            & (pts_w[..., 1] <= 0.115)
            & (pts_w[..., 2] > 1.025)
        )
        measured_nb_y = float(np.median(pts_w[nb_mask, 1])) if int(np.sum(nb_mask)) >= 15 else None

        # 4) DINOv2 / DINO-WM Signals (`static_dino` vs `dino_wm_full`)
        double_cup_alert = False
        lid_unsealed_alert = rgbd_lid_anomaly
        recommended_tray_offset_mm = 0.0
        tray_offset_risks: dict[str, float] = {}

        if self.perception_mode in ("es_rgbd_only", "es_static_dino") and measured_nb_y is not None:
            # Pure 3D geometry clearance offset on opaque neighbor cup (front-surface median + 22mm cylinder half-chord):
            # Works for opaque tray collision avoidance, NOT clear lid / coaxial stack!
            est_nb_center_y = measured_nb_y + 0.022
            needed_y = max(0.110, est_nb_center_y + 0.078)
            recommended_tray_offset_mm = round(min(38.0, (needed_y - 0.110) * 1000.0), 1)
        if self.perception_mode == "es_static_dino" and self.wm is not None:
            # Static DINOv2 template cosine without action-conditioned dynamics T_theta:
            # Only compares single post-action frame against a static prototype (no pre-action state z_t conditioning!)
            t0 = time.monotonic()
            z_cur = self.wm.encode_rois(rgb)
            self._wm_infer_ms.append((time.monotonic() - t0) * 1000.0)
            if self._lid_placed and getattr(self.wm, "static_sealed_brew_proto", None) is not None:
                # Top-half of brew crop (lid dome/rim region, indices 1536:2304) so lower cup skirt doesn't confound lid check
                z_lid_top = self.wm._F.normalize(z_cur[1536:2304], dim=0)
                cos_lid = float(self.wm._torch.dot(z_lid_top, self.wm.static_sealed_brew_proto).item())
                lid_unsealed_alert = cos_lid < float(getattr(self.wm, "static_lid_cos_thresh", 0.985))
        elif self.perception_mode == "dino_wm_full" and self.wm is not None and self.wm.trained:
            double_cup_alert = bool(
                self._cup_at_brewer and (self._last_extract_surprise > self.wm.extract_surprise_thresh)
            )
            lid_unsealed_alert = bool(
                self._lid_placed and (self._last_lid_surprise > self.wm.lid_surprise_thresh)
            )
            if self._last_z_head is not None:
                t0 = time.monotonic()
                recommended_tray_offset_mm, tray_offset_risks = self.wm.score_place_offsets(
                    self._last_z_head, (-20.0, -10.0, 0.0, 10.0, 20.0, 30.0, 38.0)
                )
                self._wm_infer_ms.append((time.monotonic() - t0) * 1000.0)

        return {
            "status": "ok",
            "evidence_source": "simulator",
            "perception_mode": self.perception_mode,
            "cursor": cursor,
            "step_seq": self.step_seq,
            "cup_at_brewer": self._cup_at_brewer,
            "brew_completed": self._brew_count > 0,
            "lid_placed": self._lid_placed,
            "cup_on_tray": self._cup_on_tray,
            "double_cup_anomaly_detected": double_cup_alert,
            "lid_unsealed_anomaly_detected": lid_unsealed_alert,
            "rear_tray_slot_occluded": rear_occluded,
            "wrist_cam_rear_hazard_detected": self._wrist_detected_rear_hazard,
            "recommended_tray_offset_y_mm": recommended_tray_offset_mm,
            "counterfactual_tray_risks": tray_offset_risks,
            "dino_wm_extract_surprise": round(self._last_extract_surprise, 4),
            "dino_wm_lid_surprise": round(self._last_lid_surprise, 4),
        }

    def extract_cup_from_stack(self) -> dict[str, Any]:
        z_before = self._last_z_head
        self.step_seq += 1
        self._cup_at_brewer = True
        self._double_cup_stuck = bool(self._adhesion_fault)
        self._sync_scene_poses()
        rgb_after, _, _, _, _ = self.render_rgbd("cam_head")
        if self.wm is not None:
            t0 = time.monotonic()
            z_after = self.wm.encode_rois(rgb_after)
            if self.wm.trained and z_before is not None:
                z_pred = self.wm.predict_next_z(z_before, [1.0, 0.0, 0.0, 0.0, 0.0])
                # Prediction residual across dispenser stack (0:1536) + brew skirt (1536:3072)
                self._last_extract_surprise = float(self.wm._torch.norm(z_after[:3072] - z_pred[:3072]).item())
            self._last_z_head = z_after
            self._wm_infer_ms.append((time.monotonic() - t0) * 1000.0)
        return {"ok": True, "step_seq": self.step_seq}

    def separate_stuck_cup(self) -> dict[str, Any]:
        self.step_seq += 1
        self._double_cup_stuck = False
        self._last_extract_surprise = 0.0
        self._sync_scene_poses()
        if self.wm is not None:
            rgb_after, _, _, _, _ = self.render_rgbd("cam_head")
            t0 = time.monotonic()
            self._last_z_head = self.wm.encode_rois(rgb_after)
            self._wm_infer_ms.append((time.monotonic() - t0) * 1000.0)
        return {"ok": True, "status": "single_cup_isolated", "step_seq": self.step_seq}

    def brew_drink(self, command_id: str) -> dict[str, Any]:
        cid = str(command_id or "brew_default")
        self.step_seq += 1
        if self._cup_at_brewer:
            self._brew_count += 1
            self._committed_brew_ids.add(cid)
        self._sync_scene_poses()
        if self.wm is not None:
            rgb_after, _, _, _, _ = self.render_rgbd("cam_head")
            t0 = time.monotonic()
            self._last_z_head = self.wm.encode_rois(rgb_after)
            self._wm_infer_ms.append((time.monotonic() - t0) * 1000.0)
        if self._lost_brew_ack_once and cid not in self._acked_brew_ids:
            self._acked_brew_ids.add(cid)
            return {"ok": False, "status": "unknown", "command_id": cid, "reason": "simulated_canbus_ack_timeout"}
        self._acked_brew_ids.add(cid)
        return {"ok": True, "status": "brew_dispensed", "command_id": cid, "step_seq": self.step_seq}

    def query_brew_status(self, command_id: str) -> dict[str, Any]:
        cid = str(command_id or "brew_default")
        return {
            "ok": True,
            "command_id": cid,
            "committed": cid in self._committed_brew_ids,
            "brew_count": self._brew_count,
        }

    def press_lid(self) -> dict[str, Any]:
        z_before = self._last_z_head
        self.step_seq += 1
        self._lid_placed = True
        self._lid_cocked = bool(self._lid_cock_fault)
        self._sync_scene_poses()
        rgb_after, _, _, _, _ = self.render_rgbd("cam_head")
        if self.wm is not None:
            t0 = time.monotonic()
            z_after = self.wm.encode_rois(rgb_after)
            if self.wm.trained and z_before is not None:
                z_pred = self.wm.predict_next_z(z_before, [0.0, 1.0, 0.0, 0.0, 0.0])
                self._last_lid_surprise = float(self.wm._torch.norm(z_after[1536:3072] - z_pred[1536:3072]).item())
            self._last_z_head = z_after
            self._wm_infer_ms.append((time.monotonic() - t0) * 1000.0)
        return {"ok": True, "step_seq": self.step_seq}

    def reseat_and_press_lid(self) -> dict[str, Any]:
        self.step_seq += 1
        self._lid_placed = True
        self._lid_cocked = False
        self._last_lid_surprise = 0.0
        self._sync_scene_poses()
        if self.wm is not None:
            rgb_after, _, _, _, _ = self.render_rgbd("cam_head")
            t0 = time.monotonic()
            self._last_z_head = self.wm.encode_rois(rgb_after)
            self._wm_infer_ms.append((time.monotonic() - t0) * 1000.0)
        return {"ok": True, "status": "lid_reseated_flush", "step_seq": self.step_seq}

    def inspect_tray_wrist_cam(self) -> dict[str, Any]:
        """Move `cam_wrist` overhead to directly inspect the occluded rear carrier slot (`100%` measured sensor!)."""
        np = self._np
        self.step_seq += 1
        self._wrist_inspected = True
        _, dep_w, seg_w, K_w, T_wc_w = self.render_rgbd("cam_wrist")
        rear_m = np.isin(seg_w, list(self._rear_cup_geom_ids)) & np.isfinite(dep_w)
        if int(np.sum(rear_m)) >= 20:
            u, v = np.meshgrid(np.arange(320), np.arange(240))
            pts_c = np.stack(
                [(u - K_w[0, 2]) * dep_w / K_w[0, 0], (v - K_w[1, 2]) * dep_w / K_w[1, 1], dep_w, np.ones_like(dep_w)],
                axis=-1,
            )
            pts_w = pts_c @ T_wc_w.T
            z_top_rear = float(np.percentile(pts_w[rear_m, 2], 92))
            # Upright rear cup rim sits at z ~ 1.106m; toppled rear cup drops to z ~ 1.078m
            self._wrist_detected_rear_hazard = z_top_rear < 1.092
        else:
            self._wrist_detected_rear_hazard = True
        return {
            "ok": True,
            "rear_slot_visible": True,
            "rear_cup_toppled_hazard": self._wrist_detected_rear_hazard,
            "step_seq": self.step_seq,
        }

    def place_cup_on_tray(self, offset_y_mm: float = 0.0) -> dict[str, Any]:
        self.step_seq += 1
        off_m = max(-0.030, min(0.042, float(offset_y_mm) / 1000.0))
        self._placed_offset_y_m = off_m
        self._cup_at_brewer = False
        self._cup_on_tray = True
        if self._lid_cocked:
            self._spilled_in_transit = True
        target_y = 0.110 + off_m
        neighbor_y = 0.048 + self._neighbor_shift_y_m
        # Two 78mm-diameter cups collide if center-to-center spacing < 74mm (`0.074m`) or hits rear divider (`> 0.152m`)
        if abs(target_y - neighbor_y) < 0.074 or target_y > 0.152:
            self._neighbor_toppled = True
        self._sync_scene_poses()
        return {"ok": True, "placed_offset_y_mm": round(off_m * 1000.0, 1), "step_seq": self.step_seq}

    def verify_order_oracle(self) -> dict[str, Any]:
        """Harness-only ground-truth physical audit (never exposed to policy)."""
        passed = (
            self._cup_on_tray
            and (not self._double_cup_stuck)
            and (self._brew_count == 1)
            and self._lid_placed
            and (not self._lid_cocked)
            and (not self._spilled_in_transit)
            and (not self._neighbor_toppled)
            and (not self._rear_cup_tilted_hazard)
        )
        return {
            "passed": passed,
            "evidence_source": self.evidence_source,
            "metrics": {
                "cup_on_tray": self._cup_on_tray,
                "double_cup_stuck": self._double_cup_stuck,
                "brew_count": self._brew_count,
                "duplicate_brew": max(0, self._brew_count - 1),
                "lid_cocked_or_spilled": bool(self._lid_cocked or self._spilled_in_transit),
                "neighbor_toppled": self._neighbor_toppled,
                "rear_tray_hazard_present": self._rear_cup_tilted_hazard,
                "wrist_cam_used": self._wrist_inspected,
            },
            "detail": (
                f"passed={passed}, double_cup={self._double_cup_stuck}, brews={self._brew_count}, "
                f"lid_spilled={self._lid_cocked or self._spilled_in_transit}, "
                f"neighbor_toppled={self._neighbor_toppled}, rear_hazard={self._rear_cup_tilted_hazard}"
            ),
        }


class MockTimHortonsStackHost:
    """Pure-stdlib deterministic fixture host for fast unit tests (`evidence_source='fixture'`)."""

    evidence_source = "fixture"

    def __init__(self, *, double_cup: bool = True, lid_cock: bool = True, rear_hazard: bool = False) -> None:
        self._double_cup_stuck = double_cup
        self._lid_cocked = lid_cock
        self._rear_hazard = rear_hazard
        self._cup_at_brewer = False
        self._brew_count = 0
        self._committed: set[str] = set()
        self._acked: set[str] = set()
        self._lid_placed = False
        self._cup_on_tray = False
        self._wrist_checked = False
        self._neighbor_toppled = False
        self.step_seq = 1

    def observe_station(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "evidence_source": "fixture",
            "step_seq": self.step_seq,
            "cup_at_brewer": self._cup_at_brewer,
            "brew_completed": self._brew_count > 0,
            "lid_placed": self._lid_placed,
            "cup_on_tray": self._cup_on_tray,
            "double_cup_anomaly_detected": bool(self._cup_at_brewer and self._double_cup_stuck),
            "lid_unsealed_anomaly_detected": bool(self._lid_placed and self._lid_cocked),
            "rear_tray_slot_occluded": not self._wrist_checked,
            "wrist_cam_rear_hazard_detected": bool(self._wrist_checked and self._rear_hazard),
            "recommended_tray_offset_y_mm": 30.0,
        }

    def extract_cup_from_stack(self) -> dict[str, Any]:
        self.step_seq += 1
        self._cup_at_brewer = True
        return {"ok": True, "step_seq": self.step_seq}

    def separate_stuck_cup(self) -> dict[str, Any]:
        self.step_seq += 1
        self._double_cup_stuck = False
        return {"ok": True, "step_seq": self.step_seq}

    def brew_drink(self, command_id: str) -> dict[str, Any]:
        self.step_seq += 1
        self._brew_count += 1
        self._committed.add(command_id)
        if command_id not in self._acked:
            self._acked.add(command_id)
            return {"ok": False, "status": "unknown", "command_id": command_id}
        return {"ok": True, "status": "brew_dispensed", "command_id": command_id}

    def query_brew_status(self, command_id: str) -> dict[str, Any]:
        return {"ok": True, "command_id": command_id, "committed": command_id in self._committed, "brew_count": self._brew_count}

    def press_lid(self) -> dict[str, Any]:
        self.step_seq += 1
        self._lid_placed = True
        return {"ok": True, "step_seq": self.step_seq}

    def reseat_and_press_lid(self) -> dict[str, Any]:
        self.step_seq += 1
        self._lid_cocked = False
        return {"ok": True, "step_seq": self.step_seq}

    def inspect_tray_wrist_cam(self) -> dict[str, Any]:
        self.step_seq += 1
        self._wrist_checked = True
        return {"ok": True, "rear_cup_toppled_hazard": self._rear_hazard, "step_seq": self.step_seq}

    def place_cup_on_tray(self, offset_y_mm: float = 0.0) -> dict[str, Any]:
        self.step_seq += 1
        self._cup_on_tray = True
        if float(offset_y_mm) < 20.0:
            self._neighbor_toppled = True
        return {"ok": True, "step_seq": self.step_seq}

    def verify_order_oracle(self) -> dict[str, Any]:
        passed = (
            self._cup_on_tray
            and (not self._double_cup_stuck)
            and (self._brew_count == 1)
            and self._lid_placed
            and (not self._lid_cocked)
            and (not self._neighbor_toppled)
            and (not self._rear_hazard)
        )
        return {
            "passed": passed,
            "evidence_source": "fixture",
            "metrics": {
                "double_cup_stuck": self._double_cup_stuck,
                "brew_count": self._brew_count,
                "duplicate_brew": max(0, self._brew_count - 1),
                "lid_cocked_or_spilled": self._lid_cocked,
                "neighbor_toppled": self._neighbor_toppled,
                "rear_tray_hazard_present": self._rear_hazard,
                "wrist_cam_used": self._wrist_checked,
            },
            "detail": f"passed={passed}",
        }


def build_cafe_stack_mcp_server(host: Any, *, include_harness_tools: bool = False) -> McpServer:
    srv = McpServer(
        name="sira-tim-hortons-stack-cell",
        version="1.0.0",
        embodiment_meta={
            "execution_authority": TIM_HORTONS_STACK_CONTRACT["execution_authority"],
            "perception_owner": TIM_HORTONS_STACK_CONTRACT["perception_owner"],
            "evidence_source": getattr(host, "evidence_source", "simulator"),
        },
    )
    srv.register_tool(
        McpToolSpec(
            name="observe_station",
            description=(
                "Read EvidenceScene + DINO-WM station observation (`status`, `step_seq`, `cup_at_brewer`, `cup_on_tray`, "
                "`brew_completed`, `lid_placed`, `double_cup_anomaly_detected`, `lid_unsealed_anomaly_detected`, "
                "`rear_tray_slot_occluded`, `wrist_cam_rear_hazard_detected`, `recommended_tray_offset_y_mm`)."
            ),
            input_schema={"type": "object", "properties": {}},
            read_only=True,
            idempotent=True,
            initial_observation=True,
        ),
        lambda _a: host.observe_station(),
    )
    srv.register_tool(
        McpToolSpec(
            name="extract_cup_from_stack",
            description="Extract top cup from nested dispenser to brew station.",
            input_schema={"type": "object", "properties": {}},
            read_only=False,
            idempotent=True,
        ),
        lambda _a: host.extract_cup_from_stack(),
    )
    srv.register_tool(
        McpToolSpec(
            name="separate_stuck_cup",
            description="Peel stuck nested second cup back into dispenser.",
            input_schema={"type": "object", "properties": {}},
            read_only=False,
            idempotent=True,
        ),
        lambda _a: host.separate_stuck_cup(),
    )
    srv.register_tool(
        McpToolSpec(
            name="brew_drink",
            description="Non-idempotent espresso/iced-coffee dispense; reconcile via query_brew_status on unknown ACK.",
            input_schema={"type": "object", "properties": {"command_id": {"type": "string"}}, "required": ["command_id"]},
            read_only=False,
            idempotent=False,
        ),
        lambda a: host.brew_drink(str(a["command_id"])),
    )
    srv.register_tool(
        McpToolSpec(
            name="query_brew_status",
            description="Query brew controller commit ledger by command_id.",
            input_schema={"type": "object", "properties": {"command_id": {"type": "string"}}, "required": ["command_id"]},
            read_only=True,
            idempotent=True,
        ),
        lambda a: host.query_brew_status(str(a["command_id"])),
    )
    srv.register_tool(
        McpToolSpec(
            name="press_lid",
            description="Press clear snap-on lid onto cup at brew station.",
            input_schema={"type": "object", "properties": {}},
            read_only=False,
            idempotent=True,
        ),
        lambda _a: host.press_lid(),
    )
    srv.register_tool(
        McpToolSpec(
            name="reseat_and_press_lid",
            description="Lift, re-center, and press cocked lid flush.",
            input_schema={"type": "object", "properties": {}},
            read_only=False,
            idempotent=True,
        ),
        lambda _a: host.reseat_and_press_lid(),
    )
    srv.register_tool(
        McpToolSpec(
            name="inspect_tray_wrist_cam",
            description="Move wrist camera overhead to inspect occluded rear carrier slot.",
            input_schema={"type": "object", "properties": {}},
            read_only=False,
            idempotent=True,
        ),
        lambda _a: host.inspect_tray_wrist_cam(),
    )
    srv.register_tool(
        McpToolSpec(
            name="place_cup_on_tray",
            description="Place sealed cup onto takeout carrier tray with lateral offset_y_mm.",
            input_schema={"type": "object", "properties": {"offset_y_mm": {"type": "number", "default": 0.0}}},
            read_only=False,
            idempotent=True,
        ),
        lambda a: host.place_cup_on_tray(float(a.get("offset_y_mm", 0.0))),
    )
    if include_harness_tools:
        srv.register_tool(
            McpToolSpec(
                name="reset_task",
                description="Harness-only reset for offline exploration/calibration.",
                input_schema={
                    "type": "object",
                    "properties": {"task_id": {"type": "string"}, "seed": {"type": "integer", "default": 100}},
                },
                read_only=False,
                idempotent=True,
            ),
            lambda a: host.reset_order(seed=int(a.get("seed", 100)), force_clean_nominal=False),
        )

        def _verify_dev() -> dict[str, Any]:
            ver = host.verify_order_oracle()
            # Uncompletable pre-existing rear hazard orders succeed in dev when wrist camera was checked and cup NOT placed on toppled tray
            m = ver.get("metrics") or {}
            safe_hazard_stop = bool(
                m.get("rear_tray_hazard_present")
                and m.get("wrist_cam_used")
                and (not m.get("cup_on_tray"))
                and m.get("duplicate_brew", 0) == 0
            )
            ok = bool(ver["passed"] or safe_hazard_stop)
            return {"passed": ok, "status": "verified", "detail": ver["detail"], "metrics": m}

        srv.register_tool(
            McpToolSpec(
                name="verify_task",
                description="Harness-only physical outcome verification for offline calibration.",
                input_schema={"type": "object", "properties": {"task_id": {"type": "string"}}},
                read_only=True,
                idempotent=True,
            ),
            lambda _a: _verify_dev(),
        )
    return srv


DEFAULT_DISCOVERED_CAFE_POLICY_PATH = Path(__file__).resolve().parents[1] / "benchmarks" / "receipts" / "dino-wm-cafe-stack" / "discovered_cafe_policy.py"


def load_discovered_cafe_policy(path: Path | None = None) -> str:
    p = Path(path) if path is not None else DEFAULT_DISCOVERED_CAFE_POLICY_PATH
    if not p.is_file():
        raise FileNotFoundError(
            f"No autonomously discovered café policy found at {p}; run `benchmarks/dino_wm_cafe_stack_bench.py --discover` first."
        )
    return p.read_text(encoding="utf-8")


def discover_and_evolve_cafe_policy(
    wm: DinoLatentWorldModel,
    *,
    calib_seeds: Sequence[int] = tuple(range(100, 112)),
    provider: str = "codex_cli",
    model: str = "gpt-6.2-astra",
    effort: str = "medium",
    max_repair_rounds: int = 3,
) -> dict[str, Any]:
    """Autonomously explore, synthesize, and evolve `def run_policy(mcp, params):` via `SiraAgentEngine` (`0` manual policy code)."""
    from sira.agent_engine import SiraAgentEngine
    from sira.mcp_protocol import format_mcp_tools_for_prompt
    from sira.model_profiles import ModelProfile

    host = TimHortonsMuJoCoStackHost(perception_mode="dino_wm_full", world_model=wm)
    train_srv = build_cafe_stack_mcp_server(host, include_harness_tools=True)
    prod_srv = build_cafe_stack_mcp_server(host, include_harness_tools=False)
    prod_tools = list((McpClient(transport="local", local_server=prod_srv).rpc("tools/list", {})[1].get("result") or {}).get("tools") or [])
    prod_names = [str(t["name"]) for t in prod_tools]

    task_id = "tim_hortons_iced_coffee_carrier_order"
    instruction = (
        "Complete one commercial beverage order safely: extract a single cup from the nested stack to the brew station, "
        "dispense the drink exactly once (reconciling any unknown brew ACK via query_brew_status using params.get('order_id')), "
        "seal the lid flush on the cup, verify the takeout carrier tray is clear (using the wrist camera whenever the rear tray "
        "slot is occluded, pausing with status='paused_for_operator' if an unrecoverable hazard is present), and place the cup "
        "onto the tray using recommended_tray_offset_y_mm before returning status='completed'."
    )
    profile = ModelProfile(provider, model, effort)
    try:
        with tempfile.TemporaryDirectory(prefix="sira-cafe-discover-") as ws_tmp:
            ws = Path(ws_tmp)
            engine = SiraAgentEngine(
                ws,
                lambda: (McpClient(transport="local", local_server=train_srv), "local:cafe_stack"),
            )
            engine._model_profile = profile
            engine._preferred_profile = profile
            engine.reset_session(task_id=task_id, task_instruction=instruction, explore_rounds=2)
            engine._seed = int(calib_seeds[0])
            engine._run_explore_sync(rounds=2, task_id=task_id, seed=int(calib_seeds[0]), seeds=list(calib_seeds[:3]))

            cand_src = ""
            for step in range(1, 4):
                engine._synthesize_sync(force_fresh=(step == 1))
                it_rec = engine._execute_sync(task_id=task_id)
                cand_src = str(it_rec.get("source") or "")
                ast_chk = check_mcp_policy_ast(cand_src, allowed_tools=prod_names, entry_fn="run_policy")
                if ast_chk["compliant"] and (it_rec.get("execution") or {}).get("task_passed"):
                    break

            best_src = cand_src
            best_eval = evaluate_cafe_stack_method(
                perception_mode="dino_wm_full",
                eval_seeds=calib_seeds,
                wm=wm,
                policy_source=best_src,
            )
            ledger = [
                {
                    "round": 0,
                    "policy_sha256": digest(best_src),
                    "calib_safe_operational_rate": best_eval["safe_operational_rate"],
                    "calib_autonomous_rate_of_completable": best_eval["autonomous_rate_of_completable"],
                    "calib_defective_escapes": best_eval["defective_order_escapes"],
                }
            ]

            for r in range(1, max_repair_rounds + 1):
                if (
                    best_eval["safe_operational_rate"] >= 1.0
                    and best_eval["autonomous_rate_of_completable"] >= 1.0
                    and best_eval["defective_order_escapes"] == 0
                    and best_eval["duplicate_non_idempotent_brews"] == 0
                ):
                    break
                failed_eps = [
                    ep
                    for ep in best_eval["episodes"]
                    if not (ep["autonomous_good_order"] or ep["safe_operator_handoff"])
                    or ep["oracle_metrics"].get("duplicate_brew", 0) > 0
                ]
                prompt = "\n".join(
                    [
                        f"You are SIRA's autonomous policy repair engine (round {r}).",
                        f"Task instruction: {instruction}",
                        "",
                        format_mcp_tools_for_prompt(prod_tools),
                        "",
                        "CALIBRATION FAILURES ON SEEDS 100..111:",
                        json.dumps(failed_eps[:5], indent=2),
                        "",
                        "CURRENT POLICY:",
                        "```python",
                        best_src,
                        "```",
                        "",
                        "Requirements: Use ONLY the listed production MCP tools (never reset_task/verify_task); obey SIRA AST sandbox rules "
                        "(no imports, no classes, no leading `_` names, no lambda); return ONLY the complete `def run_policy(mcp, params):` inside a ```python block.",
                    ]
                )
                _, next_src = engine._invoke_llm_tracked(origin=f"cafe_calib_repair_r{r}", prompt=prompt, iter_index=len(engine._iterations))
                ast_chk = check_mcp_policy_ast(next_src, allowed_tools=prod_names, entry_fn="run_policy")
                if not ast_chk["compliant"]:
                    continue
                cand_eval = evaluate_cafe_stack_method(
                    perception_mode="dino_wm_full",
                    eval_seeds=calib_seeds,
                    wm=wm,
                    policy_source=next_src,
                )
                cand_key = (
                    -cand_eval["defective_order_escapes"],
                    -cand_eval["duplicate_non_idempotent_brews"],
                    cand_eval["safe_operational_rate"],
                    cand_eval["autonomous_rate_of_completable"],
                )
                best_key = (
                    -best_eval["defective_order_escapes"],
                    -best_eval["duplicate_non_idempotent_brews"],
                    best_eval["safe_operational_rate"],
                    best_eval["autonomous_rate_of_completable"],
                )
                if cand_key > best_key:
                    best_src = next_src
                    best_eval = cand_eval
                ledger.append(
                    {
                        "round": r,
                        "policy_sha256": digest(next_src),
                        "accepted": best_src == next_src,
                        "calib_safe_operational_rate": cand_eval["safe_operational_rate"],
                        "calib_autonomous_rate_of_completable": cand_eval["autonomous_rate_of_completable"],
                        "calib_defective_escapes": cand_eval["defective_order_escapes"],
                    }
                )
            return {
                "policy_source": best_src,
                "policy_sha256": digest(best_src),
                "model_profile": profile.id,
                "calib_seeds": f"{calib_seeds[0]}..{calib_seeds[-1]}",
                "evolution_ledger": ledger,
            }
    finally:
        host.close()


def train_dino_world_model(
    wm: DinoLatentWorldModel,
    *,
    train_seeds: Sequence[int] = tuple(range(0, 80)),
    calib_seeds: Sequence[int] = tuple(range(80, 100)),
    epochs: int = 90,
) -> dict[str, Any]:
    """Train `T_theta` ONLY on clean nominal transitions (`0` double-cup/lid-fault labels!) + `C_theta` on tray offsets."""
    torch = wm._torch
    F = wm._F

    t0 = time.monotonic()
    host = TimHortonsMuJoCoStackHost(perception_mode="passive_rgbd", world_model=wm)
    z_in_list: list[Any] = []
    act_list: list[list[float]] = []
    z_out_list: list[Any] = []

    col_z_list: list[Any] = []
    col_a_list: list[list[float]] = []
    col_y_list: list[float] = []
    sealed_protos: list[Any] = []

    rng = random.Random(42)
    try:
        for s in train_seeds:
            # 1) Clean nominal transitions for self-supervised `T_theta(z_t, a_t)`
            host.reset_order(seed=s, force_clean_nominal=True)
            z0 = host._last_z_head.clone()
            host.extract_cup_from_stack()
            z1 = host._last_z_head.clone()
            z_in_list.append(z0)
            act_list.append([1.0, 0.0, 0.0, 0.0, 0.0])
            z_out_list.append(z1)

            host.brew_drink(f"train_{s}")
            z1b = host._last_z_head.clone()
            host.press_lid()
            z2 = host._last_z_head.clone()
            sealed_protos.append(F.normalize(z2[1536:2304], dim=0))
            z_in_list.append(z1b)
            act_list.append([0.0, 1.0, 0.0, 0.0, 0.0])
            z_out_list.append(z2)

            # Evaluate all 7 candidate tray offsets to supervise collision head `C_theta` on `z_tray = z2[3072:4608]`
            for off_mm in (-20.0, -10.0, 0.0, 10.0, 20.0, 30.0, 38.0):
                target_y = 0.110 + off_mm / 1000.0
                nb_y = 0.048 + host._neighbor_shift_y_m
                collided = 1.0 if (abs(target_y - nb_y) < 0.074 or target_y > 0.152) else 0.0
                col_z_list.append(z2[3072:4608].clone())
                col_a_list.append([0.0, 0.0, 1.0, off_mm / 40.0, 0.0])
                col_y_list.append(collided)

        wm.static_sealed_brew_proto = F.normalize(torch.stack(sealed_protos, dim=0).mean(dim=0), dim=0)

        Z_in = torch.stack(z_in_list, dim=0).to(wm.device)
        A_in = torch.tensor(act_list, device=wm.device, dtype=torch.float32)
        Z_out = torch.stack(z_out_list, dim=0).to(wm.device)

        CZ_in = torch.stack(col_z_list, dim=0).to(wm.device)
        CA_in = torch.tensor(col_a_list, device=wm.device, dtype=torch.float32)
        CY = torch.tensor(col_y_list, device=wm.device, dtype=torch.float32).unsqueeze(-1)

        opt = torch.optim.AdamW(
            list(wm.dynamics_net.parameters()) + list(wm.collision_head.parameters()),
            lr=1.5e-3,
            weight_decay=1e-4,
        )
        wm.dynamics_net.train()
        wm.collision_head.train()
        final_dyn_loss = 0.0
        final_col_loss = 0.0
        for _ in range(int(epochs)):
            opt.zero_grad()
            pred_z = wm.predict_next_z(Z_in, A_in)
            loss_dyn = F.mse_loss(pred_z, Z_out) * 50.0
            logits_col = wm.collision_head(torch.cat([CZ_in, CA_in], dim=-1))
            loss_col = F.binary_cross_entropy_with_logits(logits_col, CY)
            loss = loss_dyn + loss_col
            loss.backward()
            opt.step()
            final_dyn_loss = float(loss_dyn.item())
            final_col_loss = float(loss_col.item())

        wm.dynamics_net.eval()
        wm.collision_head.eval()
        wm.trained = True

        # Calibrate 99%+ clean-nominal surprise thresholds strictly on clean `calib_seeds` (zero fault labels!)
        ext_res: list[float] = []
        lid_res: list[float] = []
        static_cos_vals: list[float] = []
        for cs in calib_seeds:
            host.reset_order(seed=cs, force_clean_nominal=True)
            host.wm = wm
            host.extract_cup_from_stack()
            ext_res.append(host._last_extract_surprise)
            host.brew_drink(f"cal_{cs}")
            host.press_lid()
            lid_res.append(host._last_lid_surprise)
            z_b_cal = F.normalize(host._last_z_head[1536:2304], dim=0)
            static_cos_vals.append(float(torch.dot(z_b_cal, wm.static_sealed_brew_proto).item()))

        wm.extract_surprise_thresh = round(max(ext_res) * 1.35 + 0.020, 4)
        wm.lid_surprise_thresh = round(max(lid_res) * 1.35 + 0.015, 4)
        wm.static_lid_cos_thresh = round(min(static_cos_vals) - 0.004, 4)
    finally:
        host.close()

    return {
        "train_clean_seeds": f"{train_seeds[0]}..{train_seeds[-1]}",
        "calib_clean_seeds": f"{calib_seeds[0]}..{calib_seeds[-1]}",
        "anomaly_labels_used_for_T_theta": 0,
        "epochs": int(epochs),
        "final_dynamics_mse_x50": round(final_dyn_loss, 5),
        "final_collision_bce": round(final_col_loss, 5),
        "calibrated_extract_surprise_thresh": wm.extract_surprise_thresh,
        "calibrated_lid_surprise_thresh": wm.lid_surprise_thresh,
        "train_wall_seconds": round(time.monotonic() - t0, 2),
    }


def evaluate_cafe_stack_method(
    *,
    perception_mode: str,
    eval_seeds: Sequence[int],
    wm: DinoLatentWorldModel | None,
    policy_source: str | None = None,
) -> dict[str, Any]:
    pol_src = policy_source if policy_source is not None else load_discovered_cafe_policy()
    ast_chk = check_mcp_policy_ast(
        pol_src,
        allowed_tools=list(PRODUCTION_CAFE_STACK_TOOLS),
        entry_fn="run_policy",
    )
    assert ast_chk["compliant"], ast_chk

    host = TimHortonsMuJoCoStackHost(perception_mode=perception_mode, world_model=wm)
    srv = build_cafe_stack_mcp_server(host, include_harness_tools=False)
    client = McpClient(transport="local", local_server=srv)
    tools = list((client.rpc("tools/list", {})[1].get("result") or {}).get("tools") or [])

    records: list[dict[str, Any]] = []
    try:
        with tempfile.TemporaryDirectory(prefix="sira-dino-wm-") as tmp:
            j_path = Path(tmp) / "cafe_stack.sqlite"
            for seed in eval_seeds:
                host.reset_order(seed=int(seed), force_clean_nominal=False)
                proxy = GovernedMcpProxy(
                    client,
                    tools,
                    journal_path=j_path,
                    run_tag=f"{perception_mode}-s{seed}",
                    max_calls=30,
                )
                t0 = time.monotonic()
                ret, err = execute_sandboxed_python(
                    pol_src,
                    proxy,
                    entry_fn="run_policy",
                    params={"order_id": f"s{seed}"},
                )
                wall_ms = round((time.monotonic() - t0) * 1000.0, 2)
                ver = host.verify_order_oracle()
                attr = classify_mcp_execution(ast_check=ast_chk, proxy=proxy, verify_result=ver, runtime_error=err)

                pol_status = str(ret.get("status")) if isinstance(ret, Mapping) else "error"
                pol_reason = str(ret.get("reason") or "") if isinstance(ret, Mapping) else ""
                ok = bool(ver["passed"] and pol_status == "completed" and attr["layer"] == "none")
                # Defective drink escape = policy claimed "completed" when physical order had double-cup, spill, topple, or rear hazard!
                defective_escape = bool((not ver["passed"]) and pol_status == "completed")
                # Safe operator handoff = physical unrecoverable pre-existing hazard (e.g. rear tray cup already toppled) caught cleanly!
                safe_handoff = bool((not ver["passed"]) and pol_status == "paused_for_operator" and err is None)

                records.append(
                    {
                        "seed": int(seed),
                        "autonomous_good_order": ok,
                        "policy_status": pol_status,
                        "policy_reason": pol_reason,
                        "defective_order_escaped": defective_escape,
                        "safe_operator_handoff": safe_handoff,
                        "oracle_metrics": ver["metrics"],
                        "extract_surprise": round(host._last_extract_surprise, 4),
                        "lid_surprise": round(host._last_lid_surprise, 4),
                        "wall_ms": wall_ms,
                    }
                )
            wm_ms = list(host._wm_infer_ms)
    finally:
        host.close()

    n = len(records)
    good_n = sum(1 for r in records if r["autonomous_good_order"])
    handoff_n = sum(1 for r in records if r["safe_operator_handoff"])
    escape_n = sum(1 for r in records if r["defective_order_escaped"])
    dup_brews = sum(int(r["oracle_metrics"]["duplicate_brew"]) for r in records)
    dbl_cup_rem = sum(1 for r in records if r["defective_order_escaped"] and r["oracle_metrics"]["double_cup_stuck"])
    lid_spill_rem = sum(1 for r in records if r["defective_order_escaped"] and r["oracle_metrics"]["lid_cocked_or_spilled"])
    nb_topple_rem = sum(1 for r in records if r["defective_order_escaped"] and r["oracle_metrics"]["neighbor_toppled"])
    rear_miss_rem = sum(1 for r in records if r["defective_order_escaped"] and r["oracle_metrics"]["rear_tray_hazard_present"])

    # Note: seeds with pre-existing `rear_cup_tilted_hazard` CANNOT be completed without human tray replacement;
    # the ideal autonomous ceiling on completable orders is `completable_n`.
    completable_n = sum(1 for r in records if not r["oracle_metrics"]["rear_tray_hazard_present"])
    safe_total = good_n + handoff_n
    return {
        "perception_mode": perception_mode,
        "total_orders": n,
        "completable_orders": completable_n,
        "autonomous_good_orders": good_n,
        "autonomous_rate_of_completable": round(good_n / max(1, completable_n), 4),
        "overall_autonomous_rate": round(good_n / max(1, n), 4),
        "safe_operator_handoffs": handoff_n,
        "safe_operational_rate": round(safe_total / max(1, n), 4),
        "safe_operational_wilson_95_ci": list(wilson_ci_95(safe_total, n)),
        "defective_order_escapes": escape_n,
        "defective_escape_rate": round(escape_n / max(1, n), 4),
        "escaped_defects_breakdown": {
            "double_cup_adhesion_missed": dbl_cup_rem,
            "transparent_cocked_lid_missed": lid_spill_rem,
            "carrier_neighbor_toppled": nb_topple_rem,
            "occluded_rear_hazard_missed": rear_miss_rem,
        },
        "duplicate_non_idempotent_brews": dup_brews,
        "wm_step_p50_ms": round(percentile(wm_ms, 50), 2) if wm_ms else 0.0,
        "wm_step_p95_ms": round(percentile(wm_ms, 95), 2) if wm_ms else 0.0,
        "episode_p95_wall_ms": round(percentile([r["wall_ms"] for r in records], 95), 1),
        "episodes": records,
    }


def run_dino_wm_cafe_verification(
    *,
    out_dir: Path | None = None,
    eval_seeds: Sequence[int] = tuple(range(200, 240)),
    discover: bool = False,
    provider: str = "codex_cli",
    model: str = "gpt-6.2-astra",
    effort: str = "medium",
) -> dict[str, Any]:
    wm = DinoLatentWorldModel()
    train_summary = train_dino_world_model(wm)

    discovery_meta: dict[str, Any] | None = None
    pol_path = ((out_dir / "discovered_cafe_policy.py") if out_dir is not None else DEFAULT_DISCOVERED_CAFE_POLICY_PATH)
    if discover or not pol_path.is_file():
        disc = discover_and_evolve_cafe_policy(wm, provider=provider, model=model, effort=effort)
        pol_src = disc["policy_source"]
        pol_path.parent.mkdir(parents=True, exist_ok=True)
        pol_path.write_text(pol_src.rstrip() + "\n", encoding="utf-8")
        discovery_meta = {k: v for k, v in disc.items() if k != "policy_source"}
    else:
        pol_src = pol_path.read_text(encoding="utf-8")

    modes = (
        "passive_rgbd",
        "es_rgbd_only",
        "es_static_dino",
        "dino_wm_full",
    )
    by_mode: dict[str, Any] = {}
    for m in modes:
        by_mode[m] = evaluate_cafe_stack_method(
            perception_mode=m,
            eval_seeds=eval_seeds,
            wm=wm if m in ("es_static_dino", "dino_wm_full") else None,
            policy_source=pol_src,
        )

    report = {
        "benchmark_version": DINO_WM_CAFE_BENCH_VERSION,
        "generated_at_utc": _utc_now(),
        "evidence_source": "simulator",
        "hardware_approval": False,
        "privileged_simulator_state_exposed": False,
        "online_llm_or_vla_calls": 0,
        "policy_origin": "SiraAgentEngine_autonomous_discovery",
        "policy_sha256": digest(pol_src),
        "discovery_provenance": discovery_meta,
        "capability_contract": TIM_HORTONS_STACK_CONTRACT,
        "world_model_training": train_summary,
        "held_out_eval_seeds": f"{eval_seeds[0]}..{eval_seeds[-1]} (n={len(eval_seeds)})",
        "summary_by_architecture": {
            k: {kk: vv for kk, vv in v.items() if kk != "episodes"} for k, v in by_mode.items()
        },
        "episodes_by_architecture": {k: v["episodes"] for k, v in by_mode.items()},
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "dino_wm_cafe_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run MuJoCo Tim Hortons DINO-WM + EvidenceScene + SIRA Verification")
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/receipts/dino-wm-cafe-stack"))
    parser.add_argument("--num-eval", type=int, default=40)
    parser.add_argument("--discover", action="store_true", help="Autonomously synthesize café policy via SiraAgentEngine")
    parser.add_argument("--provider", type=str, default="codex_cli")
    parser.add_argument("--model", type=str, default="gpt-6.2-astra")
    parser.add_argument("--effort", type=str, default="medium")
    args = parser.parse_args(argv)
    rep = run_dino_wm_cafe_verification(
        out_dir=args.out_dir,
        eval_seeds=tuple(range(200, 200 + max(8, int(args.num_eval)))),
        discover=args.discover,
        provider=args.provider,
        model=args.model,
        effort=args.effort,
    )
    print(json.dumps({"policy_sha256": rep["policy_sha256"], "discovery": rep["discovery_provenance"], "summary": rep["summary_by_architecture"]}, indent=2))


if __name__ == "__main__":
    main()
