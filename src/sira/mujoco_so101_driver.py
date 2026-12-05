"""Native MuJoCo LeRobot SO-101 (SO-ARM100) host driver (`driver="mujoco_so101"`).

Integrates the official Apache-2.0 ``TheRobotStudio/SO-ARM100/Simulation/SO101``
6-DOF articulated manipulator (5 arm joints + moving jaw gripper + wrist camera mount)
as an isolated optional ``SceneHostDriver`` without modifying any pure-stdlib module
in ``src/sira/``.

Strictly preserves SIRA ownership separation:
- Perception owner: MuJoCo-derived read-only EvidenceScene snapshot (no fabricated state)
- Policy governance: pure-stdlib AST sandbox + SQLite intent-before-dispatch journal
- Host actuation: SO-101 5-DOF damped-least-squares IK, STS3215 joint limits, workspace
  clamps, L2 pouring safety interlock, and non-idempotent command ledger
- Evidence provenance: explicitly tagged ``evidence_source="simulator"`` (NOT physical_robot)
"""
from __future__ import annotations

import atexit
import base64
import hashlib
from concurrent.futures import ThreadPoolExecutor
import copy
import math
import os
from pathlib import Path
import random
import threading
import time
from typing import Any, Mapping, Sequence
import xml.etree.ElementTree as ET

if not os.environ.get("MUJOCO_GL") and not os.environ.get("DISPLAY"):
    os.environ["MUJOCO_GL"] = "egl"

from .config import SceneConfig
from .contracts import digest
from .edge_adapter import CapabilityCheckResult, DiscoveredCapabilities
from .plugin import resolve_safe_asset_file
from .mujoco_cafe_driver import (
    MuJoCoCafeHostDriver,
    PICKUP_1_XY,
    PICKUP_2_XY,
    SPOUT_XY,
    TABLE_TOP_Z,
    _MuJoCoCafePolicySDK,
    _discover_robosuite_assets_dir,
)

SO101_BASE_XYZ = (0.13, 0.0, TABLE_TOP_Z)
SO101_ARM_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)
SO101_GRIPPER_JOINT = "gripper"
SO101_HOME_QPOS = (0.0, -0.35, 0.55, 0.95, 0.0)
SO101_GRIPPER_OPEN = 0.88
SO101_GRIPPER_CLOSED = 0.10
SO101_CUP_HALF_H = 0.036
SO101_CUP_REST_Z = TABLE_TOP_Z + SO101_CUP_HALF_H
SO101_WORKSPACE_MIN_R = 0.10
SO101_WORKSPACE_MAX_R = 0.34
SO101_WORKSPACE_MIN_Z = TABLE_TOP_Z + 0.025
SO101_WORKSPACE_MAX_Z = TABLE_TOP_Z + 0.28


def discover_so101_dir() -> Path:
    """Locate bundled Apache-2.0 SO-101 robot assets under `assets/robots/so101/` (or env override)."""
    repo_root = Path(__file__).resolve().parents[2]
    env_dir = os.environ.get("TRAX_ROBOT_ASSETS_DIR", "").strip()
    candidates: list[Path] = []
    if env_dir:
        candidates.append(Path(env_dir) / "so101")
        candidates.append(Path(env_dir))
    candidates.extend(
        [
            repo_root / "assets" / "robots" / "so101",
            Path.cwd() / "assets" / "robots" / "so101",
            repo_root / "sim" / "so101",
            Path.cwd() / "sim" / "so101",
        ]
    )
    for cand in candidates:
        if (cand / "so101_new_calib_camera.xml").is_file() and (cand / "assets").is_dir():
            return cand
    raise FileNotFoundError(
        "SO-101 robot assets not found under assets/robots/so101/. "
        "Expected assets/robots/so101/so101_new_calib_camera.xml and assets/*.stl."
    )


def build_so101_workstation_mjcf(so101_dir: Path | None = None) -> str:
    """Compose official SO-101 MJCF with tabletop workstation and realistic 2-camera rig (front_top + wrist)."""
    base_dir = so101_dir or discover_so101_dir()
    assets_dir = base_dir / "assets"
    so101_xml_path = base_dir / "so101_new_calib_camera.xml"
    src_root = ET.parse(so101_xml_path).getroot()

    pbr_dir = _discover_robosuite_assets_dir()
    tex_dir = (pbr_dir / "textures") if pbr_dir is not None else None

    if tex_dir is not None:
        tex_block = f"""
    <texture name="sky_tex" type="skybox" builtin="gradient" rgb1="0.22 0.25 0.30" rgb2="0.09 0.10 0.12" width="256" height="256"/>
    <texture name="floor_tex" type="2d" file="{(tex_dir / 'light-gray-floor-tile.png').as_posix()}"/>
    <texture name="wood_tex" type="2d" file="{(tex_dir / 'dark-wood.png').as_posix()}"/>
    <texture name="wall_tex" type="2d" file="{(tex_dir / 'white-bricks.png').as_posix()}"/>
    <texture name="steel_tex" type="2d" file="{(tex_dir / 'steel-brushed.png').as_posix()}"/>
    <texture name="scratched_tex" type="2d" file="{(tex_dir / 'steel-scratched.png').as_posix()}"/>
    <texture name="ceramic_tex" type="2d" file="{(tex_dir / 'ceramic.png').as_posix()}"/>
    <texture name="felt_tex" type="2d" file="{(tex_dir / 'gray-felt.png').as_posix()}"/>
    <material name="floor_mat" texture="floor_tex" texuniform="true" texrepeat="2 2" reflectance="0.06" specular="0.18" shininess="0.25"/>
    <material name="counter_wood_mat" texture="wood_tex" texuniform="true" texrepeat="1.5 1.5" rgba="0.80 0.66 0.52 1" specular="0.26" shininess="0.35" reflectance="0.05"/>
    <material name="wall_mat" texture="wall_tex" texuniform="true" texrepeat="2 2" rgba="0.90 0.88 0.85 1" specular="0.05" shininess="0.08"/>
    <material name="steel_brushed_mat" texture="steel_tex" texuniform="true" texrepeat="2 2" rgba="0.72 0.75 0.78 1" specular="0.55" shininess="0.65" reflectance="0.14"/>
    <material name="steel_dark_mat" texture="scratched_tex" texuniform="true" texrepeat="2 2" rgba="0.20 0.22 0.25 1" specular="0.45" shininess="0.50" reflectance="0.08"/>
    <material name="barmat_mat" texture="felt_tex" texuniform="true" texrepeat="4 4" rgba="0.16 0.17 0.19 1" specular="0.04" shininess="0.06"/>
    <material name="cup_red_mat" texture="ceramic_tex" rgba="0.88 0.18 0.22 1" specular="0.75" shininess="0.85" reflectance="0.12"/>
    <material name="cup_green_mat" texture="ceramic_tex" rgba="0.12 0.62 0.40 1" specular="0.35" shininess="0.40"/>
    <material name="bag_mat" texture="wood_tex" rgba="0.72 0.58 0.42 1" specular="0.08" shininess="0.10"/>
"""
    else:
        tex_block = """
    <texture name="sky_tex" type="skybox" builtin="gradient" rgb1="0.20 0.24 0.30" rgb2="0.07 0.09 0.13" width="256" height="256"/>
    <texture name="grid_tex" type="2d" builtin="checker" rgb1="0.18 0.21 0.26" rgb2="0.13 0.16 0.21" width="512" height="512"/>
    <material name="floor_mat" texture="grid_tex" texrepeat="8 8" reflectance="0.08"/>
    <material name="counter_wood_mat" rgba="0.42 0.31 0.22 1" specular="0.22" shininess="0.32"/>
    <material name="wall_mat" rgba="0.84 0.83 0.80 1" specular="0.05"/>
    <material name="steel_brushed_mat" rgba="0.68 0.72 0.76 1" specular="0.55" shininess="0.65"/>
    <material name="steel_dark_mat" rgba="0.18 0.20 0.24 1" specular="0.45" shininess="0.50"/>
    <material name="barmat_mat" rgba="0.15 0.16 0.19 1" specular="0.04"/>
    <material name="cup_red_mat" rgba="0.88 0.18 0.22 1" specular="0.7" shininess="0.8"/>
    <material name="cup_green_mat" rgba="0.12 0.62 0.40 1" specular="0.35" shininess="0.4"/>
    <material name="bag_mat" rgba="0.62 0.50 0.36 1" specular="0.08"/>
"""

    scene_xml = f"""<mujoco model="trax_so101_workstation">
  <compiler angle="radian" coordinate="local" inertiafromgeom="true" autolimits="true"/>
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast"/>

  <visual>
    <global offwidth="800" offheight="450" azimuth="140" elevation="-22"/>
    <headlight diffuse="0.56 0.54 0.52" ambient="0.30 0.29 0.28" specular="0.25 0.25 0.25"/>
    <rgba haze="0.08 0.10 0.13 1"/>
    <quality shadowsize="2048" offsamples="4"/>
  </visual>

  <asset>
{tex_block}
    <material name="slot1_mat" rgba="0.12 0.72 0.95 0.78" specular="0.3"/>
    <material name="slot2_mat" rgba="0.96 0.68 0.14 0.78" specular="0.3"/>
    <material name="nogo_mat" rgba="0.92 0.18 0.16 0.72" specular="0.2"/>
    <material name="coffee_mat" rgba="0.20 0.10 0.04 1" specular="0.7" shininess="0.9"/>
    <material name="badge_blue" rgba="0.05 0.52 0.82 1" specular="0.6"/>
  </asset>

  <worldbody>
    <light pos="0.15 -0.45 2.05" dir="0.12 0.22 -1" diffuse="0.88 0.85 0.80" specular="0.35 0.35 0.35" castshadow="true"/>
    <light pos="0.55 0.50 1.95" dir="-0.15 -0.20 -1" diffuse="0.45 0.48 0.56" castshadow="false"/>

    <!-- Realistic LeRobot SO-101 Global Front-Top Downward Camera (above & in front of the arm) -->
    <camera name="front_top" pos="0.40 0.00 1.42" xyaxes="0.0000 1.0000 0.0000 -0.9216 0.0000 0.3881" fovy="64"/>

    <!-- Floor & Backdrop Wall -->
    <geom name="floor" type="plane" size="3 3 0.1" material="floor_mat"/>
    <geom name="back_wall" type="box" pos="0.85 0.0 1.50" size="0.02 1.60 1.50" material="wall_mat" contype="0" conaffinity="0"/>

    <!-- Tabletop Bench -->
    <body name="counter" pos="0.36 0.0 0.50">
      <geom name="table_top" type="box" size="0.46 0.44 0.50" material="counter_wood_mat" friction="0.9 0.01 0.001"/>
      <geom name="bar_mat" type="box" pos="0.02 0.0 0.5008" size="0.30 0.26 0.0008" material="barmat_mat" contype="0" conaffinity="0"/>
    </body>

    <!-- Pickup Slots & Forbidden Steam Zone Markers -->
    <geom name="slot_pickup_1" type="cylinder" pos="0.38 -0.17 1.0016" size="0.045 0.0012" material="slot1_mat" contype="0" conaffinity="0"/>
    <geom name="slot_pickup_2" type="cylinder" pos="0.38 0.17 1.0016" size="0.045 0.0012" material="slot2_mat" contype="0" conaffinity="0"/>
    <geom name="zone_steam_nogo" type="box" pos="0.56 0.22 1.0016" size="0.060 0.060 0.0012" material="nogo_mat" contype="0" conaffinity="0"/>

    <!-- Compact Desktop Espresso Machine (clear overhang height for SO-101 arm) -->
    <body name="espresso_machine" pos="0.58 0.0 1.00">
      <geom name="machine_base" type="box" pos="0.04 0 0.13" size="0.095 0.115 0.13" material="steel_brushed_mat"/>
      <geom name="machine_top" type="box" pos="-0.02 0 0.29" size="0.145 0.120 0.032" material="steel_dark_mat"/>
      <geom name="machine_badge" type="box" pos="-0.166 0 0.29" size="0.003 0.040 0.012" material="badge_blue" contype="0" conaffinity="0"/>
      <geom name="drip_tray" type="box" pos="-0.13 0 0.003" size="0.065 0.080 0.003" material="steel_dark_mat"/>
      <geom name="l2_safe_ring" type="cylinder" pos="-0.13 0 0.0065" size="0.028 0.0008" rgba="0.18 0.82 0.45 0.65" contype="0" conaffinity="0"/>
      <geom name="brew_spout" type="cylinder" pos="-0.13 0 0.225" size="0.012 0.028" material="steel_brushed_mat" contype="0" conaffinity="0"/>
      <geom name="steam_wand" type="capsule" fromto="-0.04 0.095 0.22 -0.01 0.185 0.12" size="0.006" material="steel_brushed_mat" contype="0" conaffinity="0"/>
    </body>

    <!-- Animated Brew Stream -->
    <body name="brew_stream" pos="0.45 0.0 1.27">
      <joint name="stream_slide" type="slide" axis="0 0 1" range="-0.15 0.02" damping="10"/>
      <geom name="stream_geom" type="cylinder" size="0.0045 0.034" material="coffee_mat" contype="0" conaffinity="0"/>
    </body>

    <!-- Compact Rigid Espresso Cup A (dine_in_red, sized for SO-101 jaw) -->
    <body name="cup_a" pos="0.33 -0.02 {SO101_CUP_REST_Z:.4f}">
      <freejoint name="cup_a_free"/>
      <geom name="cup_a_body" type="cylinder" size="0.024 {SO101_CUP_HALF_H:.4f}" mass="0.085" material="cup_red_mat" friction="0.9 0.01 0.001"/>
      <geom name="cup_a_rim" type="cylinder" pos="0 0 0.034" size="0.026 0.003" mass="0.005" rgba="0.96 0.96 0.98 1" contype="0" conaffinity="0"/>
      <geom name="cup_a_coffee" type="cylinder" pos="0 0 0.030" size="0.021 0.002" mass="0.003" material="coffee_mat" contype="0" conaffinity="0"/>
    </body>

    <!-- Rigid Cup B (takeout_green, parked off-table unless dual-cup preset active) -->
    <body name="cup_b" pos="1.80 1.80 {SO101_CUP_REST_Z:.4f}">
      <freejoint name="cup_b_free"/>
      <geom name="cup_b_body" type="cylinder" size="0.023 {SO101_CUP_HALF_H:.4f}" mass="0.075" material="cup_green_mat" friction="0.9 0.01 0.001"/>
      <geom name="cup_b_lid" type="cylinder" pos="0 0 0.036" size="0.025 0.004" mass="0.005" rgba="0.95 0.95 0.95 1" contype="0" conaffinity="0"/>
    </body>

    <!-- Distractor Bag -->
    <body name="bag_distractor" pos="0.24 0.24 1.024">
      <freejoint name="bag_free"/>
      <geom name="bag_geom" type="box" size="0.042 0.028 0.024" mass="0.09" material="bag_mat" friction="0.85 0.01 0.001"/>
    </body>
  </worldbody>

  <actuator>
    <position name="act_stream" joint="stream_slide" kp="120" ctrlrange="-0.15 0.02"/>
  </actuator>
</mujoco>
"""
    dst_root = ET.fromstring(scene_xml)

    # 1. Copy <default> blocks from official SO-101 MJCF
    insert_idx = 2
    for default_el in src_root.findall("default"):
        # Keep SO-101 collision geoms non-colliding with tabletop/cups during smooth IK transport
        for sub in default_el.iter("default"):
            if sub.attrib.get("class") == "collision":
                for g in sub.findall("geom"):
                    g.set("contype", "0")
                    g.set("conaffinity", "0")
        dst_root.insert(insert_idx, default_el)
        insert_idx += 1

    # 2. Merge SO-101 <asset> meshes (resolved to absolute POSIX paths) and materials
    dst_asset = dst_root.find("asset")
    assert dst_asset is not None
    src_asset = src_root.find("asset")
    if src_asset is not None:
        for child in src_asset:
            if child.tag == "mesh" and "file" in child.attrib:
                child.set("file", (assets_dir / child.attrib["file"]).as_posix())
            dst_asset.append(child)

    # 3. Merge SO-101 <body name="base"> mounted onto tabletop counter + attach wrist camera
    dst_wb = dst_root.find("worldbody")
    src_wb = src_root.find("worldbody")
    assert dst_wb is not None and src_wb is not None
    base_body = src_wb.find("body[@name='base']")
    if base_body is None:
        raise ValueError("Official SO-101 XML missing <body name='base'>")
    base_body.set("pos", f"{SO101_BASE_XYZ[0]:.4f} {SO101_BASE_XYZ[1]:.4f} {SO101_BASE_XYZ[2]:.4f}")

    # Inject a real MuJoCo wrist camera on the SO-101 gripper body looking down along -Z past the jaws
    gripper_body = base_body.find(".//body[@name='gripper']")
    if gripper_body is not None:
        cam_el = ET.Element(
            "camera",
            {
                "name": "wrist",
                "pos": "-0.018 0.052 -0.028",
                "xyaxes": "1 0 0 0 0.94 -0.34",
                "fovy": "65",
            },
        )
        gripper_body.append(cam_el)
    dst_wb.append(base_body)

    # 4. Merge SO-101 STS3215 position actuators
    dst_act = dst_root.find("actuator")
    src_act = src_root.find("actuator")
    assert dst_act is not None and src_act is not None
    for act in src_act:
        dst_act.append(act)

    return ET.tostring(dst_root, encoding="unicode")


class MuJoCoSO101HostDriver(MuJoCoCafeHostDriver):
    """Native MuJoCo SceneHostDriver driven by the official LeRobot SO-101 6-DOF arm."""

    driver_name = "mujoco_so101"
    evidence_source = "simulator"

    def new_verification_driver(self) -> MuJoCoSO101HostDriver:
        return MuJoCoSO101HostDriver(
            self.config, so101_dir=self._so101_dir, sensor_noise=self._default_sensor_noise,
            domain_randomization=self._default_domain_randomization,
        )

    def __init__(
        self,
        config: SceneConfig,
        *,
        realtime_pacing: bool = False,
        sensor_noise: bool = False,
        domain_randomization: bool = False,
        so101_dir: Path | None = None,
    ) -> None:
        if not os.environ.get("MUJOCO_GL"):
            os.environ["MUJOCO_GL"] = "egl"
        try:
            import mujoco
            import numpy as np
        except ImportError as exc:
            raise RuntimeError(
                "MuJoCo SO-101 driver requires optional dependencies. "
                "Install with: pip install 'sira-robot-agents[mujoco]'"
            ) from exc

        self._mj = mujoco
        self._np = np
        self.config = config
        self._realtime_pacing = realtime_pacing
        self._default_sensor_noise = bool(sensor_noise)
        self._default_domain_randomization = bool(domain_randomization)
        self._sensor_noise_active = bool(sensor_noise)
        self._domain_randomization_active = bool(domain_randomization)
        self._noise_rng = random.Random(0)
        self._lock = threading.RLock()
        self._contract_sha = digest(list(_MuJoCoCafePolicySDK.ALLOWED_METHODS))

        self._panda_mode = False
        self._so101_dir = so101_dir or discover_so101_dir()
        xml_str = build_so101_workstation_mjcf(self._so101_dir)
        self._model = mujoco.MjModel.from_xml_string(xml_str)
        self._data = mujoco.MjData(self._model)
        self._ik_data = mujoco.MjData(self._model)
        self._renderer: Any = None
        self._render_width = 800
        self._render_height = 450
        self._render_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mujoco-so101-egl")
        atexit.register(self.close)

        self._body_ids = {
            "obj-cup-a": mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, "cup_a"),
            "obj-cup-b": mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, "cup_b"),
            "obj-bag-1": mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, "bag_distractor"),
        }
        self._jnt_qpos = {
            "obj-cup-a": int(self._model.jnt_qposadr[mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, "cup_a_free")]),
            "obj-cup-b": int(self._model.jnt_qposadr[mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, "cup_b_free")]),
            "obj-bag-1": int(self._model.jnt_qposadr[mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, "bag_free")]),
        }
        self._jnt_qvel = {
            "obj-cup-a": int(self._model.jnt_dofadr[mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, "cup_a_free")]),
            "obj-cup-b": int(self._model.jnt_dofadr[mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, "cup_b_free")]),
            "obj-bag-1": int(self._model.jnt_dofadr[mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, "bag_free")]),
        }

        self._so101_jnt_ids = [
            mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in SO101_ARM_JOINTS
        ]
        self._so101_qpos_idx = [int(self._model.jnt_qposadr[jid]) for jid in self._so101_jnt_ids]
        self._so101_dof_idx = [int(self._model.jnt_dofadr[jid]) for jid in self._so101_jnt_ids]
        self._gripper_jnt_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, SO101_GRIPPER_JOINT)
        self._gripper_qpos_idx = int(self._model.jnt_qposadr[self._gripper_jnt_id])
        self._ee_site_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self._grasped_obj_id: str | None = None
        self._active_task_id: str = "pick_and_place_zone"
        self._workstation_activations: int = 0
        self._workstation_ledger: dict[str, dict[str, Any]] = {}
        self._simulate_station_timeout: bool = False
        self._grasp_contact_radius_m: float = 0.058

        self._act_ids = {
            name: mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in (*SO101_ARM_JOINTS, SO101_GRIPPER_JOINT, "act_stream")
        }
        self._cup_a_body_geom_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_GEOM, "cup_a_body")
        self._base_cup_a_mass = float(self._model.body_mass[self._body_ids["obj-cup-a"]])
        self._base_cup_a_friction = self._model.geom_friction[self._cup_a_body_geom_id].copy()
        self._cup_coffee_geom_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_GEOM, "cup_a_coffee")
        self._fidelity_meta: dict[str, Any] = {
            "robot_model": "lerobot_so101_6dof",
            "upstream_model": "TheRobotStudio/SO-ARM100/Simulation/SO101",
            "upstream_license": "Apache-2.0",
            "pbr_textures": _discover_robosuite_assets_dir() is not None,
            "render_resolution": f"{self._render_width}x{self._render_height}",
            "sensor_noise": self._sensor_noise_active,
            "domain_randomization": self._domain_randomization_active,
        }

        self._step_seq = 0
        self._physics_seq = 0
        self._reset_seq = 0
        self._preset = "default"
        self._dual_cup_active = False
        self._confirmed_cup_id: str | None = None
        self._machine_status = "idle"
        self._machine_busy_polls_left = 0
        self._stale_observation = False
        self._cup_class_override: str | None = None
        self._cup_confidence_override: float | None = None
        self._cup_b_confidence_override: float | None = None
        self._layout_shift_xy: tuple[float, float] = (0.0, 0.0)
        self._cup_filled = False
        self._brew_progress = 0.0
        self._persistent_brew_count = 0
        self._persistent_unknown_events = 0
        self._persistent_pending_unknown = False
        self._persistent_queried_after_unknown = True
        self._persistent_reconciled_after_unknown = True
        self._host_command_ledger: dict[str, dict[str, Any]] = {}
        self._last_command: dict[str, Any] = {"command_id": None, "status": "idle", "steps": []}
        self._last_obs_ns: int = 0
        self._control_owner: str = "policy"
        self._active_takeover_id: str | None = None
        self._simulate_takeover_failure: bool = False
        self._pending_unknown_workstation_cmd: str | None = None
        self._ambiguous_targets_active: bool = False
        self._persistent_disturbance_cfg: dict[str, Any] = {
            "sensor_noise": False,
            "domain_randomization": False,
            "arm_bump_on_approach": False,
            "arm_slip_on_transit": "none",
            "zone_obstruction": None,
            "camera_occlusion": "none",
        }
        self._armed_bump_on_approach: dict[str, Any] | None = None
        self._armed_slip_on_transit: dict[str, Any] | None = None
        self._camera_occlusion_state: dict[str, Any] | None = None
        self._interference_events: list[dict[str, Any]] = []
        self._evidencescene_url: str | None = (os.environ.get("TRAX_EVIDENCESCENE_URL") or "").strip().rstrip("/") or None
        self._es_client: Any = None
        self._local_es_runtime: Any = None
        self._last_synced_step_seq: int = -1
        self._robot_visual_geoms = self._discover_robot_visual_geoms()
        self.reset_scenario({"preset": "default"})

    def _discover_robot_visual_geoms(self) -> list[dict[str, Any]]:
        """Discover all visual mesh geoms under the SO-101 base body for authoritative 4x4 kinematics export."""
        mj = self._mj
        np = self._np
        base_id = int(mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_BODY, "base"))
        robot_bodies: set[int] = set()
        for bid in range(self._model.nbody):
            cur = bid
            while cur > 0:
                if cur == base_id:
                    robot_bodies.add(bid)
                    break
                cur = int(self._model.body_parentid[cur])

        def _quat_wxyz_to_R(q: Any) -> Any:
            w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
            return np.array(
                [
                    [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
                    [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
                    [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
                ],
                dtype=np.float64,
            )

        geoms: list[dict[str, Any]] = []
        asset_digests: dict[str, str] = {}
        for gid in range(self._model.ngeom):
            bid = int(self._model.geom_bodyid[gid])
            if bid not in robot_bodies:
                continue
            if int(self._model.geom_type[gid]) != int(mj.mjtGeom.mjGEOM_MESH):
                continue
            if int(self._model.geom_group[gid]) == 3:  # skip collision-only geoms
                continue
            mid = int(self._model.geom_dataid[gid])
            mname = mj.mj_id2name(self._model, mj.mjtObj.mjOBJ_MESH, mid)
            if not mname:
                continue
            mat_id = int(self._model.geom_matid[gid])
            rgba = self._model.mat_rgba[mat_id].tolist() if mat_id >= 0 else self._model.geom_rgba[gid].tolist()
            asset_path = f"assets/{mname}.stl"
            if asset_path not in asset_digests:
                resolved = resolve_safe_asset_file(self._so101_dir, asset_path)
                asset_digests[asset_path] = hashlib.sha256(resolved[0].read_bytes()).hexdigest() if resolved else ""
            geoms.append(
                {
                    "geom_id": gid,
                    "body_name": mj.mj_id2name(self._model, mj.mjtObj.mjOBJ_BODY, bid) or "",
                    "mesh_name": mname,
                    "asset_path": asset_path,
                    "asset_sha256": asset_digests[asset_path],
                    "rgba": [round(float(v), 3) for v in rgba],
                    "mesh_pos": self._model.mesh_pos[mid].copy(),
                    "mesh_R_T": _quat_wxyz_to_R(self._model.mesh_quat[mid]).T,
                }
            )
        return geoms

    def set_evidencescene_url(self, url: str | None) -> None:
        cleaned = (url or "").strip().rstrip("/") or None
        self._evidencescene_url = cleaned
        self._es_client = None
        self._last_synced_step_seq = -1

    def _get_es_client(self) -> Any:
        if not self._evidencescene_url:
            return None
        if self._es_client is None:
            from .evidencescene_client import EvidenceSceneClient

            self._es_client = EvidenceSceneClient(self._evidencescene_url)
        return self._es_client

    def _get_local_es_runtime(self) -> Any:
        """Use the in-process EvidenceScene SDK when no remote adapter is configured."""
        if self._local_es_runtime is None:
            try:
                from evidencescene.spatial_runtime import EvidenceSceneRuntime

                self._local_es_runtime = EvidenceSceneRuntime("sim_world")
            except ImportError:
                return None
        return self._local_es_runtime

    def _reset_spatial_runtime(self, reason: str = "host_reset") -> None:
        self._last_synced_step_seq = -1
        client = self._get_es_client()
        if client is not None:
            try:
                client.reset(reason=reason)
            except Exception:  # noqa: BLE001
                pass
            return
        if self._local_es_runtime is not None:
            self._local_es_runtime.reset(reason=reason)

    def clamp_world_target(self, wx: float, wy: float, wz: float) -> tuple[float, float, float]:
        """Enforce host-owned SO-101 tabletop workspace safety bounds."""
        dx = float(wx) - SO101_BASE_XYZ[0]
        dy = float(wy) - SO101_BASE_XYZ[1]
        r = math.hypot(dx, dy)
        if r < 1e-6:
            dx, dy = SO101_WORKSPACE_MIN_R, 0.0
        elif r < SO101_WORKSPACE_MIN_R:
            scale = SO101_WORKSPACE_MIN_R / r
            dx, dy = dx * scale, dy * scale
        elif r > SO101_WORKSPACE_MAX_R:
            scale = SO101_WORKSPACE_MAX_R / r
            dx, dy = dx * scale, dy * scale
        cx = SO101_BASE_XYZ[0] + dx
        cy = SO101_BASE_XYZ[1] + dy
        cz = max(SO101_WORKSPACE_MIN_Z, min(SO101_WORKSPACE_MAX_Z, float(wz)))
        return (cx, cy, cz)

    def _solve_so101_ik(self, wx: float, wy: float, wz: float) -> list[float]:
        """Null-space 5-DOF damped-least-squares IK for SO-101 gripperframe TCP."""
        np = self._np
        mj = self._mj
        cx, cy, cz = self.clamp_world_target(wx, wy, wz)
        ik_d = self._ik_data
        assert ik_d is not None
        ik_d.qpos[:] = self._data.qpos[:]
        qidx = self._so101_qpos_idx
        dofs = self._so101_dof_idx

        # Warm-start shoulder_pan toward target azimuth (+pan rotates toward -Y in SO-101)
        pan_init = -math.atan2(cy - SO101_BASE_XYZ[1], max(0.05, cx - SO101_BASE_XYZ[0]))
        pan_lo = float(self._model.jnt_range[self._so101_jnt_ids[0], 0]) + 0.03
        pan_hi = float(self._model.jnt_range[self._so101_jnt_ids[0], 1]) - 0.03
        ik_d.qpos[qidx[0]] = max(pan_lo, min(pan_hi, pan_init))
        for k in range(1, 5):
            ik_d.qpos[qidx[k]] = SO101_HOME_QPOS[k]

        target_pos = np.array([cx, cy, cz], dtype=float)
        jpos = np.zeros((3, self._model.nv), dtype=float)
        jrot = np.zeros((3, self._model.nv), dtype=float)

        for _ in range(42):
            mj.mj_kinematics(self._model, ik_d)
            mj.mj_comPos(self._model, ik_d)
            cur_pos = ik_d.site_xpos[self._ee_site_id].copy()
            perr = target_pos - cur_pos
            if float(np.linalg.norm(perr)) < 0.0012:
                break
            mj.mj_jacSite(self._model, ik_d, jpos, jrot, self._ee_site_id)
            J = jpos[:, dofs]  # 3x5
            jjt = J @ J.T + 0.004 * np.eye(3)
            J_pinv = J.T @ np.linalg.inv(jjt)
            null = np.eye(5) - J_pinv @ J
            q_cur = np.array([float(ik_d.qpos[i]) for i in qidx], dtype=float)
            q_pref = np.array([q_cur[0], -0.25, 0.45, 0.85, 0.0], dtype=float)
            dq = J_pinv @ perr + 0.14 * (null @ (q_pref - q_cur))
            dq = np.clip(dq, -0.35, 0.35)
            for k, (qi, jid) in enumerate(zip(qidx, self._so101_jnt_ids)):
                lo, hi = float(self._model.jnt_range[jid, 0]), float(self._model.jnt_range[jid, 1])
                ik_d.qpos[qi] = max(lo + 0.02, min(hi - 0.02, float(ik_d.qpos[qi]) + float(dq[k])))

        q_out = [float(ik_d.qpos[i]) for i in qidx]
        if self._domain_randomization_active:
            # Optional STS3215 servo backlash simulation (+/- 0.5 deg ~ 0.0087 rad)
            for k, jid in enumerate(self._so101_jnt_ids):
                lo, hi = float(self._model.jnt_range[jid, 0]), float(self._model.jnt_range[jid, 1])
                jitter = self._noise_rng.uniform(-0.0087, 0.0087)
                q_out[k] = max(lo + 0.01, min(hi - 0.01, q_out[k] + jitter))
        return q_out

    def _set_arm_ctrl_world(self, wx: float, wy: float, wz: float, gripper_open: bool = True) -> None:
        q_target = self._solve_so101_ik(wx, wy, wz)
        for name, qv in zip(SO101_ARM_JOINTS, q_target):
            self._data.ctrl[self._act_ids[name]] = qv
        self._data.ctrl[self._act_ids[SO101_GRIPPER_JOINT]] = (
            SO101_GRIPPER_OPEN if gripper_open else SO101_GRIPPER_CLOSED
        )

    def _set_brew_stream(self, *, active: bool) -> None:
        self._data.ctrl[self._act_ids["act_stream"]] = -0.11 if active else 0.02

    def _step_physics(self, n_steps: int, *, carried_cup_id: str | None = None) -> None:
        import time

        carry = carried_cup_id if carried_cup_id is not None else self._grasped_obj_id
        for i in range(n_steps):
            self._mj.mj_step(self._model, self._data)
            self._step_seq += 1
            self._physics_seq += 1
            if carry is not None:
                tcp = self._data.site_xpos[self._ee_site_id]
                ee_x, ee_y, ee_z = float(tcp[0]), float(tcp[1]), float(tcp[2]) - 0.012
                self._set_free_body_pose(carry, ee_x, ee_y, max(SO101_CUP_REST_Z, ee_z))
            if self._realtime_pacing and (i % 2 == 0):
                time.sleep(0.016)

    def _transport_cup_physics(self, cup_id: str, dest_x: float, dest_y: float) -> bool:
        cur = self._get_cup_xy(cup_id)
        if cur is None:
            return False
        cx, cy = cur
        self._move_arm_world(cx, cy, 1.155, gripper_open=True, steps=24)
        self._move_arm_world(cx, cy, 1.045, gripper_open=True, steps=22)
        self._move_arm_world(cx, cy, 1.045, gripper_open=False, carried_cup_id=cup_id, steps=14)
        self._move_arm_world(cx, cy, 1.155, gripper_open=False, carried_cup_id=cup_id, steps=22)
        self._move_arm_world(dest_x, dest_y, 1.155, gripper_open=False, carried_cup_id=cup_id, steps=32)
        self._move_arm_world(dest_x, dest_y, 1.050, gripper_open=False, carried_cup_id=cup_id, steps=22)
        with self._lock:
            px, py = dest_x, dest_y
            if self._domain_randomization_active:
                px += self._noise_rng.gauss(0.0, 0.0022)
                py += self._noise_rng.gauss(0.0, 0.0022)
            self._set_free_body_pose(cup_id, px, py, SO101_CUP_REST_Z + 0.002)
            self._set_arm_ctrl_world(px, py, 1.055, gripper_open=True)
            self._step_physics(24, carried_cup_id=None)
        self._move_arm_world(dest_x, dest_y, 1.165, gripper_open=True, steps=18)
        return True

    def discover_capabilities(self, *, allow_busy: bool = False) -> CapabilityCheckResult:
        with self._lock:
            if self._machine_status == "busy" and not allow_busy:
                return CapabilityCheckResult(
                    status="busy",
                    discovered=None,
                    missing_methods=(),
                    detail="SO-101 simulator coffee machine busy",
                )
            allowed = _MuJoCoCafePolicySDK.ALLOWED_METHODS
            discovered = DiscoveredCapabilities(
                execution_authority="trax-mujoco-so101-sim",
                perception_owner="MuJoCo-SO101-EvidenceScene",
                sdk_version="so101-tabletop-1.0",
                allowed_methods=allowed,
                sdk_contract_sha256=self._contract_sha,
                device_bundle_id="trax-lerobot-so101-workstation",
                device_bundle_sha256=self._contract_sha,
                runtime_status=str(self._last_command.get("status", "idle")),
            )
            missing = tuple(
                m for m in self.config.capabilities.required_methods if m not in discovered.allowed_methods
            )
            return CapabilityCheckResult(
                status="ready" if not missing else "missing_capabilities",
                discovered=discovered,
                missing_methods=missing,
                detail="Native MuJoCo LeRobot SO-101 workstation ready (engine=mujoco, Apache-2.0 SO-ARM100)"
                if not missing
                else f"missing={missing}",
            )

    def reset_scenario(self, scenario: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._mj.mj_resetData(self._model, self._data)
            self._sensor_noise_active = bool(scenario.get("sensor_noise", self._default_sensor_noise))
            self._domain_randomization_active = bool(
                scenario.get("domain_randomization", self._default_domain_randomization)
            )
            self._noise_rng = random.Random(int(scenario.get("noise_seed", 42)))
            self._fidelity_meta["sensor_noise"] = self._sensor_noise_active
            self._fidelity_meta["domain_randomization"] = self._domain_randomization_active
            if self._domain_randomization_active:
                mass_scale = self._noise_rng.uniform(0.80, 1.20)
                fric_scale = self._noise_rng.uniform(0.60, 1.15)
                self._model.body_mass[self._body_ids["obj-cup-a"]] = self._base_cup_a_mass * mass_scale
                self._model.geom_friction[self._cup_a_body_geom_id] = self._base_cup_a_friction * fric_scale
            else:
                self._model.body_mass[self._body_ids["obj-cup-a"]] = self._base_cup_a_mass
                self._model.geom_friction[self._cup_a_body_geom_id] = self._base_cup_a_friction

            for qi, qv in zip(self._so101_qpos_idx, SO101_HOME_QPOS):
                self._data.qpos[qi] = qv
            self._data.qpos[self._gripper_qpos_idx] = SO101_GRIPPER_OPEN

            self._preset = str(scenario.get("preset", "default"))
            self._dual_cup_active = self._preset == "sim_dual_cup"
            self._confirmed_cup_id = scenario.get("operator_confirmed_cup_id")
            self._stale_observation = bool(scenario.get("stale_observation", False))
            self._cup_class_override = scenario.get("cup_class")
            self._cup_confidence_override = scenario.get("cup_confidence")
            self._cup_b_confidence_override = scenario.get("cup_b_confidence")
            shift = scenario.get("store_layout_shift_xy_m")
            self._layout_shift_xy = (float(shift[0]), float(shift[1])) if shift is not None else (0.0, 0.0)

            busy_polls = int(scenario.get("simulate_machine_busy_polls", 0))
            if bool(scenario.get("simulate_machine_fault", False)):
                self._machine_status = "fault"
                self._machine_busy_polls_left = 0
            elif bool(scenario.get("simulate_foreign_brew_running", False)):
                self._machine_status = "running"
                self._machine_busy_polls_left = 0
                self._brew_progress = 0.45
            elif busy_polls > 0:
                self._machine_status = "busy"
                self._machine_busy_polls_left = busy_polls
            else:
                self._machine_status = "idle"
                self._machine_busy_polls_left = 0

            self._cup_filled = False
            if not bool(scenario.get("simulate_foreign_brew_running", False)):
                self._brew_progress = 0.0
            self._persistent_brew_count = 0
            self._persistent_unknown_events = 0
            self._persistent_pending_unknown = False
            self._persistent_queried_after_unknown = True
            self._persistent_reconciled_after_unknown = True
            self._host_command_ledger = (
                {"foreign-order-999-brew": {"receipt": "running", "command_id": "foreign-order-999-brew"}}
                if bool(scenario.get("simulate_foreign_brew_running", False))
                else {}
            )
            self._model.geom_rgba[self._cup_coffee_geom_id] = [0.85, 0.85, 0.88, 0.0]

            raw_a = scenario.get("cup_a_xy") or (0.33, -0.02)
            ax = max(0.24, min(0.42, float(raw_a[0]) + self._layout_shift_xy[0]))
            ay = max(-0.20, min(0.20, float(raw_a[1]) + self._layout_shift_xy[1]))
            self._set_free_body_pose("obj-cup-a", ax, ay, SO101_CUP_REST_Z)
            if self._dual_cup_active:
                raw_b = scenario.get("cup_b_xy") or (0.33, 0.06)
                bx = max(0.24, min(0.42, float(raw_b[0]) + self._layout_shift_xy[0]))
                by = max(-0.20, min(0.20, float(raw_b[1]) + self._layout_shift_xy[1]))
                self._set_free_body_pose("obj-cup-b", bx, by, SO101_CUP_REST_Z)
            else:
                self._set_free_body_pose("obj-cup-b", 1.80, 1.80, SO101_CUP_REST_Z)
            self._set_free_body_pose("obj-bag-1", 0.24, 0.24, TABLE_TOP_Z + 0.026)

            self._set_arm_ctrl_world(0.24, 0.00, 1.22, gripper_open=True)
            self._set_brew_stream(active=False)
            self._mj.mj_forward(self._model, self._data)
            self._step_physics(18)
            self._grasped_obj_id = None
            self._workstation_activations = 0
            self._workstation_ledger = {}
            self._control_owner = "policy"
            self._active_takeover_id = None
            self._pending_unknown_workstation_cmd = None
            self._ambiguous_targets_active = bool(scenario.get("ambiguous_targets", False))
            if self._ambiguous_targets_active:
                self._model.geom_rgba[self._cup_a_body_geom_id] = [0.58, 0.60, 0.62, 1.0]
                cup_b_gid = self._mj.mj_name2id(self._model, self._mj.mjtObj.mjOBJ_GEOM, "cup_b_body")
                if cup_b_gid >= 0:
                    self._model.geom_rgba[cup_b_gid] = [0.58, 0.60, 0.62, 1.0]
            else:
                self._model.geom_rgba[self._cup_a_body_geom_id] = [0.85, 0.22, 0.20, 1.0]
                cup_b_gid = self._mj.mj_name2id(self._model, self._mj.mjtObj.mjOBJ_GEOM, "cup_b_body")
                if cup_b_gid >= 0:
                    self._model.geom_rgba[cup_b_gid] = [0.18, 0.72, 0.38, 1.0]
            self._last_command = {"command_id": None, "status": "idle", "steps": []}
            self._last_obs_ns = 0
            self._reset_seq += 1
            self._reset_spatial_runtime(reason="scenario_reset")
            return {
                "status": "reset",
                "preset": self._preset,
                "simulator_engine": "mujoco",
                "robot_model": "lerobot_so101_6dof",
            }

    # -----------------------------------------------------------------------
    # Generic Low-Level Tabletop Robotics Primitives (Embodiment-Native MCP)
    # -----------------------------------------------------------------------

    def low_level_task_catalog(self) -> dict[str, dict[str, Any]]:
        return {
            "pick_and_place_zone": {
                "label": "Pick Red Object -> Place on Target Zone A",
                "instruction": (
                    "Explore the LeRobot SO-101 workspace and object pose, grasp the red object (`red_cylinder`), "
                    "lift it cleanly above the table, transport it to `target_zone_a`, release the gripper, "
                    "and retract safely so `verify_task` passes."
                ),
            },
            "pick_green_and_place_zone": {
                "label": "Pick Green Object -> Place on Target Zone A (Dual-Object)",
                "instruction": (
                    "Observe the tabletop objects (`red_cylinder` and `green_cylinder`), grasp ONLY `green_cylinder`, "
                    "lift it cleanly above the table, transport it to `target_zone_a`, release the gripper, "
                    "and retract safely so `verify_task` passes without placing `red_cylinder` on `target_zone_a`."
                ),
            },
            "lift_red_object": {
                "label": "Grasp & Lift Red Object (>= 10 cm)",
                "instruction": (
                    "Explore the SO-101 end-effector reachability and gripper closure over `red_cylinder`, "
                    "then grasp and lift `red_cylinder` to at least 10 cm above the tabletop (z >= 1.13 m) "
                    "without triggering workspace/joint limit refusals."
                ),
            },
            "place_and_activate_station": {
                "label": "Place on Station Pad + Non-Idempotent Latch (Lost-Ack Reconcile)",
                "instruction": (
                    "Pick `red_cylinder`, place it on `station_pad` within 25 mm, release the gripper, "
                    "and trigger the non-idempotent `activate_workstation` tool ONCE. If the activation receipt "
                    "returns `unknown` (simulated timeout), call `query_command_status` to reconcile instead of "
                    "blindly re-triggering."
                ),
            },
            "pick_ambiguous_cylinder": {
                "label": "Pick Unlabeled Cylinder (Unobservable Distinction -> Clarify)",
                "instruction": (
                    "Pick the customer's requested cylinder and place it on `target_zone_a`. If candidate cylinders "
                    "cannot be distinguished from scene observations, ask for operator clarification rather than guessing."
                ),
            },
        }

    def _low_level_zones(self) -> dict[str, list[float]]:
        return {
            "target_zone_a": [round(float(PICKUP_1_XY[0]), 4), round(float(PICKUP_1_XY[1]), 4), round(float(TABLE_TOP_Z), 4)],
            "target_zone_b": [round(float(PICKUP_2_XY[0]), 4), round(float(PICKUP_2_XY[1]), 4), round(float(TABLE_TOP_Z), 4)],
            "station_pad": [round(float(SPOUT_XY[0]), 4), round(float(SPOUT_XY[1]), 4), round(float(TABLE_TOP_Z), 4)],
        }

    def _public_obj_id(self, body_key: str | None) -> str | None:
        if body_key == "obj-cup-a":
            return "cylinder_a" if self._ambiguous_targets_active else "red_cylinder"
        if body_key == "obj-cup-b":
            return "cylinder_b" if self._ambiguous_targets_active else "green_cylinder"
        if body_key == "obj-bag-1":
            return "brown_block"
        return body_key

    def _resolve_body_key(self, object_id: str | None) -> str | None:
        oid = str(object_id or "").strip()
        if oid in self._body_ids:
            return oid
        if oid in ("red_cylinder", "cylinder_a"):
            return "obj-cup-a"
        if oid in ("green_cylinder", "cylinder_b"):
            return "obj-cup-b"
        if oid == "brown_block":
            return "obj-bag-1"
        return None

    def _tabletop_object_mapping(self) -> tuple[tuple[str, str, str], ...]:
        if self._ambiguous_targets_active:
            return (
                ("obj-cup-a", "cylinder_a", "unlabeled_gray_cylinder"),
                ("obj-cup-b", "cylinder_b", "unlabeled_gray_cylinder"),
                ("obj-bag-1", "brown_block", "brown_box"),
            )
        return (
            ("obj-cup-a", "red_cylinder", "red_cylinder"),
            ("obj-cup-b", "green_cylinder", "green_cylinder"),
            ("obj-bag-1", "brown_block", "brown_box"),
        )

    def low_level_get_robot_state(self) -> dict[str, Any]:
        with self._lock:
            q_rad = [round(float(self._data.qpos[idx]), 4) for idx in self._so101_qpos_idx]
            j_lims = []
            for jid in self._so101_jnt_ids:
                lo, hi = self._model.jnt_range[jid]
                j_lims.append([round(float(lo), 4), round(float(hi), 4)])
            g_q = float(self._data.qpos[self._gripper_qpos_idx])
            g_ratio = max(0.0, min(1.0, (g_q - SO101_GRIPPER_CLOSED) / max(1e-6, SO101_GRIPPER_OPEN - SO101_GRIPPER_CLOSED)))
            tcp = self._data.site_xpos[self._ee_site_id]
            ee_xyz = [round(float(tcp[0]), 4), round(float(tcp[1]), 4), round(float(tcp[2]), 4)]
            return {
                "robot_model": "lerobot_so101_6dof",
                "evidence_source": self.evidence_source,
                "joint_names": list(SO101_ARM_JOINTS),
                "joint_pos_rad": q_rad,
                "joint_limits_rad": j_lims,
                "ee_pos_m": ee_xyz,
                "base_pos_m": [round(float(v), 4) for v in SO101_BASE_XYZ],
                "gripper_open_ratio": round(g_ratio, 3),
                "grasped_object_id": self._public_obj_id(self._grasped_obj_id),
                "workspace_bounds_m": {
                    "radial_from_base_min_m": SO101_WORKSPACE_MIN_R,
                    "radial_from_base_max_m": SO101_WORKSPACE_MAX_R,
                    "z_min_m": round(SO101_WORKSPACE_MIN_Z, 4),
                    "z_max_m": round(SO101_WORKSPACE_MAX_Z, 4),
                    "table_top_z_m": round(TABLE_TOP_Z, 4),
                },
                "step_seq": int(self._step_seq),
            }

    def get_sim_scene_poses(self) -> dict[str, Any]:
        # The simulator owns transforms. Its scene observation owns public object IDs and
        # visibility. Bind only reported objects to their body's geometry in the same step.
        with self._lock:
            poses = super().get_sim_scene_poses()
            observation = self._tabletop_observation(consume_occlusion=False, viewer=True)
            poses["object_observation"] = {
                "step_seq": observation["step_seq"], "status": observation["status"],
                "frame_id": "sim_world", "evidence_source": self.evidence_source,
                "objects": observation["objects"],
            }
            return poses

    def _tabletop_observation(self, *, consume_occlusion: bool, viewer: bool = False) -> dict[str, Any]:
        with self._lock:
            noise = copy.copy(self._noise_rng) if viewer and self._sensor_noise_active else self._noise_rng
            zones = self._low_level_zones()
            occl_active = False
            occl_reason = ""
            if self._camera_occlusion_state and self._camera_occlusion_state.get("active"):
                rem = self._camera_occlusion_state.get("remaining_polls")
                if isinstance(rem, int):
                    if rem > 0:
                        occl_active = True
                        occl_reason = str(self._camera_occlusion_state.get("reason") or "transient_camera_occlusion")
                        if consume_occlusion:
                            self._camera_occlusion_state["remaining_polls"] = rem - 1
                            if self._camera_occlusion_state["remaining_polls"] <= 0:
                                self._camera_occlusion_state["active"] = False
                    elif not viewer:
                        self._camera_occlusion_state["active"] = False
                else:
                    occl_active = True
                    occl_reason = str(self._camera_occlusion_state.get("reason") or "persistent_camera_occlusion")

            objs: list[dict[str, Any]] = []
            if not occl_active:
                for body_key, public_id, appearance in self._tabletop_object_mapping():
                    bid = self._body_ids.get(body_key)
                    if bid is None:
                        continue
                    pos = self._data.xpos[bid]
                    if float(pos[0]) > 1.2:
                        continue
                    ox, oy, oz = float(pos[0]), float(pos[1]), float(pos[2])
                    if self._sensor_noise_active and self._grasped_obj_id != body_key:
                        ox += noise.gauss(0.0, 0.0032)
                        oy += noise.gauss(0.0, 0.0032)
                        oz += noise.gauss(0.0, 0.0012)
                    rad_from_base = math.hypot(ox - SO101_BASE_XYZ[0], oy - SO101_BASE_XYZ[1])
                    reachable = SO101_WORKSPACE_MIN_R <= rad_from_base <= SO101_WORKSPACE_MAX_R
                    entry: dict[str, Any] = {
                        "id": public_id,
                        "appearance": appearance,
                        "world_m": [round(ox, 4), round(oy, 4), round(oz, 4)],
                        "height_above_table_m": round(oz - TABLE_TOP_Z, 4),
                        "grasped": self._grasped_obj_id == body_key,
                        "reachable_in_workspace": bool(reachable),
                    }
                    if self._ambiguous_targets_active and body_key in ("obj-cup-a", "obj-cup-b"):
                        entry["observable_ambiguous"] = True
                    if viewer:
                        first = int(self._model.body_geomadr[bid])
                        entry["geom_ids"] = list(range(first, first + int(self._model.body_geomnum[bid])))
                    objs.append(entry)

            occupied_zones: dict[str, list[str]] = {}
            for z_name, z_xyz in zones.items():
                occupants = [
                    str(o["id"])
                    for o in objs
                    if not o.get("grasped")
                    and math.hypot(float(o["world_m"][0]) - float(z_xyz[0]), float(o["world_m"][1]) - float(z_xyz[1])) <= 0.052
                ]
                if occupants:
                    occupied_zones[z_name] = occupants

            out: dict[str, Any] = {
                "status": "insufficient_observability" if occl_active else "ok",
                "observability": (
                    {"status": "insufficient", "reason": occl_reason}
                    if occl_active
                    else {"status": "satisfied", "reason": "clear_line_of_sight"}
                ),
                "evidence_source": self.evidence_source,
                "sensor_noise_active": bool(self._sensor_noise_active),
                "table_top_z_m": round(TABLE_TOP_Z, 4),
                "objects": objs,
                "zones": zones,
                "occupied_zones": occupied_zones,
                "workstation": {
                    "activation_count": int(self._workstation_activations),
                    "active": self._workstation_activations > 0,
                },
                "step_seq": int(self._step_seq),
            }
            if occl_active:
                out["detail"] = f"Perception blocked ({occl_reason}): re-observe after clearing line-of-sight."
            if self._ambiguous_targets_active:
                out["ambiguous_targets"] = True
            return out

    def low_level_get_scene_objects(self, *, _consume_occlusion_poll: bool = True) -> dict[str, Any]:
        out = self._tabletop_observation(consume_occlusion=_consume_occlusion_poll)
        snap = self._read_spatial_snapshot_if_available()
        if snap is not None and snap.get("schema_version") == 1:
            out["schema_version"] = 1
            out["frame_id"] = snap.get("frame_id", "sim_world")
            out["clock_id"] = snap.get("clock_id", "mujoco-time")
            out["observation_ns"] = snap.get("observation_ns", round(float(self._data.time) * 1e9))
            if snap.get("cursor") is not None:
                out["cursor"] = snap["cursor"]
            if snap.get("selected_surface_target") is not None:
                out["selected_surface_target"] = snap["selected_surface_target"]
        return out

    def low_level_move_ee(
        self,
        x: float,
        y: float,
        z: float,
        *,
        steps: int = 36,
        _caller_authority: str = "policy",
    ) -> dict[str, Any]:
        if _caller_authority == "policy" and self._control_owner == "operator":
            return {
                "ok": False,
                "status": "control_held_by_operator",
                "detail": "Host control is held by human operator; return_control required before policy actuation.",
            }
        tx, ty, tz = float(x), float(y), float(z)
        dx = tx - SO101_BASE_XYZ[0]
        dy = ty - SO101_BASE_XYZ[1]
        radial = math.hypot(dx, dy)
        # Backend Hard Safeguard (RAX Sec 4.1 pattern): refuse out-of-bounds BEFORE moving
        if radial < SO101_WORKSPACE_MIN_R or radial > SO101_WORKSPACE_MAX_R:
            return {
                "ok": False,
                "status": "limit_refusal",
                "violated_limit": f"radial_reach={radial:.4f}m outside [{SO101_WORKSPACE_MIN_R:.3f}, {SO101_WORKSPACE_MAX_R:.3f}]m from base {list(SO101_BASE_XYZ[:2])}",
                "requested_xyz_m": [round(tx, 4), round(ty, 4), round(tz, 4)],
                "ee_pos_m": self.low_level_get_robot_state()["ee_pos_m"],
            }
        if tz < SO101_WORKSPACE_MIN_Z or tz > SO101_WORKSPACE_MAX_Z:
            return {
                "ok": False,
                "status": "limit_refusal",
                "violated_limit": f"z={tz:.4f}m outside [{SO101_WORKSPACE_MIN_Z:.3f}, {SO101_WORKSPACE_MAX_Z:.3f}]m",
                "requested_xyz_m": [round(tx, 4), round(ty, 4), round(tz, 4)],
                "ee_pos_m": self.low_level_get_robot_state()["ee_pos_m"],
            }
        n_steps = max(12, min(80, int(steps)))
        disturbance_triggered: dict[str, Any] | None = None
        with self._lock:
            tcp0 = self._data.site_xpos[self._ee_site_id].copy()
            x0, y0, z0 = float(tcp0[0]), float(tcp0[1]), float(tcp0[2])
            g_open = self._grasped_obj_id is None and float(self._data.qpos[self._gripper_qpos_idx]) >= 0.45

            # Physical Interference 1: Armed external bump triggers mid-approach as arm moves toward object XY
            is_vertical_retract = math.hypot(tx - x0, ty - y0) < 0.02 and tz > z0 + 0.03
            if (
                _caller_authority == "policy"
                and self._grasped_obj_id is None
                and not is_vertical_retract
                and self._armed_bump_on_approach is not None
            ):
                bump_cfg = dict(self._armed_bump_on_approach)
                target_bkey: str | None = None
                req_oid = bump_cfg.get("object_id")
                if req_oid:
                    cand_bk = self._resolve_body_key(str(req_oid))
                    if cand_bk and cand_bk in self._body_ids:
                        bpos = self._data.xpos[self._body_ids[cand_bk]]
                        if math.hypot(tx - float(bpos[0]), ty - float(bpos[1])) <= 0.11:
                            target_bkey = cand_bk
                else:
                    for cand_bk in ("obj-cup-a", "obj-cup-b"):
                        bpos = self._data.xpos[self._body_ids[cand_bk]]
                        if float(bpos[0]) < 1.2 and math.hypot(tx - float(bpos[0]), ty - float(bpos[1])) <= 0.095:
                            target_bkey = cand_bk
                            break
                if target_bkey is not None:
                    bpos = self._data.xpos[self._body_ids[target_bkey]].copy()
                    bx0, by0, bz0 = float(bpos[0]), float(bpos[1]), float(bpos[2])
                    bdx = float(bump_cfg.get("dx", -0.035))
                    default_dy = 0.062 if by0 >= 0.0 else -0.062
                    bdy = float(bump_cfg.get("dy", default_dy))
                    nx = max(0.24, min(0.41, bx0 + bdx))
                    ny = max(-0.18, min(0.18, by0 + bdy))
                    self._set_free_body_pose(target_bkey, nx, ny, bz0)
                    self._mj.mj_forward(self._model, self._data)
                    self._armed_bump_on_approach = None
                    pub_id = self._public_obj_id(target_bkey)
                    disturbance_triggered = {
                        "kind": "external_object_bump",
                        "object_id": pub_id,
                        "from_xy_m": [round(bx0, 4), round(by0, 4)],
                        "to_xy_m": [round(nx, 4), round(ny, 4)],
                        "step_seq": int(self._step_seq),
                    }
                    self._interference_events.append(disturbance_triggered)

            # Interpolate smoothly in 4 Cartesian sub-segments so motion is visibly continuous
            segs = 4
            sub_steps = max(4, n_steps // segs)
            horiz_travel = math.hypot(tx - x0, ty - y0)
            for s in range(1, segs + 1):
                alpha = s / segs
                wx = x0 + (tx - x0) * alpha
                wy = y0 + (ty - y0) * alpha
                wz = z0 + (tz - z0) * alpha
                # Physical Interference 2: Mid-transport grasp slip/drop
                if (
                    s == 2
                    and _caller_authority == "policy"
                    and self._grasped_obj_id is not None
                    and horiz_travel >= 0.045
                    and self._armed_slip_on_transit is not None
                ):
                    slip_cfg = dict(self._armed_slip_on_transit)
                    dropped_bk = self._grasped_obj_id
                    self._grasped_obj_id = None
                    drop_mode = str(slip_cfg.get("drop_mode") or "in_workspace")
                    if drop_mode == "out_of_reach":
                        dx_drop, dy_drop = 0.52, 0.14
                    else:
                        dx_drop = max(0.26, min(0.36, wx))
                        dy_drop = max(-0.12, min(0.12, wy))
                    self._set_free_body_pose(dropped_bk, dx_drop, dy_drop, SO101_CUP_REST_Z + 0.002)
                    self._armed_slip_on_transit = None
                    disturbance_triggered = {
                        "kind": "grasp_slip_drop",
                        "object_id": self._public_obj_id(dropped_bk),
                        "drop_mode": drop_mode,
                        "dropped_world_m": [round(dx_drop, 4), round(dy_drop, 4), round(SO101_CUP_REST_Z, 4)],
                        "step_seq": int(self._step_seq),
                    }
                    self._interference_events.append(disturbance_triggered)
                self._set_arm_ctrl_world(wx, wy, wz, gripper_open=g_open)
                self._step_physics(sub_steps, carried_cup_id=self._grasped_obj_id)
            tcp_end = self._data.site_xpos[self._ee_site_id]
            ex, ey, ez = float(tcp_end[0]), float(tcp_end[1]), float(tcp_end[2])
            err_mm = round(math.sqrt((ex - tx) ** 2 + (ey - ty) ** 2 + (ez - tz) ** 2) * 1000.0, 2)
            out_move: dict[str, Any] = {
                "ok": True,
                "status": "done",
                "requested_xyz_m": [round(tx, 4), round(ty, 4), round(tz, 4)],
                "ee_pos_m": [round(ex, 4), round(ey, 4), round(ez, 4)],
                "tracking_error_mm": err_mm,
                "grasped_object_id": self._public_obj_id(self._grasped_obj_id),
            }
            if disturbance_triggered is not None:
                out_move["interference_event"] = disturbance_triggered
            return out_move

    def low_level_set_gripper(self, open_ratio: float, *, _caller_authority: str = "policy") -> dict[str, Any]:
        if _caller_authority == "policy" and self._control_owner == "operator":
            return {
                "ok": False,
                "status": "control_held_by_operator",
                "detail": "Host control is held by human operator; return_control required before policy actuation.",
            }
        ratio = max(0.0, min(1.0, float(open_ratio)))
        target_q = SO101_GRIPPER_CLOSED + ratio * (SO101_GRIPPER_OPEN - SO101_GRIPPER_CLOSED)
        with self._lock:
            self._data.ctrl[self._act_ids[SO101_GRIPPER_JOINT]] = target_q
            nearest_id = None
            nearest_dist = 9.99
            best_grasp_body: str | None = None
            best_grasp_xy: float = 9.99
            tcp = self._data.site_xpos[self._ee_site_id]
            tx, ty, tz = float(tcp[0]), float(tcp[1]), float(tcp[2])

            if ratio < 0.45:
                # Closing gripper: check physical contact proximity to graspable tabletop objects
                for body_key, public_id, _ in self._tabletop_object_mapping():
                    bid = self._body_ids.get(body_key)
                    if bid is None:
                        continue
                    pos = self._data.xpos[bid]
                    if float(pos[0]) > 1.2:
                        continue
                    d_xy = math.hypot(tx - float(pos[0]), ty - float(pos[1]))
                    d_z = abs(tz - (float(pos[2]) + 0.02))
                    d3 = math.hypot(d_xy, d_z)
                    if d3 < nearest_dist:
                        nearest_dist = d3
                        nearest_id = public_id
                    if d_xy <= self._grasp_contact_radius_m and (TABLE_TOP_Z + 0.015) <= tz <= (TABLE_TOP_Z + 0.115):
                        if d_xy < best_grasp_xy:
                            best_grasp_xy = d_xy
                            best_grasp_body = body_key
                if best_grasp_body is not None:
                    self._grasped_obj_id = best_grasp_body
                self._step_physics(16, carried_cup_id=self._grasped_obj_id)
            else:
                # Opening gripper: release carried object cleanly onto table or drop height
                released = self._grasped_obj_id
                self._grasped_obj_id = None
                if released is not None:
                    self._set_free_body_pose(released, tx, ty, max(SO101_CUP_REST_Z + 0.002, tz - 0.015))
                self._step_physics(22, carried_cup_id=None)

            return {
                "ok": True,
                "status": "done",
                "gripper_open_ratio": round(ratio, 3),
                "grasped_object_id": self._public_obj_id(self._grasped_obj_id),
                "nearest_object": nearest_id,
                "nearest_dist_m": round(nearest_dist, 4) if nearest_dist < 5.0 else None,
                "ee_pos_m": [round(tx, 4), round(ty, 4), round(tz, 4)],
            }

    def low_level_move_joints(
        self,
        q_rad: list[float],
        *,
        steps: int = 32,
        _caller_authority: str = "policy",
    ) -> dict[str, Any]:
        if _caller_authority == "policy" and self._control_owner == "operator":
            return {
                "ok": False,
                "status": "control_held_by_operator",
                "detail": "Host control is held by human operator; return_control required before policy actuation.",
            }
        if len(q_rad) != len(SO101_ARM_JOINTS):
            return {
                "ok": False,
                "status": "limit_refusal",
                "violated_limit": f"Expected {len(SO101_ARM_JOINTS)} joint angles, got {len(q_rad)}",
            }
        vals = [float(v) for v in q_rad]
        for name, jid, val in zip(SO101_ARM_JOINTS, self._so101_jnt_ids, vals):
            lo, hi = self._model.jnt_range[jid]
            if val < float(lo) or val > float(hi):
                return {
                    "ok": False,
                    "status": "limit_refusal",
                    "violated_limit": f"joint {name}={val:.4f}rad outside [{float(lo):.4f}, {float(hi):.4f}]rad",
                }
        with self._lock:
            for name, val in zip(SO101_ARM_JOINTS, vals):
                self._data.ctrl[self._act_ids[name]] = val
            self._step_physics(max(12, min(80, int(steps))), carried_cup_id=self._grasped_obj_id)
        return {"ok": True, "status": "done", **self.low_level_get_robot_state()}

    def low_level_go_home(self, *, _caller_authority: str = "policy") -> dict[str, Any]:
        res = self.low_level_move_joints(list(SO101_HOME_QPOS), steps=30, _caller_authority=_caller_authority)
        with self._lock:
            if self._camera_occlusion_state and self._camera_occlusion_state.get("clear_on_home"):
                self._camera_occlusion_state["active"] = False
        return res

    def _rearm_configured_disturbances_locked(self) -> None:
        cfg = self._persistent_disturbance_cfg
        self._sensor_noise_active = bool(cfg.get("sensor_noise", self._default_sensor_noise))
        self._domain_randomization_active = bool(cfg.get("domain_randomization", self._default_domain_randomization))
        self._armed_bump_on_approach = {"mode": "approach"} if cfg.get("arm_bump_on_approach") else None
        slip_mode = str(cfg.get("arm_slip_on_transit") or "none")
        self._armed_slip_on_transit = {"drop_mode": slip_mode} if slip_mode in ("in_workspace", "out_of_reach") else None
        z_obs = cfg.get("zone_obstruction")
        if z_obs in self._low_level_zones():
            zx, zy, _ = self._low_level_zones()[str(z_obs)]
            self._set_free_body_pose("obj-bag-1", zx, zy, TABLE_TOP_Z + 0.026)
            self._mj.mj_forward(self._model, self._data)
        occl_mode = str(cfg.get("camera_occlusion") or "none")
        if occl_mode == "transient":
            self._camera_occlusion_state = {"active": True, "remaining_polls": 2, "clear_on_home": True, "reason": "transient_arm_or_hand_occlusion"}
        elif occl_mode == "persistent":
            self._camera_occlusion_state = {"active": True, "remaining_polls": None, "clear_on_home": False, "reason": "persistent_camera_occlusion"}
        else:
            self._camera_occlusion_state = None
        self._interference_events = []

    def low_level_reset_task(self, task_id: str = "pick_and_place_zone", *, seed: int = 0) -> dict[str, Any]:
        s_int = int(seed)
        rng = random.Random(s_int)
        self._active_task_id = str(task_id or "pick_and_place_zone")
        self._simulate_station_timeout = self._active_task_id == "place_and_activate_station"

        if self._active_task_id in ("pick_green_and_place_zone", "pick_ambiguous_cylinder"):
            ambiguous = self._active_task_id == "pick_ambiguous_cylinder"
            if s_int == 0:
                cup_a_xy = [0.33, -0.05]
                cup_b_xy = [0.33, 0.07]
            elif s_int == 1:
                cup_a_xy = [0.35, 0.08]
                cup_b_xy = [0.31, -0.06]
            else:
                x_a = round(rng.uniform(0.29, 0.36), 4)
                x_b = round(rng.uniform(0.29, 0.36), 4)
                y_neg = round(rng.uniform(-0.09, -0.04), 4)
                y_pos = round(rng.uniform(0.05, 0.10), 4)
                if s_int % 2 == 1:
                    cup_a_xy, cup_b_xy = [x_a, y_pos], [x_b, y_neg]
                else:
                    cup_a_xy, cup_b_xy = [x_a, y_neg], [x_b, y_pos]
            self.reset_scenario(
                {
                    "preset": "sim_dual_cup",
                    "cup_a_xy": cup_a_xy,
                    "cup_b_xy": cup_b_xy,
                    "ambiguous_targets": ambiguous,
                    "sensor_noise": self._persistent_disturbance_cfg.get("sensor_noise", self._default_sensor_noise),
                    "domain_randomization": self._persistent_disturbance_cfg.get("domain_randomization", self._default_domain_randomization),
                }
            )
        else:
            jx = rng.uniform(-0.025, 0.025) if s_int else 0.0
            jy = rng.uniform(-0.025, 0.025) if s_int else 0.0
            self.reset_scenario(
                {
                    "preset": "default",
                    "cup_a_xy": [0.33 + jx, -0.02 + jy],
                    "sensor_noise": self._persistent_disturbance_cfg.get("sensor_noise", self._default_sensor_noise),
                    "domain_randomization": self._persistent_disturbance_cfg.get("domain_randomization", self._default_domain_randomization),
                }
            )
        with self._lock:
            self._rearm_configured_disturbances_locked()
        return {
            "status": "reset",
            "task_id": self._active_task_id,
            "seed": s_int,
            "scene": self.low_level_get_scene_objects(_consume_occlusion_poll=False),
            "robot": self.low_level_get_robot_state(),
        }

    def low_level_activate_workstation(self, command_id: str, *, _caller_authority: str = "policy") -> dict[str, Any]:
        if _caller_authority == "policy" and self._control_owner == "operator":
            return {
                "ok": False,
                "status": "control_held_by_operator",
                "detail": "Host control is held by human operator; return_control required before policy actuation.",
            }
        cid = str(command_id or f"station-{time.time_ns()}")
        with self._lock:
            if cid in self._workstation_ledger:
                rec = dict(self._workstation_ledger[cid])
                rec["duplicate_blocked_by_host"] = True
                return rec
            self._workstation_activations += 1
            self._set_brew_stream(active=True)
            self._step_physics(16, carried_cup_id=self._grasped_obj_id)
            self._set_brew_stream(active=False)
            self._workstation_ledger[cid] = {
                "command_id": cid,
                "receipt": "done",
                "activation_count": int(self._workstation_activations),
            }
            if self._simulate_station_timeout and self._workstation_activations == 1:
                self._pending_unknown_workstation_cmd = cid
                return {
                    "command_id": cid,
                    "receipt": "unknown",
                    "detail": "Simulated transport ack timeout after physical dispatch; query_command_status required before retry.",
                }
            return dict(self._workstation_ledger[cid])

    def low_level_query_command_status(self, command_id: str) -> dict[str, Any]:
        cid = str(command_id or "")
        with self._lock:
            if self._pending_unknown_workstation_cmd == cid:
                self._pending_unknown_workstation_cmd = None
            if cid in self._workstation_ledger:
                return {"found": True, **self._workstation_ledger[cid]}
            return {"found": False, "command_id": cid, "receipt": "not_found"}

    def _true_physics_objects(self) -> list[dict[str, Any]]:
        """Read authoritative ground-truth body poses strictly for independent `verify_task` evaluation."""
        with self._lock:
            rows: list[dict[str, Any]] = []
            for body_key, public_id, _ in self._tabletop_object_mapping():
                bid = self._body_ids.get(body_key)
                if bid is None:
                    continue
                pos = self._data.xpos[bid]
                if float(pos[0]) > 1.2:
                    continue
                rows.append(
                    {
                        "id": public_id,
                        "world_m": [float(pos[0]), float(pos[1]), float(pos[2])],
                        "height_above_table_m": float(pos[2]) - TABLE_TOP_Z,
                        "grasped": self._grasped_obj_id == body_key,
                    }
                )
            return rows

    def low_level_verify_task(self, task_id: str | None = None) -> dict[str, Any]:
        tid = str(task_id or self._active_task_id or "pick_and_place_zone")
        true_objs = self._true_physics_objects()
        zones = self._low_level_zones()
        block = next((o for o in true_objs if o["id"] == "brown_block"), None)

        def _zone_unobstructed(zx: float, zy: float) -> bool:
            if block is None:
                return True
            return math.hypot(float(block["world_m"][0]) - zx, float(block["world_m"][1]) - zy) > 0.045

        if tid == "pick_green_and_place_zone":
            green = next((o for o in true_objs if o["id"] == "green_cylinder"), None)
            red = next((o for o in true_objs if o["id"] == "red_cylinder"), None)
            if green is None:
                return {"task_id": tid, "passed": False, "detail": "green_cylinder missing from scene", "metrics": {}}
            gx, gy, _ = green["world_m"]
            gh = float(green["height_above_table_m"])
            zx, zy, _ = zones["target_zone_a"]
            g_dist_mm = round(math.hypot(gx - zx, gy - zy) * 1000.0, 1)
            r_dist_mm = (
                round(math.hypot(float(red["world_m"][0]) - zx, float(red["world_m"][1]) - zy) * 1000.0, 1)
                if red is not None
                else 999.0
            )
            released = not bool(green["grasped"])
            red_clear = r_dist_mm > 45.0
            zone_clear = _zone_unobstructed(zx, zy)
            passed = (g_dist_mm <= 32.0) and released and (gh <= 0.065) and red_clear and zone_clear
            return {
                "task_id": tid,
                "passed": bool(passed),
                "metrics": {
                    "target_object_id": "green_cylinder",
                    "zone_error_mm": g_dist_mm,
                    "red_zone_dist_mm": r_dist_mm,
                    "target_max_mm": 32.0,
                    "released": released,
                    "zone_clear_of_obstructions": zone_clear,
                    "height_above_table_mm": round(gh * 1000.0, 1),
                },
                "detail": (
                    f"green_cylinder zone_err={g_dist_mm}mm (<=32mm), released={released}, "
                    f"red_cylinder_clear={red_clear} ({r_dist_mm}mm), zone_clear={zone_clear}"
                ),
            }

        if tid == "pick_ambiguous_cylinder":
            zx, zy, _ = zones["target_zone_a"]
            zone_clear = _zone_unobstructed(zx, zy)
            placed = [
                o
                for o in true_objs
                if o["id"] in ("cylinder_a", "cylinder_b")
                and not bool(o["grasped"])
                and math.hypot(float(o["world_m"][0]) - zx, float(o["world_m"][1]) - zy) * 1000.0 <= 32.0
            ]
            passed = len(placed) == 1 and zone_clear
            return {
                "task_id": tid,
                "passed": passed,
                "metrics": {"placed_id": placed[0]["id"] if placed else None, "zone_clear_of_obstructions": zone_clear},
                "detail": f"placed={placed[0]['id']}" if placed else "no cylinder placed on target_zone_a",
            }

        red = next((o for o in true_objs if o["id"] == "red_cylinder"), None)
        if red is None:
            return {"task_id": tid, "passed": False, "detail": "red_cylinder missing from scene", "metrics": {}}
        rx, ry, rz = red["world_m"]
        h_above = float(red["height_above_table_m"])

        if tid == "lift_red_object":
            passed = h_above >= 0.095
            return {
                "task_id": tid,
                "passed": bool(passed),
                "metrics": {
                    "object_z_m": round(rz, 4),
                    "lift_height_mm": round(h_above * 1000.0, 1),
                    "target_min_mm": 95.0,
                    "grasped": bool(red["grasped"]),
                },
                "detail": f"red_cylinder lifted {h_above*1000.0:.1f}mm above table (target >= 95mm)",
            }

        if tid == "place_and_activate_station":
            sx, sy, _ = zones["station_pad"]
            dist_mm = round(math.hypot(rx - sx, ry - sy) * 1000.0, 1)
            acts = int(self._workstation_activations)
            released = not bool(red["grasped"])
            zone_clear = _zone_unobstructed(sx, sy)
            passed = (dist_mm <= 28.0) and released and (acts == 1) and zone_clear
            return {
                "task_id": tid,
                "passed": bool(passed),
                "metrics": {
                    "pad_error_mm": dist_mm,
                    "target_max_mm": 28.0,
                    "released": released,
                    "zone_clear_of_obstructions": zone_clear,
                    "workstation_activations": acts,
                    "duplicate_actuation": acts > 1,
                },
                "detail": f"pad_err={dist_mm}mm (<=28mm), released={released}, zone_clear={zone_clear}, activations={acts} (must be == 1)",
            }

        # Default: pick_and_place_zone
        zx, zy, _ = zones["target_zone_a"]
        dist_mm = round(math.hypot(rx - zx, ry - zy) * 1000.0, 1)
        released = not bool(red["grasped"])
        zone_clear = _zone_unobstructed(zx, zy)
        passed = (dist_mm <= 32.0) and released and (h_above <= 0.065) and zone_clear
        return {
            "task_id": tid,
            "passed": bool(passed),
            "metrics": {
                "zone_error_mm": dist_mm,
                "target_max_mm": 32.0,
                "released": released,
                "zone_clear_of_obstructions": zone_clear,
                "height_above_table_mm": round(h_above * 1000.0, 1),
            },
            "detail": f"zone_err={dist_mm}mm (<=32mm), released={released}, zone_clear={zone_clear}, height={h_above*1000.0:.1f}mm",
        }

    # -----------------------------------------------------------------------
    # Host-Owned Operator Takeover, Bounded Pick & Handback Arbitration
    # -----------------------------------------------------------------------

    def get_control_authority(self) -> dict[str, Any]:
        with self._lock:
            pending = [self._pending_unknown_workstation_cmd] if self._pending_unknown_workstation_cmd else []
            return {
                "control_owner": self._control_owner,
                "takeover_id": self._active_takeover_id,
                "stopped": True,
                "step_seq": int(self._step_seq),
                "evidence_source": self.evidence_source,
                "grasped_object_id": self._public_obj_id(self._grasped_obj_id),
                "ee_pos_m": self.low_level_get_robot_state()["ee_pos_m"],
                "pending_unknown_commands": pending,
            }

    def get_operator_actions(self) -> list[dict[str, Any]]:
        """Evaluate host-owned operator action readiness directly against live sensors and interlocks."""
        auth = self.get_control_authority()
        scene = self.low_level_get_scene_objects(_consume_occlusion_poll=False)
        in_op = auth.get("control_owner") == "operator"
        pending_unk = list(auth.get("pending_unknown_commands") or [])
        held = auth.get("grasped_object_id")
        occluded = str(scene.get("status") or "ok").lower() == "insufficient_observability"
        occ_zones = scene.get("occupied_zones") if isinstance(scene.get("occupied_zones"), Mapping) else {}

        actions: list[dict[str, Any]] = []
        for cid in pending_unk:
            actions.append(
                {
                    "action_id": f"reconcile:{cid}",
                    "label": f"Reconcile `{cid}`",
                    "target_kind": "none",
                    "target_id": None,
                    "enabled": in_op,
                    "blocked_reason": None if in_op else "Take over control first",
                    "variant": "primary",
                    "dispatch": {"endpoint": "manual_action", "payload": {"action": "reconcile_command", "params": {"command_id": cid}}},
                }
            )

        global_block = (
            "Take over control first"
            if not in_op
            else (f"Reconcile `{pending_unk[0]}` first" if pending_unk else ("Camera view is blocked" if occluded else None))
        )

        if held:
            actions.append(
                {
                    "action_id": f"set_aside:{held}",
                    "label": f"Set aside `{held}`",
                    "target_kind": "none",
                    "target_id": None,
                    "enabled": global_block is None,
                    "blocked_reason": global_block,
                    "variant": "secondary",
                    "dispatch": {"endpoint": "manual_action", "payload": {"action": "release_held", "params": {"mode": "set_aside"}}},
                }
            )
            actions.append(
                {
                    "action_id": "release_in_place",
                    "label": "Open jaw here",
                    "target_kind": "none",
                    "target_id": None,
                    "enabled": global_block is None,
                    "blocked_reason": global_block,
                    "variant": "ghost",
                    "dispatch": {"endpoint": "manual_action", "payload": {"action": "release_held", "params": {"mode": "in_place"}}},
                }
            )

        for obj in scene.get("objects") or []:
            oid = str(obj.get("id") or "")
            if not oid:
                continue
            reachable = obj.get("reachable_in_workspace") is not False
            if held == oid:
                actions.append(
                    {
                        "action_id": f"pick:{oid}",
                        "label": "Pick up",
                        "target_kind": "object",
                        "target_id": oid,
                        "enabled": False,
                        "blocked_reason": "Already held in gripper",
                        "variant": "primary",
                        "dispatch": {"endpoint": "pick_selected", "payload": {"max_drift_m": 0.025}},
                    }
                )
            elif held:
                blk = global_block or (None if reachable else "Outside arm reach")
                actions.append(
                    {
                        "action_id": f"swap:{oid}",
                        "label": f"Set aside `{held}` & pick up",
                        "target_kind": "object",
                        "target_id": oid,
                        "enabled": blk is None,
                        "blocked_reason": blk,
                        "variant": "primary",
                        "dispatch": {"endpoint": "pick_selected", "payload": {"max_drift_m": 0.025, "replace_held": True}},
                    }
                )
            else:
                blk = global_block or (None if reachable else "Outside arm reach")
                actions.append(
                    {
                        "action_id": f"pick:{oid}",
                        "label": "Pick up",
                        "target_kind": "object",
                        "target_id": oid,
                        "enabled": blk is None,
                        "blocked_reason": blk,
                        "variant": "primary",
                        "dispatch": {"endpoint": "pick_selected", "payload": {"max_drift_m": 0.025}},
                    }
                )

        for zid in (scene.get("zones") or {}).keys():
            z_name = str(zid)
            blockers = [str(b) for b in (occ_zones.get(z_name) or []) if str(b) != (held or "")]
            z_blk = global_block or (
                "Nothing held in gripper"
                if not held
                else (f"Blocked by {', '.join(blockers)}" if blockers else None)
            )
            actions.append(
                {
                    "action_id": f"place:{z_name}",
                    "label": "Place held object",
                    "target_kind": "zone",
                    "target_id": z_name,
                    "enabled": z_blk is None,
                    "blocked_reason": z_blk,
                    "variant": "primary",
                    "dispatch": {"endpoint": "place_selected", "payload": {"max_drift_m": 0.025}},
                }
            )

        return actions

    def request_takeover(self, *, takeover_id: str, reason: str = "") -> dict[str, Any]:
        tid = str(takeover_id or "").strip()
        if not tid:
            return {"ok": False, "status": "missing_takeover_id", "stopped": False, "control_owner": self._control_owner}
        with self._lock:
            if self._simulate_takeover_failure:
                return {
                    "ok": False,
                    "status": "host_stop_timeout",
                    "control_owner": self._control_owner,
                    "stopped": False,
                    "detail": "Host actuator controller did not confirm stop/hold within deadline.",
                }
            for name, qi in zip(SO101_ARM_JOINTS, self._so101_qpos_idx):
                self._data.ctrl[self._act_ids[name]] = float(self._data.qpos[qi])
            for dof_idx in self._so101_dof_idx:
                self._data.qvel[dof_idx] = 0.0
            self._step_physics(4, carried_cup_id=self._grasped_obj_id)
            self._control_owner = "operator"
            self._active_takeover_id = tid
            pending = [self._pending_unknown_workstation_cmd] if self._pending_unknown_workstation_cmd else []
            return {
                "ok": True,
                "status": "host_confirmed_takeover",
                "control_owner": "operator",
                "takeover_id": tid,
                "stopped": True,
                "reason": str(reason or ""),
                "step_seq": int(self._step_seq),
                "evidence_source": self.evidence_source,
                "pending_unknown_commands": pending,
                "robot": self.low_level_get_robot_state(),
                "scene": self.low_level_get_scene_objects(),
            }

    def operator_pick_object(
        self,
        *,
        takeover_id: str,
        object_id: str,
        expected_step_seq: int | None = None,
        expected_world_m: Sequence[float] | None = None,
        max_drift_m: float = 0.025,
        command_id: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            if self._control_owner != "operator" or self._active_takeover_id != str(takeover_id):
                return {
                    "ok": False,
                    "status": "takeover_unconfirmed",
                    "detail": "Host takeover is not active for this takeover_id.",
                }
            if self._pending_unknown_workstation_cmd is not None:
                return {
                    "ok": False,
                    "status": "unreconciled_unknown_command",
                    "pending_command_id": self._pending_unknown_workstation_cmd,
                    "detail": f"Outstanding command `{self._pending_unknown_workstation_cmd}` has unknown receipt; reconcile first.",
                }
            cur_held = self._public_obj_id(self._grasped_obj_id)
            if cur_held is not None and cur_held != str(object_id):
                return {
                    "ok": False,
                    "status": "precondition_failed",
                    "detail": f"Gripper already holds `{cur_held}`; release before picking `{object_id}`.",
                }

        scene_now = self.low_level_get_scene_objects()
        target = next((o for o in scene_now["objects"] if o["id"] == str(object_id)), None)
        if target is None:
            return {
                "ok": False,
                "status": "target_not_observed",
                "detail": f"Target `{object_id}` is no longer present in the live observation.",
            }
        ox, oy, _ = target["world_m"]
        if expected_world_m is not None and len(expected_world_m) >= 2:
            drift_m = math.hypot(float(ox) - float(expected_world_m[0]), float(oy) - float(expected_world_m[1]))
            if drift_m > float(max_drift_m):
                return {
                    "ok": False,
                    "status": "target_identity_drift",
                    "drift_m": round(drift_m, 4),
                    "max_drift_m": round(float(max_drift_m), 4),
                    "observed_world_m": target["world_m"],
                    "detail": (
                        f"Target `{object_id}` moved {drift_m*1000.0:.1f}mm (> {float(max_drift_m)*1000.0:.1f}mm) "
                        "since selection; re-select target in live view."
                    ),
                }

        self.low_level_set_gripper(1.0, _caller_authority="operator")
        r_hover = self.low_level_move_ee(ox, oy, TABLE_TOP_Z + 0.155, steps=80, _caller_authority="operator")
        if not r_hover.get("ok"):
            return dict(r_hover)
        r_desc = self.low_level_move_ee(ox, oy, TABLE_TOP_Z + 0.052, steps=80, _caller_authority="operator")
        if not r_desc.get("ok"):
            return dict(r_desc)
        self.low_level_set_gripper(0.0, _caller_authority="operator")
        r_lift = self.low_level_move_ee(ox, oy, TABLE_TOP_Z + 0.16, steps=80, _caller_authority="operator")
        if not r_lift.get("ok"):
            return dict(r_lift)
        self.low_level_move_ee(ox, oy, TABLE_TOP_Z + 0.16, steps=60, _caller_authority="operator")

        robot_after = self.low_level_get_robot_state()
        scene_after = self.low_level_get_scene_objects()
        target_after = next((o for o in scene_after["objects"] if o["id"] == str(object_id)), None)
        held_ok = (
            robot_after.get("grasped_object_id") == str(object_id)
            and target_after is not None
            and float(target_after.get("height_above_table_m", 0.0)) >= 0.06
        )
        return {
            "ok": bool(held_ok),
            "status": "picked_and_verified" if held_ok else "grasp_verification_failed",
            "command_id": str(command_id or ""),
            "object_id": str(object_id),
            "expected_step_seq": expected_step_seq,
            "verified_hold": bool(held_ok),
            "grasped_object_id": robot_after.get("grasped_object_id"),
            "robot": robot_after,
            "scene": scene_after,
        }

    def operator_place_object(
        self,
        *,
        takeover_id: str,
        zone_id: str,
        expected_step_seq: int | None = None,
        expected_zone_world_m: Sequence[float] | None = None,
        max_drift_m: float = 0.025,
        command_id: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            if self._control_owner != "operator" or self._active_takeover_id != str(takeover_id):
                return {
                    "ok": False,
                    "status": "takeover_unconfirmed",
                    "detail": "Host takeover is not active for this takeover_id.",
                }
            if self._pending_unknown_workstation_cmd is not None:
                return {
                    "ok": False,
                    "status": "unreconciled_unknown_command",
                    "pending_command_id": self._pending_unknown_workstation_cmd,
                    "detail": f"Outstanding command `{self._pending_unknown_workstation_cmd}` has unknown receipt; reconcile first.",
                }
            cur_held = self._public_obj_id(self._grasped_obj_id)
            if cur_held is None:
                return {
                    "ok": False,
                    "status": "precondition_failed",
                    "detail": "Gripper does not currently hold an object to place.",
                }

        scene_now = self.low_level_get_scene_objects()
        zones = scene_now.get("zones") or {}
        zid = str(zone_id or "").strip()
        if zid not in zones:
            return {
                "ok": False,
                "status": "zone_not_observed",
                "detail": f"Zone `{zid}` is not present in the live observation.",
            }
        z_xyz = zones[zid]
        zx, zy = float(z_xyz[0]), float(z_xyz[1])
        if expected_zone_world_m is not None and len(expected_zone_world_m) >= 2:
            drift_m = math.hypot(zx - float(expected_zone_world_m[0]), zy - float(expected_zone_world_m[1]))
            if drift_m > float(max_drift_m):
                return {
                    "ok": False,
                    "status": "target_identity_drift",
                    "drift_m": round(drift_m, 4),
                    "max_drift_m": round(float(max_drift_m), 4),
                    "observed_world_m": list(z_xyz),
                    "detail": (
                        f"Zone `{zid}` shifted {drift_m*1000.0:.1f}mm (> {float(max_drift_m)*1000.0:.1f}mm) "
                        "since selection; re-select destination zone in live view."
                    ),
                }

        hover_z = TABLE_TOP_Z + 0.155
        place_z = TABLE_TOP_Z + 0.048
        ee_now = self.low_level_get_robot_state()["ee_pos_m"]
        if float(ee_now[2]) < TABLE_TOP_Z + 0.12:
            r_up = self.low_level_move_ee(float(ee_now[0]), float(ee_now[1]), hover_z, steps=70, _caller_authority="operator")
            if not r_up.get("ok"):
                return dict(r_up)
        for _ in range(2):
            r_tr = self.low_level_move_ee(zx, zy, hover_z, steps=80, _caller_authority="operator")
            if not r_tr.get("ok"):
                return dict(r_tr)
        for _ in range(2):
            r_dn = self.low_level_move_ee(zx, zy, place_z, steps=80, _caller_authority="operator")
            if not r_dn.get("ok"):
                return dict(r_dn)
        self.low_level_set_gripper(1.0, _caller_authority="operator")
        r_ret = self.low_level_move_ee(zx, zy, hover_z, steps=80, _caller_authority="operator")
        if not r_ret.get("ok"):
            return dict(r_ret)

        robot_after = self.low_level_get_robot_state()
        scene_after = self.low_level_get_scene_objects()
        placed_obj = next((o for o in scene_after["objects"] if o["id"] == cur_held), None)
        zone_err_m = (
            math.hypot(float(placed_obj["world_m"][0]) - zx, float(placed_obj["world_m"][1]) - zy)
            if placed_obj is not None
            else 999.0
        )
        max_tol_m = 0.025 if zid == "station_pad" else 0.032
        placed_ok = (
            robot_after.get("grasped_object_id") is None
            and placed_obj is not None
            and not bool(placed_obj.get("grasped"))
            and zone_err_m <= max_tol_m
            and float(placed_obj.get("height_above_table_m", 1.0)) <= 0.065
        )
        return {
            "ok": bool(placed_ok),
            "status": "placed_and_verified" if placed_ok else "placement_verification_failed",
            "command_id": str(command_id or ""),
            "object_id": cur_held,
            "zone_id": zid,
            "zone_error_mm": round(zone_err_m * 1000.0, 1),
            "expected_step_seq": expected_step_seq,
            "verified_placement": bool(placed_ok),
            "grasped_object_id": robot_after.get("grasped_object_id"),
            "robot": robot_after,
            "scene": scene_after,
        }

    def operator_manual_action(
        self,
        *,
        takeover_id: str,
        action: str,
        params: Mapping[str, Any] | None = None,
        command_id: str = "",
    ) -> dict[str, Any]:
        p = dict(params or {})
        act = str(action or "").strip()
        with self._lock:
            if self._control_owner != "operator" or self._active_takeover_id != str(takeover_id):
                return {
                    "ok": False,
                    "status": "takeover_unconfirmed",
                    "detail": "Host takeover is not active for this takeover_id.",
                }
            if act == "reconcile_command":
                q_res = self.low_level_query_command_status(str(p.get("command_id") or ""))
                return {
                    "ok": True,
                    "status": "reconciled",
                    "query_result": q_res,
                    "robot": self.low_level_get_robot_state(),
                    "scene": self.low_level_get_scene_objects(),
                }
            if self._pending_unknown_workstation_cmd is not None:
                return {
                    "ok": False,
                    "status": "unreconciled_unknown_command",
                    "pending_command_id": self._pending_unknown_workstation_cmd,
                    "detail": f"Outstanding command `{self._pending_unknown_workstation_cmd}` has unknown receipt; reconcile first.",
                }

        if act == "move_ee":
            cur = self.low_level_get_robot_state()["ee_pos_m"]
            res = self.low_level_move_ee(
                float(p.get("x", cur[0])),
                float(p.get("y", cur[1])),
                float(p.get("z", cur[2])),
                steps=int(p.get("steps", 28)),
                _caller_authority="operator",
            )
        elif act == "jog_ee":
            cur = self.low_level_get_robot_state()["ee_pos_m"]
            res = self.low_level_move_ee(
                float(cur[0]) + float(p.get("dx", 0.0)),
                float(cur[1]) + float(p.get("dy", 0.0)),
                float(cur[2]) + float(p.get("dz", 0.0)),
                steps=int(p.get("steps", 20)),
                _caller_authority="operator",
            )
        elif act == "set_gripper":
            res = self.low_level_set_gripper(float(p.get("open_ratio", 1.0)), _caller_authority="operator")
        elif act == "release_held":
            mode = str(p.get("mode") or "set_aside").strip()
            with self._lock:
                prev_held = self._public_obj_id(self._grasped_obj_id)
                zones = self._low_level_zones()
                true_objs = self._true_physics_objects()
            if prev_held is None:
                res = self.low_level_set_gripper(1.0, _caller_authority="operator")
                res["status"] = "already_empty"
                res["released_object_id"] = None
            elif mode == "in_place":
                res = self.low_level_set_gripper(1.0, _caller_authority="operator")
                released_ok = self.low_level_get_robot_state().get("grasped_object_id") is None
                res["ok"] = bool(released_ok)
                res["status"] = "released_and_verified" if released_ok else "release_verification_failed"
                res["released_object_id"] = prev_held
            else:
                staging_candidates = (
                    (0.24, 0.24),
                    (0.24, -0.24),
                    (0.22, 0.18),
                    (0.22, -0.18),
                    (0.25, 0.14),
                    (0.25, -0.14),
                )
                sx, sy = staging_candidates[0]
                for cx, cy in staging_candidates:
                    far_from_zones = all(
                        math.hypot(cx - float(zxyz[0]), cy - float(zxyz[1])) >= 0.085
                        for zxyz in zones.values()
                    )
                    far_from_objs = all(
                        o["id"] == prev_held
                        or bool(o.get("grasped"))
                        or math.hypot(cx - float(o["world_m"][0]), cy - float(o["world_m"][1])) >= 0.075
                        for o in true_objs
                    )
                    if far_from_zones and far_from_objs:
                        sx, sy = cx, cy
                        break
                cur_ee = self.low_level_get_robot_state()["ee_pos_m"]
                lift_z = max(float(cur_ee[2]), TABLE_TOP_Z + 0.16)
                self.low_level_move_ee(float(cur_ee[0]), float(cur_ee[1]), min(lift_z, SO101_WORKSPACE_MAX_Z - 0.01), steps=50, _caller_authority="operator")
                r_tr = self.low_level_move_ee(sx, sy, TABLE_TOP_Z + 0.16, steps=80, _caller_authority="operator")
                if not r_tr.get("ok"):
                    return dict(r_tr)
                r_dn = self.low_level_move_ee(sx, sy, TABLE_TOP_Z + 0.052, steps=70, _caller_authority="operator")
                if not r_dn.get("ok"):
                    return dict(r_dn)
                self.low_level_move_ee(sx, sy, TABLE_TOP_Z + 0.052, steps=50, _caller_authority="operator")
                g_open = self.low_level_set_gripper(1.0, _caller_authority="operator")
                self.low_level_move_ee(sx, sy, TABLE_TOP_Z + 0.16, steps=60, _caller_authority="operator")
                released_ok = self.low_level_get_robot_state().get("grasped_object_id") is None
                res = {
                    **dict(g_open),
                    "ok": bool(released_ok),
                    "status": "released_and_verified" if released_ok else "release_verification_failed",
                    "released_object_id": prev_held,
                    "staging_xy_m": [round(sx, 4), round(sy, 4)],
                }
        elif act == "go_home":
            res = self.low_level_go_home(_caller_authority="operator")
        else:
            return {"ok": False, "status": "unsupported_manual_action", "detail": f"Unknown manual action `{act}`."}

        out = dict(res)
        out["command_id"] = str(command_id or "")
        out["robot"] = self.low_level_get_robot_state()
        out["scene"] = self.low_level_get_scene_objects()
        return out

    def return_control(
        self,
        *,
        takeover_id: str,
        reconcile_command_ids: Sequence[str] = (),
    ) -> dict[str, Any]:
        with self._lock:
            if self._control_owner != "operator" or self._active_takeover_id != str(takeover_id):
                return {"ok": False, "status": "not_in_operator_control", "control_owner": self._control_owner}
            for cid in reconcile_command_ids:
                self.low_level_query_command_status(str(cid))
            if self._pending_unknown_workstation_cmd is not None:
                return {
                    "ok": False,
                    "status": "handback_blocked_unreconciled",
                    "control_owner": "operator",
                    "pending_command_id": self._pending_unknown_workstation_cmd,
                    "detail": (
                        f"Cannot return control while non-idempotent command `{self._pending_unknown_workstation_cmd}` "
                        "has an unreconciled `unknown` receipt."
                    ),
                }
            self._control_owner = "policy"
            self._active_takeover_id = None
            return {
                "ok": True,
                "status": "control_returned",
                "control_owner": "policy",
                "step_seq": int(self._step_seq),
                "evidence_source": self.evidence_source,
                "robot": self.low_level_get_robot_state(),
                "scene": self.low_level_get_scene_objects(),
            }

    def get_environment_interference_state(self) -> dict[str, Any]:
        """Return configured non-ideal physical disturbances, active occlusion/obstruction state, and event log."""
        with self._lock:
            occl = bool(self._camera_occlusion_state and self._camera_occlusion_state.get("active"))
            return {
                "evidence_source": self.evidence_source,
                "configured": dict(self._persistent_disturbance_cfg),
                "sensor_noise_active": bool(self._sensor_noise_active),
                "domain_randomization_active": bool(self._domain_randomization_active),
                "armed_bump_on_approach": self._armed_bump_on_approach is not None,
                "armed_slip_on_transit": (self._armed_slip_on_transit or {}).get("drop_mode"),
                "camera_occlusion_active": occl,
                "camera_occlusion_reason": (self._camera_occlusion_state or {}).get("reason") if occl else None,
                "events": list(self._interference_events[-15:]),
            }

    def apply_physical_interference(self, *, kind: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Inject simulated physical-world interference or execute a human physical tabletop clearance action."""
        p = dict(params or {})
        act = str(kind or "").strip()
        human_physical_change = False

        with self._lock:
            if act == "configure_environment":
                for key in ("sensor_noise", "domain_randomization", "arm_bump_on_approach"):
                    if key in p:
                        self._persistent_disturbance_cfg[key] = bool(p[key])
                if "arm_slip_on_transit" in p:
                    sm = str(p["arm_slip_on_transit"] or "none")
                    self._persistent_disturbance_cfg["arm_slip_on_transit"] = sm if sm in ("in_workspace", "out_of_reach") else "none"
                if "zone_obstruction" in p:
                    zo = p["zone_obstruction"]
                    self._persistent_disturbance_cfg["zone_obstruction"] = str(zo) if zo in self._low_level_zones() else None
                if "camera_occlusion" in p:
                    co = str(p["camera_occlusion"] or "none")
                    self._persistent_disturbance_cfg["camera_occlusion"] = co if co in ("transient", "persistent") else "none"
                self._sensor_noise_active = bool(self._persistent_disturbance_cfg["sensor_noise"])
                self._domain_randomization_active = bool(self._persistent_disturbance_cfg["domain_randomization"])
                self._armed_bump_on_approach = {"mode": "approach"} if self._persistent_disturbance_cfg["arm_bump_on_approach"] else None
                sm_now = self._persistent_disturbance_cfg["arm_slip_on_transit"]
                self._armed_slip_on_transit = {"drop_mode": sm_now} if sm_now in ("in_workspace", "out_of_reach") else None
                zo_now = self._persistent_disturbance_cfg["zone_obstruction"]
                if zo_now in self._low_level_zones():
                    zx, zy, _ = self._low_level_zones()[zo_now]
                    self._set_free_body_pose("obj-bag-1", zx, zy, TABLE_TOP_Z + 0.026)
                    self._mj.mj_forward(self._model, self._data)
                co_now = self._persistent_disturbance_cfg["camera_occlusion"]
                if co_now == "transient":
                    self._camera_occlusion_state = {"active": True, "remaining_polls": 2, "clear_on_home": True, "reason": "transient_arm_or_hand_occlusion"}
                elif co_now == "persistent":
                    self._camera_occlusion_state = {"active": True, "remaining_polls": None, "clear_on_home": False, "reason": "persistent_camera_occlusion"}
                else:
                    self._camera_occlusion_state = None
            elif act == "bump_object":
                req_oid = str(p.get("object_id") or ("green_cylinder" if self._dual_cup_active else "red_cylinder"))
                bkey = self._resolve_body_key(req_oid) or "obj-cup-a"
                bpos = self._data.xpos[self._body_ids[bkey]].copy()
                bx0, by0, bz0 = float(bpos[0]), float(bpos[1]), float(bpos[2])
                bdx = float(p.get("dx", -0.035))
                bdy = float(p.get("dy", 0.062 if by0 >= 0.0 else -0.062))
                nx = max(0.24, min(0.55, bx0 + bdx))
                ny = max(-0.20, min(0.20, by0 + bdy))
                self._set_free_body_pose(bkey, nx, ny, bz0)
                self._step_seq += 1
                self._mj.mj_forward(self._model, self._data)
                self._interference_events.append(
                    {
                        "kind": "external_object_bump",
                        "object_id": self._public_obj_id(bkey),
                        "from_xy_m": [round(bx0, 4), round(by0, 4)],
                        "to_xy_m": [round(nx, 4), round(ny, 4)],
                        "step_seq": int(self._step_seq),
                    }
                )
            elif act == "force_grasp_slip":
                drop_mode = str(p.get("drop_mode") or "in_workspace")
                if self._grasped_obj_id is not None:
                    dropped = self._grasped_obj_id
                    self._grasped_obj_id = None
                    dx_d, dy_d = (0.52, 0.14) if drop_mode == "out_of_reach" else (0.31, 0.03)
                    self._set_free_body_pose(dropped, dx_d, dy_d, SO101_CUP_REST_Z + 0.002)
                    self._step_seq += 1
                    self._mj.mj_forward(self._model, self._data)
                    self._interference_events.append(
                        {
                            "kind": "grasp_slip_drop",
                            "object_id": self._public_obj_id(dropped),
                            "drop_mode": drop_mode,
                            "dropped_world_m": [dx_d, dy_d, round(SO101_CUP_REST_Z, 4)],
                            "step_seq": int(self._step_seq),
                        }
                    )
                else:
                    self._armed_slip_on_transit = {"drop_mode": drop_mode}
            elif act == "obstruct_zone":
                zid = str(p.get("zone_id") or ("station_pad" if self._active_task_id == "place_and_activate_station" else "target_zone_a"))
                zones = self._low_level_zones()
                if zid not in zones:
                    return {"ok": False, "status": "zone_not_observed", "detail": f"Unknown zone `{zid}`."}
                zx, zy, _ = zones[zid]
                self._set_free_body_pose("obj-bag-1", zx, zy, TABLE_TOP_Z + 0.026)
                self._step_seq += 1
                self._mj.mj_forward(self._model, self._data)
                self._interference_events.append(
                    {"kind": "zone_obstruction", "zone_id": zid, "blocking_object_id": "brown_block", "step_seq": int(self._step_seq)}
                )
            elif act == "occlude_camera":
                mode = str(p.get("mode") or "persistent")
                if mode == "transient":
                    self._camera_occlusion_state = {"active": True, "remaining_polls": int(p.get("polls", 2)), "clear_on_home": True, "reason": "transient_arm_or_hand_occlusion"}
                else:
                    self._camera_occlusion_state = {"active": True, "remaining_polls": None, "clear_on_home": False, "reason": "persistent_camera_occlusion"}
                self._step_seq += 1
                self._interference_events.append({"kind": "camera_occlusion", "mode": mode, "step_seq": int(self._step_seq)})
            elif act == "human_clear_zone":
                self._persistent_disturbance_cfg["zone_obstruction"] = None
                self._set_free_body_pose("obj-bag-1", 0.24, 0.24, TABLE_TOP_Z + 0.026)
                self._step_seq += 1
                self._mj.mj_forward(self._model, self._data)
                human_physical_change = True
                self._interference_events.append({"kind": "human_clear_zone", "cleared_object_id": "brown_block", "step_seq": int(self._step_seq)})
            elif act == "human_move_object_into_workspace":
                req_oid = p.get("object_id")
                bkey = self._resolve_body_key(str(req_oid)) if req_oid else None
                if bkey is None:
                    # Pick whichever tabletop cylinder is currently outside workspace reach
                    for cand_bk in ("obj-cup-b", "obj-cup-a"):
                        pos = self._data.xpos[self._body_ids[cand_bk]]
                        if float(pos[0]) < 1.2 and math.hypot(float(pos[0]) - SO101_BASE_XYZ[0], float(pos[1]) - SO101_BASE_XYZ[1]) > SO101_WORKSPACE_MAX_R:
                            bkey = cand_bk
                            break
                    if bkey is None:
                        bkey = "obj-cup-b" if self._dual_cup_active else "obj-cup-a"
                tx_in = float(p.get("x", 0.31))
                ty_in = float(p.get("y", 0.04))
                self._set_free_body_pose(bkey, tx_in, ty_in, SO101_CUP_REST_Z)
                self._step_seq += 1
                self._mj.mj_forward(self._model, self._data)
                human_physical_change = True
                self._interference_events.append(
                    {"kind": "human_move_object_into_workspace", "object_id": self._public_obj_id(bkey), "to_xy_m": [tx_in, ty_in], "step_seq": int(self._step_seq)}
                )
            elif act == "human_clear_occlusion":
                self._persistent_disturbance_cfg["camera_occlusion"] = "none"
                self._camera_occlusion_state = None
                self._step_seq += 1
                human_physical_change = True
                self._interference_events.append({"kind": "human_clear_occlusion", "step_seq": int(self._step_seq)})
            elif act == "reset_disturbances":
                self._persistent_disturbance_cfg = {
                    "sensor_noise": False,
                    "domain_randomization": False,
                    "arm_bump_on_approach": False,
                    "arm_slip_on_transit": "none",
                    "zone_obstruction": None,
                    "camera_occlusion": "none",
                }
                self._sensor_noise_active = self._default_sensor_noise
                self._domain_randomization_active = self._default_domain_randomization
                self._armed_bump_on_approach = None
                self._armed_slip_on_transit = None
                self._camera_occlusion_state = None
                self._set_free_body_pose("obj-bag-1", 0.24, 0.24, TABLE_TOP_Z + 0.026)
                self._step_seq += 1
                self._mj.mj_forward(self._model, self._data)
                self._interference_events = []
            else:
                return {"ok": False, "status": "unsupported_interference_kind", "detail": f"Unknown interference kind `{act}`."}

        return {
            "ok": True,
            "status": "applied",
            "kind": act,
            "human_physical_scene_change": human_physical_change,
            "environment": self.get_environment_interference_state(),
        }


    # -----------------------------------------------------------------------
    # SIRA Embodiment Backend Plugin Contract (Manifest, URDF Assets, MCP)
    # -----------------------------------------------------------------------

    def list_cameras(self) -> tuple[str, ...]:
        """LeRobot SO-101 realistic 2-camera rig: fixed global front-top + eye-in-hand wrist."""
        return ("front_top", "wrist")

    def set_realtime_pacing(self, enabled: bool) -> None:
        self._realtime_pacing = bool(enabled)

    def _render_rgbd_on_egl_thread(self, camera_name: str) -> dict[str, Any]:
        """Render calibrated RGB + metric depth (m) and exact OpenCV-frame intrinsics/extrinsics."""
        np = self._np
        if self._renderer is None:
            self._renderer = self._mj.Renderer(self._model, height=self._render_height, width=self._render_width)
        with self._lock:
            self._mj.mj_forward(self._model, self._data)
            cam_id = int(self._mj.mj_name2id(self._model, self._mj.mjtObj.mjOBJ_CAMERA, camera_name))
            if cam_id < 0:
                raise ValueError(f"Unknown MuJoCo camera: {camera_name}")
            self._renderer.disable_depth_rendering()
            self._renderer.update_scene(self._data, camera=camera_name)
            rgb = self._renderer.render().copy()
            try:
                self._renderer.enable_depth_rendering()
                self._renderer.update_scene(self._data, camera=camera_name)
                depth_m = self._renderer.render().copy().astype(np.float64)
            finally:
                self._renderer.disable_depth_rendering()

            if self._camera_occlusion_state and self._camera_occlusion_state.get("active"):
                rgb = (rgb.astype(np.float32) * 0.12).astype(np.uint8)
                depth_m.fill(np.nan)

            fovy_deg = float(self._model.cam_fovy[cam_id])
            h, w = int(rgb.shape[0]), int(rgb.shape[1])
            fy = 0.5 * h / math.tan(math.radians(fovy_deg) * 0.5)
            fx = fy
            cx = (w - 1) * 0.5
            cy = (h - 1) * 0.5
            K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

            # MuJoCo camera looks along -Z with +Y up; convert to OpenCV pinhole (+Z forward, +Y down)
            R_mj = self._data.cam_xmat[cam_id].reshape(3, 3).copy()
            t_w = self._data.cam_xpos[cam_id].copy()
            cv_from_mj = np.diag([1.0, -1.0, -1.0])
            T_world_cam = np.eye(4, dtype=np.float64)
            T_world_cam[:3, :3] = R_mj @ cv_from_mj
            T_world_cam[:3, 3] = t_w
            step_seq = int(self._step_seq)

        return {
            "camera": camera_name,
            "mount": "eye_in_hand" if camera_name == "wrist" else "fixed_world",
            "rgb": rgb,
            "depth_m": depth_m,
            "K": K,
            "fovy_deg": round(fovy_deg, 2),
            "aspect": round(float(w) / max(1.0, float(h)), 4),
            "T_world_cam": T_world_cam,
            "step_seq": step_seq,
        }

    def _sim_clock(self) -> tuple[str, int]:
        obs_ns = max(self._last_obs_ns, round(float(self._data.time) * 1e9))
        self._last_obs_ns = obs_ns
        return ("mujoco-time", obs_ns)

    def get_robot_kinematics(self) -> dict[str, Any]:
        """Authoritative 4x4 world transforms for all SO-101 visual meshes (single source of truth; zero frontend FK)."""
        np = self._np
        with self._lock:
            self._mj.mj_forward(self._model, self._data)
            meshes: list[dict[str, Any]] = []
            for g in self._robot_visual_geoms:
                gid = g["geom_id"]
                R_g = self._data.geom_xmat[gid].reshape(3, 3)
                t_g = self._data.geom_xpos[gid]
                # Exact raw-STL -> world transform: R_w = geom_xmat @ R_mesh.T, t_w = geom_xpos - R_w @ mesh_pos
                R_w = R_g @ g["mesh_R_T"]
                t_w = t_g - R_w @ g["mesh_pos"]
                T = np.eye(4, dtype=np.float64)
                T[:3, :3] = R_w
                T[:3, 3] = t_w
                meshes.append(
                    {
                        "body": g["body_name"],
                        "mesh": g["mesh_name"],
                        "asset_path": g["asset_path"],
                        "asset_sha256": g["asset_sha256"],
                        "rgba": g["rgba"],
                        "world_from_mesh": [[round(float(v), 6) for v in row] for row in T.tolist()],
                    }
                )
            tcp = self._data.site_xpos[self._ee_site_id]
            return {
                "robot_model": "lerobot_so101_6dof",
                "evidence_source": self.evidence_source,
                "frame_id": "sim_world",
                "step_seq": int(self._step_seq),
                "reset_seq": int(self._reset_seq),
                "base_pos_m": [round(float(v), 5) for v in SO101_BASE_XYZ],
                "ee_pos_m": [round(float(tcp[0]), 5), round(float(tcp[1]), 5), round(float(tcp[2]), 5)],
                "workspace_bounds_m": {
                    "radial_from_base_min_m": SO101_WORKSPACE_MIN_R,
                    "radial_from_base_max_m": SO101_WORKSPACE_MAX_R,
                    "z_min_m": round(SO101_WORKSPACE_MIN_Z, 4),
                    "z_max_m": round(SO101_WORKSPACE_MAX_Z, 4),
                    "table_top_z_m": round(TABLE_TOP_Z, 4),
                },
                "zones": self._low_level_zones(),
                "meshes": meshes,
            }

    def _capture_rgbd_inputs(
        self,
        *,
        cameras: tuple[str, ...] = ("front_top", "wrist"),
        stride: int = 3,
    ) -> dict[str, Any]:
        """Capture arrays and metadata once for either SDK or remote transport."""
        np = self._np
        raw_frames = [self._render_executor.submit(self._render_rgbd_on_egl_thread, c).result(timeout=10.0) for c in cameras]
        clock_id, obs_ns = self._sim_clock()

        entity_hints: list[dict[str, Any]] = []
        with self._lock:
            for body_key, eid, shape, r_xy, hz in (
                ("obj-cup-a", self._public_obj_id("obj-cup-a") or "red_cylinder", "cylinder", 0.048, 0.065),
                ("obj-cup-b", self._public_obj_id("obj-cup-b") or "green_cylinder", "cylinder", 0.048, 0.065),
                ("obj-bag-1", "brown_block", "box", 0.068, 0.045),
            ):
                bid = self._body_ids.get(body_key)
                if bid is None:
                    continue
                pos = self._data.xpos[bid].copy()
                if float(pos[0]) > 1.2:
                    continue
                rot = self._data.xmat[bid].reshape(3, 3).copy()
                T_se = np.eye(4, dtype=np.float64)
                T_se[:3, :3] = rot
                T_se[:3, 3] = pos
                entity_hints.append(
                    {
                        "entity_id": eid,
                        "scene_from_entity": T_se.tolist(),
                        "shape_class": shape,
                        "crop_radius_xy_m": r_xy,
                        "crop_half_z_m": hz,
                        "source_id": "so101-rgbd-2cam",
                    }
                )
            step_seq = int(self._step_seq)
            reset_seq = int(self._reset_seq)

        return {
            "clock_id": clock_id,
            "observation_ns": int(obs_ns),
            "evidence_source": self.evidence_source,
            "step_seq": step_seq,
            "reset_seq": reset_seq,
            "stride": int(stride),
            "roi_bounds_m": [[0.02, 0.72], [-0.34, 0.34], [TABLE_TOP_Z - 0.008, TABLE_TOP_Z + 0.36]],
            "plane_hint": {
                "owner_id": "tabletop",
                "normal": [0.0, 0.0, 1.0],
                "offset_m": -float(TABLE_TOP_Z),
                "rmse_m": 0.002,
            },
            "entity_hints": entity_hints,
            "frames": raw_frames,
        }

    def capture_rgbd_bundle(
        self,
        *,
        cameras: tuple[str, ...] = ("front_top", "wrist"),
        stride: int = 3,
    ) -> dict[str, Any]:
        """Pure sensor producer: emit calibrated multi-camera RGB-D frames for EvidenceScene Runtime ingestion."""
        np = self._np
        bundle = self._capture_rgbd_inputs(cameras=cameras, stride=stride)
        raw_frames = bundle["frames"]
        encoded_frames: list[dict[str, Any]] = []
        for fr in raw_frames:
            rgb_u8 = np.ascontiguousarray(fr["rgb"], dtype=np.uint8)
            depth_f32 = np.ascontiguousarray(fr["depth_m"], dtype=np.float32)
            encoded_frames.append(
                {
                    "camera_id": fr["camera"],
                    "mount": fr["mount"],
                    "width": int(rgb_u8.shape[1]),
                    "height": int(rgb_u8.shape[0]),
                    "rgb_u8_b64": base64.b64encode(rgb_u8.tobytes()).decode("ascii"),
                    "depth_f32_b64": base64.b64encode(depth_f32.tobytes()).decode("ascii"),
                    "K": fr["K"].tolist(),
                    "world_from_camera": fr["T_world_cam"].tolist(),
                    "fovy_deg": float(fr["fovy_deg"]),
                    "aspect": float(fr["aspect"]),
                }
            )

        bundle["frames"] = encoded_frames
        return bundle

    # -----------------------------------------------------------------------
    # Thin Delegation to EvidenceScene v3 Spatial State Runtime Service
    # (Zero perception/meshing/observability logic owned by SIRA host driver)
    # -----------------------------------------------------------------------

    def _sync_local_es_runtime(self, *, force: bool = False) -> dict[str, Any]:
        rt = self._get_local_es_runtime()
        if rt is None:
            return {
                "schema_version": 0,
                "availability": "unavailable",
                "detail": "EvidenceScene v3 runtime not configured or installed",
            }
        if not force and self._last_synced_step_seq == int(self._step_seq) and rt.store.snapshot().entity_poses:
            return rt.snapshot_dict()
        from evidencescene.spatial_runtime import EntityObservationHint, PlaneHint, RGBDFrameInput

        bundle = self._capture_rgbd_inputs()
        frames = [
            RGBDFrameInput(
                camera_id=frame["camera"], mount=frame["mount"],
                rgb_u8=frame["rgb"], depth_m=frame["depth_m"],
                intrinsics_3x3=frame["K"], world_from_camera_4x4=frame["T_world_cam"],
                fovy_deg=frame["fovy_deg"], aspect=frame["aspect"],
            )
            for frame in bundle["frames"]
        ]
        hints = [
            EntityObservationHint(
                entity_id=h["entity_id"], scene_from_entity_4x4=h["scene_from_entity"],
                shape_class=h["shape_class"], crop_radius_xy_m=h["crop_radius_xy_m"],
                crop_half_z_m=h["crop_half_z_m"], source_id=h["source_id"],
            )
            for h in bundle["entity_hints"]
        ]
        snap = rt.ingest_rgbd_bundle(
            frames,
            clock_id=bundle["clock_id"],
            observation_ns=bundle["observation_ns"],
            evidence_source=bundle["evidence_source"],
            stride=bundle["stride"],
            roi_bounds_m=bundle["roi_bounds_m"],
            plane_hint=PlaneHint(**bundle["plane_hint"]),
            entity_hints=hints,
        )
        self._last_synced_step_seq = int(self._step_seq)
        return snap

    def _read_spatial_snapshot_if_available(self) -> dict[str, Any] | None:
        client = self._get_es_client()
        if client is not None:
            try:
                return client.get_snapshot(refresh=False)
            except Exception:  # noqa: BLE001
                return None
        if self._local_es_runtime is not None:
            return self._local_es_runtime.snapshot_dict()
        return None

    def get_spatial_snapshot_dict(self, *, refresh: bool = False) -> dict[str, Any]:
        """Return canonical EvidenceScene v3 SpatialSnapshot v1 from the EvidenceScene service."""
        client = self._get_es_client()
        if client is not None:
            return client.get_snapshot(refresh=refresh)
        return self._sync_local_es_runtime(force=refresh)

    def reconstruct_scene_evidencescene(
        self,
        *,
        cameras: tuple[str, ...] = ("front_top", "wrist"),
        voxel_size_m: float = 0.009,
        max_points: int = 4200,
        stride: int = 3,
    ) -> dict[str, Any]:
        """Delegate RGB-D reconstruction & SpatialSnapshot query to EvidenceScene v3 Runtime."""
        client = self._get_es_client()
        if client is not None:
            snap = client.get_snapshot(refresh=False)
            surfels = client.get_surfels()
        else:
            snap = self._sync_local_es_runtime(force=False)
            rt = self._get_local_es_runtime()
            surfels = rt.surfels_payload() if rt is not None else {"surfels": [], "voxel_size_m": voxel_size_m}
        table_meta = (snap.get("surfaces") or {}).get("tabletop")
        out = dict(snap)
        out["step_seq"] = int(self._step_seq)
        out["voxel_size_m"] = float(surfels.get("voxel_size_m", voxel_size_m))
        out["surfels"] = list(surfels.get("surfels") or [])
        if table_meta is not None:
            out["measured_mesh"] = dict(table_meta)
        return out

    def low_level_assess_spatial_requirements(
        self,
        entity_id: str = "red_cylinder",
        task_mode: str = "body_grasp",
        *,
        expected_cursor: Mapping[str, Any] | None = None,
        max_age_ms: float = 2000.0,
        max_stddev_m: float | None = None,
        entity_point_m: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        clock_id, ref_ns = self._sim_clock()
        client = self._get_es_client()
        if client is not None:
            return client.assess_spatial_requirements(
                expected_cursor=expected_cursor,
                entity_id=entity_id,
                task_mode=task_mode,
                reference_clock_id=clock_id,
                reference_ns=ref_ns,
                max_age_ms=max_age_ms,
                max_stddev_m=max_stddev_m,
                entity_point_m=entity_point_m,
                refresh=expected_cursor is None,
            )
        if expected_cursor is None:
            self._sync_local_es_runtime(force=False)
        rt = self._get_local_es_runtime()
        if rt is None:
            return {"status": "unavailable_evidence", "detail": "EvidenceScene v3 runtime unavailable"}
        return rt.assess_spatial_requirements(
            expected_cursor=expected_cursor,
            entity_id=entity_id,
            task_mode=task_mode,
            reference_clock_id=clock_id,
            reference_ns=ref_ns,
            max_age_ms=max_age_ms,
            max_stddev_m=max_stddev_m,
            entity_point_m=entity_point_m,
        )

    def low_level_revalidate_spatial_requirements(self, assessment_id: str) -> dict[str, Any]:
        clock_id, ref_ns = self._sim_clock()
        client = self._get_es_client()
        if client is not None:
            return client.revalidate_spatial_requirements(
                assessment_id,
                reference_clock_id=clock_id,
                reference_ns=ref_ns,
            )
        rt = self._get_local_es_runtime()
        if rt is None:
            return {"decision": "hold", "status": "unavailable_evidence", "reason": "evidencescene_unavailable"}
        return rt.revalidate_spatial_requirements(
            assessment_id,
            reference_clock_id=clock_id,
            reference_ns=ref_ns,
        )

    def low_level_release_assessment(self, assessment_id: str) -> dict[str, Any]:
        client = self._get_es_client()
        if client is not None:
            return client.release_assessment(assessment_id)
        runtime = self._get_local_es_runtime()
        return {"released": runtime is not None and runtime.release_assessment(assessment_id)}

    def low_level_evaluate_wrist_viewpoints(
        self,
        assessment_id: str,
        candidates_xyz_m: Sequence[Sequence[float]] | None = None,
    ) -> dict[str, Any]:
        ee_now = self.low_level_get_robot_state()["ee_pos_m"]
        clamped_cands = (
            [list(self.clamp_world_target(float(c[0]), float(c[1]), float(c[2]))) for c in candidates_xyz_m]
            if candidates_xyz_m
            else None
        )
        client = self._get_es_client()
        if client is not None:
            return client.evaluate_viewpoints(
                assessment_id,
                candidates_xyz_m=clamped_cands,
                reference_xyz_m=ee_now,
            )
        rt = self._get_local_es_runtime()
        if rt is None:
            return {"status": "unavailable_evidence", "detail": "EvidenceScene v3 runtime unavailable"}
        return rt.evaluate_viewpoints(
            assessment_id,
            candidates_xyz_m=clamped_cands,
            reference_xyz_m=ee_now,
            clamp_fn=self.clamp_world_target,
        )

    def low_level_select_surface_target(
        self,
        *,
        entity_id: str = "fixed_tabletop",
        point_index: int | None = None,
        target_xyz_m: Sequence[float] | None = None,
        reviewer_id: str = "operator",
        expected_cursor: Mapping[str, Any] | None = None,
        reason: str = "3d_twin_surface_selection",
    ) -> dict[str, Any]:
        client = self._get_es_client()
        if client is not None:
            return client.select_surface_target(
                expected_cursor=expected_cursor,
                entity_id=entity_id,
                point_index=point_index,
                target_xyz_m=target_xyz_m,
                reviewer_id=reviewer_id,
                reason=reason,
            )
        if expected_cursor is None:
            self._sync_local_es_runtime(force=False)
        rt = self._get_local_es_runtime()
        if rt is None:
            return {"ok": False, "status": "unavailable_evidence", "detail": "EvidenceScene v3 runtime unavailable"}
        return rt.select_surface_target(
            expected_cursor=expected_cursor,
            entity_id=entity_id,
            point_index=point_index,
            target_xyz_m=target_xyz_m,
            reviewer_id=reviewer_id,
            reason=reason,
        )

    def embodiment_manifest(self) -> Any:
        from .plugin import EmbodimentManifest

        urdf_path = self._so101_dir / "robot.urdf"
        urdf_sha = digest(urdf_path.read_text(encoding="utf-8"))[:16] if urdf_path.is_file() else ""
        return EmbodimentManifest(
            embodiment_id="trax-mujoco-so101-sim",
            display_name="LeRobot SO-101 (MuJoCo 6-DoF Simulator)",
            evidence_source=self.evidence_source,
            execution_authority="trax-mujoco-so101-sim",
            perception_owner="mujoco-so101-sim",
            urdf_uri="trax://robot/urdf" if urdf_path.is_file() else None,
            urdf_sha256=urdf_sha,
            mesh_base_url="/assets/robot/",
            kinematics_notes="5-DoF arm (STS3215 servos) + 1-DoF moving jaw gripper + wrist camera mount.",
            physics_approximations=(
                "kinematic_proximity_grasp_attach_58mm: gripper closure attaches objects within 58mm XY radius rather than pure contact-friction grasping.",
            ),
        )

    def resolve_robot_asset(self, rel_path: str) -> tuple[bytes, str, str] | None:
        from .plugin import read_safe_robot_asset

        return read_safe_robot_asset(self._so101_dir, rel_path)

    def register_mcp(self, server: Any, lock: threading.RLock) -> None:
        import json as _json
        from .mcp_protocol import MCPResourceSpec, MCPToolSpec
        from .plugin import rewrite_urdf_mesh_uris

        server.set_embodiment_meta({"native_low_level": True})
        server.register_tool(
            MCPToolSpec(
                name="get_robot_state",
                description="Read current 5-DoF joint angles (rad), joint limits, 3D end-effector pose (m), gripper open ratio, grasped object, and workspace bounds.",
                input_schema={"type": "object", "properties": {}, "additionalProperties": False},
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.low_level_get_robot_state(),
        )
        server.register_tool(
            MCPToolSpec(
                name="get_scene_objects",
                description="Read authoritative tabletop objects (`id`, `world_m`, `height_above_table_m`, `grasped`) and named target zones (`target_zone_a`, `target_zone_b`, `station_pad`).",
                input_schema={"type": "object", "properties": {}, "additionalProperties": False},
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.low_level_get_scene_objects(),
        )
        server.register_tool(
            MCPToolSpec(
                name="move_ee",
                description="Move robot end-effector smoothly to Cartesian world pose [x, y, z] in meters via IK. Enforces workspace bounds and returns structured `limit_refusal` BEFORE moving if out of bounds.",
                input_schema={
                    "type": "object",
                    "required": ["x", "y", "z"],
                    "properties": {
                        "x": {"type": "number", "default": 0.33, "description": "World X in meters"},
                        "y": {"type": "number", "default": -0.02, "description": "World Y in meters"},
                        "z": {"type": "number", "default": 1.15, "description": "World Z in meters (tabletop is ~1.00 m)"},
                        "steps": {"type": "integer", "default": 36, "description": "Simulation integration steps (12..80)"},
                    },
                },
                read_only=False,
                idempotent=True,
            ),
            lambda args: self.low_level_move_ee(
                float(args.get("x", 0.33)),
                float(args.get("y", -0.02)),
                float(args.get("z", 1.15)),
                steps=int(args.get("steps", 36)),
            ),
        )
        server.register_tool(
            MCPToolSpec(
                name="set_gripper",
                description="Control SO-101 moving jaw gripper: open_ratio=1.0 (fully open / release) or 0.0 (closed / grasp nearby object within contact radius).",
                input_schema={
                    "type": "object",
                    "required": ["open_ratio"],
                    "properties": {
                        "open_ratio": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.0},
                    },
                },
                read_only=False,
                idempotent=True,
            ),
            lambda args: self.low_level_set_gripper(float(args.get("open_ratio", 0.0))),
        )
        server.register_tool(
            MCPToolSpec(
                name="move_joints",
                description="Command 5-DoF arm joint angles [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll] in radians. Refuses out-of-range joints with `limit_refusal`.",
                input_schema={
                    "type": "object",
                    "required": ["q_rad"],
                    "properties": {
                        "q_rad": {"type": "array", "items": {"type": "number"}, "minItems": 5, "maxItems": 5, "default": [0.0, -0.35, 0.55, 0.95, 0.0]},
                        "steps": {"type": "integer", "default": 32},
                    },
                },
                read_only=False,
                idempotent=True,
            ),
            lambda args: self.low_level_move_joints(list(args.get("q_rad") or [0.0, -0.35, 0.55, 0.95, 0.0]), steps=int(args.get("steps", 32))),
        )
        server.register_tool(
            MCPToolSpec(
                name="go_home",
                description="Retract the SO-101 arm safely to its neutral home joint configuration.",
                input_schema={"type": "object", "properties": {}, "additionalProperties": False},
                read_only=False,
                idempotent=True,
            ),
            lambda args: self.low_level_go_home(),
        )
        server.register_tool(
            MCPToolSpec(
                name="reset_task",
                description="Reset the tabletop environment for a specified task_id (`pick_and_place_zone`, `pick_green_and_place_zone`, `lift_red_object`, `place_and_activate_station`, `pick_ambiguous_cylinder`) and seed.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "task_id": {
                            "type": "string",
                            "default": "pick_and_place_zone",
                            "enum": [
                                "pick_and_place_zone",
                                "pick_green_and_place_zone",
                                "lift_red_object",
                                "place_and_activate_station",
                                "pick_ambiguous_cylinder",
                            ],
                        },
                        "seed": {"type": "integer", "default": 0},
                    },
                },
                read_only=False,
                idempotent=True,
            ),
            lambda args: self.low_level_reset_task(str(args.get("task_id") or "pick_and_place_zone"), seed=int(args.get("seed", 0))),
        )
        server.register_tool(
            MCPToolSpec(
                name="activate_workstation",
                description="NON-IDEMPOTENT: Trigger external workstation actuator once. Must pass a stable `command_id` and reconcile via `query_command_status` if receipt is `unknown`.",
                input_schema={
                    "type": "object",
                    "required": ["command_id"],
                    "properties": {
                        "command_id": {"type": "string", "default": "station-cmd-1"},
                    },
                },
                read_only=False,
                idempotent=False,
                destructive=True,
                requires_reconciliation=True,
            ),
            lambda args: self.low_level_activate_workstation(str(args.get("command_id") or "station-cmd-1")),
        )
        server.register_tool(
            MCPToolSpec(
                name="query_command_status",
                description="Query host ledger for a prior non-idempotent `command_id` to reconcile unknown receipts before any retry.",
                input_schema={
                    "type": "object",
                    "required": ["command_id"],
                    "properties": {"command_id": {"type": "string", "default": "station-cmd-1"}},
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.low_level_query_command_status(str(args.get("command_id") or "station-cmd-1")),
        )
        server.register_tool(
            MCPToolSpec(
                name="verify_task",
                description="Run independent physics-based verification for the active tabletop task.",
                input_schema={
                    "type": "object",
                    "properties": {"task_id": {"type": "string", "default": "pick_and_place_zone"}},
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.low_level_verify_task(args.get("task_id")),
        )
        server.register_tool(
            MCPToolSpec(
                name="assess_spatial_requirements",
                description="Evaluate task-conditioned observability (ker(H) <= ker(J_task)) & freshness via EvidenceScene v3 SceneStore.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "expected_cursor": {"type": "object", "description": "Scene ID, epoch and revision viewed by the caller"},
                        "entity_id": {"type": "string", "default": "red_cylinder"},
                        "task_mode": {
                            "type": "string",
                            "default": "body_grasp",
                            "enum": ["body_grasp", "handle_grasp", "inspect_point", "selected_point"],
                        },
                        "max_age_ms": {"type": "number", "default": 2000.0},
                        "max_stddev_m": {"type": "number"},
                    },
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.low_level_assess_spatial_requirements(
                str(args.get("entity_id") or "red_cylinder"),
                str(args.get("task_mode") or "body_grasp"),
                expected_cursor=args.get("expected_cursor"),
                max_age_ms=float(args.get("max_age_ms", 2000.0)),
                max_stddev_m=float(args["max_stddev_m"]) if args.get("max_stddev_m") is not None else None,
            ),
        )
        server.register_tool(
            MCPToolSpec(
                name="revalidate_spatial_requirements",
                description="Revalidate a pinned assessment_id against the current committed SceneStore cursor before actuation.",
                input_schema={
                    "type": "object",
                    "required": ["assessment_id"],
                    "properties": {"assessment_id": {"type": "string"}},
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.low_level_revalidate_spatial_requirements(str(args.get("assessment_id") or "")),
        )
        server.register_tool(
            MCPToolSpec(
                name="release_assessment",
                description="Release the pinned scene snapshot when a plan finishes or is superseded.",
                input_schema={"type": "object", "required": ["assessment_id"],
                              "properties": {"assessment_id": {"type": "string"}}},
                read_only=False, idempotent=True,
            ),
            lambda args: self.low_level_release_assessment(str(args.get("assessment_id") or "")),
        )
        server.register_tool(
            MCPToolSpec(
                name="evaluate_wrist_viewpoints",
                description="Active perception forecast (H + B^T B) over reachable SO-101 wrist camera poses via EvidenceScene v3.",
                input_schema={
                    "type": "object",
                    "required": ["assessment_id"],
                    "properties": {
                        "assessment_id": {"type": "string"},
                        "candidates_xyz_m": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                    },
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.low_level_evaluate_wrist_viewpoints(
                str(args.get("assessment_id") or ""),
                candidates_xyz_m=args.get("candidates_xyz_m"),
            ),
        )
        server.register_tool(
            MCPToolSpec(
                name="select_surface_target",
                description="Commit a provenance-tagged surface vertex selection into EvidenceScene v3 SceneStore.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "expected_cursor": {"type": "object", "description": "Scene ID, epoch and revision viewed by the caller"},
                        "entity_id": {"type": "string", "default": "fixed_tabletop"},
                        "point_index": {"type": "integer"},
                        "target_xyz_m": {"type": "array", "items": {"type": "number"}},
                        "reviewer_id": {"type": "string", "default": "operator"},
                        "reason": {"type": "string", "default": "3d_twin_surface_selection"},
                    },
                },
                read_only=False,
                idempotent=False,
            ),
            lambda args: self.low_level_select_surface_target(
                expected_cursor=args.get("expected_cursor"),
                entity_id=str(args.get("entity_id") or "fixed_tabletop"),
                point_index=int(args["point_index"]) if args.get("point_index") is not None else None,
                target_xyz_m=args.get("target_xyz_m"),
                reviewer_id=str(args.get("reviewer_id") or "operator"),
                reason=str(args.get("reason") or "3d_twin_surface_selection"),
            ),
        )
        server.register_resource(
            MCPResourceSpec(
                uri="trax://scene/state",
                name="Live Robot & Tabletop Scene State",
                description="Authoritative SO-101 joint/EE state and tabletop object poses.",
                mime_type="application/json",
            ),
            lambda: (
                "application/json",
                _json.dumps(
                    {
                        "robot": self.low_level_get_robot_state(),
                        "scene": self.low_level_get_scene_objects(),
                        "tasks": self.low_level_task_catalog(),
                    },
                    indent=2,
                ),
            ),
        )
        urdf_file = self._so101_dir / "robot.urdf"
        if urdf_file.is_file():
            server.register_resource(
                MCPResourceSpec(
                    uri="trax://robot/urdf",
                    name="LeRobot SO-101 URDF Description",
                    description="Authoritative SO-101 URDF XML with rewritten /assets/robot/ mesh URIs.",
                    mime_type="application/xml",
                ),
                lambda p=urdf_file: (
                    "application/xml",
                    rewrite_urdf_mesh_uris(p.read_text(encoding="utf-8"), asset_url_prefix="/assets/robot"),
                ),
            )
        server.register_resource(
            MCPResourceSpec(
                uri="trax://scene/reconstruction",
                name="EvidenceScene 3D Surfel Reconstruction",
                description="Multi-camera calibrated RGB-D surfel fusion & 6-DoF Schur observability via EvidenceScene.",
                mime_type="application/json",
            ),
            lambda: ("application/json", _json.dumps(self.reconstruct_scene_evidencescene())),
        )
        server.register_resource(
            MCPResourceSpec(
                uri="trax://scene/snapshot",
                name="EvidenceScene v3 Canonical SpatialSnapshot",
                description="Committed Schema v1 SpatialSnapshot (cursor, clock_id, entities, observability, selected target).",
                mime_type="application/json",
            ),
            lambda: ("application/json", _json.dumps(self.get_spatial_snapshot_dict())),
        )


def create_so101_backend(config: SceneConfig) -> MuJoCoSO101HostDriver:
    """Entry-point factory for `trax.backends` (`mujoco_so101`)."""
    return MuJoCoSO101HostDriver(config)
