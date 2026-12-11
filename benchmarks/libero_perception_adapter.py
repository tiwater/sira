"""LIBERO / Franka Panda benchmark camera & wrist self-occlusion helpers.

Relocated out of `src/sira/transport_perception.py` to keep `src/sira/` strictly
embodiment- and benchmark-agnostic (`AGENTS.md` Rules 1 & 2).
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from evidencescene.spatial_relations import (
    CalibratedCameraObservation,
    quat_wxyz_to_rotation_matrix,
)


def panda_wrist_valid_mask(
    depth_m: np.ndarray,
    *,
    mask_bottom_rows: int = 36,
    min_object_depth_m: float = 0.105,
) -> np.ndarray:
    """Host-specific self-occlusion mask for Panda eye-in-hand camera (excludes gripper fingers)."""
    d = np.asarray(depth_m, dtype=np.float64)
    mask = np.isfinite(d) & (d > min_object_depth_m) & (d < 5.0)
    if mask_bottom_rows > 0:
        h = d.shape[0]
        mask[max(0, h - mask_bottom_rows) :, :] = False
    return mask


def infer_panda_tcp_from_wrist_camera(
    wrist_obs: CalibratedCameraObservation,
    *,
    optical_axis_offset_m: float = 0.130,
) -> tuple[float, float, float]:
    """Host-specific fallback estimating Panda fingertip TCP from wrist camera mount extrinsics."""
    rot = quat_wxyz_to_rotation_matrix(wrist_obs.camera_quaternion_wxyz)
    look_dir = -rot[:, 2] if wrist_obs.camera_convention == "opengl" else rot[:, 2]
    tcp = np.asarray(wrist_obs.camera_position_m, dtype=np.float64) + float(optical_axis_offset_m) * look_dir
    return (float(tcp[0]), float(tcp[1]), float(tcp[2]))


def build_libero_camera_observations(
    *,
    obs: Mapping[str, Any],
    observation_id_prefix: str,
    sensor_clock_id: str,
    observation_ns: int | None,
    fixed_camera: str = "agentview",
    wrist_camera: str = "robot0_eye_in_hand",
    wrist_mask_bottom_rows: int = 36,
    wrist_min_object_depth_m: float = 0.105,
) -> dict[str, CalibratedCameraObservation]:
    """Convert a live LIBERO observation dictionary into EvidenceScene calibrated views."""
    views: dict[str, CalibratedCameraObservation] = {}
    for cam_id, role in ((fixed_camera, "static"), (wrist_camera, "wrist")):
        if cam_id not in obs or f"{cam_id}_depth_m" not in obs:
            continue
        depth = np.asarray(obs[f"{cam_id}_depth_m"], dtype=np.float64)
        valid_mask = (
            panda_wrist_valid_mask(
                depth,
                mask_bottom_rows=wrist_mask_bottom_rows,
                min_object_depth_m=wrist_min_object_depth_m,
            )
            if role == "wrist"
            else None
        )
        views[cam_id] = CalibratedCameraObservation(
            camera_id=cam_id,
            observation_id=f"{observation_id_prefix}_{cam_id}",
            rgb=np.asarray(obs[cam_id], dtype=np.uint8),
            depth_m=depth,
            intrinsics_matrix=np.asarray(obs["camera_intrinsics"][cam_id]["matrix"], dtype=np.float64),
            camera_position_m=tuple(float(v) for v in obs["camera_poses"][cam_id]["position_m"]),
            camera_quaternion_wxyz=tuple(float(v) for v in obs["camera_poses"][cam_id]["quaternion_wxyz"]),
            sensor_clock_id=sensor_clock_id,
            observation_ns=observation_ns,
            camera_convention="opengl",
            min_depth_m=0.05,
            max_depth_m=5.0,
            valid_mask=valid_mask,
            camera_role=role,
        )
    return views
