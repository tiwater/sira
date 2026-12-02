"""Register a training contact in fresh RGB and retarget one simulator acquisition."""

import argparse
import hashlib
import io
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares

from .object_registration import plane_projection, project
from .planar_part import locate


def freeze(demo, robot, output):
    import h5py
    from PIL import Image
    from hybrid_rollout.robodojo.robodojo_server.video_projection import (
        finger_visual_anchor,
    )
    from .evaluate_registration import _closure, _project

    urdf = robot / "X5A.urdf"
    anchor, _ = finger_visual_anchor(urdf)
    with demo.open("rb") as stream:
        identity = hashlib.file_digest(stream, "sha256").hexdigest()
    sides = ("left", "right")
    with h5py.File(demo) as f:
        edges = []
        for side in sides:
            grips = f[f"action/{side}_ee_joint_states"][:, 0] < 0.5
            if (grips[1:] & ~grips[:-1]).any():
                edges.append((*_closure(f, side, anchor), side))
        close, world, side = min(edges, key=lambda e: e[0])
        if sum(e[0] == close for e in edges) != 1:
            raise ValueError("Ambiguous first acquisition")
        grip = f[f"action/{side}_ee_joint_states"][:, 0]
        release = int(close + np.flatnonzero(grip[close:] >= 0.5)[0])
        z = f[f"state/{side}_ee_poses"][:close, 2]
        apex = int(z.argmax())
        if not 0 < apex < close:
            raise ValueError("No demonstrated open approach apex")
        with output.open("xb") as stream:
            np.savez_compressed(
                stream,
                source_episode=identity,
                arm=side,
                close=close,
                release=release,
                apex=apex,
                anchor=anchor,
                world=world,
                pixel=_project(f, world),
                camera=f["vision/cam_head/extrinsic_matrix"][0],
                intrinsic=f["vision/cam_head/intrinsic_matrix"][()],
                image=np.asarray(
                    Image.open(
                        io.BytesIO(bytes(f["vision/cam_head/colors"][0]))
                    ).convert("RGB")
                ),
                urdf_sha256=hashlib.sha256(urdf.read_bytes()).hexdigest(),
            )


def metric_yaw(footprint, source_pixel, target_pixel, angle_deg, plane):
    """Convert an OpenCV image rotation to yaw on the calibrated grasp plane."""
    y, x = np.nonzero(footprint)
    if len(x) < 3:
        raise ValueError("Insufficient support for a grasp axis")
    values, vectors = np.linalg.eigh(np.cov(np.stack((x, y))))
    if values[-1] < 2 * max(values[0], 1):
        raise ValueError("No distinct source longitudinal axis")
    axis = vectors[:, -1]
    rad = np.deg2rad(angle_deg)
    rotation = np.array([[np.cos(rad), np.sin(rad)], [-np.sin(rad), np.cos(rad)]])
    inverse = np.linalg.inv(plane)
    def direction(point, image_axis):
        return project(inverse, point + image_axis) - project(inverse, point - image_axis)
    a = direction(np.asarray(source_pixel), axis)
    b = direction(np.asarray(target_pixel), rotation @ axis)
    return float(np.arctan2(a[0]*b[1] - a[1]*b[0], a @ b))


def retarget(actions, ref, rgb, initial, robot, *, wrist_preservation_m=0., parent_detector=None):
    import yaml
    from hybrid_rollout.robodojo.robodojo_server.kinematics import ArmFK
    from hybrid_rollout.robodojo.robodojo_server.action_edit_kinematics import transform
    from hybrid_rollout.robodojo.robodojo_server.self_collision import (
        RobotSelfCollision,
    )

    if not np.isfinite(wrist_preservation_m) or wrist_preservation_m < 0:
        raise ValueError("Invalid wrist attitude cost")
    parent = None
    if "parent_label" in ref:
        from PIL import Image
        if parent_detector is None or "footprint" in ref:
            raise ValueError("Parent-constrained planar registration needs a detector")
        label = str(ref["parent_label"])
        parents = [d for d in parent_detector(Image.fromarray(rgb), [label]) if d["label"] == label]
        if len(parents) != 1:
            raise ValueError("Expected one visible parent object")
        parent = parents[0]
    if "footprint" in ref:
        from .silhouette_grasp import locate as match_shape
        if str(ref.get("registration_method", "")) == "isolated_component":
            from .silhouette_grasp import locate_instance as match_shape
        hit = match_shape(ref["image"], rgb, ref["footprint"], ref["pixel"])
        if abs((hit["angle_deg"] + 180) % 360 - 180) > float(ref["max_angle_deg"]):
            raise ValueError("Tool rotation exceeds the declared acquisition envelope")
    else:
        hit = locate(ref["image"], rgb, ref["pixel"],
                     outline_epsilon=float(ref.get("outline_epsilon", 0.025)),
                     target_bounds=parent["box"] if parent else None)
    plane = plane_projection(ref["camera"], ref["intrinsic"], ref["world"][2])
    yaw = None
    if bool(ref.get("align_grasp_yaw", False)):
        yaw = metric_yaw(ref["footprint"], ref["pixel"], hit["pixel"], hit["angle_deg"], plane)
    shift = np.r_[project(np.linalg.inv(plane), hit["pixel"]) - ref["world"][:2], 0.0]
    if not np.isfinite(shift).all() or np.linalg.norm(shift) > 0.30:
        raise ValueError("Translation is outside the development envelope")
    cfg = yaml.safe_load((robot / "robot_config.yml").read_text())
    urdf = robot / cfg["urdf_path"]
    names = cfg["arm_joints_name"]
    if hashlib.sha256(urdf.read_bytes()).hexdigest() != str(ref["urdf_sha256"]):
        raise ValueError("Robot geometry changed since the skill was frozen")
    side = ("left", "right").index(str(ref["arm"]))
    joints = slice(side * 7, side * 7 + 6)
    fk = ArmFK(urdf, names, cfg["base_link"], cfg["ee_link"])
    guard = RobotSelfCollision(
        urdf, robot / "curobo.yml", names, cfg["base_link"], usd=robot / "ARX.usd"
    )
    tags = {
        j.get("name"): j.find("limit")
        for j in ET.parse(urdf).getroot().findall("joint")
    }
    bounds = np.array(
        [[float(tags[n].get(k)) for n in names] for k in ("lower", "upper")]
    )
    measured = transform(
        initial["eef_positions"][side], initial["eef_quaternions_wxyz"][side]
    )
    root = measured @ np.linalg.inv(fk.matrix(initial["states"][joints]))
    apex, close, end = (int(ref[k]) for k in ("apex", "close", "release"))
    out = actions.copy()
    last = np.array(initial["states"][joints])
    offset = np.zeros(6)
    errors = []
    angles = []
    anchor = ref["anchor"]
    for i in range(end + 1):
        q = actions[i, joints].astype(float)
        T = root @ fk.matrix(q)
        w = min(1.0, i / apex) if i <= close else (end - i) / (end - close)
        w = w * w * w * (10 + w * (-15 + 6 * w))
        tip = T[:3, 3] + T[:3, :3] @ anchor + w * shift
        attitude = T[:3, :3]
        if yaw is not None:
            theta = w * yaw
            c, s = np.cos(theta), np.sin(theta)
            rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            attitude = rotation @ attitude
            if bool(ref.get("rotate_approach", False)):
                offset_tip = tip - w*shift - ref["world"]
                tip = ref["world"] + rotation @ offset_tip + w*shift
        axis = attitude[:, 1]

        def residual(v):
            m = root @ fk.matrix(v)
            return np.r_[
                m[:3, 3] + m[:3, :3] @ anchor - tip,
                0.10 * (m[:3, 1] - axis),
                wrist_preservation_m * (m[:3, 0] - attitude[:, 0]) if wrist_preservation_m else np.empty(0),
                0.005 * (v - q),
                0.002 * (v - q - offset),
            ]

        lower = np.maximum(bounds[0], last - 0.149)
        upper = np.minimum(bounds[1], last + 0.149)
        fit = least_squares(
            residual,
            np.clip(q + offset, lower, upper),
            bounds=(lower, upper),
            max_nfev=60,
        )
        revised = q if i in (0, end) else fit.x
        m = root @ fk.matrix(revised)
        dp = float(np.linalg.norm(m[:3, 3] + m[:3, :3] @ anchor - tip))
        angle = float(np.rad2deg(np.arccos(np.clip(m[:3, 1] @ axis, -1, 1))))
        if dp > 0.003 or angle > 3.0 or np.max(abs(revised - last)) > 0.15:
            raise ValueError(
                f"Unresolved approach at frame {i}: center={dp:.5f} m, axis={angle:.2f} deg"
            )
        guard.validate_path(np.stack([last, revised]))
        out[i, joints] = revised
        last = revised
        offset = revised - q
        errors.append(dp)
        angles.append(angle)
    return out, dict(
        **({"grasp_yaw_deg": float(np.rad2deg(yaw))} if yaw is not None else {}),
        **({"parent_detection": parent} if parent else {}),
        candidate=hit,
        shift_m=shift.tolist(),
        changed_arm=str(ref["arm"]),
        apex=apex,
        close=close,
        restore=end,
        max_center_error_m=max(errors),
        max_axis_error_deg=max(angles),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("demo", "robot", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    freeze(a.demo, a.robot, a.output)
