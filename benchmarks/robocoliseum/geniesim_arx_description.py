"""Read-only tool geometry for the Genie Sim ARX-One backend."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from sira.plugin import EmbodimentManifest


def _vector(values, size):
    arr = np.asarray(values)
    if arr.shape != (size,) or arr.dtype.kind not in "iuf" or not np.isfinite(arr).all():
        raise ValueError(f"expected {size} finite coordinates")
    return arr


@dataclass(frozen=True)
class ToolFrame:
    flange: str
    center: str
    translation: np.ndarray
    rotation: Rotation


@dataclass(frozen=True)
class ArxToolDescription:
    urdf_sha256: str
    arms: dict[str, ToolFrame]

    @classmethod
    def from_urdf(cls, path: Path) -> ArxToolDescription:
        data = path.read_bytes()
        robot = ET.fromstring(data)
        if robot.tag != "robot":
            raise ValueError("expected a URDF robot")
        links = {node.get("name") for node in robot.findall("link")}
        arms = {}
        for arm, side in (("left_arm", "l"), ("right_arm", "r")):
            flange = f"arm_{side}_end_link"
            base = f"gripper_{side}_base_link"
            center = f"gripper_{side}_center"
            translation = np.zeros(3)
            rotation = Rotation.identity()
            for parent, child in ((flange, base), (base, center)):
                joints = [
                    joint for joint in robot.findall("joint")
                    if joint.find(f"child[@link='{child}']") is not None
                ]
                if (parent not in links or child not in links or len(joints) != 1
                        or joints[0].get("type") != "fixed"
                        or joints[0].find(f"parent[@link='{parent}']") is None):
                    raise ValueError(f"expected a unique fixed URDF joint from {parent} to {child}")
                origin = joints[0].find("origin")
                attrs = {} if origin is None else origin.attrib
                xyz, rpy = (
                    _vector([float(x) for x in attrs.get(key, "0 0 0").split()], 3)
                    for key in ("xyz", "rpy")
                )
                translation += rotation.apply(xyz)
                rotation = rotation * Rotation.from_euler("xyz", rpy)
            arms[arm] = ToolFrame(flange, center, translation, rotation)
        return cls(hashlib.sha256(data).hexdigest(), arms)

    def manifest(self) -> EmbodimentManifest:
        return EmbodimentManifest(
            embodiment_id="arx_sim/arx_gripper",
            display_name="Genie Sim ARX-One",
            evidence_source="simulator",
            execution_authority="Genie Sim",
            perception_owner="Genie Sim (pilot RGB)",
            urdf_sha256=self.urdf_sha256,
            kinematics_notes=("end_pose.base_link reports flange poses in metres and xyzw. "
                              "Tool transforms map center-local coordinates into the flange frame."),
            extra={"tool_frames": {
                arm: {"parent_link": frame.flange, "child_link": frame.center,
                      "translation_m": frame.translation.tolist(), "quaternion_xyzw": frame.rotation.as_quat().tolist()}
                for arm, frame in self.arms.items()
            }},
        )

    def observation(self, end_pose: dict | None) -> dict:
        base = (end_pose or {}).get("base_link") or {}
        centers = {}
        for arm, frame in self.arms.items():
            flange = base.get(arm) or {}
            values = (flange.get("position"), flange.get("orientation"))
            if any(v is None or (isinstance(v, list) and len(v) == 0) for v in values):
                centers[arm] = None
                continue
            xyz = _vector(flange["position"], 3)
            quat = _vector(flange["orientation"], 4)
            if abs(float(np.linalg.norm(quat)) - 1) > 1e-4:
                raise ValueError(f"invalid {arm} flange quaternion")
            rotation = Rotation.from_quat(quat)
            centers[arm] = {
                "flange_link": frame.flange,
                "link": frame.center,
                "position_m": (xyz + rotation.apply(frame.translation)).tolist(),
                "quaternion_xyzw": (rotation * frame.rotation).as_quat().tolist(),
            }
        return {"derived_from": "end_pose.base_link flange readbacks and fixed URDF joints",
                "reference_frame": "base_link", "urdf_sha256": self.urdf_sha256, "centers": centers}
