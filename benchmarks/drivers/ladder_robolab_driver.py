"""LADDER RoboLab (Isaac / Franka + 2F-85) Plane-1 simulator driver.

The existing Isaac process owns FK, encoders, RGB-D calibration and native
task evaluation. Only the harness sees its score envelope. One process serves
all resets. Each seeded reset builds a fresh scene in that process.
Self-mask geometry follows the sensed arm joints and the nominal USD mimic linkage.
The process factory receives the first task name and returns a multi-task call/close bus.
Use as a context manager to release that process at the end of the run.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from math import pi

import numpy as np
from scipy.spatial.transform import Rotation

from sira.robot_driver import EmbodimentSpec

from ._ladder_arm import (
    ArmSample,
    SingleArmDriver,
    calibrated_frame,
    joint_frames,
    link_capsule,
)


def _start_process(_first_task):
    from benchmarks.ladder_robolab_sim_server import RoboLabSimProcess

    return RoboLabSimProcess(tasks=["all"])


def _array(packet, dtype):
    if np.dtype(packet["dtype"]) != np.dtype(dtype):
        raise ValueError("unexpected RoboLab array dtype")
    return np.frombuffer(packet["data"], dtype=dtype).reshape(packet["shape"])


# droid.py resets finger_joint at zero. Applying the 2F-85 USD joint
# frames to the inward pad faces puts them at link8 z=129.27..167.27 mm
# when open. Define a rigid approach TCP at their midpoint; the physical
# pad centers advance during closure while this command frame stays fixed.
_OPEN_PAD_TCP_M = 0.14827
# On the composition rig the oak top is at base z=0. In the nominal
# top-down pose the USD mimic linkage reaches its deepest edge (~181.002
# mm at ~40.5 degrees) BEFORE the 45-degree closed stop. Keep at least
# the existing 5 mm nominal clearance throughout the stroke (round up).
_MIN_TCP_Z_M = 0.038

# LADDER's robots/panda/robot.urdf (also the source of the bus flange FK).
_PANDA_CHAIN = (
    ((0, 0, 0.333), 0, "z"),
    ((0, 0, 0), -pi / 2, "z"),
    ((0, -0.316, 0), pi / 2, "z"),
    ((0.0825, 0, 0), pi / 2, "z"),
    ((-0.0825, 0.384, 0), -pi / 2, "z"),
    ((0, 0, 0), pi / 2, "z"),
    ((0.088, 0, 0), pi / 2, "z"),
)
_PANDA_LIMITS = ((-2.8973, 2.8973), (-1.7628, 1.7628), (-2.8973, 2.8973), (-3.0718, -0.0698), (-2.8973, 2.8973), (-0.0175, 3.7525), (-2.8973, 2.8973))
_PANDA_FLANGE_IN_LINK7 = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.107], [0.0, 0.0, 0.0, 1.0]])

# Each URDF *_sc cylinder and its spherical end caps form one capsule.
# The final segment runs from wrist to the fixed link8 adapter.
_PANDA_CAPSULES = (
    (0, (-0.09, 0, 0.06), (-0.06, 0, 0.06), 0.09),
    (1, (0, 0, -0.333), (0, 0, -0.05), 0.09),
    (2, (0, 0, -0.06), (0, 0, 0.06), 0.09),
    (3, (0, 0, -0.22), (0, 0, -0.07), 0.09),
    (4, (0, 0, -0.06), (0, 0, 0.06), 0.09),
    (5, (0, 0, -0.31), (0, 0, -0.21), 0.09),
    (5, (0, 0.08, -0.20), (0, 0.08, -0.06), 0.055),
    (6, (0, 0, -0.07), (0, 0, 0.01), 0.08),
    (7, (0, 0, -0.06), (0, 0, 0.08), 0.07),
    (7, (0.055, 0, 0.082), (0.065, 0, 0.082), 0.06),
    (7, (0, 0, 0.08), (0, 0, 0.107), 0.03),
)


def _robotiq_capsules(flange, openness):
    # Zero-angle joint centers from the mounted 2F-85 USD joint frames,
    # expressed at link8 on the +Y side. The mimic linkage keeps the pad
    # parallel as the distal pin rotates about the outer knuckle's base pin.
    outer_pin = np.array([0, 0.03060114, 0.07283654])
    distal_pin = np.array([0, 0.06775850, 0.11625939])
    inner_pin = np.array([0, 0.04985706, 0.12277409])
    inner_base = inner_pin - (distal_pin - outer_pin)
    rotation = Rotation.from_euler("x", (1 - openness) * pi / 4).as_matrix()
    outer = np.eye(4)
    outer[:3, :3] = rotation
    outer[:3, 3] = outer_pin - rotation @ outer_pin
    inner = outer.copy()
    inner[:3, 3] = inner_base - rotation @ inner_base
    pad = np.eye(4)
    pad[:3, 3] = rotation @ (distal_pin - outer_pin) - (distal_pin - outer_pin)

    caps = [link_capsule(flange, (0, 0, 0.038), (0, 0, 0.070), 0.038)]
    for side in (-1, 1):
        mirrored = flange @ np.diag([1, side, 1, 1])
        # Outer knuckle, outer finger, inner knuckle and pad carrier.
        for frame, a, b, r in (
            (outer, outer_pin, (0, 0.061, 0.073), 0.011),
            (outer, (0, 0.061, 0.073), distal_pin, 0.014),
            (inner, inner_base, inner_pin, 0.014),
            (pad, distal_pin, (0, 0.053, 0.132), 0.013),
        ):
            caps.append(link_capsule(mirrored @ frame, a, b, r))
        # Mesh spans 42.50..61.66 mm laterally and 129.27..167.27 mm
        # axially at zero. Preserve its inner contact plane at every angle.
        pad_frame = mirrored @ pad
        for x in (-0.003, 0.003):
            caps.append(
                link_capsule(
                    pad_frame, (x, 0.05208, 0.13885), (x, 0.05208, 0.15769), 0.00958
                )
            )
    return caps


class LadderRoboLabDriver(SingleArmDriver):
    def __init__(self, *, process_factory=_start_process):
        super().__init__(
            EmbodimentSpec(
                embodiment_id="ladder-robolab-franka",
                arm_dof=7,
                cameras=("scene_cam", "wrist_cam"),
                workspace_bounds_m={
                    "x": [-0.10, 0.78],
                    "y": [-0.50, 0.50],
                    "z": [_MIN_TCP_Z_M, 0.90],
                },
                max_jaw_width_m=0.085,
                jaw_symmetry_period_rad=pi,
                control_hz=15,
            ),
            offset_m=_OPEN_PAD_TCP_M,
            max_step_m=0.02,
            # FrankaKinematics reports panda_link8. The mounted 2F-85 USD
            # maps its lateral Y axis to -Y in link8 (up to jaw symmetry).
            jaw_axis_in_flange=(0.0, -1.0, 0.0),
            binary_gripper=True,
            urdf_chain=_PANDA_CHAIN,
            joint_limits=_PANDA_LIMITS,
            flange_in_last=_PANDA_FLANGE_IN_LINK7,
        )
        self._factory = process_factory
        self._bus = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        with self._lock:
            self._state = None
            self._close_bus()

    def _close_bus(self):
        bus, self._bus = self._bus, None
        if bus is not None:
            bus.close()

    def _call(self, **request):
        try:
            reply = self._bus.call(request)
        except Exception:
            # A failed REQ/REP exchange cannot safely carry a subsequent reset.
            self._uncertain = True
            self._close_bus()
            raise
        if reply.get("ok") is not True:
            raise RuntimeError("RoboLab rejected bus request")
        return reply

    def _sample(self, reply):
        return ArmSample(
            np.asarray(reply["eef_pose"], dtype=float),
            float(reply["gripper_openness"]),
            np.asarray(reply["joints"], dtype=float).reshape(7),
            str(reply["instruction"]),
            int(reply["step_count"]),
            int(reply["max_steps"]),
            bool(reply["harness"]["truncated"]),
        )

    def _reset_bus(self, task_id, seed):
        if not isinstance(task_id, str) or not re.fullmatch(r"[A-Za-z0-9_]+", task_id):
            raise ValueError("invalid simulator task identifier")
        if self._bus is None:
            self._bus = self._factory(task_id)
        try:
            reply = self._call(
                cmd="reset", task=task_id, seed=int(seed), return_images=False
            )
            self._harness = reply["harness"]
            rtid, rsd = reply.get("task_id"), reply.get("seed")
            if type(task_id) is str and type(seed) is int and type(rtid) is str and type(rsd) is int and rtid == task_id and rsd == seed:
                self._backend_episode = (rtid, rsd)
            return self._sample(reply)
        except Exception:
            self._close_bus()
            raise

    def _send(self, flange, grip):
        reply = self._call(
            cmd="step_action",
            eef_pose=flange.tolist(),
            gripper=grip,
            return_images=False,
        )
        self._harness = reply["harness"]
        return self._sample(reply)

    def _frames(self, state):
        reply = self._call(cmd="get_images")
        current = self._sample(reply)
        if (
            current.step != state.step
            or current.limit != state.limit
            or current.instruction != state.instruction
            or not np.array_equal(current.joints, state.joints)
            or not np.array_equal(current.flange, state.flange)
            or current.openness != state.openness
        ):
            self._uncertain = True
            raise RuntimeError("sensor sample belongs to a different simulator state")
        frames = []
        for camera, mount in (("scene_cam", "fixed_world"), ("wrist_cam", "wrist")):
            packet = reply.get(camera)
            if packet is None and camera == "wrist_cam":
                continue
            if not isinstance(packet, Mapping):
                raise TypeError(f"missing calibrated camera: {camera}")
            depth = _array(packet["depth_m"], np.float32)
            # EvidenceScene accepts NaN and +inf for open backdrops. Only +inf
            # is a verified RTX no-hit; zero, NaN and negative values are invalid.
            open_backdrop = packet.get("far_plane_is_free_space") is True and bool(
                (depth > 0).all()
                and np.isfinite(depth).any()
                and np.isposinf(depth).any()
            )
            frames.append(
                calibrated_frame(
                    camera,
                    _array(packet["rgb"], np.uint8),
                    depth,
                    _array(packet["intrinsics"], np.float64),
                    _array(packet["base_from_camera"], np.float64),
                    mount=mount,
                    far_plane_is_free_space=open_backdrop,
                )
            )
        return tuple(frames)

    def _robot_link_capsules(self, state):
        frames = joint_frames(state.joints, _PANDA_CHAIN)
        caps = [link_capsule(frames[i], a, b, r) for i, a, b, r in _PANDA_CAPSULES]
        caps.extend(_robotiq_capsules(state.flange, state.openness))
        return tuple(caps)

    def _verification(self):
        h = self._harness
        return {
            "passed": bool(h["done"]),
            "any_step_done": bool(h["any_step_done"]),
            "metrics": {
                "num_subgoals_complete": int(h["subgoals_done"]),
                "max_subgoals_complete": int(h["max_subgoals_done"]),
                "num_subgoals_total": int(h["subgoals_total"]),
            },
        }
