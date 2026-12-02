"""Development ablation for camera registration during a free-hand acquisition.

The host owns observation images, pose receipts and actuation. The frozen
training grasp plane supplies a motion prior, never a measured contact state.
"""
import numpy as np

from .demonstration import ARMS
from .object_registration import plane_projection, project
from .regrasp_phase import correspondence, handover_acquisitions


class AcquisitionReference:
    def __init__(self, path, plan):
        with np.load(path, allow_pickle=False) as archive:
            self.ref = dict(archive)
        self.phase = {key: int(self.ref[key]) for key in ("release", "observe", "close")}
        self.phase.update({key: str(self.ref[key]) for key in ("arm", "peer")})
        if (str(self.ref["source_sha256"]) != plan["source_sha256"]
                or self.phase not in handover_acquisitions(plan)):
            raise ValueError("Acquisition reference differs from the frozen demonstration")
        self.result = None

    def align(self, plan, packet, previous):
        import cv2

        prior, decision = previous
        receipt = packet["previous_result"]
        target = decision["response"]["target"]
        arm, peer = self.phase["arm"], self.phase["peer"]
        if ((receipt["start_tick"], receipt["end_tick"]) != (prior["step_id"], packet["step_id"])
                or any(receipt["response"][k] != decision["response"][k]
                       for k in ("request_id", "mode", "steps", "target"))
                or not receipt["correction_result"]["final_arrival_verified"]
                or target[arm]["gripper_closed"] or not target[peer]["gripper_closed"]
                or not .95 <= packet["current_eef"][arm]["gripper_opening_command"] <= 1.):
            raise ValueError("Acquisition observation lacks verified open-hand arrival")
        views = [v for v in packet["images"] if v["camera"] == "cam_high"]
        if len(views) != 1:
            raise ValueError("Missing or ambiguous overhead view")
        match = correspondence(self.ref, cv2.imread(views[0]["path"]))
        runner = match["separated_runner"]
        if match["peak"] < .60 or runner is None or match["peak"] - runner < .10:
            raise ValueError("Weak or ambiguous next-object correspondence")
        world = self.ref["world"]
        homography = plane_projection(self.ref["camera"], self.ref["intrinsic"], world[2])
        delta = project(np.linalg.inv(homography), match["grasp_pixel"]) - world[:2]
        if not np.isfinite(delta).all() or np.linalg.norm(delta) > .35:
            raise ValueError("Next-object translation exceeds the development envelope")
        points = plan["waypoints"]
        close = self.phase["close"]
        end = next((b["frame"] for a,b in zip(points,points[1:]) if b["frame"] > close and
                    any(a["arms"][s]["gripper_closed"] != b["arms"][s]["gripper_closed"] for s in ARMS)),
                   points[-1]["frame"])
        carry_weights = {}
        carry_roll = {}
        if "working_frame" in self.ref:
            end = int(self.ref["working_frame"])
            frames = [p["frame"] for p in points if close <= p["frame"] <= end]
            weights = self.ref["carry_weights"]
            rolls = self.ref["carry_roll_deg"]
            remaining = [p["frame"] for p in points if p["frame"] > close]
            if (not frames or frames[0] != close or frames[-1] != end or end <= close
                    or weights.shape != (len(frames),) or rolls.shape != (len(remaining),)
                    or not np.isfinite(weights).all() or not np.isfinite(rolls).all()
                    or weights[0] != 1 or weights[-1] != 0 or np.any(np.diff(weights) > 0)
                    or np.max(np.abs(rolls)) > 20):
                raise ValueError("Invalid frozen transport correction")
            carry_weights = dict(zip(frames, weights))
            carry_roll = dict(zip(remaining, rolls))
        for point in points:
            frame = point["frame"]
            if self.phase["observe"] <= frame <= end:
                weight = 1. if frame <= close else (end-frame)/(end-close)
                pose = point["arms"][arm]
                pose["position"] = (pose["position"] + np.r_[carry_weights.get(frame, weight)*delta, 0.]).tolist()
        donor = {}
        if "donor_quaternions" in self.ref:
            from .acquisition_posture import apply_posture
            if not self.phase["observe"] < close < end:
                raise ValueError("Posture transfer requires a complete approach and restoration interval")
            apply_posture(points, arm, self.phase["observe"], close, end, self.ref)
            if "posture_screen_sha256" in self.ref:
                donor = dict(posture_screen_sha256=str(self.ref["posture_screen_sha256"]),
                             posture_source="robot_kinematic_preview")
            else:
                donor = dict(donor_source_sha256=str(self.ref["donor_source_sha256"]))
        if carry_roll:
            from scipy.spatial.transform import Rotation
            from .demonstration import rotation, wxyz

            for point in points:
                roll = carry_roll.get(point["frame"], 0.)
                if roll:
                    pose = point["arms"][arm]
                    initial = rotation(pose["quaternion_wxyz"])
                    revised = initial * Rotation.from_euler("y", roll, degrees=True)
                    anchor = self.ref["anchor"]
                    pose["position"] = (pose["position"] + initial.apply(anchor) - revised.apply(anchor)).tolist()
                    pose["quaternion_wxyz"] = wxyz(revised).tolist()
            donor.update(transport_source="recorded_robot_path_preview")
        self.result = dict(**self.phase, observation_tick=packet["step_id"], **match,
                           proposed_shift_xy_m=delta.tolist(), restore_frame=end, **donor)
