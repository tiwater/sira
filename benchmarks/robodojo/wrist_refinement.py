"""Development-only wrist-camera update at the verified open approach apex."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .appearance_registration import AppearanceReference
from .demonstration import rotation
from .observation_pose import observation_index


def wrist_transform(position, quaternion):
    pose = np.eye(4)
    pose[:3, :3] = rotation(quaternion).as_matrix()
    pose[:3, 3] = position
    return pose


def compile_reference(demo, plan, reference, output):
    import h5py

    hasher = hashlib.sha256()
    with demo.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            hasher.update(block)
    digest = hasher.hexdigest()
    with np.load(reference, allow_pickle=False) as data, h5py.File(demo) as f:
        if digest != plan["source_sha256"] or digest != str(data["source_sha256"]):
            raise ValueError("Wrist reference and skill must share their training source")
        arm, grasp = str(data["arm"]), data["grasp"]
        frame = plan["waypoints"][observation_index(plan)]["frame"]
        view = f[f"vision/cam_{arm}_wrist"]
        camera, intrinsic = view["extrinsic_matrix"][frame], view["intrinsic_matrix"][()]
        pose = f[f"state/{arm}_ee_poses"][frame]
        mount = np.linalg.solve(wrist_transform(pose[:3], pose[3:]), camera)
        local = np.linalg.solve(camera, [*grasp, 1.])[:3] * [1., -1., -1.]
        if local[2] <= 0:
            raise ValueError("Training grasp lies behind the camera")
        uv = intrinsic @ local
        point = uv[:2] / uv[2]
        image = cv2.imdecode(np.frombuffer(bytes(view["colors"][frame]), np.uint8), cv2.IMREAD_COLOR)
        AppearanceReference(image, point)  # Check reference support before freezing it.
        with output.open("xb") as stream:
            np.savez_compressed(stream, image=image, point=point, mount=mount, intrinsic=intrinsic,
                                grasp=grasp, arm=arm, frame=frame, source_sha256=digest)


class WristRefinement:
    def __init__(self, skill, reference):
        self.skill = skill
        with np.load(reference, allow_pickle=False) as data:
            self.arm = str(data["arm"])
            self.index = observation_index(skill.plan)
            if (str(data["source_sha256"]) != skill.plan["source_sha256"]
                    or int(data["frame"]) != skill.plan["waypoints"][self.index]["frame"]):
                raise ValueError("Wrist reference mismatch")
            self.matcher = AppearanceReference(data["image"], data["point"])
            self.shape = data["image"].shape
            self.mount, self.intrinsic, self.grasp = data["mount"], data["intrinsic"], data["grasp"]
        self.done = False
        skill.digest = hashlib.sha256(skill.digest.encode() + reference.read_bytes() +
                                      Path(__file__).read_bytes()).hexdigest()
        self.digest = skill.digest

    def __call__(self, packet, *, previous, head_axes):
        if previous and not self.done:
            prior, decision = previous
            if decision.get("waypoint") == self.index and decision.get("waypoint_endpoint"):
                receipt = packet["previous_result"]
                if (prior["episode_id"] != packet["episode_id"] or prior["step_id"] >= packet["step_id"]
                        or decision["request_id"] != prior["request_id"]
                        or (receipt["start_tick"], receipt["end_tick"]) != (prior["step_id"], packet["step_id"])
                        or any(receipt["response"][k] != decision["response"][k]
                               for k in ("request_id","mode","steps","target"))):
                    raise ValueError("Unmatched wrist observation receipt")
                if receipt["correction_result"]["final_arrival_verified"] is True:
                    evidence = self.refine(packet)
                    self.done = True
                    if "residual_m" not in evidence:
                        return dict(request_id=packet["request_id"], response=None,
                                    draft=dict(abstain=True, reason="Wrist refinement lacked a supported target"),
                                    origin="frozen_skill", skill_sha256=self.skill.digest, wrist_review=evidence)
                    result = self.skill(packet, previous=previous, head_axes=head_axes)
                    return dict(result, wrist_review=evidence)
        return self.skill(packet, previous=previous, head_axes=head_axes)

    def refine(self, packet):
        pose = packet["current_eef"][self.arm]
        if (pose["frame"] != "environment_origin" or pose["link"] != "link6"
                or not all(.95 <= obs["gripper_opening_command"] <= 1 for obs in packet["current_eef"].values())):
            return dict(reason="Open calibrated wrist pose unavailable")
        path, = [v["path"] for v in packet["images"] if v["camera"] == f"cam_{self.arm}_wrist"]
        image = cv2.imread(path)
        if image is None or image.shape != self.shape:
            return dict(reason="Invalid wrist image")
        hit = self.matcher.locate(image)
        if hit is None or hit["score"] < .8:
            return dict(reason="Insufficient appearance agreement", candidate=hit)
        camera = wrist_transform(pose["position"], pose["quaternion_wxyz"]) @ self.mount
        ray = camera[:3, :3] @ (np.linalg.solve(self.intrinsic, [*hit["pixel"], 1.]) * [1., -1., -1.])
        if abs(ray[2]) < 1e-6:
            return dict(reason="Parallel view ray", candidate=hit)
        depth = (self.grasp[2] - camera[2,3]) / ray[2]
        reg = self.skill.registration
        residual = camera[:3,3] + ray * depth - self.grasp - reg["proposed_shift_m"]
        if depth <= 0 or not np.isfinite(residual).all() or np.linalg.norm(residual) > .05:
            return dict(reason="Outside bounded correction", candidate=hit, distance_m=float(np.linalg.norm(residual)))
        start = self.skill.plan["waypoints"][self.index]["frame"]
        close, end = reg["close_frame"], reg["restore_frame"]
        for point in self.skill.plan["waypoints"][self.index+1:]:
            frame = point["frame"]
            if frame > end:
                break
            weight = (frame-start)/(close-start) if frame <= close else (end-frame)/(end-close)
            target = point["arms"][self.arm]
            target["position"] = (np.asarray(target["position"]) + residual * weight).tolist()
        return dict(candidate=hit, residual_m=residual.tolist(), observation_tick=packet["step_id"])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("demo", "plan", "reference", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    compile_reference(args.demo, json.loads(args.plan.read_text()), args.reference, args.output)
