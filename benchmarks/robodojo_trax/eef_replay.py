"""Replay a frozen TRAX skill on RoboDojo's VLA-free EEF development host.

The skill sees only the native instruction, step index, robot state and whether
the previous host motion reached its pose target. Pose arrival is not contact
or task success. Only host-supported responses pass through bind().
"""
import hashlib

from trax.sandbox import check_sandbox_ast_compliance, execute_sandboxed_python
from .eef_correction import bind, review_request


class FrozenSkill:
    def __init__(self, source, *, recovery_calls=0, recovery=review_request):
        if not check_sandbox_ast_compliance(source)["compliant"]:
            raise ValueError("Frozen EEF skill failed TRAX sandbox validation")
        if type(recovery_calls) is not int or recovery_calls < 0:
            raise ValueError("Invalid recovery budget")
        self.source = source
        self.digest = hashlib.sha256(source.encode()).hexdigest()
        self.remaining = recovery_calls
        self.recovery = recovery
        self.calls = 0

    def __call__(self, packet, *, previous, head_axes):
        result = packet.get("previous_result") or {}
        motion = result.get("correction_result") or {}
        public = dict(instruction=packet["instruction"], step_id=packet["step_id"],
                      current_eef=packet["current_eef"], previous_motion=motion.get("status"))
        draft, error = execute_sandboxed_python(self.source, None, entry_fn="run_policy", params=public)
        if error:
            raise ValueError(f"Frozen EEF skill failed: {error}")
        action = bind(packet, draft)
        if action is None and self.remaining:
            self.remaining -= 1
            self.calls += 1
            reviewed = self.recovery(packet, previous=previous, head_axes=head_axes)
            return dict(reviewed, origin="bounded_recovery", skill_sha256=self.digest,
                        nominal_abstention=draft, recovery_calls=self.calls)
        return dict(request_id=packet["request_id"], draft=draft, response=action,
                    origin="frozen_skill", skill_sha256=self.digest, recovery_calls=self.calls)


class WaypointSkill:
    """Track a frozen dual-arm demonstration through the native bounded EEF host."""

    def __init__(self, path, *, recovery_calls=0, recovery=review_request, grasp_reference=None,
                 align_grasp_orientation=False, settling_checks=0, observe_before_approach=False, align_before_descent=False, pace_from_demo=False, rotate_approach=False, object_reference=None, acquisition_reference=None):
        import json

        raw = path.read_bytes()
        self.plan = json.loads(raw)
        self.digest = hashlib.sha256(raw).hexdigest()
        if self.plan.get("schema") != 1 or not self.plan.get("waypoints"):
            raise ValueError("Expected a compiled EEF demonstration")
        if type(recovery_calls) is not int or recovery_calls < 0:
            raise ValueError("Invalid recovery budget")
        self.recovery = recovery
        self.remaining = recovery_calls
        self.calls = 0
        self.index = 0
        self.pace_from_demo = pace_from_demo
        self.waypoint_start_tick = 0
        if pace_from_demo and self.plan.get("frequency_hz") != 25:
            raise ValueError("Paced replay requires a 25 Hz RoboDojo training plan")
        if type(settling_checks) is not int or settling_checks < 0:
            raise ValueError("Invalid settling-check budget")
        self.settling_remaining = settling_checks
        self.grasp_reference = grasp_reference
        self.object_reference = object_reference
        if object_reference and (grasp_reference is None or observe_before_approach):
            raise ValueError("Object registration requires a frozen reset grasp reference")
        if align_grasp_orientation and grasp_reference is None:
            raise ValueError("Grasp orientation requires a frozen reference")
        if rotate_approach and not align_grasp_orientation:
            raise ValueError('Approach rotation requires orientation registration')
        self.rotate_approach = rotate_approach
        self.align_grasp_orientation = align_grasp_orientation
        self.registration = None
        self.observation_index = None
        self.observation_ready = False
        self.aligned_by = None
        if align_before_descent:
            from .observation_pose import observation_index
            if observe_before_approach or grasp_reference is None:
                raise ValueError("Early alignment requires reset registration")
            self.aligned_by = self.plan["waypoints"][observation_index(self.plan)]["frame"]
            if self.aligned_by == 0:
                raise ValueError("No open ascent available for alignment")
        if observe_before_approach:
            from .observation_pose import observation_index
            if grasp_reference is None:
                raise ValueError("Observation pose requires a frozen reference")
            self.observation_index = observation_index(self.plan)
        if grasp_reference is not None:
            from . import appearance_registration, grasp_registration
            from pathlib import Path
            parts = (raw, grasp_reference.read_bytes(),
                     Path(appearance_registration.__file__).read_bytes(),
                     Path(grasp_registration.__file__).read_bytes())
            if align_grasp_orientation:
                from . import grasp_orientation
                parts += (Path(grasp_orientation.__file__).read_bytes(),)
            if object_reference:
                from . import object_registration
                parts += (object_reference.read_bytes(), Path(object_registration.__file__).read_bytes())
            if rotate_approach:
                parts += (b'rotate_approach',)
            if align_before_descent:
                parts += (b"align_before_descent", str(self.aligned_by).encode())
            if observe_before_approach:
                from . import observation_pose
                parts += (Path(observation_pose.__file__).read_bytes(), Path(__file__).read_bytes())
            self.digest = hashlib.sha256(b"".join(hashlib.sha256(p).digest() for p in parts)).hexdigest()

        if pace_from_demo:
            from pathlib import Path
            self.digest = hashlib.sha256(self.digest.encode() + b"pace_from_demo" +
                                         Path(__file__).read_bytes()).hexdigest()

        self.acquisition = None
        if acquisition_reference is not None:
            from pathlib import Path
            from . import regrasp_registration, regrasp_phase, object_registration, acquisition_posture
            self.acquisition = regrasp_registration.AcquisitionReference(acquisition_reference, self.plan)
            parts = (self.digest.encode(), acquisition_reference.read_bytes(), Path(__file__).read_bytes(),
                     *(Path(m.__file__).read_bytes() for m in (regrasp_registration, regrasp_phase, object_registration, acquisition_posture)))
            self.digest = hashlib.sha256(b"".join(hashlib.sha256(p).digest() for p in parts)).hexdigest()

    def __call__(self, packet, *, previous, head_axes):
        from .demonstration import ARMS, rotation, wxyz
        import numpy as np
        from scipy.spatial.transform import Rotation

        request = packet["request_id"]
        if packet["task"] != self.plan["task"] or packet["instruction"].strip() != self.plan["instruction"].strip():
            raise ValueError("The frozen skill belongs to a different instruction or task")
        def abstain(reason, *, allow_recovery=True):
            draft = {"abstain":True,"reason":reason}
            if allow_recovery and self.remaining:
                self.remaining -= 1
                self.calls += 1
                reviewed = self.recovery(packet, previous=previous, head_axes=head_axes)
                return dict(reviewed, origin="bounded_recovery", skill_sha256=self.digest,
                            nominal_abstention=draft, recovery_calls=self.calls)
            return dict(request_id=request, origin="frozen_skill", draft=draft, response=None,
                        skill_sha256=self.digest, recovery_calls=self.calls)

        observing = self.observation_index is not None and self.registration is None
        if observing and previous is None and packet["step_id"] != 0:
            raise ValueError("Observation approach requires a fresh episode")
        if previous is not None:
            prior, decision = previous
            if (prior["episode_id"] != packet["episode_id"] or prior["step_id"] >= packet["step_id"]
                    or decision["request_id"] != prior["request_id"]):
                raise ValueError("Previous dispatch does not match this observation")
            motion = packet["previous_result"]["correction_result"]
            if observing:
                receipt = packet["previous_result"]
                if ((receipt["start_tick"], receipt["end_tick"]) != (prior["step_id"], packet["step_id"])
                        or any(receipt["response"][k] != decision["response"][k]
                               for k in ("request_id", "mode", "steps", "target"))):
                    raise ValueError("Observation motion does not match the host receipt")
                if motion["final_arrival_verified"] is not True:
                    return abstain("Host could not verify the open-gripper observation motion", allow_recovery=False)
            if motion["final_arrival_verified"] is not True:
                status = motion.get("status") or "unverified"
                if (self.settling_remaining and status == "finger_stability_timeout"
                        and decision["origin"] == "frozen_skill" and not decision.get("settling_check")):
                    from .settling_check import confirmed_hold
                    hold = confirmed_hold(packet, prior, decision)
                    if hold is not None:
                        self.settling_remaining -= 1
                        return dict(request_id=request, response=hold, draft=dict(reason=hold["reason"],
                                    verify="Check fresh host finger stability and both wrist poses"),
                                    origin="frozen_skill", skill_sha256=self.digest, recovery_calls=self.calls,
                                    waypoint=decision["waypoint"], waypoint_endpoint=decision["waypoint_endpoint"],
                                    settling_check=True, reconciled_request_id=prior["request_id"])
                return abstain(f"Host reported {status} after the previous EEF command",
                               allow_recovery=decision["origin"] == "frozen_skill" and not decision.get("settling_check"))
            if decision["origin"] == "frozen_skill" and decision["waypoint_endpoint"]:
                if self.registration is None and self.index == self.observation_index:
                    self.observation_ready = True
                elif (self.acquisition and self.acquisition.result is None
                      and self.plan["waypoints"][self.index]["frame"] == self.acquisition.phase["observe"]):
                    try:
                        self.acquisition.align(self.plan, packet, previous)
                    except ValueError as exc:
                        return abstain(str(exc), allow_recovery=False)
                    # Revisit this open waypoint at the registered location before descent.
                    self.waypoint_start_tick = packet["step_id"]
                else:
                    self.index += 1
                    self.waypoint_start_tick = packet["step_id"]
        if self.index >= len(self.plan["waypoints"]):
            return abstain("Demonstration exhausted before native completion")

        if observing and any(not .95 <= packet["current_eef"][arm]["gripper_opening_command"] <= 1.
                             for arm in ARMS):
            return abstain("Observation approach requires both measured grippers open", allow_recovery=False)
        if self.grasp_reference is not None and self.registration is None and (not observing or self.observation_ready):
            from .grasp_registration import register
            import cv2
            if not observing and (previous is not None or self.index != 0 or packet["step_id"] != 0):
                raise ValueError("Grasp registration needs the initial native observation")
            head, = [item["path"] for item in packet["images"] if item["camera"] == "cam_high"]
            image = cv2.imread(head)
            if image is None:
                raise ValueError("Missing host head-camera image")
            candidate_args = {}
            if self.object_reference:
                from .object_registration import load_source, locate
                source = load_source(self.object_reference, self.plan)
                try:
                    candidate_args["candidate"] = locate(source, image, self.grasp_reference)
                except ValueError as exc:
                    return abstain(str(exc), allow_recovery=False)
            if self.align_grasp_orientation:
                from .grasp_orientation import register_orientation
                self.registration = register_orientation(self.plan, self.grasp_reference, image, aligned_by=self.aligned_by,
                                                         rotate_approach=self.rotate_approach, **candidate_args)
            else:
                self.registration = register(self.plan, self.grasp_reference, image, aligned_by=self.aligned_by, **candidate_args)
            if observing:
                self.registration["observation_tick"] = packet["step_id"]
        waypoint = self.plan["waypoints"][self.index]
        targets = {}
        segments = {}
        scale = 1.0
        for side in ARMS:
            goal = waypoint["arms"][side]
            current = packet["current_eef"][side]
            if current["frame"] != "environment_origin" or current["link"] != "link6":
                raise ValueError("Unexpected native EEF reference frame")
            position = np.asarray(current["position"], dtype=float)
            delta = np.asarray(goal["position"], dtype=float) - position
            measured = rotation(current["quaternion_wxyz"])
            turn = (rotation(goal["quaternion_wxyz"]) * measured.inv()).as_rotvec()
            if not np.isfinite(delta).all() or not np.isfinite(turn).all():
                raise ValueError("Invalid waypoint geometry")
            scale = max(scale, np.linalg.norm(delta)/.049, np.linalg.norm(turn)/.345)
            segments[side] = (position, delta, measured, turn)
        # Both arms share the same phase, including handoffs. Defer both grip
        # transitions until the complete dual-arm endpoint is within bounds.
        reached_endpoint = bool(scale == 1.)
        for side, (position, delta, measured, turn) in segments.items():
            grip = waypoint["arms"][side]["gripper_closed"] if reached_endpoint else (
                packet["current_eef"][side]["gripper_opening_command"] < .5)
            targets[side] = dict(position=(position+delta/scale).tolist(),
                                 quaternion_wxyz=wxyz(Rotation.from_rotvec(turn/scale)*measured).tolist(),
                                 gripper_closed=grip)
        if "preclose_openings" in self.plan and not any(t["gripper_closed"] for t in targets.values()):
            if reached_endpoint:
                openings = self.plan["preclose_openings"].get(str(waypoint["frame"]), {})
            elif previous and previous[1].get("response"):
                prior_targets = previous[1]["response"]["target"]
                openings = {arm: t["gripper_opening"] for arm,t in prior_targets.items() if "gripper_opening" in t}
            else:
                openings = {}
            for arm, value in openings.items():
                if arm not in ARMS or type(value) not in (int,float) or not .5 <= value <= 1:
                    raise ValueError("Invalid recorded pre-closure opening")
                targets[arm]["gripper_opening"] = value
        reason = f"Track recorded robot waypoint at training frame {waypoint['frame']}"
        steps = 1
        if self.pace_from_demo and self.index:
            source_start = self.plan["waypoints"][self.index - 1]["frame"]
            elapsed = packet["step_id"] - self.waypoint_start_tick
            remaining = waypoint["frame"] - source_start - elapsed
            # The EEF contract accepts at most five requested ticks per segment.
            steps = max(1, min(5, int(np.ceil(remaining / scale)), packet["remaining_steps"]))
        response = dict(request_id=request, mode="eef", steps=steps, reason=reason, target=targets)
        return dict(request_id=request, draft=dict(reason=reason, verify="Compare both observed arms and object motion with the intended manipulation."),
                    response=response, origin="frozen_skill", skill_sha256=self.digest,
                    waypoint=self.index, waypoint_endpoint=reached_endpoint, recovery_calls=self.calls,
                    **({"acquisition_registration": self.acquisition.result} if self.acquisition and self.acquisition.result else {}),
                    **({"registration": self.registration} if self.registration is not None else {}))
