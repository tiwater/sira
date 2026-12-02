"""Simulator development probe for a bounded alternate pickup after an empty-site check.

RoboDojo supplies camera and joint observations and owns each actuation receipt.
Training supplies a demonstrated grasp plane, a phase reference and a donor
approach. The probe stops after the lift so wrist evidence can be inspected.
"""

import hashlib
import time

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from .eef_development import save_new
from .object_registration import locate, plane_projection, project
from .pickup_evidence import PickupEvidence
from .scene_retrieval import LocalDetector


def complete_box(box, shape):
    """A silhouette comparison needs a visible pixel beyond every box edge."""
    h, w = shape
    values = np.asarray(box, dtype=float)
    if values.shape != (4,) or not np.isfinite(values).all():
        return False
    x, y, right, bottom = values
    return bool(1 <= x < right <= w - 2 and 1 <= y < bottom <= h - 2)


def pace_open_approach(actions, initial, side, close, factor):
    """Interpolate open approach joints, preserving each donor grip transition."""
    if (
        type(factor) is not int
        or not 1 <= factor <= 4
        or not 1 <= close <= len(actions)
    ):
        raise ValueError("Invalid simulator approach pacing")
    result = []
    previous = np.asarray(initial)
    joints = slice(7 * side, 7 * side + 6)
    aperture = 7 * side + 6
    for frame, command in enumerate(actions, start=1):
        if frame < close and previous[aperture] >= 0.95 and command[aperture] >= 0.95:
            for step in range(1, factor):
                intermediate = previous.copy()
                intermediate[joints] += (step / factor) * (
                    command[joints] - previous[joints]
                )
                result.append(intermediate)
        result.append(command)
        previous = command
    return np.asarray(result, dtype=np.float32)


def frame_shift(skill, wrist_pose, box, image_shape):
    """Center a clipped object footprint at an open observation waypoint."""
    z = skill["grasp"][2]
    overhead = plane_projection(skill["camera"], skill["intrinsic"], z)
    camera = wrist_pose @ skill["wrist_mount"]
    wrist = plane_projection(camera, skill["wrist_target_intrinsic"], z)
    x, y, u, v = box
    footprint = np.array([project(np.linalg.inv(overhead), pt)
                          for pt in ((x, y), (u, y), (u, v), (x, v))])
    size = np.array(image_shape[:2][::-1]) - 1
    def visible(shift):
        moved = footprint - shift
        depth = np.column_stack([moved, np.ones(len(moved))]) @ wrist[2]
        if np.any(depth <= 0):
            return False
        uv = np.array([project(wrist, pt) for pt in moved])
        return bool(np.all((uv >= 0.05 * size) & (uv <= 0.95 * size)))

    if visible(np.zeros(2)):
        return np.zeros(2)
    shift = footprint.mean(axis=0) - project(np.linalg.inv(wrist), size / 2)
    if np.linalg.norm(shift) > np.linalg.norm(np.ptp(footprint, axis=0)) or not visible(shift):
        raise ValueError("Unable to frame the complete footprint within one object extent")
    return shift


def raised_bridge(q, goal, pose_at, bounds, guard, anchor, reserve, *, inspect_midway=False, subdivide=False):
    """Plan a sampled open-hand rise, transfer and descent in fingertip space."""
    if not np.isfinite(reserve) or reserve < 0:
        raise ValueError("Invalid open transfer height")
    initial, final = pose_at(q), pose_at(goal)
    start = initial[:3, 3] + initial[:3, :3] @ anchor
    end = final[:3, 3] + final[:3, :3] @ anchor
    height = max(start[2], end[2]) + reserve
    points = [start, np.r_[start[:2], height], np.r_[end[:2], height], end]
    attitudes = [initial[:3, :3], initial[:3, :3], final[:3, :3], final[:3, :3]]
    path = []
    for phase, (a, b, first, last) in enumerate(zip(points, points[1:], attitudes, attitudes[1:])):
        angles = Slerp([0, 1], Rotation.from_matrix([first, last]))
        turn = Rotation.from_matrix(last @ first.T).magnitude()
        count = max(2, int(np.ceil(max(np.linalg.norm(b-a)/.003, turn/.02))))
        previous_t = 0.
        for step, t in enumerate(np.linspace(0, 1, count + 1)[1:], start=1):
            t = t**3 * (10 + t * (-15 + 6*t))
            target = a + t * (b-a)
            attitude = angles(t).as_matrix()

            def error(v):
                pose = pose_at(v)
                return np.r_[pose[:3, 3] + pose[:3, :3] @ anchor - target,
                             .1 * Rotation.from_matrix(pose[:3, :3] @ attitude.T).as_rotvec()]

            fit = least_squares(error, q, bounds=bounds, max_nfev=60)
            residual = error(fit.x)
            delta = np.max(abs(fit.x-q))
            if subdivide and .10 < delta <= .30:
                origin = q
                parts = int(np.ceil(delta/.10))
                for j in range(1, parts):
                    fraction = j / parts
                    candidate = origin + fraction*(fit.x-origin)
                    phase_t = previous_t + fraction*(t-previous_t)
                    pose = pose_at(candidate)
                    tip = pose[:3,3] + pose[:3,:3] @ anchor
                    angle = Rotation.from_matrix(pose[:3,:3] @ angles(phase_t).as_matrix().T)
                    if np.linalg.norm(tip-(a+phase_t*(b-a))) > .003 or angle.magnitude() > .026:
                        raise ValueError("Subdivided transfer leaves the Cartesian corridor")
                    guard.validate_path(np.stack([q, candidate]))
                    path.append(candidate.copy())
                    q = candidate
            previous_t = t
            if (np.linalg.norm(residual[:3]) > .003 or np.linalg.norm(residual[3:]) > .0026
                    or np.max(abs(fit.x-q)) > .10):
                raise ValueError(f"Raised transfer phase {phase+1} step {step}/{count}: "
                                     f"position {np.linalg.norm(residual[:3]):.5f} m, "
                                     f"attitude {10*np.linalg.norm(residual[3:]):.4f} rad, "
                                     f"joint step {np.max(abs(fit.x-q)):.4f} rad")
            guard.validate_path(np.stack([q, fit.x]))
            q = fit.x
            path.append(q.copy())
            if inspect_midway and phase == 1 and step >= (count+1)//2:
                return np.asarray(path)
    if np.max(abs(q-goal)) > .10:
        raise ValueError("Raised open transfer ends on a different joint branch")
    return np.asarray(path)


def approach(skill, obs, pixel, yaw, robot, *, bridge_only=False, view_box=None):
    import xml.etree.ElementTree as ET
    import yaml
    from hybrid_rollout.robodojo.robodojo_server.action_edit_kinematics import transform
    from hybrid_rollout.robodojo.robodojo_server.kinematics import ArmFK
    from hybrid_rollout.robodojo.robodojo_server.self_collision import (
        RobotSelfCollision,
    )

    cfg = yaml.safe_load((robot / "robot_config.yml").read_text())
    urdf = robot / cfg["urdf_path"]
    if hashlib.sha256(urdf.read_bytes()).hexdigest() != str(skill["urdf_sha256"]):
        raise ValueError("Robot geometry differs from the training skill")
    names = cfg["arm_joints_name"]
    fk = ArmFK(urdf, names, cfg["base_link"], cfg["ee_link"])
    guard = RobotSelfCollision(
        urdf, robot / "curobo.yml", names, cfg["base_link"], usd=robot / "ARX.usd"
    )
    limits = {
        j.get("name"): j.find("limit")
        for j in ET.parse(urdf).getroot().findall("joint")
    }
    bounds = np.array(
        [[float(limits[n].get(k)) for n in names] for k in ("lower", "upper")]
    )
    side = ("left", "right").index(str(skill.get("execution_arm", skill["arm"])))
    full_attitude = bool(skill.get("preserve_wrist_attitude", False))
    state = np.asarray(obs["states"])
    joints = slice(7 * side, 7 * side + 6)
    q = state[joints].copy()
    now = transform(obs["eef_positions"][side], obs["eef_quaternions_wxyz"][side])
    root = now @ np.linalg.inv(fk.matrix(q))
    anchor, contact = skill["anchor"], skill["grasp"]
    plane = plane_projection(skill["camera"], skill["intrinsic"], contact[2])
    target = np.r_[project(np.linalg.inv(plane), pixel), contact[2]]
    rot = Rotation.from_euler("z", yaw).as_matrix()
    poses = skill["poses"]
    tip = poses[:, :3, :3] @ anchor + poses[:, :3, 3]
    start = now[:3, :3] @ anchor + now[:3, 3]
    initial_offset = now[:3, :3] @ (rot @ poses[0, :3, :3]).T
    blend = Slerp([0, 1], Rotation.from_matrix([initial_offset, np.eye(3)]))
    actions = np.repeat(state[None], len(poses) - 1, axis=0)
    alignment_frame = int(skill.get("align_by", skill["close"]))
    if not 0 < alignment_frame <= int(skill["close"]):
        raise ValueError("Invalid alignment frame")
    join = int(skill.get("join_frame", 0))
    if join and (
        not 0 < join < int(skill["close"])
        or not full_attitude
        or np.any(skill["opening"][: join + 1] < 0.95)
    ):
        raise ValueError("Joining a demonstration requires a verified open approach")
    if bridge_only and not join:
        raise ValueError("Wrist observation requires an open approach waypoint")
    bridge = []
    stop = join + 1 if bridge_only else len(poses)
    for i in range(max(join, 1), stop):
        a = 1.0 if join else min(1.0, i / alignment_frame)
        a = a**3 * (10 + a * (-15 + 6 * a))
        center = (
            target
            + rot @ (tip[i] - contact)
            + (1 - a) * (start - target - rot @ (tip[0] - contact))
        )
        attitude = blend(a).as_matrix() @ rot @ poses[i, :3, :3]

        if bridge_only and i == join and view_box is not None:
            pose = np.eye(4)
            pose[:3, :3] = attitude
            pose[:3, 3] = center - attitude @ anchor
            active = ("left", "right")[side]
            center[:2] += frame_shift(skill, pose, view_box, obs[f"cam_{active}_wrist"].shape)

        def residual(v):
            m = root @ fk.matrix(v)
            error = (
                Rotation.from_matrix(m[:3, :3] @ attitude.T).as_rotvec()
                if full_attitude
                else m[:3, 1] - attitude[:, 1]
            )
            return np.r_[
                m[:3, :3] @ anchor + m[:3, 3] - center,
                0.1 * error,
                0.001 * (v - q),
            ]

        low, high = np.maximum(bounds[0], q - 0.149), np.minimum(bounds[1], q + 0.149)
        if i == join:
            low, high = bounds
        fit = least_squares(
            residual,
            np.clip(q, low, high),
            bounds=(low, high),
            max_nfev=140 if i == join else 80,
        )
        err = residual(fit.x)
        if np.linalg.norm(err[:3]) > 0.003 or np.linalg.norm(err[3:6]) > 0.2 * np.sin(
            np.deg2rad(1.5)
        ):
            raise ValueError(f"Unresolved approach at demonstration frame {i}")
        if i == join and "raised_transfer_m" in skill and (bridge_only or skill.get("inspect_midway", False)):
            path = raised_bridge(q, fit.x, lambda v: root @ fk.matrix(v), bounds,
                                 guard, anchor, float(skill["raised_transfer_m"]) if bridge_only else 0.,
                                 inspect_midway=bridge_only and bool(skill.get("inspect_midway", False)))
            bridge = np.repeat(state[None], len(path), axis=0)
            bridge[:, joints] = path
        else:
            guard.validate_path(np.stack([q, fit.x]))
            if i == join:
                count = max(2, int(np.ceil(1.875 * np.max(abs(fit.x - q)) / 0.04)))
                bridge = np.repeat(state[None], count, axis=0)
                for j in range(count):
                    t = (j + 1) / count
                    bridge[j, joints] = q + t**3 * (10 + t * (-15 + 6 * t)) * (fit.x - q)
                    pose = root @ fk.matrix(bridge[j, joints])
                    if (pose[:3, :3] @ anchor + pose[:3, 3])[2] < min(
                        start[2], center[2]
                    ) - 0.020:
                        raise ValueError("Open approach descends below both endpoints")
        q = fit.x
        actions[i - 1, joints] = q
        actions[i - 1, 7 * side + 6] = skill["opening"][i]

    def fingertip_error(measured, command):
        actual_pose = fk.matrix(np.asarray(measured)[joints])
        target_pose = fk.matrix(command[joints])

        def tip(pose):
            return pose[:3, :3] @ anchor + pose[:3, 3]

        return float(np.linalg.norm(tip(actual_pose) - tip(target_pose)))

    if bridge_only:
        return np.asarray(bridge, dtype=np.float32), fingertip_error, len(bridge)

    remainder = pace_open_approach(
        actions[join:],
        actions[join - 1] if join else state,
        side,
        int(skill["close"]) - join,
        int(skill.get("approach_pacing", 1)),
    )
    if join:
        remainder = np.concatenate([bridge, remainder]).astype(np.float32)
    return remainder, fingertip_error, len(bridge)


def dispatch_monitored(actions, fingertip_error, sim, episode, tick, output, log):
    from .joint_prefix import check_ack

    for sent_action in actions:
        i = log["dispatched"]
        sent = sent_action[None]
        key = f"{episode}-pickup-{tick}"
        save_new(
            output / f"pickup-intent-{i:03}.json",
            dict(request_id=key, start_tick=tick, count=len(sent)),
        )
        result = sim.request(
            "chunk_step",
            episode_id=episode,
            step_id=tick,
            actions=sent,
            student_prediction_id=key,
        )
        rows = check_ack(result, episode, tick, sent)
        tick = result["step_id"]
        log["dispatched"] += len(rows)
        error = fingertip_error(rows[-1]["obs"]["states"], sent[-1])
        log["max_tip_tracking_error_m"] = max(log["max_tip_tracking_error_m"], error)
        save_new(
            output / f"pickup-receipt-{i:03}.json",
            dict(
                request_id=key,
                episode_id=episode,
                end_tick=tick,
                count=len(rows),
                tip_tracking_error_m=error,
            ),
        )
        if rows[-1]["terminated"] or rows[-1]["truncated"]:
            log["reason"] = "native_terminal"
            break
        if error > 0.010:
            log["reason"] = "unverified_fingertip_tracking"
            break
    return tick


def wrist_reading(skill, obs, detector, log, *, stationary_match=None):
    from hybrid_rollout.robodojo.robodojo_server.action_edit_kinematics import transform

    side = str(skill.get("execution_arm", skill["arm"]))
    index = ("left", "right").index(side)
    if np.min(np.asarray(obs["states"])[[6, 13]]) < 0.95:
        raise ValueError("Wrist update needs both hands open")
    rgb = np.asarray(obs[f"cam_{side}_wrist"])
    log["local_detector_calls"] += 1
    detections = detector(Image.fromarray(rgb), [str(skill["label"])])
    boxes = [
        d["box"]
        for d in detections
        if d["label"] == str(skill["label"]) and complete_box(d["box"], rgb.shape[:2])
    ]
    if len(boxes) != 1:
        raise ValueError("Expected one complete wrist object")
    cam = (
        transform(obs["eef_positions"][index], obs["eef_quaternions_wxyz"][index])
        @ skill["wrist_mount"]
    )
    K = skill["wrist_target_intrinsic"]
    z = skill["grasp"][2]
    ref = dict(
        camera=skill["wrist_source_camera"],
        intrinsic=skill["wrist_source_intrinsic"],
        grasp=skill["grasp"],
        patch=np.empty(0),
    )
    head_plane = plane_projection(skill["camera"], skill["intrinsic"], z)
    wrist_plane = plane_projection(cam, K, z)
    def register(turn):
        return locate(skill["wrist_source"], cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), ref,
                      boxes=(skill["wrist_source_box"], boxes[0]), target_calibration=(cam, K),
                      constrain_to_box=True, view_half_turn=turn)

    if stationary_match is None:
        fit = register(None)
    else:
        supported = []
        prior_xy = project(np.linalg.inv(head_plane), stationary_match["pixel"])
        for turn in (False, True):
            try:
                candidate = register(turn)
            except ValueError:
                continue
            pos = project(np.linalg.inv(wrist_plane), candidate["pixel"])
            angle = candidate["world_yaw_rad"] - stationary_match["world_yaw_rad"]
            if (np.linalg.norm(pos-prior_xy) <= .05 and
                    abs(np.rad2deg(np.arctan2(np.sin(angle), np.cos(angle)))) <= 15):
                supported.append(candidate)
        if len(supported) != 1:
            raise ValueError("Wrist silhouette lacks unique support from the observed stationary features")
        fit = supported[0].copy()
        fit.pop("inspection_only")
        fit["direction_source"] = "initial wrist direction and current fixed-camera end features"
    xy = project(np.linalg.inv(wrist_plane), fit["pixel"])
    return fit, xy, head_plane


def wrist_update(skill, obs, detector, robot, previous, log, *, initial_head=None):
    stationary = None
    if skill.get("inspect_midway", False):
        from .stationary_appearance import compare
        if initial_head is None or "cross_view" not in log:
            raise ValueError("Missing directed initial wrist observation")
        box = log["cross_view"]["box"]
        evidence = compare(initial_head, obs["cam_high"], box)
        log["stationary_appearance"] = evidence
        if not evidence["supported"]:
            raise ValueError("Insufficient distinctive fixed-camera features at both object ends")
        stationary = previous
    fit, xy, head_plane = wrist_reading(skill, obs, detector, log, stationary_match=stationary)
    delta = xy - project(np.linalg.inv(head_plane), previous["pixel"])
    yaw_delta = fit["world_yaw_rad"] - previous["world_yaw_rad"]
    log["wrist_fit"] = dict(
        **fit,
        delta_xy_m=delta.tolist(),
        yaw_delta_deg=float(
            np.rad2deg(np.arctan2(np.sin(yaw_delta), np.cos(yaw_delta)))
        ),
    )
    if np.linalg.norm(delta) > 0.05 or abs(log["wrist_fit"]["yaw_delta_deg"]) > 15:
        raise ValueError(
            "Wrist and overhead contacts disagree beyond the development envelope"
        )
    skill = grasp_polarity(skill, bool(skill.get("post_review_jaw_swap", False)))
    return approach(skill, obs, project(head_plane, xy), fit["world_yaw_rad"], robot)


def grasp_polarity(skill, swap):
    """Exchange the parallel jaws while preserving the demonstrated fingertip path."""
    if not swap:
        return skill
    poses = skill["poses"].copy()
    tips = poses[:, :3, 3] + poses[:, :3, :3] @ skill["anchor"]
    poses[:, :3, 1:3] *= -1
    poses[:, :3, 3] = tips - poses[:, :3, :3] @ skill["anchor"]
    return dict(skill, poses=poses)


def cross_view_contact(skill, obs, detector, log, current_bgr, box):
    """Confirm a directed wrist grasp against a shape in the overhead camera."""
    wrist, xy, plane = wrist_reading(skill, obs, detector, log)
    pixel = project(plane, xy)
    if np.any(pixel < box[:2]) or np.any(pixel > box[2:]):
        raise ValueError("Wrist grasp projects outside the overhead candidate")
    supported = []
    for turn in (False, True):
        try:
            hypothesis = locate(skill["source_bgr"], current_bgr, skill,
                                boxes=(skill["source_box"], box), view_half_turn=turn)
        except ValueError:
            continue
        angle = hypothesis["world_yaw_rad"] - wrist["world_yaw_rad"]
        residual = np.rad2deg(np.arctan2(np.sin(angle), np.cos(angle)))
        delta = project(np.linalg.inv(plane), hypothesis["pixel"]) - xy
        if abs(residual) <= 15 and np.linalg.norm(delta) <= 0.05:
            supported.append(hypothesis)
    if len(supported) != 1:
        raise ValueError("Wrist orientation lacks unique overhead silhouette support")
    match = dict(pixel=pixel.tolist(), world_yaw_rad=wrist["world_yaw_rad"])
    log["cross_view"] = dict(box=box, wrist=wrist, supporting_overhead=supported[0])
    return match


def run_trial(path, detector_path, robot, obs, sim, episode, tick, output, *, identity_model=None):
    review_started = time.monotonic()
    with np.load(path, allow_pickle=False) as data:
        skill = dict(data)
    head = np.asarray(obs["cam_high"])
    evidence = PickupEvidence(
        skill["before"], skill["after"], skill["pickup_pixel"]
    ).compare(head)
    log = dict(
        episode_id=episode,
        start_tick=tick,
        evidence=evidence,
        dispatched=0,
        skill_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    if (
        evidence["state"] != "resembles_cleared"
        or np.min(np.asarray(obs["states"])[[6, 13]]) < 0.95
    ):
        log["reason"] = "pickup_precondition_unresolved"
    else:
        from hybrid_rollout.robodojo.robodojo_server.action_edit_kinematics import (
            transform,
        )
        from hybrid_rollout.robodojo.robodojo_server.video_projection import (
            pinhole_project,
        )

        start = time.monotonic()
        try:
            detector = LocalDetector(detector_path)
            boxes = detector(Image.fromarray(head), skill["labels"].tolist())
            log["detections"] = boxes
            log["local_detector_calls"] = 1
            robot_segments = []
            candidates = [b for b in boxes if b["label"] == str(skill["label"])]
            for ix in range(2):
                pose = transform(
                    obs["eef_positions"][ix], obs["eef_quaternions_wxyz"][ix]
                )
                points = [
                    pinhole_project(v, skill["camera"], skill["intrinsic"])
                    for v in (pose[:3, 3], pose[:3, 3] + pose[:3, :3] @ skill["anchor"])
                ]
                if any(p is None for p in points):
                    raise ValueError("Unresolved robot projection")
                visible, p0, p1 = cv2.clipLine(
                    (0, 0, head.shape[1], head.shape[0]),
                    *map(tuple, np.rint(points).astype(int)),
                )
                if visible:
                    robot_segments.append((p0, p1))
                    candidates = [
                        b
                        for b in candidates
                        if not all(
                            b["box"][0] <= u <= b["box"][2]
                            and b["box"][1] <= v <= b["box"][3]
                            for u, v in (p0, p1)
                        )
                    ]
            complete = []
            log["proposal_checks"] = []
            for candidate in candidates:
                if complete_box(candidate["box"], head.shape[:2]):
                    complete.append(candidate)
                else:
                    log["proposal_checks"].append(
                        dict(box=candidate["box"], abstain="truncated detection")
                    )
            if len(complete) > 4:
                raise ValueError("Too many proposals for the bounded recovery screen")
            matches = []
            current_bgr = cv2.cvtColor(head, cv2.COLOR_RGB2BGR)
            for candidate in complete:
                try:
                    fit = locate(
                        skill["source_bgr"],
                        current_bgr,
                        path,
                        boxes=(skill["source_box"], candidate["box"]),
                    )
                except ValueError as exc:
                    log["proposal_checks"].append(
                        dict(box=candidate["box"], abstain=str(exc))
                    )
                else:
                    matches.append(fit)
                    log["proposal_checks"].append(dict(box=candidate["box"], fit=fit))
            if len(matches) > 1 and identity_model is not None:
                from .crop_identity import compare

                matched_boxes = [v["box"] for v in log["proposal_checks"] if "fit" in v]
                try:
                    identity = compare(identity_model, skill, Image.fromarray(head), matched_boxes)
                except (ImportError, OSError, RuntimeError) as exc:
                    raise ValueError(f"Crop identity unavailable ({type(exc).__name__})") from exc
                log["crop_identity"] = identity
                matches = [matches[i] for i in identity["supported"]]
            if not complete and bool(skill.get("tile_search", False)):
                from .tiled_pickup import search

                hit = search(head, skill, detector, identity_model, robot_segments,
                             start + float(skill["planning_budget_s"]), log)
                if hit is not None:
                    log["proposal_checks"].append(hit)
                    matches = [hit["fit"]]
            if (not matches and len(complete) == 1 and bool(skill.get("cross_view_orientation", False))
                    and "wrist_source" in skill):
                box = complete[0]["box"]
                match = cross_view_contact(skill, obs, detector, log, current_bgr, box)
                log["proposal_checks"].append(dict(box=box, fit=match))
                matches = [match]
            if len(matches) != 1:
                raise ValueError("Expected one shape-supported pickup proposal")
            match = matches[0]
            if skill.get("inspect_midway", False) and "cross_view" not in log:
                skill["inspect_midway"] = False
            log["match"] = match
            actions, fingertip_error, bridge_ticks = approach(
                skill, obs, match["pixel"], match["world_yaw_rad"], robot,
                bridge_only="wrist_source" in skill,
                view_box=(next(v["box"] for v in log["proposal_checks"] if v.get("fit") is match)
                          if bool(skill.get("frame_wrist_view", False)) else None),
            )
        except ValueError as exc:
            log["reason"] = str(exc)
        else:
            log["bridge_ticks"] = bridge_ticks
            log["planning_seconds"] = time.monotonic() - start
            if log["planning_seconds"] > float(skill["planning_budget_s"]):
                log["reason"] = "development_planning_budget_exhausted"
            else:
                save_new(
                    output / "pickup-plan.json", dict(**log, actions=actions.tolist())
                )
                log["reason"] = "bounded_pickup_ended"
                log["max_tip_tracking_error_m"] = 0.0
                tick = dispatch_monitored(
                    actions, fingertip_error, sim, episode, tick, output, log
                )
                if "wrist_source" in skill and log["reason"] == "bounded_pickup_ended":
                    current = sim.request(
                        "teacher_observation", episode_id=episode, step_id=tick
                    )
                    before = time.monotonic()
                    try:
                        updated, error_fn, join_ticks = wrist_update(
                            skill, current, detector, robot, match, log, initial_head=head
                        )
                    except ValueError as exc:
                        log["reason"] = str(exc)
                    else:
                        log["wrist_bridge_ticks"] = join_ticks
                    log["planning_seconds"] += time.monotonic() - before
                    if log["planning_seconds"] > float(skill["planning_budget_s"]):
                        log["reason"] = "development_planning_budget_exhausted"
                    if log["reason"] == "bounded_pickup_ended":
                        save_new(
                            output / "pickup-wrist-plan.json",
                            dict(start_tick=tick, actions=updated.tolist()),
                        )
                        tick = dispatch_monitored(
                            updated, error_fn, sim, episode, tick, output, log
                        )
    if "detections" in log:
        log.setdefault("local_detector_calls", 1)
        log.setdefault("planning_seconds", time.monotonic() - start)
    log["review_and_execution_seconds"] = time.monotonic() - review_started
    log["end_tick"] = tick
    save_new(output / "pickup-outcome.json", log)
    return tick
