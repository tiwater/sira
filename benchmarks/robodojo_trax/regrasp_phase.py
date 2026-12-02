"""Locate a free hand's next acquisition after a demonstrated handover."""

from .demonstration import ARMS


def handover_acquisitions(plan):
    """Return evidenced release, observation and closure frames in source time.

    A hand may open while its peer remains closed for reasons other than a
    transfer. The caller must bind the object reference to the demonstration.
    """
    points = plan["waypoints"]
    if any(a["frame"] >= b["frame"] for a, b in zip(points, points[1:])):
        raise ValueError("Expected increasing demonstration frames")
    phases = []
    for arm, peer in (ARMS, ARMS[::-1]):
        released = None
        for i, point in enumerate(points):
            pose = point["arms"][arm]
            if not point["arms"][peer]["gripper_closed"]:
                released = None
                continue
            if i == 0:
                continue
            previous = points[i-1]["arms"]
            if previous[arm]["gripper_closed"] and not pose["gripper_closed"]:
                released = i if previous[peer]["gripper_closed"] else None
            elif released is not None and pose["gripper_closed"]:
                apex = max(points[released:i], key=lambda p: p["arms"][arm]["position"][2])
                phases.append(dict(arm=arm, peer=peer, release=points[released]["frame"],
                                   observe=apex["frame"], close=point["frame"]))
                released = None
    return sorted(phases, key=lambda phase: phase["release"])


def training_reference(demo, plan, urdf, source_box, phase_index):
    """Compile a boxed training object for the selected acquisition phase."""
    import hashlib

    import cv2
    import h5py
    import numpy as np
    from hybrid_rollout.robodojo.robodojo_server.action_edit_kinematics import transform
    from hybrid_rollout.robodojo.robodojo_server.video_projection import finger_visual_anchor
    from .evaluate_registration import _image, _project
    from .object_registration import boxed_component

    with demo.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != plan["source_sha256"]:
        raise ValueError("Demonstration identity differs from plan")
    phase = handover_acquisitions(plan)[phase_index]
    anchor, _ = finger_visual_anchor(urdf)
    with h5py.File(demo) as data:
        pose = data[f"state/{phase['arm']}_ee_poses"][phase["close"]]
        world = (transform(pose[:3], pose[3:]) @ np.r_[anchor, 1])[:3]
        grasp = _project(data, world)
        camera = data["vision/cam_head/extrinsic_matrix"][0]
        intrinsic = data["vision/cam_head/intrinsic_matrix"][()]
        source = _image(data)
    x0, y0, x1, y1 = np.rint(source_box).astype(int)
    h, w = source.shape[:2]
    if not (5 <= x0 < x1 <= w-5 and 5 <= y0 < y1 <= h-5
            and x0 <= grasp[0] <= x1 and y0 <= grasp[1] <= y1):
        raise ValueError("Expected a complete box containing the training grasp")
    region = np.s_[y0-5:y1+5, x0-5:x1+5]
    mask, _ = boxed_component(source, source_box)
    support = cv2.dilate(mask, np.ones((7, 7), np.uint8))[region]
    return dict(**phase, source_sha256=digest, camera=camera, intrinsic=intrinsic, world=world,
                shape=source.shape, origin=[x0-5, y0-5], grasp=grasp, mask=support, patch=source[region])


def correspondence(ref, frame):
    import cv2
    import numpy as np

    if frame is None or frame.shape != tuple(ref["shape"]):
        raise ValueError("Expected matching head camera image dimensions")
    scores = cv2.matchTemplate(frame, ref["patch"], cv2.TM_CCOEFF_NORMED, mask=ref["mask"])
    scores[~np.isfinite(scores) | (np.abs(scores) > 1.00001)] = -np.inf
    if not np.isfinite(scores).any():
        raise ValueError("No finite template correlation")
    _, peak, _, (x, y) = cv2.minMaxLoc(scores)
    scores[max(0,y-20):y+21, max(0,x-20):x+21] = -np.inf
    runner = scores.max()
    return dict(peak=peak, separated_runner=float(runner) if np.isfinite(runner) else None,
                grasp_pixel=(ref["grasp"] + [x, y] - ref["origin"]).tolist())


def inspect_replay(demo, plan, urdf, source_box, observations, ticks, phase_index):
    import cv2
    import json

    ref = training_reference(demo, plan, urdf, source_box, phase_index)
    rows = []
    episode = None
    for path in sorted(observations.glob("*/observation.json")):
        observation = json.loads(path.read_bytes())
        if observation["step_id"] not in ticks:
            continue
        if episode is None:
            episode = observation["episode_id"]
        if observation["episode_id"] != episode or observation["task"] != plan["task"]:
            raise ValueError("Observation identity drift")
        frame = cv2.imread(str(path.with_name("cam_high.png")))
        rows.append(dict(tick=observation["step_id"], **correspondence(ref, frame)))
    if sorted(ticks) != sorted(row["tick"] for row in rows):
        raise ValueError("Missing or duplicate requested tick")
    return dict(evidence="retrospective native simulator RGB", episode=episode, phase=handover_acquisitions(plan)[phase_index],
                source_sha256=ref["source_sha256"], source_box=list(source_box), source_grasp_pixel=ref["grasp"].tolist(),
                runner_exclusion_px=20, observations=rows)


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("demo", "plan", "urdf"):
        parser.add_argument(field, type=Path)
    parser.add_argument("observations", nargs="?", type=Path)
    parser.add_argument("--freeze-reference", type=Path)
    parser.add_argument("--source-box", required=True, nargs=4, type=float)
    parser.add_argument("--ticks", nargs="+", type=int)
    parser.add_argument("--phase-index", default=0, type=int)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_bytes())
    if args.freeze_reference:
        import numpy as np
        if args.observations or args.ticks:
            parser.error("Reference compilation uses training inputs only")
        ref = training_reference(args.demo, plan, args.urdf, args.source_box, args.phase_index)
        with args.freeze_reference.open("xb") as stream:
            np.savez_compressed(stream, **ref)
    elif args.observations and args.ticks:
        print(json.dumps(inspect_replay(args.demo, plan, args.urdf, args.source_box, args.observations,
                                        args.ticks, args.phase_index), indent=2, allow_nan=False))
    else:
        parser.error("Supply observations and ticks for inspection or freeze a training reference")
