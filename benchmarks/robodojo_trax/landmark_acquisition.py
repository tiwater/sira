"""Compile a development acquisition from two corresponding planar landmarks and a demonstrated grasp."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .closure_path import compile_vertical_grasp
from .held_placement import robot_geometry
from .object_registration import plane_projection, project


def map_grasp(source_pixels, target_pixels, source_projection, target_projection, tip):
    def segment(pixels, projection):
        pixels = np.asarray(pixels, dtype=float)
        if pixels.shape != (2, 2) or not np.isfinite(pixels).all():
            raise ValueError("Expected two visible corresponding landmarks")
        return np.array([project(np.linalg.inv(projection), v) for v in pixels])
    source = segment(source_pixels, source_projection)
    target = segment(target_pixels, target_projection)
    before, after = source[1]-source[0], target[1]-target[0]
    lengths = np.linalg.norm([before, after], axis=1)
    if np.min(lengths) <= 1e-6:
        raise ValueError("Landmarks do not determine a direction")
    yaw = np.arctan2(before[0]*after[1]-before[1]*after[0], before@after)
    turn = Rotation.from_euler("z", yaw)
    xy = target[0] + turn.as_matrix()[:2, :2] @ (tip[:2]-source[0])
    return np.r_[xy, tip[2]], turn, float(lengths[1]/lengths[0])


def projected_obstacle_overlaps(path, pose_at, projection, local_points, polygon, image_shape):
    """Count open approach poses whose projected tool envelope covers a reviewed obstacle."""
    import cv2

    local = np.asarray(local_points, dtype=float)
    boundary = np.asarray(polygon, dtype=float)
    if (local.ndim != 2 or local.shape[1] != 3 or len(local) < 3
            or boundary.ndim != 2 or boundary.shape[1] != 2 or len(boundary) < 3
            or not np.isfinite(local).all() or not np.isfinite(boundary).all()
            or np.any(boundary < 0) or np.any(boundary >= np.asarray(image_shape[::-1]))):
        raise ValueError("Invalid tool envelope or reviewed obstacle polygon")
    mask = np.zeros(image_shape, np.uint8)
    cv2.fillPoly(mask, [np.rint(boundary).astype(np.int32)], 1)
    test = np.empty_like(mask)
    blocked = []
    hom = np.column_stack((local, np.ones(len(local))))
    for i, q in enumerate(path):
        view = hom @ (projection @ pose_at(q)).T
        if np.min(view[:, 2]) <= 0:
            raise ValueError("Tool projection crosses camera plane")
        uv = np.rint(view[:, :2]/view[:, 2:]).astype(np.int32)
        test.fill(0)
        cv2.fillConvexPoly(test, cv2.convexHull(uv), 1)
        if np.any(mask & test):
            blocked.append(i)
    return blocked


def native_grasp_interval(directory, skill, spec, transform):
    """Load measured tool poses and acknowledged openings from a bounded native replay."""
    from .freeze_recovered_replay import validated_dense_probe

    source = validated_dense_probe(directory, skill)
    episode = str(source["source_episode"])
    start, close, end = spec["donor_frames"]
    view = spec["donor_view_tick"]
    if (source["trace_sha256"] != spec["donor_trace_sha256"] or episode != spec["donor_episode"]
            or str(source["task"]) != spec["task"] or float(source["control_dt"]) != spec["control_dt"]
            or not 0 <= view < close or not 1 <= start < close < end <= len(source["actions"])):
        raise ValueError("Native donor identity, interval or control period differs")
    observations = directory / "simulator" / episode / "observations"
    if hashlib.sha256((observations / f"{view:06}.npz").read_bytes()).hexdigest() != spec["donor_view_sha256"]:
        raise ValueError("Native donor view differs from the reviewed observation")
    side = ("left", "right").index(spec["donor_arm"])
    poses = []
    taught = None
    for tick in range(start, end+1):
        with np.load(observations / f"{tick:06}.npz", allow_pickle=False) as row:
            poses.append(transform(row["eef_positions"][side], row["eef_quaternions_wxyz"][side]))
            if tick == close:
                taught = row["states"][7*side:7*side+6]
    opening = source["actions"][start-1:end, 7*side+6]
    return np.stack(poses), opening, taught


def compile_acquisition(donor, observation, calibration, robot, design, output, parent=None, *, preview_offset_px=None, native_donor=None):
    if preview_offset_px is None:
        if output is None:
            raise ValueError("Acquisition compilation requires an output path")
    else:
        offset = np.asarray(preview_offset_px, float)
        if offset.shape != (2,) or not np.isfinite(offset).all() or output is not None:
            raise ValueError("Staging preview requires a finite pixel offset and no executable output")

    import h5py
    from hybrid_rollout.robodojo.robodojo_server.action_edit_kinematics import transform

    spec = json.loads(design.read_bytes())
    for key, path in (("donor", donor), ("observation", observation), ("calibration", calibration)):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != spec[key + "_sha256"]:
                raise ValueError(f"Changed {key} input")
    reset = json.loads((observation.parents[2] / "reset.json").read_bytes())
    meta = reset["metadata"]
    tick = spec.get("start_tick", 0)
    if type(tick) is not int or tick < 0 or bool(tick) != (parent is not None):
        raise ValueError("Non-reset acquisition requires an acknowledged parent")
    if (observation.name != f"{tick:06}.npz" or observation.parent.name != "observations"
            or observation.parents[1].name != reset["episode_id"] or reset["step_id"] != 0
            or not meta["no_rollback"] or reset["episode_id"] != spec["source_episode"]
            or (meta["task"], meta["layout_id"], meta["control_dt"])
            != (spec["task"], spec["layout"], spec["control_dt"])):
        raise ValueError("Starting observation differs from reviewed native reset")
    with np.load(calibration, allow_pickle=False) as c:
        cam, k, anchor = [c[key] for key in ("camera", "intrinsic", "anchor")]
        fk, guard, bounds = robot_geometry(robot, str(c["urdf_sha256"]))
    with np.load(observation, allow_pickle=False) as obs:
        state, xyz, quat = [obs[key] for key in ("states", "eef_positions", "eef_quaternions_wxyz")]
        instruction = str(obs["instruction"].item())
        shape = obs["cam_high"].shape[:2] if "open_obstacle" in spec else None
    prefix = None
    if parent is not None:
        from .freeze_recovered_replay import validated_selected_replay
        from .joint_prefix import parked_at_rest
        prefix = validated_selected_replay(observation.parents[3], parent, through_tick=tick)
        with np.load(observation.with_name("000000.npz"), allow_pickle=False) as home:
            if (prefix["parent_sha256"] != spec["parent_sha256"] or prefix["source_episode"] != reset["episode_id"]
                    or not parked_at_rest(state, prefix["actions"][-1], home["states"])):
                raise ValueError("Acquisition handoff differs from the verified open-rest parent")
    if min(state[[6, 13]]) < .95:
        raise ValueError("Expected an observed open starting state")
    start, close, end = spec["donor_frames"]
    arm = spec["donor_arm"]
    if native_donor is not None:
        poses, opening, taught = native_grasp_interval(native_donor, donor, spec, transform)
        source_cam, source_k = cam, k
    else:
        if "donor_trace_sha256" in spec:
            raise ValueError("Missing reviewed native donor")
        with h5py.File(donor) as f:
            if not 0 <= start < close < end < len(f[f"state/{arm}_ee_poses"]):
                raise ValueError("Incomplete grasp interval")
            poses = np.stack([transform(row[:3], row[3:]) for row in f[f"state/{arm}_ee_poses"][start:end+1]])
            opening = f[f"action/{arm}_ee_joint_states"][start:end+1, 0]
            taught = f[f"state/{arm}_arm_joint_states"][close]
            view = spec["donor_view_tick"]
            source_cam = f["vision/cam_head/extrinsic_matrix"][view]
            source_k = f["vision/cam_head/intrinsic_matrix"][()]
    tips = poses[:, :3, :3] @ anchor + poses[:, :3, 3]
    at = close-start
    target_pixels = np.asarray(spec["target_pixels"], float)
    if preview_offset_px is not None:
        target_pixels = target_pixels + offset
    target, turn, ratio = map_grasp(spec["source_pixels"], target_pixels,
        plane_projection(source_cam, source_k, tips[at, 2]), plane_projection(cam, k, tips[at, 2]), tips[at])
    jaw = turn.apply(poses[at, :3, 1])
    tilt = np.arccos(np.clip(-poses[:, 2, 0], -1, 1)).max()
    rows = []
    best = None
    for side, name in enumerate(("left", "right")):
        joints = slice(7*side, 7*side+6)
        home = state[joints]
        root = transform(xyz[side], quat[side]) @ np.linalg.inv(fk.matrix(home))
        def pose_at(q):
            return root @ fk.matrix(q)
        for polarity in (1, -1):
            row = dict(arm=name, polarity=polarity)
            rows.append(row)
            direction = polarity*jaw
            def residual(q):
                m = pose_at(q)
                return np.r_[m[:3, :3]@anchor+m[:3, 3]-target, .12*(m[:3, 1]-direction),
                             .15*max(0., m[2, 0]+np.cos(tilt))]
            seeds = (home, taught, np.mean(bounds, axis=0))
            fits = sorted((least_squares(residual, np.clip(seed, *bounds), bounds=bounds, max_nfev=200)
                           for seed in seeds), key=lambda f: np.linalg.norm(f.fun))
            reasons = []
            for fit in fits:
                m = pose_at(fit.x)
                if (np.linalg.norm(fit.fun[:3]) > .003 or m[:3, 1]@direction < np.cos(np.deg2rad(3))
                        or -m[2, 0] < np.cos(tilt+.001)):
                    reasons.append("closure outside demonstrated envelope")
                    continue
                try:
                    path, bridge = compile_vertical_grasp(home, fit.x, pose_at, bounds, guard,
                                                          anchor, tips[:, 2], at, opening,
                                                          closure_threshold=spec.get("closure_threshold", .5),
                                                          subdivide_transfer=spec.get("subdivide_transfer", False))
                except ValueError as exc:
                    reasons.append(str(exc))
                    continue
                if "open_obstacle" in spec:
                    obstacle = spec["open_obstacle"]
                    projection = k @ np.diag([1., -1., -1.]) @ np.linalg.inv(cam)[:3]
                    count = bridge + at - 1
                    blocked = projected_obstacle_overlaps(path[:count, :-1], pose_at, projection,
                                  obstacle["tool_points_m"], obstacle["polygon_px"], shape)
                    if blocked:
                        reasons.append(f"Projected open tool intersects obstacle on {len(blocked)} commands")
                        continue
                row.update(commands=len(path), open_transfer=bridge)
                if best is None or len(path) < best[0]:
                    actions = np.repeat(state[None], len(path), axis=0)
                    actions[:, joints] = path[:, :-1]
                    actions[:, 7*side+6] = path[:, -1]
                    best = len(path), actions, name, polarity
                break
            if "commands" not in row:
                row["refusals"] = reasons
    result = dict(target_m=target.tolist(), rotation_rad=float(turn.as_rotvec()[2]), length_ratio=ratio,
                  source_episode=spec["source_episode"], candidates=rows)
    if preview_offset_px is not None:
        result["proposed_offset_px"] = offset.tolist()
        result["scope"] = "Planning-only grasp at a proposed staging destination"
        if best is not None:
            result.update(selected_arm=best[2], selected_polarity=best[3], acquisition_commands=best[0])
        return result
    if best is not None:
        length, actions, name, polarity = best
        provenance = {}
        if prefix is not None:
            actions = np.vstack((prefix["actions"], actions))
            provenance = dict(suffix_start=tick, parent_sha256=prefix["parent_sha256"],
                              parent_trace_sha256=prefix["trace_sha256"])
        with output.open("xb") as stream:
            np.savez_compressed(stream, **provenance, actions=actions.astype(np.float32), source_episode=spec["source_episode"],
                                instruction=instruction, layout=spec["layout"], task=spec["task"],
                                control_dt=spec["control_dt"],
                                **({"closure_threshold": spec["closure_threshold"]} if "closure_threshold" in spec else {}),
                                design_sha256=hashlib.sha256(design.read_bytes()).hexdigest())
        result.update(selected_arm=name, selected_polarity=polarity, commands=len(actions))
        if prefix is not None:
            result["suffix_start"] = tick
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("donor", "observation", "calibration", "robot", "design"):
        cli.add_argument(name, type=Path)
    cli.add_argument("output", type=Path, nargs="?")
    cli.add_argument("--parent", type=Path)
    cli.add_argument("--native-donor", type=Path, help="Native run that executed the supplied donor skill")
    cli.add_argument("--preview-offset-px", type=float, nargs=2, metavar=("DX", "DY"),
                     help="Screen a proposed image-space staging translation without exporting commands")
    print(json.dumps(compile_acquisition(**vars(cli.parse_args())), indent=2))
