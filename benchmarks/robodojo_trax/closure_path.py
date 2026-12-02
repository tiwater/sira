"""Compile a vertical grasp from a screened closure pose and recorded tip heights."""
import numpy as np
from scipy.optimize import least_squares

from .pickup_trial import raised_bridge


def compile_vertical_grasp(home, closure, pose_at, bounds, guard, anchor, heights,
                           close, opening, *, transfer_reserve_m=0., closure_threshold=.5, subdivide_transfer=False):
    """Return active-arm joint/gripper commands and the open transfer length.

    Home and closure belong to the same robot base frame. The caller supplies a
    feasible closure and a donor segment spanning open approach, closure and lift.
    The robot geometry check covers self-collision. Scene contact requires replay.
    """
    home, closure, heights, opening = [np.asarray(x, dtype=float) for x in
                                       (home, closure, heights, opening)]
    bounds = np.asarray(bounds, dtype=float)
    if (home.ndim != 1 or closure.shape != home.shape or bounds.shape != (2, len(home))
            or not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1])
            or any(np.any((q < bounds[0]) | (q > bounds[1])) for q in (home, closure))
            or heights.ndim != 1
            or opening.shape != heights.shape or not 0 < close < len(heights)-1
            or not all(np.isfinite(x).all() for x in (home, closure, heights, opening))
            or not np.all((opening >= 0.) & (opening <= 1.)) or opening[0] < .95
            or not 0 < closure_threshold < .95
            or np.any(opening[:close] < closure_threshold) or np.any(opening[close:] >= closure_threshold)
            or min(heights[0], heights[-1]) <= heights[close]):
        raise ValueError("Expected an open approach followed by a closed lift")
    at_close = pose_at(closure)
    attitude = at_close[:3, :3]
    center = at_close[:3, 3] + attitude @ anchor
    path = np.empty((len(heights), len(closure)))
    path[close] = closure
    for indices in (range(close-1, -1, -1), range(close+1, len(heights))):
        previous = closure
        for index in indices:
            target = center + [0., 0., heights[index]-heights[close]]

            def residual(q):
                pose = pose_at(q)
                rotation = pose[:3, :3]
                return np.r_[pose[:3, 3] + rotation @ anchor - target,
                             .1 * (rotation-attitude).ravel(), .001*(q-previous)]

            fit = least_squares(residual, previous, bounds=bounds, max_nfev=80)
            if (np.linalg.norm(fit.fun[:3]) > .003 or np.linalg.norm(fit.fun[3:12]) > .004
                    or np.max(abs(fit.x-previous)) > .1):
                raise ValueError(f"Unresolved vertical grasp at source frame {index}")
            guard.validate_path(np.stack([previous, fit.x]))
            path[index] = previous = fit.x

    bridge = raised_bridge(home, path[0], pose_at, bounds, guard, anchor, transfer_reserve_m,
                           **({"subdivide": True} if subdivide_transfer else {}))
    # The bridge solver may reach the requested pose on a slightly different
    # joint configuration. Validate the actual chord sent at this junction.
    if np.max(abs(bridge[-1]-path[1])) > .1:
        raise ValueError("Open bridge ends too far from the approach")
    guard.validate_path(np.stack([bridge[-1], path[1]]))
    return (np.column_stack([np.vstack([bridge, path[1:]]),
                             np.r_[np.ones(len(bridge)), opening[1:]]]), len(bridge))


def select_grasp_for_carry(candidates, approach, transfer):
    """Choose the shortest screened acquisition plus transfer in source commands."""
    best = None
    screening = []
    for index, closure in enumerate(candidates):
        row = {"candidate": index}
        screening.append(row)
        try:
            path, bridge = approach(closure)
            row["acquisition_commands"] = len(path)
            carry = transfer(path[-1, :-1])
            row["carry_commands"] = len(carry)
        except ValueError as exc:
            row["refusal"] = str(exc)
            continue
        commands = len(path) + len(carry)
        if best is None or commands < best[0]:
            best = commands, index, path, bridge
    if best is None:
        raise ValueError(f"No grasp supports the requested carry: {screening}")
    _, selected, path, bridge = best
    return path, bridge, {"selected_candidate": selected, "screening": screening}


def append_grasp(parent, observation, donor, design, robot, output):
    """Append a screened second skill to an archived simulator prefix."""
    import hashlib
    import json
    import h5py
    from hybrid_rollout.robodojo.robodojo_server.action_edit_kinematics import transform
    from .held_placement import robot_geometry

    spec = json.loads(design.read_bytes())
    for name, path in (("parent", parent), ("observation", observation), ("donor", donor)):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != spec[name+"_sha256"]:
                raise ValueError(f"{name} identity differs from the screened grasp")
    with np.load(parent, allow_pickle=False) as f:
        skill = dict(f)
    side = ("left", "right").index(spec["arm"])
    joints = slice(7*side, 7*side+6)
    with np.load(observation, allow_pickle=False) as f:
        state = f["states"]
        measured = transform(f["eef_positions"][side], f["eef_quaternions_wxyz"][side])
    if np.max(abs(state-skill["actions"][-1])) > .001 or min(state[[6,13]]) < .95:
        raise ValueError("Parent must end at the screened open home configuration")
    fk, guard, bounds = robot_geometry(robot, spec["urdf_sha256"])
    home = state[joints]
    root = measured @ np.linalg.inv(fk.matrix(home))
    def pose_at(q):
        return root @ fk.matrix(q)
    anchor = np.asarray(spec["anchor_m"])
    start, close, end = spec["donor_frames"]
    arm = spec["donor_arm"]
    with h5py.File(donor) as f:
        poses = f[f"state/{arm}_ee_poses"]
        if not 0 <= start < close < end < len(poses):
            raise ValueError("Incomplete demonstrated grasp interval")
        recorded = np.stack([transform(q[:3],q[3:]) for q in poses[start:end+1]])
        opening = f[f"action/{arm}_ee_joint_states"][start:end+1,0]
    heights = (recorded[:,:3,:3] @ anchor + recorded[:,:3,3])[:,2]
    target = np.asarray(spec["target_xyz_m"], dtype=float)
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError("Expected a measured closure target")

    def approach(closure):
        closure = np.asarray(closure, dtype=float)
        measured_closure = pose_at(closure)
        tip = measured_closure[:3, 3] + measured_closure[:3, :3] @ anchor
        if np.linalg.norm(tip-target) > .003:
            raise ValueError("Closure no longer matches the screened target")
        return compile_vertical_grasp(home, closure, pose_at, bounds, guard, anchor,
                                      heights, close-start, opening)

    selection = {}
    if "carry_goal" in spec:
        from .held_placement import heading_carry
        goal = spec["carry_goal"]
        def transfer(endpoint):
            return heading_carry(endpoint, pose_at, bounds, guard, anchor, goal["release_xyz"],
                                 goal["yaw_delta_rad"], goal["transit_height_m"],
                                 goal["demonstrated_tilt_limit_rad"],
                                 preserve_jaw_inclination=goal.get("preserve_jaw_inclination", False))
        active, bridge, selection = select_grasp_for_carry(spec["closure_candidates"], approach, transfer)
    else:
        active, bridge = approach(spec["closure_joints"])
    suffix = np.repeat(state[None], len(active), axis=0)
    suffix[:, joints] = active[:,:-1]
    suffix[:, 7*side+6] = active[:,-1]
    before = len(skill["actions"])
    skill.update(actions=np.vstack([skill["actions"], suffix]).astype(np.float32),
                 secondary_start=before, parent_sha256=spec["parent_sha256"],
                 grasp_design_sha256=hashlib.sha256(design.read_bytes()).hexdigest())
    with output.open("xb") as stream:
        np.savez_compressed(stream, **skill)
    return dict(parent_commands=before, open_transfer_commands=bridge, grasp_commands=len(active), **selection)


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "observation", "donor", "design", "robot", "output"):
        cli.add_argument(name, type=Path)
    print(json.dumps(append_grasp(**vars(cli.parse_args())), indent=2))
