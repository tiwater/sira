"""Compose two verified development skill segments at an observed open, near-home state."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .freeze_recovered_replay import validated_dense_probe, validated_selected_replay
from .joint_prefix import parked_at_rest


def composition_evidence(before, after, region):
    a, b = np.asarray(before["cam_high"]), np.asarray(after["cam_high"])
    box = np.asarray(region)
    if (a.shape != b.shape or a.ndim != 3 or a.shape[2] != 3
            or a.dtype != np.uint8 or b.dtype != np.uint8
            or box.shape != (4,) or not np.issubdtype(box.dtype, np.integer)):
        raise ValueError("Invalid camera geometry or reviewed pickup region")
    x, y, u, v = box
    if not (0 <= x < u <= a.shape[1] and 0 <= y < v <= a.shape[0]):
        raise ValueError("Reviewed pickup region lies outside the camera")
    diff = np.abs(a[y:v, x:u].astype(float) - b[y:v, x:u]).max(2)
    states = [np.asarray(o["states"]) for o in (before, after)]
    positions = [np.asarray(o["eef_positions"]) for o in (before, after)]
    if any(v.shape != (14,) for v in states) or any(v.shape != (2, 3) for v in positions):
        raise ValueError("Invalid observed robot geometry")
    joints = np.max(np.abs(states[0] - states[1]))
    delta = np.linalg.norm(positions[0] - positions[1], axis=1)
    return dict(max_state_delta=float(joints), max_eef_position_delta_m=float(np.max(delta)),
                changed_pixel_fraction_above_20=float(np.mean(diff > 20)))


def admission(observed, limits):
    """Require finite measurements for every predeclared continuity check."""
    if set(limits) != set(observed):
        raise ValueError("Composition observation fields differ from declared limits")
    for name, value in observed.items():
        limit = limits[name]
        if not np.isfinite([value, limit]).all() or not 0 <= value <= limit:
            raise ValueError(f"Composition observation exceeded {name} limit")


def matched_control_evidence(before, after, control, region, anchors):
    from .landmark_track import LandmarkTrack

    source = before["cam_high"]
    if len(anchors) < 2:
        raise ValueError("Two distinct target landmarks required")
    covered = np.zeros(source.shape[:2], dtype=bool)
    yy, xx = np.ogrid[:source.shape[0], :source.shape[1]]
    distances = []
    for x, y, radius in anchors:
        if not (radius > 0 and region[0] <= x-radius and x+radius < region[2]
                and region[1] <= y-radius and y+radius < region[3]):
            raise ValueError("Invalid landmark support region")
        mask = (xx-x)**2 + (yy-y)**2 <= radius**2
        if (covered & mask).any():
            raise ValueError("Landmark support regions overlap")
        covered |= mask
        for target in (control, after):
            track = LandmarkTrack(source, mask, [x, y])
            measured = track.update(target["cam_high"])["pixel"]
            distances.append(np.linalg.norm(np.asarray(measured)-[x, y]))
    matched = composition_evidence(control, after, region)
    return dict(changed_pixel_fraction_above_20=matched["changed_pixel_fraction_above_20"],
                max_landmark_displacement_px=float(max(distances)))


def compose(prefix_run, prefix, suffix_run, suffix, design, output, control_run=None):
    spec = json.loads(design.read_bytes())
    first = validated_selected_replay(prefix_run, prefix, through_tick=spec.get("prefix_active_end"))
    start = spec.get("suffix_active_start", 0)
    if "suffix_active_start" in spec:
        second = validated_selected_replay(suffix_run, suffix)
        if type(start) is not int or not 0 < start < len(second["actions"]):
            raise ValueError("Invalid suffix boundary")
        second_hash = second["parent_sha256"]
    else:
        second = validated_dense_probe(suffix_run, suffix)
        second_hash = second["replay_parent_sha256"]
    for key in ("task", "layout", "control_dt", "instruction"):
        if first[key] != second[key]:
            raise ValueError(f"Cannot compose segments with different {key}")
    if (first["parent_sha256"] != spec["prefix_sha256"]
            or second_hash != spec["suffix_sha256"]
            or first["source_episode"] != spec["prefix_episode"]
            or second["source_episode"] != spec["suffix_episode"]):
        raise ValueError("Segments differ from reviewed native evidence")
    n = len(first["actions"])
    dest = prefix_run / "simulator" / first["source_episode"] / "observations"
    origin = suffix_run / "simulator" / str(second["source_episode"]) / "observations"
    with (np.load(dest / f"{n:06}.npz") as after, np.load(origin / f"{start:06}.npz") as before,
          np.load(dest / "000000.npz") as home):
        if not parked_at_rest(after["states"], first["actions"][-1], home["states"]):
            raise ValueError("Prefix did not finish at verified open rest")
        if start:
            with np.load(origin / "000000.npz") as reference:
                if not parked_at_rest(before["states"], second["actions"][start-1], reference["states"]):
                    raise ValueError("Suffix does not begin at verified open rest")
        observed = composition_evidence(before, after, spec["pickup_region"])
        direct = dict(observed)
        if control_run is not None:
            from .full_skill_report import report
            control = spec["time_matched_control"]
            score = report(control_run / "replay", control_run / "simulator")
            if (score["native_status"] != "native_completed" or score["task"] != first["task"]
                    or score["layout"] != first["layout"] or score["episode_id"] != control["episode"]
                    or score["active_skill_ticks"] > n or n > score["native_ticks"]):
                raise ValueError("Control must be a completed replay parked at the matching tick")
            frame = control_run / "simulator" / score["episode_id"] / "observations" / f"{n:06}.npz"
            if hashlib.sha256(frame.read_bytes()).hexdigest() != control["frame_sha256"]:
                raise ValueError("Control observation differs from reviewed evidence")
            with np.load(frame) as reference:
                observed.update(matched_control_evidence(before, after, reference, spec["pickup_region"],
                                                         control["landmark_supports"]))
        elif "time_matched_control" in spec:
            raise ValueError("Missing reviewed control")
    admission(observed, spec["limits"])
    actions = np.vstack((first["actions"], second["actions"][start:]))
    with output.open("xb") as stream:
        np.savez_compressed(stream, actions=actions, task=first["task"], layout=first["layout"],
                            instruction=first["instruction"], control_dt=first["control_dt"],
                            source_episode=first["source_episode"], suffix_episode=second["source_episode"],
                            suffix_start=n, prefix_sha256=first["parent_sha256"], suffix_sha256=second_hash, suffix_parent_start=start,
                            prefix_trace_sha256=first["trace_sha256"], suffix_trace_sha256=second["trace_sha256"],
                            composition_design_sha256=hashlib.sha256(design.read_bytes()).hexdigest())
    return dict(suffix_start=n, commands=len(actions), observed=observed, direct=direct)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("prefix_run", "prefix", "suffix_run", "suffix", "design", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--control-run", type=Path)
    print(json.dumps(compose(**vars(cli.parse_args())), indent=2))
