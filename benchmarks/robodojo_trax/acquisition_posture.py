"""Attach a same-hand demonstrated wrist path to a frozen acquisition reference."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .demonstration import compile_episode, rotation, wxyz
from .regrasp_phase import handover_acquisitions


def compile_posture(reference, demo, task, expected_sha256, urdf, output):
    import h5py
    from hybrid_rollout.robodojo.robodojo_server.video_projection import finger_visual_anchor

    donor = compile_episode(demo, task, expected_sha256)
    with np.load(reference, allow_pickle=False) as data:
        ref = dict(data)
    phases = [phase for phase in handover_acquisitions(donor) if phase["arm"] == str(ref["arm"])]
    if len(phases) != 1:
        raise ValueError("Expected one same-hand acquisition in the donor")
    phase, = phases
    start, close = phase["observe"], phase["close"]
    anchor, _ = finger_visual_anchor(urdf)
    with h5py.File(demo) as data:
        poses = data[f"action/{phase['arm']}_ee_poses"][start:close+1]
    if start >= close or not np.isfinite(poses).all():
        raise ValueError("Invalid posture demonstration")
    with output.open("xb") as stream:
        np.savez_compressed(stream, **ref, donor_quaternions=poses[:, 3:], anchor=anchor,
                            donor_source_sha256=expected_sha256, donor_observe=start, donor_close=close,
                            donor_urdf_sha256=hashlib.sha256(urdf.read_bytes()).hexdigest())


def apply_posture(points, arm, start, close, end, ref):
    """Preserve the translated finger anchor and restore the original wrist path."""
    quats = ref["donor_quaternions"]
    interp = Slerp(np.linspace(0., 1., len(quats)), rotation(quats))
    closure = next(p for p in points if p["frame"] == close)
    goal = closure["arms"][arm]
    goal_rotation = rotation(goal["quaternion_wxyz"])
    close_tip = goal["position"] + goal_rotation.apply(ref["anchor"])
    closing_offset = interp(1.) * goal_rotation.inv()
    offsets = ref.get("donor_tip_offsets")
    if offsets is not None and (offsets.shape != (len(quats),3) or not np.isfinite(offsets).all()
                                or not np.allclose(offsets[-1], 0)):
        raise ValueError("Expected a finite demonstrated fingertip path ending at the grasp")
    for point in points:
        frame = point["frame"]
        if not start <= frame < end:
            continue
        target = point["arms"][arm]
        original = rotation(target["quaternion_wxyz"])
        if frame <= close:
            revised = interp((frame-start)/(close-start))
        else:
            remaining = (end-frame)/(end-close)
            revised = Rotation.from_rotvec(remaining*closing_offset.as_rotvec()) * original
        tip = target["position"] + original.apply(ref["anchor"])
        if frame <= close and offsets is not None:
            fraction = (frame-start)/(close-start)
            times = np.linspace(0., 1., len(offsets))
            tip = close_tip + [np.interp(fraction, times, values) for values in offsets.T]
        target["position"] = (tip - revised.apply(ref["anchor"])).tolist()
        target["quaternion_wxyz"] = wxyz(revised).tolist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("reference", "demo", "urdf", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--task", required=True)
    parser.add_argument("--donor-sha256", required=True)
    args = parser.parse_args()
    compile_posture(args.reference, args.demo, args.task, args.donor_sha256, args.urdf, args.output)
