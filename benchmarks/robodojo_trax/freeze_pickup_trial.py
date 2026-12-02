"""Freeze an empty-site reference and an alternate pickup from training data."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from .evaluate_registration import _closure, _image, _project


def normal_approach(poses, close, anchor, grasp, swap_jaws=False):
    """Keep donor heights and horizontal jaw direction for a tabletop pickup."""
    jaw = poses[close, :3, 1].copy()
    jaw[2] = 0
    length = np.linalg.norm(jaw)
    if length < 0.5 or not np.isfinite(length):
        raise ValueError("Training jaw direction has insufficient planar support")
    jaw *= (-1 if swap_jaws else 1) / length
    down = np.array([0., 0., -1.])
    rotation = np.column_stack([down, jaw, np.cross(down, jaw)])
    tips = poses[:, :3, :3] @ anchor + poses[:, :3, 3]
    tips[:, :2] = grasp[:2]
    result = poses.copy()
    result[:, :3, :3] = rotation
    result[:, :3, 3] = tips - rotation @ anchor
    return result


def freeze(args):
    from hybrid_rollout.robodojo.robodojo_server.action_edit_kinematics import transform

    with np.load(args.calibration, allow_pickle=False) as archive:
        ref = dict(archive)
    bank = json.loads(args.skill_bank.read_bytes())
    (skill,) = [row for row in bank["skills"] if row["episode"] == args.donor_episode]
    source_plan = args.skill_bank.parent / skill["file"]
    if hashlib.sha256(source_plan.read_bytes()).hexdigest() != skill["sha256"]:
        raise ValueError("Donor plan differs from training bank")
    donor_hash = json.loads(source_plan.read_bytes())["source_sha256"]
    for path, expected in [
        (args.nominal, str(ref["source_episode"])),
        (args.donor, donor_hash),
    ]:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError("Training file differs from its frozen source")
    with h5py.File(args.nominal) as data:
        before, after = args.before, args.after
        closed = data[f"action/{args.nominal_arm}_ee_joint_states"][:, 0] < 0.5
        if not (
            0 <= before <= args.review_frame < args.nominal_close < after < len(closed)
            and args.review_frame % 15 == 0
            and closed[args.nominal_close]
            and not closed[args.nominal_close - 1]
        ):
            raise ValueError(
                "Expected an open approach followed by the annotated closure"
            )
        if closed[before : args.review_frame + 1].any():
            raise ValueError("Review must precede closure on the open approach")
        p = data[f"state/{args.nominal_arm}_ee_poses"][args.nominal_close]
        pixel = _project(data, (transform(p[:3], p[3:]) @ np.r_[ref["anchor"], 1])[:3])
        images = [
            np.asarray(
                Image.open(
                    io.BytesIO(bytes(data["vision/cam_head/colors"][t]))
                ).convert("RGB")
            )
            for t in (before, after)
        ]
    with h5py.File(args.donor) as data:
        side = skill["arm"]
        close, grasp = _closure(data, side, ref["anchor"])
        poses = np.stack(
            [transform(p[:3], p[3:]) for p in data[f"state/{side}_ee_poses"]]
        )
        opening = data[f"action/{side}_ee_joint_states"][:, 0]
        release = int(close + np.flatnonzero(opening[close:] >= 0.5)[0])
        tip = poses[:, :3, :3] @ ref["anchor"] + poses[:, :3, 3]
        if args.through_withdrawal:
            end = release + 15
            if end >= len(opening) or np.any(opening[release : end + 1] < 0.5):
                raise ValueError("No complete open-hand withdrawal")
        else:
            lifts = np.flatnonzero(tip[close:release, 2] >= tip[close, 2] + 0.03)
            if not len(lifts):
                raise ValueError("No demonstrated 3 cm lift")
            end = int(close + lifts[0])
        for key, field, idx in [
            ("camera", "extrinsic_matrix", 0),
            ("intrinsic", "intrinsic_matrix", ()),
        ]:
            if not np.allclose(
                ref[key], data["vision/cam_head/" + field][idx], rtol=0, atol=1e-5
            ):
                raise ValueError("Nominal and donor camera calibration differ")
        wrist = {}
        if args.wrist_source_box:
            import cv2
            from .pickup_trial import complete_box

            frame = args.join_frame
            if (
                frame is None
                or not 0 < frame < close
                or not args.preserve_wrist_attitude
                or np.any(opening[: frame + 1] < 0.95)
            ):
                raise ValueError(
                    "Wrist review requires an open, orientation-preserving join"
                )
            execution_arm = args.execution_arm or side
            source_view = data[f"vision/cam_{side}_wrist"]
            active_view = data[f"vision/cam_{execution_arm}_wrist"]
            im = cv2.imdecode(
                np.frombuffer(bytes(source_view["colors"][frame]), np.uint8),
                cv2.IMREAD_COLOR,
            )
            if im is None or not complete_box(args.wrist_source_box, im.shape[:2]):
                raise ValueError("Training wrist reference requires a complete box")
            q = data[f"state/{execution_arm}_ee_poses"][frame]
            wrist = dict(
                wrist_source=im,
                wrist_source_camera=source_view["extrinsic_matrix"][frame],
                wrist_source_box=args.wrist_source_box,
                wrist_source_intrinsic=source_view["intrinsic_matrix"][()],
                wrist_target_intrinsic=active_view["intrinsic_matrix"][()],
                wrist_mount=np.linalg.solve(
                    transform(q[:3], q[3:]), active_view["extrinsic_matrix"][frame]
                ),
            )
        if args.normal_approach:
            if args.through_withdrawal or not args.preserve_wrist_attitude:
                raise ValueError("A plane-normal probe requires a fixed-attitude pickup through lift")
            poses = normal_approach(poses[:end + 1], close, ref["anchor"], grasp, args.swap_jaws)
        with args.output.open("xb") as stream:
            np.savez_compressed(
                stream,
                **wrist,
                **({"tile_search": True} if args.tile_search else {}),
                **({"frame_wrist_view": True} if args.frame_wrist_view else {}),
                **({"approach_geometry": "plane_normal", "swap_jaws": args.swap_jaws}
                   if args.normal_approach else {}),
                before=images[0],
                after=images[1],
                review_frame=args.review_frame,
                planning_budget_s=args.planning_budget_s,
                pickup_pixel=pixel,
                nominal_source=ref["source_episode"],
                **({"join_frame": args.join_frame} if args.join_frame else {}),
                **(
                    {"approach_pacing": args.approach_pacing}
                    if args.approach_pacing != 1
                    else {}
                ),
                **({"execution_arm": args.execution_arm} if args.execution_arm else {}),
                **(
                    {"preserve_wrist_attitude": True}
                    if args.preserve_wrist_attitude
                    else {}
                ),
                donor_source=donor_hash,
                arm=side,
                close=close,
                poses=poses[: end + 1],
                opening=opening[: end + 1],
                source_bgr=_image(data),
                source_box=skill["source_box"],
                label=skill["object_label"],
                labels=sorted(
                    {
                        s[k]
                        for s in bank["skills"]
                        for k in ("object_label", "destination_label")
                    }
                ),
                grasp=grasp,
                patch=np.empty(0),
                **{k: ref[k] for k in ("camera", "intrinsic", "anchor", "urdf_sha256")},
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("nominal", "donor", "skill_bank", "calibration", "output"):
        parser.add_argument(name, type=Path)
    for name in ("donor-episode", "before", "after", "review-frame", "nominal-close"):
        parser.add_argument("--" + name, type=int, required=True)
    parser.add_argument("--nominal-arm", choices=("left", "right"), required=True)
    parser.add_argument("--planning-budget-s", type=float, required=True)
    parser.add_argument("--through-withdrawal", action="store_true")
    parser.add_argument("--execution-arm", choices=("left", "right"))
    parser.add_argument("--preserve-wrist-attitude", action="store_true")
    parser.add_argument("--approach-pacing", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--join-frame", type=int)
    parser.add_argument("--wrist-source-box", type=float, nargs=4)
    parser.add_argument("--normal-approach", action="store_true")
    parser.add_argument("--swap-jaws", action="store_true")
    parser.add_argument("--frame-wrist-view", action="store_true")
    parser.add_argument("--tile-search", action="store_true")
    args = parser.parse_args()
    if args.frame_wrist_view and not args.wrist_source_box:
        parser.error("Framing requires a calibrated wrist reference")
    if args.swap_jaws and not args.normal_approach:
        parser.error("Jaw reversal requires a plane-normal approach")
    if not np.isfinite(args.planning_budget_s) or args.planning_budget_s <= 0:
        parser.error("Expected a positive development planning budget")
    freeze(args)
