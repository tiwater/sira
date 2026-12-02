"""Compare overhead RGB changes near a measured moving fingertip across native replay runs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def interval(first, second, uv, radius, intensity_delta):
    first, second, uv = (np.asarray(x) for x in (first, second, uv))
    if (first.dtype != np.uint8 or second.dtype != np.uint8 or first.shape != second.shape
            or first.ndim != 3 or first.shape[2] != 3 or uv.shape != (2, 2)
            or not np.isfinite(uv).all() or radius <= 0 or not 0 <= intensity_delta <= 255):
        raise ValueError("Expected equal RGB frames and two finite pixel locations")
    h,w = first.shape[:2]
    if np.any(uv < radius) or np.any(uv > [w-1-radius,h-1-radius]):
        raise ValueError("Fingertip neighborhood extends outside the camera image")
    yy,xx = np.ogrid[:h,:w]
    neighborhood = np.zeros((h,w), dtype=bool)
    for u,v in uv:
        neighborhood |= (xx-u)**2+(yy-v)**2 <= radius**2
    changed = abs(first.astype(np.int16)-second).max(2) > intensity_delta
    return dict(projected_travel_px=float(np.linalg.norm(uv[1]-uv[0])),
                image_hash_changed=not np.array_equal(first,second),
                changed_fraction_at_arm=float(np.mean(changed[neighborhood])),
                changed_fraction_full_image=float(np.mean(changed)))


def paired(runs, skills, calibration, ticks, arm, radius, intensity_delta):
    from hybrid_rollout.robodojo.robodojo_server.video_projection import pinhole_project

    if len(runs) != 2 or len(skills) != 2 or len(ticks)<2 or ticks!=sorted(set(ticks)) or ticks[0]<0:
        raise ValueError("Expected two dense replay trials and increasing observation ticks")
    with np.load(calibration,allow_pickle=False) as data:
        cam,intr,anchor = (data[k] for k in ("camera","intrinsic","anchor"))
    first_actions = None
    rows = []
    side = ("left","right").index(arm)
    for run,skill in zip(runs,skills):
        meta = json.loads((run/"replay/run.json").read_bytes())
        if (meta["preset"] != "dense" or meta["prefix_sha256"] != hashlib.sha256(skill.read_bytes()).hexdigest()
                or meta.get("bank_selection") or meta.get("contact_registration") or meta.get("phase_tick") is not None):
            raise ValueError("Expected the requested unmodified dense command prefix")
        with np.load(skill,allow_pickle=False) as data:
            actions = data["actions"][:ticks[-1]]
        if len(actions)!=ticks[-1] or (first_actions is not None and not np.array_equal(first_actions,actions)):
            raise ValueError("The two skill executions differ within the comparison window")
        first_actions = actions
        episode = meta["episode_id"]
        at = 0
        while at < ticks[-1]:
            intent = json.loads((run/"replay"/f"intent-{at:04}.json").read_bytes())
            receipt = json.loads((run/"replay"/f"receipt-{at:04}.json").read_bytes())
            count = receipt["ack_count"]
            if (intent["episode_id"] != episode or receipt["episode_id"] != episode
                    or receipt["request_id"] != intent["request_id"] or intent["start_tick"] != at
                    or not 0 < count <= len(intent["source_frames"]) or receipt["step_id"] != at+count
                    or intent["source_frames"][:count] != list(range(at,at+count))):
                raise ValueError("Unreconciled dense replay in camera comparison")
            at += count
        folder = run/"simulator"/episode/"observations"
        def reading(tick):
            with np.load(folder/f"{tick:06}.npz",allow_pickle=False) as obs:
                wrist = Rotation.from_quat(np.roll(obs["eef_quaternions_wxyz"][side],-1))
                return obs["cam_high"], obs["eef_positions"][side] + wrist.apply(anchor)
        measures = []
        first,x = reading(ticks[0])
        for a,b in zip(ticks,ticks[1:]):
            second,y = reading(b)
            points = np.stack([pinhole_project(pt,cam,intr) for pt in (x,y)])
            changes = interval(first,second,points,radius,intensity_delta)
            measures.append(dict(ticks=[a,b],tip_displacement_mm=float(1000*np.linalg.norm(y-x)),**changes))
            first,x = second,y
        rows.append(dict(episode=episode,rows=measures))
    return dict(arm=arm,radius_px=radius,channel_delta=intensity_delta,rows=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs",type=Path,nargs=2,required=True)
    cli.add_argument("--skills",type=Path,nargs=2,required=True)
    cli.add_argument("--calibration",type=Path,required=True)
    cli.add_argument("--ticks",type=int,nargs="+",required=True)
    cli.add_argument("--arm",choices=("left","right"),required=True)
    cli.add_argument("--radius",type=int,required=True)
    cli.add_argument("--intensity-delta",type=int,required=True)
    print(json.dumps(paired(**vars(cli.parse_args())),indent=2,allow_nan=False))
