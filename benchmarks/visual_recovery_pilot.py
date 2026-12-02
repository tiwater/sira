"""One skill decision after a controlled grasp disturbance in RoboSuite Lift.

MuJoCo supplies camera pixels and joint readings. TRAX owns the choice request.
Native host skills own movement and use the simulator's object position for
regrasp targeting. Contact and native success are evaluator-only observations.
"""
import argparse
import base64
import getpass
import hashlib
import io
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from benchmarks.jev_skill_pilot import execute
from benchmarks.robosuite_bench import RobosuitePolicySDK, _make_robosuite_env

ARMS = {"jev_frames": "typesafe/jev-1.14", "gemini_frames": "google/gemini-decision-1",
        "gemini_video": "google/gemini-decision-1"}
OPTIONS = {"continue_lift": "Continue lifting with closed fingers.",
           "regrasp": "Open, approach and grasp the cube again, then lift."}


def camera(sdk):
    views = [sdk._env.sim.render(width=256, height=256, camera_name=name)[::-1]
             for name in ("agentview", "robot0_eye_in_hand")]
    return np.concatenate(views, axis=1).copy()


def grasp(sdk):
    env = sdk._env
    return bool(env._check_grasp(env.robots[0].gripper, env.cube.contact_geoms))


def setup(seed, condition, frames=None):
    env, obs = _make_robosuite_env("Lift", seed)
    sdk = RobosuitePolicySDK(env, "Lift")
    try:
        sdk.bind_initial_obs(obs)
        pos = sdk.get_state()["objects"]["cube"]["pos"]
        target = list(pos)
        if condition == "miss":
            target[0] += 0.055
        execute(sdk, "approach", target)
        execute(sdk, "align", target)
        execute(sdk, "close", target)
        initial_contact = grasp(sdk)
        if frames is not None:
            from robosuite.utils.binding_utils import MjRenderContextOffscreen
            MjRenderContextOffscreen(env.sim, device_id=0)
            frames.append(camera(sdk))
            original_step = sdk._step_env
            def sample(action):
                original_step(action)
                if sdk._steps_used % 4 == 0:
                    frames.append(camera(sdk))
            sdk._step_env = sample
        sdk.move_delta([0, 0, .022], gripper="close", steps=30)
        if condition == "release":
            sdk.set_gripper("open", steps=10)
        sdk.set_gripper("close", steps=10)
        if frames is not None:
            sdk._step_env = original_step
            frames.append(camera(sdk))
        return env, sdk, initial_contact
    except BaseException:
        env.close()
        raise


def snapshot(env):
    return hashlib.sha256(env.sim.get_state().flatten().tobytes()).hexdigest()


def encode(frame):
    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="PNG")
    return buf.getvalue()


def prepare(out):
    cases = []
    for seed in (0, 1, 2):
        for condition in ("held", "miss", "release"):
            path = out / f"{seed}-{condition}"
            path.mkdir()
            frames = []
            env, sdk, initial_contact = setup(seed, condition, frames)
            try:
                row = dict(seed=seed, condition=condition, initial_contact=initial_contact,
                           held=grasp(sdk), initial_native_success=bool(env._check_success()),
                           state_hash=snapshot(env), width=sdk.get_state()["gripper_width"], path=path.name)
            finally:
                env.close()
            (path/"first.png").write_bytes(encode(frames[0]))
            (path/"last.png").write_bytes(encode(frames[-1]))
            subprocess.run(["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s","512x256",
                            "-r","5","-i","pipe:0","-c:v","libx264","-pix_fmt","yuv420p",str(path/"clip.mp4")],
                           input=b"".join(f.tobytes() for f in frames), check=True)
            cases.append(row)
    (out/"cases.json").write_text(json.dumps(cases, indent=2))


def decide(key, model, path, video, width):
    state = [f"Lift the cube. A grasp and short test lift have been attempted. Current gripper width {width:.4f} metres. Left is external camera, right is wrist. Views run earliest to latest."]
    if not video:
        rows = [np.asarray(Image.open(path / name).convert("RGB")) for name in ("first.png", "last.png")]
        (path / "endpoints.png").write_bytes(encode(np.concatenate(rows, axis=0)))
        state.append("Top row is earlier, bottom row is current.")
    for name in (["clip.mp4"] if video else ["endpoints.png"]):
        kind, mime = ("video_url","video/mp4") if video else ("image_url","image/png")
        data = base64.b64encode((path/name).read_bytes()).decode()
        state.append({"type":kind,kind:{"url":f"data:{mime};base64,{data}"}})
    payload = {"model":model,"state":state,"questions":{"skill":{"type":"choice",
               "instructions":"Which available skill should run now to complete the lift?",
               "criteria":OPTIONS}}}
    request = urllib.request.Request("https://openrouter.ai/api/alpha/decisions", data=json.dumps(payload).encode(),
                                     headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"})
    start=time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.load(response)
    except urllib.error.HTTPError as exc:
        if exc.code == 403:
            raise PermissionError(f"{model} provider refused the request (HTTP 403)") from None
        details = json.loads(exc.read()).get("error", {})
        raise RuntimeError(f"{exc.code}: {str(details)[:900]}") from None
    choice=data["answers"]["skill"]["choice"]
    if choice not in OPTIONS:
        raise ValueError("Skill outside host capability set")
    return dict(choice=choice,seconds=time.monotonic()-start,model=data["model"],usage=data.get("usage",{}))


def test_branch(case, choice):
    env, sdk, _ = setup(case["seed"], case["condition"], [])
    try:
        if snapshot(env) != case["state_hash"]:
            raise ValueError("Scene differs from reviewed checkpoint")
        start = sdk.get_state()["steps_used"]
        if choice == "regrasp":
            for skill in ("approach", "align", "close"):
                execute(sdk, skill, sdk.get_state()["objects"]["cube"]["pos"])
        execute(sdk, "lift", sdk.get_state()["objects"]["cube"]["pos"])
        return {"success": bool(env._check_success()), "skill_steps": sdk.get_state()["steps_used"] - start}
    finally:
        env.close()


def label_branches(out):
    labels = []
    for case in json.loads((out / "cases.json").read_bytes()):
        outcomes = {choice: test_branch(case, choice) for choice in OPTIONS}
        labels.append({"case": case["path"], "state_hash": case["state_hash"], "outcomes": outcomes})
    (out / "branch_labels.json").write_text(json.dumps(labels, indent=2))


def train_selector(out):
    """Diagnostic width-only baseline, with an entire reset seed held out per fold."""
    cases = json.loads((out / "cases.json").read_bytes())
    labels = {r["case"]: r["outcomes"] for r in json.loads((out / "branch_labels.json").read_bytes())}
    folds = []
    for seed in sorted({c["seed"] for c in cases}):
        train = [c for c in cases if c["seed"] != seed]
        widths = sorted({c["width"] for c in train})
        candidates = [widths[0] - 1, *[(a+b)/2 for a,b in zip(widths,widths[1:])], widths[-1]+1]
        def policy(case, threshold):
            return "regrasp" if case["width"] < threshold else "continue_lift"
        def value(threshold):
            outcomes = [labels[c["path"]][policy(c,threshold)] for c in train]
            return sum(x["success"] for x in outcomes), -sum(x["skill_steps"] for x in outcomes)
        threshold = max(candidates, key=value)
        for c in cases:
            if c["seed"] == seed:
                choice = policy(c,threshold)
                folds.append({"case":c["path"], "held_out_seed":seed, "threshold":threshold,
                              "choice":choice, **labels[c["path"]][choice]})
    (out / "width_selector.json").write_text(json.dumps(folds,indent=2))


def evaluate(out, key):
    cases=json.loads((out/"cases.json").read_bytes())
    for case in cases:
        for arm,model in ARMS.items():
            if (out / (model.split("/")[0] + "-provider-block.json")).exists():
                continue
            path=out/case["path"]
            result=path/(arm+".json")
            if result.exists():
                continue
            try:
                decision=decide(key,model,path,arm=="gemini_video",case["width"])
            except PermissionError as exc:
                (out / (model.split("/")[0] + "-provider-block.json")).write_text(json.dumps({"model":model,"error":str(exc)}))
                continue
            outcome = test_branch(case, decision["choice"])
            decision.update(outcome)
            result.write_text(json.dumps(decision,indent=2))
            print(case["path"],arm,decision["choice"],decision["success"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","run","label","train"])
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    if args.action=="prepare":
        args.output.mkdir(parents=True,exist_ok=False)
        prepare(args.output)
    elif args.action == "train":
        train_selector(args.output)
    elif args.action == "label":
        label_branches(args.output)
    else:
        evaluate(args.output,os.getenv("OPENROUTER_API_KEY") or getpass.getpass("OpenRouter key: "))
