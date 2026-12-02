"""Simulator-only Lift pilot. The native host owns pose observations, skills and scoring."""
import argparse
import getpass
import json
import os
import time
import urllib.request
from pathlib import Path

from benchmarks.robosuite_bench import RobosuitePolicySDK, _make_robosuite_env

MODEL = "typesafe/jev-1.14"
SKILLS = {
    "approach": "Move the open gripper 8 cm above the object.",
    "align": "Move the open fingers down to the observed object center.",
    "close": "Close the fingers at the current position.",
    "lift": "Raise the current end effector 12 cm with the fingers closed.",
}


def choose(state, key):
    payload = {"model": MODEL, "state": state, "questions": {"skill": {
        "type": "choice", "instructions": "Choose the next skill to grasp the cube and lift it off the table. Use the observed geometry and completed calls.",
        "criteria": SKILLS}}}
    request = urllib.request.Request("https://openrouter.ai/api/alpha/decisions",
                                     data=json.dumps(payload, allow_nan=False).encode(),
                                     headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=30) as reply:
        response = json.load(reply)
    choice = response["answers"]["skill"]["choice"]
    if choice not in SKILLS:
        raise ValueError("Unavailable skill")
    return choice, {"model": response["model"], "seconds": time.monotonic()-start,
                    "usage": response.get("usage", {})}


def execute(sdk, choice, pos):
    if choice in ("approach", "align"):
        x, y, z = pos
        return sdk.move_to([x, y, z + (0.08 if choice == "approach" else 0)], gripper="open")
    if choice == "close":
        return sdk.set_gripper("close")
    if choice == "lift":
        return sdk.move_delta([0, 0, 0.12], gripper="close", steps=60)
    raise ValueError("Unavailable skill")


def episode(seed, key=None):
    env, obs = _make_robosuite_env("Lift", seed)
    calls = []
    try:
        sdk = RobosuitePolicySDK(env, "Lift")
        sdk.bind_initial_obs(obs)
        initial = sdk._build_state()
        for i in range(8 if key else len(SKILLS)):
            state = sdk._build_state()
            if env._check_success() or state["steps_used"] >= state["max_steps"]:
                break
            pos = state["objects"]["cube"]["pos"]
            if key:
                choice, metrics = choose({"object_xyz_m": pos, "gripper_xyz_m": state["eef_pos"],
                                          "gripper_width_m": state["gripper_width"],
                                          "skill_history": [c["skill"] for c in calls]}, key)
            else:
                choice, metrics = tuple(SKILLS)[i], {}
            receipt = execute(sdk, choice, pos)
            calls.append({"skill": choice, "receipt": receipt, **metrics})
        return {"seed": seed, "initial_object": initial["objects"]["cube"]["pos"],
                "initial_gripper": initial["eef_pos"], "calls": calls,
                "native_success": bool(env._check_success()), "steps": sdk._build_state()["steps_used"]}
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--fixed-only", action="store_true")
    args = p.parse_args()
    key = None if args.fixed_only else os.environ.get("OPENROUTER_API_KEY") or getpass.getpass("OpenRouter key: ")
    report = {"task": "Lift", "evidence": "native robosuite simulator, privileged object position",
              "fixed": episode(0)}
    args.output.write_text(json.dumps(report, indent=2))
    if not args.fixed_only:
        report["jev"] = episode(0, key)
        report["matched_initial_poses"] = all(report["fixed"][k] == report["jev"][k] for k in ("initial_object","initial_gripper"))
        args.output.write_text(json.dumps(report, indent=2))
    print({k:v["native_success"] for k,v in report.items() if isinstance(v,dict)})


if __name__ == "__main__":
    main()
