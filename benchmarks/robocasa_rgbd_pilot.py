"""RGB-D simulator transfer pilot through the native RoboCasa365 Gym interface."""

import argparse
import hashlib
import json
import uuid
from pathlib import Path

import numpy as np

from benchmarks.libero_rgbd_pilot import Grounder, LiberoHost
from sira.mcp_protocol import MCPClient
from sira.sandbox import (
    GovernedMCPProxy,
    check_mcp_policy_ast,
    execute_sandboxed_python,
)


class KitchenHost(LiberoHost):
    camera = "robot0_agentview_left"

    def __init__(self, env, obs, grounder, horizon):
        self.env = env
        self.obs = obs
        self.grounder = grounder
        self.horizon = horizon
        self.steps = 0
        self.ended = False
        self.success = False
        self.detections = []
        self.servo_stride = 5
        self.waypoints = []

    def locate(self, label):
        key = "video." + self.camera
        rgb = self.obs[key]
        proposals = sorted(self.grounder.detect(rgb, label, 256), reverse=True)
        self.detections.append(
            {"label": label, "proposals": proposals, "step": self.steps}
        )
        if not proposals or (
            len(proposals) > 1 and proposals[0][0] - proposals[1][0] < 0.05
        ):
            return {"ok": False, "reason": "missing_or_ambiguous_detection"}
        x1, y1, x2, y2 = proposals[0][1]
        u, v = round((x1 + x2) / 2), round((y1 + y2) / 2)
        return self.position_from_pixel(u, v)

    def position_from_pixel(self, u, v):
        from robosuite.utils import camera_utils, transform_utils

        key = "video." + self.camera
        h, w = self.obs[key].shape[:2]
        if not 0 <= u < w or not 0 <= v < h:
            return {"ok": False, "reason": "invalid_pixel"}
        sim = self.env.unwrapped.env.sim
        depth = camera_utils.get_real_depth_map(
            sim, self.obs[key + "_depth"].squeeze(-1)
        )
        z = float(depth[v, u])
        if not np.isfinite(z) or z <= 0:
            return {"ok": False, "reason": "missing_depth"}
        intrinsic = camera_utils.get_camera_intrinsic_matrix(sim, self.camera, h, w)
        xyz_camera = np.linalg.solve(intrinsic, [u, v, 1.0]) * z
        camera_world = camera_utils.get_camera_extrinsic_matrix(sim, self.camera)
        xyz_world = (camera_world @ [*xyz_camera, 1.0])[:3]
        base_rot = transform_utils.quat2mat(self.obs["state.base_rotation"])
        xyz_base = base_rot.T @ (xyz_world - self.obs["state.base_position"])
        return {"ok": True, "xyz": xyz_base.tolist()}

    def state(self):
        fingers = self.obs["state.gripper_qpos"]
        return {
            "xyz": self.obs["state.end_effector_position_relative"].tolist(),
            "width": float(abs(fingers[0] - fingers[1])),
        }

    def step(self, delta, grip, count):
        if grip not in (-1, 1) or not np.isfinite(delta).all():
            raise ValueError("invalid OSC action")
        action = {
            "action.end_effector_position": np.clip(delta, -1, 1),
            "action.end_effector_rotation": np.zeros(3),
            "action.gripper_close": np.array([int(grip == 1)]),
            "action.base_motion": np.zeros(4),
            "action.control_mode": np.array([0.0]),
        }
        for _ in range(count):
            if self.ended:
                break
            self.obs, _, terminated, truncated, info = self.env.step(action)
            self.steps += 1
            self.success = bool(info["success"])
            self.ended = (
                self.success or terminated or truncated or self.steps >= self.horizon
            )


def main():
    import gymnasium as gym
    import robocasa

    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--detector", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    by_instruction = args.policy.is_dir()
    source = None if by_instruction else args.policy.read_text()
    args.out.mkdir(parents=True, exist_ok=False)
    grounder = Grounder(args.detector)
    for task, original_seeds in [
        ("PickPlaceCounterToStove", [0, 1]),
        ("PrepareCoffee", [0, 1]),
        ("GatherTableware", [2, 3]),
    ]:
        for seed in original_seeds:
            if by_instruction:
                seed += 4
            row = {
                "task": task,
                "seed": seed,
                "evidence_source": "simulator",
                "split": "pretrain",
                "compiler": "public_instruction"
                if by_instruction
                else "frozen_generic",
                "port": "arm_only_rgbd",
                "version": robocasa.__version__,
            }
            env = None
            try:
                env = gym.make(
                    "robocasa/" + task, split="pretrain", seed=seed, camera_depths=True
                )
                obs, _ = env.reset(seed=seed)
                instruction = obs["annotation.human.task_description"]
                if by_instruction:
                    digest = hashlib.sha256(instruction.encode()).hexdigest()
                    source = (args.policy / (digest + ".py")).read_text()
                row["policy_sha256"] = hashlib.sha256(source.encode()).hexdigest()
                host = KitchenHost(env, obs, grounder, 520)
                server = host.server()
                tools = server.list_tools_dicts()
                gate = check_mcp_policy_ast(
                    source, allowed_tools=[spec["name"] for spec in tools]
                )
                if not gate["compliant"]:
                    raise ValueError(gate)
                proxy = GovernedMCPProxy(
                    MCPClient(transport="local", local_server=server),
                    tools,
                    journal_path=args.out / "intents.sqlite3",
                    run_tag=uuid.uuid4().hex,
                    max_calls=160,
                )
                result, error = execute_sandboxed_python(
                    source,
                    proxy,
                    entry_fn="run_policy",
                    params={"instruction": instruction, "recovery": True},
                )
                row.update(
                    instruction=instruction,
                    result=result,
                    error=error,
                    steps=host.steps,
                    success=host.success,
                    calls=proxy.call_count,
                    trace=proxy.trace,
                    detections=host.detections,
                )
            except Exception as exc:  # noqa: BLE001 -- retain launch and evaluation failures
                row["infrastructure_error"] = repr(exc)
            finally:
                if env is not None:
                    env.close()
            (args.out / f"{task}-{seed}.json").write_text(
                json.dumps(row, indent=2, default=str) + "\n"
            )
            print(
                task,
                seed,
                row.get("result"),
                row.get("infrastructure_error"),
                flush=True,
            )


if __name__ == "__main__":
    main()
