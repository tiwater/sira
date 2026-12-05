"""Apply the frozen LIBERO transport controller to native RoboCasa RGB-D observations."""

import argparse
import hashlib
import json
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from benchmarks.libero_joint_grounding import POLICY
from benchmarks.robocasa_rgbd_pilot import KitchenHost
from sira.mcp_protocol import MCPClient, MCPToolSpec
from sira.sandbox import (
    GovernedMCPProxy,
    check_mcp_policy_ast,
    execute_sandboxed_python,
)


class KitchenTransport(KitchenHost):
    def targets(self, completed):
        rgb = self.obs["video." + self.camera]
        if (
            completed
            or self.visual["image_sha256"] != hashlib.sha256(rgb.tobytes()).hexdigest()
        ):
            return {"ok": False}
        packet = self.visual["packet"]
        if not packet or len(packet.get("sources", [])) != 1:
            return {"ok": False}

        def position(pixel):
            a = np.asarray(pixel, dtype=float)
            if (
                a.shape != (2,)
                or not np.isfinite(a).all()
                or np.min(a) < 0
                or np.max(a) > 1000
            ):
                return None
            h, w = rgb.shape[:2]
            u, v = np.rint(a * [w - 1, h - 1] / 1000).astype(int)
            return self.position_from_pixel(u, v).get("xyz")

        row = packet["sources"][0]
        xyz = position(row["point"])
        goal = position(packet["destination"])
        return {
            "ok": xyz is not None and goal is not None,
            "sources": [{"label": row["label"], "xyz": xyz}],
            "destination": goal,
        }

    def server(self):
        server = super().server()
        schema = {
            "type": "object",
            "properties": {"completed": {"type": "array"}},
            "required": ["completed"],
        }
        server.register_tool(
            MCPToolSpec(
                "targets",
                "Ground the visible targets",
                schema,
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.targets(args["completed"]),
        )
        return server


def main():
    import gymnasium as gym
    import robocasa  # noqa: F401 -- Gym registrations

    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    capture = p.add_mutually_exclusive_group()
    capture.add_argument("--capture", action="store_true")
    capture.add_argument("--await-perception", action="store_true")
    p.add_argument(
        "--tasks",
        nargs="+",
        default=["PickPlaceCounterToStove", "PickPlaceCounterToSink"],
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[10, 11])
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for task in args.tasks:
        for seed in args.seeds:
            stem = f"{task}-{seed}"
            env = gym.make(
                "robocasa/" + task, split="pretrain", seed=seed, camera_depths=True
            )
            try:
                obs, _ = env.reset(seed=seed)
                rgb = obs["video." + KitchenHost.camera]
                instruction = obs["annotation.human.task_description"]
                digest = hashlib.sha256(rgb.tobytes()).hexdigest()
                visual_path = args.out / (stem + ".visual.json")
                if args.await_perception and visual_path.exists():
                    raise FileExistsError(
                        "Use a fresh output directory for live perception"
                    )
                if args.capture or args.await_perception:
                    Image.fromarray(rgb).save(args.out / (stem + ".png"))
                    (args.out / (stem + ".input.json")).write_text(
                        json.dumps({"instruction": instruction, "image_sha256": digest})
                    )
                    if args.capture:
                        continue
                    deadline = time.monotonic() + 600
                    while not visual_path.exists():
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                "Perception owner did not return a reset observation"
                            )
                        time.sleep(1)
                visual = json.loads(visual_path.read_text())
                row = {
                    "task": task,
                    "seed": seed,
                    "split": "pretrain",
                    "evidence_source": "simulator",
                    "instruction": instruction,
                    "policy_sha256": hashlib.sha256(POLICY.encode()).hexdigest(),
                    "visual": visual,
                }
                if (
                    visual["image_sha256"] != digest
                    or visual["instruction"] != instruction
                ):
                    row["infrastructure_error"] = (
                        "reset image or instruction differed from the perception observation"
                    )
                else:
                    host = KitchenTransport(env, obs, None, 520)
                    host.visual = visual
                    server = host.server()
                    specs = server.list_tools_dicts()
                    if not check_mcp_policy_ast(
                        POLICY, allowed_tools=[s["name"] for s in specs]
                    )["compliant"]:
                        raise ValueError("Policy rejected")
                    proxy = GovernedMCPProxy(
                        MCPClient(transport="local", local_server=server),
                        specs,
                        journal_path=args.out / "intents.sqlite3",
                        run_tag=uuid.uuid4().hex,
                    )
                    result, error = execute_sandboxed_python(
                        POLICY, proxy, entry_fn="run_policy", params={}
                    )
                    row.update(
                        result=result,
                        error=error,
                        success=host.success,
                        steps=host.steps,
                        trace=proxy.trace,
                        waypoints=host.waypoints,
                    )
                (args.out / (stem + ".result.json")).write_text(
                    json.dumps(row, indent=2, default=str) + "\n"
                )
                print(task, seed, row.get("result"), row.get("success"), flush=True)
            finally:
                env.close()


if __name__ == "__main__":
    main()
