"""Simulator-only SIRA pilot on the author's LIBERO-Pro process, see pilot README."""

import argparse
import hashlib
import json
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from sira.mcp_protocol import McpClient, McpServer, McpToolSpec
from sira.sandbox import (
    GovernedMcpProxy,
    check_mcp_policy_ast,
    execute_sandboxed_python,
)


class Grounder:
    def __init__(self, directory):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(directory, local_files_only=True)
        self.model = (
            AutoModelForZeroShotObjectDetection.from_pretrained(
                directory, local_files_only=True
            )
            .to(self.device)
            .eval()
        )

    def detect(self, rgb, label, resolution):
        import torch

        image = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
        inputs = self.processor(
            images=image,
            text=label.strip(" .") + ".",
            return_tensors="pt",
            size={"shortest_edge": resolution, "longest_edge": resolution},
        ).to(self.device)
        with torch.inference_mode():
            output = self.model(**inputs)
        proposals = self.processor.post_process_grounded_object_detection(
            output,
            inputs.input_ids,
            target_sizes=[image.size[::-1]],
            threshold=0.25,
            text_threshold=0.25,
        )[0]
        return [
            (float(score), box.tolist())
            for score, box in zip(proposals["scores"], proposals["boxes"])
        ]


class LiberoHost:
    def __init__(self, sim, grounder, resolution):
        self.sim = sim
        self.grounder = grounder
        self.resolution = resolution
        self.obs = sim.request("observe")
        self.ended = False
        self.detections = []
        self.servo_stride = 5
        self.waypoints = []

    def locate(self, label):
        from services.libero_pro.tools import pixel_to_world

        camera = "agentview"
        proposals = sorted(
            self.grounder.detect(self.obs[camera], label, self.resolution), reverse=True
        )
        self.detections.append(
            {"label": label, "proposals": proposals, "step": self.sim.step_id}
        )
        if not proposals or (
            len(proposals) > 1 and proposals[0][0] - proposals[1][0] < 0.05
        ):
            return {"ok": False, "reason": "missing_or_ambiguous_detection"}
        x1, y1, x2, y2 = proposals[0][1]
        u, v = (x1 + x2) / 2, (y1 + y2) / 2
        point = pixel_to_world(
            self.obs[camera + "_depth_m"],
            self.obs["camera_intrinsics"][camera],
            self.obs["camera_poses"][camera],
            u,
            v,
        )
        if not point["valid"]:
            return {"ok": False, "reason": "missing_depth"}
        return {"ok": True, "xyz": point["position_m"]}

    def state(self):
        state = self.obs["state"]
        return {
            "xyz": list(map(float, state[:3])),
            "width": float(abs(state[6] - state[7])),
        }

    def step(self, delta, grip, count):
        if self.ended:
            return
        if grip not in (-1, 1) or not np.isfinite(delta).all():
            raise ValueError("invalid OSC action")
        action = [*np.clip(delta, -1, 1), 0.0, 0.0, 0.0, float(grip)]
        result = self.sim.request("chunk_step", actions=np.tile(action, (count, 1)))
        self.obs = result["frames"][-1]
        self.ended = result["terminated"] or result["truncated"]

    def move(self, xyz, grip):
        target = np.asarray(xyz, dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            return {"ok": False, "reason": "invalid_target"}
        stride = self.servo_stride
        measurements = []
        self.waypoints.append({"target": target.tolist(), "errors_m": measurements})
        for _ in range(90 // stride):
            delta = target - self.state()["xyz"]
            distance = float(np.linalg.norm(delta))
            measurements.append(distance)
            if distance < 0.012:
                return {"ok": True}
            if self.ended:
                break
            self.step(delta / 0.05, grip, stride)
        return {"ok": False, "reason": "arrival_unconfirmed"}

    def grip(self, value):
        self.step([0.0, 0.0, 0.0], value, 12)
        return self.state()

    def server(self):
        server = McpServer("sira-libero-rgbd-simulator")
        for name, properties, readonly in [
            ("locate", {"label": {"type": "string"}}, True),
            ("state", {}, True),
            ("move", {"xyz": {"type": "array"}, "grip": {"type": "number"}}, False),
            ("grip", {"value": {"type": "number"}}, False),
        ]:
            spec = McpToolSpec(
                name,
                name,
                {
                    "type": "object",
                    "properties": properties,
                    "required": list(properties),
                },
                read_only=readonly,
                idempotent=readonly,
            )
            method = getattr(self, name)
            server.register_tool(spec, lambda args, method=method: method(**args))
        return server


def run_case(args, task, layout, source, grounder):
    from services.libero_pro.process import LiberoProProcess

    episode = uuid.uuid4().hex
    sim = LiberoProProcess(output_root=args.out / "native")
    sim.start(
        task=task,
        collection=args.collection,
        layout_id=layout,
        run_id=episode,
        sim_gpu="0",
        include_depth=True,
        episode_timeout_seconds=600,
    )
    try:
        host = LiberoHost(sim, grounder, args.resolution)
        host.servo_stride = getattr(args, "servo_stride", 5)
        server = host.server()
        tools = server.list_tools_dicts()
        check = check_mcp_policy_ast(
            source, allowed_tools=[spec["name"] for spec in tools]
        )
        if not check["compliant"]:
            raise ValueError(check)
        proxy = GovernedMcpProxy(
            McpClient(transport="local", local_server=server),
            tools,
            journal_path=args.out / "intents.sqlite3",
            run_tag=episode,
            max_calls=160,
        )
        result, error = execute_sandboxed_python(
            source,
            proxy,
            entry_fn="run_policy",
            params={"instruction": host.obs["instruction"], "recovery": args.recovery},
        )
        sim.finish("policy_returned")
        outcome = json.loads(
            (sim.output_dir / "sim" / "evaluation_outcome.json").read_text()
        )
        return {
            "episode": episode,
            "result": result,
            "error": error,
            "outcome": outcome,
            "detections": host.detections,
            "waypoints": host.waypoints,
            "servo_stride": host.servo_stride,
            "calls": proxy.call_count,
            "trace": proxy.trace,
        }
    finally:
        sim.stop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--detector", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--layouts", nargs="+", type=int, required=True)
    parser.add_argument("--collection", required=True, type=int, choices=[0, 2])
    parser.add_argument("--resolution", default=256, type=int)
    parser.add_argument("--recovery", action="store_true")
    parser.add_argument("--servo-stride", type=int, default=5, choices=(1, 5))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    source = args.policy.read_text()
    grounder = Grounder(args.detector)
    for task in args.tasks:
        for layout in args.layouts:
            row = {
                "task": task,
                "layout": layout,
                "collection": args.collection,
                "evidence_source": "simulator",
                "policy_sha256": hashlib.sha256(source.encode()).hexdigest(),
                "recovery": args.recovery,
                "resolution": args.resolution,
            }
            try:
                row.update(run_case(args, task, layout, source, grounder))
            except Exception as exc:  # noqa: BLE001 -- retain launch and evaluation failures
                row["infrastructure_error"] = repr(exc)
            path = args.out / f"{task}-{layout}.json"
            path.write_text(json.dumps(row, indent=2, default=str) + "\n")
            print(
                task,
                layout,
                row.get("result"),
                row.get("infrastructure_error"),
                flush=True,
            )


if __name__ == "__main__":
    main()
