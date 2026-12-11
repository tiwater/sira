"""Two public BEHAVIOR instructions through an observation-only R1Pro adapter."""

import argparse
import hashlib
import json
import uuid
from pathlib import Path

import numpy as np

from benchmarks.libero_rgbd_pilot import Grounder
from sira.mcp_protocol import McpClient, McpServer, McpToolSpec
from sira.sandbox import (
    GovernedMcpProxy,
    check_mcp_policy_ast,
    execute_sandboxed_python,
)


class BehaviorHost:
    camera = "cam_head"

    def __init__(self, sim, grounder):
        self.sim = sim
        self.grounder = grounder
        self.obs = sim.request("observe")
        self.ended = False
        self.detections = []

    def locate(self, label, nearest):
        from services.behavior.tools import pixel_to_base

        proposals = sorted(
            self.grounder.detect(self.obs[self.camera], label, 384), reverse=True
        )
        points = []
        for confidence, (left, top, right, bottom) in proposals:
            point = pixel_to_base(
                self.obs[self.camera + "_depth_m"],
                self.obs["camera_intrinsics"][self.camera],
                self.obs["camera_poses"][self.camera],
                (left + right) / 2,
                (top + bottom) / 2,
            )
            if point["valid"]:
                points.append((confidence, point["position_m"]))
        self.detections.append(
            {
                "step": self.sim.step_id,
                "label": label,
                "boxes": len(proposals),
                "valid": len(points),
            }
        )
        if not points or (
            not nearest and len(points) > 1 and points[0][0] - points[1][0] < 0.05
        ):
            return {"ok": False}
        return {
            "ok": True,
            "xyz": min(points, key=lambda p: np.linalg.norm(p[1]))[1]
            if nearest
            else points[0][1],
        }

    def state(self):
        return {
            "xyz": self.obs["proprio_fields"]["eef_right_pos"],
            "opening": self.obs["gripper_openings"]["right"],
        }

    def dispatch(self, op, **args):
        if self.ended:
            raise RuntimeError("Native episode ended")
        result = self.sim.request(op, **args)
        self.obs = self.sim.request("observe")
        self.ended = bool(result.get("terminated") or result.get("truncated"))
        return result

    def forward(self, metres, *, up_to=False):
        if not 0 < metres <= 0.4:
            return {"ok": False, "dispatched": False, "reason": "distance_out_of_range"}
        depth = np.asarray(self.obs[self.camera + "_depth_m"])
        h, w = depth.shape[:2]
        roi = depth[h // 2 : 3 * h // 4, w // 3 : 2 * w // 3]
        valid = roi[np.isfinite(roi) & (roi > 0)]
        if not valid.size or valid.size < 0.9 * roi.size:
            return {"ok": False, "dispatched": False, "reason": "insufficient_depth"}
        clearance = float(np.percentile(valid, 5))
        distance = min(metres, clearance - 0.45) if up_to else metres
        # The native odometry controller's goal tolerance is 3 cm.
        if (not up_to and clearance < metres + 0.45) or (up_to and distance <= 0.03):
            return {
                "ok": False,
                "dispatched": False,
                "reason": "insufficient_clearance",
                "clearance_m": clearance,
            }
        result = self.dispatch("base_move", dx=distance, dy=0, dyaw=0)
        return {
            "ok": bool(result.get("reached")),
            "dispatched": True,
            "commanded_m": distance,
            "stalled": result.get("stalled"),
            "final_position_error_m": result.get("final_position_error_m"),
        }

    def forward_up_to(self, metres):
        return self.forward(metres, up_to=True)

    def turn(self, yaw):
        if not abs(yaw) <= 0.8:
            return {"ok": False}
        result = self.dispatch("base_move", dx=0, dy=0, dyaw=yaw)
        return {"ok": bool(result.get("reached"))}

    def move(self, xyz):
        target = np.asarray(xyz, dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            return {"ok": False}
        orientation = self.obs["proprio_fields"]["eef_right_quat"]
        self.dispatch(
            "plan_arm",
            arm="right",
            position=target.tolist(),
            quaternion_xyzw=orientation,
            use_trunk=True,
            preview_only=False,
        )
        return {"ok": bool(np.linalg.norm(target - self.state()["xyz"]) < 0.035)}

    def grip(self, close):
        from services.behavior import robot

        row = robot.bounded_hold_action(
            self.obs["proprio_fields"],
            [self.obs["gripper_commands"]["left"], -1 if close else 1],
            self.sim.metadata["action_lower"],
            self.sim.metadata["action_upper"],
        )
        self.dispatch("chunk_step", actions=np.tile(row, (15, 1)))
        return self.state()

    def server(self):
        server = McpServer("behavior-r1pro-simulator")
        for name, props in [
            ("locate", {"label": "string", "nearest": "boolean"}),
            ("state", {}),
            ("move", {"xyz": "array"}),
            ("turn", {"yaw": "number"}),
            ("forward", {"metres": "number"}),
            ("forward_up_to", {"metres": "number"}),
            ("grip", {"close": "boolean"}),
        ]:
            readonly = name in ("locate", "state")
            schema = {
                "type": "object",
                "properties": {k: {"type": v} for k, v in props.items()},
                "required": list(props),
            }
            method = getattr(self, name)
            server.register_tool(
                McpToolSpec(
                    name, name, schema, read_only=readonly, idempotent=readonly
                ),
                lambda args, method=method: method(**args),
            )
        return server


def main():
    from services.behavior.process import BehaviorProcess
    from services.behavior.tasks import layout_instance

    parser = argparse.ArgumentParser()
    parser.add_argument("--detector", required=True)
    parser.add_argument("--policies", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--public-only", action="store_true")
    parser.add_argument("--bounded-approach", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    grounder = Grounder(args.detector)
    for collection in (1,) if args.public_only else (0, 1):
        for task in ("boxing_books_up_for_storage", "clean_up_your_desk"):
            instance = layout_instance(task, collection, 0)
            source = (args.policies / (task + ".py")).read_text()
            if args.bounded_approach:
                source = source.replace("mcp.forward", "mcp.forward_up_to")
            row = {
                "task": task,
                "collection": collection,
                "instance": instance,
                "evidence_source": "simulator",
                "policy_sha256": hashlib.sha256(source.encode()).hexdigest(),
            }
            sim = BehaviorProcess(output_root=args.out / "native")
            episode = uuid.uuid4().hex
            try:
                sim.start(
                    task=task,
                    collection=collection,
                    instance_id=instance,
                    run_id=episode,
                    sim_gpu="0",
                    startup_timeout=900,
                )
                host = BehaviorHost(sim, grounder)
                colors = np.asarray(host.obs[host.camera])
                depth = np.asarray(host.obs[host.camera + "_depth_m"])
                row["reset_camera"] = {
                    "rgb_shape": list(colors.shape),
                    "rgb_std": float(colors.std()),
                    "valid_depth_fraction": float(
                        np.mean(np.isfinite(depth) & (depth > 0))
                    ),
                }
                if (
                    colors.max() == colors.min()
                    or row["reset_camera"]["valid_depth_fraction"] == 0
                ):
                    raise RuntimeError(
                        "Uniform head-camera image or empty depth on reset"
                    )
                server = host.server()
                specs = server.list_tools_dicts()
                if not check_mcp_policy_ast(
                    source, allowed_tools=[s["name"] for s in specs]
                )["compliant"]:
                    raise ValueError("Sandbox rejected generated policy")
                proxy = GovernedMcpProxy(
                    McpClient(transport="local", local_server=server),
                    specs,
                    journal_path=args.out / "intents.sqlite3",
                    run_tag=episode,
                    max_calls=90,
                )
                result, error = execute_sandboxed_python(
                    source,
                    proxy,
                    entry_fn="run_policy",
                    params={"instruction": host.obs["instruction"]},
                )
                sim.finish("policy_returned")
                outcome = json.loads(
                    (sim.output_dir / "sim" / "evaluation_outcome.json").read_text()
                )
                row.update(
                    result=result,
                    error=error,
                    outcome=outcome,
                    detections=host.detections,
                    trace=proxy.trace,
                )
            except Exception as exc:  # noqa: BLE001 -- retain launch and evaluation failures
                row["infrastructure_error"] = repr(exc)
            finally:
                sim.stop()
            (args.out / f"{task}-{instance}.json").write_text(
                json.dumps(row, indent=2, default=str) + "\n"
            )
            print(
                task,
                instance,
                row.get("result"),
                row.get("infrastructure_error"),
                flush=True,
            )
            if "infrastructure_error" in row:
                return


if __name__ == "__main__":
    main()
