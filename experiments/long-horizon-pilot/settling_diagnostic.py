"""Test whether an already-issued release is still evolving when the frozen controller returns."""

import argparse
import hashlib
import json
import uuid
from pathlib import Path

import numpy as np

from benchmarks.libero_joint_grounding import POLICY, IdentityGroundedHost
from sira.mcp_protocol import MCPClient
from sira.sandbox import GovernedMCPProxy, execute_sandboxed_python


def action_transcript(trace):
    return [
        (row["action"], row["arguments"], row["state"], row["result_preview"])
        for row in trace
    ]


def main():
    from services.libero_pro.process import LiberoProProcess

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for f in sorted(args.cases.glob("*.json")):
        control = json.loads(f.read_text())
        uid = uuid.uuid4().hex
        sim = LiberoProProcess(output_root=args.out / "native")
        try:
            sim.start(
                task=control["task"],
                collection=control["collection"],
                layout_id=control["layout"],
                run_id=uid,
                sim_gpu="0",
                include_depth=True,
            )
            host = IdentityGroundedHost(sim, None, 256)
            observed = next(d for d in control["detections"] if "packet" in d)

            def replay(image, observed=observed):
                if (
                    hashlib.sha256(image.tobytes()).hexdigest()
                    != observed["image_sha256"]
                ):
                    raise ValueError("Reset perception differs from the original case")
                return observed["packet"]

            host.identify = replay
            server = host.server()
            proxy = GovernedMCPProxy(
                MCPClient(transport="local", local_server=server),
                server.list_tools_dicts(),
                run_tag=uid,
                journal_path=args.out / "intents.sqlite3",
            )
            result, error = execute_sandboxed_python(
                POLICY, proxy, entry_fn="run_policy", params={}
            )
            prefix = sim.step_id
            matched = (
                not error
                and result == control["result"]
                and prefix == control["outcome"]["native_control_steps"]
                and action_transcript(proxy.trace)
                == action_transcript(control["trace"])
            )
            samples = []
            if (
                matched
                and not host.ended
                and result.get("reason") == "releases_commanded"
            ):
                gripper_calls = [r for r in proxy.trace if r["action"] == "grip"]
                first_open = json.loads(gripper_calls[0]["result_preview"])["width"]
                if (
                    gripper_calls[-1]["arguments"] == {"value": -1}
                    and host.state()["width"] >= 0.9 * first_open
                ):
                    for _ in range(8):
                        before = host.obs["agentview_depth_m"]
                        host.step([0.0, 0.0, 0.0], -1, 5)
                        after = host.obs["agentview_depth_m"]
                        samples.append(
                            {
                                "tick": sim.step_id,
                                "depth_pixels_changed_2mm": int(
                                    np.count_nonzero(np.abs(after - before) > 0.002)
                                ),
                            }
                        )
                        if host.ended:
                            break
            sim.finish("end_of_timing_diagnostic")
            outcome = json.loads(
                (sim.output_dir / "sim/evaluation_outcome.json").read_text()
            )
            row = {
                "task": control["task"],
                "layout": control["layout"],
                "prefix_reproduced": matched,
                "prefix_ticks": prefix,
                "prefix_score": control["outcome"]["native_score"],
                "samples": samples,
                "observed_outcome": outcome,
            }
            (args.out / f.name).write_text(json.dumps(row, indent=2) + "\n")
            print(
                row["task"],
                row["layout"],
                matched,
                row["prefix_score"],
                outcome["native_score"],
                len(samples),
                flush=True,
            )
        finally:
            sim.stop()


if __name__ == "__main__":
    main()
