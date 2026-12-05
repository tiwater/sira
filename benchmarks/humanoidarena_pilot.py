"""Measure scene-retrieved training commands through the native G1/SONIC simulator."""

import argparse
import hashlib
import json
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from benchmarks.robodojo_trax.demo_bank import descriptor, rank
from sira.mcp_protocol import MCPClient, MCPServer, MCPToolSpec
from sira.sandbox import (
    GovernedMCPProxy,
    check_mcp_policy_ast,
    execute_sandboxed_python,
)

POLICY = """def run_policy(mcp, params):
    choice = mcp.reference()
    for _ in range(choice["chunks"]):
        measured = mcp.advance()
        if measured["terminal"]:
            return {"reason": "native_terminal"}
        if measured["tracking_rms_rad"] > 0.65:
            return {"reason": "tracking_diverged"}
    return {"reason": "reference_exhausted"}
"""


def load_bank(root):
    from services.humanoid import robot

    images, commands, records = [], [], []
    for directory in sorted(root.iterdir()):
        meta = json.loads((directory / "metadata.json").read_text())
        if (
            not np.isclose(meta["meta_control_dt"], robot.CONTROL_DT)
            or meta["vla_action_semantics"] != "consumed_aligned"
            or tuple(meta["joint_names_canonical29"]) != robot.JOINT_NAMES
        ):
            raise ValueError("Incompatible expert command representation")
        with np.load(directory / "episode.npz", allow_pickle=False) as data:
            frames = np.array(data["vla_action"], dtype=np.float32)
        for start in range(0, len(frames), robot.MAX_ACTION_ROWS):
            robot.validate_actions(
                frames[start : start + robot.MAX_ACTION_ROWS].tolist()
            )
        source = json.loads((directory / "source.json").read_text())
        records.append(
            {
                "trajectory": source["trajectory_id"],
                "dataset_revision": source["revision"],
                "frames": len(frames),
                "commands_sha256": hashlib.sha256(frames.tobytes()).hexdigest(),
            }
        )
        commands.append(frames)
        with Image.open(directory / "frames" / "00000000.jpg") as image:
            images.append(descriptor(image))
    return np.stack(images), commands, records


def run(sim, bank, mode, journal, episode):
    images, commands, _ = bank
    observation = sim.request("observe")
    distances = rank(images, descriptor(Image.fromarray(observation["cam_front"])))
    index = int(np.argmin(distances)) if mode == "nearest" else 0
    frames = commands[index]
    cursor = 0

    def advance(_):
        nonlocal cursor
        actions = frames[cursor : cursor + 25]
        if not len(actions):
            raise ValueError("Reference exhausted")
        result = sim.request("chunk_step", actions=actions)
        cursor += len(result["steps"])
        last = result["frames"][-1]["proprio"]["joint_positions_rad"]
        error = float(
            np.sqrt(np.mean(np.square(np.asarray(last) - frames[cursor - 1, 9:38])))
        )
        return {
            "terminal": bool(result["terminated"] or result["truncated"]),
            "tracking_rms_rad": error,
        }

    server = MCPServer("humanoidarena-simulator")
    schema = {"type": "object", "properties": {}, "additionalProperties": False}
    server.register_tool(
        MCPToolSpec(
            "reference",
            "Selected training trajectory duration",
            schema,
            read_only=True,
            idempotent=True,
        ),
        lambda _: {"chunks": (len(frames) + 24) // 25},
    )
    server.register_tool(
        MCPToolSpec(
            "advance",
            "Execute the next bounded reference interval and measure tracking",
            schema,
            read_only=False,
            idempotent=False,
        ),
        advance,
    )
    specs = server.list_tools_dicts()
    gate = check_mcp_policy_ast(POLICY, allowed_tools=["reference", "advance"])
    if not gate["compliant"]:
        raise ValueError(gate)
    proxy = GovernedMCPProxy(
        MCPClient(transport="local", local_server=server),
        specs,
        journal_path=journal,
        run_tag=episode,
        max_calls=200,
    )
    result, error = execute_sandboxed_python(
        POLICY, proxy, entry_fn="run_policy", params={}
    )
    sim.finish("policy_returned")
    outcome = json.loads(
        (sim.output_dir / "sim" / "evaluation_outcome.json").read_text()
    )
    return {
        "selected": index,
        "distances": distances.tolist(),
        "result": result,
        "error": error,
        "trace": proxy.trace,
        "outcome": outcome,
    }


def main():
    from services.humanoid.process import HumanoidProcess
    from services.humanoid.tasks import layout_seed

    p = argparse.ArgumentParser()
    p.add_argument("--demos", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", default="0")
    p.add_argument("--inspect-bank", action="store_true")
    args = p.parse_args()
    bank = load_bank(args.demos)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "bank.json").write_text(
        json.dumps(
            {"evidence_source": "recorded_data", "references": bank[2]}, indent=2
        )
        + "\n"
    )
    if args.inspect_bank:
        return
    for collection in (0, 1):
        for layout in (0, 1):
            for mode in ("nearest", "first"):
                receipt = args.out / f"{collection}-{layout}-{mode}.json"
                if receipt.exists():
                    raise FileExistsError(receipt)
                episode = uuid.uuid4().hex
                sim = HumanoidProcess(output_root=args.out / "native")
                row = {
                    "task": "doubledesk",
                    "collection": collection,
                    "layout": layout,
                    "mode": mode,
                    "evidence_source": "simulator",
                    "policy_sha256": hashlib.sha256(POLICY.encode()).hexdigest(),
                }
                try:
                    sim.start(
                        task="doubledesk",
                        collection=collection,
                        seed=layout_seed("doubledesk", collection, layout),
                        run_id=episode,
                        sim_gpu=args.gpu,
                        include_depth=False,
                    )
                    row.update(
                        run(sim, bank, mode, args.out / "intents.sqlite3", episode)
                    )
                except Exception as exc:  # noqa: BLE001 -- retain launch and evaluation failures
                    row["infrastructure_error"] = repr(exc)
                finally:
                    sim.stop()
                receipt.write_text(json.dumps(row, indent=2, default=str) + "\n")
                print(
                    collection,
                    layout,
                    mode,
                    row.get("result"),
                    row.get("infrastructure_error"),
                    flush=True,
                )
                if "infrastructure_error" in row:
                    return


if __name__ == "__main__":
    main()
