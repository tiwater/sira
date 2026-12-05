"""One local CoRobot simulator episode. Run inside the Genie Sim environment."""
import argparse
import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
import time

import msgpack
from websockets.asyncio.server import serve

from sira.sandbox import check_mcp_policy_ast, execute_sandboxed_python


def vector(value, length):
    if not isinstance(value, list) or len(value) != length or not all(
        type(x) in (int, float) and math.isfinite(x) for x in value
    ):
        raise ValueError("invalid observed joint or gripper vector")
    return value


def action(q, g, target, opening, done):
    # Ramp over 18 native waypoints. The simulator owns all actuation.
    right = [[a + (b - a) * step / 18 for a, b in zip(q[6:], target)] for step in range(1, 19)]
    return {"result": {
        "left_arm": {"kind": "JOINT_ABS", "values": [q[:6]] * 18},
        "right_arm": {"kind": "JOINT_ABS", "values": right},
        "left_effector": [[g[0]]] * 18, "right_effector": [[-3.5 * opening]] * 18,
        "episode_done": done,
    }}


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["probe", "blind"])
    p.add_argument("out", type=Path)
    args = p.parse_args()
    out = args.out
    trace = out / "commands.jsonl"
    source = Path(__file__).with_name("policy.py").read_text()
    assert check_mcp_policy_ast(source, allowed_tools=[])["compliant"]
    # Exclusive ownership prevents replaying a partly issued command after restart.
    trace.touch(exist_ok=False)
    owner = None
    exhausted = False
    turn = 0
    origin = None
    first_id = None

    async def handle(ws):
        nonlocal owner, exhausted, turn, origin, first_id
        async for message in ws:
            try:
                req = msgpack.unpackb(message, raw=False)
                obs = req["params"]
                ident = (obs["robot_type"], obs["ee_type"], obs["episode_idx"], obs["prompt"])
                if req["method"] != "infer" or ident[:2] != ("arx_sim", "arx_gripper"):
                    raise ValueError("unexpected transport or embodiment")
                if owner is None:
                    owner, first_id = ws, ident
                if owner is not ws or ident != first_id:
                    raise RuntimeError("episode complete or session identity changed")
                q = vector(obs["states"]["arm_joint_states"], 12)
                g = vector(obs["states"]["gripper_states"], 2)
                if not all(-3.55 <= x <= 0.05 for x in g):
                    raise ValueError("unexpected gripper units")
                if obs.get("episode_done") is True:
                    # The official client requests one terminal notification after scoring.
                    # It validates the wire reply but does not dispatch it.
                    terminal = out / "terminal-observation.json"
                    if not terminal.exists():
                        terminal.write_text(json.dumps({"arm": q, "grip": g, "end_pose": obs["states"].get("end_pose")}))
                        (out / "terminal-head.jpg").write_bytes(obs["images"]["head"]["image_data"])
                    exhausted = True
                    reply = action(q, g, q[6:], max(0, min(1, -g[1] / 3.5)), True)
                    await ws.send(msgpack.packb(reply, use_bin_type=True))
                    continue
                if exhausted:
                    raise RuntimeError("episode already complete")
                if origin is None:
                    origin = (q, g)
                tick = out / f"turn-{turn:02}"
                tick.mkdir()
                for camera in ("head", "hand_left", "hand_right"):
                    cam = obs["images"][camera]
                    if cam["encoding"].upper() != "JPEG":
                        raise ValueError("expected JPEG")
                    (tick / f"{camera}.jpg").write_bytes(cam["image_data"])
                view = {"instruction": obs["prompt"], "right_arm": q[6:],
                        "opening": max(0, min(1, -g[1] / 3.5)),
                        "end_pose": obs["states"].get("end_pose")}
                (tick / "observation.json").write_text(json.dumps(view))
                done = bool(obs.get("episode_done"))
                if done or turn >= (2 if args.mode == "probe" else 12):
                    target, opening, done = q[6:], view["opening"], True
                else:
                    if args.mode == "probe":
                        delta = [0.08, 0, 0, 0, 0, 0] if turn == 0 else [
                            a - b for a, b in zip(origin[0][6:], q[6:])]
                        opening = 0.65 if turn == 0 else max(0, min(1, -origin[1][1] / 3.5))
                    else:
                        (tick / "ready").touch()
                        response = tick / "proposal.json"
                        deadline = time.monotonic() + 55
                        while not response.is_file():
                            if time.monotonic() >= deadline:
                                raise TimeoutError("local vision model response timeout")
                            await asyncio.sleep(0.05)
                        proposal = json.loads(response.read_text())
                        delta, opening = proposal["delta_rad"], proposal["opening"]
                    params = {"right_arm": q[6:], "delta_rad": vector(delta, 6), "opening": opening}
                    result, error = execute_sandboxed_python(source, None, entry_fn="run_policy", params=params)
                    if error:
                        raise RuntimeError(error)
                    target, opening = result["right_arm"], result["opening"]
                reply = action(q, g, target, opening, done)
                record = {"turn": turn, "arm_readback": q, "gripper_readback": g,
                          "right_command": target, "right_gripper_command": -3.5 * opening,
                          "done": done, "policy_sha256": hashlib.sha256(source.encode()).hexdigest()}
                with trace.open("a") as f:
                    f.write(json.dumps(record) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                turn += 1
                exhausted = done
                await ws.send(msgpack.packb(reply, use_bin_type=True))
            except Exception as exc:
                exhausted = True
                print(f"episode stopped: {exc}", flush=True)
                await ws.send(msgpack.packb({"error": str(exc)}, use_bin_type=True))
                return

    async with serve(handle, "127.0.0.1", 0, max_size=32 * 1024 * 1024) as server:
        (out / "port").write_text(str(server.sockets[0].getsockname()[1]))
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
