"""Use a fresh CLI context for each camera observation in the frozen ARX pilot."""
import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

from PIL import Image

import carbon_acp

MODEL = {"astra": "gpt-6-astra", "astra62": "gpt-6.2-astra", "carbon": "gemini-4-carbon-high"}
LIMIT = int(os.environ.get("ARX_CLI_TIMEOUT_SECONDS", "210"))



def base_prompt():
    source = Path(__file__).resolve().parent.parent / "local-arx-pilot" / "local_model.py"
    for node in ast.parse(source.read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "PROMPT":
            return ast.literal_eval(node.value)
    raise RuntimeError("missing frozen pilot prompt")


def camera_sheet(step, dest):
    views = [Image.open(step / f"{key}.jpg").convert("RGB") for key in ("head", "hand_left", "hand_right")]
    size = views[0].size
    if not all(im.size == size for im in views):
        raise ValueError("expected matched camera sizes")
    width, height = size
    sheet = Image.new("RGB", (2 * width, 2 * height))
    for im, pos in zip(views, ((0, 0), (width, 0), (0, height))):
        sheet.paste(im, pos)
    sheet.save(dest)


def run_cli(arm, text, cwd, step):
    image = cwd / "views.png"
    if arm in ("astra", "astra62"):
        cmd = ["codex", "exec", "--ignore-user-config", "--ignore-rules", "--ephemeral",
               "--skip-git-repo-check", "--sandbox", "read-only", "--json",
               "-m", MODEL[arm], "-c", 'model_reasoning_effort="high"',
               "-o", str(step / "answer.txt"), "-i", str(image), "-"]
        proc = subprocess.run(cmd, cwd=cwd, input=text, text=True, capture_output=True, timeout=LIMIT)
    else:
        return carbon_acp.infer(image, text, MODEL[arm],
                                int(os.environ.get("ARX_CARBON_IDLE_SECONDS", "300")),
                                step / "progress.json")
    if proc.returncode:
        raise RuntimeError(f"{arm} CLI exit {proc.returncode}: {proc.stderr[-480:]}")
    events = [json.loads(s) for s in proc.stdout.splitlines() if s.startswith("{")]
    if arm in ("astra", "astra62"):
        items = [e.get("item", {}) for e in events]
        if any(i.get("type") in ("command_execution", "mcp_tool_call", "web_search", "file_change") for i in items):
            raise RuntimeError("unexpected tool use outside of the observation")
        usage = next((e.get("usage", {}) for e in reversed(events) if e.get("type") == "turn.completed"), {})
        return (step / "answer.txt").read_text(), usage


def observation_prompt(obs, history):
    return (base_prompt() + "\nCamera grid: top-left head, top-right left wrist, bottom-left right wrist. "
            "The fourth tile is empty. Use only these images, the supplied observations and your own previous "
            "decisions. Return the JSON action directly.\nCurrent state: " + json.dumps(obs)
            + "\nPast decisions and readbacks: " + json.dumps(history))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", nargs="?", choices=MODEL, default="astra62")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    history = []
    for turn in range(12):
        step = args.out.resolve() / f"turn-{turn:02}"
        while not (step / "ready").is_file():
            if (args.out / "stop-model").exists():
                return
            time.sleep(0.1)
        obs = json.loads((step / "observation.json").read_text())
        text = observation_prompt(obs, history)
        start = time.monotonic()
        try:
            with tempfile.TemporaryDirectory(prefix="arx-camera-") as tmp:
                cwd = Path(tmp)
                camera_sheet(step, cwd / "views.png")
                image_hash = hashlib.sha256((cwd / "views.png").read_bytes()).hexdigest()
                answer, usage = run_cli(args.arm, text, cwd, step)
            (step / "answer.txt").write_text(answer)
            proposal = json.loads(answer.strip().removeprefix("```json").removesuffix("```").strip())
            delta = proposal["delta_rad"]
            if (len(delta) != 6 or not all(type(v) in (float, int) and math.isfinite(v) for v in delta)
                    or type(proposal["opening"]) not in (float, int) or not 0 <= proposal["opening"] <= 1):
                raise ValueError("invalid action proposal")
            history.append({"joint_readback": obs["right_arm"], "grip_readback": obs["opening"], "proposal": proposal})
            (step / "call.json").write_text(json.dumps({"model": MODEL[args.arm], "effort":"high",
                "seconds":time.monotonic()-start, "usage":usage, "camera_sheet_sha256":image_hash}))
        except Exception as exc:
            proposal = {"error": f"{type(exc).__name__}: {exc}"}
        partial = step / "proposal.tmp"
        partial.write_text(json.dumps(proposal))
        os.replace(partial, step / "proposal.json")
        if "error" in proposal:
            raise RuntimeError(proposal["error"])


if __name__ == "__main__":
    main()
