"""Relay simulator-only proposal packets from a dedicated Colab mailbox to TRAX."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import subprocess
import time

from trax.visual_planning import review_packet


def serve(cli, session, mailbox, out, *, include_action_contract=False, compare_views=False, timeout=5400):
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    last_sent = None

    def transfer(direction, source, target):
        try:
            return subprocess.run([*cli, direction, "-s", session, str(source), str(target)],
                                  capture_output=True, text=True, timeout=45).returncode == 0
        except subprocess.TimeoutExpired:
            return False

    while time.monotonic() - started < timeout:
        tmp = out / "incoming.zip"
        if transfer("download", mailbox + "/finished.json", out / "finished.json"):
            return
        pointer = out / "current"
        if not transfer("download", mailbox + "/current", pointer):
            time.sleep(3)
            continue
        key = pointer.read_text().strip()
        if not re.fullmatch("[a-f0-9]{64}", key):
            raise ValueError("Invalid packet digest")
        if key == last_sent:
            time.sleep(2)
            continue
        packet, reply = out / (key + ".zip"), out / (key + ".json")
        if not packet.exists():
            if not transfer("download", mailbox + "/request.zip", tmp) or hashlib.sha256(tmp.read_bytes()).hexdigest() != key:
                continue
            tmp.replace(packet)
        if not reply.exists():
            decision = review_packet(packet, include_action_contract=include_action_contract, compare_views=compare_views)
            if decision["packet_sha256"] != key:
                raise ValueError("Packet changed during review")
            temp_reply = reply.with_suffix(".tmp")
            temp_reply.write_text(json.dumps(decision, indent=2) + "\n")
            temp_reply.replace(reply)
        persisted = json.loads(reply.read_bytes())
        if persisted.get("compare_views", False) != compare_views:
            raise ValueError("Persisted reply belongs to another view condition")
        if persisted.get("include_action_contract", False) != include_action_contract:
            raise ValueError("Persisted reply belongs to another planner condition")
        if transfer("upload", reply, mailbox + "/" + reply.name):
            last_sent = key
            print("TRAX_REVIEW_DELIVERED", key, flush=True)
    raise TimeoutError("Pilot mailbox did not finish")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--colab", default="colab")
    parser.add_argument("--session", required=True)
    parser.add_argument("--mailbox", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--include-action-contract", action="store_true")
    parser.add_argument("--compare-views", action="store_true")
    args = parser.parse_args()
    serve([args.colab, "--auth", "adc"], args.session, args.mailbox, args.output,
          include_action_contract=args.include_action_contract, compare_views=args.compare_views)
