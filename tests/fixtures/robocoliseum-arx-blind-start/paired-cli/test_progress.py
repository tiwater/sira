"""Exercise streaming and stall handling with a local ACP fixture."""
import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import carbon_acp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "local-arx-pilot"))
from serve_episode import wait_for_proposal


class ProgressTest(unittest.TestCase):
    def test_only_content_extends_cli_wait(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            fake = folder / "agy"
            fake.write_text("""#!/usr/bin/env python3
import json, os, sys, time
def send(**msg):
    print(json.dumps(dict(jsonrpc="2.0", **msg)), flush=True)
for line in sys.stdin:
    req = json.loads(line)
    method = req["method"]
    if method == "initialize":
        result = {"agentCapabilities":{"promptCapabilities":{"image":True}}}
    elif method == "session/new":
        result = {"sessionId":"fixture","models":{"availableModels":[{"modelId":"fixture-high"}]}}
    elif method == "session/prompt":
        for i in range(5):
            time.sleep(0.3)
            for kind, text in [("usage_update",""), ("agent_thought_chunk",os.environ["FIXTURE_TEXT"])]:
                send(method="session/update",params={"update":{"sessionUpdate":kind,"content":{"type":"text","text":text}}})
        send(method="session/update",params={"update":{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"ok"}}})
        result = {"stopReason":"end_turn"}
    else:
        result = {}
    send(id=req["id"],result=result)
""")
            fake.chmod(0o755)
            image = folder / "views.png"
            image.write_bytes(b"transport fixture")
            progress = folder / "progress.json"
            with patch.dict(os.environ, PATH=str(folder) + os.pathsep + os.environ["PATH"], FIXTURE_TEXT="delta"):
                answer, _ = carbon_acp.infer(image, "fixture", "fixture-high", 1, progress)
                self.assertEqual(answer, "ok")
                state = json.loads(progress.read_text())
                self.assertEqual(state["chunks"], 6)
                self.assertGreater(state["elapsed_seconds"], 1)
                self.assertNotIn("delta", progress.read_text())
                progress.unlink()
                with patch.dict(os.environ, FIXTURE_TEXT=" "):
                    with self.assertRaisesRegex(TimeoutError, "0 content chunks"):
                        carbon_acp.infer(image, "fixture", "fixture-high", 1, progress)
                self.assertFalse(progress.exists())

    def test_adapter_observes_advancing_counts_and_exposes_worker_errors(self):
        async def exercise(folder):
            progress = folder / "progress.json"
            result = folder / "proposal.json"
            waiter = asyncio.create_task(wait_for_proposal(folder, 0.4))
            for i in range(1, 4):
                await asyncio.sleep(0.2)
                progress.write_text(json.dumps({"chunks": i}))
            result.write_text('{"opening": 1}')
            self.assertEqual(await waiter, {"opening": 1})
            result.write_text('{"error": "upstream stalled"}')
            with self.assertRaisesRegex(RuntimeError, "upstream stalled"):
                await wait_for_proposal(folder, 0.4)
            result.unlink()
            with self.assertRaisesRegex(TimeoutError, "No new model output"):
                await asyncio.wait_for(wait_for_proposal(folder, 0.2), timeout=2)
        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(exercise(Path(tmp)))


if __name__ == "__main__":
    unittest.main()
