"""Submit a camera sheet directly to a fresh Carbon high session in agy."""
import base64
import json
from pathlib import Path
import signal
import subprocess
import time


def infer(image, prompt, model, idle_seconds, progress_path=None):
    if idle_seconds <= 0:
        raise ValueError("idle_seconds must be positive")
    messages = []
    usage = {}
    saw_tool = False
    started = time.monotonic()
    chunks = 0
    characters = 0
    def progress(kind, text):
        nonlocal chunks, characters
        if not text.strip():
            return
        signal.alarm(idle_seconds)
        chunks += 1
        characters += len(text)
        if progress_path is not None:
            state = {"kind": kind, "chunks": chunks, "characters": characters,
                     "elapsed_seconds": round(time.monotonic() - started, 3)}
            pending = progress_path.with_suffix(".tmp")
            pending.write_text(json.dumps(state))
            pending.replace(progress_path)

    def expire(_signum, _frame):
        raise TimeoutError(f"No new Carbon model output for {idle_seconds}s ({chunks} content chunks received)")

    proc = subprocess.Popen(["agy", "acp", "--sandbox", "--include-default-customizations=false"],
                            cwd=image.parent, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL)
    def send(payload):
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", **payload}) + "\n")
        proc.stdin.flush()

    def request(seq, method, params):
        nonlocal saw_tool
        send({"id": seq, "method": method, "params": params})
        for line in proc.stdout:
            msg = json.loads(line)
            if "method" in msg and "id" in msg:
                send({"id": msg["id"], "error": {"code": -32601, "message": "Unavailable in this pilot"}})
                raise ValueError("unexpected client capability request")
            if msg.get("id") == seq:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg["result"]
            update = msg.get("params", {}).get("update", {})
            kind = update.get("sessionUpdate")
            content = update.get("content", {})
            if kind in ("agent_thought_chunk", "agent_message_chunk") and content.get("type") == "text":
                progress(kind, content.get("text", ""))
            if kind in ("tool_call", "tool_call_update"):
                saw_tool = True
            if kind == "agent_message_chunk" and update["content"]["type"] == "text":
                messages.append(update["content"]["text"])
            if kind == "usage_update":
                usage.update({k: v for k, v in update.items() if k in ("used", "size", "cost")})
        raise RuntimeError("agy closed its protocol stream")

    prev = signal.signal(signal.SIGALRM, expire)
    signal.alarm(idle_seconds)
    try:
        init = request(1, "initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        if not init["agentCapabilities"]["promptCapabilities"]["image"]:
            raise ValueError("agy does not advertise image inputs")
        session = request(2, "session/new", {"cwd": str(image.parent), "mcpServers": []})
        sid = session["sessionId"]
        if model not in [m["modelId"] for m in session["models"]["availableModels"]]:
            raise ValueError("Carbon high unavailable")
        request(3, "session/set_model", {"sessionId": sid, "modelId": model})
        content = [{"type": "image", "mimeType": "image/png", "data": base64.b64encode(image.read_bytes()).decode()},
                   {"type": "text", "text": prompt}]
        signal.alarm(idle_seconds)
        done = request(4, "session/prompt", {"sessionId": sid, "prompt": content})
        if done["stopReason"] != "end_turn" or not messages:
            raise ValueError(f"incomplete ACP response: {done.get('stopReason')}")
        if saw_tool:
            # agy can reopen its own uploaded copy of the supplied image.
            logs = Path.home() / ".gemini/antigravity-cli/brain" / sid / ".system_generated/logs/transcript.jsonl"
            steps = [json.loads(line) for line in logs.read_text().splitlines()]
            allowed = {str(image)} | {m["uri"] for step in steps if step["type"] == "USER_INPUT"
                                      for m in step.get("media", [])}
            calls = [tool for step in steps for tool in step.get("tool_calls", [])]
            if not calls or any(t["name"] != "read_file" or json.loads(t["args"]["Path"]) not in allowed
                                for t in calls):
                raise ValueError("unexpected tool use outside of the supplied observation")
        return "".join(messages), done.get("usage", usage)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev)
        proc.kill()
        proc.communicate()
