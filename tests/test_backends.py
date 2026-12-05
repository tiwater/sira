"""Transport regression tests: no cloud requests or robot commands."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import io

import pytest

from sira import backends


def test_codex_preserves_prompt_and_uses_subscription_isolation(monkeypatch):
    monkeypatch.setenv("TRAX_MODEL", "test-model")
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-forward")
    def run(command, **kwargs):
        assert kwargs["input"] == "existing scene and repair feedback"
        assert "OPENAI_API_KEY" not in kwargs["env"]
        assert "--ignore-user-config" in command
        assert 'forced_login_method="chatgpt"' in command
        assert "features.shell_tool=false" in command
        assert command[command.index("--sandbox") + 1] == "read-only"
        assert kwargs["timeout"] == 2
        Path(command[command.index("--output-last-message") + 1]).write_text("policy")
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(backends.subprocess, "run", run)
    result = backends.invoke_backend("codex_cli", "existing scene and repair feedback", 2)
    assert result["raw_output"] == "policy"
    assert result["generator"] == "codex-cli-live"


@pytest.mark.parametrize("failure", ["timeout", "exit", "empty"])
def test_codex_fails_closed(monkeypatch, failure):
    monkeypatch.setenv("TRAX_MODEL", "test-model")
    def run(command, **kwargs):
        if failure == "timeout":
            raise subprocess.TimeoutExpired(command, 1)
        return SimpleNamespace(returncode=1 if failure == "exit" else 0)
    monkeypatch.setattr(backends.subprocess, "run", run)
    with pytest.raises((TimeoutError, RuntimeError)):
        backends.invoke_backend("codex_cli", "prompt", 1)


@pytest.mark.parametrize("status", ["completed", "incomplete"])
def test_api_preserves_prompt_and_rejects_incomplete(monkeypatch, status):
    monkeypatch.delenv("TRAX_REASONING_EFFORT", raising=False)
    monkeypatch.setenv("TRAX_MODEL", "api-test-model")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    def urlopen(request, **kwargs):
        body = json.loads(request.data)
        assert body["input"] == "existing observation"
        assert body["model"] == "api-test-model"
        assert body["tools"] == []
        assert body["store"] is False
        assert body["reasoning"] == {"effort": "medium"}
        return io.StringIO(json.dumps({"status": status, "output": [
            {"type": "message", "content": [{"type": "output_text", "text": "policy"}]}]}))
    monkeypatch.setattr(backends.urllib.request, "urlopen", urlopen)
    if status == "completed":
        assert backends.invoke_backend("openai_api", "existing observation", 1)["raw_output"] == "policy"
    else:
        with pytest.raises(RuntimeError):
            backends.invoke_backend("openai_api", "existing observation", 1)


def test_configuration_required(monkeypatch):
    monkeypatch.delenv("TRAX_MODEL", raising=False)
    with pytest.raises(ValueError, match="TRAX_MODEL"):
        backends.invoke_backend("openai_api", "prompt", 1)
    monkeypatch.setenv("TRAX_MODEL", "test")
    with pytest.raises(ValueError, match="Unknown"):
        backends.invoke_backend("typo", "prompt", 1)


def test_invalid_effort_rejected_before_transport(monkeypatch):
    monkeypatch.setenv("TRAX_REASONING_EFFORT", "typo")
    with pytest.raises(ValueError, match="TRAX_REASONING_EFFORT"):
        backends.invoke_backend("codex_cli", "prompt", 1)


def test_cancel_running_cli_request(tmp_path, monkeypatch):
    import time
    from concurrent.futures import ThreadPoolExecutor
    from sira.sandbox import CancellationToken, ExecutionAbortedError

    marker = tmp_path / "started"
    executable = tmp_path / "fake-model"
    executable.write_text(f"#!{sys.executable}\nfrom pathlib import Path\nimport time\n"
                          f"Path({str(marker)!r}).touch()\ntime.sleep(15)\n")
    executable.chmod(0o755)
    monkeypatch.setenv("TRAX_CODEX_BIN", str(executable))
    token = CancellationToken()
    with ThreadPoolExecutor(max_workers=1) as pool:
        call = pool.submit(backends.invoke_backend, "codex_cli", "prompt", 5, model="test", cancel_token=token)
        deadline = time.monotonic() + 2
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert marker.exists()
        token.cancel("Stopped by operator")
        with pytest.raises(ExecutionAbortedError, match="Stopped by operator"):
            call.result(timeout=2)


def test_codex_json_streaming_reports_reasoning_and_draft_progress(tmp_path, monkeypatch):
    fake_codex = tmp_path / "fake-codex"
    fake_codex.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "assert '--json' in args\n"
        "out_file = Path(args[args.index('--output-last-message') + 1])\n"
        "_ = sys.stdin.read()\n"
        "print(json.dumps({'type': 'item.updated', 'item': {'id': 'r1', 'type': 'reasoning', 'text': 'Checking Z clearance first'}}), flush=True)\n"
        "print(json.dumps({'type': 'item.updated', 'item': {'id': 'm1', 'type': 'agent_message', 'text': 'def run_probe(mcp):\\n    return mcp.get_robot_state()'}}), flush=True)\n"
        "out_file.write_text('```python\\ndef run_probe(mcp):\\n    return mcp.get_robot_state()\\n```')\n"
    )
    fake_codex.chmod(0o755)
    monkeypatch.setenv("TRAX_CODEX_BIN", str(fake_codex))
    events = []
    result = backends.invoke_backend("codex_cli", "probe prompt", 5, model="test-model", on_progress=events.append)
    assert any(ev.get("reasoning_preview") == "Checking Z clearance first" for ev in events)
    assert any("def run_probe(mcp):" in (ev.get("draft_preview") or "") for ev in events)
    assert "def run_probe(mcp):" in result["raw_output"]


def test_openai_sse_streaming_reports_deltas(monkeypatch):
    monkeypatch.setenv("TRAX_MODEL", "api-stream-model")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    def urlopen(request, **kwargs):
        body = json.loads(request.data)
        assert body["stream"] is True
        sse_lines = [
            b'data: {"type":"response.reasoning_summary_text.delta","delta":"Inspecting scene..."}\n',
            b'data: {"type":"response.output_text.delta","delta":"def run_policy(mcp, params):\\n"}\n',
            b'data: {"type":"response.output_text.delta","delta":"    return {\\"status\\": \\"completed\\"}"}\n',
            b'data: {"type":"response.completed","response":{"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"def run_policy(mcp, params):\\n    return {\\"status\\": \\"completed\\"}"}]}]}}\n',
        ]
        return io.BytesIO(b"".join(sse_lines))

    monkeypatch.setattr(backends.urllib.request, "urlopen", urlopen)
    events = []
    res = backends.invoke_backend("openai_api", "obs", 2, on_progress=events.append)
    assert any("Inspecting scene..." in (ev.get("reasoning_preview") or "") for ev in events)
    assert any("def run_policy" in (ev.get("draft_preview") or "") for ev in events)
    assert "def run_policy" in res["raw_output"]
