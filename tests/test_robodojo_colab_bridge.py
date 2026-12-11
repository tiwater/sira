"""CPU unit & fault-injection tests for hardened RoboDojo Colab RPC bridge (v6)."""
from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import pytest

from benchmarks.robodojo.colab_rpc_bridge import (
    BRIDGE_INSTALLED_TOKEN,
    BRIDGE_VERSION,
    COLAB_KERNEL_BRIDGE_CODE,
    ColabEpisodeRPC,
    ColabExecClient,
    RESULT_MARKER,
    _read_line_with_timeout,
)


def _spawn_mock_worker(script: str) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [sys.executable, "-u", "-c", script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    )


def test_read_line_with_timeout_aborts_hung_worker_promptly() -> None:
    """Proves silent 40-minute hangs are impossible: hung stdout raises TimeoutError at wall deadline."""
    proc = _spawn_mock_worker("import time; time.sleep(30)")
    try:
        t0 = time.monotonic()
        with pytest.raises(TimeoutError, match="wall-clock timeout"):
            _read_line_with_timeout(proc.stdout, timeout_s=0.25)
        elapsed = time.monotonic() - t0
        assert elapsed < 1.5
    finally:
        proc.kill()
        proc.wait(timeout=3)


def test_colab_exec_client_kills_hung_worker_and_never_retries_non_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-idempotent RPCs (`retry_on_ws_close=False`) kill a hung worker and fail immediately without retrying."""
    client = ColabExecClient("robodojo-eval", auth="adc")
    client._installed = True
    spawns: list[int] = []

    def _fake_ensure_worker(*, connect_timeout_s: float = 90.0) -> subprocess.Popen[bytes]:
        spawns.append(1)
        proc = _spawn_mock_worker("import sys, time\nfor _ in sys.stdin:\n    time.sleep(30)\n")
        client._worker = proc
        return proc

    monkeypatch.setattr(client, "_ensure_worker", _fake_ensure_worker)
    t0 = time.monotonic()
    with pytest.raises(TimeoutError, match="wall-clock timeout"):
        client._exec("print('slow')", timeout_s=0.2, wall_timeout_s=0.3, retry_on_ws_close=False)
    elapsed = time.monotonic() - t0
    assert elapsed < 1.5
    assert len(spawns) == 1  # Strictly NO retry on non-idempotent execution
    assert client._worker is None


def test_colab_exec_client_recovers_ws_drop_on_idempotent_read_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Idempotent read-only RPCs (`retry_on_ws_close=True`) recover cleanly from a WebSocket drop."""
    client = ColabExecClient("robodojo-eval", auth="adc")
    client._installed = True
    attempt_counter = {"n": 0}

    def _fake_ensure_worker(*, connect_timeout_s: float = 90.0) -> subprocess.Popen[bytes]:
        attempt_counter["n"] += 1
        if attempt_counter["n"] == 1:
            script = (
                "import json, sys\n"
                "for _ in sys.stdin:\n"
                "    sys.stdout.write(json.dumps({'ok': False, 'error': 'WebSocketConnectionClosedException: lost'}) + '\\n')\n"
                "    sys.stdout.flush()\n"
            )
        else:
            script = (
                "import json, sys\n"
                "for _ in sys.stdin:\n"
                f"    sys.stdout.write(json.dumps({{'ok': True, 'stdout': '{RESULT_MARKER}{{\"recovered\": true}}\\n'}}) + '\\n')\n"
                "    sys.stdout.flush()\n"
            )
        proc = _spawn_mock_worker(script)
        client._worker = proc
        return proc

    monkeypatch.setattr(client, "_ensure_worker", _fake_ensure_worker)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    try:
        res = client.call_json("dummy()", {}, timeout_s=5.0, wall_timeout_s=5.0, retry_on_ws_close=True)
        assert res == {"recovered": True}
        assert attempt_counter["n"] == 2
    finally:
        client.close()


def test_colab_episode_rpc_enforces_agents_md_retry_policy(tmp_path: Path) -> None:
    """Read-only `metadata`/`teacher_observation` allow WS retry; mutating ops NEVER retry (`AGENTS.md`)."""
    calls: list[tuple[str, bool, float, float]] = []

    class _StubBridge:
        def call_json(
            self,
            python_expr: str,
            payload: dict[str, Any],
            *,
            timeout_s: float = 0.0,
            wall_timeout_s: float = 0.0,
            retry_on_ws_close: bool = False,
        ) -> dict[str, Any]:
            calls.append((str(payload["op"]), bool(retry_on_ws_close), float(timeout_s), float(wall_timeout_s)))
            return {"result": {"ok": True}}

    rpc = ColabEpisodeRPC(_StubBridge(), sim_dir=tmp_path)  # type: ignore[arg-type]
    rpc.request("metadata")
    rpc.request("teacher_observation", episode_id="e1", step_id=0)
    rpc.request("start_episode", task="stack_bowls")
    rpc.request("finish_pilot", episode_id="e1", step_id=10, reason="done")

    assert calls[0][0] == "metadata" and calls[0][1] is True
    assert calls[1][0] == "teacher_observation" and calls[1][1] is True
    assert calls[2][0] == "start_episode" and calls[2][1] is False and calls[2][3] >= 300.0
    assert calls[3][0] == "finish_pilot" and calls[3][1] is False


def test_colab_kernel_bridge_v6_heartbeat_and_socket_guard() -> None:
    """Verify kernel-side v6 heartbeat emits keepalives during slow RPCs and rejects closed loopback sockets."""
    assert BRIDGE_VERSION == "v6"
    assert BRIDGE_INSTALLED_TOKEN in COLAB_KERNEL_BRIDGE_CODE
    assert "def _with_heartbeat(" in COLAB_KERNEL_BRIDGE_CODE
    assert "robodojo_loopback_closed" in COLAB_KERNEL_BRIDGE_CODE

    # Compile and exercise _SiraColabSimManagerV2._with_heartbeat and _require_client directly
    ns: dict[str, Any] = {}
    # Extract just the class definition cleanly by executing with minimal stubs
    class_idx = COLAB_KERNEL_BRIDGE_CODE.index("class _SiraColabSimManagerV2:")
    end_idx = COLAB_KERNEL_BRIDGE_CODE.index('if globals().get("_SIRA_BRIDGE_VER")')
    snippet = "import threading, time, subprocess, json, math, os\nfrom pathlib import Path\n" + COLAB_KERNEL_BRIDGE_CODE[class_idx:end_idx]
    exec(compile(snippet, "<colab_bridge_v6>", "exec"), ns)
    mgr = ns["_SiraColabSimManagerV2"]()

    with pytest.raises(ConnectionError, match="robodojo_no_active_server"):
        mgr._require_client()

    class _DeadClient:
        sock = None

    mgr.client = _DeadClient()
    with pytest.raises(ConnectionError, match="robodojo_loopback_closed"):
        mgr._require_client()

    # Heartbeat must emit dots while blocking and terminate cleanly once fn returns
    captured = io.StringIO()
    old_stdout = sys.stdout
    try:
        sys.stdout = captured
        val = mgr._with_heartbeat(lambda: (time.sleep(0.18), 42)[1], interval_s=0.05)
    finally:
        sys.stdout = old_stdout
    assert val == 42
    assert "." in captured.getvalue()


def test_v19_colab_exec_raises_fatal_disconnect_and_auto_reinstalls_on_kernel_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """v1.9 fault-injection:
    1) Non-idempotent WS drop raises `ColabInfraDisconnectError` immediately (0 retries) and clears `_installed`;
    2) Idempotent `call_json` hitting `NameError: name '_SIRA_MGR'` after kernel restart auto-reconnects & succeeds.
    """
    from benchmarks.robodojo.colab_rpc_bridge import (
        ColabInfraDisconnectError,
        is_fatal_colab_infra_error,
    )

    assert is_fatal_colab_infra_error("ConnectionError: robodojo_no_active_server: no active RoboDojo server")
    assert is_fatal_colab_infra_error("WebSocketConnectionClosedException: Connection was lost")
    assert not is_fatal_colab_infra_error("ValueError: invalid joint angle")

    # 1. Non-idempotent call hitting WS drop raises ColabInfraDisconnectError immediately and clears `_installed`
    c1 = ColabExecClient("robodojo-eval", auth="adc")
    c1._installed = True
    spawns1: list[int] = []

    def _drop_worker(*, connect_timeout_s: float = 90.0) -> subprocess.Popen[bytes]:
        spawns1.append(1)
        script = (
            "import json, sys\n"
            "for _ in sys.stdin:\n"
            "    sys.stdout.write(json.dumps({'ok': False, 'error': 'WebSocketConnectionClosedException: Connection was lost'}) + '\\n')\n"
            "    sys.stdout.flush()\n"
        )
        proc = _spawn_mock_worker(script)
        c1._worker = proc
        return proc

    monkeypatch.setattr(c1, "_ensure_worker", _drop_worker)
    with pytest.raises(ColabInfraDisconnectError, match="Connection was lost"):
        c1._exec("print('act')", timeout_s=5.0, wall_timeout_s=5.0, retry_on_ws_close=False)
    assert len(spawns1) == 1
    assert c1._installed is False
    c1.close()

    # 2. Idempotent call hitting NameError '_SIRA_MGR' after kernel restart auto-reconnects & recovers
    c2 = ColabExecClient("robodojo-eval", auth="adc")
    c2._installed = True
    reconnects: list[int] = []
    calls: list[int] = []

    def _fake_exec(code: str, **kw: Any) -> str:
        calls.append(1)
        if len(calls) == 1:
            raise ColabInfraDisconnectError("NameError: name '_SIRA_MGR' is not defined")
        return f'{RESULT_MARKER}{{"ok": true, "reinstalled": true}}\n'

    def _fake_reconnect() -> None:
        reconnects.append(1)
        c2._installed = True

    monkeypatch.setattr(c2, "_exec", _fake_exec)
    monkeypatch.setattr(c2, "reconnect", _fake_reconnect)
    res = c2.call_json("_SIRA_MGR.spawn('cover_blocks', 0)", {}, retry_on_ws_close=True)
    assert res == {"ok": True, "reinstalled": True}
    assert len(reconnects) == 1 and len(calls) == 2

