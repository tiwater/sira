"""sira-5wn (part 2): primitive-path Stage-1/Stage-2 execution must write `traces/mcp_wire.jsonl`."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from sira.agent_engine import SiraAgentEngine
from sira.embodied_world import EmbodiedWorld
from sira.governed_runtime import GovernedRuntime
from sira.knowledge_base import AuditTraceStore
from sira.objective import Objective, VariationEnvelope
from tests.test_m1_canonical_mcp_and_two_phase_cap import _FixtureArmDriver

PROBE_SRC = """\
def run_probe(mcp):
    return mcp.get_robot_state()
"""

POLICY_SRC = """\
def run_policy(mcp, params):
    state = mcp.get_robot_state()
    return {"status": "paused_for_operator", "summary": "Observed step " + str(state["step_id"])}
"""


def _world() -> EmbodiedWorld:
    return EmbodiedWorld(driver=_FixtureArmDriver(), include_harness_tools=True)


def test_governed_runtime_forward_wire_events_for_probe_and_episode(tmp_path: Path) -> None:
    world = _world()
    runtime = GovernedRuntime(world, journal_path=tmp_path / "runtime" / "j.sqlite", recordings_dir=tmp_path / "recordings")

    probe_events: list[dict[str, Any]] = []
    probe = runtime.execute_probe(PROBE_SRC, task_id="fixture_transport", seed=0, on_wire=probe_events.append)
    assert probe["ast_compliant"] is True and probe["runtime_error"] is None
    assert probe_events and all("method" in e and "request" in e for e in probe_events)
    assert any(str(e["method"]).startswith("tools/call") and e.get("ok") is True for e in probe_events)

    episode_events: list[dict[str, Any]] = []
    ev = runtime.execute_episode(
        POLICY_SRC,
        task_id="fixture_transport",
        seed=0,
        verify_after_exec=False,
        on_wire=episode_events.append,
    )
    assert ev.ast_compliant is True and ev.runtime_error is None
    assert episode_events
    assert any(str(e["method"]).startswith("tools/call") for e in episode_events)


def test_execute_compiled_policy_writes_workspace_mcp_wire(tmp_path: Path) -> None:
    ws_dir = tmp_path / "ws"
    world = _world()
    result = SiraAgentEngine.execute_compiled_policy(
        source=POLICY_SRC,
        journal_path=tmp_path / "runtime" / "s2.sqlite",
        client=world.mcp_client,
        workspace_dir=ws_dir,
    )
    assert result["ast_compliant"] is True and result["runtime_error"] is None
    wire_path = ws_dir / "traces" / "mcp_wire.jsonl"
    assert wire_path.is_file()
    rows = [json.loads(line) for line in wire_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert rows and any(str(r.get("method")).startswith("tools/call") for r in rows)
    assert any("recorded_utc" in r for r in rows)


def test_evolve_with_primitives_threads_append_only_wire_sink(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws_dir = tmp_path / "evolve-ws"
    AuditTraceStore(ws_dir)  # create workspace layout
    captured: dict[str, Any] = {}

    class _StubEvolutionEngine:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

        def evolve(self, **_kwargs: Any) -> Any:
            sink = captured.get("on_wire")
            assert callable(sink)
            sink({"t": "00:00:00", "method": "tools/call", "ok": True, "request": {"name": "get_robot_state"}, "response": {"result": {}}})
            return SimpleNamespace(iteration_summaries=(), phase="idle")

    monkeypatch.setattr("sira.agent_engine.EvolutionEngine", _StubEvolutionEngine)
    world = _world()
    engine = SiraAgentEngine(workspace_dir=ws_dir, resolve_mcp_client=lambda: (world.mcp_client, "fixture"))
    objective = Objective(
        envelope=VariationEnvelope(dev_task_id="fixture_transport", dev_seed=0, verify_seeds=(0,), split_kind="seen_dev")
    )
    engine.evolve_with_primitives(objective=objective, world=world)

    wire_path = ws_dir / "traces" / "mcp_wire.jsonl"
    assert wire_path.is_file()
    rows = [json.loads(line) for line in wire_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert rows and str(rows[-1]["method"]).startswith("tools/call")
    assert rows[-1]["request"]["name"] == "get_robot_state"


def test_sira_5wn_bridge_close_releases_segmenter_and_bus_exits_without_atexit_hang(tmp_path: Path) -> None:
    """sira-5wn (part 1): closing SiraEvidenceSceneBridge releases the concept segmenter, and
    `_GenieSimContainerBus` does not spawn blocking `run_in_executor` threads that hang Python exit."""
    import subprocess
    import sys
    import time

    from sira.evidencescene_bridge import SiraEvidenceSceneBridge

    closed_calls: list[bool] = []

    class _FakeSegmenter:
        def close(self) -> None:
            closed_calls.append(True)

    bridge = SiraEvidenceSceneBridge(concept_segmenter=_FakeSegmenter())
    assert bridge._concept_segmenter is not None
    bridge.close()
    assert closed_calls == [True]
    assert bridge._concept_segmenter is None

    # Verify in a real child Python process that tearing down `_GenieSimContainerBus` after a live
    # WebSocket client drops mid-reply exits cleanly with code 0 well within 5 seconds (no atexit futex deadlock).
    script = """
import asyncio, contextlib, json, msgpack, subprocess, threading, time
from pathlib import Path
from unittest.mock import patch
from websockets.asyncio.client import connect
from benchmarks.drivers.robocoliseum_driver import _GenieSimContainerBus

repo = Path(%r)
cache = Path(%r)
bus = _GenieSimContainerBus(geniesim_repo=repo, cache_root=cache, timeout_s=10.0)
client_done = threading.Event()

def fake_popen(cmd, stdout=None, stderr=None, text=True):
    inner = cmd[-1]
    port = int(inner.split("--infer-host=127.0.0.1:")[1].split()[0])
    async def run_client():
        async with connect(f"ws://127.0.0.1:{port}", ping_interval=None) as ws:
            await ws.send(msgpack.packb({"params": {"step": 0, "sub_task_name": "fixture_task", "episode_idx": 0}}, use_bin_type=True))
            await asyncio.sleep(0.05)
            # Abruptly drop WS while server awaits next reply — previously leaked run_in_executor(None, q.get) into atexit!
    threading.Thread(target=lambda: (asyncio.run(run_client()), client_done.set()), daemon=True).start()
    class _DummyProc:
        def poll(self): return 0
        def wait(self, timeout=None): return 0
        def terminate(self): pass
        def kill(self): pass
    return _DummyProc()

with patch.object(subprocess, "Popen", side_effect=fake_popen), patch.object(subprocess, "run"):
    obs = bus.reset("g2crsb90d_finemanip_insert_building_block", seed=0)
    assert obs["step"] == 0
    assert client_done.wait(timeout=3.0)
    bus.close()
print("CLEAN_EXIT_OK")
""" % (str(tmp_path), str(tmp_path))

    t0 = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    elapsed = time.monotonic() - t0
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    assert "CLEAN_EXIT_OK" in proc.stdout
    assert elapsed < 5.0, f"Process teardown took {elapsed:.2f}s (expected < 5s)"
