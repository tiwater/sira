"""P0 governance invariants of the governed MCP proxy, verified against the live sandbox.

- `sira-rcqj`: a fresh `command_id` per retry must not defeat duplicate non-idempotent detection.
- `sira-yneq`: the durable claim is honoured, so one `command_id` cannot be dispatched twice inside a run, while a
  cross-episode reuse still dispatches.
- `sira-juma`: a definitive JSON-RPC rejection is a terminal rejected receipt, never an unknown PHYSICAL outcome.
- `sira-thaa`: policy code cannot reach governance state through a proxy alias or a `str.format` attribute walk.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from sira.sandbox import GovernedMcpProxy, check_mcp_policy_ast, execute_sandboxed_python

_MOVE_TOOL = {
    "name": "move",
    "inputSchema": {"type": "object", "additionalProperties": False,
                    "properties": {"distance": {"type": "number"}, "command_id": {"type": "string"}}},
    "outputSchema": {"type": "object"},
    "annotations": {"idempotentHint": False},
}
_OK_PAYLOAD = {"ok": True, "status": "done", "physical_steps": 1}


class _Client:
    def __init__(self, *, error: dict | None = None) -> None:
        self.error = error
        self.dispatches: list[dict] = []

    def rpc(self, method, params):
        if method != "tools/call":
            return {}, {"result": {}}, 0
        self.dispatches.append(params)
        if self.error is not None:
            return {}, {"jsonrpc": "2.0", "id": 1, "error": self.error}, 0
        return {}, {"result": {"structuredContent": dict(_OK_PAYLOAD)}}, 0


def _proxy(tmp_path: Path, client: _Client, *, run_tag: str = "p0") -> GovernedMcpProxy:
    return GovernedMcpProxy(client, [_MOVE_TOOL], journal_path=tmp_path / "claims.sqlite", run_tag=run_tag)


def test_sira_rcqj_fresh_command_id_does_not_defeat_duplicate_detection(tmp_path: Path):
    client = _Client()
    proxy = _proxy(tmp_path, client)
    for i in range(4):
        proxy.move(distance=1, command_id=f"c{i}")
    assert proxy.duplicate_non_idempotent_count == 3
    assert len(client.dispatches) == 4


def test_sira_yneq_one_command_id_is_dispatched_once_per_run(tmp_path: Path):
    client = _Client()
    proxy = _proxy(tmp_path, client)
    first = proxy.move(distance=1, command_id="c0")
    second = proxy.move(distance=1, command_id="c0")
    # The resolved claim replays its stored terminal receipt instead of dispatching again.
    assert len(client.dispatches) == 1
    assert first.get("status") == "done" and second.get("status") == "done"
    assert any(str(row.get("state") or "").startswith("DUPLICATE (journal_replay)") for row in proxy.trace)
    # A later episode may legitimately reuse the command id: run-tag scoping keeps that a real dispatch.
    other = _proxy(tmp_path, _Client(), run_tag="p0-next")
    other.move(distance=1, command_id="c0")
    assert len(other.trace) == 1 and not any(str(r.get("state") or "").startswith("DUPLICATE") for r in other.trace)


def test_sira_juma_definitive_rejection_is_not_an_unknown_physical_outcome(tmp_path: Path):
    client = _Client(error={"code": -32602, "message": "invalid params"})
    proxy = _proxy(tmp_path, client)
    with pytest.raises(RuntimeError, match="Host rejected"):
        proxy.move(distance=1, command_id="c0")
    assert proxy.pending_unknown is False
    assert proxy.unknown_events_observed == 0
    assert [row["state"] for row in proxy.trace] == ["REJECTED (rpc_error)"]
    # The claim carries a terminal receipt, so a retry replays it instead of seeing an unresolved claim.
    retry = _proxy(tmp_path, _Client())
    replayed = retry.move(distance=1, command_id="c0")
    assert json.dumps(replayed)
    assert any(str(row.get("state") or "").startswith("DUPLICATE (journal_replay)") for row in retry.trace)


def test_sira_thaa_policy_cannot_reach_governance_state_through_an_alias(tmp_path: Path):
    proxy = _proxy(tmp_path, _Client())
    source = ('def run_policy(mcp, params):\n'
              '    p = mcp\n'
              '    p.mark_reconciled_by_operator("")\n'
              '    p.pending_unknown = False\n'
              '    p.trace.clear()\n'
              '    return {"status": "completed"}\n')
    result, error = execute_sandboxed_python(source, proxy, entry_fn="run_policy", params={})
    assert result is None and error is not None
    assert "not exposed by the active robot backend" in error
    assert proxy.pending_unknown is False and proxy.trace == []


def test_sira_thaa_format_attribute_walk_is_rejected_statically():
    source = ('def run_policy(mcp, params):\n'
              '    return "{0.__class__.__init__.__globals__[sys].modules[os].environ}".format(mcp)\n')
    verdict = check_mcp_policy_ast(source, allowed_tools=["move"], entry_fn="run_policy", tools=[_MOVE_TOOL])
    assert verdict["compliant"] is False
    assert any("format string reaches a private/host attribute" in v for v in verdict["violations"]), verdict["violations"]
