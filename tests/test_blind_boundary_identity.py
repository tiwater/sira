"""Blind-evaluation identity boundary (sira-5jjy, sira-hgcw).

A skill may receive only the natural instruction plus real robot/spatial observations. Two channels leaked the
scored harness case:

  * get_robot_state copied the private proprioception map verbatim, so `extra_proprioception.task_id` reached the
    policy-facing payload in 119/119 replies of the finished dev runs;
  * the governed proxy built its POLICY-VISIBLE journal handle from the run tag, and a Stage-2 run tag carries the
    task and seed.

Both must stay available privately (reset confirmation, scoring, quarantined evidence, WAL attribution, restart
and query reconciliation) while never crossing the public boundary.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from sira.mcp_protocol import McpClient, McpServer, McpToolSpec
from sira.robot_driver import EmbodimentSpec, RawSensorBundle
from sira.sandbox import GovernedMcpProxy


def test_policy_facing_robot_state_drops_harness_identity() -> None:
    bundle = RawSensorBundle(
        instruction="pour the coffee", step_id=3, remaining_steps=40,
        extra_proprioception={
            "step_seq": 7, "gripper_proprioception_by_arm": {"left_arm": {"measured_jaw_width_m": 0.09}},
            "task_id": "pour_coffee_midair", "seed": 7, "episode_id": "ep-1",
        },
    )
    payload = bundle.to_robot_state_dict(EmbodimentSpec(embodiment_id="rm75"))
    public = payload["extra_proprioception"]
    assert "task_id" not in public and "seed" not in public and "episode_id" not in public, public
    # The robot's own state is untouched, and the private bundle keeps the identity for the harness.
    assert public["step_seq"] == 7 and "left_arm" in public["gripper_proprioception_by_arm"]
    assert bundle.extra_proprioception["task_id"] == "pour_coffee_midair"


def test_journal_handle_is_opaque_while_the_wal_key_stays_episode_scoped() -> None:
    srv = McpServer("blind-boundary")
    srv.register_tool(
        McpToolSpec(name="act", description="", input_schema={"type": "object", "properties": {"command_id": {"type": "string"}}},
                    read_only=False, idempotent=False, destructive=True),
        lambda a: {"status": "done", "ok": True},
    )
    srv.register_tool(
        McpToolSpec(name="query_command_status", description="",
                    input_schema={"type": "object", "properties": {"command_id": {"type": "string"}}},
                    read_only=True, idempotent=True),
        lambda a: {"status": "ok", "found": True, "command_id": a["command_id"]},
    )
    client = McpClient(transport="local", local_server=srv)
    tools = (client.rpc("tools/list", {})[1].get("result") or {}).get("tools") or []

    run_tag = "s2-deadbeef-pour_coffee_midair-s7-0"  # Stage-2 style: carries task and seed
    with tempfile.TemporaryDirectory() as tmp:
        proxy = GovernedMcpProxy(client, tools, journal_path=Path(tmp) / "j.sqlite", run_tag=run_tag)
        returned = proxy.act()

    serialized = json.dumps(returned, default=str)
    handle = str(returned.get("journal_id") or "")
    assert handle.startswith("j-"), handle
    for leak in ("pour_coffee_midair", "-s7-", run_tag):
        assert leak not in serialized, serialized
    # Reconciliation through the public handle still works, and the private key stays episode-scoped.
    assert proxy.query_command_status(command_id=handle) is not None
    assert proxy.last_journal_id is not None


def test_duplicate_dispatch_exception_and_restart_reconciliation_stay_public() -> None:
    """The public error path and a restart must both use the opaque handle, while the WAL stays episode-scoped."""
    srv = McpServer("blind-boundary-restart")

    def _act(args: dict[str, object]) -> dict[str, object]:
        # Fail AFTER the claim so the WAL row stays unreceipted: that is the state a restart must restore.
        raise RuntimeError("transport failure after dispatch")

    srv.register_tool(
        McpToolSpec(name="act", description="", input_schema={"type": "object", "properties": {"command_id": {"type": "string"}}},
                    read_only=False, idempotent=False, destructive=True),
        _act,
    )
    srv.register_tool(
        McpToolSpec(name="query_command_status", description="",
                    input_schema={"type": "object", "properties": {"command_id": {"type": "string"}}},
                    read_only=True, idempotent=True),
        lambda a: {"status": "settled", "found": True, "command_id": a["command_id"]},
    )
    client = McpClient(transport="local", local_server=srv)
    tools = (client.rpc("tools/list", {})[1].get("result") or {}).get("tools") or []

    run_tag = "s2-cafe-pour_coffee_midair-s3-0"
    with tempfile.TemporaryDirectory() as tmp:
        journal = Path(tmp) / "j.sqlite"
        # The first proxy leaves the veto off so the re-dispatch actually reaches the claim lookup; with the veto on
        # the pending-unknown refusal would answer first and the duplicate-claim error path would never run.
        first = GovernedMcpProxy(client, tools, journal_path=journal, run_tag=run_tag,
                                 block_actuation_on_pending_unknown=False)
        try:
            first.act()
        except RuntimeError:
            pass
        assert first.pending_unknown is True
        public_id = str(first.pending_unknown_command_id or "")
        assert public_id.startswith("j-"), public_id

        # Re-dispatching the same command must raise, and the message must name the PUBLIC handle only.
        try:
            first.act(command_id=public_id)
            raised = ""
        except RuntimeError as exc:
            raised = str(exc)
        assert "was already dispatched" in raised, raised
        for leak in (run_tag, "pour_coffee_midair", "-s3-"):
            assert leak not in raised, raised

        # Restart: a NEW proxy over the same journal restores the pending outcome from the private WAL key, and the
        # public handle still reconciles.
        second = GovernedMcpProxy(client, tools, journal_path=journal, run_tag=run_tag,
                                  block_actuation_on_pending_unknown=True)
        assert second.pending_unknown is True, "restart did not restore the pending outcome"
        assert second.query_command_status(command_id=public_id) is not None
