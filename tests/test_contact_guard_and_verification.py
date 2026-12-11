"""Unit, governance, cross-modal HTTP, and MuJoCo simulator tests for `sira.contact_guard` (`v0.4.0`)
and `evidencescene.contact_verification` (`v3.5.0`).
"""
from __future__ import annotations

import base64
import os
from pathlib import Path
import threading
import urllib.error

if not os.environ.get("MUJOCO_GL") and not os.environ.get("DISPLAY"):
    os.environ["MUJOCO_GL"] = "egl"

import pytest

import sira
from sira.attribution import classify_mcp_execution
from sira.config import SceneConfig
from sira.contact_guard import (
    CONTACT_GUARD_CONTRACT_VERSION,
    ProprioceptiveContactMonitor,
    capture_contact_tare,
    evaluate_micro_unloading_probe,
    evaluate_observer_sensor_consistency,
    resolve_guard_spec,
)
from sira.evidencescene_client import EvidenceSceneClient
from sira.mcp_protocol import McpClient, McpServer, McpToolSpec
from sira.sandbox import GovernedMcpProxy, check_mcp_policy_ast, execute_sandboxed_python


def test_version_alignment() -> None:
    import evidencescene

    assert sira.__version__ == "0.4.0"
    parts = tuple(int(p) for p in evidencescene.__version__.split(".")[:2])
    assert parts >= (0, 13), f"Expected EvidenceScene >= 0.13.0, got {evidencescene.__version__!r}"


def test_post_stop_disambiguation_preload_vs_kissing_vs_contact_lost() -> None:
    tare = capture_contact_tare([0.5, -0.3, 0.2], joint_velocities=[0.01, 0.0, -0.01])
    assert tare.valid is True

    # Reject non-static tare when arm is moving fast
    bad_tare = capture_contact_tare([0.5, -0.3, 0.2], joint_velocities=[0.4, 0.3, 0.0], max_static_speed=0.08)
    assert bad_tare.valid is False
    assert bad_tare.reason == "non_static_tare_rejected"

    # Case A: Sustained preload + tangential sliding along +X while Z is blocked at z = 0.000
    mon_preload = ProprioceptiveContactMonitor(
        [0.30, 0.00, 0.006],
        spec="sliding_align",
        tare=tare,
        evidence_source="fixture",
    )
    # Push down into z = 0.0 wall (`-18 mm` desired, wall stops EEF at `z = 0.0`) + slide `+12 mm` along X
    for step_i in range(6):
        x_meas = 0.30 + 0.002 * (step_i + 1)
        upd = mon_preload.step(
            [0.0025, 0.0, -0.0035],
            [x_meas, 0.00, 0.000],
            joint_effort=[3.5, -0.3, 2.8],
        )
        assert upd["halt"] is False
    rec_a = mon_preload.finalize([0.312, 0.00, 0.000], joint_effort=[3.5, -0.3, 2.8]).to_dict()
    assert rec_a["contract_version"] == CONTACT_GUARD_CONTRACT_VERSION
    assert rec_a["post_stop_state"] == "sustained_preload"
    assert rec_a["clipped_axes"] == ["z"]
    assert rec_a["tangential_friction_observed"] is True
    assert rec_a["accepted_ref_xyz_m"][2] == pytest.approx(-0.0020, abs=1e-4)
    assert rec_a["hardware_approval"] is False
    assert rec_a["evidence_source"] == "fixture"

    # Case B: Unloaded kissing (`preload_hold_policy="unloaded_kissing"` zeroes steady lag on stop
    # while preserving pre-unload `push_direction_xyz` for downstream EvidenceScene normal checks!)
    mon_kiss = ProprioceptiveContactMonitor(
        [0.30, 0.00, 0.004],
        spec=resolve_guard_spec("gentle_touchdown", preload_hold_policy="unloaded_kissing"),
        tare=tare,
        evidence_source="fixture",
    )
    mon_kiss.step([0.0, 0.0, -0.015], [0.30, 0.00, 0.000], joint_effort=[2.0, -0.3, 0.2])
    rec_b = mon_kiss.finalize([0.30, 0.00, 0.000], joint_effort=[0.6, -0.3, 0.2]).to_dict()
    assert rec_b["post_stop_state"] == "unloaded_kissing"
    assert rec_b["setpoint_lag_xyz_m"] == [0.0, 0.0, 0.0]
    assert rec_b["push_direction_xyz"] == [0.0, 0.0, -1.0]

    # Case B2: Hard lag abort preserves pre-latch `push_direction_xyz`, `clipped_axes`, and dead-sensor detection
    mon_hard = ProprioceptiveContactMonitor(
        [0.30, 0.00, 0.050],
        spec="gentle_touchdown",
        tare=tare,
        evidence_source="fixture",
    )
    upd_h = mon_hard.step(
        [0.0, 0.0, -0.040],
        [0.30, 0.00, 0.050],
        joint_effort=[11.0, -0.3, 0.2],
        measured_wrench_n=[0.0, 0.0, 0.0],
    )
    assert upd_h["halt"] is True
    rec_h = mon_hard.finalize(
        [0.30, 0.00, 0.050],
        joint_effort=[11.0, -0.3, 0.2],
        measured_wrench_n=[0.0, 0.0, 0.0],
    ).to_dict()
    assert rec_h["post_stop_state"] == "hard_guard_aborted"
    assert rec_h["clipped_axes"] == ["z"]
    assert rec_h["push_direction_xyz"] == [0.0, 0.0, -1.0]
    assert rec_h["observer_sensor_status"] == "sensor_blind_or_upstream_link_collision"

    # Case C: Contact lost when door/surface yields forward and swallows the virtual preload
    mon_yield = ProprioceptiveContactMonitor(
        [0.30, 0.00, 0.10],
        spec="gentle_touchdown",
        tare=tare,
        evidence_source="fixture",
    )
    # Step 1: hit closed door at x = 0.302 while commanding +16 mm -> soft-clipped at 0.302 + 0.0025 = 0.3045
    mon_yield.step([0.016, 0.0, 0.0], [0.302, 0.00, 0.10], joint_effort=[4.2, -0.3, 0.2])
    assert "x" in mon_yield.finalize([0.302, 0.00, 0.10], joint_effort=[4.2, -0.3, 0.2]).clipped_axes
    # Step 2: latch releases and door swings away -> EEF catches right up to `0.3045` with baseline effort!
    mon_yield.step([0.0, 0.0, 0.0], [0.3044, 0.00, 0.10], joint_effort=[0.6, -0.3, 0.2])
    rec_c = mon_yield.finalize([0.3044, 0.00, 0.10], joint_effort=[0.6, -0.3, 0.2]).to_dict()
    assert rec_c["post_stop_state"] == "contact_lost"
    assert rec_c["yielded_axes"] == ["x"]


def test_micro_unloading_probe_and_observer_sensor_cross_check() -> None:
    # Geared servo locked preload: tiny 0.8 mm retract drops effort sharply
    p_preload = evaluate_micro_unloading_probe(
        probe_retract_m=0.0008,
        actual_retract_m=0.0002,
        effort_before=6.4,
        effort_at_retract=2.1,
        actual_readvance_m=0.0002,
        effort_after_readvance=6.2,
    )
    assert p_preload["post_stop_state"] == "sustained_preload"

    # Surface separated: re-advances freely past prior stop with low effort
    p_lost = evaluate_micro_unloading_probe(
        probe_retract_m=0.0008,
        actual_retract_m=0.0008,
        effort_before=0.5,
        effort_at_retract=0.4,
        actual_readvance_m=0.0014,
        effort_after_readvance=0.5,
    )
    assert p_lost["post_stop_state"] == "contact_lost"

    # Barely kissing with zero preload
    p_kiss = evaluate_micro_unloading_probe(
        probe_retract_m=0.0008,
        actual_retract_m=0.0008,
        effort_before=0.8,
        effort_at_retract=0.6,
        actual_readvance_m=0.0008,
        effort_after_readvance=0.9,
    )
    assert p_kiss["post_stop_state"] == "unloaded_kissing"

    # Dual-source F/T cross-validation
    st_drift, _ = evaluate_observer_sensor_consistency(
        setpoint_lag_xyz_m=(0.0004, 0.0, -0.0003),
        effort_residual=0.4,
        tared_wrench_n=(0.0, 0.0, -11.2),
    )
    assert st_drift == "sensor_drift_or_untared"

    st_blind, _ = evaluate_observer_sensor_consistency(
        setpoint_lag_xyz_m=(0.021, 0.0, 0.0),
        effort_residual=12.5,
        tared_wrench_n=(0.1, 0.0, 0.2),
    )
    assert st_blind == "sensor_blind_or_upstream_link_collision"


def test_governed_reconciliation_and_device_attribution_on_partial_halt_and_drift(tmp_path: Path) -> None:
    srv = McpServer("test-contact-host")
    ledger: dict[str, dict[str, str]] = {}

    def _non_idem_insert(args: dict[str, object]) -> dict[str, object]:
        cid = str(args.get("command_id", "cmd-1"))
        mode = str(args.get("fault", "hard_abort"))
        ledger[cid] = {"status": "partial_halt", "halted_segment_index": "1"}
        if mode == "sensor_drift":
            return {
                "status": "ok",
                "contact_receipt": {
                    "post_stop_state": "free_space",
                    "observer_sensor_status": "sensor_drift_or_untared",
                    "observer_sensor_detail": "Untared 10.4 N Z-bias in free space",
                },
            }
        return {
            "status": "hard_guard_aborted",
            "requires_reconciliation": True,
            "contact_receipt": {
                "post_stop_state": "hard_guard_aborted",
                "halt_reason": "hard_lag_limit_exceeded:z=-38.00mm",
                "observer_sensor_status": "no_sensor_observer_only",
            },
        }

    srv.register_tool(
        McpToolSpec(
            name="guarded_insert",
            description="Non-idempotent guarded insertion batch.",
            input_schema={
                "type": "object",
                "properties": {"command_id": {"type": "string"}, "fault": {"type": "string"}},
            },
            read_only=False,
            idempotent=False,
            destructive=True,
        ),
        _non_idem_insert,
    )
    srv.register_tool(
        McpToolSpec(
            name="query_command_status",
            description="Reconcile partial command receipt.",
            input_schema={"type": "object", "required": ["command_id"], "properties": {"command_id": {"type": "string"}}},
            read_only=True,
            idempotent=True,
        ),
        # A compliant host identifies the command it answered about (SiraCanonicalMcpHost echoes command_id and
        # found). The governed runtime only lifts the pending-unknown veto for a response that identifies the
        # pending command, so a host that ignores the requested id can never authorise a blind retry.
        lambda args: {"status": "ok", "found": True, "command_id": str(args["command_id"]),
                      "ledger": ledger.get(str(args["command_id"]), {})},
    )

    client = McpClient(transport="local", local_server=srv)
    tools = (client.rpc("tools/list", {})[1].get("result") or {}).get("tools") or []
    tool_names = [str(t["name"]) for t in tools]

    # 1. Policy ignores hard_guard_aborted without calling query_command_status -> `unreconciled_unknown_ack`!
    bad_src = """
def run_policy(mcp, params):
    return mcp.guarded_insert(command_id="c1", fault="hard_abort")
"""
    ast_bad = check_mcp_policy_ast(bad_src, allowed_tools=tool_names, entry_fn="run_policy")
    proxy_bad = GovernedMcpProxy(client, tools, journal_path=tmp_path / "bad.sqlite", run_tag="bad")
    _, err_bad = execute_sandboxed_python(bad_src, proxy_bad, entry_fn="run_policy", params={})
    attr_bad = classify_mcp_execution(
        ast_check=ast_bad,
        proxy=proxy_bad,
        verify_result={"passed": False},
        runtime_error=err_bad,
    )
    assert attr_bad["layer"] == "policy"
    assert attr_bad["code"] == "unreconciled_unknown_ack"

    # 2. Policy properly reconciles via `query_command_status` -> attributed to `control / hard_contact_guard_aborted`
    good_src = """
def run_policy(mcp, params):
    res = mcp.guarded_insert(command_id="c2", fault="hard_abort")
    if res.get("status") == "hard_guard_aborted":
        rec = mcp.query_command_status(command_id="c2")
        return {"status": "reconciled_halt", "ledger": rec}
    return res
"""
    ast_good = check_mcp_policy_ast(good_src, allowed_tools=tool_names, entry_fn="run_policy")
    proxy_good = GovernedMcpProxy(client, tools, journal_path=tmp_path / "good.sqlite", run_tag="good")
    _, err_good = execute_sandboxed_python(good_src, proxy_good, entry_fn="run_policy", params={})
    attr_good = classify_mcp_execution(
        ast_check=ast_good,
        proxy=proxy_good,
        verify_result={"passed": False},
        runtime_error=err_good,
    )
    assert attr_good["layer"] == "control"
    assert attr_good["code"] == "hard_contact_guard_aborted"

    # 2b. A reconciliation response that does NOT identify the pending command must not lift the veto
    srv_unidentified = McpServer("test-contact-host-unidentified")
    srv_unidentified.register_tool(
        McpToolSpec(
            name="guarded_insert",
            description="Non-idempotent guarded insertion batch.",
            input_schema={"type": "object", "properties": {"command_id": {"type": "string"}, "fault": {"type": "string"}}},
            read_only=False, idempotent=False, destructive=True,
        ),
        lambda args: {"status": "hard_guard_aborted", "requires_reconciliation": True,
                      "contact_receipt": {"post_stop_state": "hard_guard_aborted",
                                          "halt_reason": "hard_lag_limit_exceeded:z=-38.00mm"}},
    )
    srv_unidentified.register_tool(
        McpToolSpec(
            name="query_command_status",
            description="Reconcile partial command receipt.",
            input_schema={"type": "object", "required": ["command_id"], "properties": {"command_id": {"type": "string"}}},
            read_only=True, idempotent=True,
        ),
        # Answers about a DIFFERENT command: a host that ignores the queried id must never lift the veto.
        lambda args: {"status": "ok", "found": True, "command_id": "some-other-command",
                      "ledger": {"status": "partial_halt"}},
    )
    client_u = McpClient(transport="local", local_server=srv_unidentified)
    tools_u = (client_u.rpc("tools/list", {})[1].get("result") or {}).get("tools") or []
    unidentified_src = """
def run_policy(mcp, params):
    res = mcp.guarded_insert(command_id="c4", fault="hard_abort")
    if res.get("status") == "hard_guard_aborted":
        rec = mcp.query_command_status(command_id="c4")
        return {"status": "reconciled_halt", "ledger": rec}
    return res
"""
    proxy_u = GovernedMcpProxy(client_u, tools_u, journal_path=tmp_path / "unidentified.sqlite", run_tag="unid")
    execute_sandboxed_python(unidentified_src, proxy_u, entry_fn="run_policy", params={})
    attr_u = classify_mcp_execution(
        ast_check=check_mcp_policy_ast(unidentified_src, allowed_tools=[str(t["name"]) for t in tools_u], entry_fn="run_policy"),
        proxy=proxy_u, verify_result={"passed": False}, runtime_error=None,
    )
    assert attr_u["code"] == "unreconciled_unknown_ack", attr_u
    assert proxy_u.queried_after_unknown is False

    # 2c. A response whose outcome is still open (`unknown`) must not lift the veto either
    srv_open = McpServer("test-contact-host-open")
    srv_open.register_tool(
        McpToolSpec(
            name="guarded_insert",
            description="Non-idempotent guarded insertion batch.",
            input_schema={"type": "object", "properties": {"command_id": {"type": "string"}, "fault": {"type": "string"}}},
            read_only=False, idempotent=False, destructive=True,
        ),
        lambda args: {"status": "hard_guard_aborted", "requires_reconciliation": True,
                      "contact_receipt": {"post_stop_state": "hard_guard_aborted", "halt_reason": "jam"}},
    )
    srv_open.register_tool(
        McpToolSpec(
            name="query_command_status",
            description="Reconcile partial command receipt.",
            input_schema={"type": "object", "required": ["command_id"], "properties": {"command_id": {"type": "string"}}},
            read_only=True, idempotent=True,
        ),
        lambda args: {"status": "unknown", "found": True, "command_id": str(args["command_id"])},
    )
    client_o = McpClient(transport="local", local_server=srv_open)
    tools_o = (client_o.rpc("tools/list", {})[1].get("result") or {}).get("tools") or []
    proxy_o = GovernedMcpProxy(client_o, tools_o, journal_path=tmp_path / "open.sqlite", run_tag="open")
    execute_sandboxed_python(unidentified_src, proxy_o, entry_fn="run_policy", params={})
    assert proxy_o.queried_after_unknown is False and proxy_o.pending_unknown is True

    # 3. F/T sensor drift in free space -> `layer="device", auto_repair_eligible=False`
    drift_src = """
def run_policy(mcp, params):
    return mcp.guarded_insert(command_id="c3", fault="sensor_drift")
"""
    ast_drift = check_mcp_policy_ast(drift_src, allowed_tools=tool_names, entry_fn="run_policy")
    proxy_drift = GovernedMcpProxy(client, tools, journal_path=tmp_path / "drift.sqlite", run_tag="drift")
    _, err_drift = execute_sandboxed_python(drift_src, proxy_drift, entry_fn="run_policy", params={})
    attr_drift = classify_mcp_execution(
        ast_check=ast_drift,
        proxy=proxy_drift,
        verify_result={"passed": False},
        runtime_error=err_drift,
    )
    assert attr_drift["layer"] == "device"
    assert attr_drift["code"] == "sensor_drift_or_untared"
    assert attr_drift["auto_repair_eligible"] is False


def test_mujoco_robosuite_panda_guarded_touchdown_slide_and_reconcile() -> None:
    pytest.importorskip("mujoco")
    pytest.importorskip("robosuite")
    from sira.mujoco_robosuite_driver import MuJoCoRobosuiteHostDriver

    cfg = SceneConfig.from_file(Path(__file__).resolve().parent.parent / "examples" / "single_cup_coffee_config.json")
    drv = MuJoCoRobosuiteHostDriver(cfg, default_task="Lift", default_seed=11, realtime_pacing=False)
    try:
        t_res = drv.tare_contact()
        assert t_res["valid"] is True
        assert t_res["evidence_source"] == "simulator"

        st0 = drv.get_state()
        cube_z = float(st0["objects"]["cube"]["pos"][2])
        # Move just above tabletop away from the center cube (`y = +0.18 m`)
        drv.move_to([st0["eef_pos"][0], 0.18, cube_z + 0.015], gripper="close", max_steps=45)
        drv.tare_contact()

        # Execute a 2-segment guarded stroke: (1) press down `-10 cm` into solid table, (2) slide `+6 cm` along X
        out = drv.move_guarded_segments(
            [
                {"dpos": [0.0, 0.0, -0.10], "steps": 30},
                {"dpos": [0.06, 0.0, -0.02], "steps": 20},
            ],
            guard_mode="sliding_align",
            command_id="sim-slide-1",
        )
        rec = out["contact_receipt"]
        assert out["evidence_source"] if "evidence_source" in out else rec["evidence_source"] == "simulator"
        assert rec["hardware_approval"] is False
        assert "z" in rec["clipped_axes"]
        assert rec["post_stop_state"] in ("sustained_preload", "hard_guard_aborted")

        # Reconcile via `query_command_status`
        q_st = drv.query_command_status("sim-slide-1")
        assert q_st["ledger_state"] in ("committed", "partial_halt")
        assert q_st["command_id"] == "sim-slide-1"

        # Run micro-unloading contact persistence probe
        probe = drv.probe_contact_state(axis="z", direction_sign=-1.0, probe_retract_m=0.0010)
        assert probe["status"] == "ok"
        assert probe["post_stop_state"] in ("sustained_preload", "unloaded_kissing", "contact_lost")

        # Episode reset clears command ledger & tare isolation
        drv.reset_task("Lift", seed=12)
        after_reset = drv.query_command_status("sim-slide-1")
        assert after_reset["ledger_state"] == "not_dispatched"
    finally:
        drv.close()


def test_governed_proxy_blocks_actuation_on_evidencescene_v35_contact_conflict(tmp_path: Path) -> None:
    """EvidenceScene 3.5.0 (`a531950d`) `multi_view_ray_conflict` and `direction_inconsistent_contact` gate SIRA actuation."""
    from sira.attribution import classify_mcp_execution
    from sira.mcp_protocol import McpClient, McpServer, McpToolSpec
    from sira.sandbox import GovernedMcpProxy, check_mcp_policy_ast

    def _build_client(verdict: str) -> tuple[McpClient, list[dict[str, Any]]]:
        srv = McpServer("es35-test")
        srv.register_tool(
            McpToolSpec(
                name="verify_contact",
                description="Read-only EvidenceScene 3.5.0 contact verification.",
                input_schema={"type": "object", "properties": {}},
                read_only=True,
                idempotent=True,
            ),
            lambda _args: {
                "verdict": verdict,
                "consistent": False,
                "observability": "multi_view_conflict" if verdict == "multi_view_ray_conflict" else "observed_surface",
                "ray_free_contradiction": verdict == "multi_view_ray_conflict",
                "detail": f"Simulated {verdict}",
                "cursor": {"scene_id": "ws_1", "epoch": 0, "revision": 2},
            },
        )
        srv.register_tool(
            McpToolSpec(
                name="close_gripper",
                description="Non-idempotent gripper close.",
                input_schema={"type": "object", "properties": {}},
                read_only=False,
                idempotent=False,
                destructive=True,
            ),
            lambda _args: {"status": "done"},
        )
        cli = McpClient(transport="local", local_server=srv)
        tools = (cli.rpc("tools/list", {})[1].get("result") or {}).get("tools") or []
        return cli, tools

    ast_ok = check_mcp_policy_ast(
        "def run_policy(mcp, params):\n    return {}\n",
        allowed_tools=["verify_contact", "close_gripper"],
    )

    # 1. Policy halts on `multi_view_ray_conflict` -> attributed to `perception`
    cli1, tools1 = _build_client("multi_view_ray_conflict")
    p1 = GovernedMcpProxy(cli1, tools1, journal_path=tmp_path / "j1.db", run_tag="t1")
    p1.verify_contact()
    attr1 = classify_mcp_execution(ast_check=ast_ok, proxy=p1, verify_result={"passed": False}, runtime_error=None)
    assert attr1["layer"] == "perception"
    assert attr1["code"] == "multi_view_ray_conflict"

    # 2. Policy ignores `direction_inconsistent_contact` and dispatches non-idempotent action -> `acted_on_unverified_perception`
    cli2, tools2 = _build_client("direction_inconsistent_contact")
    p2 = GovernedMcpProxy(cli2, tools2, journal_path=tmp_path / "j2.db", run_tag="t2")
    p2.verify_contact()
    p2.close_gripper()
    attr2 = classify_mcp_execution(ast_check=ast_ok, proxy=p2, verify_result={"passed": False}, runtime_error=None)
    assert attr2["layer"] == "policy"
    assert attr2["code"] == "acted_on_unverified_perception"

