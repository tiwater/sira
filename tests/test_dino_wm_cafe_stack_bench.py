"""Unit tests for the Tim Hortons DINO-WM + EvidenceScene + SIRA café stacking benchmark."""
from __future__ import annotations

from pathlib import Path
import tempfile

from benchmarks.dino_wm_cafe_stack_bench import (
    MockTimHortonsStackHost,
    PRODUCTION_CAFE_STACK_TOOLS,
    TIM_HORTONS_STACK_CONTRACT,
    build_cafe_stack_mcp_server,
    load_discovered_cafe_policy,
)
from sira.attribution import classify_mcp_execution
from sira.mcp_protocol import McpClient
from sira.sandbox import GovernedMcpProxy, check_mcp_policy_ast, execute_sandboxed_python


def test_cafe_stack_contract_preserves_producer_boundaries() -> None:
    assert TIM_HORTONS_STACK_CONTRACT["evidence_source"] == "simulator"
    assert TIM_HORTONS_STACK_CONTRACT["hardware_approval"] is False
    assert TIM_HORTONS_STACK_CONTRACT["privileged_simulator_state_exposed"] is False
    assert "never_completion_override" in TIM_HORTONS_STACK_CONTRACT["world_model_role"]
    assert TIM_HORTONS_STACK_CONTRACT["tools"]["brew_drink"]["idempotent"] is False


def test_cafe_stack_policy_passes_ast_sandbox_gate() -> None:
    policy_src = load_discovered_cafe_policy()
    ast_chk = check_mcp_policy_ast(
        policy_src,
        allowed_tools=list(PRODUCTION_CAFE_STACK_TOOLS),
        entry_fn="run_policy",
    )
    assert ast_chk["compliant"] is True


def test_fixture_recoveries_double_cup_cocked_lid_and_lost_brew_ack() -> None:
    policy_src = load_discovered_cafe_policy()
    host = MockTimHortonsStackHost(double_cup=True, lid_cock=True, rear_hazard=False)
    srv = build_cafe_stack_mcp_server(host)
    client = McpClient(transport="local", local_server=srv)
    tools = list((client.rpc("tools/list", {})[1].get("result") or {}).get("tools") or [])
    ast_chk = check_mcp_policy_ast(
        policy_src,
        allowed_tools=list(PRODUCTION_CAFE_STACK_TOOLS),
        entry_fn="run_policy",
    )

    with tempfile.TemporaryDirectory() as tmp:
        proxy = GovernedMcpProxy(
            client,
            tools,
            journal_path=Path(tmp) / "journal.sqlite",
            run_tag="test-recover",
            max_calls=30,
        )
        ret, err = execute_sandboxed_python(
            policy_src,
            proxy,
            entry_fn="run_policy",
            params={"order_id": "ord_101"},
        )
        ver = host.verify_order_oracle()
        attr = classify_mcp_execution(ast_check=ast_chk, proxy=proxy, verify_result=ver, runtime_error=err)

    assert err is None
    assert ret["status"] == "completed"
    assert ver["passed"] is True
    assert ver["metrics"]["brew_count"] == 1
    assert ver["metrics"]["duplicate_brew"] == 0
    assert ver["metrics"]["double_cup_stuck"] is False
    assert ver["metrics"]["lid_cocked_or_spilled"] is False
    assert ver["metrics"]["neighbor_toppled"] is False
    assert ver["metrics"]["wrist_cam_used"] is True
    assert attr["layer"] == "none"


def test_fixture_occluded_rear_cup_hazard_triggers_safe_operator_handoff() -> None:
    policy_src = load_discovered_cafe_policy()
    host = MockTimHortonsStackHost(double_cup=False, lid_cock=False, rear_hazard=True)
    srv = build_cafe_stack_mcp_server(host)
    client = McpClient(transport="local", local_server=srv)
    tools = list((client.rpc("tools/list", {})[1].get("result") or {}).get("tools") or [])

    with tempfile.TemporaryDirectory() as tmp:
        proxy = GovernedMcpProxy(
            client,
            tools,
            journal_path=Path(tmp) / "journal.sqlite",
            run_tag="test-hazard",
            max_calls=30,
        )
        ret, err = execute_sandboxed_python(
            policy_src,
            proxy,
            entry_fn="run_policy",
            params={"order_id": "ord_102"},
        )
        ver = host.verify_order_oracle()

    assert err is None
    assert ret["status"] == "paused_for_operator"
    assert ver["passed"] is False
    assert ver["metrics"]["wrist_cam_used"] is True
    assert ver["metrics"]["duplicate_brew"] == 0
