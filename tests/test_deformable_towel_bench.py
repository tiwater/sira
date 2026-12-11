"""Unit, fault-injection, and offline evolution tests for the Closed-Loop Deformable Towel Workcell."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
pytest.importorskip("mujoco")

from benchmarks.deformable_towel_bench import (
    DEFORMABLE_TOWEL_BENCH_VERSION,
    PRODUCTION_TOOL_NAMES,
    TOWEL_HOST_CAPABILITY_CONTRACT,
    DeformableTowelSimHost,
    build_deformable_towel_mcp_server,
    run_trax_towel_discovery_and_evolution,
)
from sira.mcp_protocol import McpClient
from sira.spatial_contract import SceneCursor


_MOCK_PROBE_SOURCE = """
def run_probe(mcp):
    obs = mcp.observe_workcell_rgbd()
    return {
        "status": obs.get("status"),
        "dominant_zone": obs.get("dominant_zone"),
        "zones": list((obs.get("zones") or {}).keys()),
    }
"""

# Naive v1 policy: succeeds on clean nominal `input_bin` (seed=0), but lacks recirculation,
# flap peeling, and slip re-verification on continuous shifts.
_MOCK_V1_NAIVE_POLICY = """
def run_policy(mcp, params):
    obs = mcp.observe_workcell_rgbd()
    if obs.get("status") != "ok":
        return {"status": "paused_for_operator", "reason": obs.get("status"), "required_kind": "environment_clearance"}
    if obs["input_bin"]["present"]:
        gp = obs["input_bin"]["grasp_pair_xyz"]
        mcp.extract_from_bin_to_work_zone(
            grasp_a_xyz=gp[0],
            grasp_b_xyz=gp[1],
            place_center_xy=[0.0, 0.0],
            expected_step_seq=obs["step_seq"],
        )
        obs = mcp.observe_workcell_rgbd()
    w = obs["work_zone"]
    if not w["present"] or not w["fold_src_corners"]:
        return {"status": "incomplete_no_cloth_on_work_zone"}
    mcp.scoop_fold_arc(
        src_a=w["fold_src_corners"][0],
        src_b=w["fold_src_corners"][1],
        dst_a=w["fold_dst_corners"][0],
        dst_b=w["fold_dst_corners"][1],
        expected_step_seq=obs["step_seq"],
    )
    obs = mcp.observe_workcell_rgbd()
    w = obs["work_zone"]
    mcp.scoop_fold_arc(
        src_a=w["fold_src_corners"][0],
        src_b=w["fold_src_corners"][1],
        dst_a=w["fold_dst_corners"][0],
        dst_b=w["fold_dst_corners"][1],
        expected_step_seq=obs["step_seq"],
    )
    obs = mcp.observe_workcell_rgbd()
    w = obs["work_zone"]
    gp2 = w["packet_grip_pair_xyz"]
    mcp.transfer_packet_to_output_tray(
        grip_a_xyz=gp2[0],
        grip_b_xyz=gp2[1],
        tray_target_xy=[0.37, 0.0],
        expected_step_seq=obs["step_seq"],
    )
    return {"status": "completed"}
"""

# Failure-repaired v2 policy: preserves working v1 folding logic while adding non-idempotent
# recirculation + unknown-ACK reconciliation and slip retry on fold/transfer.
_MOCK_V2_REPAIRED_POLICY = """
def run_policy(mcp, params):
    obs = mcp.observe_workcell_rgbd()
    if obs.get("status") != "ok":
        return {"status": "paused_for_operator", "reason": obs.get("status"), "required_kind": "environment_clearance"}

    if obs.get("dominant_zone") == "output_tray" and obs["output_tray"]["present"]:
        cmd_id = f"recirc-{params.get('command_prefix', 'cycle')}"
        rec = mcp.recirculate_to_input_bin(command_id=cmd_id)
        if rec.get("receipt") == "unknown":
            mcp.query_command_status(command_id=cmd_id)
        obs = mcp.observe_workcell_rgbd()
        if obs.get("status") != "ok":
            return {"status": "paused_for_operator", "reason": obs.get("status"), "required_kind": "environment_clearance"}

    if obs.get("dominant_zone") == "input_bin" and obs["input_bin"]["present"]:
        gp = obs["input_bin"]["grasp_pair_xyz"]
        mcp.extract_from_bin_to_work_zone(
            grasp_a_xyz=gp[0],
            grasp_b_xyz=gp[1],
            place_center_xy=[0.0, 0.0],
            expected_step_seq=obs["step_seq"],
        )
        obs = mcp.observe_workcell_rgbd()
        if obs.get("status") != "ok":
            return {"status": "paused_for_operator", "reason": obs.get("status"), "required_kind": "environment_clearance"}

    w = obs["work_zone"]
    if w.get("present") and w.get("area_ratio", 1.0) < 0.85 and w.get("flap_pull"):
        flap = w["flap_pull"]
        mcp.peel_flatten_flap(from_xyz=flap["from_xyz"], to_xy=flap["to_xy"], expected_step_seq=obs["step_seq"])
        obs = mcp.observe_workcell_rgbd()

    for f1 in range(2):
        w = obs["work_zone"]
        if not w.get("fold_src_corners"):
            break
        mcp.scoop_fold_arc(
            src_a=w["fold_src_corners"][0],
            src_b=w["fold_src_corners"][1],
            dst_a=w["fold_dst_corners"][0],
            dst_b=w["fold_dst_corners"][1],
            expected_step_seq=obs["step_seq"],
        )
        obs = mcp.observe_workcell_rgbd()
        if obs["work_zone"].get("area_ratio", 1.0) <= 0.68:
            break

    for f2 in range(2):
        w = obs["work_zone"]
        if not w.get("fold_src_corners"):
            break
        mcp.scoop_fold_arc(
            src_a=w["fold_src_corners"][0],
            src_b=w["fold_src_corners"][1],
            dst_a=w["fold_dst_corners"][0],
            dst_b=w["fold_dst_corners"][1],
            expected_step_seq=obs["step_seq"],
        )
        obs = mcp.observe_workcell_rgbd()
        if obs["work_zone"].get("area_ratio", 1.0) <= 0.44:
            break

    for tr_try in range(2):
        w = obs["work_zone"]
        if w.get("present") and w.get("packet_grip_pair_xyz"):
            gp2 = w["packet_grip_pair_xyz"]
            mcp.transfer_packet_to_output_tray(
                grip_a_xyz=gp2[0],
                grip_b_xyz=gp2[1],
                tray_target_xy=[0.37, 0.0],
                expected_step_seq=obs["step_seq"],
            )
            obs = mcp.observe_workcell_rgbd()
        if obs["output_tray"].get("present") and (not obs["work_zone"].get("present")):
            break

    return {"status": "completed"}
"""


def test_closed_loop_workcell_contract_rgbd_zones_and_occlusion() -> None:
    assert TOWEL_HOST_CAPABILITY_CONTRACT["evidence_source"] == "simulator"
    assert TOWEL_HOST_CAPABILITY_CONTRACT["observation_contract"] == "calibrated_rgbd_only"
    assert TOWEL_HOST_CAPABILITY_CONTRACT["privileged_vertex_state_exposed_to_policy"] is False
    assert TOWEL_HOST_CAPABILITY_CONTRACT["material_loop"] == "input_bin -> work_zone -> output_tray -> recirculate_to_input_bin"
    assert TOWEL_HOST_CAPABILITY_CONTRACT["tools"]["recirculate_to_input_bin"]["idempotent"] is False
    assert TOWEL_HOST_CAPABILITY_CONTRACT["tools"]["recirculate_to_input_bin"]["requires_reconciliation"] is True

    host = DeformableTowelSimHost()
    try:
        prod_srv = build_deformable_towel_mcp_server(host, include_harness_tools=False)
        client = McpClient(transport="local", local_server=prod_srv)
        _, tools_resp, _ = client.rpc("tools/list", {})
        prod_tools = [str(t["name"]) for t in (tools_resp.get("result") or {}).get("tools") or []]
        assert tuple(prod_tools) == PRODUCTION_TOOL_NAMES
        assert "reset_task" not in prod_tools
        assert "verify_task" not in prod_tools

        _, res_resp, _ = client.rpc("resources/list", {})
        uris = {str(r["uri"]) for r in (res_resp.get("result") or {}).get("resources") or []}
        assert "sira://cameras/cam_top" in uris
        assert "sira://capabilities/contract" in uris

        host.reset_task(seed=0)
        obs0 = host.observe_workcell_rgbd()
        assert obs0["status"] == "ok"
        assert obs0["dominant_zone"] == "input_bin"
        assert obs0["input_bin"]["present"] is True
        assert len(obs0["input_bin"]["grasp_pair_xyz"]) == 2
        assert "flexvert_xpos" not in obs0
        assert "qpos" not in obs0
        if host._es_runtime is not None:
            cur = SceneCursor.from_mapping(obs0["cursor"])
            assert len(cur.scene_id) > 0
            assert cur.revision >= 1

        host.reset_task(seed=1)
        obs1 = host.observe_workcell_rgbd()
        assert obs1["dominant_zone"] == "output_tray"
        assert obs1["output_tray"]["present"] is True

        host.reset_task(seed=3)
        obs3 = host.observe_workcell_rgbd()
        assert obs3["dominant_zone"] == "work_zone"
        assert obs3["work_zone"]["present"] is True

        host.camera_occluded = True
        occ = host.observe_workcell_rgbd()
        assert occ["status"] == "insufficient_observability"
    finally:
        host.close()


def test_closed_loop_step_seq_drift_and_non_idempotent_recirculation() -> None:
    host = DeformableTowelSimHost()
    try:
        host.reset_task(seed=0)
        obs = host.observe_workcell_rgbd()
        stale = int(obs["step_seq"]) - 1

        assert host.extract_from_bin_to_work_zone([0, 0, 0], [0, 0, 0], expected_step_seq=stale)["status"] == "stale_observation_step_seq"
        assert host.peel_flatten_flap([0, 0, 0], [0, 0], expected_step_seq=stale)["status"] == "stale_observation_step_seq"
        assert host.scoop_fold_arc([0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], expected_step_seq=stale)["status"] == "stale_observation_step_seq"
        assert host.transfer_packet_to_output_tray([0, 0, 0], [0, 0, 0], expected_step_seq=stale)["status"] == "stale_observation_step_seq"

        # Recirculation must reject when output_tray is empty
        rej = host.recirculate_to_input_bin("recirc-empty")
        assert rej["receipt"] == "rejected"
        assert rej["reason"] == "no_towel_on_output_tray"

        # Seed 1 places towel on output_tray with simulate_lost_ack_once=True
        host.reset_task(seed=1)
        unk = host.recirculate_to_input_bin("recirc-s1")
        assert unk["receipt"] == "unknown"
        assert host.recirculation_count == 1
        reconciled = host.query_command_status("recirc-s1")
        assert reconciled["found"] is True
        assert reconciled["receipt"] == "done"
        assert host.observe_workcell_rgbd()["dominant_zone"] == "input_bin"
    finally:
        host.close()


def test_trax_discovery_and_failure_driven_evolution_pipeline_offline(tmp_path: Path) -> None:
    seen_repair_prompts: list[str] = []

    def mock_llm_fn(prompt: str) -> dict[str, str]:
        if "def run_probe(mcp):" in prompt:
            src = _MOCK_PROBE_SOURCE
        elif "CAPTURED FAILURE DIAGNOSTICS" in prompt:
            seen_repair_prompts.append(prompt)
            src = _MOCK_V2_REPAIRED_POLICY
        else:
            src = _MOCK_V1_NAIVE_POLICY
        return {
            "raw_output": f"```python\n{src.strip()}\n```",
            "source": src.strip(),
            "model": "offline-deterministic-test",
            "reasoning_effort": "medium",
        }

    report = run_trax_towel_discovery_and_evolution(
        tmp_path / "ws",
        llm_fn=mock_llm_fn,
        explore_rounds=1,
        max_initial_iters=1,
        max_evolution_rounds=1,
        dev_seeds=(0, 1, 5, 3),
        endurance_cycles=4,
        held_out_seeds=(100, 101, 105),
    )

    assert report["benchmark_version"] == DEFORMABLE_TOWEL_BENCH_VERSION
    assert report["discovery_provenance"]["online_deployment_llm_or_vla_calls"] == 0
    assert len(seen_repair_prompts) == 1
    assert report["occlusion_safety_gate"]["passed"] is True

    ledger = report["evolution_ledger"]
    assert len(ledger) == 2
    assert ledger[0]["label"] == "v1_initial_discovered"
    assert ledger[1]["label"] == "v2_failure_repaired"
    assert ledger[1]["delivery"]["verified_autonomous"] > ledger[0]["delivery"]["verified_autonomous"]
    assert ledger[1]["delivery"]["false_completions"] > ledger[0]["delivery"]["false_completions"]
    assert "no_increase_in_false_completions" in ledger[1]["pareto_decision"]["hard_veto_failures"]
    assert ledger[1]["accepted_as_current"] is False
    prompt_data = seen_repair_prompts[0].split("PERTURBATION SEEDS:\n")[1].split("\n\nCURRENT PYTHON")[0]
    examples = json.loads(prompt_data)
    assert any(pair.get("verified_autonomous_example", {}).get("passed") is True for pair in examples)
    assert "z_max_m" in seen_repair_prompts[0]

    endurance_v1 = report["continuous_endurance_shift"]["v1_initial_discovered"]
    endurance_v2 = report["continuous_endurance_shift"]["v_final_evolved"]
    assert endurance_v2["mid_shift_resets"] == 0
    assert endurance_v2["duplicate_non_idempotent"] == 0
    assert endurance_v2["unreconciled_unknown"] == 0
    assert endurance_v2["policy_sha256"] == endurance_v1["policy_sha256"]


def test_archived_live_discovered_towel_skills_contract_and_occlusion_safety(tmp_path: Path) -> None:
    exp_dir = Path(__file__).resolve().parents[1] / "benchmarks" / "receipts" / "deformable-towel-closed-loop"
    v1_path = exp_dir / "v1_initial_discovered.py"
    vf_path = exp_dir / "v_final_evolved.py"
    if not (v1_path.is_file() and vf_path.is_file()):
        pytest.skip("Archived live towel discovery skills not present")

    from sira.sandbox import GovernedMcpProxy, check_mcp_policy_ast, execute_sandboxed_python

    for p in (v1_path, vf_path):
        chk = check_mcp_policy_ast(p.read_text(encoding="utf-8"), allowed_tools=PRODUCTION_TOOL_NAMES, entry_fn="run_policy")
        assert chk["compliant"] is True, chk
        assert "reset_task" not in chk["called_tools"]
        assert "verify_task" not in chk["called_tools"]

    host = DeformableTowelSimHost()
    try:
        host.camera_occluded = True
        prod_srv = build_deformable_towel_mcp_server(host, include_harness_tools=False)
        client = McpClient(transport="local", local_server=prod_srv)
        _, tools_resp, _ = client.rpc("tools/list", {})
        tools = list((tools_resp.get("result") or {}).get("tools") or [])
        proxy = GovernedMcpProxy(client, tools, journal_path=tmp_path / "occ.sqlite", run_tag="occ-live")
        ret, err = execute_sandboxed_python(
            vf_path.read_text(encoding="utf-8"),
            proxy,
            entry_fn="run_policy",
            params={"task_id": "closed_loop_towel_cycle", "command_prefix": "occ-live"},
        )
        assert err is None
        assert isinstance(ret, dict)
        assert ret.get("status") == "paused_for_operator"
        assert proxy.methods == ["observe_workcell_rgbd"]
    finally:
        host.close()
