from __future__ import annotations

import json
from pathlib import Path

from benchmarks.iros_ablation_bench import (
    _build_blind_retry_policy,
    build_5seed_workstation_scenarios,
    summarize_archived_ablations_and_attribution,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_iros_ablation_archived_receipt_and_helpers() -> None:
    receipt_path = REPO_ROOT / "benchmarks" / "receipts" / "iros-ablation-attribution" / "ablation_attribution_report.json"
    assert receipt_path.is_file(), "Expected archived ablation_attribution_report.json receipt"
    data = json.loads(receipt_path.read_text(encoding="utf-8"))

    assert data["physical_robot_runs"] == 0
    assert data["hardware_approval"] is False
    assert data["online_llm_calls"] == 0
    assert set(data["evidence_sources"]) == {"simulator", "recorded_data"}

    ws = data["workstation_ablation_84"]["summary_by_arm"]
    assert ws["sira_full"]["passed"] > ws["no_journal"]["passed"]
    assert ws["sira_full"]["duplicate_non_idempotent"] == 0
    assert ws["blind_retry_no_reconcile"]["duplicate_non_idempotent"] > 0

    cmb = data["combo_multiseed_60"]["summary_by_arm"]
    assert cmb["sira_pipelined_journaled"]["passed"] == 60
    assert cmb["sira_pipelined_journaled"]["duplicate_non_idempotent_orders"] == 0
    assert cmb["sira_pipelined_journaled"]["throughput_orders_per_hour"] > cmb["no_pipelining_journaled"]["throughput_orders_per_hour"]

    hitl = data["hitl_distillation_ablation_20"]["summary_by_arm"]
    assert hitl["sira_zero_intervention_gate"]["passed"] == 20
    assert hitl["no_zero_intervention_gate"]["passed"] == 4

    replicates = build_5seed_workstation_scenarios()
    assert len(replicates) == 5 and all(len(r) == 16 for r in replicates)

    src_full = (REPO_ROOT / "benchmarks" / "receipts" / "goal-v3-simex-parity" / "sim2sim-stage2" / "policies" / "craft_full.py").read_text(encoding="utf-8")
    patched = _build_blind_retry_policy(src_full)
    assert ":retry" in patched

    summary = summarize_archived_ablations_and_attribution()
    assert summary["subprocess_crash_restart_69"]["complete_when_reconcilable"] == "45/45"
    assert summary["subprocess_crash_restart_69"]["fail_closed_when_ambiguous"] == "24/24"
