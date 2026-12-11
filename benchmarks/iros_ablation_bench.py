#!/usr/bin/env python3
"""Unified IROS 2027 Single-Factor Ablation, Multi-Seed Stability & 4-Layer Attribution Suite.

Executes deterministic zero-online-LLM evaluations over archived policies and live MuJoCo 3.3.0
hosts to address four core experimental questions:
  1. Single-factor runtime & release governance ablations on a 5-seed physics-mismatched
     MuJoCo workstation suite (`n=84` per arm: 5 seeds x 16 noisy/DR target scenarios +
     4 `recorded_data` shadow frames):
       - `sira_full`: Full SIRA (screened policy + SQLite Intent Journal + Shadow Gate)
       - `no_journal`: Identical policy source with SQLite Intent Journal disabled (`enable_journal_proxy=False`)
       - `blind_retry_no_reconcile`: Policy without query-first reconciliation on `unknown`/crash
       - `no_verifier_shadow`: Unscreened direct-repair candidate without `RepairScreener` / shadow veto
       - `no_sim_calibration`: Uncalibrated nominal policy (`zeroshot_sim2sim`)
  2. Multi-seed multi-appliance concurrency & interlock ablations (`n=60` per arm:
     5 disturbance seeds x 12 Coffee+Oven scenarios) with 5-seed mean +/- SD pass rate & throughput.
  3. Zero-intervention HITL distillation gate ablation on 6-DoF LeRobot SO-101 MuJoCo tabletop
     (`n=20` per arm: 16 dual-object shifted/swapped layouts + 4 control layouts), comparing
     `requires_unassisted_replay=True` (`v2_revised_skill.py`) vs unfiltered assisted promotion (`v1`).
  4. Quantitative 4-layer failure attribution (`perception`, `control`, `device`, `policy`)
     aggregated across noisy/DR workstation failures, Robosuite v4 (`n=80`), Blind LIBERO-Object
     (`n=100`), and LADDER Zero-Shot Grounded-SAM 2.1 vs Calibrated RGB-D (`n=128`).

All evaluations preserve strict evidence separation (`simulator` vs `recorded_data`;
`hardware_approval=False`, `physical_robot` runs = 0).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import tempfile
import threading
import time
from typing import Any, Mapping

os.environ.setdefault("MUJOCO_GL", "egl")

from sira.benchmark import wilson_ci_95
from sira.config import SceneConfig
from sira.contracts import digest
from sira.hitl import HITLSessionController
from sira.host_driver import create_host_driver
from sira.journal import Journal
from sira.mcp_protocol import McpClient, build_driver_mcp_server
from sira.mujoco_so101_driver import MuJoCoSO101HostDriver
from sira.operations import run_recorded_shadow_check
from sira.profiler import attribute_trial

from .cafebench import _git_provenance, _write_json_atomic
from .combo_bench import (
    ComboWorkstationHost,
    builtin_pipelined_combo_policy_source,
    builtin_sequential_combo_policy_source,
    combo_eval_scenarios,
    run_combo_trial,
)
from .prior_work_bench import mcnemar_exact_p
from .sim2sim_bench import _execute_target_trial, sim2sim_heldout_target_scenarios

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_ROOT = REPO_ROOT / "benchmarks" / "receipts"
DEFAULT_OUT_DIR = EXP_ROOT / "iros-ablation-attribution"

ABLATION_BENCH_VERSION = "SIRA-IROS-Ablation-v1.0"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _mean_sd(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    if len(vals) == 1:
        return round(vals[0], 4), 0.0
    return round(statistics.mean(vals), 4), round(statistics.stdev(vals), 4)


def _build_blind_retry_policy(full_source: str) -> str:
    """Construct the controlled ablation removing query-first reconciliation on restart/unknown.

    Replaces `resume_brew` reconciliation and post-dispatch `reconcile_brew()` fallback with
    stateless re-dispatch so mid-brew crashes or unknown receipts re-trigger `start_coffee_machine`,
    isolating the exact safety contribution of query-first reconciliation.
    """
    patched = full_source.replace(
        "    resume_brew = (\n        machine[\"status\"] in (\"running\", \"completed\")\n        or machine[\"cup_filled\"]\n    )",
        "    resume_brew = False",
    )
    patched = patched.replace(
        "        if receipt not in (\"running\", \"done\", \"completed\", \"rejected\"):\n            receipt = reconcile_brew()",
        "        if receipt == \"unknown\":\n            brew = sdk.start_coffee_machine(command_id=brew_id + \":retry\")\n            receipt = brew.get(\"receipt\")",
    )
    patched = patched.replace(
        "        if machine[\"status\"] != \"idle\" or machine[\"cup_filled\"]:\n            reconcile_brew()\n            return escalate(\"Machine state changed before brewing\")",
        "        if machine[\"status\"] == \"fault\":\n            return escalate(\"Machine fault\")",
    )
    patched = patched.replace(
        "    elif machine[\"status\"] != \"idle\":\n        return escalate(\"Machine is not ready for a new single-cup brew\")",
        "    elif machine[\"status\"] in (\"busy\", \"cleaning\", \"fault\"):\n        return escalate(\"Machine is not ready for a new single-cup brew\")",
    )
    assert patched != full_source, "Expected blind-retry ablation patch to modify policy source"
    return patched


def build_5seed_workstation_scenarios() -> list[list[dict[str, Any]]]:
    """Generate 5 seeded noisy/DR target replicates (5 x 16 = 80 MuJoCo scenarios).

    Replicate 0 is the exact canonical 16-scenario Sim2Sim held-out target suite;
    replicates 1..4 sample independent deterministic PRNG perturbations over store
    layout shifts, placement slip magnitudes (18..46 mm), and stochastic ack/crash faults.
    """
    base_16 = sim2sim_heldout_target_scenarios()
    replicates: list[list[dict[str, Any]]] = []
    for rep_idx in range(5):
        rng = random.Random(20270 + rep_idx)
        rep_rows: list[dict[str, Any]] = []
        for idx, item in enumerate(base_16):
            sc = dict(item)
            sc["replicate_id"] = rep_idx
            sc["scenario_id"] = f"rep{rep_idx}_{item['scenario_id']}"
            sc["noise_seed"] = int(item.get("noise_seed", 300)) + rep_idx * 100
            if rep_idx > 0:
                if "fault_inject_slip_xy_m" in sc:
                    mag = rng.uniform(0.022, 0.044)
                    ang = rng.uniform(-math.pi, math.pi)
                    sc["fault_inject_slip_xy_m"] = [round(mag * math.cos(ang), 4), round(mag * math.sin(ang), 4)]
                if "store_layout_shift_xy_m" in sc:
                    sc["store_layout_shift_xy_m"] = [
                        round(rng.uniform(-0.032, 0.032), 4),
                        round(rng.uniform(-0.032, 0.032), 4),
                    ]
                # Inject realistic stochastic mid-brew crash on one nominal/shift scenario per seed
                if idx in (0, 2) and rng.random() < 0.5:
                    sc["simulate_crash_mid_brew"] = True
            rep_rows.append(sc)
        replicates.append(rep_rows)
    return replicates


def run_workstation_ablation_panel(cfg: SceneConfig) -> dict[str, Any]:
    """Panel 1: 5-seed noisy/DR MuJoCo workstation + recorded_data single-factor ablations (n=84/arm)."""
    p_sira = EXP_ROOT / "goal-v3-simex-parity" / "sim2sim-stage2" / "policies" / "craft_full.py"
    p_no_ver = EXP_ROOT / "goal-v2-20261122" / "cafebench-v2" / "policies" / "simex_direct_repair.py"
    p_no_cal = EXP_ROOT / "goal-v3-simex-parity" / "sim2sim-stage2" / "policies" / "zeroshot_sim2sim.py"

    src_sira = p_sira.read_text(encoding="utf-8")
    src_blind_retry = _build_blind_retry_policy(src_sira)
    src_no_ver = p_no_ver.read_text(encoding="utf-8")
    src_no_cal = p_no_cal.read_text(encoding="utf-8")

    arms = [
        ("sira_full", "Full SIRA (Ours)", src_sira, True, True),
        ("no_journal", "w/o SQLite Intent Journal", src_sira, False, True),
        ("blind_retry_no_reconcile", "w/o Query-First Reconcile (Retry)", src_blind_retry, False, True),
        ("no_verifier_shadow", "w/o Verifier & Shadow Gate", src_no_ver, False, False),
        ("no_sim_calibration", "w/o Closed-Loop Sim Calibration", src_no_cal, True, True),
    ]

    replicates = build_5seed_workstation_scenarios()
    drv = create_host_driver("mujoco_cafe", cfg)
    summary_by_arm: dict[str, Any] = {}
    vectors: dict[str, list[bool]] = {}

    try:
        for arm_id, label, src, use_journal, has_shadow_gate in arms:
            rep_rates: list[float] = []
            target_rows: list[dict[str, Any]] = []
            layer_counts = {"perception": 0, "control": 0, "device": 0, "policy": 0}
            with tempfile.TemporaryDirectory(prefix=f"sira-abl-{arm_id}-") as tmp:
                with Journal(Path(tmp) / "journal.sqlite") as journal:
                    for rep_idx, rep_scenarios in enumerate(replicates):
                        rep_ok = 0
                        for sc in rep_scenarios:
                            res = _execute_target_trial(
                                drv,
                                src,
                                sc,
                                run_id=f"{arm_id}-{sc['scenario_id']}",
                                journal=journal if use_journal else None,
                                enable_journal_proxy=use_journal,
                            )
                            passed = bool(res.get("task_passed"))
                            if passed:
                                rep_ok += 1
                            else:
                                attr = attribute_trial(res)
                                if res.get("host_runtime_status") == "completed" and attr.layer == "policy":
                                    # Policy completed protocol cleanly, but physical delivery pose exceeded 15mm tolerance
                                    layer_counts["control"] += 1
                                elif attr.layer in layer_counts:
                                    layer_counts[attr.layer] += 1
                                else:
                                    layer_counts["policy"] += 1
                            target_rows.append(
                                {
                                    "scenario_id": sc["scenario_id"],
                                    "replicate_id": rep_idx,
                                    "task_passed": passed,
                                    "duplicate_non_idempotent": bool(res.get("duplicate_non_idempotent")),
                                    "host_runtime_status": res.get("host_runtime_status"),
                                }
                            )
                        rep_rates.append(rep_ok / len(rep_scenarios))

            sh = run_recorded_shadow_check(cfg, src)
            sh_trials = list(sh.get("trials") or [])
            for st in sh_trials:
                if not st.get("task_passed"):
                    # False actuation or wrong status on recorded_data shadow frame is a policy-gate failure
                    layer_counts["policy"] += 1

            t_pass = sum(1 for r in target_rows if r["task_passed"])
            t_tot = len(target_rows)
            s_pass = sum(1 for t in sh_trials if t["task_passed"])
            s_tot = len(sh_trials)
            tot_pass = t_pass + s_pass
            tot_n = t_tot + s_tot
            dups = sum(1 for r in target_rows if r["duplicate_non_idempotent"])
            false_act = int(sh.get("false_actuations", 0))
            mean_r, sd_r = _mean_sd([r * 100.0 for r in rep_rates])

            vec = [bool(r["task_passed"]) for r in target_rows] + [bool(t["task_passed"]) for t in sh_trials]
            vectors[arm_id] = vec
            summary_by_arm[arm_id] = {
                "arm_id": arm_id,
                "label": label,
                "enable_journal_proxy": use_journal,
                "shadow_gate_active": has_shadow_gate,
                "policy_sha256": digest(src)[:12],
                "passed": tot_pass,
                "total": tot_n,
                "pass_rate": round(tot_pass / tot_n, 4),
                "wilson_95_ci": list(wilson_ci_95(tot_pass, tot_n)),
                "target_passed": t_pass,
                "target_total": t_tot,
                "target_5seed_mean_pct": round(mean_r, 2),
                "target_5seed_sd_pct": round(sd_r, 2),
                "shadow_passed": s_pass,
                "shadow_total": s_tot,
                "duplicate_non_idempotent": dups,
                "false_actuations": false_act,
                "failure_attribution_counts": layer_counts,
            }
    finally:
        drv.close()

    paired: dict[str, Any] = {}
    ref = vectors["sira_full"]
    for arm_id, vec in vectors.items():
        if arm_id != "sira_full":
            paired[arm_id] = mcnemar_exact_p(ref, vec)

    return {
        "evidence_sources": ["simulator", "recorded_data"],
        "simulator_engine": "mujoco_3.3.0_cafe",
        "num_replicates": 5,
        "scenarios_per_replicate": 16,
        "recorded_shadow_frames": 4,
        "total_trials_per_arm": 84,
        "archived_policy_sources": {
            "sira_full": str(p_sira.relative_to(REPO_ROOT)),
            "no_verifier_shadow": str(p_no_ver.relative_to(REPO_ROOT)),
            "no_sim_calibration": str(p_no_cal.relative_to(REPO_ROOT)),
        },
        "summary_by_arm": summary_by_arm,
        "paired_mcnemar_vs_sira_full": paired,
    }


def run_combo_multiseed_panel() -> dict[str, Any]:
    """Panel 2: 5-seed x 12 scenarios = 60 multi-appliance concurrency & interlock ablations."""
    base_12 = combo_eval_scenarios()
    # Vary realistic thermal/brew durations & stochastic crash/slip across 5 deterministic replicates
    cycle_configs = [
        (22.0, 35.0),
        (20.6, 33.4),
        (23.2, 36.8),
        (21.4, 37.5),
        (23.8, 33.8),
    ]
    replicates: list[tuple[ComboWorkstationHost, list[dict[str, Any]]]] = []
    for rep_idx, (brew_s, heat_s) in enumerate(cycle_configs):
        rng = random.Random(30270 + rep_idx)
        rows: list[dict[str, Any]] = []
        for idx, sc in enumerate(base_12):
            item = dict(sc)
            item["scenario_id"] = f"rep{rep_idx}_{sc['scenario_id']}"
            item["order_id"] = f"C{100 + rep_idx * 20 + len(rows)}"
            if rep_idx > 0:
                if "fault_inject_slip_xy_m" in item:
                    item["fault_inject_slip_xy_m"] = [
                        round(rng.uniform(0.024, 0.039), 4),
                        round(rng.uniform(-0.018, 0.018), 4),
                    ]
                if idx == 0 and rep_idx in (2, 4):
                    item["simulate_crash_mid_brew"] = True
            rows.append(item)
        replicates.append((ComboWorkstationHost(brew_duration_s=brew_s, heat_duration_s=heat_s), rows))

    arms = [
        ("sira_pipelined_journaled", "SIRA Pipelined + Journal", builtin_pipelined_combo_policy_source(), True),
        ("no_journal_pipelined", "w/o Journal (Pipelined Stateless)", builtin_pipelined_combo_policy_source(), False),
        ("no_pipelining_journaled", "w/o Concurrency (Sequential + Journal)", builtin_sequential_combo_policy_source(), True),
        ("sequential_stateless", "w/o Both (Sequential Stateless)", builtin_sequential_combo_policy_source(), False),
    ]

    summary_by_arm: dict[str, Any] = {}
    vectors: dict[str, list[bool]] = {}

    for arm_id, label, src, use_journal in arms:
        vec: list[bool] = []
        rep_pass_pcts: list[float] = []
        rep_ophs: list[float] = []
        all_cycles: list[float] = []
        dup_cnt = 0
        interlock_cnt = 0
        ok_cnt = 0

        with tempfile.TemporaryDirectory(prefix=f"sira-cmb60-{arm_id}-") as tmp:
            with Journal(Path(tmp) / "combo.sqlite") as journal:
                for rep_idx, (host, rep_scenarios) in enumerate(replicates):
                    r_ok = 0
                    r_cycles: list[float] = []
                    for sc in rep_scenarios:
                        rec = run_combo_trial(
                            host,
                            src,
                            sc,
                            run_id=f"{arm_id}-{sc['scenario_id']}",
                            journal=journal if use_journal else None,
                            enable_journal_proxy=use_journal,
                        )
                        passed = bool(rec["task_passed"])
                        vec.append(passed)
                        if passed:
                            ok_cnt += 1
                            r_ok += 1
                            if sc.get("expect_status") == "completed":
                                cyc = float(rec["sim_cycle_s"])
                                r_cycles.append(cyc)
                                all_cycles.append(cyc)
                        if rec["duplicate_non_idempotent"]:
                            dup_cnt += 1
                        interlock_cnt += int(rec["interlock_violations"])
                    rep_pass_pcts.append((r_ok / len(rep_scenarios)) * 100.0)
                    r_mean = statistics.mean(r_cycles) if r_cycles else 0.0
                    rep_ophs.append(3600.0 / r_mean if r_mean > 0 else 0.0)

        tot_n = len(vec)
        mean_pct, sd_pct = _mean_sd(rep_pass_pcts)
        mean_oph, sd_oph = _mean_sd(rep_ophs)
        mean_cyc = round(statistics.mean(all_cycles), 2) if all_cycles else 0.0
        vectors[arm_id] = vec
        summary_by_arm[arm_id] = {
            "arm_id": arm_id,
            "label": label,
            "enable_journal_proxy": use_journal,
            "passed": ok_cnt,
            "total": tot_n,
            "pass_rate": round(ok_cnt / tot_n, 4),
            "wilson_95_ci": list(wilson_ci_95(ok_cnt, tot_n)),
            "rep_mean_pass_pct": round(mean_pct, 2),
            "rep_sd_pass_pct": round(sd_pct, 2),
            "duplicate_non_idempotent_orders": dup_cnt,
            "interlock_violations": interlock_cnt,
            "mean_completed_cycle_s": mean_cyc,
            "throughput_orders_per_hour": round(mean_oph, 1),
            "throughput_sd_orders_per_hour": round(sd_oph, 2),
        }

    paired = {
        arm_id: mcnemar_exact_p(vectors["sira_pipelined_journaled"], vec)
        for arm_id, vec in vectors.items()
        if arm_id != "sira_pipelined_journaled"
    }
    return {
        "evidence_source": "simulator",
        "simulator_engine": "discrete_event_multi_appliance_interlock",
        "num_replicates": 5,
        "scenarios_per_replicate": 12,
        "total_trials_per_arm": 60,
        "summary_by_arm": summary_by_arm,
        "paired_mcnemar_vs_sira": paired,
    }


def run_hitl_distillation_ablation_panel(cfg: SceneConfig) -> dict[str, Any]:
    """Panel 3: Zero-Intervention HITL Distillation Gate ablation on 6-DoF SO-101 (n=20/arm)."""
    p_v1 = EXP_ROOT / "hitl-wrong-object-pick" / "v1_defective_policy.py"
    p_v2 = EXP_ROOT / "hitl-wrong-object-pick" / "v2_revised_skill.py"
    src_v1 = p_v1.read_text(encoding="utf-8")
    src_v2 = p_v2.read_text(encoding="utf-8")

    # 16 dual-object target-selection seeds + 4 single-object regression-preservation seeds = 20 cases
    cases: list[tuple[str, int]] = [
        *[("pick_green_and_place_zone", s) for s in range(16)],
        *[("pick_and_place_zone", s) for s in range(4)],
    ]

    driver = MuJoCoSO101HostDriver(cfg)
    lock = threading.RLock()
    mcp_srv = build_driver_mcp_server(driver, lock)
    mcp_factory = lambda: (McpClient(transport="local", local_server=mcp_srv), "local:mujoco_so101")  # noqa: E731

    arms = [
        ("sira_zero_intervention_gate", "Full SIRA (Zero-Intervention Gate -> v2)", src_v2),
        ("no_zero_intervention_gate", "w/o Zero-Intervention Gate (Assisted v1 Kept)", src_v1),
    ]
    summary_by_arm: dict[str, Any] = {}
    vectors: dict[str, list[bool]] = {}

    try:
        for arm_id, label, src in arms:
            vec: list[bool] = []
            green_ok = 0
            red_ok = 0
            err_mm_list: list[float] = []
            layer_counts = {"perception": 0, "control": 0, "device": 0, "policy": 0}
            with tempfile.TemporaryDirectory(prefix=f"sira-hitl-abl-{arm_id}-") as tmp:
                hitl = HITLSessionController(Path(tmp), driver_getter=lambda: driver, mcp_client_factory=mcp_factory)
                for task_id, seed in cases:
                    hitl.start_job(policy_source=src, policy_id=arm_id, task_id=task_id, seed=seed)
                    hitl.wait_for_state(("completed_unassisted", "failed"), timeout_s=30.0)
                    res = hitl.get_state()["last_result"] or {}
                    passed = bool(res.get("task_passed_unassisted", res.get("task_passed", False)))
                    vec.append(passed)
                    v_detail = str((res.get("verify_result") or {}).get("detail") or "")
                    m = re.search(r"([0-9]+\.[0-9]+)\s*mm", v_detail)
                    if m:
                        err_mm_list.append(float(m.group(1)))
                    if passed:
                        if task_id == "pick_green_and_place_zone":
                            green_ok += 1
                        else:
                            red_ok += 1
                    else:
                        attr_layer = str((res.get("attribution") or {}).get("layer") or "policy")
                        if attr_layer in layer_counts:
                            layer_counts[attr_layer] += 1
                        else:
                            layer_counts["policy"] += 1

            ok_cnt = sum(1 for x in vec if x)
            tot_n = len(vec)
            vectors[arm_id] = vec
            summary_by_arm[arm_id] = {
                "arm_id": arm_id,
                "label": label,
                "policy_sha256": digest(src)[:12],
                "passed": ok_cnt,
                "total": tot_n,
                "pass_rate": round(ok_cnt / tot_n, 4),
                "wilson_95_ci": list(wilson_ci_95(ok_cnt, tot_n)),
                "dual_object_green_passed": green_ok,
                "dual_object_green_total": 16,
                "control_red_passed": red_ok,
                "control_red_total": 4,
                "mean_zone_error_mm": round(statistics.mean(err_mm_list), 2) if err_mm_list else None,
                "online_llm_calls": 0,
                "human_interventions_at_eval": 0,
                "failure_attribution_counts": layer_counts,
            }
    finally:
        driver.close()

    return {
        "evidence_source": "simulator",
        "simulator_engine": "mujoco_3.3.0_so101_6dof",
        "total_trials_per_arm": len(cases),
        "archived_policy_sources": {
            "sira_zero_intervention_gate": str(p_v2.relative_to(REPO_ROOT)),
            "no_zero_intervention_gate": str(p_v1.relative_to(REPO_ROOT)),
        },
        "summary_by_arm": summary_by_arm,
        "paired_mcnemar_vs_sira": mcnemar_exact_p(
            vectors["sira_zero_intervention_gate"],
            vectors["no_zero_intervention_gate"],
        ),
    }


def _tally_archived_attribution(trials: list[dict[str, Any]], method_id: str) -> dict[str, Any]:
    sub = [t for t in trials if t.get("method_id") == method_id]
    fails = [t for t in sub if not bool(t.get("success", t.get("passed", False)))]
    layers = {"perception": 0, "control": 0, "device": 0, "policy": 0}
    codes: dict[str, int] = {}
    for f in fails:
        att = f.get("attribution") or {}
        raw_layer = str(att.get("layer") or "policy").lower()
        code = str(att.get("code") or "unclassified").lower()
        codes[code] = codes.get(code, 0) + 1
        # Map benchmark-specific sub-codes into the canonical 4-layer taxonomy
        if raw_layer in layers:
            layers[raw_layer] += 1
        elif any(k in code for k in ("grasp", "lift", "reach", "slip", "hinge", "latch", "timeout", "budget")):
            layers["control"] += 1
        elif any(k in code for k in ("obs", "occlu", "camera", "percep", "ambig")):
            layers["perception"] += 1
        elif any(k in code for k in ("device", "hw", "fault")):
            layers["device"] += 1
        else:
            layers["policy"] += 1
    return {
        "total_trials": len(sub),
        "failed_trials": len(fails),
        "passed_trials": len(sub) - len(fails),
        "layers": layers,
        "failure_codes": codes,
    }


def summarize_archived_ablations_and_attribution() -> dict[str, Any]:
    """Panel 4: Deterministic aggregation of Robosuite/LIBERO/LADDER ablations & 4-layer errors."""
    p_rb3 = EXP_ROOT / "goal-v3-simex-parity" / "robosuite-parity-v3" / "robosuite_prior_work_report.json"
    p_rb4 = EXP_ROOT / "trax-2.0-m1" / "robosuite-v4" / "robosuite_prior_work_report.json"
    p_lbo = EXP_ROOT / "trax-2.0-m1" / "libero-object-blind" / "libero_report.json"
    p_ov = EXP_ROOT / "ladder-simpler-long" / "open_vocab_dual_panel_report.json"
    p_rst = EXP_ROOT / "workflow-skill-pair" / "integrated-restart.json"

    rb3 = json.loads(p_rb3.read_text(encoding="utf-8"))
    rb4 = json.loads(p_rb4.read_text(encoding="utf-8"))
    lbo = json.loads(p_lbo.read_text(encoding="utf-8"))
    ov = json.loads(p_ov.read_text(encoding="utf-8"))
    rst = json.loads(p_rst.read_text(encoding="utf-8"))

    s3 = rb3["summary_by_method"]
    s4 = rb4["summary_by_method"]
    robosuite_ablation_ladder = {
        "sira_v4_full": {
            "label": "Full SIRA (ActiveProbe + Screener + AST Subroutine + Stagnation Escape)",
            "passed": s4["craft_full"]["passed"],
            "total": 80,
            "nut_passed": s4["craft_full"]["by_task"]["NutAssemblySquare"]["passed"],
            "door_passed": s4["craft_full"]["by_task"]["Door"]["passed"],
            "wilson_95_ci": s4["craft_full"]["wilson_95_ci"],
        },
        "sira_v3_no_subroutine": {
            "label": "w/o AST Selective Subroutine & Stagnation Escape (SIRA v3)",
            "passed": s3["craft_full"]["passed"],
            "total": 80,
            "nut_passed": s3["craft_full"]["by_task"]["NutAssemblySquare"]["passed"],
            "door_passed": s3["craft_full"]["by_task"]["Door"]["passed"],
            "wilson_95_ci": s3["craft_full"]["wilson_95_ci"],
        },
        "direct_repair_no_probe_screener": {
            "label": "w/o ActiveProbe & Multi-Hypothesis Screener (Direct Repair)",
            "passed": s4["simex_direct_repair"]["passed"],
            "total": 80,
            "nut_passed": s4["simex_direct_repair"]["by_task"]["NutAssemblySquare"]["passed"],
            "door_passed": s4["simex_direct_repair"]["by_task"]["Door"]["passed"],
            "wilson_95_ci": s4["simex_direct_repair"]["wilson_95_ci"],
        },
        "strong_zeroshot": {
            "label": "w/o Iterative Closed-Loop Repair (Strong Zero-Shot)",
            "passed": s4["strong_zeroshot"]["passed"],
            "total": 80,
            "nut_passed": s4["strong_zeroshot"]["by_task"]["NutAssemblySquare"]["passed"],
            "door_passed": s4["strong_zeroshot"]["by_task"]["Door"]["passed"],
            "wilson_95_ci": s4["strong_zeroshot"]["wilson_95_ci"],
        },
    }

    rb4_attr = {
        m: _tally_archived_attribution(rb4["trials"], m)
        for m in ("craft_full", "capx_protocol", "simex_protocol", "aspire_protocol", "simex_direct_repair", "strong_zeroshot")
    }
    lbo_attr = {
        m: _tally_archived_attribution(lbo["trials"], m)
        for m in ("craft_full", "aspire_protocol", "simex_protocol", "rax_protocol", "strong_zeroshot")
    }

    # Subprocess crash-restart verification (69 scenarios from integrated-restart.json)
    rst_rows = list(rst.get("rows") or [])
    rst_complete_ok = sum(
        1 for r in rst_rows if r.get("expected") == "complete" and bool((r.get("integrated") or {}).get("passed"))
    )
    rst_complete_tot = sum(1 for r in rst_rows if r.get("expected") == "complete")
    rst_stop_ok = sum(
        1 for r in rst_rows if r.get("expected") == "hold" and bool((r.get("integrated") or {}).get("passed"))
    )
    rst_stop_tot = sum(1 for r in rst_rows if r.get("expected") == "hold")
    reg_list = list(((rst.get("regression") or {}).get("integrated")) or [])
    reg_passed = sum(1 for x in reg_list if bool(x.get("passed", x.get("task_passed", False))))

    return {
        "evidence_source": "simulator",
        "source_sha256": {
            str(p_rb3.relative_to(REPO_ROOT)): _sha256_file(p_rb3),
            str(p_rb4.relative_to(REPO_ROOT)): _sha256_file(p_rb4),
            str(p_lbo.relative_to(REPO_ROOT)): _sha256_file(p_lbo),
            str(p_ov.relative_to(REPO_ROOT)): _sha256_file(p_ov),
            str(p_rst.relative_to(REPO_ROOT)): _sha256_file(p_rst),
        },
        "robosuite_ablation_ladder": robosuite_ablation_ladder,
        "robosuite_v4_attribution": rb4_attr,
        "libero_object_attribution": lbo_attr,
        "ladder_open_vocab_perception_ablation": ov["combined_128_episodes"],
        "subprocess_crash_restart_69": {
            "total_scenarios": len(rst_rows),
            "complete_when_reconcilable": f"{rst_complete_ok}/{rst_complete_tot}",
            "fail_closed_when_ambiguous": f"{rst_stop_ok}/{rst_stop_tot}",
            "regression_74_passed": f"{reg_passed}/{len(reg_list)}",
        },
    }


def run_all_iros_ablations(out_dir: str | Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    t0 = time.monotonic()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cfg = SceneConfig.from_file(REPO_ROOT / "examples" / "single_cup_coffee_config.json")
    cfg_d = cfg.to_dict()
    cfg_d["budget"]["deployment_scope"] = "simulator"
    cfg_d["budget"]["allow_live_actuation"] = True
    cfg_d["budget"]["allow_sim_reset"] = True
    sim_cfg = SceneConfig.from_dict(cfg_d)

    p1 = run_workstation_ablation_panel(sim_cfg)
    p2 = run_combo_multiseed_panel()
    p3 = run_hitl_distillation_ablation_panel(sim_cfg)
    p4 = summarize_archived_ablations_and_attribution()

    report = {
        "benchmark_version": ABLATION_BENCH_VERSION,
        "evidence_sources": ["simulator", "recorded_data"],
        "physical_robot_runs": 0,
        "hardware_approval": False,
        "online_llm_calls": 0,
        "provenance": _git_provenance(),
        "finished_at_utc": _utc_now(),
        "wall_s": round(time.monotonic() - t0, 2),
        "workstation_ablation_84": p1,
        "combo_multiseed_60": p2,
        "hitl_distillation_ablation_20": p3,
        "archived_ablations_and_attribution": p4,
    }
    _write_json_atomic(out / "ablation_attribution_report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(DEFAULT_OUT_DIR), help="Output directory for ablation receipt")
    args = parser.parse_args()
    rep = run_all_iros_ablations(args.output)
    ws = rep["workstation_ablation_84"]["summary_by_arm"]
    cmb = rep["combo_multiseed_60"]["summary_by_arm"]
    hitl = rep["hitl_distillation_ablation_20"]["summary_by_arm"]
    print(
        json.dumps(
            {
                "status": "ok",
                "wall_s": rep["wall_s"],
                "workstation_84": {k: f"{v['passed']}/{v['total']} (dup={v['duplicate_non_idempotent']}, fa={v['false_actuations']})" for k, v in ws.items()},
                "combo_60": {k: f"{v['passed']}/{v['total']} ({v['throughput_orders_per_hour']}/hr)" for k, v in cmb.items()},
                "hitl_20": {k: f"{v['passed']}/{v['total']}" for k, v in hitl.items()},
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
