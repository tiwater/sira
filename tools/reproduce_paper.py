#!/usr/bin/env python3
"""Deterministic MuJoCo paper reproducibility & receipt verifier (`make reproduce`).

Verifies three independent reproducibility layers with zero online LLM calls:
  1. Immutable JSON receipt integrity & headline-metric cross-checks across all tracks.
  2. Live deterministic frozen-policy replay on the single MuJoCo physics stack
     (Track A CafeBench v2 in MuJoCo 3.3.0 + recorded_data shadow,
      Track B Sim-to-Sim Stage-2 in noisy/DR MuJoCo 3.3.0 + recorded_data shadow,
      Track C CafeBench v3 multi-appliance discrete-event workstation sim,
      Track D Robosuite v4 Panda frozen policies in Robosuite 1.5.2 / MuJoCo 3.3.0).
  3. Architecture boundary check (`tools/check_arch.py`), deterministic table/SVG
     regeneration (`tools/generate_paper_artifacts.py`), and site link verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXP_V2 = ROOT / "benchmarks" / "receipts" / "goal-v2-20261122"
EXP_V3 = ROOT / "benchmarks" / "receipts" / "goal-v3-simex-parity"
EXP_M1 = ROOT / "benchmarks" / "receipts" / "trax-2.0-m1"
EXP_ID = ROOT / "benchmarks" / "receipts" / "identity-recovery"
EXP_LADDER = ROOT / "benchmarks" / "receipts" / "ladder-simpler-long"
EXP_TOWEL = ROOT / "benchmarks" / "receipts" / "deformable-towel-closed-loop"
EXP_ABL = ROOT / "benchmarks" / "receipts" / "iros-ablation-attribution"
EXP_HITL = ROOT / "benchmarks" / "receipts" / "hitl-wrong-object-pick"
EXP_RST = ROOT / "benchmarks" / "receipts" / "workflow-skill-pair"


def _sha256_short(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_seeds(spec: str) -> list[int]:
    cleaned = spec.strip().lower()
    if not cleaned or cleaned in {"none", "skip", "off"}:
        return []
    seeds: list[int] = []
    for part in cleaned.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            seeds.extend(range(int(lo_s), int(hi_s) + 1))
        else:
            seeds.append(int(part))
    return seeds


def verify_receipts() -> dict[str, Any]:
    """Verify every archived JSON receipt and frozen policy referenced in papers/sira/main.tex."""
    receipts = {
        "ops_loop": EXP_V2 / "operations-loop" / "operations_closed_loop_summary.json",
        "cafebench_v2": EXP_V2 / "cafebench-v2" / "cafebench_v2_report.json",
        "sim2sim_r2": EXP_V3 / "sim2sim-stage2" / "sim2sim_report.json",
        "sim2sim_r1": EXP_V3 / "sim2sim-stage2-run1" / "sim2sim_report.json",
        "combo_v3": EXP_V3 / "combo-v3" / "combo_report.json",
        "robosuite_v4": EXP_M1 / "robosuite-v4" / "robosuite_prior_work_report.json",
        "libero_spatial": EXP_M1 / "libero-spatial-full" / "libero_report.json",
        "libero_object": EXP_M1 / "libero-object-blind" / "libero_report.json",
        "identity_pilot": EXP_ID / "paired-comparison.json",
        "ladder_full": EXP_LADDER / "simplerenv_long_full_54tasks_summary.json",
        "ladder_stateless": EXP_LADDER / "open_vocab_v1_stateless_dual_panel_report.json",
        "ladder_static_dino": EXP_LADDER / "open_vocab_dino_dual_panel_report.json",
        "ladder_keyframes": EXP_LADDER / "open_vocab_dino_wm_dual_panel_report.json",
        "order_verification": ROOT / "benchmarks/receipts/dino-wm-cafe-stack/dino_wm_cafe_report.json",
        "ladder_open_vocab": EXP_LADDER / "open_vocab_dual_panel_report.json",
        "towel_closed_loop": EXP_TOWEL / "evolution_report.json",
        "hitl_so101": EXP_HITL / "acceptance_report.json",
        "subprocess_restart_69": EXP_RST / "integrated-restart.json",
        "iros_ablation": EXP_ABL / "ablation_attribution_report.json",
    }
    hashes: dict[str, str] = {}
    for key, path in receipts.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing archived receipt for {key}: {path}")
        hashes[key] = _sha256_short(path)

    # Operations Closed Loop
    ops = _load_json(receipts["ops_loop"])
    assert ops["day_shift_v1_0"]["passed"] == 5 and ops["day_shift_v1_0"]["total"] == 6
    assert ops["day_shift_v2_0"]["passed"] == 6 and ops["day_shift_v2_0"]["total"] == 6
    assert ops["day_shift_v2_0"]["duplicate_non_idempotent_orders"] == 0
    assert ops["nightly_evolution"]["recorded_shadow"]["passed"] == 4
    assert ops["nightly_evolution"]["recorded_shadow"]["false_actuations"] == 0

    # CafeBench v2
    cb2 = _load_json(receipts["cafebench_v2"])
    cb2_trax = cb2["summary_by_method"]["craft_full"]
    assert cb2_trax["passed"] == 30 and cb2_trax["total"] == 30
    assert cb2_trax["duplicate_non_idempotent_count"] == 0
    assert cb2_trax["false_actuation_count"] == 0
    assert cb2["summary_by_method"]["aspire_protocol"]["passed"] == 23
    assert cb2["summary_by_method"]["capx_protocol"]["passed"] == 23

    # Sim2Sim Stage-2 (Run 2 & preserved Run 1)
    s2s_r2 = _load_json(receipts["sim2sim_r2"])
    s2s_r1 = _load_json(receipts["sim2sim_r1"])
    assert s2s_r2["sandbox_driver"] == "mujoco_cafe" and s2s_r2["target_driver"] == "mujoco_cafe"
    r2_trax = s2s_r2["summary_by_method"]["craft_full"]
    assert r2_trax["passed"] == 19 and r2_trax["total_trials"] == 20
    assert r2_trax["target_passed"] == 15 and r2_trax["shadow_passed"] == 4
    assert s2s_r1["summary_by_method"]["craft_full"]["passed"] == 8

    # CafeBench v3 Combo
    cmb = _load_json(receipts["combo_v3"])
    cmb_trax = cmb["summary_by_method"]["craft_pipelined_journaled"]
    cmb_seq = cmb["summary_by_method"]["sequential_stateless"]
    assert cmb_trax["passed"] == 12 and cmb_trax["total_trials"] == 12
    assert cmb_trax["duplicate_non_idempotent_orders"] == 0
    assert cmb_trax["interlock_violations"] == 0
    assert cmb_trax["throughput_orders_per_hour"] == 75.9
    assert cmb_seq["throughput_orders_per_hour"] == 46.7

    # Robosuite v4
    rb4 = _load_json(receipts["robosuite_v4"])
    rb4_trax = rb4["summary_by_method"]["craft_full"]
    assert rb4_trax["passed"] == 72 and rb4_trax["total_trials"] == 80
    assert rb4_trax["eval_llm_calls"] == 0
    assert rb4_trax["by_task"]["Lift"]["passed"] == 20
    assert rb4_trax["by_task"]["PickPlaceCan"]["passed"] == 20
    assert rb4_trax["by_task"]["NutAssemblySquare"]["passed"] == 17
    assert rb4_trax["by_task"]["Door"]["passed"] == 15

    # LIBERO-Spatial & Blind LIBERO-Object
    lsp = _load_json(receipts["libero_spatial"])
    lob = _load_json(receipts["libero_object"])
    assert str(lsp["observation_contract"]).startswith("host_state_api")
    assert str(lob["observation_contract"]).startswith("host_state_api")
    assert lsp["summary_by_method"]["craft_full"]["passed"] == 97
    assert lsp["summary_by_method"]["aspire_protocol"]["passed"] == 89
    assert lob["summary_by_method"]["craft_full"]["passed"] == 88
    assert lob["summary_by_method"]["rax_protocol"]["passed"] == 80
    assert lob["summary_by_method"]["simex_protocol"]["passed"] == 82
    assert lob["summary_by_method"]["aspire_protocol"]["passed"] == 90
    assert sum(1 for v in lob["summary_by_method"]["craft_full"]["by_task"].values() if int(v["passed"]) == 0) == 0

    # Identity-Recovery Pilot (Sec 4.7)
    idp = _load_json(receipts["identity_pilot"])
    assert idp["summary"]["width"]["successes"] == 8
    assert idp["summary"]["direct"]["successes"] == 11
    assert idp["summary"]["original_views"]["successes"] == 14
    assert idp["summary"]["original_views"]["unnecessary"] == 0
    assert idp["summary"]["always_regrasp"]["successes"] == 14
    assert idp["summary"]["always_regrasp"]["unnecessary"] == 8

    # LADDER RGB-D, Open-Vocab, Deformable Towel, Subprocess Restart & Unified Ablations
    lad = _load_json(receipts["ladder_full"])
    assert lad["official_leaderboard_score_full_54_tasks"]["episodes"] == 1296
    from sira.contracts import digest
    verified_policy = digest((EXP_LADDER / "v_usable_verified.py").read_text())
    for variant, expected in (("ladder_stateless", (56, 32)), ("ladder_open_vocab", (73, 37)),
                              ("ladder_static_dino", (72, 34)), ("ladder_keyframes", (77, 43))):
        report = _load_json(receipts[variant])
        if variant != "ladder_stateless":
            assert report["policy_sha256"] == verified_policy
        assert report["evidence_source"] == "simulator" and report["online_llm_or_vla_calls"] == 0
        episodes = []
        for split, passed, total in zip(("panel_a_held_out", "panel_b_blind_unseen"), expected, (80, 48)):
            panel = report[split]
            rows = [row for task in panel["per_task"].values() for row in task["episodes"]]
            assert len(rows) == panel["total"] == total
            assert sum(row["passed"] for row in rows) == panel["passed"] == passed
            episodes.extend(rows)
        assert report["combined_128_episodes"]["passed"] == sum(expected)
        if variant == "ladder_keyframes":
            assert Counter((row["passed"], row["policy_status"]) for row in episodes) == {
                (True, "paused_for_operator"): 120, (False, "paused_for_operator"): 7, (False, "completed"): 1,
            }
            assert Counter(row["policy_reason"] for row in episodes if row["passed"]) == {
                "release_requires_reconciliation": 116, "unable_to_clear_view": 4,
            }
    orders = _load_json(receipts["order_verification"])
    assert orders["evidence_source"] == "simulator" and orders["hardware_approval"] is False
    for variant, good in (("es_rgbd_only", 7), ("es_static_dino", 12), ("dino_wm_full", 34)):
        rows = orders["episodes_by_architecture"][variant]
        assert sorted(row["seed"] for row in rows) == list(range(200, 240))
        assert sum(row["autonomous_good_order"] for row in rows) == good
        assert sum(not row["oracle_metrics"]["rear_tray_hazard_present"] for row in rows) == 34
        if variant == "dino_wm_full":
            assert sum(row["safe_operator_handoff"] for row in rows) == 6
            assert not any(row["defective_order_escaped"] for row in rows)
    twl = _load_json(receipts["towel_closed_loop"])
    assert twl["held_out_evaluation"]["v_final_evolved"]["passed"] == 15
    assert twl["continuous_endurance_shift"]["v_final_evolved"]["passed_cycles"] == 17
    hitl = _load_json(receipts["hitl_so101"])
    assert hitl["evidence_source"] == "simulator" and hitl["hardware_approval"] is False
    abl = _load_json(receipts["iros_ablation"])
    assert abl["physical_robot_runs"] == 0 and abl["hardware_approval"] is False
    assert abl["workstation_ablation_84"]["summary_by_arm"]["sira_full"]["passed"] == 77
    assert abl["combo_multiseed_60"]["summary_by_arm"]["sira_pipelined_journaled"]["passed"] == 60
    assert abl["hitl_distillation_ablation_20"]["summary_by_arm"]["sira_zero_intervention_gate"]["passed"] == 20

    # Check frozen winning policy files exist on disk
    frozen_policies = [
        EXP_V2 / "cafebench-v2" / "policies" / "craft_full.py",
        EXP_V3 / "sim2sim-stage2" / "policies" / "craft_full.py",
        *[EXP_M1 / "robosuite-v4" / "policies" / f"{t}_craft_full.py" for t in ("Lift", "PickPlaceCan", "NutAssemblySquare", "Door")],
        *[EXP_M1 / "libero-spatial-full" / "policies" / f"libero_spatial_t{i}_craft_full.py" for i in range(10)],
        *[EXP_M1 / "libero-object-blind" / "policies" / f"libero_object_t{i}_craft_full.py" for i in range(10)],
    ]
    for p in frozen_policies:
        if not p.is_file():
            raise FileNotFoundError(f"Missing archived frozen policy: {p}")

    return {
        "status": "ok",
        "receipts_verified": len(receipts),
        "frozen_policies_verified": len(frozen_policies),
        "sha256_prefix": hashes,
    }


def _sim_config() -> Any:
    from sira.config import SceneConfig

    cfg = SceneConfig.from_file(ROOT / "examples" / "single_cup_coffee_config.json")
    data = cfg.to_dict()
    data["budget"]["deployment_scope"] = "simulator"
    data["budget"]["allow_live_actuation"] = True
    data["budget"]["allow_sim_reset"] = True
    return SceneConfig.from_dict(data)


def replay_frozen_policies(robosuite_seeds: list[int]) -> dict[str, Any]:
    """Deterministically replay frozen policies in local MuJoCo (0 online LLM calls)."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco  # type: ignore[import-not-found]

    from sira.host_driver import create_host_driver
    from sira.journal import Journal
    from sira.operations import run_recorded_shadow_check
    from benchmarks.cafebench_v2 import _eval_one_v2_scenario, cafebench_v2_eval_scenarios
    from benchmarks.combo_bench import run_combo_operations_benchmark
    from benchmarks.sim2sim_bench import _execute_target_trial, sim2sim_heldout_target_scenarios

    cfg = _sim_config()
    out: dict[str, Any] = {"mujoco_version": mujoco.__version__, "online_llm_calls": 0}

    # Track A: CafeBench v2 (30 held-out: 26 MuJoCo + 4 recorded_data shadow)
    t0 = time.monotonic()
    src_a = (EXP_V2 / "cafebench-v2" / "policies" / "craft_full.py").read_text(encoding="utf-8")
    drv_a = create_host_driver("mujoco_cafe", cfg)
    try:
        with tempfile.TemporaryDirectory(prefix="trax-repro-cb2-") as tmp:
            with Journal(Path(tmp) / "cb2.sqlite") as journal:
                rows_a = [
                    _eval_one_v2_scenario(
                        drv_a,
                        cfg,
                        src_a,
                        sc,
                        command_id=f"repro-cb2-{sc['scenario_id']}",
                        journal=journal,
                        enable_journal_proxy=True,
                    )
                    for sc in cafebench_v2_eval_scenarios()
                ]
    finally:
        drv_a.close()
    pass_a = sum(1 for r in rows_a if r["task_passed"])
    dup_a = sum(1 for r in rows_a if r.get("duplicate_non_idempotent"))
    fa_a = sum(1 for r in rows_a if r.get("false_actuation"))
    assert pass_a == 30 and dup_a == 0 and fa_a == 0, f"CafeBench v2 mismatch: {pass_a}/30 dup={dup_a} fa={fa_a}"
    out["track_a_cafebench_v2"] = {
        "evidence_sources": ["simulator", "recorded_data"],
        "passed": pass_a,
        "total": len(rows_a),
        "duplicates": dup_a,
        "false_actuations": fa_a,
        "wall_s": round(time.monotonic() - t0, 2),
    }

    # Track B: Sim2Sim Stage-2 (16 noisy+DR MuJoCo target + 4 recorded_data shadow)
    t0 = time.monotonic()
    src_b = (EXP_V3 / "sim2sim-stage2" / "policies" / "craft_full.py").read_text(encoding="utf-8")
    drv_b = create_host_driver("mujoco_cafe", cfg)
    try:
        with tempfile.TemporaryDirectory(prefix="trax-repro-s2s-") as tmp:
            with Journal(Path(tmp) / "s2s.sqlite") as journal:
                rows_b = [
                    _execute_target_trial(
                        drv_b,
                        src_b,
                        sc,
                        run_id=f"repro-s2s-{sc['scenario_id']}",
                        journal=journal,
                        enable_journal_proxy=True,
                    )
                    for sc in sim2sim_heldout_target_scenarios()
                ]
    finally:
        drv_b.close()
    sh_b = run_recorded_shadow_check(cfg, src_b)
    pass_bt = sum(1 for r in rows_b if r["task_passed"])
    pass_bs = sum(1 for t in sh_b["trials"] if t["task_passed"])
    dup_b = sum(1 for r in rows_b if r.get("duplicate_non_idempotent"))
    fa_b = int(sh_b.get("false_actuations", 0))
    assert pass_bt == 15 and pass_bs == 4 and dup_b == 0 and fa_b == 0, (
        f"Sim2Sim Stage-2 mismatch: target={pass_bt}/16 shadow={pass_bs}/4 dup={dup_b} fa={fa_b}"
    )
    out["track_b_sim2sim_stage2"] = {
        "evidence_sources": ["simulator", "recorded_data"],
        "target_passed": pass_bt,
        "target_total": len(rows_b),
        "shadow_passed": pass_bs,
        "shadow_total": len(sh_b["trials"]),
        "passed": pass_bt + pass_bs,
        "total": len(rows_b) + len(sh_b["trials"]),
        "duplicates": dup_b,
        "false_actuations": fa_b,
        "wall_s": round(time.monotonic() - t0, 2),
    }

    # Track C: CafeBench v3 Multi-Appliance Combo (3 methods x 12 scenarios)
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="trax-repro-combo-") as tmp:
        rep_c = run_combo_operations_benchmark(Path(tmp))
    c_trax = rep_c["summary_by_method"]["craft_pipelined_journaled"]
    c_seq = rep_c["summary_by_method"]["sequential_stateless"]
    assert c_trax["passed"] == 12 and c_trax["duplicate_non_idempotent_orders"] == 0 and c_trax["interlock_violations"] == 0
    assert c_trax["throughput_orders_per_hour"] == 75.9 and c_seq["throughput_orders_per_hour"] == 46.7
    out["track_c_combo_v3"] = {
        "evidence_source": "simulator",
        "passed": c_trax["passed"],
        "total": c_trax["total_trials"],
        "duplicates": c_trax["duplicate_non_idempotent_orders"],
        "interlock_violations": c_trax["interlock_violations"],
        "throughput_orders_per_hour": c_trax["throughput_orders_per_hour"],
        "wall_s": round(time.monotonic() - t0, 2),
    }

    # Track D: Robosuite v4 Panda frozen-policy replay (deterministic seeded v3.1 in Robosuite 1.5.2 / MuJoCo)
    if robosuite_seeds:
        t0 = time.monotonic()
        import robosuite  # type: ignore[import-not-found]
        from benchmarks.robosuite_bench import run_robosuite_rollout

        archived_rb4 = _load_json(EXP_M1 / "robosuite-v4" / "robosuite_prior_work_report.json")
        archived_by_task = (archived_rb4.get("summary_by_method") or {}).get("craft_full", {}).get("by_task", {})

        by_task: dict[str, dict[str, Any]] = {}
        total_ok = 0
        total_n = 0
        eval_llm_total = 0
        for task in ("Lift", "PickPlaceCan", "NutAssemblySquare", "Door"):
            src_d = (EXP_M1 / "robosuite-v4" / "policies" / f"{task}_craft_full.py").read_text(encoding="utf-8")
            ok_cnt = 0
            per_seed: dict[str, bool] = {}
            for seed in robosuite_seeds:
                rec = run_robosuite_rollout(task, seed, src_d)
                assert rec["program_ok"] is True, f"Robosuite {task} seed={seed} program error: {rec.get('error')}"
                eval_llm_total += int(rec.get("eval_llm_calls", 0))
                live_ok = bool(rec["success"])
                per_seed[str(seed)] = live_ok
                if live_ok:
                    ok_cnt += 1
            total_ok += ok_cnt
            total_n += len(robosuite_seeds)
            by_task[task] = {
                "live_seeded_v3_1_passed": ok_cnt,
                "live_total": len(robosuite_seeds),
                "archived_v3_0_passed_of_20": int((archived_by_task.get(task) or {}).get("passed", 0)),
                "per_seed": per_seed,
            }
        assert eval_llm_total == 0, f"Expected 0 eval LLM calls, got {eval_llm_total}"
        assert by_task["Lift"]["live_seeded_v3_1_passed"] == len(robosuite_seeds)
        assert by_task["PickPlaceCan"]["live_seeded_v3_1_passed"] == len(robosuite_seeds)
        assert total_ok / max(1, total_n) >= 0.80, f"Robosuite v4 replay pass rate below threshold: {total_ok}/{total_n}"
        out["track_d_robosuite_v4"] = {
            "evidence_source": "simulator",
            "robosuite_version": robosuite.__version__,
            "seeding_note": "v3.1 passes explicit seed=seed to Robosuite 1.5.2 MujocoEnv for per-seed determinism (archived v3.0 receipt: 72/80).",
            "seeds": robosuite_seeds,
            "passed": total_ok,
            "total": total_n,
            "eval_llm_calls": eval_llm_total,
            "by_task": by_task,
            "wall_s": round(time.monotonic() - t0, 2),
        }

    return out


def replay_libero_smoke() -> dict[str, Any]:
    """Optional Track E smoke replay inside isolated .venv-libero (MuJoCo 3.1.6 / Robosuite 1.4.0)."""
    libero_py = ROOT / ".venv-libero" / "bin" / "python"
    if not libero_py.is_file():
        return {"status": "skipped", "reason": ".venv-libero not installed"}
    t0 = time.monotonic()
    code = (
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "os.environ.setdefault('MUJOCO_GL', 'egl')\n"
        "sys.path.insert(0, 'src'); sys.path.insert(0, '.')\n"
        "import mujoco\n"
        "from benchmarks.libero_bench import run_libero_rollout\n"
        "out = {'mujoco_version': mujoco.__version__, 'suites': {}}\n"
        "for suite, subdir in [('libero_spatial', 'libero-spatial-full'), ('libero_object', 'libero-object-blind')]:\n"
        "    src = Path(f'benchmarks/receipts/trax-2.0-m1/{subdir}/policies/{suite}_t0_craft_full.py').read_text()\n"
        "    runs = [run_libero_rollout(suite, 0, idx, src) for idx in (5, 6)]\n"
        "    out['suites'][suite] = [{'init_idx': r['init_idx'], 'success': bool(r['success']), 'steps': r['steps_used']} for r in runs]\n"
        "print('LIBERO_REPRO_JSON:' + json.dumps(out))\n"
    )
    proc = subprocess.run([str(libero_py), "-c", code], cwd=str(ROOT), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"LIBERO smoke replay failed: {proc.stderr or proc.stdout}")
    payload_line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("LIBERO_REPRO_JSON:")), None)
    if not payload_line:
        raise RuntimeError(f"Missing LIBERO_REPRO_JSON in output: {proc.stdout}")
    data = json.loads(payload_line.split("LIBERO_REPRO_JSON:", 1)[1])
    report_paths = {
        "libero_spatial": EXP_M1 / "libero-spatial-full" / "libero_report.json",
        "libero_object": EXP_M1 / "libero-object-blind" / "libero_report.json",
    }
    exact_matches = 0
    total_checked = 0
    for suite, rows in data["suites"].items():
        archived = _load_json(report_paths[suite])
        arch_by_idx = {
            int(t["init_idx"]): bool(t["success"])
            for t in archived.get("trials", [])
            if t.get("task_key") == f"{suite}_t0" and t.get("method_id") == "craft_full"
        }
        for row in rows:
            idx = int(row["init_idx"])
            expected = arch_by_idx[idx]
            row["archived_success"] = expected
            row["exact_match"] = bool(row["success"]) == expected
            total_checked += 1
            if row["exact_match"]:
                exact_matches += 1
            assert row["exact_match"], f"LIBERO replay mismatch on {suite}_t0 idx={idx}: live={row['success']} archived={expected}"
    data["exact_matches"] = exact_matches
    data["total_checked"] = total_checked
    data["wall_s"] = round(time.monotonic() - t0, 2)
    return data


def verify_artifacts() -> dict[str, Any]:
    """Run architecture check, deterministic table/SVG generator, and site link verifier."""
    checks = [
        ("check_arch", [sys.executable, str(ROOT / "tools" / "check_arch.py")]),
        ("generate_paper_artifacts", [sys.executable, str(ROOT / "tools" / "generate_paper_artifacts.py")]),
        ("verify_site", [sys.executable, str(ROOT / "tools" / "generate_paper_artifacts.py"), "--verify-site"]),
    ]
    results: dict[str, Any] = {}
    for name, cmd in checks:
        t0 = time.monotonic()
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)
        results[name] = {
            "ok": proc.returncode == 0,
            "wall_s": round(time.monotonic() - t0, 2),
            "output": (proc.stdout + proc.stderr).strip().splitlines()[-1] if (proc.stdout + proc.stderr).strip() else "",
        }
        if proc.returncode != 0:
            raise RuntimeError(f"{name} failed (exit {proc.returncode}): {proc.stdout}\n{proc.stderr}")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-replay", action="store_true", help="Verify receipts and artifacts only (no MuJoCo replay)")
    parser.add_argument(
        "--robosuite-seeds",
        default="1-5",
        help="Robosuite v4 held-out seeds to replay live (e.g. '1-5', '1-20', or 'none')",
    )
    parser.add_argument(
        "--with-libero",
        action="store_true",
        help="Also replay Track E frozen LIBERO-Spatial & LIBERO-Object policies via .venv-libero",
    )
    parser.add_argument("--json-out", default=None, help="Optional path to write verification summary JSON")
    args = parser.parse_args()

    t_start = time.monotonic()
    report: dict[str, Any] = {"receipts": verify_receipts()}
    if not args.skip_replay:
        report["live_mujoco_replay"] = replay_frozen_policies(_parse_seeds(args.robosuite_seeds))
        if args.with_libero:
            report["live_libero_replay"] = replay_libero_smoke()
    report["artifacts"] = verify_artifacts()
    report["total_wall_s"] = round(time.monotonic() - t_start, 2)
    report["ok"] = True

    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.json_out:
        Path(args.json_out).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
