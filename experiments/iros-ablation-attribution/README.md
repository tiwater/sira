# Unified Single-Factor Ablation, Multi-Seed Stability & 4-Layer Attribution (`simulator` + `recorded_data`)

All records in [`ablation_attribution_report.json`](ablation_attribution_report.json) carry `"evidence_sources": ["simulator", "recorded_data"]`, `"physical_robot_runs": 0`, `"hardware_approval": false`, and `"online_llm_calls": 0`.

## Reproduce

```bash
.venv/bin/python -m benchmarks.iros_ablation_bench
```

## Summary of Measured Panels

1. **5-Seed Physics-Mismatched Workstation Single-Factor Ablations (`n = 84` / arm: `5` seeds × `16` noisy/DR MuJoCo 3.3.0 target rollouts + `4` `recorded_data` shadow frames)**:
   - `sira_full`: **`77/84 (91.7%)`**, 5-seed target **`91.25% ± 3.42%`**, `4/4` shadow, **`0` duplicates** (`5` policy-layer transient-busy escalations + `2` control-layer `>40 mm` slip precision misses).
   - `no_verifier_shadow` (w/o Verifier & Shadow Gate): **`61/84 (72.6%)`**, 5-seed target **`73.75% ± 5.23%`**, `2/4` shadow (`p = 0.0015`).
   - `no_journal` (identical policy code, `enable_journal_proxy=False`): **`58/84 (69.0%)`**, 5-seed target **`67.50% ± 5.23%`** (`p = 3.8e-6`).
   - `no_sim_calibration` (nominal uncalibrated policy): **`45/84 (53.6%)`**, 5-seed target **`51.25% ± 2.80%`** (`p < 1e-8`).
   - `blind_retry_no_reconcile` (w/o Query-First Reconciliation): **`44/84 (52.4%)`**, 5-seed target **`50.00% ± 4.42%`**, **`34` duplicate non-idempotent brews** (`p < 1e-8`).
2. **5-Seed Multi-Appliance Concurrency & Interlock Ablation (`n = 60` / arm: `5` thermal/fault seeds × `12` Coffee+Oven scenarios)**:
   - `sira_pipelined_journaled`: **`60/60 (100.0% ± 0.0%)`**, **`75.5 ± 2.84` orders/hr** (`+62.7%` throughput), `0` duplicates, `0` interlock violations.
   - `no_pipelining_journaled` (Sequential + Journal): **`60/60 (100.0%)`**, **`46.4 ± 1.38` orders/hr**, `0` duplicates, `0` interlock violations.
   - `no_journal_pipelined` (Pipelined Stateless): **`43/60 (71.7% ± 4.56%)`**, **`17` duplicates**, **`34` interlock violations** (`p = 1.5e-5`).
3. **Zero-Intervention HITL Distillation Gate Ablation (`MuJoCoSO101HostDriver`, `n = 20` / arm across `16` dual-object shifted/swapped layouts + `4` control layouts)**:
   - `sira_zero_intervention_gate` (`requires_unassisted_replay=True` → `v2`): **`20/20 (100.0%)`**, `8.97 mm` mean zone error, `0` online LLM calls, `0` eval interventions.
   - `no_zero_intervention_gate` (assisted `v1` kept without unassisted replay filter): **`4/20 (20.0%)`**, `148.54 mm` mean error (`p = 3.1e-5`).
4. **Cross-Suite 4-Layer Failure Attribution & Perception Ablation**:
   - Aggregates exact `perception / control / device / policy` failure counts across Robosuite v4 (`n = 80`), Blind LIBERO-Object (`n = 100`), LADDER Zero-Shot Grounded-SAM 2.1 (`88/128` vs Calibrated RGB-D `112/128`), and 69 subprocess crash-restart cases (`45/45` reconcilable completed, `24/24` ambiguous fail-closed).
