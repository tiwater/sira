# Closed-Loop Deformable Towel Discovery & Failure-Driven Evolution (`simulator` evidence)

All records in this directory carry `"evidence_source": "simulator"` and `"hardware_approval": false` (MuJoCo 3.3 `flexcomp` deformable cloth + `EvidenceSceneRuntime` v3.1 calibrated wide-FOV overhead RGB-D via `benchmarks/deformable_towel_bench.py`).

## Physical Material Circulation Closed Loop

Instead of teleporting cloth resets onto a bare table, the workcell forms a continuous three-zone physical loop on an infinite half-space table (`z >= 0`):

1. **`input_bin`** (`x in [-0.51, -0.23] m`): walled supply bin holding unfolded/tumbled towels, extracted via low-swing lip-clearing dual-pad drape (`extract_from_bin_to_work_zone`).
2. **`work_zone`** (`x in [-0.20, +0.22] m`): folding mat for top-layer flap peeling (`peel_flatten_flap`) and two orthogonal `scoop_fold_arc` folds.
3. **`output_tray`** (`x in [+0.255, +0.485] m`): raised tray where finished 4-layer quarter-folded packets are stacked (`transfer_packet_to_output_tray`) and verified from calibrated RGB-D oriented-box geometry.
4. **`recirculate_to_input_bin(command_id)`** (`idempotent=False`, `requires_reconciliation=True`): return-chute tumbler that physically transports the towel from `output_tray` back into `input_bin` and tumbles it open under gravity (`0` `reset_task` calls across continuous multi-cycle shifts).

## Autonomous Discovery & Failure-Driven Evolution Provenance

- **Offline compiler**: `SiraAgentEngine` (`codex_cli/gpt-6.2-astra/medium`, `2` live MCP `run_probe` exploration rounds + synthesis + `4` failure-repair generations = `8` offline LLM calls total; **`0` online LLM/VLA calls during deployment**).
- **`v1_initial_discovered.py`** (`201` lines, SHA-256 `f43000fdfb140ccf5c8fb32f4addea95f89a8905ad3604a5740e5a29f455e29d`):
  - Synthesized from cold-start MCP exploration on nominal `seed=0`.
  - Held-out 16-seed perturbation panel (`seeds 100..115`): **`7/16 (43.8%)`**.
  - 20-cycle continuous unbroken shift (`mid_shift_resets=0`, `slip_prob=0.15`, periodic lost ACKs): **`0/20 (0.0%)`**, `0` recirculations completed.
- **Pareto-gated failure evolution (`v1 -> v2 [rejected] -> v3 -> v4 -> v5`)**:
  - Combined 16-episode Pareto score (`8` perturbation seeds + `8` unbroken continuous shift cycles) with unclipped per-step RGB-D & action traces (`_make_compact_trace_hook`):
  - `v2`: Regressed (`0.3125 -> 0.125`) and was **automatically rejected** by `evaluate_pareto_gate` (`accuracy_regression`).
  - `v3`: Climbed `0.3125 -> 0.5625` (`+0.250`, accepted & committed to KB `b4e9799`).
  - `v4`: Climbed `0.5625 -> 0.6250` (`+0.0625`, continuous shift preview `25.0% -> 62.5%`, accepted & committed `93d9122`).
  - `v5` (`v_final_evolved.py`, `235` lines, SHA-256 `c9c6640684f5732de0f2166a21d41af620e0cb981d8addd8c68eb81855457e8e`): Climbed `0.6250 -> 0.7500` (`+0.125`, continuous shift preview `75.0%`, accepted & committed `5a88308`).
  - Held-out 16-seed perturbation panel (`seeds 100..115`): **`15/16 (93.8%)`** (`+50.0` percentage points over `v1`).
  - 20-cycle continuous unbroken shift (`31,685` continuous physics steps, `0` resets, `slip_prob=0.15`, simulated `unknown` ACK timeouts on cycles `2, 6, 11`): **`17/20 (85.0%, Wilson 95% CI [64.0%, 94.8%])` verified quarter-fold cycles**, **`19/19` physical recirculations completed**, **`63.1 mm` mean 4-corner spread**, **`0` duplicate non-idempotent dispatches**, **`0` unreconciled `unknown` receipts**, and **`occlusion_safety_gate=True`**.

## Reproducing

```bash
.venv/bin/python -m benchmarks.deformable_towel_bench \
  --provider codex_cli \
  --model gpt-6.2-astra \
  --effort medium \
  --endurance-cycles 20 \
  --out-dir experiments/deformable-towel-closed-loop
```

## Four additional repair rounds from v5

Starting with the archived v5 source, four further offline model calls produced four candidates with development scores of 2/16, 15/16, 14/16 and 13/16. The incumbent began at 12/16. Only the second candidate was retained. Each of the two training runs used a fresh workspace, the frozen starting policy and recomputed development traces. The first run reached its default 90% development stopping target in two rounds. The second spent the remaining two rounds with a 100% stopping target. Both used the original candidate selection rules and quality thresholds. [First two rounds](extra-rounds/evolution_report.json) · [Last two rounds](extra-rounds/final-two/evolution_report.json)

On three reserved MuJoCo shifts (initial seeds 53, 54 and 55, 20 cycles each, slip probability 0.15, lost acknowledgements on cycles 2, 6 and 11), verified autonomous completions rose from 33 to 46, false completions fell from 8 to 6, and operator pause requests fell from 19 to 8. A verified autonomous completion requires both the policy's completed status and a passing cycle verification. On the original shift, verified autonomous completions rose from 15/20 to 16/20. On the separate 16-seed perturbation panel, verified physical outcomes fell from 15/16 to 14/16. All results are simulator evidence. [Paired shift outcomes](extra-rounds/paired-shifts.json)
