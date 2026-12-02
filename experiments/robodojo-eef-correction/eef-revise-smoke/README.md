# VLA-free EEF revision and paired unassisted smoke verification (`sweep_blocks`)

This directory archives the bounded end-to-end simulator smoke verification of `benchmarks/robodojo_trax/eef_revise.py` against the pinned RoboDojo `GPTOnlyTools` host (`sweep_blocks`, standard development layouts `10` and `11`, `evidence_source="simulator"`).

> **Scope & evidence tier:** Simulator-only development smoke with **0 native-completed scored episodes**. Not formal 20-layout ESI acceptance and not physical-robot approval.

## Artifacts
- `baseline_v2.py`: minimal sandboxed `FrozenSkill` (`sha256: c0209f69e0ed42acb0c351dff2db98d765a62643b9ab029435845b9efa44e5de`) that lifts the left `link6` gripper `+0.045 m` in `+z` out of its folded home pose (`z ≈ 0.9215 m`) to avoid the home-pose horizontal IK singularity (`planning_failed` observed in an earlier abstain-from-home layout-10 trial), then abstains cleanly for bounded visual recovery.
- `revision.json` & `candidate.py`: offline revision draft (`sha256: 9e731265953862f9268a8f6fa9d8e2af6750640a8a6ff5bddc4e8467aeabe155`) synthesized on attempt 1 via TRAX's `codex_cli` backend (`gpt-6-astra`, `medium`) from two real layout-10 development traces (one home-pose `zero_progress`/`planning_failed` trace and one 4-review pre-lift + 3-call visual recovery trace). Passed TRAX AST sandbox compliance, runtime determinism, and `eef_correction.bind` dry-run checks.
- `gate-all.json`: paired unassisted regression gate (`recovery_calls=0`, `model_calls=0`, `forbid_exposed_cases=true`) on matched layouts `10` and `11`.
- `gate-heldout.json`: paired unassisted regression gate (`recovery_calls=0`, `model_calls=0`, `forbid_exposed_cases=true`) on held-out layout `11` only.

## Observed Simulator Results
- **Baseline (`baseline_v2.py`, unassisted, 0 model calls):** 1 dispatched motion (`targets_reached_not_grasp_verified`, 3 control ticks) followed by abstention on both layout `10` and layout `11`.
- **Candidate (`candidate.py`, unassisted, 0 model calls):** 2 dispatched motions (`targets_reached_not_grasp_verified` × 2, 10 control ticks — pre-lift + visually verified `+0.05 m` positive-`x` clearance shift) followed by clean abstention on both layout `10` and unseen layout `11`.
- **Paired gate behavior (fail-closed verified):**
  - `gate-all.json` rejected promotion (`accepted: false`), flagging development leakage on layout `10` (`exposed_development_case_in_eval(1)`) and non-terminal abstention (`incomplete_or_unknown_outcomes(2)`, `native_success: null` from RoboDojo's `native-evaluator.json`).
  - `gate-heldout.json` confirmed zero leakage (`exposed_case_ids: []`) and still failed closed (`accepted: false`, `incomplete_or_unknown_outcomes(1)`), keeping `baseline_v2.py` as `frozen_winner_sha256` because partial free-space progress without native task completion never earns promotion.

## Round 2 on Google Colab L4 (`NVIDIA L4`, driver `580.82.07`, Isaac Sim `5.1.0`)
To avoid local GPU contention, Round 2 ran against a dedicated Colab L4 RoboDojo host (`sweep_blocks`, layouts `10`, `11`, `12` with contiguous `0..12` layouts verified by SHA-256) driven from the local TRAX controller over an SSH loopback forward with HTTP evaluator artifact download and `native_outcome.py` joining:

- **Development trace (`layout 10`, starting from `candidate.py` + 4 live visual recovery calls):** `candidate.py` replayed steps 0–1 unassisted (`10` ticks), then `gpt-6-astra` (`medium`) drove `left.x` from `-0.2495 → -0.1280 m` across 4 visual recovery calls (`22` ticks total, `zero_progress_count = 0`). Step 2 (`+0.04 m` to `-0.2098 m`) received `observed_result = "met"`; steps 3–4 received `observed_result = "unmet"`.
- **`revision_v2.json` & `candidate_v2.py` (`sha256: 77480a89dc887bba14c4fed4bd7312f36beab67a0bb0f5ebe78415a3cdbf6322`):** Synthesized on attempt 1 via `codex_cli` (`gpt-6-astra`, `medium`); incorporated only the visually verified step-2 `+0.04 m` transition, refused the `unmet` transitions, and abstained cleanly afterward.
- **`gate-colab-heldout-11-12.json` (unassisted paired replay on unseen layouts `11` & `12`, `recovery_calls = 0`, `model_calls = 0`, `forbid_exposed_cases = true`):**
  - `candidate.py` (v1): 2 verified motions (`targets_reached_not_grasp_verified` × 2, `10` ticks) + clean abstention on both layout `11` and layout `12`.
  - `candidate_v2.py` (v2): 3 verified motions (`targets_reached_not_grasp_verified` × 3, `13` ticks) + clean abstention on both layout `11` and layout `12`.
  - Gate verdict: `accepted: false`, `exposed_case_ids: []` (zero leakage), `incomplete_or_unknown_outcomes(2)` — honestly retaining v1 as `frozen_winner_sha256` without native episode completion.

