# Task-Agnostic MCP Compiled Skills on RoboDojo (`simulator` evidence)

All records in this directory have `"evidence_source": "simulator"` (Isaac Sim 5.1.0 + RoboDojo Dual ARX X5 via `benchmarks/robodojo_trax/mcp_embodiment.py`). Neither skill uses VLA checkpoints, demonstration trajectories, hardcoded layout coordinates, object mesh dimension tables, or task reward / `terminal-criteria.json` inspection, and both execute at deployment time with **0 online LLM/VLM calls** inside TRAX's AST sandbox + `GovernedMCPProxy` + SQLite WAL intent journal.

## Archived Skills & Development Outcomes (Seeds >= 10 Only)

1. **`sweep_blocks_skill.py`** (`402` lines, SHA-256 `4c2eecb91c087391f31bd8bb90a6c54c4ec2bce40339024fc585aa11b6832cb5`):
   - Compiled and repaired offline via `TraxAgentEngine` (`codex_cli/gpt-6.2-astra/high`) on development seeds `[10, 11]`.
   - **Development Seed 11**: `passed=True`, **`score=100.00/100`** (`active_ticks=951`, `stationary_ticks=0`, `status=native_completed`; see `sweep_seed11_verified_100.jpg`), automatically promoted to `verified_main` in `ExecutableKnowledgeBase`.
   - **Development Seeds 10 & 12**: `score=0.00/100` (`native_completed`; binary all-5-blocks task criterion, with 3–5 blocks swept onto/into the braced dustpan).
   - **Published 20-layout panel (`esi-panel-sweep_blocks.json`)**: `3/20` cases (`00_standard_00`, `01_standard_01`, `03_standard_03`, all `0.00/100` and `eligible_for_matched_panel=True` via `full_skill_report`) completed before the Colab GPU container expired on Jupyter's 90-minute kernel idle timer; remaining 17 cases are resumable via `run_published_panel.py` (`case_report.json` cache check).

2. **`pack_objects_into_box_skill.py`** (`396` lines, SHA-256 `d7e3b14d4b9a92a0edb6fe231a0a3804b52462b50eace987cd0e2b3fc710bb2f`):
   - Compiled and repaired offline via `TraxAgentEngine` on development seeds `[11, 12, 13]` (covering both left-side and right-side randomized box placements).
   - **Multi-seed development mean (`[11, 12, 13]`)**: **`36.67/100`** (`Seed 11: 50.00/100`, `Seed 12: 50.00/100`, `Seed 13: 10.00/100`; see `pack_seed11_score50.jpg` and `pack_seed12_score50.jpg`). Note that in `Seed 11` (`50.00/100`, `stationary_ticks=132`), execution stopped early at the previous `GovernedMCPProxy(max_calls=400)` read-only perception cap (since raised to `800`).

## Reproducing Full 20-Layout Published Panel Evaluations

Once a Colab RT-core GPU session (`G4` or `L4`) is available:

```bash
PYTHONPATH=.:src:/content/trax-pack/esi:/content/trax-pack/RoboDojo:/content/trax-pack/RoboDojo/XPolicyLab \
  /content/trax-pack/venv/bin/python -u -m benchmarks.robodojo_trax.run_published_panel \
  --runtime-env /content/trax-pack/runtime_env.json \
  --panel-manifest /content/esi-panel-sweep_blocks.json \
  --skill-py experiments/robodojo-mcp-skills/sweep_blocks_skill.py \
  --output-dir /content/trax-pack/panel_eval_sweep \
  --workers 2
```
