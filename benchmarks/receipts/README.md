# SIRA Unified Benchmark & Evaluation Receipts Registry

All benchmark runs, leaderboard evaluations, and regression validations are recorded in two synchronized, receipt-backed artifacts under `benchmarks/receipts/` (rendered live by `/sira/benchmarks` in `sira-ui` and statically by `tools/render_leaderboard_benchmark_page.py`):

1. **`benchmarks/receipts/test-runs.jsonl`** — Unified chronological ledger of **every** completed evaluation run across `LADDER`, `RoboDojo`, `RoboCasa365`, `RoboColiseum`, and internal SIRA validation suites (`full_frozen`, `partial_unseen`, `diagnostic`).
2. **`benchmarks/receipts/leaderboard-progress.json`** — Executive 4-leaderboard standing snapshot (`leaderboards_summary` + 10 radar `axes` comparing SIRA against Official #1 and Secondary baselines).

## Mandatory Update Protocol for Leaderboard & Benchmark Sessions

Whenever a benchmark run completes (full sweep, lite gate, unseen panel, or diagnostic verification):

1. **Save the raw evaluation receipt** (summary JSON + optional per-episode `.jsonl` / forensic `.md`) under `benchmarks/receipts/<suite-dir>/` with zero hardcoded private machine paths (`/home/...`, `/tmp/...`) and explicit `"evidence_source": "simulator"` (never conflate simulator, recorded, fixture, and physical robot evidence).
2. **Register the run in `benchmarks/receipts/test-runs.jsonl`**:
   ```bash
   python3 tools/record_benchmark_run.py \
     --suite LADDER \
     --track "SimplerEnv Lite" \
     --scope full_frozen \
     --version "v2.7" \
     --es-version "4.10.1" \
     --metric-name "Official SR (%)" \
     --score 91.7 \
     --passed 44 --total 48 \
     --leader-name "Gemini 4 Carbon (Lite #1)" --leader-score 83.3 \
     --receipt benchmarks/receipts/ladder-simpler-long/<summary>.json \
     --notes "0 online LLM, 0 SFC, strict 43/48"
   ```
   Or scan & backfill new receipt JSONs automatically:
   ```bash
   python3 tools/record_benchmark_run.py --backfill --verify
   ```
3. **Update `benchmarks/receipts/leaderboard-progress.json` & static docs** (owned by `leaderboards`) whenever a headline axis or stage summary advances:
   ```bash
   python3 tools/render_leaderboard_benchmark_page.py
   ```
