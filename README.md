<div align="center">

# SIRA: Verifier-Guided Self-Improvement for Robot Agents

**Tiwater**<br>
[research@tiwater.com](mailto:research@tiwater.com)

[![CI](https://github.com/tiwater/sira/actions/workflows/ci.yml/badge.svg)](https://github.com/tiwater/sira/actions/workflows/ci.yml)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)

[**Project Page**](https://tiwater.github.io/sira/) • [**Paper Draft (PDF)**](docs/assets/papers/sira.pdf) • [**Benchmarks**](#-quantitative-results) • [**Quick Start**](#-quick-start) • [**License (AGPL-3.0 / Commercial)**](LICENSING.md)

</div>

---

<div align="center">
  <table>
    <tr>
      <td align="center" width="33%">
        <img src="docs/assets/figures/panda_pbr_overview.jpg" alt="MuJoCo 7-DOF Panda PBR Café Overview" width="100%"/>
        <br/><sub><b>(a) 7-DOF Panda Café Cell</b><br/>MuJoCo 3.3.0 PBR workstation (<code>simulator</code>).</sub>
      </td>
      <td align="center" width="33%">
        <img src="docs/assets/figures/panda_pbr_overhead.jpg" alt="MuJoCo 7-DOF Panda PBR Café Overhead" width="100%"/>
        <br/><sub><b>(b) Overhead Layout</b><br/>Cup slip, layout shift &amp; DR target.</sub>
      </td>
      <td align="center" width="33%">
        <img src="docs/assets/figures/panda_pbr_spout.jpg" alt="MuJoCo 7-DOF Panda PBR Espresso Spout View" width="100%"/>
        <br/><sub><b>(c) Spout Alignment</b><br/>Host interlocks &amp; independent acceptance.</sub>
      </td>
    </tr>
  </table>
</div>

> **Evidence boundary notice:** SIRA keeps `fixture`, `simulator`, `recorded_data`, and `physical_robot` evidence strictly separate (see [`AGENTS.md`](AGENTS.md)). All empirical benchmarks reported below are **`simulator`** (MuJoCo 3.3.0 / Robosuite 1.5.2 / optional LIBERO) and **`recorded_data`** (zero-actuation recorded-frame shadow replay). SIRA does **not** claim validated physical manipulation or hardware safety certification; it has not replaced the live `ticos-edge` CaP runtime. *(Note: SIRA was previously called TRAX (early codename CRAFT); archived JSON receipts under `benchmarks/receipts/` retain legacy internal method keys without altering any numerical results.)*

## Overview

**SIRA** studies verifier-guided self-improvement for robot agents. Execution feedback informs revisions to a robot’s policy. Independent checks compare each candidate with the current policy before release. The Python engine separates policy execution, perception and host actuation. [System architecture](ARCHITECTURE.md) · [Policy authoring guide](POLICY_AUTHORING.md)

1. **Four-Plane Decoupled Systems Architecture (`robot-ros2` Edge $\leftrightarrow$ `Zenoh` + `EvidenceScene` $\leftrightarrow$ `SIRA` Zenoh-to-MCP Layer $\leftrightarrow$ Pure-Stdlib Governance Core):** Edge robot workstations run only the standalone `robot-ros2` repository (`robots/*_ros2`, pure ROS 2 hardware nodes owning bus I/O, local `limit_refusal` / load-trip / deadman safety interlocks, and capability manifests with zero LLM or MCP dependencies—supporting new robots requires only a PR to `robot-ros2`). Over `zenoh-bridge-ros2dds`, an independent `EvidenceScene` subscriber publishes calibrated 3D `SpatialSnapshot` states with zero state fabrication, while SIRA's optional `zenoh_mcp_driver` (`sira[zenoh]`, configured via `workspace/robots.json`) encapsulates Zenoh streams directly in-process into standard **MCP JSON-RPC 2.0**.
2. **Transactional Online Runtime & Verifier-Guided Offline Evolution (`src/sira/agent_engine.py`, `src/sira/journal.py`):** Runs `MCP Discovery → Multi-Turn LLM Active Exploration (run_probe) → Modular Policy Compilation (run_policy) → AST Sandbox + SQLite Intent Journal Execution → 4-Layer Attribution & Subroutine Repair`. Any MCP tool marked `idempotentHint: false` or `destructiveHint: true` is automatically protected by ACID intent-before-dispatch journaling and query-first crash reconciliation (`query_command_status`), while compiled online policies execute with **0 online LLM calls**.
3. **Project-Scoped Four-Zone Workspaces & Git-Versioned Executable Knowledge Base (`src/sira/workspace_registry.py`, `src/sira/knowledge_base.py`):** Partitions runtime state cleanly per project under `workspaces/<workspaceId>/` into `knowledge/` (independent Git repo storing runtime-owned `FACTS.md` & `FORBIDDEN.md`, executed `probes/`, `policies/`, and contract-bound `skills/<embodiment>/SKILL.md + skill.py`, with isolated `session/*` branches merged `--no-ff` into `main` only after independent verification and verified `traces/llm_calls.jsonl` synthesis lineage), `runtime/` (SQLite WAL ledgers), `traces/` (untruncated LLM prompt/response & MCP JSON-RPC JSONL audit logs), and `recordings/`.
4. **Optional research console** (`ui/`, CLI `sira-ui`). The React frontend and Python HTTP adapter ship in the separate `sira-console` wheel, consuming public SIRA and MCP/EvidenceScene streams (`cameras`, 3D STL `Twin`, HITL takeover, and MCP wire inspector). The core distribution is `sira-robot-agents` (`import sira`). See [UI setup and packaging](ui/README.md).

<div align="center">
  <img src="docs/assets/figures/sira_architecture.svg" alt="SIRA Ownership-Separated Transactional Architecture" width="96%"/>
</div>

---

## Quantitative Results

All LLM-driven tracks use a matched real model backend (`gpt-6-astra`, `codex_cli`, `effort=medium`) and archived JSON receipts under [`benchmarks/receipts/`](benchmarks/receipts/).

> **Clean-Slate Two-Phase CaP Notice (`AGENTS.md` §1 & §4):** Live Two-Phase CaP verification across canonical `RobotDriver` + `EvidenceScene v0.13+` + `SiraCanonicalMcpHost` + `SiraAgentEngine` workspaces (`tools/run_cap_workspace.py`, strict `traces/llm_calls.jsonl` provenance) is tracked separately in [`benchmarks/receipts/leaderboard-progress.json`](benchmarks/receipts/leaderboard-progress.json) and [`docs/benchmarks.html`](docs/benchmarks.html). The table below archives historical v1 paper experiments and legacy adapter/script baselines (`benchmarks/receipts/`); legacy `benchmarks/ladder_policies/*.py` runs must not be conflated with clean-slate Two-Phase CaP `SiraAgentEngine` verification.

| Benchmark Track | Evidence Source | Strongest Baseline | **SIRA (Ours)** | Key Operational Metric |
| :--- | :---: | :---: | :---: | :--- |
| **LADDER `SimplerEnv-Long` Full** *(54 tasks, n=1,296)* | `simulator` *(RGB-D)* | `GPT-Policy` (step VLM): `60.3%` · `PSP-Agent`: `37.1%` · `CaP-X`: `28.7%` | **`85.6% ± 2.0%` (`1,109/1,296`, #1)** | **0** online calls (`N≤3` synth., 6 dev calls), `95.0%` subgoals, **`93.8%` Lite** vs `83.3%` |
| **Closed-Loop Deformable Towel** *(n=16 + 20-cyc shift)* | `simulator` *(RGB-D)* | Cold-start discovered `v1`: `7/16` (43.8%), `0/20` shift | **`15/16` (93.8%) · `17/20` (85.0% shift)** | **0** VLA calls, `19/19` physical chute recirculations, **0** resets, **0** dup |
| **CafeBench v2** *(n=30 held-out)* | `simulator` + `recorded_data` | ASPIRE / CaP-X: `23/30` (76.7%, 6 LLM) | **`30/30` (100.0%, 2 LLM)** | **+23.3 pp** (`p = 0.0156`), **0** dup, **0** false act |
| **Sim-to-Sim Stage-2** *(≤5 target trials, n=20)* | `simulator` + `recorded_data` | SimEX-Protocol: `16/20` (80.0%) | **`19/20` (95.0%)** | `15/16` target + `4/4` shadow (`p = 0.0313` vs Zero-Shot `13/20`) |
| **CafeBench v3 Combo** *(Coffee + Oven, n=12)* | `simulator` | Sequential Stateless: `9/12` (46.7/hr, 3 dup) | **`12/12` (100.0%, 75.9/hr)** | **+62.5% throughput**, **0** dup, **0** interlock violations |
| **Zero-Leakage Robosuite v4** *(4 tasks, n=80)* | `simulator` | CaP-X (online Turn-2): `67/80` (83.8%) · SimEX: `51/80` | **`72/80` (90.0%, #1 on all 4 tasks)** | **0** eval LLM, `2.05 s` p95 (**23×** faster vs CaP-X), `p ≤ 1.9e-5` vs frozen |
| **Official LIBERO-Spatial 10/10** *(n=100, `host_state_api`)* | `simulator` | ASPIRE: `89/100` (89.0%) · SimEX: `17/100` | **`97/100` (97.0%, 2.1 calls/task)** | **`p = 0.0386`** vs ASPIRE; `9/10` on top-drawer `t4` (all baselines `0/10`) |
| **Held-Out LIBERO-Object 10/10** *(n=100, framework frozen `108648a`; Stage-1 dev: 33 LLM calls / 171 resets; Stage-2 eval: 0 LLM calls)* | `simulator` | ASPIRE: `90/100` (`t1=0/10`) · SimEX: `82/100` · RAX-Protocol (Ad.): `80/100` | **`88/100` (88.0%, 0 collapsed tasks)** | **+8.0 pp** vs matched RAX-Protocol; `t1=9/10`; **257/280 (91.8%)** across all 24 external tasks |

> *Unmatched RGB-D literature reference:* RAX (`huang2026rax`, Table 6: `256×256` RGB-D + 3 goal images, Claude Opus 5.5, ≤20 episodes/task, `n=500`/suite) reports `99.2%` on LIBERO-Spatial and `100.0%` on LIBERO-Object (Robosuite N/R). Because the observation contract and compute budget differ, RAX Table 6 is cited separately from matched-contract `host_state_api` rows.

<div align="center">
  <img src="docs/assets/figures/ladder_towel_comparison.svg" alt="Official LADDER SimplerEnv-Long and Closed-Loop Deformable Towel Comparison" width="96%"/>
  <br/><br/>
  <img src="docs/assets/figures/cafebench_sim2sim_comparison.svg" alt="CafeBench v2 and Sim-to-Sim Comparison" width="96%"/>
  <br/><br/>
  <img src="docs/assets/figures/libero_m1_comparison.svg" alt="LIBERO-Spatial and Held-Out LIBERO-Object Comparison (Frozen Stage-2 Eval, 0 Eval LLM Calls)" width="96%"/>
</div>

> Complete archived logs, preserved intermediate runs (including Sim2Sim Run 1 `8/20` and pre-fix Robosuite/LIBERO iterations), frozen policies, and HTML reports: [`benchmarks/receipts/ladder-simpler-long/README.md`](benchmarks/receipts/ladder-simpler-long/README.md), [`benchmarks/receipts/deformable-towel-closed-loop/README.md`](benchmarks/receipts/deformable-towel-closed-loop/README.md), [`benchmarks/receipts/trax-2.0-m1/README.md`](benchmarks/receipts/trax-2.0-m1/README.md), [`benchmarks/receipts/goal-v2-20261122/README.md`](benchmarks/receipts/goal-v2-20261122/README.md), and [`benchmarks/receipts/goal-v3-simex-parity/README.md`](benchmarks/receipts/goal-v3-simex-parity/README.md).

---

## Quick Start

The command-line tools are `sira` (`import sira`) and `sira-ui` (`import sira_console`). Legacy CLI aliases `trax` and `trax-ui` remain available for existing scripts.

Python 3.10+. Core runtime and tests require **zero** third-party runtime dependencies, robots, GPUs, or LLM credentials:

```bash
git clone https://github.com/tiwater/sira.git
cd sira
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'

make test            # Run full unit & regression test suite
make check-stdlib    # Verify pure-Python-stdlib invariant across core src/sira/
make demo            # Run software fixture crash / lost-receipt reconciliation demo
```

### Reproducing Paper Tables, Figures & Preprint PDF

All physics tracks run on **MuJoCo** (native MuJoCo 3.3.0, Robosuite 1.5.2 / MuJoCo 3.3.0, and optional LIBERO / MuJoCo 3.1.6; Track C uses a pure-stdlib discrete-event multi-appliance interlock simulator) — no Gazebo, Isaac Sim, or PhysX is required:

```bash
make check-stdlib    # Verify pure-Python-stdlib core invariant
make check-arch      # Verify core purity & one-way UI boundary
make reproduce       # Verify all receipt SHA-256s + replay frozen policies live in MuJoCo (0 LLM calls)
make artifacts       # Deterministically regenerate LaTeX tables & SVG figures from archived JSON receipts
make paper           # Compile papers/sira/main.tex via Tectonic -> papers/sira/sira.pdf & docs/assets/papers/sira.pdf
make check-site      # Verify all local asset & document links in docs/index.html
```

Optional simulation benchmarks require MuJoCo (`pip install -e '.[dev,mujoco,robosuite]'`) or an isolated LIBERO virtualenv (`.venv-libero`):

```bash
sira cafebench-v2 --help
sira sim2sim-bench --help
sira combo-bench --help
sira robosuite-bench --help
sira libero-bench --help
```

---

## Repository Structure

```text
sira/
├── src/sira/                  # Headless pure-Python-stdlib core (agent_engine, mcp_protocol, knowledge_base,
│                              # policy, journal, runtime, probing, repair_screener, skills — zero UI imports)
│                              # + isolated optional adapters (mujoco_so101_driver, mujoco_cafe_driver, evidencescene_server, visual_planning)
├── benchmarks/                # Reproducible benchmark harnesses (cafebench_v2, sim2sim_bench, combo_bench, robosuite_bench, libero_bench)
├── ui/                        # Optional React app and console distribution
├── papers/sira/               # Single-column technical report (sira.cls), auto-generated tables/ & sira.pdf
├── docs/                      # Academic project page (https://tiwater.github.io/sira/) & architecture docs
├── tools/                     # Deterministic receipt verifier (reproduce_paper.py), architecture checker & paper artifact generator
├── benchmarks/receipts/       # Immutable archived benchmark JSON receipts & paper reports
├── references/                # Versioned literature catalog (catalog.json, references.bib, honest notes)
├── examples/                  # Workstation & combo configuration templates
├── tests/                     # Unit, failure-injection, zero-leakage & integration test suite
└── Makefile                   # Reproducible test, stdlib/arch checks, reproduce, artifacts, paper & site targets
```

---

## Citation

```bibtex
@article{sira2026,
  title   = {{SIRA}: Verifier-Guided Self-Improvement for Robot Agents},
  author  = {{Tiwater}},
  journal = {arXiv preprint},
  year    = {2026},
  url     = {https://tiwater.github.io/sira/}
}
```

See also [`CITATION.cff`](CITATION.cff), [`CONTRIBUTING.md`](CONTRIBUTING.md), [`LICENSING.md`](LICENSING.md), and [`references/references.bib`](references/references.bib). Dual-licensed under **[GNU AGPL-3.0](LICENSE)** and the **[Tiwater Commercial License](LICENSING.md)** ([sales@tiwater.com](mailto:sales@tiwater.com)). Copyright © 2026 Tiwater.


### EvidenceScene integration

The sensor host supplies calibrated RGB-D frames. The EvidenceScene SDK (`evidencescene>=0.13.0,<1.0.0`, dual-licensed under GNU AGPL-3.0 / Tiwater Commercial License) owns perception, pure-sensor 3D/6-DoF reconstruction, first-class geometric robot state (`RobotSpec` + cursor-bound `RobotState`), orthogonal read-only 3D spatial queries, and committed MVCC spatial state (`SceneStore` / `SceneClient`). SIRA owns Plane-3 MCP encapsulation (`src/sira/canonical_mcp_host.py`, `src/sira/evidencescene_bridge.py`), the browser console (`sira-ui`), proprioceptive contact guard governance (`sira.contact_guard.v1`), and Two-Phase CaP governance (`SiraAgentEngine`). For a separate daemon process, run `evidencescene serve` and connect via `SceneClient.connect(...)`; the pure-stdlib fallback transport `src/sira/evidencescene_client.py` speaks the same service over HTTP (`/v2/scenes/<id>/...`, wire protocol `es.service.v2`) and fails closed on any protocol mismatch.
