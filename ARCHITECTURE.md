# SIRA System Architecture

**SIRA** (*Self-Improvement for Robot Agents*) is a pure-Python-stdlib architecture for **verifier-guided offline Code-as-Policies (CaP) evolution and `0`-LLM online transactional execution** across heterogeneous simulators and physical robots.

For the capabilities visible to a generating model, the Python entry points and a tested read-only probe, see the [policy authoring guide](POLICY_AUTHORING.md). The [self-improvement design](docs/self-improvement.md) covers Stage 1 feedback, evidence contracts, cross-task transfer experiments and acceptance. Its [long-horizon exploration design](docs/self-improvement.md#stage-parallel-exploration) specifies when stages can be explored concurrently and how their handoffs and the complete policy are verified.

Unlike unguarded coding-agent loops or mid-evaluation ReAct wrappers, SIRA enforces:
1. **Six First-Class Domain Primitives & Deterministic Tri-Path Feedback Routing** (`src/sira/__init__.py`)
2. **Four-Plane Decoupled Systems Ownership** (Edge Actuation & URDF FK/IK $\leftrightarrow$ 4D Spatial Perception $\leftrightarrow$ Canonical MCP Contract $\leftrightarrow$ Pure-Stdlib Governance & Evolution Core)
3. **Two-Phase CaP Separation** (Stage-1 bounded offline program evolution on `seen_dev` vs. Stage-2 frozen SHA-256 `0`-LLM online execution on held-out/production splits)
4. **Static CI Anti-Bypass Enforcement** (`make check-stdlib` and `make check-arch` in `tools/check_arch.py`)

---

## 1. Canonical Domain Ontology: Six Primitives & Three Feedback Paths

SIRA unifies **benchmark verification** and **continuous real-world robotic production** under ONE domain ontology consisting of **six first-class primitives** connected by **three non-overlapping feedback paths**:

```text
                ┌────────────────────────────────────────────────────────┐
                │  1. Objective (`src/sira/objective.py`)                │
                │     HardInvariants (P0) ≻ OperationalSLOs (P1)         │
                │     + VariationEnvelope & Non-Regression Mandate       │
                └───────────────────────────┬────────────────────────────┘
                                            │ governs acceptance & monitors SLO gap
                                            ▼
┌──────────────────────────┐    promotes    ┌────────────────────────────┐
│  3. EvolutionEngine      │───────────────▶│  4. ExecutableKnowledge    │
│   (`evolution_engine.py`)│                │   (`knowledge_base.py`)    │
│   ActiveProbe · CaP Synth│◀───┐           │   • ExecutableSkill (Git)  │
│   · Subroutine Repair    │    │           │   • EmpiricalInvariant     │
└────────────▲─────────────┘    │           │   • Contract/URDF/Tier Gate│
             │                  │           └─────────────┬──────────────┘
             │                  │ [Path 1: Inner-Loop     │ mounts post-reset contract-valid skill
             │                  │  Policy Evolution]      ▼
             │                  │ (`seen_dev` only) ┌────────────────────────────┐
             │                  │                   │  5. GovernedRuntime        │
[Path 2: Outer-Loop             │                   │   (`governed_runtime.py`)  │
 System Diagnosis]              │                   │   0-LLM AST Sandbox · WAL  │
(`perception`/`device`/`infra`  │                   │   Post-Reset Contract Gate │
 or capability ceiling)         │                   └──────┬──────────────▲──────┘
 Halts blind LLM repair &       │                          │ atomic cmds  │ [Path 0: Runtime Resolution]
 emits `SystemDiagnosisReport`  │                          ▼              │  `query_command_status` / HITL
             │                  │                   ┌─────────────────────┴──────┐
             │                  │                   │  2. EmbodiedWorld          │
             │                  │                   │   (`embodied_world.py`)    │
             │                  │                   │   4D Spatial State (ES)    │
             │                  │                   │   + Embodiment Primitives  │
             │                  │                   └─────────────┬──────────────┘
             │                  │                                 │ emits typed receipts & cursors
             │         ┌────────┴───────────────────┐             │
             └─────────┤  6. ExecutionEvidence      │◀────────────┘
                       │   & TriPathRouter          │
                       │   (`execution_evidence.py`)│
                       └────────────────────────────┘
```

### 1.1 Six First-Class Domain Primitives

| # | Primitive | Module | Responsibility & Hard Invariants |
| :-: | :--- | :--- | :--- |
| **1** | **`Objective`**<br>*(Operational Charter)* | `src/sira/objective.py` | System-level acceptance charter (strictly distinct from an episode's natural-language `instruction`). Evaluated lexicographically (`Objective.evaluate -> ObjectiveVerdict`):<br>• **$P_0$ `HardInvariants`**: `0` AST sandbox violations, `0` duplicate non-idempotent intents, `0` unreconciled `unknown` outcomes, `0` actuation after a perception block, `0` closed-schema key misses, `0` manual-edit promotions.<br>• **$P_1$ `OperationalSLOs`**: `min_success_rate`, `min_mean_score_100`, `max_p95_call_ms`, `max_explore_rounds`, `max_evolution_iters`, `max_mcp_calls_per_episode`, `max_human_interventions`.<br>• **`VariationEnvelope`**: `seen_dev` vs. quarantined `unseen_blind` / `full_official_frozen`, `verify_seeds`, and `regression_cases`. Ranks Stage-1 candidates without penalizing read-only dry-run `preview_motion` refusals. |
| **2** | **`EmbodiedWorld`**<br>*(4D Spatial & Embodiment Space)* | `src/sira/embodied_world.py` | Unites Plane-1 `RobotDriver`, Plane-2 `EvidenceScene v0.13+`, and Plane-3 `SiraCanonicalMcpHost` (or external `McpClient`) into ONE versioned `WorldContractDigest` (`execution_authority`, `embodiment_id`, `frame_id`, `mcp_tools_sha256`, `urdf_sha256`, `evidence_source`). Synchronizes post-reset `EmbodimentSpec` & `frame_id` dynamically, verifies positive post-reset `(task_id, seed)` acknowledgement, and isolates harness-only `reset`/`verify` from policy tools. |
| **3** | **`EvolutionEngine`**<br>*(Offline CaP Compiler)* | `src/sira/evolution_engine.py` | Pure-stdlib Stage-1 offline CaP synthesizer & repair compiler bound to **`UNIVERSAL_CAP_SYSTEM_PROMPT`** (`src/sira/universal_prompt.py`, `<= 60` lines, zero task coaching). Runs bounded `run_probe(mcp)` calibration, synthesizes/repairs `run_policy(mcp, params)`, executes Gate-2 multi-seed & non-regression replay, immediately halts on Path-2 infrastructure faults, and promotes to EKB `main` ONLY when `ObjectiveVerdict.satisfied` and `traces/llm_calls.jsonl` AST lineage pass. |
| **4** | **`ExecutableKnowledge`**<br>*(Git-Versioned EKB)* | `src/sira/knowledge_base.py` | Independent Git repository under `workspaces/<id>/knowledge/` storing:<br>• **`ExecutableSkill`**: SHA-256 frozen `skill.py` + `SKILL.md` + `meta.json` (`policy/vX.Y.Z` tags on `main`, callable via `skills.invoke(...)`).<br>• **`EmpiricalInvariant`**: runtime-owned `FACTS.md` (`.sira_facts_index.json`, LLM read-only) and 4-layer deduplicated `FORBIDDEN.md` (`.sira_forbidden_index.json`).<br>• **Self-Invalidating Contract Scope**: auto-quarantines `stale_contract`, `stale_kinematics`, `other_embodiment`, `blocked_regression`, and `blocked_slo`, and downgrades `simulator -> physical_robot` to `advisory_sim_prior`. |
| **5** | **`GovernedRuntime`**<br>*(Online `0`-LLM Safety Kernel)* | `src/sira/governed_runtime.py` | Deterministic `0`-LLM online execution hypervisor (`[zero-llm-runtime]` CI-enforced: zero imports of LLM, prompt, or evolution modules). Resets episode first, checks post-reset `WorldContractDigest` against `expected_contract` before touching preflight or actuators (`post_reset_contract_drift` fail-closed), validates AST + live JSON Schemas, passes privilege-free `params={"instruction": ...}`, journals non-idempotent intents in SQLite WAL before dispatch, enforces `query_command_status` reconciliation, separates `dry_run_refusals` from hardware `actuation_refusals`, and emits immutable `ExecutionEvidence`. |
| **6** | **`ExecutionEvidence` & `TriPathRouter`** | `src/sira/execution_evidence.py` | Immutable empirical execution receipt (`recordings/sira-evidence-*.json`) + deterministic router mapping every outcome into `path_0_runtime_resolution`, `path_1_policy_evolution`, `path_2_system_diagnosis`, `quarantined_eval`, or `objective_satisfied`. |

### 1.2 Deterministic Tri-Path Feedback Routing

1. **Path 0 — Runtime Transient Resolution (`path_0_runtime_resolution`, `0` Code Edits):**
   Online transient uncertainty — `status == "unknown"` command receipts reconciled via `mcp.query_command_status(command_id=...)`, spatial occlusion re-observation within episode budget, or governed HITL operator clarification/takeover (`src/sira/hitl.py`) — resolves online without mutating skill code. Unreconciled `pending_unknown` blocks subsequent actuation fail-closed.
2. **Path 1 — Inner-Loop CaP Policy Evolution (`path_1_policy_evolution`, `seen_dev` ONLY):**
   When `VariationEnvelope.allows_inner_loop_evolution` is `True` (all receipts in batch have `split_kind == "seen_dev"`) and sensors/actuators meet their contracts, `EvolutionEngine` repairs failing CaP subroutines from structured attribution & regression memory until `ObjectiveVerdict.satisfied` promotes a frozen SHA-256 skill to EKB `main`. **Any non-`seen_dev` receipt anywhere in an evidence batch routes immediately to `quarantined_eval` (`allow_code_evolution=False`).**
3. **Path 2 — Outer-Loop System Diagnosis (`path_2_system_diagnosis`, Immediate Circuit-Breaker):**
   When `ExecutionEvidence` surfaces an infrastructure/reset/verifier fault or non-repairable `perception` / `device` fault (or hits the stagnation ceiling), `TriPathRouter` halts Stage-1 evolution immediately (zero wasted blind LLM repair iterations, and immediate break before resetting subsequent Gate-2 seeds), emits a structured `SystemDiagnosisReport`, and routes the defect to Plane 1–4 engineering via `beads` (`bd create`).

---

## 2. Four-Plane Ownership & Hard Boundaries

```text
┌──────────────────────────────────────────────────────────────────────────────────────┐
│  Optional External Console · ui/ (`sira-ui`, strictly one-way from `src/sira/`)      │
│  [Workspace Switcher] · [Operations] [Skills & Knowledge] [Benchmarks] [Audit]       │
└───────────────────┬──────────────────────────────────────────────┬───────────────────┘
                    │ public SIRA REST                             │ camera / 3D Twin
┌───────────────────▼──────────────────────────────────────────────┼───────────────────┐
│  Plane 4 · Pure-Stdlib SIRA CaP Governance & Evolution Core      │                   │
│  (`src/sira/`: 100% Python stdlib, `ALLOWED_SIRA_CORE_MODULES`)  │                   │
│                                                                  │                   │
│  • `Objective` · `EvolutionEngine` · `ExecutableKnowledge`       │                   │
│  • `GovernedRuntime` (`0` LLM) · `ExecutionEvidence` · `TriPath` │                   │
│  • `sandbox.py` + `robo_std.py` (pure side-effect-free SE3 math) │                   │
│  • `journal.py` (SQLite WAL) · `attribution.py` · `hitl.py`      │                   │
│  • `universal_prompt.py` (`<= 60` lines, zero task coaching)     │                   │
└───────────────────────────────────┬──────────────────────────────┼───────────────────┘
                                    │ MCP JSON-RPC 2.0 (`mcp_tools_sha256`)
┌───────────────────────────────────▼──────────────────────────────▼───────────────────┐
│  Plane 3 · Canonical SIRA MCP Encapsulation (`canonical_mcp_host.py` +               │
│            `evidencescene_bridge.py` / `zenoh_mcp_driver.py`, ONE place system-wide) │
│  • Encapsulates Plane-1 `RobotDriver` + Plane-2 `EvidenceScene` into ONE MCP schema  │
│  • Dynamically syncs post-reset `EmbodimentSpec`, `urdf_sha256`, & `frame_id`        │
│  • Zero manipulation macros · Zero vision/RGB access inside actuation handlers       │
└───────────────────▲──────────────────────────────────────────────▲───────────────────┘
                    │ `SceneClient` (`es.service.v1`)              │ `RobotDriver` / Zenoh
┌───────────────────┴──────────────────────────┐  ┌────────────────┴───────────────────┐
│  Plane 2 · Independent Spatial Perception    │  │  Plane 1 · Edge Robot / Simulator  │
│  (`evidencescene` v0.13+ 4D Spatial Engine)  │  │  (`robot-ros2` or `drivers/` <=800)│
│                                              │◄─┤                                    │
│  • Calibrated RGB-D + cursor `RobotState`    │  │  • Hardware/sim bus & pure URDF IK │
│  • Orthogonal 3D queries & Top-K 6D contacts │  │  • Batch URDF-IK feasibility filter│
│  • Tri-state `clear / blocked / unknown`     │  │  • Local joint/workspace interlocks│
│  • Zero URDF/IK · Zero task verbs/actuation  │  │  • `command_id` receipt ledger     │
└──────────────────────────────────────────────┘  └────────────────────────────────────┘
```

### Plane Boundary Invariants
- **Plane 1 (`src/sira/robot_driver.py`, `benchmarks/drivers/*.py <= 800 LOC`, `robot-ros2`):** Implements ONLY the 5-method `RobotDriver` contract (`get_embodiment_spec`, `reset`, `read_raw_sensors`, `step_actuators`, `verify_episode`, plus optional `query_command_status` / `get_episode_identity`). Owns URDF FK/IK and local `limit_refusal` safety interlocks. Zero `McpServer`, zero `cv2`/`torch`/VLM imports, zero `*_SYSTEM_PROMPT`s.
- **Plane 2 (`evidencescene v0.13+`):** Owns calibrated multi-camera 3D/4D reconstruction, first-class geometric `RobotSpec` / cursor-bound `RobotState` (FK'd world link capsules, effector poses, held entities), and orthogonal cursor-pinned spatial queries (`es_get_scene_summary`, `es_query_pixels`, `es_observe_roi`, `es_query_affordances`, `es_register_receptacle`, `es_propose_drop_slots`, `es_check_swept_clearance`, `es_query_articulation`, `es_query_precision_feature`, `es_verify_relocation`). Returns `"unknown"` honestly on occlusion or cursor eviction; never fabricates geometry.
- **Plane 3 (`src/sira/canonical_mcp_host.py`, `src/sira/evidencescene_bridge.py`):** Exposes atomic hardware primitives (`get_robot_state`, `preview_motion`, `move_arms`, `set_gripper`, optional `move_base`/`set_body`, `go_home`, `hold`, `query_command_status`) and read-only `es_*` spatial tools under strict closed `inputSchema`/`outputSchema` (`<= 200`-char tool descriptions). Composite manipulation macros (`pick_*`, `place_*`, `grasp_*`, `push_*`, `pull_*`, `insert_*`, `stack_*`, `pour_*`, `spiral_seat`, `wm_verify_*`, `detect_objects`) are forbidden system-wide.
- **Plane 4 (`src/sira/`):** 100% pure Python stdlib. Policies run inside `execute_sandboxed_python` (`SAFE_BUILTINS` + `math` + read-only side-effect-free `robo` namespace from `src/sira/robo_std.py` + contract-checked `skills.invoke(...)`), with closed `outputSchema` key tracking (`_ContractTrackedDict`) catching undeclared dictionary key reads at runtime.

---

## 3. Four-Zone Project Workspaces & Two-Phase CaP Lifecycle

Every deployment or benchmark evaluation runs inside an isolated workspace `workspaces/<workspaceId>/` managed by `WorkspaceRegistry` (`src/sira/workspace_registry.py`) and driven via `tools/run_cap_workspace.py`:

1. **`workspaces/<id>/knowledge/` (Git EKB):**
   - Exploration and repair commits stay on isolated `session/<embodiment>/<task>-<ts>` branches.
   - Merging `--no-ff` to `main` and tagging `policy/vX.Y.Z` requires: (a) autonomous Stage-1 LLM authorship verified against `traces/llm_calls.jsonl` AST/SHA lineage, (b) `human_interventions == 0`, and (c) full `ObjectiveVerdict.satisfied == True` across `verify_seeds` and `regression_cases`.
2. **`workspaces/<id>/runtime/` (SQLite WAL & Split Quarantine):**
   - `stage1_evolution.sqlite` / `stage2_online_eval.sqlite`: ACID `Intent-Before-Dispatch` ledgers (`src/sira/journal.py`).
   - `stage1_exposure.json`: transactional task/seed exposure manifest enforcing zero overlap between Stage-1 development seeds and Stage-2 `unseen_blind` / `full_official_frozen` evaluations.
3. **`workspaces/<id>/traces/` (Append-Only Audit Logs):**
   - `llm_calls.jsonl` (untruncated Stage-1 prompts, raw responses, and extracted sources; Stage 2 appends `0` rows) and `mcp_wire.jsonl`.
4. **`workspaces/<id>/recordings/` (Empirical Evidence):**
   - `sira-evidence-*.json` (`ExecutionEvidence`), `system-diagnosis-*.json` (`SystemDiagnosisReport`), and Stage-2 evaluation receipts `cap_eval_<split>_<ts>.json`.

---

## 4. Governed HITL Takeover, Clarification & Authority Arbitration (`src/sira/hitl.py`)

When an online policy encounters physical disturbance or visual ambiguity (`Path 0` -> `Path 1` distillation, see [ADR 0005](docs/decisions/0005-hitl-stage-resumption-and-clarification.md)):
- **Exclusive Control Authority:** Host actuation arbitrates exclusive `control_owner` (`"policy"` vs. `"operator"`), blocking operator commands until actuator stop is host-confirmed (`takeover_unconfirmed`) and blocking handback (`return_control`) while any non-idempotent command remains `unknown`.
- **Zero-Intervention Promotion Rule:** Assisted episodes record `human_interventions >= 1` and can never promote directly to EKB `main`. Distilled `CorrectionRecord`s mint `RegressionCase(requires_unassisted_replay=True)` so revised `0`-LLM skills must pass unaided (`human_interventions == 0`) across original, perturbed, and historical control layouts.

---

## 5. Static CI Anti-Bypass Gates (`make check-stdlib` & `make check-arch`)

`tools/check_arch.py` enforces SIRA's architectural invariants statically on every CI and test run:
1. **`[stdlib]` & `[ui-isolation]`:** Plane-4 core and `ui/python/sira_console/` use 100% Python stdlib; `src/sira/` never imports `ui/` or `benchmarks/`.
2. **`[sira-core-allowlist]`, `[sira-core-file-loc]`, `[sira-core-total-loc]`:** Rejects any unapproved `.py` file in `src/sira/` and enforces tight per-file and total LOC ceilings across all core modules.
3. **`[core-purity]` & `[robo-std-purity]`:** Verifies zero benchmark/embodiment/object tokens across all Six-Primitive and Plane-3/4 core modules, and zero I/O or MCP references in `robo_std.py`.
4. **`[driver-allowlist]`, `[driver-loc]`, `[driver-purity]`:** Enforces `<= 800` LOC (including inherited helpers), zero MCP/vision/LLM imports, and zero strategy prompts across `benchmarks/drivers/`.
5. **`[forbidden-macro]`, `[tool-desc-cap]`, `[actuation-no-rgb]`, `[prompt-cap]`:** Blocks manipulation macros, `> 200`-char tool descriptions, RGB access in actuation handlers, and `> 60`-line or object-coached universal prompts.
6. **`[zero-llm-runtime]` & `[six-primitive-wiring]`:** Statically proves `governed_runtime.py` imports zero LLM/evolution/prompt modules, `evolution_engine.py` binds `UNIVERSAL_CAP_SYSTEM_PROMPT`, and `tools/run_cap_workspace.py` dispatches Stage 1 and Stage 2 strictly through `Objective`, `EmbodiedWorld`, `GovernedRuntime`, and `TriPathRouter`.
