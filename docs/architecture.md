# TRAX System Architecture: MCP-Native Transactional Governance & Git-Versioned Executable Knowledge Base

**TRAX** (*Transactional Robot Action Execution*) is a pure-Python-stdlib architecture for **embodiment-agnostic, crash-recoverable, and auditable robot code-policy agents** across simulators and physical robots.

Unlike demonstration-based imitation policies or unguarded coding-agent loops that mix exploration prose, actuation, and unverified skills, TRAX enforces **strict separation of ownership**, **MCP-based heterogeneous embodiment discovery**, **transactional SQLite governance for non-idempotent actions**, and a **Git-versioned Executable Knowledge Base**.

---

## 1. End-to-End Three-Layer Headless Core + Optional External Console

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│  Optional External Console · ui/ (`trax-ui`, detached from core)   │
│  Full-viewport pure-English Light+ IDE (zero imports from `trax` -> UI)     │
│  [Train] [Execution (HITL)] [Skills] [Knowledge] [Diagnostics] [MCP] [Gov]  │
└────────────────────────────────────┬────────────────────────────────────────┘
                                     │ consumes public TRAX & MCP APIs only
┌────────────────────────────────────▼────────────────────────────────────────┐
│  Core Layer 3 · Unified MCP-Native Agent Engine (src/trax/agent_engine.py)  │
│                                                                             │
│  01. MCP Discovery       initialize + tools/list + resources/list (SHA-256) │
│  02. Active Exploration  Multi-turn LLM writes & executes `run_probe(mcp)`  │
│  03. Policy Compilation  Compiles findings + KB into `run_policy(mcp, p)`   │
│  04. Governed Execution  AST Gate + GovernedMCPProxy + SQLite Intent Journal│
│  05. 4-Layer Attribution policy / control / perception / device -> Diff Fix │
└───────────────┬────────────────────────────────────────────┬────────────────┘
                │                                            │
┌───────────────▼──────────────────────────┐  ┌──────────────▼────────────────┐
│  Layer 2 · Four-Zone Governed Workspace  │  │ Layer 1 · Heterogeneous Robot │
│  (src/trax/knowledge_base.py, journal.py)│  │ Backends via MCP JSON-RPC 2.0 │
│                                          │  │ (src/trax/mcp_protocol.py)    │
│  1. workspace/knowledge/ (Git Repo)      │  │                               │
│     • FACTS.md      (Runtime-owned)      │  │ • LeRobot SO-101 6-DoF MuJoCo │
│     • FORBIDDEN.md  (4-Layer dedup)      │  │   (`move_ee`, `set_gripper`,  │
│     • probes/*.py   (Executed probes)    │  │    `move_joints`, `go_home`,  │
│     • policies/*.py (Task policies)      │  │    `activate_workstation`,    │
│     • skills/<emb>/ (SKILL.md + skill.py)│  │    `query_command_status`,    │
│       - session/* branches -> verified   │  │    `verify_task`, 4 cameras,  │
│         `--no-ff` merge to `main` + tag  │  │    pre-motion limit_refusal)  │
│                                          │  │ • Tabletop 6-DoF MuJoCo Sim   │
│  2. workspace/runtime/   (SQLite WAL)    │  │ • LIBERO / Robosuite Suites   │
│     • agent_journal.sqlite (ACID)        │  │ • Physical Robot MCP Bridge   │
│     • mcp_journal.sqlite   (ACID)        │  │   (HTTP `/mcp` or Stdio)      │
│                                          │  │                               │
│  3. workspace/traces/    (JSONL Audit)   │  │ Backend owns: drivers, IK,    │
│     • llm_calls.jsonl (full prompt/resp) │  │ perception, hard safeguards,  │
│     • mcp_wire.jsonl  (raw JSON-RPC 2.0) │  │ and independent verification. │
│                                          │  │                               │
│  4. workspace/recordings/ (Episodes)     │  └───────────────────────────────┘
│     • <run_id>.json   (shadow replay)    │
└──────────────────────────────────────────┘
```

---

## 2. Core Architectural Principles

### 2.1 Dynamic MCP Embodiment Discovery (`src/trax/mcp_protocol.py`)
Different robot morphologies expose fundamentally different control and sensing APIs (single-arm IK/gripper, bimanual arms, dexterous 16-DoF hands, mobile bases, humanoids, external appliances). Instead of hardcoding a fixed domain verb list, TRAX communicates with robot backends via standard **MCP JSON-RPC 2.0** (`initialize`, `tools/list`, `tools/call`, `resources/list`, `resources/read`, over Streamable HTTP `/mcp` or Stdio):
- The backend declares its native tool JSON Schemas and MCP safety annotations (`readOnlyHint`, `idempotentHint`, `destructiveHint`, `traxRequiresReconciliation`).
- TRAX dynamically computes `mcp_tools_sha256`, binds the AST sandbox whitelist strictly to the discovered tools, and grounds every LLM prompt directly in the live schema.
- Backends enforce **pre-motion hard safeguards** (workspace reach and joint-limit checks) and return structured `limit_refusal` diagnostics *before* moving actuators.

### 2.2 Transactional Safety Governance (`src/trax/journal.py`, `GovernedMCPProxy`)
Online execution of compiled Python policies runs deterministically inside a pure-stdlib AST sandbox with **zero online LLM calls**. For any MCP tool annotated `idempotentHint: false` or `destructiveHint: true`:
1. **Intent-Before-Dispatch**: TRAX commits an ACID SQLite WAL intent row (`Journal.claim`) *before* dispatching `tools/call`.
2. **Query-First Reconciliation**: If a transport timeout or crash leaves a receipt `unknown`, blind retry is forbidden; the policy must reconcile state via `query_command_status` (or equivalent host status tool).
3. **Four-Layer Fault Attribution**: Failures are classified deterministically into `perception`, `policy` (`ast_sandbox_violation`, `duplicate_non_idempotent`, `unreconciled_unknown_ack`), `control` (`backend_limit_refusal`, `task_verification_failed`), or `device`.

### 2.3 Four-Zone Workspace & Git-Versioned Executable Knowledge Base (`src/trax/knowledge_base.py`)
Data in `workspace/` is partitioned strictly by mutability, durability, and audit role:
1. **`workspace/knowledge/` (Independent Git Repository — Executable Knowledge Base)**:
   - **`FACTS.md` (Runtime-Owned, LLM Read-Only)**: Objective physical measurements and MCP contract facts extracted deterministically from live telemetry and backend refusals—preventing LLM reflection hallucinations from poisoning memory.
   - **`FORBIDDEN.md` (4-Layer Attribution Deduplicated)**: Compact negative-constraint ledger keyed by `(embodiment, layer, code, summary)` so bounded context never forgets prior safety violations.
   - **`probes/` & `policies/`**: Every executed exploration probe and policy iteration is committed on an isolated `session/<embodiment>/<task>-<ts>` Git branch.
   - **`skills/<embodiment>/<skill_name>/SKILL.md + skill.py`**: Only policies passing AST preflight + independent `verify_task=PASS` + zero non-idempotent violations are promoted via `--no-ff` merge onto protected `main` with an immutable `verified/...` tag.
   - **Automatic Contract-Drift & Evidence-Tier Governance**: Skills whose `mcp_tools_sha256` diverges from the live backend are quarantined as `stale_contract`; `simulator` skills loaded onto a `physical_robot` backend are automatically downgraded to `advisory_sim_prior` until re-verified on real hardware.
2. **`workspace/runtime/` (SQLite WAL)**: ACID transactional command ledgers (`agent_journal.sqlite`, `mcp_journal.sqlite`), strictly excluded from Git.
3. **`workspace/traces/` (Append-Only JSONL)**: Complete untruncated LLM prompts/responses (`llm_calls.jsonl`) and raw MCP JSON-RPC 2.0 wire exchanges (`mcp_wire.jsonl`).
4. **`workspace/recordings/`**: Per-run verification snapshots and telemetry for zero-actuation `recorded_data` shadow regression.

---

### 2.4 Governed Operator Takeover, Handback, and Correction Distillation (`src/trax/hitl.py`)

When an online `O(0)` Python code policy encounters an execution-stage mistake or ambiguity, TRAX enables governed human-in-the-loop (HITL) intervention without breaking three-owner separation, transactional safety journaling, or zero-intervention skill verification.

#### Producer & State Ownership During HITL Operations

| Owner | Module / Authority | Owned State & Outputs | Boundaries & Prohibitions |
| :--- | :--- | :--- | :--- |
| **Perception Owner** | Host Scene Sensor / EvidenceScene (`get_scene_objects`, `SpatialSnapshot`) | Authoritative observed object poses (`id`, `world_m`, `height_above_table_m`, `grasped`, observable `appearance` / `confidence`), monotonic `step_seq`, and spatial `cursor`. | Never fabricates hidden labels to disambiguate visually identical objects; operator clicks highlight observed targets without rewriting perception truth. |
| **TRAX Policy & HITL Governance** | `HITLSessionController` + `GovernedMCPProxy` + `RegressionSuite` (`src/trax/hitl.py`, `sandbox.py`, `regression.py`) | Pre-dispatch pause gate (`pending_proposal`), SQLite WAL intent journaling across policy and operator commands, `CorrectionRecord` persistence (`workspace/recordings/corrections/`), 3-way semantic disposition, `ClarificationRequest` emission, and offline `0`-LLM skill revision. | Never claims the robot has stopped from local thread suspension alone (`takeover_unconfirmed` blocks operator actuation until host ack); never promotes a run with `human_interventions > 0` to `verified_main`. |
| **Host Actuation & Control Arbitration** | `SceneHostDriver` (`MuJoCoSO101HostDriver`, `FixtureHostDriver`, `StandaloneSimHostApp` / `HttpHostDriver`) | Exclusive `control_owner` (`"policy"` vs `"operator"`), actuator hold confirmation (`stopped=True`), pre-motion workspace/drift checks, bounded `operator_pick_object` & `operator_manual_action`, and `return_control` command-ledger reconciliation. | Rejects policy actuation (`control_held_by_operator`) while operator holds control; rejects operator actuation (`takeover_unconfirmed`) without active takeover; blocks handback (`handback_blocked_unreconciled`) if any non-idempotent command receipt is `unknown`. |

#### Host Takeover & Handback Capability Contracts

1. **`get_control_authority()`** (read-only): Returns `control_owner` (`"policy"` | `"operator"`), `takeover_id`, `stopped`, `step_seq`, `evidence_source`, `grasped_object_id`, `ee_pos_m`, and `pending_unknown_commands`.
2. **`request_takeover(takeover_id, reason)`**: Commands actuators to hold their current configuration, verifies settled state, switches `control_owner = "operator"`, and returns `status="host_confirmed_takeover"` with a fresh robot and scene snapshot. If the host cannot confirm a stop/hold, TRAX enters `takeover_unconfirmed` and blocks operator dispatch.
3. **`operator_pick_object(takeover_id, object_id, expected_step_seq, expected_world_m, max_drift_m, command_id)`**: Requires active `takeover_id` and zero `pending_unknown_commands`. Verifies that `object_id` exists in the current scene, the gripper does not hold another object, and XY position drift from the operator's highlighted selection does not exceed `max_drift_m` (otherwise returning `status="target_identity_drift"` with zero motion so the operator re-selects). Executes the host's bounded pick routine and independently checks `grasped_object_id == object_id` and lift clearance (`verified_hold`).
4. **`operator_manual_action(takeover_id, action, params, command_id)`**: Executes governed manual/teleoperation primitives (`move_ee`, `jog_ee`, `set_gripper`, `go_home`) under `control_owner == "operator"`, enforcing the same pre-motion workspace and joint `limit_refusal` safeguards as policy calls.
5. **`return_control(takeover_id, reconcile_command_ids)`**: Queries host receipts for any outstanding commands; refuses handback if any non-idempotent command remains `unknown`. Otherwise transitions `control_owner = "policy"` and returns fresh `robot` and `scene` observations so TRAX can advance directly to remaining stages (for example, resuming placement onto the target zone when the operator already grasped the intended object) so the operator solves the live job only once.

#### Three-Way Correction Disposition & Closed-Loop Verification

- **`skill_defect` (Repeatable Policy Bug -> Regression + Skill Revision):** When the task specified object $X$ (e.g., `green_cylinder`) and the policy proposed acting on object $Y$ (`red_cylinder`), TRAX records the pre-intervention observation, proposed call, operator selection/trajectory, and verified outcome in a `CorrectionRecord`, mints a `RegressionCase(requires_unassisted_replay=True)`, and feeds the structured correction into the next `TraxAgentEngine` synthesis round.
- **`order_override` (Order-Scoped Intent Change):** When the operator intentionally chose a different object for the current order only, TRAX records the override on the job receipt (`completed_with_order_override`) without creating a skill-defect regression case.
- **`clarification_needed` (Unobservable Distinction):** When observable scene features cannot distinguish candidate objects, TRAX emits a `ClarificationRequest` (`authoritative_scene_state=False`) so revised skills ask the operator rather than guessing.
- **Zero-Intervention Acceptance Rule:** Assisted completions record `human_interventions >= 1` (`RegressionCase.replay_outcome -> "assisted"`). A correction is marked resolved only when the revised `0`-LLM skill completes unaided (`human_interventions == 0`) on the original layout, moved/swapped object layouts, and previously passing control scenarios. Simulator qualification (`evidence_source="simulator"`) is kept explicitly separate from physical-robot teleoperation and safety-rated stop qualification (`evidence_source="physical_robot"`).

## 3. Systematic Comparison vs. RAX (`arXiv:2610.22496`)

| Architectural Dimension | RAX (`arXiv:2610.22496`) | **TRAX (Ours)** |
| :--- | :--- | :--- |
| **Embodiment Interface** | Frontend–Backend split via MCP + 4-axis docs | **MCP JSON-RPC 2.0 + SHA-256 Contract Binding + 3-Owner Separation** (Perception / Policy Governance / Host Actuation) |
| **Non-Idempotent Actions & Crash Recovery** | Interactive online takeover on exception; no transactional intent ledger | **ACID SQLite WAL Intent-Before-Dispatch + Query-First Reconciliation** (auto-enforced from MCP `idempotentHint: false`) |
| **Perception Ownership** | Coding agent synthesizes 3D RGB-D perception pipelines | **Host-owned authoritative perception** (zero fabricated parallel estimators; deterministic 4-layer attribution) |
| **Knowledge & Memory Governance** | LLM-authored `PROGRESS.md` / `TIPS.md` + versioned skill repo | **Runtime-owned `FACTS.md` & `FORBIDDEN.md` (anti-hallucination) + Git-gated `session/* -> main` Executable Knowledge Base** |
| **Contract Drift & Sim-to-Real Safety** | Unattended execution evidence on session branch | **Automatic `stale_contract` invalidation on MCP schema drift + `simulator -> physical_robot` evidence-tier downgrade** |
| **Core Runtime Dependencies** | Containerized coding agent + backend stack | **100% pure Python stdlib core** (`make check-stdlib` enforced); optional simulator backends isolated |

---

## 4. Calibrated Bimanual + RGB MCP Embodiment Contract (Dual ARX X5 / RoboDojo)

To evaluate unmodified `TraxAgentEngine` on heterogeneous bimanual manipulation without task-specific controllers or simulator ground-truth leakage, `benchmarks/robodojo_trax/mcp_embodiment.py` exposes the simulated Dual ARX X5 workstation as a task-agnostic MCP JSON-RPC 2.0 server (`MCPServer`).

### 4.1 Producer & State Ownership Separation

| Owner | Module / Authority | Owned State & Outputs | Forbidden Inputs / Prohibitions |
| :--- | :--- | :--- | :--- |
| **Perception Owner** | `CalibratedVisionOwner` (`benchmarks/robodojo_trax/mcp_embodiment.py`) | Camera intrinsics/extrinsics derived strictly from robot/camera configuration (`camera_config.yml`, `template.py`, `X5A.urdf`), open-vocabulary 2D detections (`LocalDetector`), background-agnostic `cv2.grabCut` foreground contours (with analytical 3D URDF robot-arm projection excluded), planar homography projection onto `z = table_z_m + plane_z_offset_m`, and crop-level open-vocabulary part localization (`detect_object_parts`). | Never reads `scene_layout.json`, `scene_query`, PhysX contact reports (`get_gripper_contact`), task IDs, reward functions, or `terminal-criteria.json`. Zero hardcoded object tables, mesh dimensions, or table-color HSV masks. |
| **TRAX Policy & Governance** | `TraxAgentEngine` + `GovernedMCPProxy` (`src/trax/agent_engine.py`, `src/trax/sandbox.py`, unmodified) | Dynamic MCP discovery (`mcp_tools_sha256`), active exploration probes (`run_probe(mcp)`), deterministic AST-sandboxed policy compilation (`run_policy(mcp, params)`), SQLite WAL intent-before-dispatch journaling (`agent_journal.sqlite`), query-first reconciliation, 4-layer attribution, and Git-versioned `ExecutableKnowledgeBase`. | Zero raw simulator RPC access; zero Python `import` or `_private` attributes in sandboxed policies; zero online LLM calls when executing frozen promoted skills (`O(0)` inference). |
| **Host Actuation & Episode Owner** | `RoboDojoBimanualMCPHost` + native `RoboDojoSession` | Robot kinematics (`ArmFK` over `X5A.urdf`), single-arm `RobotSelfCollision` + inter-arm sphere clearance preflight, chunked dispatch via `chunk_step` (`joint_fk_rdp_significant_gripper_v2` with dense gripper transitions), per-step receipt reconciliation (`check_ack`), command status ledger (`query_command_status`), proprioceptive joint/finger-encoder state (`states`, `finger_positions_m`), and episode lifecycle (`reset_task`, `finish_episode`, `verify_task`). | Never auto-retries non-idempotent actions on unknown/partial receipts; never claims grasp/object state from command ACKs; `verify_task` finalizes the episode before reading native outcomes so evaluator scores can never be queried mid-episode. |

### 4.2 Host Capability Contracts

- **`get_robot_state()`** (`readOnlyHint=true`, `idempotentHint=true`, `traxInitialObservation=true`): Returns task `instruction`, `step_id`, `remaining_steps`, calibrated `table_z_m`, and per-arm proprioception (`joints_rad`, fingertip pinch midpoint `fingertip_xyz_m`, `in_jaw_yaw_rad`, `pitch_from_topdown_rad`, `gripper_cmd`, and measured encoder `finger_width_m`).
- **`detect_objects(queries, plane_z_offset_m, camera, threshold)`** (`readOnlyHint=true`, `idempotentHint=true`): Runs open-vocabulary detection for caller-supplied `queries` on the calibrated camera view, segments foreground inside each detection box via GrabCut (excluding projected robot links), and projects centroid, principal-axis extents (`extent_major_m`, `extent_minor_m`), and `major_axis_rad` onto `z = table_z_m + plane_z_offset_m` (`evidence_kind="planar_rgb_projection"`).
- **`detect_object_parts(bbox_px, part_queries, camera, threshold)`** (`readOnlyHint=true`, `idempotentHint=true`): Upscales a region of interest and runs open-vocabulary detection for caller-supplied directional/functional part queries, projecting matched part centers onto the support plane so policies can resolve object heading without category hardcoding.
- **`classify_crop(bbox_px, prompts, split_axis_rad, plane_z_offset_m, camera)`** (`readOnlyHint=true`, `idempotentHint=true`): Runs zero-shot local CLIP scoring (`0` online LLM calls) on `bbox_px` against caller-supplied `prompts`, or splits the crop along `split_axis_rad` into `positive_end` vs `negative_end` half-crops to score directional part appearances cleanly.
- **`move_eef(arm, x, y, z, in_jaw_yaw_rad, max_tilt_rad, gripper, transit_z, command_id)`** (`readOnlyHint=false`, `idempotentHint=true`): Setpoint motion tool that plans a robot-only Cartesian/quintic trajectory for `arm` (`"left"` or `"right"`), holding the peer arm stationary. Screens joint bounds, endpoint IK residual (`<= 3.5 mm`), continuous `RobotSelfCollision`, and inter-arm sphere clearance (`>= 20 mm`) **before** dispatching any command; violations return `{"status": "limit_refusal", "violated_limit": ...}` with zero physics steps. Transport/partial-ACK failures record `receipt="unknown"` in the host command ledger and block further actuation until `query_command_status` reconciles the state.
- **`set_gripper(arm, open_ratio, hold_steps, command_id)`** (`readOnlyHint=false`, `idempotentHint=true`): Setpoint gripper tool that smoothly ramps `arm` gripper opening to `open_ratio` (`[0.0, 1.0]`) and holds for `hold_steps`, returning measured `finger_width_m` (`sum(finger_positions_m[arm])`) so policies verify grasp stall vs. empty closure from proprioceptive encoders.
- **`go_home(transit_z, command_id)`** (`readOnlyHint=false`, `idempotentHint=true`): Lifts both arms cleanly to `transit_z` and returns to the open rest configuration (`q=0, gripper=1.0`) with full collision screening and receipt reconciliation.
- **`finish_episode(command_id, park_at_home)`** (`readOnlyHint=false`, `idempotentHint=false`, `destructiveHint=true`, `traxRequiresReconciliation=true`): Non-idempotent one-shot episode commit (journaled via `GovernedMCPProxy` SQLite WAL before dispatch). Optionally parks at verified open home through the native horizon and closes control dispatch cleanly, emitting `run.json`, `intent-*.json`, `receipt-*.json`, and `result.json` compatible with `full_skill_report.py`.
- **`query_command_status(command_id)`** (`readOnlyHint=true`, `idempotentHint=true`): Reconciles unknown or interrupted actuation outcomes from the host receipt ledger (`committed`, `partial_halt`, `not_dispatched`) plus live proprioceptive state.
- **`reset_task(task_id, seed)`** (`readOnlyHint=false`, `idempotentHint=true`, development mode only): Starts a fresh native simulator episode for `(task_id, seed)`. Disabled (`limit_refusal`) during single-episode published panel runs (`no_rollback=True`).
- **`verify_task(task_id)`** (`readOnlyHint=true`, `idempotentHint=true`, development mode only): Finalizes the active development episode (`finish_pilot`) and returns the upstream native evaluator verdict (`evaluation_outcome.json`). Once called, the episode is terminal and rejects further actuation, preventing mid-episode reward polling.
