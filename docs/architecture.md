# SIRA System Architecture: MCP-Native Transactional Governance & Git-Versioned Executable Knowledge Base

**SIRA** (*Self-Improvement for Robot Agents*) is a pure-Python-stdlib architecture for **embodiment-agnostic, crash-recoverable, and auditable robot code-policy agents** across simulators and physical robots.

Unlike demonstration-based imitation policies or unguarded coding-agent loops that mix exploration prose, actuation, and unverified skills, SIRA enforces **strict separation of ownership**, **MCP-based heterogeneous embodiment discovery**, **transactional SQLite governance for non-idempotent actions**, and a **Git-versioned Executable Knowledge Base**.

---

## 1. End-to-End Four-Plane Decoupled Systems Architecture

```text
┌──────────────────────────────────────────────────────────────────────────────────────┐
│  Optional External Console · ui/ (`sira-ui`, strictly one-way from core)             │
│  [Train] [Execution (HITL)] [3D Twin & Cameras] [Skills] [Knowledge] [MCP] [Audit]   │
└───────────────────┬──────────────────────────────────────────────┬───────────────────┘
                    │ public SIRA REST                             │ binary cam / 3D Twin
┌───────────────────▼──────────────────────────────────────────────┼───────────────────┐
│  Plane 4 · Pure-Stdlib SIRA Governance & Evolution Engine        │                   │
│  (`src/sira/`: 100% Python 3.10 stdlib, zero robot-specific code)│                   │
│                                                                  │                   │
│  4A. Online Transactional Runtime (`0` Online LLM Calls)         │                   │
│      • SHA-256 Frozen Policy + Restricted AST Sandbox            │                   │
│      • `GovernedMCPProxy` + SQLite WAL Intent-Before-Dispatch    │                   │
│      • Query-First Crash Reconciliation + HITL Takeover Gate     │                   │
│  4B. Verifier-Guided Offline Evolution (Bounded Budget)          │                   │
│      • Public-SDK `ActiveProbe` + Closed-Loop Sim Calibration    │                   │
│      • Multi-Hypothesis `RepairScreener` (AST Subroutine Repair) │                   │
│      • Independent Verifier + `0`-Act Shadow + `0`-HITL Filter   │                   │
│  4C. Four-Zone Governed Workspace (`workspace/`)                 │                   │
│      1. `knowledge/` (Git EKB: runtime `FACTS.md`/`FORBIDDEN.md`,│                   │
│         `session/*` -> `--no-ff` `main`, `stale_contract` gate)  │                   │
│      2. `runtime/` (SQLite WAL)  3. `traces/`  4. `recordings/`  │                   │
└───────────────────────────────────┬──────────────────────────────┼───────────────────┘
                                    │ in-process MCP JSON-RPC 2.0  │ cameras / 3D Twin
┌───────────────────────────────────▼──────────────────────────────▼───────────────────┐
│  Plane 3 · SIRA Zenoh-to-MCP Encapsulation (`src/sira/zenoh_mcp_driver.py`, `sira`)  │
│  • Configured via `workspace/robots.json`; dynamically discovers `manifest_json`     │
│  • Encapsulates Zenoh topics in-process into native `MCPServer` + SHA-256 digest     │
│  • Serves live camera JPEGs, `SpatialSnapshot`, & 4x4 3D Twin STL mesh transforms    │
└───────────────────▲──────────────────────────────────────────────▲───────────────────┘
                    │ `robots/<id>/scene/*`                        │ `robots/<id>/{kinematics,cameras/*,cmd}`
┌───────────────────┴──────────────────────────┐  ┌────────────────┴───────────────────┐
│  Plane 2 · Independent Spatial Perception    │  │  Plane 1 · Edge Robot Execution    │
│  (`EvidenceScene` Subscriber on Zenoh Bus)   │  │  (`robot-ros2` + `zenoh-bridge`)   │
│                                              │◄─┤                                    │
│  • Subscribes raw `CompressedImage` + TF     │  │  • Real-time actuator bus & FK/IK  │
│  • Publishes 3D `SpatialSnapshot` & ESTM     │  │  • Local joint/speed/load/deadman  │
│  • Freshness cursor (`age_s`) & Schur rank   │  │    safety interlocks (`0` net lag) │
│  • Zero actuation · Zero state fabrication   │  │  • Cooperative `command_id` ledger │
└──────────────────────────────────────────────┘  └────────────────────────────────────┘
```

---

## 2. Core Architectural Principles

### 2.1 Dynamic MCP Embodiment Discovery (`src/sira/mcp_protocol.py`)
Different robot morphologies expose fundamentally different control and sensing APIs (single-arm IK/gripper, bimanual arms, dexterous 16-DoF hands, mobile bases, humanoids, external appliances). Instead of hardcoding a fixed domain verb list, SIRA communicates with robot backends via standard **MCP JSON-RPC 2.0** (`initialize`, `tools/list`, `tools/call`, `resources/list`, `resources/read`, over Streamable HTTP `/mcp` or Stdio):
- The backend declares its native tool JSON Schemas and MCP safety annotations (`readOnlyHint`, `idempotentHint`, `destructiveHint`, `traxRequiresReconciliation`).
- SIRA dynamically computes `mcp_tools_sha256`, binds the AST sandbox whitelist strictly to the discovered tools, and grounds every LLM prompt directly in the live schema.
- Backends enforce **pre-motion hard safeguards** (workspace reach and joint-limit checks) and return structured `limit_refusal` diagnostics *before* moving actuators.

During exploration, the host owns action replies and perception results. The sandbox records each call in order. The training engine owns round identity, the probe’s returned findings, and the prompt used for synthesis. Train displays those records alongside the current host scene. A stored movement acknowledgement alone does not establish that the task succeeded.

### 2.2 Transactional Safety Governance (`src/sira/journal.py`, `GovernedMCPProxy`)
Online execution of compiled Python policies runs deterministically inside a pure-stdlib AST sandbox with **zero online LLM calls**. For any MCP tool annotated `idempotentHint: false` or `destructiveHint: true`:
1. **Intent-Before-Dispatch**: SIRA commits an ACID SQLite WAL intent row (`Journal.claim`) *before* dispatching `tools/call`.
2. **Query-First Reconciliation**: If a transport timeout or crash leaves a receipt `unknown`, blind retry is forbidden; the policy must reconcile state via `query_command_status` (or equivalent host status tool).
3. **Four-Layer Fault Attribution**: Failures are classified deterministically into `perception`, `policy` (`ast_sandbox_violation`, `duplicate_non_idempotent`, `unreconciled_unknown_ack`), `control` (`backend_limit_refusal`, `task_verification_failed`), or `device`.

### 2.3 Four-Zone Workspace & Git-Versioned Executable Knowledge Base (`src/sira/knowledge_base.py`)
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

### 2.4 Governed Operator Takeover, Handback, and Correction Distillation (`src/sira/hitl.py`)

When an online `O(0)` Python code policy encounters an execution-stage mistake or ambiguity, SIRA enables governed human-in-the-loop (HITL) intervention without breaking three-owner separation, transactional safety journaling, or zero-intervention skill verification.

#### Producer & State Ownership During HITL Operations

| Owner | Module / Authority | Owned State & Outputs | Boundaries & Prohibitions |
| :--- | :--- | :--- | :--- |
| **Perception Owner** | Host Scene Sensor / EvidenceScene (`get_scene_objects`, `SpatialSnapshot`) | Authoritative observed object poses (`id`, `world_m`, `height_above_table_m`, `grasped`, observable `appearance` / `confidence`), monotonic `step_seq`, and spatial `cursor`. | Never fabricates hidden labels to disambiguate visually identical objects; operator clicks highlight observed targets without rewriting perception truth. |
| **SIRA Policy & HITL Governance** | `HITLSessionController` + `GovernedMCPProxy` + `RegressionSuite` (`src/sira/hitl.py`, `sandbox.py`, `regression.py`) | Pre-dispatch pause gate (`pending_proposal`), live policy-initiated clarification pauses (`awaiting_clarification` / `resolve_clarification`), 5-mode stage resumption (`continue_paused_call`, `policy_resume_hook`, `stateful_policy_reentry`, `ast_post_stage_continuation`, `resume_from_grasp`), SQLite WAL intent journaling across policy and operator commands, `CorrectionRecord` persistence (`workspace/recordings/corrections/`), 3-way semantic disposition, `ClarificationRequest` emission, and offline `0`-LLM skill revision. | Never claims the robot has stopped from local thread suspension alone (`takeover_unconfirmed` blocks operator actuation until host ack); never fabricates MCP receipts during resumption; never promotes a run with `human_interventions > 0` to `verified_main`. |
| **Host Actuation & Control Arbitration** | `SceneHostDriver` (`MuJoCoSO101HostDriver`, `FixtureHostDriver`, `StandaloneSimHostApp` / `HttpHostDriver`) | Exclusive `control_owner` (`"policy"` vs `"operator"`), actuator hold confirmation (`stopped=True`), pre-motion workspace/drift checks, bounded `operator_pick_object`, `operator_place_object`, & `operator_manual_action`, and `return_control` command-ledger reconciliation. | Rejects policy actuation (`control_held_by_operator`) while operator holds control; rejects operator actuation (`takeover_unconfirmed`) without active takeover; blocks handback (`handback_blocked_unreconciled`) if any non-idempotent command receipt is `unknown`. |

#### Host Takeover, Placement & Handback Capability Contracts (See [ADR 0005](decisions/0005-hitl-stage-resumption-and-clarification.md))

1. **`get_control_authority()`** (read-only): Returns `control_owner` (`"policy"` | `"operator"`), `takeover_id`, `stopped`, `step_seq`, `evidence_source`, `grasped_object_id`, `ee_pos_m`, and `pending_unknown_commands`.
2. **`request_takeover(takeover_id, reason)`**: Commands actuators to hold their current configuration, verifies settled state, switches `control_owner = "operator"`, and returns `status="host_confirmed_takeover"` with a fresh robot and scene snapshot. If the host cannot confirm a stop/hold, SIRA enters `takeover_unconfirmed` and blocks operator dispatch.
3. **`operator_pick_object(takeover_id, object_id, expected_step_seq, expected_world_m, max_drift_m, command_id)`**: Requires active `takeover_id` and zero `pending_unknown_commands`. Verifies that `object_id` exists in the current scene, the gripper does not hold another object, and XY position drift from the operator's highlighted selection does not exceed `max_drift_m` (otherwise returning `status="target_identity_drift"` with zero motion so the operator re-selects). Executes the host's bounded pick routine and independently checks `grasped_object_id == object_id` and lift clearance (`verified_hold`).
4. **`operator_place_object(takeover_id, zone_id, expected_step_seq, expected_zone_world_m, max_drift_m, command_id)`**: Requires active `takeover_id`, zero `pending_unknown_commands`, and a currently grasped object. Verifies `zone_id` exists in live `scene["zones"]` within `max_drift_m` of `expected_zone_world_m`, places and releases the held object under host workspace safeguards, and independently checks release and zone placement accuracy (`verified_placement`).
5. **`operator_manual_action(takeover_id, action, params, command_id)`**: Executes governed manual/teleoperation primitives (`move_ee`, `jog_ee`, `set_gripper`, `release_held`, `go_home`, `reconcile_command`) under `control_owner == "operator"`, enforcing the same pre-motion workspace and joint `limit_refusal` safeguards as policy calls. `release_held` (`mode="set_aside"` | `"in_place"`) safely sets an unwanted held object onto an unobstructed tabletop staging spot (or opens the jaw in place) and verifies `grasped_object_id is None` before picking the intended target.
6. **`return_control(takeover_id, reconcile_command_ids)`**: Queries host receipts for any outstanding commands; refuses handback if any non-idempotent command remains `unknown`. Otherwise transitions `control_owner = "policy"` and returns fresh `robot` and `scene` observations so SIRA can resume via `continue_paused_call`, `resume_policy(mcp, params)`, stateful `run_policy`, AST post-stage continuation (including downstream non-idempotent stages like `activate_workstation`), or post-grasp placement fallback while preserving continuous SQLite WAL journaling.
7. **Declarative Operation Deduction (`deduce_operations` & `execute_deduced_operation` in `src/sira/hitl.py`)**: Derives immediate valid affordances and minimal multi-step prerequisite chains (`[Step 1] → [Step 2] → [Effect]`) via bounded BFS over atomic operator `(preconditions, effects)` specs, re-verifying live perception and drift before each step so the console UI visualizes deduced operations without hardcoded state-combination logic.

#### Live Policy-Initiated Clarification & Three-Way Correction Disposition

- **Live Clarification Pause (`awaiting_clarification`):** When a policy returns `{"status": "clarification_required" | "paused_for_operator"}` or invokes `request_operator_confirmation` during live execution, `HITLSessionController` pauses the job with `authoritative_scene_state=False` rather than failing `verify_task`. Operator resolution via `resolve_clarification` validates zero `pending_unknown_commands` and `<= max_drift_m` candidate stability before resuming on the same `GovernedMCPProxy` (`status="completed_with_clarification"`).
- **`skill_defect` (Repeatable Policy Bug -> Regression + Skill Revision):** When the task specified object $X$ or zone $Z_1$ and the policy proposed acting on object $Y$ or zone $Z_2$, SIRA records the pre-intervention observation, proposed call, operator selection/trajectory, and verified outcome in a `CorrectionRecord`, mints a `RegressionCase(requires_unassisted_replay=True)`, and feeds the structured correction into the next `SiraAgentEngine` synthesis round.
- **`order_override` (Order-Scoped Intent Change):** When the operator intentionally chose a different object or zone for the current order only, SIRA records the override on the job receipt (`completed_with_order_override`) without creating a skill-defect regression case.
- **`clarification_needed` (Unobservable Distinction -> Bidirectional Clarify + Execute):** When observable scene features cannot distinguish candidate objects, SIRA emits a `ClarificationRequest` (`authoritative_scene_state=False`) so revised skills both ask the operator when unprompted and execute the bound `confirmed_target_id` when `params["operator_clarification"]` is supplied.
- **Non-Ideal Physical Interference, Human Clearance & Robot Self-Correction ([ADR 0005 §3](decisions/0005-hitl-stage-resumption-and-clarification.md)):** Host drivers model physical disturbances (`external_object_bump` mid-approach, `grasp_slip_drop` mid-transport, `zone_obstruction`, `camera_occlusion` -> `insufficient_observability`, and `sensor_noise + backlash`) alongside human tabletop actions (`human_clear_zone`, `human_move_object_into_workspace`, `human_clear_occlusion`). SIRA enforces a **mandatory perception re-scan gate** (`rescan_scene`) before resuming after any physical scene modification, and verifies revised `robot_recovery_defect` skills under active disturbance injection (`0` human interventions).
- **Zero-Intervention Acceptance Rule:** Assisted completions record `human_interventions >= 1` (`RegressionCase.replay_outcome -> "assisted"`). A correction is marked resolved only when the revised `0`-LLM skill completes unaided (`human_interventions == 0`) on the original layout, moved/swapped object layouts, active disturbance profiles (when applicable), and previously passing control scenarios. Simulator qualification (`evidence_source="simulator"`) is kept explicitly separate from physical-robot teleoperation and safety-rated stop qualification (`evidence_source="physical_robot"`).

## 3. Systematic Comparison vs. RAX (`arXiv:2610.22496`)

| Architectural Dimension | RAX (`arXiv:2610.22496`) | **SIRA (Ours)** |
| :--- | :--- | :--- |
| **Embodiment Interface** | Frontend–Backend split via MCP + 4-axis docs | **MCP JSON-RPC 2.0 + SHA-256 Contract Binding + 3-Owner Separation** (Perception / Policy Governance / Host Actuation) |
| **Non-Idempotent Actions & Crash Recovery** | Interactive online takeover on exception; no transactional intent ledger | **ACID SQLite WAL Intent-Before-Dispatch + Query-First Reconciliation** (auto-enforced from MCP `idempotentHint: false`) |
| **Perception Ownership** | Coding agent synthesizes 3D RGB-D perception pipelines | **Host-owned authoritative perception** (zero fabricated parallel estimators; deterministic 4-layer attribution) |
| **Knowledge & Memory Governance** | LLM-authored `PROGRESS.md` / `TIPS.md` + versioned skill repo | **Runtime-owned `FACTS.md` & `FORBIDDEN.md` (anti-hallucination) + Git-gated `session/* -> main` Executable Knowledge Base** |
| **Contract Drift & Sim-to-Real Safety** | Unattended execution evidence on session branch | **Automatic `stale_contract` invalidation on MCP schema drift + `simulator -> physical_robot` evidence-tier downgrade** |
| **Core Runtime Dependencies** | Containerized coding agent + backend stack | **100% pure Python stdlib core** (`make check-stdlib` enforced); optional simulator backends isolated |

---

## 4. Calibrated Bimanual + RGB MCP Embodiment Contract (Dual ARX X5 / RoboDojo)

To evaluate unmodified `SiraAgentEngine` on heterogeneous bimanual manipulation without task-specific controllers or simulator ground-truth leakage, `benchmarks/robodojo_trax/mcp_embodiment.py` exposes the simulated Dual ARX X5 workstation as a task-agnostic MCP JSON-RPC 2.0 server (`MCPServer`).

### 4.1 Producer & State Ownership Separation

| Owner | Module / Authority | Owned State & Outputs | Forbidden Inputs / Prohibitions |
| :--- | :--- | :--- | :--- |
| **Perception Owner** | `CalibratedVisionOwner` (`benchmarks/robodojo_trax/mcp_embodiment.py`) | Camera intrinsics/extrinsics derived strictly from robot/camera configuration (`camera_config.yml`, `template.py`, `X5A.urdf`), open-vocabulary 2D detections (`LocalDetector`), background-agnostic `cv2.grabCut` foreground contours (with analytical 3D URDF robot-arm projection excluded), planar homography projection onto `z = table_z_m + plane_z_offset_m`, and crop-level open-vocabulary part localization (`detect_object_parts`). | Never reads `scene_layout.json`, `scene_query`, PhysX contact reports (`get_gripper_contact`), task IDs, reward functions, or `terminal-criteria.json`. Zero hardcoded object tables, mesh dimensions, or table-color HSV masks. |
| **SIRA Policy & Governance** | `SiraAgentEngine` + `GovernedMCPProxy` (`src/sira/agent_engine.py`, `src/sira/sandbox.py`, unmodified) | Dynamic MCP discovery (`mcp_tools_sha256`), active exploration probes (`run_probe(mcp)`), deterministic AST-sandboxed policy compilation (`run_policy(mcp, params)`), SQLite WAL intent-before-dispatch journaling (`agent_journal.sqlite`), query-first reconciliation, 4-layer attribution, and Git-versioned `ExecutableKnowledgeBase`. | Zero raw simulator RPC access; zero Python `import` or `_private` attributes in sandboxed policies; zero online LLM calls when executing frozen promoted skills (`O(0)` inference). |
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

### Journaled Café policy recovery

In the MuJoCo Café path the simulator owns observations, cup confirmation and physical command receipts. A Python policy selects a cup and issues SDK calls. SIRA owns the durable logical run, the original order and destination, the selected cup, and the association between an effect and its host command ID. Restarting an attempt must retain these identities. Delivery and order closure need the original host receipt when their outcomes are uncertain. The journal may retain a finished policy result after confirmed delivery and closure. Each new logical order uses its own run ID.

The journaled SDK binds a logical run to the policy digest, deployment configuration, order and destination. Retries share the first command prefix even when the outer attempt ID changes. Cup selection is pinned on the first cup-specific operation. A mismatched target, an uncertain host outcome, or a legacy effect with no original job binding yields `reconciliation_required`, which the shift controller treats as unresolved. Python policies continue to use their existing SDK calls. The reusable implementation is in [PolicyRecovery](../src/sira/recovery.py).
