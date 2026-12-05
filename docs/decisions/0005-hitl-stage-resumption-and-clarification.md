# ADR 0005: Generalized HITL Stage Resumption, Zone Placement Contract, and Live Policy-Initiated Clarification Pauses

- **Status:** Accepted
- **Date:** 2026-12-02
- **Related:** `AGENTS.md`, `docs/architecture.md` (§2.4), `0004-spatial-state-contract-v1.md`

---

## 1. Pre-Change Producer & State Ownership Audit (`AGENTS.md` Rule #3)

Before extending SIRA's Human-in-the-Loop (HITL) subsystem (`src/sira/hitl.py`, `src/sira/sandbox.py`, `src/sira/agent_engine.py`, `ui/src/execution.tsx`), existing state and producer ownership on `main` is partitioned across three authorities:

| Authority | Existing Modules | Owned State & Outputs | Existing Boundaries & Gaps Identified |
| :--- | :--- | :--- | :--- |
| **Perception Owner** | Host Scene Sensor / EvidenceScene (`get_scene_objects`, `observe_scene`, `SpatialSnapshot`) | Observed objects (`id`, `world_m`, `height_above_table_m`, `grasped`, `appearance`, `observable_ambiguous`), named `zones`, `step_seq`, and `SceneCursor`. | **Preserved:** Never fabricates hidden labels to disambiguate identical objects. |
| **Host Actuation & Control Arbitration** | `SceneHostDriver` (`MuJoCoSO101HostDriver`, `FixtureHostDriver`, `HttpHostDriver`, `StandaloneSimHostApp`) | `control_owner` (`"policy"` vs `"operator"`), `stopped` hold confirmation (`request_takeover`), drift-checked `operator_pick_object`, `operator_manual_action`, `return_control`, and `pending_unknown_commands` ledger. | **Gap 1:** Supports bounded `operator_pick_object` when gripper is empty, but lacks a documented `operator_place_object` capability when the operator takes over while already holding an object (e.g., to correct a wrong destination zone). |
| **SIRA Policy & HITL Governance** | `HITLSessionController` + `GovernedMCPProxy` + `CorrectionStore` + `RegressionSuite` + `SiraAgentEngine` | Pre-dispatch pause gate (`pending_proposal`), SQLite WAL intent journal, `CorrectionRecord` persistence, 3-way semantic disposition (`skill_defect`, `order_override`, `clarification_needed`), and offline `0`-LLM compilation. | **Gap 2:** `return_control` unconditionally raised `_HandbackSupersedeError` and ran hardcoded `_complete_placement_after_grasp`, dropping downstream policy stages (such as non-idempotent `activate_workstation` + `query_command_status` reconciliation) and preventing in-place continuation after inspection pauses.<br>**Gap 3:** Policies returning `{"status": "clarification_required"}` or calling `request_operator_confirmation` during live execution exited straight into `verify_task` and failed instead of pausing in `awaiting_clarification` for live operator binding and resumption. |

---

## 2. Decisions

### 2.1 Five-Mode Generalized Stage Resumption & Cross-Stage Journal Continuity

When `return_control(disposition=..., resumption_mode=..., destination_zone=...)` succeeds at the host (`control_owner == "policy"`, zero `pending_unknown_commands`), `HITLSessionController` constructs a non-fabricated `hitl_resume` context strictly from live host state (`robot_after`, `scene_after`) and factual execution history (`committed_non_idempotent_tools`, `operator_actions`), then selects a resumption strategy deterministically:

1. **`continue_paused_call` (In-Place Stack Continuation):**
   - **When:** Explicitly requested (`resumption_mode="continue_paused_call"`) or auto-selected when the operator performed zero physical motion changes during takeover (e.g., paused before motion to inspect, or reconciled an `unknown` non-idempotent receipt via `reconcile_command`).
   - **Drift Gate:** Re-reads live `robot` and `scene`; if the paused call's inferred target object or end-effector pose drifted beyond `max_drift_m` (`25 mm` default) without explicit force override, handback blocks in-place dispatch (`status="resumption_blocked_scene_drift"`) with zero robot motion.
   - **Execution:** Clears `_handback_signal` and wakes `_before_mcp_call` so the live Python stack continues directly from the paused MCP call through all remaining policy stages. If zero corrective actuations occurred, `human_interventions` is not incremented as a skill defect.
2. **`policy_resume_hook` (`def resume_policy(mcp, params):`):**
   - **When:** The active policy defines an AST-compliant `def resume_policy(mcp, params):` entry point.
   - **Execution:** Terminates the superseded `run_policy` frame and invokes `resume_policy(proxy, {**run_params, "hitl_resume": resume_ctx})` on the **same `GovernedMCPProxy` instance**, preserving `non_idempotent_counts`, `pending_unknown`, SQLite WAL `journal_entries`, and call budgets so committed non-idempotent actions are never duplicated.
3. **`stateful_policy_reentry` (State-Conditioned `run_policy`):**
   - **When:** Static AST analysis (`inspect_policy_resumption_capabilities`) confirms `run_policy` explicitly inspects `hitl_resume` (branching on live `grasped_object_id` / placed state rather than resetting or opening the gripper unconditionally).
   - **Execution:** Re-invokes `run_policy(proxy, {**run_params, "hitl_resume": resume_ctx})` on the **same `GovernedMCPProxy`** without resetting the environment.
4. **`ast_post_stage_continuation` (Pure-Stdlib AST Stage-Tail Continuation for Unstructured Policies):**
   - **When:** Active policy is an unstructured sequential `run_policy` without `resume_policy` or `hitl_resume` checks, and live state indicates an intermediate stage has been completed by the operator (either holding an object ready for placement + downstream stages, or having placed/released an object onto a target zone with post-placement stages such as `activate_workstation` + `query_command_status` still remaining).
   - **Execution:** Pure-stdlib AST transformation preserves read-only observation/setup bindings (applying explicit operator `selected_zone_id` if overridden), elides the superseded acquisition prefix (up through grasp + lift) or pick-and-place prefix (up through release + zone retract), validates the sliced module through `check_mcp_policy_ast`, and executes all remaining policy statements on the **same `GovernedMCPProxy`**. Zero fake MCP receipts are ever synthesized.
5. **`resume_from_grasp` / `operator_completed_full_task` (Fallback):**
   - **When:** Reactive takeover with no active policy source, `verify_task` already satisfied on handback, or policy structures that have no remaining post-stage AST statements.

### 2.2 Host Capability Contract: Bounded Zone Placement (`operator_place_object`) (`AGENTS.md` Rule #11)

To support two-step **`Select zone -> Place held object`** when an operator intervenes during a placement stage while the gripper already holds an object:

- **Method Signature:**
  `operator_place_object(*, takeover_id: str, zone_id: str, expected_step_seq: int | None = None, expected_zone_world_m: Sequence[float] | None = None, max_drift_m: float = 0.025, command_id: str = "") -> dict[str, Any]`
- **HTTP Transport Route (`StandaloneSimHostApp` <-> `HttpHostDriver`):** `POST /takeover/place`
- **Host Preconditions & Safeguards:**
  1. Requires `control_owner == "operator"` and matching `takeover_id` (otherwise `status="takeover_unconfirmed"`, zero motion).
  2. Requires empty `pending_unknown_commands` (otherwise `status="unreconciled_unknown_command"`, zero motion).
  3. Requires a currently held object (`grasped_object_id is not None`; otherwise `status="precondition_failed"`).
  4. Verifies `zone_id` exists in live `scene["zones"]` (`status="zone_not_observed"` if absent) and XY drift from `expected_zone_world_m` does not exceed `max_drift_m` (`status="target_identity_drift"` with zero motion if shifted).
  5. Transits above `zone_id`, descends to placement height, opens gripper (`open_ratio=1.0`), retracts safely under host workspace/joint `limit_refusal` bounds, and independently verifies release (`grasped_object_id is None`) and XY placement proximity (`verified_placement: bool`).
- **Evidence Boundary:** Implemented across `FixtureHostDriver` (`evidence_source="fixture"`), `MuJoCoSO101HostDriver` (`evidence_source="simulator"`), and `HttpHostDriver` / `StandaloneSimHostApp`. Physical-robot placement primitives require separate hardware qualification (`evidence_source="physical_robot"`).

### 2.3 Live Policy-Initiated Clarification Pauses (`awaiting_clarification`) & Bidirectional Contract

1. **Dual Entry Triggers (Embodiment-Agnostic + Interactive MCP):**
   - **Structured Return Contract (works on every MCP backend with zero extra tools):** When `run_policy` returns a mapping with `status in ("clarification_required", "paused_for_operator")`, `HITLSessionController` pauses the live job in `state = "awaiting_clarification"` instead of terminating and failing `verify_task`.
   - **Interactive Tool Intercept (`request_operator_confirmation`):** When a live HITL policy calls `request_operator_confirmation(reason=..., candidates=[...])`, `HITLSessionController` pauses inside the governed call (`state = "awaiting_clarification"`) and resumes the waiting stack frame directly once the operator confirms an option.
2. **Ownership & Non-Fabrication Invariant:**
   - Entering `awaiting_clarification` snapshots live `scene` (`step_seq`, candidate `world_m` coordinates) and `robot`, and emits `pending_clarification` (`ClarificationRequest` + candidate descriptors) with `authoritative_scene_state: False`.
   - Operator confirmation binds **order/task intent** (`confirmed_target_id`, `confirmed_zone_id`, or `selected_option`) and never alters host perception labels or fabricates hidden scene attributes.
3. **Drift-Checked Resolution (`resolve_clarification`):**
   - Refuses resolution if any non-idempotent command has an `unknown` receipt (`status="clarification_blocked_unreconciled"`).
   - Re-reads live scene and verifies that any bound `confirmed_target_id` is still observed and has not moved more than `max_drift_m` (`25 mm`) since the clarification snapshot; on drift, returns `status="target_identity_drift"` with zero robot motion and refreshes `pending_clarification` with updated live coordinates so the operator re-confirms.
   - Journals the operator binding in `agent_journal.sqlite` (`origin="operator_clarification"`) and resumes execution on the **same `GovernedMCPProxy`** with `params["operator_clarification"] = {"request_id": ..., "selected_option": ..., "confirmed_target_id": ..., "confirmed_zone_id": ..., "authoritative_scene_state": False}`.
   - Completing a job via policy-requested clarification records `status="completed_with_clarification"` (`clarification_resolutions == 1`, `human_interventions == 0` unforced takeovers) without filing a false `skill_defect` against a skill that properly asked on an unobservable distinction.
4. **Closed-Loop Offline Distillation for `clarification_needed`:**
   - `CorrectionStore.render_prompt_corrections_block` instructs offline synthesis to both (a) return `clarification_required` without guessing when candidate objects are observably indistinguishable and `params.get("operator_clarification")` is absent, and (b) bind `confirmed_target_id` from live `get_scene_objects()` and complete the task when `params.get("operator_clarification")` is supplied.
   - `SiraAgentEngine._run_unaided_verification_trial` verifies the unprompted clarification gate (`0` guesses) and, when candidate objects and `verify_task` are present, verifies two-phase resumption with a simulated `operator_clarification` binding so promoted clarifying skills are proven end-to-end executable.

---

## 3. Non-Ideal Physical Working Environment: Interference, Human Clearance & Robot Self-Correction

Real physical cells experience continuous environmental interference, sensor imperfections, and contact exceptions rather than clean static rollouts. To mimic the complete physical workflow without conflating `simulator` evidence with `physical_robot` hardware approval:

### 3.1 Producer & State Ownership Under Physical Interference

| Authority | Owned Physical / Epistemic Responsibility | Strict Non-Fabrication & Safety Boundary |
| :--- | :--- | :--- |
| **Host Physics & Disturbance Engine** (`MuJoCoSO101HostDriver`, `FixtureHostDriver`) | True body poses (`xpos`), servo backlash (`±0.5°`), grasp contact & mid-carry slip physics (`grasp_slip_drop`), mid-approach external bumps (`external_object_bump`), zone obstructions (`zone_obstruction`), non-idempotent timeouts, and human physical tabletop actions (`clear_zone_obstruction`, `move_object_into_workspace`, `clear_camera_occlusion`). | Explicitly tagged `evidence_source="simulator"` (or `"fixture"`) with `active_disturbances` metadata; never claimed as `physical_robot` execution. |
| **Perception Owner** (`get_scene_objects`, EvidenceScene) | Camera-observable object poses (with bounded RGB-D measurement noise when `sensor_noise=True`), zone occupancy (`occupied_zones` derived strictly from observed objects), and `status="insufficient_observability"` / `occluded_object_ids` when line-of-sight is blocked (`camera_occlusion`). | **Never leaks hidden ground-truth poses of occluded objects**; policies must re-observe after occlusion clears. |
| **SIRA Governance & Closed-Loop Skills** (`HITLSessionController`, `GovernedMCPProxy`, `SiraAgentEngine`) | Proactive exception pauses (`paused_for_operator` on obstructed zones, unreachable dropped objects, or persistent occlusion), **mandatory fresh perception re-scan gate** (`rescan_required_before_resume`) whenever physical scene state changes, 4-way disposition (`skill_defect`, `robot_recovery_defect`, `order_override`, `clarification_needed` / `external_exception`), and disturbed-replay verification. | Blocks robot resumption until a fresh post-clearance perception scan confirms `observability == "ok"` and updates `step_seq`; requires `0` interventions across disturbed replays before marking a `robot_recovery_defect` resolved. |

### 3.2 Two-Tier Resolution: Robot Self-Correction vs. Human Intervention

1. **Robot-Recoverable Physical Disturbances (Autonomous `O(0)` Closed-Loop Correction):**
   - **Mid-approach object displacement (`external_object_bump`) & sensor/servo noise (`sensor_noise + backlash`):** Closed-loop skills re-observe object XY at hover height, verify `get_robot_state()["grasped_object_id"]` immediately after closing the gripper, and autonomously re-align and re-grasp (bounded retry `<= 2`) instead of transporting an empty jaw.
   - **Mid-transport slip (`grasp_slip_drop` within workspace `[0.10, 0.34] m`):** Closed-loop skills check `grasped_object_id` after lift and transit; if dropped inside reachable workspace, the robot opens the gripper, re-observes the dropped pose, re-grasps, and completes placement unaided.
   - **Transient camera occlusion (`camera_occlusion` with `transient_polls`):** Skills honor `GovernedMCPProxy` perception blocks (`insufficient_observability`), retract/hold safely (`go_home`), and re-query `get_scene_objects()` until visibility is restored—never acting blindly on stale coordinates.
2. **Non-Automatable Physical Exceptions (Fail-Closed Pause -> Human Physical Clearance -> Mandatory Re-Scan -> Stage Resumption):**
   - **Destination zone obstructed (`zone_obstruction`):** When another object occupies the target zone (`station_pad` / `target_zone_a`), the robot halts in safe hover and returns `{"status": "paused_for_operator", "reason": "destination_zone_obstructed", ...}` (zero collision). The human physically clears the obstruction, SIRA executes a **mandatory perception re-scan** confirming the zone is clear, and the policy resumes placement + downstream `activate_workstation` directly!
   - **Dropped/displaced object outside workspace reach (`r > 0.34 m`):** Rather than triggering repeated `limit_refusal` faults, the skill pauses (`reason="target_out_of_workspace_reach"`). Once the human moves the object back into the reachable envelope and re-scans perception, the policy resumes acquisition and finishes the job.
   - **Persistent camera occlusion:** Robot pauses safely until the human clears line-of-sight and confirms a fresh unoccluded observation.

### 3.3 Host Interference & Human Tabletop Action Contract (`apply_physical_interference`)

- **Method:** `apply_physical_interference(*, kind: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]` (HTTP `POST /takeover/interference`, Console `POST /api/execution/interference`).
- **Supported `kind` values:**
  - *Environmental disturbances / presets:* `"configure_environment"` (`sensor_noise`, `domain_randomization`, `arm_bump_on_approach`, `arm_slip_on_transit`, `zone_obstruction`, `camera_occlusion`), `"bump_object"`, `"force_grasp_slip"`, `"obstruct_zone"`, `"occlude_camera"`.
  - *Human physical tabletop actions (mark `rescan_required=True` in `HITLSessionController`):* `"human_clear_zone"`, `"human_move_object_into_workspace"`, `"human_clear_occlusion"`, `"reset_disturbances"`.
- **Safe Unwanted-Object Release (`operator_manual_action(action="release_held")`):** Lifts cleanly, transits to an unobstructed tabletop staging coordinate outside named destination zones and away from other objects (when `mode="set_aside"`), lowers gently, opens the jaw, retracts, and verifies `grasped_object_id is None`.

---

## 4. Host-Evaluated Action Readiness & Persona Separation (SIRA → Ticos)

To avoid both UI button sprawl and brittle pick-and-place ontology assumptions in SIRA/Ticos:

1. **Host-Owned Action Readiness (`get_operator_actions` / `GET /takeover/actions`)**: Each host driver (`MuJoCoSO101HostDriver`, `FixtureHostDriver`, `HttpHostDriver`, or `ticos-edge`) evaluates its own physical interlocks and returns flat action descriptors `{action_id, label, target_kind, target_id, enabled, blocked_reason, variant, dispatch}`. `HITLSessionController.get_available_operator_actions()` adds only governance-layer `rescan_scene` gating without assuming grippers, zones, or domain ontologies.
2. **Re-Entrant State-Guarded Skills by Construction**: Synthesized SIRA skills guard each stage by live observable state (`get_robot_state()`, `get_scene_objects()`) and non-idempotent journal receipts so a single `Resume` action works uniformly after operator intervention.
3. **Three-Persona UI Separation**:
   - **Live Execution (`/execution` = Ticos operator cockpit):** Calm, single-focus job bar + active intervention card + one-button `Return control & finish job`.
   - **Simulator Fault Injector (`LiveContext` viewport toolbar):** Dev/research physical disturbance and tabletop clearance controls live on the simulator pane (`simAvailable`), never inside operator job controls.
   - **Offline Triage & Compilation (`Train`):** Recorded operator interventions surface in `Train` for engineering triage and unaided `0`-LLM skill compilation.

### Workcell qualification pilot

The host owns capability discovery, resets and execution receipts. The configured acceptance runner owns held-out scenarios and verdicts. The release registry owns frozen source and the active release for the workcell workspace. Transfer reuses source, required methods, acceptance criteria identity and held-out cases. Each receiving workspace runs its own qualification before activating its local release. Fixture and simulator qualification use the existing headless Engine service. Each service owns one workcell workspace. Physical qualification remains a separate host procedure.

The coffee pilot exports a suite-bearing release through `GET /v1/releases/package`. Pass that package to `POST /v1/releases/qualify` on the receiving Engine service. The service checks task identity, policy and criteria digests, required methods and configured non-idempotent actions. It executes the frozen cases locally and activates the version on a passing verdict. Repeating a successful qualification for the same active package returns the stored verdict after a current contract check. Older releases continue to run in their original workspace. Export requires an acceptance run that recorded its suite.

Supply a stable `shift_id` when retrying `POST /v1/shift/run`. Frozen shifts bind the local qualification and order list before dispatch. Completed order receipts can be read on retry. An interrupted dispatch without a final receipt requires host reconciliation. The command journal describes what SIRA requested. The host owns the physical outcome.

For HITL correction compilation, local fixture and MuJoCo hosts provide a separate verification driver instance. The compiler pins its MCP client to that instance for synthesis observations, seeded resets, disturbance injection and verification. A host without an isolated verification capability reports the missing capability through the existing compile result. Training evidence includes the receiving host's evidence source.

### Shared workcell execution and interrupted shifts

All cooperating controllers for one workcell use the same local workspace on a filesystem with process locks. The Engine owns admission to execution, the pinned order and its local receipt. The Console reserves the same workcell during a command and retains it while its Training or Execution worker is active or awaiting an operator. An idle Console releases the reservation. The host owns command identity, terminal status and execution counts. The perception owner and post-run evaluator continue to supply their own evidence. A host completion alone cannot certify the business outcome of a lost order.

A frozen shift records the pending order before reset or dispatch. Read the pending command from Engine health, then call `POST /v1/shift/reconcile` with its `command_id` (Console clients use `/api/shift/reconcile`). This only queries the bound host. After a terminal receipt, submit the original shift and queue to resume at the next unfinished order. An unavailable host, changed identity or nonterminal reply leaves the workcell blocked. A host that has lost its own record requires external host-side recovery. Controllers on different machines or separate workspaces need host-side arbitration.

Correction compilation freezes the candidate after rehearsal on configured layouts and controls. The independent simulator then resets the task to a fresh seed selected after synthesis. The acceptance record contains that seed, the candidate digest and the host verdict. A failing holdout leaves the correction open. Clarification tests bind an alternate candidate on the holdout and verify the placed object reported by the host.
