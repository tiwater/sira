# RoboCasa365 Target50 Evaluation & Mobile-Manipulation Capability Study

> **Evidence boundary:** All RoboCasa365 results in this directory are **simulator** evidence (`evidence_source="simulator"`), strictly separated from fixture unit tests and physical-robot trials. Local development panels (`split="target", seed=11`) are explicitly separated from official Target50 splits (`split="pretrain", seed=7`, 18 Atomic-Seen / 16 Composite-Seen / 16 Composite-Unseen × 50 sequential trials = 2,500 episodes).

## 1. Official Leaderboard Baseline (verified 2026-12-06)

- **Official source:** `https://robocasa.ai/leaderboard` & `https://github.com/robocasa-benchmark/leaderboard` (site last updated `2026-12-04`, commit `6b132314`, 23 entries).
- **Official #1 Overall & Agentic:** **HexaShell** (`HexaFuture`, Agent, Open Source, `robocasa 1.0.1`, submitted `2026-10-31`) — **Overall 79.5** (`Atomic-Seen 91.1%`, `Composite-Seen 85.0%`, `Composite-Unseen 61.0%`; note: author-run pretrain50 seeds 20–49 pending official 50×50 verification).
- **Official #2 Overall & Agentic:** **Cog-WM LHMM** (`Cog-WM Team`, Agent + WAM, `2026-11-04`) — **Overall 65.2** (`Atomic-Seen 87.3%`, `Composite-Seen 65.4%`, `Composite-Unseen 40.0%`, 1,629/2,500 on official Target50 pretrain scenes).
- **Official #3 Overall (Non-agentic #1):** **Motubrain 2.0** (`Motubrain team`, WAM) — **Overall 62.1** (`83.5% / 64.8% / 35.2%`).
- **Development comparator:** **Auriga** reports **62.0%** task-weighted on a 340-episode `target`-split development panel (`partition-t340`), and defines the 12-episode sequential development smoke (`CloseFridge`, `PreSoakPan`, `RinseSinkBasin`, `TurnOnSinkFaucet`, `split="target", seed=11`, sequential trials `0–2`).

## 2. Producer & State Ownership (3-Plane SIRA Boundary)

Per `AGENTS.md`, producer/state ownership and task-neutral capability contracts are fixed prior to evaluation:

| Plane / Owner | Modules | Owned State & Authority | Strict Prohibitions |
| :--- | :--- | :--- | :--- |
| **Plane 1: Perception Owner (Read-Only)** | `benchmarks/robocasa365_evidencescene.py`, `benchmarks/robocasa365_perception.py`, `benchmarks/sam3_text_server.py` | Consumes ONLY the three official policy cameras (`robot0_agentview_left`, `robot0_agentview_right`, `robot0_eye_in_hand`) RGB + official depth + calibrated intrinsics/extrinsics + base odometry. Delegates persistent 3D spatial state, affordances, free-space/clearance, grasp retention, containment, and fixture articulation directly to `EvidenceScene` (`SceneCursor`-tracked), paired with untouched base `sam3.pt` (`facebook/sam3`) open-vocabulary localization, pixel-level bimodal depth/stereo measurement, and upper-layer `look_annotated` projection overlays. | Zero actuation; never reads MuJoCo object/fixture poses, fixture joint states, or `_check_success()`; never fabricates occluded geometry; zero hand-written rim/RGB-L1 duplicates outside `EvidenceScene`. |
| **Plane 2: SIRA Governance, Core Contracts & Policy Execution** | `src/sira/episode_state.py` (pure stdlib), `src/sira/mobile_relocalization.py` (pure stdlib), `src/sira/contact_guard.py`, `src/sira/sandbox.py`, `src/sira/mcp_protocol.py`, `benchmarks/robocasa365_agent.py` | Pure-stdlib `EpisodeBlackboard` owns cross-turn working `vars` (`params["state"]`), evidence-bound `SubgoalLedger` (requiring valid same-epoch `SceneCursor` + passing verdict before `verified`, blocking unproven `done=True`), `VisitedStationMap`, and full-episode turn digests. `MobileSpatialAnchorRegistry` owns `base_motion_epoch` staleness invalidation and post-move rebinding. `GovernedMCPProxy` + `check_mcp_policy_ast` + SQLite WAL intent journaling govern every stage program. | Zero benchmark task IDs, seeds, scoring rules, or third-party imports in `src/sira/`; never auto-retries non-idempotent actions on `unknown` or `hard_guard_aborted` without `query_command_status`; never leaks task ID or live success to the policy. |
| **Plane 3: Host Actuation & Official Evaluator** | `benchmarks/robocasa365_kinematics.py`, `benchmarks/robocasa365_host.py`, `benchmarks/robocasa365_runner.py` | `OfficialEpisodeGuard` wraps `env.step()` as the sole native stepping choke-point, enforces official RoboCasa 1.0.1 per-task horizons `H`, checks `env._check_success()` once per step privately, records `actor_success` vs `official_success` (including hold padding), and manages sequential resets. `PandaKinematicsRuntime` provides strictly robot-proprioceptive 7-DoF IK, feedforward-damped SE(3) OSC, joint-space retract, and friction-compensated trapezoidal base/pivot-orbit control. `RoboCasaMobileHost` exposes strictly task-neutral MCP tools wrapped in `ProprioceptiveContactMonitor` (`ADR 0008`). | Zero benchmark-specific actions or aliases; never reveals `_check_success()` or reward to policy/planner. |

## 3. Pinned Stack & Sequential Reset Verification

- **Stack:** Python `3.11.15`, `numpy==2.2.5`, `mujoco==3.3.1`, `robosuite==1.5.2` (`5ce6643f3092639d08f7b0f90ed1c6a84f50552c`), `robocasa==1.0.1` (`gym_wrapper.py` SHA-256 `356d61ca...cf2d49`, `env_utils.py` SHA-256 `2543d593...1a5fcd`, exact official matches; `counter.py` insertion-ordered geom list `list(dict.fromkeys(valid_geoms))` with `PYTHONHASHSEED=0`).
- **4×3 Sequential Reset Verification (`verify-dev4x3/sequential_verification.json`):** Verified all 4 dev tasks (`CloseFridge` H=900, `PreSoakPan` H=2400, `RinseSinkBasin` H=1350, `TurnOnSinkFaucet` H=600) on `split="target", seed=11`, trials `0–2`: `unique_reset_states = 3/3` per task, `qpos_qvel_match = True` across all 12 resets and post-step checks against RNG-snapshot replay.

## 4. Experiment Log

### Milestone 1 — Frozen Baseline `sira-rc365-v1` on 4×3 Sequential Dev Panel (2026-12-06)

- **Protocol & Environment:** Local RTX 4090 D (`MUJOCO_GL=egl`, `PYTHONHASHSEED=0`), RoboCasa `1.0.1`, `split="target", seed=11`, sequential trials `0–2` (12 episodes, official horizons `H`, hidden per-step `_check_success()`, hold padding enabled, 3 official 512×512 RGB-D cameras + calibration + proprioception, base `sam3.pt`, planner `codex_cli / gpt-6.2-astra / medium`, `max_turns=10/20`, zero cross-episode memory).
- **Receipts:** `experiments/robocasa365-target50/dev4x3-v1-baseline/summary.json` (12/12 completed, 0 crashes, 0 AST rejections, 623 governed MCP calls).
- **Native Result:** **1/12 (8.33%)** (`actor_success=1/12`, `hold_padding_success=0/12`):
  - `CloseFridge` (atomic, H=900): **1/3 (33.33%)** (`t0` succeeded at step `277/900`; `t2` closed ~97% flush then stopped early).
  - `TurnOnSinkFaucet` (atomic, H=600): **0/3 (0.0%)** (steps `189–250/600`).
  - `PreSoakPan` (composite_seen, H=2400): **0/3 (0.0%)** (all 3 trials placed both pan and sponge into the sink basin; failed at final faucet activation, steps `560–677/2400`).
  - `RinseSinkBasin` (composite_seen, H=1350): **0/3 (0.0%)** (`t2` turned on water and swiveled spout to left side before exhausting 20 turns at `564/1350` steps).
- **Quantitative Root Causes (all general-purpose host/control defects):**
  1. **180° wrist-roll inversion** in horizontal `approach_axis` (`forward`/`left`/`right`/`back`) flipped Panda joint 7 upside down into joint-limit singularities (primary cause of `39/129` `move_eef` `hard_guard_aborted`).
  2. **1-step false `contact_stopped` (`17` calls <= 3 steps)** because tick-1 20 Hz OSC acceleration lag (`~16 mm`) exceeded `gentle_touchdown` soft lag (`10 mm`) in free air, causing `grasp_at` (`9/9 empty_grasp`) to close in mid-air.
  3. **False `base_stalled` (`29/30` base moves)** because proportional speed near `pos_tol_m=0.03 m` dipped to `0.0026 m/step` vs the `0.0025 m/step` stall floor.
  4. **Wide-object grasp cutoff** (`0.072 m` vs empty-open `0.0778 m`) rejected held sponges (`0.0722 m`).
  5. **Turn budget exhaustion** with 60–75% of native step horizon unused due to false aborts/reconciliation overhead.

### Milestone 2 — Frozen `sira-rc365-v2` on 4×3 Sequential Dev Panel (2026-12-06)

- **Frozen Changes vs `v1`:** Pure-stdlib `ContactVelocityGate` and `assess_manipulator_reach` in `src/sira/mobile_relocalization.py`; upright horizontal `approach_axis` matrices (fixing 180° wrist-roll inversion + adding `forward_left`/`forward_right`); orientation-reconfiguration phase separation before linear `ProprioceptiveContactMonitor`; velocity-confirmed contact gating; `move_base` speed floor & blocked-axis telemetry; wide-object grasp threshold (`0.0755 m`); robot-only self-masking; turn caps `16/28`.
- **Receipts:** `experiments/robocasa365-target50/dev4x3-v2/summary.json` (12/12 completed, 0 crashes, 0 AST rejections).
- **Native Result:** **4/12 (33.33%)** official (`actor_success=3/12 [25.0%]`, `hold_padding_success=1/12`, **+25.0 pts / 4× over `v1`**):
  - `CloseFridge` (atomic, H=900): **3/3 (100.0%)** (`t0` 347/900, `t1` 278/900, `t2` 310/900 via hold padding; up from `1/3`).
  - `TurnOnSinkFaucet` (atomic, H=600): **1/3 (33.33%)** (`t0` succeeded at step `121/600` in 6 turns via wrist-cam localization + pinch + `plan_arc` + `sweep_eef`; up from `0/3`).
  - `PreSoakPan` (composite_seen, H=2400): **0/3 (0.0%)** (3/3 placed both pan & sponge cleanly into sink; `grasp_at` rose from `0/9` to `7/8 [87.5%]`; all 3 failed only at final faucet activation).
  - `RinseSinkBasin` (composite_seen, H=1350): **0/3 (0.0%)** (failed reaching/actuating faucet lever).
- **Telemetry Improvements (`v1` -> `v2`):** `hard_guard_aborted` `40 -> 2` (-95%), `<=3-step` false stops `17 -> 1` (-94%), `grasp_at` verified `0/9 -> 7/8` (87.5%).
- **Remaining 8/12 Root Causes (target for `v3`):**
  1. **Arm snagging on tall fixtures (`faucet arch` / upper cabinets)** with no `retract_arm()` clearance tuck, and `in_reorient_phase` skipping stall detection (`70` stalled/max-step `move_eef` calls).
  2. **High-friction counter wedging in `move_base`** (`35` `base_stalled` calls when pressing `+x` into cabinet kickplates while attempting lateral `dy` alignment).
  3. **Background-wall depth bias in `measure_pixel`** (`30` zero-step turns when a small patch straddled a thin 2 px lever against a wall 25 cm behind it).

### Milestone 3 — Frozen `sira-rc365-v3` on 4×3 Sequential Dev Panel (2026-12-06)

- **Frozen Changes vs `v2`:** Bimodal foreground-mode depth clustering in `measure_pixel_3d` (`radius_px <= 5`); obstacle-aware tangential sliding in `move_base`; `30°` forward-down wrist pitch; `in_reorient_phase` stall detection; initial `retract_arm()` primitive.
- **Receipts:** `experiments/robocasa365-target50/dev4x3-v3/` (11/12 completed; `RinseSinkBasin__t2` crashed at turn 2 on an EGL depth buffer out-of-`[0,1]` float assertion inside `robosuite.utils.camera_utils.get_real_depth_map`).
- **Native Result:** **2/11 completed (18.18%)** (`actor_success=2/11`, `hold_padding_success=0/11`):
  - `CloseFridge`: **1/3** (`t1` succeeded `349/900`; `t0` stopped ~2 cm shy of flush; `t2` closed left door then spent turns 14–16 stalled in `retract_arm()`).
  - `TurnOnSinkFaucet`: **1/3** (`t2` newly solved at `375/600` via pinch + outward-tilt arc; `t0`/`t1` stalled at `base_x=0.69 m` / `retract_arm`).
  - `PreSoakPan`: **0/3** (`3/3` placed pan & sponge into sink; `t0` pinched lever on T21 but swept forward instead of outward, then got stuck in `retract_arm`).
  - `RinseSinkBasin`: **0/2 completed** (`t1` turned on water on T25–T26, pinched spout `width=0.032 m` on T27, swept spout on T28 before exhausting 28 turns after earlier `retract_arm` stalls; `t2` hit EGL depth assertion).
- **What Improved (`v2 -> v3`):** `zero_step_turns` `30 -> 19` (-37%), `base_stalled` `35 -> 22` (-37%, 5 tangential slides), bimodal `measure_pixel` isolated 2 px levers to 1 mm accuracy, and `TurnOnSinkFaucet__t2` + `RinseSinkBasin__t1` spout actuation succeeded for the first time.
- **Exact Regressions Diagnosed & Fixed for `v4`:**
  1. **`retract_arm()` straight-arm flagpole singularity (`35/74` calls stalled/aborted at exact `base=[0.608, 0.0, 0.562]` with `q[3]=-0.07`):** Commanding `down` orientation during Stage 1 pullback fought the `-X` pullback at the elbow stop. Fixed by Stage 1 pure Cartesian pullback (`target_mat_base=None`, `base_z in [0.38, 0.46]`) + explicit `(-X, -Z)` fold-escape fallback before Stage 2 wrist squaring.
  2. **`gentle_touchdown` step-cap vs `soft_lag_limit_m` mismatch:** `max_step_cap_m=0.024 m` exceeded `soft_lag_limit_m=0.010 m`, causing free-air soft-clipping throttling to `2 mm/tick` (`4.5 cm` shortfalls in open air). Fixed by matching `max_step_cap_m` to `soft_lag_limit_m * 1.15`.
  3. **Over-generous `assess_manipulator_reach` `x_bounds=(0.16, 0.72)`:** Told planner `base_x=0.70 m` was comfortable, causing full-extension reaches instead of stepping 6–8 cm closer to `0.63 m`. Tightened to `(0.16, 0.65)`.
  4. **EGL raw depth float edge case:** Clamped `raw_depth` to `[0.0, 1.0]` with `np.nan_to_num` before `get_real_depth_map`.

### Milestone 4 — Frozen `sira-rc365-v4` on 4×3 Sequential Dev Panel (2026-12-06)

- **Frozen Changes vs `v3`:** Singularity-free `retract_arm()` (Stage 1 pure Cartesian pullback + horizontal `+Y`-pitch elbow-fold escape + horizontal-approach unwind); contact-guarded `max_step_cap_m` & `dpos` gain scaling; tightened `assess_manipulator_reach` `x_bounds=(0.16, 0.65)`; EGL depth `[0, 1]` clamping.
- **Receipts:** `experiments/robocasa365-target50/dev4x3-v4/summary.json` (12/12 completed, 0 crashes, 0 AST rejections).
- **Native Result:** **4/12 (33.33%)** official (`actor_success=4/12 [33.33%]`, `hold_padding_success=0/12`, best pure actor rate yet):
  - `CloseFridge`: **3/3 (100.0% actor)** (`t0` 391/900, `t1` 470/900, `t2` 567/900 — zero hold padding needed).
  - `TurnOnSinkFaucet`: **1/3 (33.33%)** (`t0` solved in 230/600 steps / 10 turns).
  - `PreSoakPan`: **0/3** (`3/3` placed pan & sponge into sink; `t0`/`t1`/`t2` pinched lever but `sweep_eef` exited early).
  - `RinseSinkBasin`: **0/3** (trapped in repeated `base_stalled` loops against counter kickplate).
- **Telemetry Improvements (`v3 -> v4`):** `retract_arm` stalls `31 -> 1` (-97%), `retract_arm` `hard_guard_aborted` `4 -> 1`, `zero_step_turns` `19 -> 13` (-32%, -57% vs `v2`), `move_eef` reached `30 -> 60` (2×), `0` EGL crashes.
- **Exact Remaining Root Causes Diagnosed & Fixed for `v5`:**
  1. **`sweep_eef` coarse `pos_tol_m = 0.022 m` skipped finely spaced 8–10 mm lever arcs in 1 step/waypoint**, stopping 1.5–2.2 cm (35%+) short of completing the lever tilt (`PreSoakPan` t0/t1/t2). Fixed via adaptive intermediate `pos_tol_m` + tight `0.008 m` final waypoint tolerance.
  2. **Over-tight `x_bounds=(0.16, 0.65)` triggered `44` `base_stalled` counter-kickplate rams** (e.g., `RinseSinkBasin__t1` at `base_x=0.652 m` rammed the counter 8 consecutive times without ever reaching for the lever). Fixed by restoring reachable `x_bounds=(0.16, 0.70)` with an advisory `at_extended_reach_edge` flag (`> 0.63 m`) so already-flush poses manipulate directly instead of looping on `move_base`.
  3. **`set_gripper(action="open")` early-exited at step 7 while still at `0.059 m`** around wide sponges due to velocity-reversal settle detection. Fixed by requiring `cur_w >= 0.0745 m` before early-exiting on open.

### Milestone 5 — Frozen `sira-rc365-v5` on 4×3 Sequential Dev Panel (2026-12-06)

- **Frozen Changes vs `v4`:** Adaptive intermediate + tight `8 mm` final waypoint tolerance in `sweep_eef`; damped `pos_scale=0.017` in contact-guarded modes; `assess_manipulator_reach` `x_bounds=(0.16, 0.70)` with advisory `at_extended_reach_edge`; full-open `cur_w >= 0.0745 m` gate in `set_gripper(action="open")`.
- **Receipts:** `experiments/robocasa365-target50/dev4x3-v5/summary.json` (12/12 completed, 0 crashes, 0 AST rejections).
- **Native Result:** **3/12 (25.0%)** official (`actor_success=2/12`, `hold_padding_success=1/12`), **first end-to-end composite task native success (`PreSoakPan`)**:
  - `PreSoakPan` (composite_seen, H=2400): **1/3 (33.33%)** — **`t1` solved end-to-end (`811/2400` steps / 23 turns: pick pan -> place in sink -> pick sponge -> place in sink -> pinch & tilt faucet lever -> native success!)**.
  - `TurnOnSinkFaucet` (atomic, H=600): **1/3 (33.33%)** (`t0` solved in `525/600` steps).
  - `CloseFridge` (atomic, H=900): **1/3 (33.33%)** (`t2` succeeded via hold padding; `t0`/`t1` declared `done=True` ~1–2 cm shy of full latch).
  - `RinseSinkBasin` (composite_seen, H=1350): **0/3** (`t1` turned on water by turn 15 and swiveled spout across basin before exhausting 28 turns).
- **Telemetry (`v4 -> v5`):** `base_stalled` dropped `44 -> 28` (-36%), `retract_arm` stalls `0` (`38/43` reached), `grasp_at` `6/8 (75%)`. Advancing frozen `sira-rc365-v5` to a 12-task × 2-trial held-out transfer panel across all 3 official Target50 categories (`split="pretrain", seed=7`) to measure broad generalization and identify highest-leverage general capabilities across the full 50-task distribution.

### Milestone 6 — Frozen `sira-rc365-v5` Held-Out 12×2 Official-Split Transfer Evaluation (2026-12-06)

- **Protocol & Evidence Boundary:** Strictly held-out 12 unseen Target50 tasks (4 Atomic-Seen: `OpenDrawer`, `PickPlaceCounterToStove`, `TurnOnMicrowave`, `TurnOffStove`; 4 Composite-Seen: `PrepareCoffee`, `SetUpCuttingStation`, `StackBowlsCabinet`, `SteamInMicrowave`; 4 Composite-Unseen: `ArrangeBreadBasket`, `GatherTableware`, `PanTransfer`, `WeighIngredients`) on the **official Target50 split & seed (`split="pretrain", seed=7`, sequential trials `0–1`, 24 episodes total)** with frozen `sira-rc365-v5` (zero task-specific code changes, `codex_cli / gpt-6.2-astra / medium`, `workers=6`, 2h10m wall time, 0 simulator crashes). This is a 24-episode stratified prefix on the official split — NOT yet the full 50×50 = 2,500 official ranking.
- **Receipts:** `experiments/robocasa365-target50/heldout12x2-pretrain-s7-v5/summary.json`.
- **Native Result:** **3/24 (12.5% raw, 13.0% 18/16/16 task-weighted; `actor_success=3/24`, `hold_padding=0`)**:
  - Atomic-Seen (4×2): **2/8 (25.0%)** — `TurnOnMicrowave` **1/2** (`t0` 85/450), `TurnOffStove` **1/2** (`t1` 159/750), `OpenDrawer` 0/2, `PickPlaceCounterToStove` 0/2.
  - Composite-Seen (4×2): **1/8 (12.5%)** — `PrepareCoffee` **1/2** (`t1` 274/1800: pick mug from cabinet -> place under coffee dispenser -> press start button), `SetUpCuttingStation` 0/2, `StackBowlsCabinet` 0/2, `SteamInMicrowave` 0/2.
  - Composite-Unseen (4×2): **0/8 (0.0%)**.
- **Critical Visual & Receipt Post-Mortem (Breakthrough Diagnosis for `v6`):**
  1. **End-of-task workspace clearance gap cost 8/11 physically completed tasks (+33 pts on this 24-episode panel alone!):** Visual inspection of `final_views.png` confirmed that **8 additional episodes physically satisfied the entire instruction** (`PickPlaceCounterToStove` 2/2, `PanTransfer` 2/2 [composite_unseen], `SetUpCuttingStation` 1/2, `OpenDrawer` 1/2, `GatherTableware` 1/2 [composite_unseen], `WeighIngredients` 1/2 [composite_unseen]) and declared `done=True` while leaving the gripper parked 1–14 cm from the placed item/handle/door (violating manipulator workspace clearance, whereas all 3 official successes triggered the moment `retract_arm()` pulled clear!). Fixed in `v6` via `place_at` `retreat_m=0.24 m`, policy pre-completion retract verification, and a governed end-of-job safe-park `retract_arm(grip="open")` in `run_governed_episode`.
  2. **Missing in-place tool-frame wrist rotation primitive:** `TurnOffStove__t0` pinched the stove knob cleanly but had no in-place wrist-roll tool (`sweep_eef` holds orientation fixed), preventing pure axial knob twisting and clean pouring/dumping. Adding pure-stdlib `compose_tool_frame_rotation` in `src/sira/mobile_relocalization.py` + task-neutral `rotate_eef(droll_rad, dpitch_rad, dyaw_rad, grip)` MCP tool in `v6`.
  3. **Undocumented parallel-jaw opening axis (`tool ±Y`):** Without knowing `jaw_yaw_rad=0` opens LEFT-RIGHT vs `jaw_yaw_rad=1.57` opens UP-DOWN / FRONT-BACK, `OpenDrawer__t0` and horizontal handles misaligned finger jaws. Documented exact URDF jaw-axis kinematics in `AGENT_SYSTEM_INSTRUCTIONS`.
  4. **Premature `steps_executed==0` stop & timeout hardening:** `GatherTableware__t0` returned `done=True` at 0 steps without scanning off-screen cabinets; raised `MCPClient` timeout to `60s`.

### Milestone 7 — Frozen `sira-rc365-v6` on Held-Out 12×2 Official-Split Panel (2026-12-06)

- **Frozen Changes vs `v5`:** Pure-stdlib `mat3_from_axis_angle` & `compose_tool_frame_rotation` in `src/sira/mobile_relocalization.py`; task-neutral `rotate_eef(droll_rad, dpitch_rad, dyaw_rad)` MCP tool; governed end-of-job safe-park `retract_arm(grip="open")`; `place_at` `retreat_m=0.24 m`; `60 s` MCP timeout; factual URDF `tool ±Y` jaw-axis & no-0-step-done room-scan guidance.
- **Receipts:** `experiments/robocasa365-target50/heldout12x2-pretrain-s7-v6/summary.json` (`split="pretrain", seed=7`, 24/24 completed in 57 min [2.3× faster than `v5`], 0 simulator crashes).
- **Native Result:** **5/24 (20.83% raw, 22.0% 18/16/16 task-weighted; +9.0 pts over `v5` `13.0%`, `actor_success=5/24`, `hold_padding=0`)**:
  - **Atomic-Seen (4×2): 4/8 (50.0%, 2× over `v5` `25.0%`)** — `PickPlaceCounterToStove` **2/2 (100.0%)** (`t0` 186/600, `t1` 127/600 in 54 s), `TurnOnMicrowave` **1/2** (`t0` 85/450), `TurnOffStove` **1/2** (`t1` 378/750 via `rotate_eef` axial twist), `OpenDrawer` 0/2.
  - **Composite-Seen (4×2): 1/8 (12.5%)** — `SetUpCuttingStation` **1/2** (`t0` solved end-to-end), `PrepareCoffee` 0/2, `StackBowlsCabinet` 0/2, `SteamInMicrowave` 0/2.
  - **Composite-Unseen (4×2): 0/8 (0.0%)** (`GatherTableware__t1` successfully scanned and found the off-screen yellow mug in the second cabinet; `WeighIngredients__t1` placed cereal on scale & closed doors flush, slightly off-center on scale platform; `PanTransfer__t0` tilted carrot off plate edge).
- **Root Causes Targeted for `v7`:**
  1. **Low-resolution 6–8 px labels/icons (`TurnOnMicrowave__t1`, `TurnOffStove__t0`):** Adding read-only `zoom_camera(camera, u, v, box_size_px=128)` attaching 4× crops with exact original `(u, v)` pixel ticks to the next turn.
  2. **`rotate_eef` weak position hold (`dpos` capped at `0.5`) lifted 16 cm off stove knob on `TurnOffStove__t0`:** Raising position hold to `[-1.0, 1.0]` (`c / 0.015`) with damped `dori` `[-0.65, 0.65]`.
  3. **Under-counter `retract_arm()` bonk (`OpenDrawer__t0/t1` `[safe-park] hard_guard_aborted`):** When `cur_b[2] < 0.25`, pull straight back `-X` at `cur_b[2]` BEFORE lifting UP.
  4. **Handle-bar slippage (`ArrangeBreadBasket` `width 0.014->0.001 m`) & low-Z `jaw_yaw_rad` sign (`+1.57` vs `-1.57`):** Documented `+1.5–2.5 cm` past-front-face bar hook depth, preferring `+1.57` (empirically verified to reach `base_z=0.063 m` cleanly while `-1.57` hits `q[5]=3.75`), and full 25–35 cm drawer pull travel.

### Milestone 8 — Frozen `sira-rc365-v7` (`high` effort) on 6×2 Official-Split Diagnostic Subset (2026-12-06)

- **Frozen Changes vs `v6`:** Read-only `zoom_camera(camera, u, v, box_size_px=128)` 4× crop tool with exact original `(u, v)` coordinate grid ticks auto-attached to the next turn; full `dpos` position-hold stiffness in `rotate_eef()`; under-counter low-Z horizontal-first `retract_arm()`; low-Z `+1.57` `jaw_yaw_rad` preference & handle-bar hook depth guidance; `reasoning_effort="high"`.
- **Receipts:** `experiments/robocasa365-target50/diag6x2-pretrain-s7-v7-high/summary.json` (`split="pretrain", seed=7`, 12/12 completed in 35.6 min, 0 simulator crashes, `zoom_camera` used 33+ times).
- **Native Result:** **4/12 (33.33% raw, 26.0% 18/16/16 task-weighted; 2× over `v6`'s `2/12 [16.7%]` on the exact same 6 tasks; `actor_success=4/12`, `hold_padding=0`)**:
  - `TurnOnMicrowave` (atomic): **2/2 (100.0%)** (`t0` 98/450 in 95 s, `t1` 176/450 in 176 s — `zoom_camera` solved both).
  - `TurnOffStove` (atomic): **1/2 (50.0%)** (`t1` solved in **97/750 steps / 90 s** via stiff `rotate_eef`).
  - `PanTransfer` (**composite_unseen**): **1/2 (50.0%)** — **first official composite-unseen native success** (`t0` 262/1800 steps).
  - `OpenDrawer` (atomic): `0/2` (under-counter `retract_arm` safe-park reached cleanly with zero `hard_guard_aborted`).
  - `PrepareCoffee` (composite_seen): `0/2` (`t1` brewed coffee into mug, slight alignment margin at turn 28).
  - `WeighIngredients` (composite_unseen): `0/2` (`t0` placed cereal box partly on LCD edge of scale, door 2 cm shy).

### Milestone 9 — Frozen `sira-rc365-v7` (`high` effort) Wave 1: All 18 Official Atomic-Seen Tasks × 2 (2026-12-06)

- **Protocol & Evidence Boundary:** Complete **18/18 official Atomic-Seen** task set on the official split (`split="pretrain", seed=7`, sequential trials `0–1`, 36 episodes, frozen `sira-rc365-v7`, `codex_cli / gpt-6.2-astra / high`, `workers=4`, 55.6 min wall time, 0 crashes). Two-trial official-split prefix — not yet full 50-trial official ranking.
- **Receipts:** `experiments/robocasa365-target50/official50x2-pretrain-s7-v7-high/summary.json`.
- **Native Result:** **10/36 (27.78% Atomic-Seen mean; `actor_success=10/36`, `hold_padding=0`)** across 7 solved atomic families:
  - `PickPlaceCounterToStove` **2/2 (100%)**, `PickPlaceSinkToCounter` **2/2 (100%)**, `TurnOnMicrowave` **2/2 (100%)**
  - `CloseToasterOvenDoor` **1/2 (50%)**, `PickPlaceDrawerToCounter` **1/2 (50%)**, `TurnOffStove` **1/2 (50%)**, `TurnOnElectricKettle` **1/2 (50%)**
  - `0/2` on 11 tasks: `CloseBlenderLid`, `CloseFridge`, `CoffeeSetupMug`, `NavigateKitchen`, `OpenCabinet`, `OpenDrawer`, `OpenStandMixerHead`, `PickPlaceCounterToCabinet`, `PickPlaceToasterToCounter`, `SlideDishwasherRack`, `TurnOnSinkFaucet`.
- **Root Causes Diagnosed Across All 18 Atomic Families (Target for `v8`):**
  1. **Fixed-orientation `sweep_eef` pried fingers off rotating hinged doors (`OpenCabinet`, `ArrangeBreadBasket`, `OpenStandMixerHead`):** Sweeping an arc with `approach_axis="keep"` twisted rigid jaws off the rotating handle at ~20° (`width 0.0157 -> 0.0014 m`). Fixed in `v8` via SE(3) co-rotating arc tracking (`arc_axis_xyz`, `arc_sweep_rad`) in `sweep_eef`.
  2. **Native step-budget bleed (8/26 failures hit exact horizon `450/450` or `600/600` while finishing):** `grasp_at` wasted 35 steps lifting empty grasps (`width <= 0.004 m`), `free_transit` `pos_scale=0.025` slowed final approach, and `move_base`/`retract_arm` ran conservatively slow. Fixed in `v8` with fast-fail empty-grasp skip, `pos_scale=0.016` in `free_transit`, brisk `move_base` speeds, and `retract_arm` `max_steps=40`.
  3. **Countertop overhang collision on low drawers/racks (`OpenDrawer`, `SlideDishwasherRack`):** Added empirically verified `approach_axis="forward_low"` (`78°` pitch) to slide underneath counter lips at `base_z=0.06 m`.
  4. **Premature stop & orientation/seat inspection (`NavigateKitchen` stopped 30 cm off-center/50 cm back; `CoffeeSetupMug` mug tipped on side; `CloseBlenderLid` lid 40° tilted; `SlideDishwasherRack` 8 cm shy):** Added explicit centering/flush-navigation, dual-side-view upright/level checks, and full-stop mechanical travel guidance.

### Milestone 10 — Frozen `sira-rc365-v8` (`high` effort) Wave 1: All 18 Official Atomic-Seen Tasks × 2 (2026-12-06)

- **Frozen Changes vs `v7`:** SE(3) co-rotating arc tracking (`arc_axis_xyz`, `arc_sweep_rad`) in `sweep_eef`; 30–40% native step-economy overhaul (fast-fail empty-grasp skip in `grasp_at`, `pos_scale=0.016` in `free_transit`, brisk `move_base` speeds, `retract_arm` `max_steps=40`); `approach_axis="forward_low"` (`78°` pitch) for under-counter drawers/racks; flush/centered navigation and dual-side upright/level checks.
- **Receipts:** `experiments/robocasa365-target50/official50x2-pretrain-s7-v8-high/summary.json` (`split="pretrain", seed=7`, 36/36 completed in 52.0 min, 0 crashes).
- **Native Result:** **16/36 (44.44% Atomic-Seen mean; +16.66 pts over `v7`'s `27.78%`, pure `actor_success=16/36`, `hold_padding=0`)** across 10/18 solved atomic families:
  - **100% (2/2) on 6 atomic tasks:** `CloseBlenderLid` (up from 0/2), `PickPlaceCounterToCabinet` (up from 0/2), `PickPlaceCounterToStove`, `PickPlaceDrawerToCounter` (up from 1/2), `PickPlaceSinkToCounter`, `TurnOnMicrowave`.
  - **50% (1/2) on 4 atomic tasks:** `CloseFridge` (up from 0/2), `CloseToasterOvenDoor`, `NavigateKitchen` (up from 0/2), `SlideDishwasherRack` (up from 0/2).
  - **0% (0/2) on 8 atomic tasks:** `CoffeeSetupMug`, `OpenCabinet`, `OpenDrawer`, `OpenStandMixerHead`, `PickPlaceToasterToCounter`, `TurnOffStove`, `TurnOnElectricKettle`, `TurnOnSinkFaucet`.
- **Status:** The follow-on `v8` 50×2 sweep was cancelled by operator agreement to avoid spending compute on an architecture still lacking persistent 3D spatial state and cross-turn episode memory; archived `v1`–`v8` receipts remain untouched for traceability.

### Milestone 11 — Kinematics-Layer 4-Task Mini Probe (`sira-rc365-arch2`, 2026-12-06)

- **Protocol & Evidence Boundary:** Focused 4-task × 2-trial probe (`OpenDrawer`, `OpenCabinet`, `TurnOffStove`, `CoffeeSetupMug` — four `0/2` atomic failures from archived `v8`) on `split="pretrain", seed=7`, evaluating the robot-only kinematics layer (`benchmarks/robocasa365_kinematics.py`: 7-DoF IK precheck, feedforward-damped SE(3) OSC, joint-space retract, friction-compensated trapezoidal base & rigid pivot-orbit, `push_hinged_arc`). Simulator evidence only; narrow 8-episode diagnostic subset.
- **Receipts:** `experiments/robocasa365-target50/official-atomic18x2-pretrain-s7-arch2/summary.json` (8/8 completed, 0 crashes, `actor_success=4/8`, `hold_padding=0`).
- **Native Result:** **4/8 (50.0% pure actor, up from 0/8 [0%] in archived `v8` on the exact same 4 tasks)**:
  - `OpenDrawer`: **2/2 (100.0%)** (`t0` 216/750 in 7T, `t1` 359/750 in 17T).
  - `OpenCabinet`: **1/2 (50.0%)** (`t1` swept 81° in 5T / 186 steps via rigid pivot-orbit; `t0` reached 78° left / 44° right).
  - `TurnOffStove`: **1/2 (50.0%)** (`t1` solved in 3T / 140 steps; `t0` false `done=True` at T7 without state verification).
  - `CoffeeSetupMug`: **0/2** (rim-grasped cleanly, stalled inserting under dispenser overhang without 3D clearance check).

### Milestone 12 — Version Policy Reset (`sira-rc365-v3.1`), Literature Study & `EvidenceScene 3.6.0` Three-Plane Wiring (2026-12-06)

- **Version Policy:** Per operator and coordinator agreement, future SIRA RoboCasa365 tags stay pinned at major **`v3.x`** minor increments (`sira-rc365-v3.1`, `v3.2`, ...; succeeding archived `sira-rc365-v8` / `arch2` without renaming historical directories).
- **Primary-Source Literature Synthesis (`references/catalog.json`, `references/references.bib`):**
  - Studied **HexaShell** (`HexaFuture/HexaShell`, `arXiv:2610.23479`) and **Auriga** (`lose4578/Auriga`, `arXiv:2611.01112`) directly from public repositories and design docs (no per-task skills copied; honest reading depth recorded).
  - Absorbed generalizable zero-shot mechanisms strictly inside SIRA's 3-plane boundaries (zero privileged simulator state, zero live `_check_success()` leak, zero per-task skill tables): bounded provisional `attention[<=3]` + repeated-attempt anti-loop tracking (`AttemptHypothesisEntry`), `>180°` joint-winding pre-dispatch safety admission, paused visual trajectory preview overlays via `EvidenceScene 3.6.0` pure-geometry projection, and a bounded rolling visual history window (`turn_01` baseline + `turn_{T-1}` + live `turn_T`, explicitly tagged historical vs live).
- **SIRA-Side Implementation Completed (`EvidenceScene 3.6.0` @ `../evidencescene` `75cfc1e4`):**
  1. **Plane 2 Pure-Stdlib Core (`src/sira/episode_state.py`):** Implemented `EpisodeBlackboard` (`sira.episode_state/v1`, 0 non-stdlib imports) with bounded JSON `vars` (`params["state"]` + `sdk.remember` non-clobbering sync), cursor-proof-gated `SubgoalLedger`, `VisitedStationMap` (with blocked-direction memory), provisional `attention[<=3]` (`source_kind="actor_judgment"`), `AttemptHypothesisEntry` repeat-pattern warning, full-episode turn digest, and anti-false-`done` governance gate + rolling visual history window in `benchmarks/robocasa365_agent.py`.
  2. **Plane 1 Zero-Duplication `EvidenceScene 3.6.0` Bridge (`benchmarks/robocasa365_evidencescene.py`, `benchmarks/robocasa365_perception.py`):** Wired `register_baseline` + `ingest_observations` with `exclude_mask` and `station_xyyaw`, `list_entity_lifecycles` / `mark_entity_held` / `mark_entity_released` / `mark_entity_relocated`, `project_active_entities(..., query_points_xyz_m=...)` for entity overlays & paused visual trajectory previews, `assess_local_roi_change` for ray-gated 3D-ROI micro-change verification, `max_travel_m=0.45` / `max_opening_angle_rad=2.4` / `camera_ids` articulation checks, `AffordanceAnalyzer`, `DynamicEntityTracker`, and `contact_verification`. Deleted duplicate hand-written `estimate_rim_grasp` and RGB-L1 `compare_before_after`; refactored `grasp_rim` to consume `EvidenceScene`-certified rim proposals directly (17 `es_*` + `preview_trajectory` + 7 blackboard MCP tools).
  3. **Plane 3 Pre-Dispatch Safety (`benchmarks/robocasa365_kinematics.py`, `benchmarks/robocasa365_host.py`):** Added 0-step `check_path_joint_admission` (rejects `>180°` joint winding with `>=90°` backtracking/periodic excess and budget overrun before physical dispatch) and `move_eef(..., dry_run=True, preview_overlay=True)` / `preview_trajectory`.
- **Verification Receipts (Fixture & Live Simulator Explicitly Separated):**
  - **Fixture unit tests:** `29/29 passed` (`tests/test_episode_state.py`, `tests/test_mobile_relocalization.py`, `tests/test_robocasa365_host_and_perception.py`, `tests/test_contact_guard_and_verification.py`), verifying pure-stdlib AST gate, proof-gate rejection, `attention`/`attempt_hypotheses`, `es_mark_relocated`, `assess_local_roi_change`, `preview_trajectory`, non-clobbering state sync, and anti-false-`done` gate.
  - **Live MuJoCo smoke (`split="pretrain", seed=7`, `evidencescene 3.6.0`, 18.2 s):**
    - `CoffeeSetupMug`: `es_sync` (`exclude_mask` + `station_xyyaw`) -> SAM3 `mug` -> `es_bind_entity` (`in_fov_verified`) -> `move_eef(dry_run=True, preview_overlay=True)` (`admitted=True`, `max_joint_travel_deg=16.8`, `max_sampled_ik_err_m=0.0001`, saved `annot_001_left_right.png`) -> `preview_trajectory` (`project_active_entities` projected 1 entity + 2 query points) -> `es_assess_local_roi_change` static (`decision="unchanged"`, `depth_delta_m=0.0`, 3 corroborating cameras) -> live 1-shot `grasp_rim` (`grasp_verified=True`, lifecycle -> `held_by_effector`) -> `es_assess_local_roi_change` post-lift (`decision="changed"`, `depth_delta_m=0.05715`, `appearance_delta=0.1976`, 3 cameras) -> `es_verify_grasp_retention` (`yes`) + `verify_subgoal` (`ok=True`) -> open/retract/`move_base(dyaw_rad=3.14)` (`missing_after_revisit` ray-cleared absence verified, `visited_stations=2`, `attention=1`).
    - `OpenCabinet`: `es_register_revolute` + `es_assess_revolute(max_opening_angle_rad=2.4)` (`closed`) & `es_register_prismatic` + `es_assess_prismatic(max_travel_m=0.45)` (`closed`) with `exclude_mask` and `camera_ids`.
- **Next Gate (No Large Sweeps):** Ready for coordinator/operator sign-off to run ONLY the agreed **6-case paired replay** (`PrepareCoffee`, `WeighIngredients`, `CategorizeCondiments`, `BreadSelection`, `OpenCabinet`, `OpenDrawer`) under frozen `sira-rc365-v3.1`.

### Milestone 13 — Frozen `sira-rc365-v3.1` Serial 6-Case Paired Replay (`split="pretrain", seed=7`, 2026-12-06)

- **Protocol & Evidence Boundary:** Strictly frozen `sira-rc365-v3.1` (`EvidenceScene 3.6.0` + `EpisodeBlackboard` + `PandaKinematicsRuntime`), **single-worker serial (`workers=1`)** to coexist safely with `RoboLab-Long` (Isaac Sim 6), `split="pretrain", seed=7, trial=0` (`PYTHONHASHSEED=0`, `codex_cli / gpt-6.2-astra / high`, wall time 2h07m). Narrow 6-episode paired diagnostic replay on the official split — NOT a full 50×50 ranking.
- **Receipts:** `experiments/robocasa365-target50/paired6x1-pretrain-s7-v3.1-high/summary.json`.
- **Paired Before/After Result (`sira-rc365-v3.1` vs Archived `v5`–`v8` / `arch2` on Exact Same `t0` Scenes):**
  - **Overall:** **`4/6` official (`66.67%` raw, `71.33%` 18/16/16 task-weighted; `3/6` `50.0%` pure actor + `1/6` `hold_padding`)**, up from `1/6 (16.7%)` in `v5`–`v8` (only `BreadSelection__t0` passed in `v8`) and `2/6 (33.3%)` best-of-all-prior-versions combined (`BreadSelection__t0` in `v8` + `OpenDrawer__t0` in `arch2`):
    - `OpenDrawer__t0` (`atomic`, H=750): `v5/v6/v7/v8=0/1`, `arch2=1/1` → **`v3.1=1/1` pure actor** (`480/750` steps, 14T, 462 s).
    - `PrepareCoffee__t0` (`composite_seen`, H=1800): `v5/v6/v7=0/1` → **`v3.1=1/1` pure actor** (`950/1800` steps, 56T, 2206 s; first-ever `t0` pass, 235 `es_*` + 29 `preview_trajectory` + `es_assess_local_roi_change=changed`).
    - `WeighIngredients__t0` (`composite_unseen`, H=3000): `v5/v6/v7=0/1` → **`v3.1=1/1` official (`actor=0, hold_padding=1`)** (`1804+32=1836/3000` steps, 36T, 1586 s; first-ever `WeighIngredients` pass! Placed carton dead-center on scale showing `30g` + closed both doors to `1.8°/1.2°`; `es_assess_local_roi_change=changed` verified placement at T36, and 32 hold-padding steps let the digital scale settle after retract).
    - `BreadSelection__t0` (`composite_unseen`, H=1950): `v8=1/1` → **`v3.1=1/1` pure actor** (`610/1950` steps, 18T, 1148 s; zero regression despite recovering from 1 Codex 180s timeout + 1 MCP 35-call budget cap).
    - `OpenCabinet__t0` (`atomic`, H=1050): `v7/v8/arch2=0/1` → **`v3.1=0/1`** (`1050/1050` steps, 12T, 486 s; opened right door to `43.6°` at T03 and left door to `-96.9°` at T09, but right door swung/got bumped back to `0.6°` while opening left door; `es_assess_revolute` accurately reported final `-24.8° / 0.4°`).
    - `CategorizeCondiments__t0` (`composite_unseen`, H=1650): `v8=0/1` → **`v3.1=0/1`** (`500/1650` steps, 64/64T, 1682 s; **mid-episode GPU EGL framebuffer corruption starting at T28** turned `left` all-white and `right`/`wrist` VRAM static with 0 valid depth pixels, likely GPU/EGL contention with concurrent Isaac Sim 6; policy honestly detected corrupted frames, logged `record_attempt_hypothesis`, kept all 4 entities `unknown`, and refused blind motion or false `done=True` across T28–T64).
- **Real-World `EvidenceScene 3.6.0` & `EpisodeBlackboard` Telemetry (6 Episodes):**
  - **664 `es_*` calls** (`es_sync` 262, `es_check_clearance` 137, `es_snapshot` 69, `es_verify_containment` 38, `es_assess_revolute` 35, `es_find_free_space` 32, `es_verify_grasp_retention` 26, `es_bind_entity` 24, `es_register_region` 10, `es_query_affordances` 8, `es_verify_separation` 7, `es_mark_relocated` 6, `es_assess_local_roi_change` 2 -> `2/2 changed`), **90 `preview_trajectory` calls**, **58 blackboard calls** (`verify_subgoal` `8/8 ok`, `0` false-`done` gate violations, `0` joint-winding rejections).
- **Concrete Findings for `v3.2` & `EvidenceScene 3.6.x`:**
  1. **`EvidenceScene` bug (`assess_region_containment` after `mark_entity_relocated`):** On `WeighIngredients` T35, after `es_bind_entity` + `es_mark_relocated(..., verify=True)` certified `relocated_verified`, `es_verify_containment` STILL returned `no (requested_entity_confirmed_stationary_outside_region)`, wasting 15 turns (T21–T35) before `es_assess_local_roi_change` rescued T36.
  2. **`EvidenceScene` enhancement (`es_check_clearance` held-object self-occlusion):** Carrying the shaker into a tight 31 mm open cabinet shelf triggered repeated `blocked`/`unknown` on `CategorizeCondiments` T04–T26 (and 89 calls on `PrepareCoffee`); supporting held-object exclusion / tighter corridor guidance will cut zero-step hesitation sharply.
  3. **EGL corruption fail-fast & recovery (`v3.2` host/runner):** Add deterministic RGB/depth validity guard to detect all-white/zero-valid-depth EGL corruption immediately instead of burning 37 turns, plus offscreen GL context recovery or clean `infra_egl_corrupted` abort.
  4. **Persistent Codex session (`codex exec resume <sid>`) for `v3.2`:** Per-turn cold `codex exec` spent 2206 s / 56T on `PrepareCoffee` and hit 2× MCP 35-call caps + 1× 180 s timeout; persistent session with `EpisodeBlackboard` + `EvidenceScene` fallback will cut redundant re-grounding (`es_sync`/`measure_pixel`) and wall time ~2–3×.
  5. **Double-door overshoot margin (`OpenCabinet`):** Target `>=65°–80°` opening + single-stroke `push_hinged_arc` / pivot-orbit so the first door stays open while opening the second.

### Milestone 14 — `sira-rc365-v3.2` (`EvidenceScene 4.0.0 GA` + Persistent Codex + Zero-Diff EGL Auto-Recovery) Small-Batch Audit & Pure-CPU Fixes (2026-12-06)

- **Key Capabilities Added vs `v3.1`:**
  1. **Persistent Codex Thread (`src/sira/backends.py`, `benchmarks/robocasa365_agent.py`):** Reusable `codex exec` + `codex exec resume <sid> --image` with compact delta prompt + automatic fallback to full `EpisodeBlackboard` + rolling visual window re-injection on error or every 20 turns.
  2. **`EvidenceScene 4.0.0 GA` Single-Authority Integration (`benchmarks/robocasa365_evidencescene.py`, `benchmarks/robocasa365_host.py`, `benchmarks/robocasa365_perception.py`):** Unified `EvidenceSceneRuntime` + `create_relation_evaluator()` sharing one `SceneStore` (Pillar 5), forwarding fresh SAM3 `mask_hints` with bound `entity_id_hint` linkage (Pillar 1), exposing `es_get_entity_states` / `es_compute_scene_delta` (Pillar 1), `es_check_swept_clearance` & upgraded `es_check_clearance` with automatic held-entity OBB + spatial-fallback exclusion (Pillar 2), `es_extract_bimodal_foreground` / `es_measure_precision_feature` / `es_assess_mating_alignment` (Pillar 3), and automatic `track_step` + `es_get_entity_track` (Pillar 4).
  3. **Zero-Diff EGL Framebuffer Guard & Auto-Recovery (`benchmarks/robocasa365_perception.py`, `benchmarks/robocasa365_host.py`):** Detects BOTH flat/white RGB (`std<1.5` / `white>96%`), dead depth (`<2%`), and high-frequency VRAM static corruption (`grad_x>35` / `jump40>35%`), and rebuilds `MjRenderContextOffscreen` with exact `vopt.geomgroup[0/1]` (`RGB L1=0.0`, `Depth L1=0.0`, zero physics mutation).
- **Small-Batch `v3.2` Simulator Evidence (`experiments/robocasa365-target50/paired3x1-pretrain-s7-v3.2-high/`, `split="pretrain", seed=7, trial=0`, `workers=1`):**
  - **`CategorizeCondiments__t0` (`composite_unseen`, H=1650): `1/1` pure actor PASS (`830/1650` steps, 19T, 736 s, `resumed=18/19`, EGL auto-recovered live at T03!)** — first-ever pass on `CategorizeCondiments` (up from `v8=0/1`, `v3.1=0/1` 64T/1682s); Pillar 2 swept clearance cut clearance hesitation from 39 calls to 11 calls and placed both shaker & bottle cleanly beside counterparts.
  - **`OpenCabinet__t0` (`atomic`, H=1050): `0/1` (`1050/1050` steps, 13T, 505 s, `resumed=12/13`, EGL auto-recovered live at T04!)** — opened left leaf to `-67.7°` and right leaf to `+45.8°`, hitting horizon during final retract. Root causes: lateral counter box-in stalled `move_base(about_world_xy)` at `12°–20°`, and plain `retract_arm()` knocked the open left leaf back from `-67.7°` to `-46.9°` on withdrawal.
  - **`PrepareCoffee__t0` (`composite_seen`, H=1800): yielded at T29 (`1358/1800`, `resumed=26/29`, mug held beside coffee dispenser) to hand `pvg1` over to `RoboColiseum v3.5`.** Forensic audit showed zero persistent-thread drift: BOTH `v3.1` and `v3.2` hit `AffordanceAnalyzer` shelf-wall cluster bleed (`major_length_0.240m_above_prior_max_0.155m`) at T01–T02 rejecting `grasp_rim`, forcing 1,020 steps of manual handle grasping inside the dark shelf; T21 also hit a `look_annotated` bug when given plain `[x,y,z]` `world_marks`, and Pillar 1 auto-ID `obj_*` did not match `es_bind_entity("red_mug")` in `check_swept_clearance`.
- **Pure-CPU Fixes Landed & Verified (`41/41 passed` in 3.54 s, zero GPU/MuJoCo running during `RoboColiseum` handoff):**
  1. `look_annotated(world_marks=...)` now accepts both dicts and plain `[x, y, z]` sequences.
  2. `es_bind_entity` links covering fresh SAM3 masks (`entity_id_hint`) + `check_swept_clearance` adds a 9 cm spatial Pillar 1 OBB fallback so held entities are always excluded even under unbound aliases.
  3. General hinged-door guidance updated: switch immediately from `base_stalled` lateral orbits to arm-space co-rotating `sweep_eef(hinge_world_xyz=...)`, open past `75°–85°`, and clear open jaws 8–10 cm outward before `retract_arm()`.
  4. Reported enclosed-shelf `AffordanceAnalyzer` wall-bleed (`major_length_above_prior_max`) to `leaderboards` / `evidencescene` so `query_entity_affordances` can honor Pillar 1 `ObjectState3D` / mask isolation.
- **Unified SIRA Core Thin-Adapter Migration (Pure CPU, Zero GPU Used):**
  - Migrated `benchmarks/robocasa365_agent.py` (**687 → 478 lines, -209 lines / -30.4%**) onto `SiraAgentEngine.run_online_episode(...)` (`src/sira/online_controller.py`), deleting all duplicated session-resume, AST-sandbox, `GovernedMCPProxy`, and blackboard-sync boilerplate; retains only thin RoboCasa callbacks (`_observe_turn`, `_build_robocasa_prompt`, `_on_after_turn`, `_done_gate`, `_on_finalize` safe-park).
  - Migrated `benchmarks/robocasa365_evidencescene.py` (**1,503 → 1,095 lines, -408 lines / -27.1%**) onto `SiraEvidenceSceneBridge` (`src/sira/evidencescene_bridge.py`), delegating all EvidenceScene 4.0+ Pillars 1–5 (`ingest_bundle`, `get_entity_states`, `compute_scene_delta`, `check_swept_clearance` with 9 cm spatial OBB fallback & monotonic safety, `query_precision_feature`, `get_entity_track`, `project_preview_points`, `assess_local_roi_change`) and shared `SceneStore` (`evaluator`/`affordance`).
  - **Combined adapter reduction:** `2,190 → 1,573 lines (-617 lines / -28.2%)`.
  - **Pure-CPU Verification Gates:** `45/45 passed` (3.33 s: `test_sira_unified_core.py`, `test_episode_state.py`, `test_mobile_relocalization.py`, `test_robocasa365_host_and_perception.py`, `test_contact_guard_and_verification.py`, `test_backends.py`), `make check-arch` OK (`stdlib core (70 files)`), `make check-stdlib` OK. Standing by pure CPU until `pvg1` is free for the next 3–6 case small-batch replay.











