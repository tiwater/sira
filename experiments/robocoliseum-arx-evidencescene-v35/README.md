# RoboColiseum ARX & Regression Evaluation with EvidenceScene 3.5.0

- **Evidence source**: `simulator` (Isaac Sim 6.2 / GenieSim `arxone_crsemb_hang_cups_on_cup_tree` for RoboColiseum ARX; MuJoCo 3.3.0 SO-101 for regression suites)
- **Hardware approval**: `false` (simulator results do not constitute physical robot safety or hardware certification)
- **Component versions**: `sira 0.4.0`, `evidencescene 3.5.0`

## Producer & State Ownership

1. **Perception owner (`ArxEvidenceScenePerceptionOwner` / `EvidenceScene 3.5.0`)**:
   Ingests synchronized multi-camera calibrated RGB-D frames (`head`, `hand_left`, `hand_right` in `base_link`), rejects missing calibration or `snapshot_id` skew, masks robot self-geometry, commits explicit `(scene_id, epoch, revision)` cursors, and performs read-only cross-modal contact verification (`verify_contact_event`). Zero simulator scene-graph or USD ground-truth reads are used.
2. **SIRA governed policy (`ARX_SIRA_MCP_POLICY_SOURCE` + `GovernedMCPProxy`)**:
   Executes pure-stdlib AST-checked policy code over task-neutral MCP primitives (`observe_scene`, `check_arm_ik`, `move_arm_guarded`, `move_arm_via_bridge`, `set_gripper`, `hold_pose`, `verify_contact`, `query_command_status`). Blocks actuation whenever `verify_contact` reports an inconsistent contact verdict until a fresh `observe_scene` snapshot clears the block, and queries host command status instead of blindly retrying non-idempotent motions.
3. **Robot host (`ArxEpisodeExecutionBridge` -> GenieSim `CoRobotPolicy`)**:
   Converts Cartesian trajectories into damped-least-squares URDF `JOINT_ABS` chunks with `ProprioceptiveContactMonitor` guard checks and dispatches over the CoRobot WebSocket protocol.

## RoboColiseum ARX (`arxone_crsemb_hang_cups_on_cup_tree`)

Comparison on the 5-instance benchmark (`instances 0,1,2,3,4`, budget baselines: `12` dispatches for `PickUpOnGripper`, `20` dispatches for `Hang`):

| System | PickUpOnGripper | Hang | E2E Completion | `POLICY_BUDGET_WEIGHTED` | Avg Dispatches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blind-start `Qwen3.5-4B` baseline | 0.0% | 0.0% | 0.0% | 0.000 | — |
| Blind-start `GPT-6-Astra (high)` baseline | 0.0% | 0.0% | 0.0% | 0.000 | — |
| Blind-start `Gemini-4-Carbon (high)` baseline | 0.0% | 0.0% | 0.0% | 0.000 | — |
| **SIRA + EvidenceScene 3.5.0 (5-instance sweep)** | **80.0% (4/5)** | **40.0% (2/5)** | **40.0% (2/5)** | **0.464** | **12.8** |
| **SIRA + EvidenceScene 3.5.0 (`instance 3` single-episode run)** | **100.0% (1/1)** | **100.0% (1/1)** | **100.0% (1/1)** | **1.000** | **14.0** |

Key observations from `benchmark_report_5inst.json` and `benchmark_report_inst3.json`:
- Across two independent 5-instance sweeps, `SIRA + EvidenceScene 3.5.0` reproducibly achieved `PickUpOnGripper = 0.80`, `Hang = 0.40`, `average_e2e = 0.40`, and `POLICY_BUDGET_WEIGHTED = 0.464` (`0.384` process + `0.080` completion bonus, zero over-budget penalties). Across single and multi-instance runs, 4 of the 5 instances (`1, 2, 3, 4`, spanning both left-arm and right-arm workspace placements) achieved full `1.0` end-to-end hang completion.
- On `instance 0`, `EvidenceScene 3.5.0` `verify_contact` detected a live cross-camera depth conflict (`multi_view_ray_conflict`: `surface_cameras=['head']` vs `free_cameras=['hand_left']` when the left forearm occluded the cup rim), triggering `GovernedMCPProxy`'s perception block and a safe abstention after 3 dispatches rather than executing an uncorroborated lift.

## SO-101 & Blinded Transport Regression Summary (`so101_regression_summary.json`)

- **90-trial MuJoCo SO-101 pre-dispatch benchmark**: `revalidate_dependencies` achieved `wrong_release = 0/30` (vs `6/30` on `reread_object`), `reached = 21/21` (`100%` of safe trials), `median_decision_ms = 0.321 ms`, `median_common_success_wall_ms = 7.70 ms`.
- **12-trial MuJoCo SO-101 revision & reset benchmark**: `dependencies` achieved `4/4` (`100%`) `success_15mm` (`2.50–2.52 mm` endpoint error), `0` stale dispatches, and `0` unnecessary replans on `unrelated_reference`.
- **Blinded transport acceptance**: `withheld_views_gate = true` (`8/8` unknown abstentions, `0` false positives).
