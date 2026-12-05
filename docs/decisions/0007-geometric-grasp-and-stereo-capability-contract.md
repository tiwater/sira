# ADR 0007: Deterministic 3D Stereo, Medial-Axis Grasp & Closed-Loop Manipulation Capability Contracts

- **Date:** 2026-12-05
- **Status:** Accepted
- **Scope:** Embodiment- and category-agnostic deterministic spatial perception (Plane 2) and contact-verified manipulation primitives (Plane 3) across multi-camera bimanual hosts (`EvidenceScene` / `CalibratedVisionOwner` + `ros2-zenoh-mcp` on physical RealMan 001 and `RoboDojoBimanualMCPHost` on Dual ARX X5), paired with pure-stdlib contracts in `src/sira/manipulation_contract.py`.

---

## 1. Existing Producer & State Ownership (`AGENTS.md` Baseline)

Before extending the host integration, existing ownership boundaries from ADR 0004 and ADR 0006 are preserved unchanged:

1. **Perception Owner (`EvidenceScene` / `CalibratedVisionOwner` — Read-Only):**
   - Owns calibrated camera intrinsics/extrinsics (`cam_head`/`cam_high`, `cam_left_wrist`, `cam_right_wrist`), foreground segmentation with analytical URDF robot-link exclusion, 2D-to-3D ray geometry, and `DINOv2` keyframe embeddings (`wm_capture_pick_context`, `wm_verify_box_deposit`).
   - Never dispatches actuator commands and never fabricates unobserved entities or simulator `scene_query` ground truth.
2. **World-Model & Packing Solver (`src/sira/world_model_contract.py` — Advisory Only):**
   - Owns cursor-bound latent transition surprise assessment (`authoritative_completion=False`) and category-agnostic 2D oriented-footprint receptacle slot planning (`plan_receptacle_slots`).
3. **SIRA Policy Execution & Governance (`src/sira/` — Pure Python 3.10 Stdlib):**
   - Owns offline policy synthesis/evolution (`SiraAgentEngine`), static AST sandboxing (`0` online LLM calls at execution), write-ahead SQLite intent journaling (`GovernedMCPProxy`), failure-layer attribution, and `query_command_status` reconciliation.
4. **Host Actuation (`robot-ros2` / `RoboDojoBimanualMCPHost`):**
   - Owns inverse kinematics (`solve_ik`), self- and inter-arm collision refusal (`check_config_collision`), PD setpoint continuity (`commanded_arm_q`), gripper ramp/encoder telemetry, and `command_id` execution receipts.

---

## 2. Problem Statement: Why Thin Primitives Over-Rely on LLMs

When perception exposes only single-view planar bounding-box projections (`planar_rgb_projection` at a guessed `plane_z_offset_m`) and actuation exposes only raw `(x, y, z, in_jaw_yaw_rad)` waypoints, offline LLM-synthesized policies are forced to implement `350-430` lines of brittle 3D parallax compensation, handle cross-section search, container flap clearance estimation, and SE(2) lever-arm rotation math inside a restricted AST sandbox. Any competitor calling the same LLM API shares the same ceiling, while millimeter-level parallax and thin-handle slip degrade reliability.

---

## 3. Capability Contracts (Plane 2 & Plane 3)

### 3.1 Plane 2 Read-Only Spatial & Geometric Capabilities (`read_only=True, idempotent=True`)

1. **Medial-Axis Antipodal Grasp Candidates on `detect_objects`:**
   - Slices each foreground contour along its principal axis into cross-sections, computing local centerline `xy_m`, jaw pinch `width_m`, local shaft tangent `in_jaw_yaw_rad`, parallel-edge taper derivative, jaw-width feasibility, and kinematic `reachable_arms`.
   - Emits `best_grasp_xy_m`, `best_grasp_width_m`, `best_grasp_yaw_rad`, `reachable_arms`, and top-3 `grasp_candidates` directly on each detected object record without category-specific heuristics.
2. **`triangulate_stereo_point(uv_a_px, camera_a, uv_b_px, camera_b, max_skew_m)`:**
   - Intersects two calibrated 3D camera rays (`triangulate_two_rays_3d`) and returns `xyz_m` strictly when epipolar skew `<= max_skew_m` (`valid=False` otherwise), with zero heuristic single-view pixel ratios or assumed container heights.
3. **`estimate_heading_axis(bbox_px, positive_prompts, negative_prompts, plane_z_offset_m, camera)`:**
   - Fuses rotated axis-aligned CLIP half-crop probabilities, upscaled GroundingDINO sub-part detections, and contour end-width taper into a calibrated world XY `heading_rad`, `heading_vec`, `confidence`, and `positive_end_xy_m` / `negative_end_xy_m`.
4. **`plan_push_strokes(points_xy_m, target_xy_m, tool_width_m, approach_backoff_m, follow_through_m)`:**
   - Pure 2D computational-geometry corridor solver (`src/sira/manipulation_contract.py`) grouping dispersed surface points into minimal width-bounded linear push strokes toward a target intake point.

### 3.2 Plane 3 Closed-Loop Actuation Capabilities (`read_only=False, idempotent=True` repeatable per-object with `command_id` reconciliation gate)

1. **`grasp_object(arm, x, y, z, in_jaw_yaw_rad, lift_z, use_wrist_cam_servo, command_id)`:**
   - Refuses pre-motion (`status="limit_refusal"`, `0` physical steps) if an earlier command is unreconciled, the episode has ended, or either pre-grasp hover or grasp IK/collision fails.
   - Moves open gripper via `transit_z` to pre-grasp hover above `(x, y)`; when `use_wrist_cam_servo=True`, segments the close-range foreground contour in `cam_<arm>_wrist` (with robot fingers masked out), refines `(x, y, in_jaw_yaw_rad)` within bounded safety clamps (`<= 0.028 m`, `<= 0.42 rad`), and triangulates surface height via `triangulate_two_rays_3d(cam_high, cam_<arm>_wrist)` when ray skew `<= 0.035 m`.
   - Descends vertically, closes gripper smoothly, lifts vertically to `lift_z`, and checks encoder stall (`0.004 < finger_width_m < 0.084`). If empty at lift (`grasp_verified=False`), re-opens jaws cleanly and returns structured telemetry (`grasp_verified=False`, `failure_reason="empty_grasp"`) without blind retries.
   - On transport exception mid-execution, records `status="unknown"` in `_command_ledger` and activates `_unreconciled_command_id` so subsequent actuations are refused until `query_command_status(command_id)` reconciles state.
2. **`place_held_object(arm, target_center_xy_m, release_z, target_heading_rad, pick_point_xy_m, pick_center_xy_m, pick_heading_rad, pick_jaw_yaw_rad, transit_z, min_rim_z_m, retreat_after_release, command_id)`:**
   - Computes exact SE(2) rigid-body lever-arm compensated fingertip goal `(drop_x, drop_y, drop_jaw_yaw_rad)` via `compute_se2_rigid_placement`, enforces `effective_release_z >= min_rim_z_m` when placing into walled receptacles, splits large mid-air wrist yaw rotations (`|dyaw| > 1.50 rad`) at `transit_z` before lateral/vertical insertion, opens gripper smoothly, and retreats vertically to `transit_z` before any lateral motion.
   - Refuses pre-motion (`status="limit_refusal"`, `0` physical steps) if IK or self/inter-arm collision fails at any waypoint, leaving the held object undisturbed for SIRA policy fallback (e.g., staging in `shared_handoff_x`).

---

## 4. Verification Requirements

- Pure-stdlib unit tests (`tests/test_manipulation_contract.py`) covering exact 3D stereo ray triangulation (convergent, skew-rejected, parallel-rejected), SE(2) off-center rigid-body placement math, and 2D corridor stroke covering.
- Embodiment integration tests (`tests/test_robodojo_mcp_embodiment.py`) covering medial-axis handle grasp selection on T-shaped/wide-pan contours, 3D receptacle calibration, `grasp_object` wrist-cam servo + empty-grasp handling, `place_held_object` SE(2) lever-arm + rim-floor guard, and fault injection (transport drop -> `unknown` receipt -> `limit_refusal` until `query_command_status`, episode identity drift, and unreachable refusal with `0` steps).

---

## 5. LADDER `SimplerEnv-Long` Producer & State Ownership for `EvidenceScene 3.3.1`

Before upgrading `benchmarks/ladder_simpler_bench.py` from `EvidenceSceneRuntime` v3.1 observability-only gating to `EvidenceScene 3.3.1` spatial-relation and structural-affordance perception, existing producer/state ownership is documented and preserved:

1. **Simulator & Host Actuation (`LadderSimplerArmHost`):**
   - Owns ManiSkill 3 / SAPIEN 3 WidowX 250S physics (`expose_privileged=False`), raw calibrated `480x640` RGB-D camera readout (`rgb`, `depth_m`, `intrinsics`, `base_from_camera`), EEF/gripper proprioception, bounded motion primitives (`retract_clear_view`, `pick_object_3d`, `place_on_receptacle_3d` with rigid-body off-center grasp offset compensation when grasping away from centroid), and harness-only terminal evaluation (`verify_episode`).
2. **Spatial State & Structural Affordance Perception (`EvidenceScene 3.3.1` + `LadderRGBDPerceptionOwner` / `OpenVocabLadderRGBDPerceptionOwner`):**
   - `EvidenceScene 3.3.1` (`EvidenceSceneRuntime`, `CalibratedCameraObservation`, `SpatialRelationEvaluator`, `reconstruct_entity_geometry_from_rgbd`, `AffordanceAnalyzer`, `ObjectKnowledgeRegistry`) owns calibrated 3D surface reconstruction, 3D height-continuity & undilated occupancy splitting of touching objects/rims, dataset-derived physical dimension consistency checks, upper-surface ridge centering (eliminating oblique side-wall depth skirt bias), and collision-checked 3D grasp proposals (`grasp_handle` / `grasp_body`).
   - `OpenVocabLadderRGBDPerceptionOwner` owns open-vocabulary 2D proposals (`Grounding DINO` + `SAM 2.1`), action-conditioned `DINO-WM` instance tracking (`notify_pick_executed` / `notify_place_executed`), WidowX jaw-axis yaw conversion, and persistent receptacle support hull estimation. Zero simulator ground truth (`env.objs`, `oracle`) or fabricated entities enter perception.
3. **SIRA Policy Execution (`v_final_evolved.py` under `GovernedMCPProxy`):**
   - Owns goal compilation from `parsed_plan`, stage progress, unknown-receipt reconciliation, and `0`-online-LLM MCP tool dispatch.
