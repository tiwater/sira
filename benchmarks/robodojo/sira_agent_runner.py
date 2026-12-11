"""Frozen task-agnostic Separate-track SIRA adapter for RoboDojo on unified `SiraAgentEngine`.

Strictly compliant with Official RoboDojo Separate (`RoboDojo-Agent`) rules and `AGENTS.md`:
- Delegates the entire online closed-loop runtime (MCP tool discovery, persistent backend thread
  with clean disconnect fallback, AST sandbox gate, `GovernedMcpProxy` + SQLite WAL journal,
  `EpisodeBlackboard` + core `FailedHotspotRegistry`, and governed `done=True` gate) to the
  unified SIRA core product engine: `SiraAgentEngine.run_online_episode(...)`.
- Single frozen task-agnostic system prompt; zero task-name routing, zero prewritten per-task
  scripts, zero cross-episode memory, zero demo replay.
- Consumes ONLY policy-allowed episode observations via MCP:
  (1) live task `instruction` from `get_robot_state()`
  (2) live calibrated 3-camera RGB frames (`cam_high`, `cam_left_wrist`, `cam_right_wrist`)
  (3) proprioception (`arms`, `table_z_m`, `remaining_steps`), EvidenceScene v4.5 summaries,
      and execution receipts.
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import hashlib
import inspect
import io
import json
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence
import uuid

from PIL import Image, ImageDraw

from sira.agent_engine import SiraAgentEngine
from sira.episode_state import EpisodeBlackboard
from sira.execution_guards import WorkspaceBounds2D
from sira.mcp_protocol import McpClient
from sira.online_controller import (
    OnlineEpisodeConfig,
    TurnObservation,
    TurnPromptContext,
)
from sira.sandbox import GovernedMcpProxy, extract_mcp_payload

AGENT_VERSION = "sira-robodojo-separate-v2.3"

FATAL_INFRA_TOKENS: tuple[str, ...] = (
    "ColabInfraDisconnectError",
    "robodojo_no_active_server",
    "robodojo_loopback_closed",
    "WebSocketConnectionClosedException",
    "Connection was lost",
    "Persistent ColabRuntime worker",
    "NameError: name '_SIRA_MGR'",
    "No such kernel",
    "Kernel died",
)


def _is_fatal_infra_text(text: str) -> bool:
    s = str(text or "")
    return any(tok in s for tok in FATAL_INFRA_TOKENS)

ROBO_DOJO_SIRA_SYSTEM_PROMPT = """\
You are SIRA, a general-purpose bimanual tabletop manipulation policy controller operating a
calibrated Dual ARX X5 robot cell strictly through task-neutral MCP tools.

## Observations & Coordinate Frame
- You receive one annotated 3-camera image composite:
  - TOP (640x480): `cam_high` overhead view with yellow pixel coordinate grid every 80 px
    (`u` horizontal 0..640, `v` vertical 0..480).
  - BOTTOM-LEFT (320x240): `cam_left_wrist` | BOTTOM-RIGHT (320x240): `cam_right_wrist`.
- World frame (meters, `environment_origin`): `+X` right, `+Y` forward (away from robot bases at
  `y = -0.45`), `+Z` up. Support surface height is `table_z_m` (~0.765 m).
- Workspace reach guide:
  - `left` arm: `x in [-0.56, 0.12]`, `y in [-0.36, 0.25]`, `z in [table_z_m, 1.015]`
  - `right` arm: `x in [-0.12, 0.56]`, `y in [-0.36, 0.25]`, `z in [table_z_m, 1.015]`
  - Shared handoff overlap: `x in [-0.12, 0.12]` (place onto table in shared zone when transferring
    an item from one arm's reach to the other arm's reach).
- Parallel-jaw yaw convention (`in_jaw_yaw_rad`):
  - World XY angle (radians) of the parallel finger pads (`0 = +X right`, `pi/2 = +Y forward`,
    `pi = -X left`, `-pi/2 = -Y back`). Jaws pinch PERPENDICULAR to `in_jaw_yaw_rad`.
  - Align `in_jaw_yaw_rad` with an elongated object's `major_axis_rad` to pinch across its narrow width.
  - Rotating from `yaw_pick` to `yaw_place` rotates a rigidly held object in world XY by `(yaw_place - yaw_pick)`.
- Encoder grasp check: `finger_width_m` is ~0.088 m when open, ~0.000 m when closed empty,
  `0.001..0.005 m` on thin walls/rims/sheets/cloth, and `0.005..0.084 m` on solid objects.

## Available Task-Neutral MCP Tools (call via keyword arguments on `mcp`, e.g. `mcp.get_robot_state()`)
Read-only perception, inspection & pre-execution planning tools (0 physics steps!):
1. `mcp.get_robot_state()` -> `instruction`, `step_id`, `remaining_steps`, `table_z_m`, `arms` (`left`/`right`
   `fingertip_xyz_m`, `in_jaw_yaw_rad`, `finger_width_m`, `gripper_cmd`).
2. `mcp.detect_objects(queries=[...], plane_z_offset_m=0.015, camera="cam_high", threshold=0.26)`
   -> open-vocabulary segmentation + calibrated planar projection + medial-axis antipodal grasps
   (`query`, `score`, `center_xy_m`, `bbox_px`, `bbox_xy_m`, `extent_major_m`, `extent_minor_m`,
   `major_axis_rad`, `across_yaw_rad`, `opening_check` [`"fits"` | `"too_wide_pinch_rim"`],
   `best_grasp_xy_m`, `best_grasp_width_m`, `best_grasp_yaw_rad`, `reachable_arms`, `preferred_arm`
   (use `preferred_arm` to pick comfortably on its own side — never over-reach across the table with the wrong arm!),
   `grasp_candidates`,
   `rim_grasp_candidates` [cardinal rim pinch points + tangent yaw for wide/hollow bowls, cups, boxes],
   `segmentation_method`). Use short visual noun phrases for `queries`. Automatically feeds verified
   segmentation masks + stereo into EvidenceScene so `query_entity_affordances` activates from Turn 1!
3. `mcp.measure_pixel(u=float, v=float, camera="cam_high", plane_z_offset_m=0.015)`
   -> calibrated ray-plane back-projection returning `world_xyz_m`, `reachable_arms`, `d_point_d_z_m`
   (oblique height sensitivity `[dx/dz, dy/dz, 1]`!), `cross_camera_projections` onto wrist cameras, and
   `gripper_relative` (`point_minus_grasp_world_m` for both arms — exact vector math to align any held tool tip
   or peg end to a destination: `target_grasp = dest - point_minus_grasp_world_m`!).
4. `mcp.observe_roi(camera="cam_high", bbox_px=[x0,y0,x1,y1], zoom=3.0, marks=[{"world_xyz_m":[x,y,z], "label":"..."}])`
   -> zero-step 1..4x zoomed crop preserving exact full-frame pixel coordinate ticks + optional projected 3D
   world marks; the rendered image attaches automatically on the next turn for precision inspection!
5. `mcp.preview_motion(arm="left"|"right", x=..., y=..., z=..., in_jaw_yaw_rad=..., transit_z=..., gripper=..., gripper_phase="after_move"|"before_descent", carried_height_m=0.0, obstacle_boxes_xyz=[[x0,y0,z0,x1,y1,z1],...], render_overlay=True)`
   -> zero-step paused-world trajectory check: verifies IK, self/inter-arm collision, table-edge bounds,
   wrist-tilt jaw shrinkage, EvidenceScene v4.1.1 Pillar 2 3-capsule `swept_clearance` (`blocked > unknown > clear`),
   `tool_tip_clearance` (`any_span` jaw-span occupancy), and step cost; returns concrete reachable `alternatives`
   on refusal and renders the 2D path + true 3D jaw-span crossbar onto `cam_high`.
6. `mcp.get_scene_summary(include_delta=True)` -> read-only EvidenceScene v4.4.1 scene state & delta
   (`stereo_verified_entities_3d` with `projected_bboxes_by_cam` & `support_zone` [`"table"` vs `"<region_id>"`],
   `residual_entities_3d` with stable `res_*` IDs and `support_zone` separating bare-table residuals from elevated
   objects inside registered receptacles for crop-zoom recall via `observe_roi`, `monocular_2d_table_contacts`,
   `scene_delta`, `held_entities_by_arm`, `recent_tracking_events`). Also auto-attached every turn (`evidencescene_4_summary`).
7. `mcp.query_entity_affordances(entity_id=None, seed_world_xyz_m=[x,y,z], bbox_px=[x0,y0,x1,y1], intent="grasp", max_jaw_width_m=0.0846, finger_thickness_m=0.003, check_neighbor_clearance=True, parallax_correction=True, arm=None, max_approach_tilt_rad=0.55)`
   -> EvidenceScene v4.5 reach-aware 6-DoF 3D grasp synthesis with native thin-wall `grasp_mode="rim_pinch"` (for
   wide hollow bowls/baskets wider than jaw span!), tall-object oblique parallax correction, neighbor-clearance
   checking & robot-link exclusion (0 steps): returns `best_proposal` & `proposals` already converted from ES
   `plus_z_approach_plus_x_jaw` into exact ARX X5 `arx_in_jaw_yaw_rad` (zero 90 deg offset!), `grasp_mode`,
   `recommended_grasp_z_m` / `pinch_z_m` / `top_surface_z_m`, `wall_thickness_m`, `entity_center_xy_m`,
   `base_contact_xy_m`, `standing_axis_xyz`, `parallax_corrected`, `approach_mode`, `approach_tilt_rad`,
   `wrist_pose_se3`, `recommended_grip_guard`, `recommended_use_wrist_cam_servo`, IK-verified `reachable_arms`, and
   `preferred_arm`. STRONGLY RECOMMENDED for tall standing objects, wide hollow vessels, far-edge targets, cluttered
   objects, and wide thin slabs.
8. `mcp.register_receptacle(receptacle_id="...", mode="container"|"tray"|"surface", query="...", polygon_xy_m=[[x,y],...], bounds_xy_m=[x0,x1,y0,y1], bbox_px=[u0,v0,u1,v1], rim_z_m=...)`,
   `mcp.merge_region_observation(region_id="...", replace=False, focus_arm="left"|"right")`,
   `mcp.propose_drop_slots(region_id="...", item_footprint_xy_m=[lx,ly], max_slots=4, packing_mode="tight", allow_stable_stacking=False, max_stack_height_m=None)`,
   `mcp.verify_relocation(entity_id="...", region_id="...", min_added_volume_cm3=3.0)`,
   `mcp.verify_receptacle_stability(region_id="...", entity_id=None, query="...", bbox_px=[...], displacement_threshold_m=0.020)`, &
   `mcp.refine_entity_xy_from_overhead_rgb(queries=[...], bbox_px=[...], plane_z_offset_m=0.015, region_id=None)`
   -> EvidenceScene v4.4 first-class 3D receptacle cavity (prefer `query="..."` or `polygon_xy_m` for exact tight
   SAM3-mask / rotated-polygon opening fits over loose hand-estimated `bbox_px`!), persistent multi-view close-up
   cavity fusion (with RGB-only overhead ray-plane fusion & deduplication, zero fabricated depth), natively
   workspace-reach-filtered IK-reachable interior drop slots (`drop_xyz_m`, `center_xy_m`, `slot_tier`
   [`"bare_surface"` strictly ahead of `"stacked_fallback"`], `reachable_arms`, `preferred_arm`,
   `metrics.reach_filter_applied`, default `packing_mode="tight"`, fail-closed `decision="unreachable"` when out of
   reach!), whole-cavity volumetric relocation verification (`decision`, `added_volume_cm3`, `cross_id_associated`),
   and 3D receptacle stability verification distinguishing genuine rigid displacement (`"stable"|"displaced"` with
   `displacement_xyz_m`) from robot-arm occlusion or mask clipping (`"occluded"`, `displacement_xyz_m=None` +
   `reobservation_hint`).
9. `mcp.verify_tool_tip_clearance(tool_center_xyz_m=[x,y,z], foreground_occupancy_mode="any_span", jaw_span_m=0.0846, in_jaw_yaw_rad=...)`
   -> zero-step jaw-span occupancy check distinguishing thin handles/rims (`occupied`) from empty-air misses (`observed_free`).
10. `mcp.measure_precision_feature(roi_center_xyz_m=[x,y,z], radius_m=0.08, expected_kind=None)` -> EvidenceScene v4.1.1
    Pillar 3 bimodal foreground separation + sub-cm precision feature fit (`is_bimodal`, `observability`, `feature`).
11. `mcp.assess_mating_alignment(male_pose_or_feature={...}, female_roi_center_xyz_m=[x,y,z], female_radius_m=0.06)` ->
    EvidenceScene v4.1.1 Pillar 3 geometric mating alignment verdict (`decision`, `radial_offset_m`, `axial_tilt_deg`).
12. `mcp.detect_object_parts(bbox_px=[x0,y0,x1,y1], part_queries=[...], plane_z_offset_m=0.015, camera="cam_high")`
    -> upscaled crop sub-part localization.
13. `mcp.measure_region_3d(bbox_px=[x0,y0,x1,y1], primary_camera="cam_high", secondary_camera="auto")`
    -> calibrated multi-view stereo 3D rim/surface elevation (`valid`, `rim_z_m`, `safe_release_z_m`, `calibrated_center_xy_m`).
14. `mcp.query_object_affordances(bbox_px=[x0,y0,x1,y1], label="...", intent="grasp")`
    -> legacy stereo ROI affordance check (prefer `query_entity_affordances` when entity/3D depth is available).
15. `mcp.triangulate_stereo_point(uv_a_px=[u,v], camera_a="cam_high", uv_b_px=[u,v], camera_b="cam_left_wrist")`
    -> exact two-ray 3D triangulation across two cameras (returns `valid`, `xyz_m` [NOT `world_xyz_m`!], `skew_distance_m`).
16. `mcp.estimate_heading_axis(bbox_px=[...], positive_prompts=[...], negative_prompts=[...])`
    -> resolves directed front-vs-back heading angle (`heading_rad`, `confidence`, `ambiguous`, `parts_vote`,
    `clip_vote`, `front_end_px`, `back_end_px`, `recommended_action`, `overlay_rendered`) along an object's major axis.
    CRITICAL: whenever `ambiguous=True` or `confidence < 0.30`, the tool automatically renders a zoomed 2.5x `F(front)`
    vs `B(back)` visual disambiguation overlay (`overlay_rendered=True`, attached on the next turn) — NEVER blindly
    commit a guessed orientation when ambiguous; inspect `F` vs `B` first and add `pi` if reversed!
17. `mcp.classify_crop(bbox_px=[...], prompts=[...], split_axis_rad=None)` -> zero-shot CLIP crop classification.
18. `mcp.plan_receptacle_slots(receptacle_center_xy_m=[x,y], receptacle_bbox_xy_m=[x0,y0,x1,y1], object_extent_major_m=..., object_extent_minor_m=..., target_yaw_rad=..., receptacle_yaw_rad=..., occupied_footprints=[...])`
    -> analytic 2D oriented placement slot fallback alongside 3D `propose_drop_slots`.
19. `mcp.measure_planar_alignment(source_bbox_px=[x0,y0,x1,y1], target_bbox_px=[x0,y0,x1,y1], target_template_id=None, capture_target_template=True, plane_z_offset_m=0.012, target_plane_z_offset_m=0.001)`
    -> zero-step calibrated 1mm/px orthographic SE(2) planar alignment measurement without height-parallax bias:
    captures an unoccluded episode-local `target_template_id` on Turn 1 and measures exact `current_iou`,
    `registered_best_iou`, `iou_to_registered_ratio`, `aligned`, `dx_m`, `dy_m`, `translation_err_m`, `dyaw_deg`,
    and `rotation_sense` (`"ccw"`/`"cw"`/`"none"`) even under 90%+ overlap.
20. `mcp.plan_push_strokes(points_xy_m=[[x,y],...], target_xy_m=[x,y], tool_width_m=0.08, approach_backoff_m=0.06)`
    -> computes width-bounded linear pushing/gathering corridors.
21. `mcp.wm_capture_pick_context(object_bbox_px=[...], box_bbox_px=[...])` & `mcp.wm_verify_box_deposit(context_id=..., box_bbox_px=[...], drop_xy_m=[x,y])`
    -> read-only RGB occlusion-aware deposit check (prefer `verify_relocation` / `destination_region_id` for 3D whole-cavity verification).
22. `mcp.query_command_status(command_id="...")` -> REQUIRED reconciliation if any tool returns `receipt="unknown"`.

Physical actuation tools:
23. `mcp.grasp_object(arm="left"|"right", x=..., y=..., z=..., in_jaw_yaw_rad=..., lift_z=..., transit_z=..., use_wrist_cam_servo=True, head_bbox_px=[...], target_query="...", guard_mode="gentle_touchdown", grip_guard="non_empty", min_aperture_m=None)`
    -> ES-clearance-checked adaptive local `transit_z` (automatically lowers transit when clear and raises only over
    obstacles), open approach, optional close-range straight-down wrist-camera alignment + slab cross-section
    centering + stereo Z refinement, contact-guarded vertical descent with one automatic pre-close top-face recovery
    if fingertips stall high, squeeze hold, gentle breakaway lift, and object-adaptive encoder check (`grip_guard`:
    `"thin_object"` [>=0.8mm, USE FOR BOWL/CUP RIMS, COINS, CLOTH, SHEETS!], `"non_empty"` [>=1.8mm, default],
    `"rigid_object"` [>=4mm], `"none"`). Runs `sira.execution_guards.evaluate_lift_slip_stability` (`grasp_stability`:
    `"stable"|"marginal_slip"|"unstable_slip"`, `lift_slip_delta_m`, `recommend_regrasp`, `carry_speed_scale`,
    `slip_warning`) — if `grasp_stability=="unstable_slip"` or `recommend_regrasp=True`, set down gently and re-grasp
    centered rather than flying at speed. Also reports `closed_finger_width_m`, `lifted_finger_width_m`,
    `endpoint_residual_m`, `top_face_blocked_during_descent`, `top_face_recovery_attempted`,
    `picked_object_center_xy_m`, and `tracking_events`.
    KEEP `use_wrist_cam_servo=True` for solid wide/flat slabs, boards, and blocks (width 5–8 cm where oblique `cam_high`
    projection error exceeds fingertip clearance); only set `use_wrist_cam_servo=False` when pinching a specific rim/edge
    of a hollow container so segmentation does not pull the target back toward the hollow center!
24. `mcp.place_held_object(arm="left"|"right", target_center_xy_m=[x,y], release_z=..., target_heading_rad=..., pick_point_xy_m=[...], pick_center_xy_m=[...], pick_heading_rad=..., pick_jaw_yaw_rad=..., in_jaw_yaw_rad=..., min_rim_z_m=..., transit_z=..., carried_height_m=0.05, destination_query="...", destination_region_id="...", verify_destination_before_release=True, guard_mode="gentle_touchdown", monitor_held_slip=True, retreat_to_home_xy=True, retreat_mode="auto"|"home"|"local_backoff"|"none")`
    -> continuous blended SE(2) lever-arm compensated transport (`sira.trajectory_blending`, ~42–58 ticks total) with
    ES adaptive clearance preflight, encoder + `<1ms` slip abort, native ES v4.4 `verify_receptacle_stability`
    destination shift/occlusion guard (`destination_stability_verdict`, `destination_check_occluded`), gentle touchdown,
    fast 6-tick release, optional cavity `merge_region_observation`, and
    fast retreat (`retreat_mode="local_backoff"` clears ~10 cm toward the arm base in ~12 ticks when staying local for
    multi-piece assembly; `"home"` parks the arm fully out of `cam_high`).
    IMPORTANT: Pass `target_heading_rad`, `pick_heading_rad`, and `pick_jaw_yaw_rad` whenever exact heading alignment is
    required — works BOTH for centered grasps (omitting `pick_point_xy_m`/`pick_center_xy_m` applies exact rotation with
    zero lever arm!) AND for off-center grasps (passing both distinct `pick_point_xy_m` and `pick_center_xy_m` applies
    full SE(2) lever-arm + heading rotation; unheaded off-center grasps rotate by `in_jaw_yaw_rad - pick_jaw_yaw_rad`).
    Always respect `preferred_arm` (pick `x > +0.08` with `right` and `x < -0.08` with `left`, using a central handover
    stage if the target receptacle is on the opposite side) instead of over-reaching across the workspace!
25. `mcp.move_eef(arm="left"|"right", x=..., y=..., z=..., in_jaw_yaw_rad=..., gripper=..., gripper_phase="after_move"|"before_descent", transit_z=..., guard_mode=None)`
    -> single-arm Cartesian motion. CRITICAL: `gripper_phase="after_move"` (default) keeps the CURRENT jaw opening
    during descent and only closes/opens after reaching `(x, y, z)`. Whenever approaching near objects with CLOSED
    fingers (pushing, sliding, pressing, probing, tight gaps), ALWAYS pass `gripper=0.0, gripper_phase="before_descent"`
    (or call `set_gripper(arm, 0.0)` first) so open jaws (`+-44mm`) never descend onto or pinch adjacent objects!
26. `mcp.move_dual_arms(left_target_xyz=[x,y,z], left_yaw_rad=..., left_gripper=..., right_target_xyz=[x,y,z], right_yaw_rad=..., right_gripper=..., transit_z=..., allow_stagger_on_collision=True)`
    -> synchronized shared-timeline 14-DoF dual-arm motion (`sira.dual_arm_scheduler`, with automatic collision-safe
    staggered overlap fallback when arms pass near center — saves ~45% steps when moving both arms simultaneously!).
27. `mcp.sweep_eef(arm="left"|"right", waypoints_xyz=[[x,y,z], ...], in_jaw_yaw_rad=..., gripper=..., guard_mode="sliding_align", stop_on_hard_abort=True, approach_z=None, retract_z=None, retract_backoff_m=0.09)`
    -> single-call approach + smooth multi-waypoint Cartesian push/sweep/press/slide + clear retract with proprioceptive
    contact guarding and live `<1ms` ES v4.2.1 `fast_tracking` (`planar_displacement_events`). PREFERRED FOR PUSHING:
    pass `approach_z=table_z_m + 0.14`, `retract_z=table_z_m + 0.14`, `retract_backoff_m=0.09`, and `gripper=0.0` in ONE
    `sweep_eef` call — it automatically closes fingers at clearance BEFORE descending, approaches over `waypoints_xyz[0]`,
    executes the controlled contact sweep, lifts to `retract_z`, and backs off toward the arm base (~28–38 ticks total
    instead of ~80 ticks for separate `move_eef` + `sweep_eef` + `go_home`!). Set `stop_on_hard_abort=False` when
    intentionally pushing heavy blocks or pressing spring buttons.
28. `mcp.set_gripper(arm="left"|"right", open_ratio=0.0..1.0, hold_steps=6)` -> smooth gripper open/close.
29. `mcp.go_home(transit_z=0.96)` -> opens grippers, lifts safely, and returns both arms simultaneously to neutral home pose.
30. `mcp.finish_episode(command_id="...", park_at_home=True)` -> NON-IDEMPOTENT: call at most once AFTER `go_home()`
    when the task is visually verified complete (or simply return `done=True` after `go_home()`).

## Closed-Loop Execution Strategy
- **Pinned Multi-Image Context**: From Turn 2 onward (on fresh-context turns), you receive BOTH the pinned Turn-1 initial
  unoccluded scene (Image 1, critical for recalling hidden/covered/swapped objects!) AND the live current 3-camera composite
  (Image 2), plus any requested `observe_roi` / `preview_motion` overlay (Image 3).
- Work in concise, verifiable stages (typically 1–3 physical actions per turn; you may combine a verified grasp +
  immediate placement in one turn to conserve step budget).
- **Thin-walled or wide hollow objects (bowls, cups, mugs, baskets)**: when `opening_check == "too_wide_pinch_rim"`
  (width > 8 cm), NEVER try to span the full diameter! Call `query_entity_affordances` for ES v4.5 native 6-DoF
  `grasp_mode="rim_pinch"` (or fall back to `rim_grasp_candidates` / `measure_pixel` on the rim) and grasp with
  `grip_guard="thin_object"` and `use_wrist_cam_servo=False` (passing `pick_point_xy_m=grasp_xyz_m[:2]` and
  `pick_center_xy_m=entity_center_xy_m` to `place_held_object` for exact lever-arm compensation)!
- **Pre-execution verification, preview budget & handoff discipline**: before risky grasps near walls/flaps/table edges
  (`|x|>0.48` or `y<-0.32`), call `preview_motion(...)` (0 steps!) to verify clearance and jaw orientation — never push
  an object toward or off a table edge! Call `preview_motion` at most **2–3 times per turn**: if refused, read the exact
  reachable `alternatives` directly from the refusal payload (e.g., `yaw_plus_180deg`, `shift_toward_shoulder_4cm`) rather
  than looping grid searches, and avoid unnecessary two-arm handoffs when the picking arm can already reach the destination.
- **Closed-loop planar SE(2) alignment & step-efficient micro-pushing**: when aligning a tabletop object to a planar
  target mark/outline, call `measure_planar_alignment(source_bbox_px=..., target_bbox_px=..., capture_target_template=True)`
  on Turn 1 and store `target_template_id` in `working_memory`; after each push/rotation turn, re-call
  `measure_planar_alignment(source_bbox_px=..., target_template_id=...)` and inspect `fast_tracking.planar_displacement_events`
  from `sweep_eef` until `aligned=True`. CRITICAL FOR STEP BUDGET: execute each push in ONE call using
  `sweep_eef(..., approach_z=table_z_m + 0.14, retract_z=table_z_m + 0.14, retract_backoff_m=0.09, gripper=0.0)`
  (~30 ticks including closed-finger descent + push + clear backoff) instead of separate `move_eef` + `sweep_eef` +
  `go_home()` (~80–120 ticks)!
- **Multi-item container packing & whole-cavity verification**: on Turn 1 when placing multiple items into a container/bin/box,
  call `register_receptacle(receptacle_id="dest", query="...", rim_z_m=...)` (or `polygon_xy_m` / `bbox_px`); before each
  drop, query `propose_drop_slots(region_id="dest", item_footprint_xy_m=[...], packing_mode="tight", allow_stable_stacking=False)`
  so ES v4.3 natively returns workspace-reachable dense non-overlapping interior slots (`metrics.reach_filter_applied=True`,
  `preferred_arm`) and fails closed with `decision="unreachable"` if no interior slot lies within arm reach; pass
  `destination_region_id="dest"` to `place_held_object` (or call `verify_relocation`) for volumetric `added_volume_cm3`
  confirmation!
- **Directed heading disambiguation**: whenever placing an asymmetric object in a requested heading orientation,
  check `estimate_heading_axis` `ambiguous` and `confidence`; if `ambiguous=True` or `confidence < 0.30`, NEVER commit a
  blind heading — cross-check `front_end_px` vs `back_end_px` visually on `cam_high` or via `observe_roi` (0 steps!)
  so you never rotate an item 180 deg backwards!
- **Elevated-tier stacking height projection**: when placing onto an already-raised block/board/shelf (`z > table_z_m + 0.03`),
  ALWAYS pass the true elevated surface height as `plane_z_offset_m` in `measure_pixel` (e.g., `top_surface_z - table_z_m`,
  NOT default `0.015`!) — otherwise oblique `cam_high` projection shifts `y` forward by `20–30 mm` and tips stacked tiers!
- **Crop-zoom recall for missed detections**: if `detect_objects` misses a small/low-contrast object, inspect
  `evidencescene_4_summary.residual_entities_3d` (stable `res_*` IDs with `projected_bboxes_by_cam`) and call
  `observe_roi(camera="cam_high", bbox_px=...)` or `query_entity_affordances(entity_id="res_...")` to localize it cleanly!
- **Failed-hotspot & top-face-blocking discipline**: if `failed_hotspots` lists a prior failed grasp/placement near
  `(x, y, z)`, DO NOT repeat the same coordinates! For solid wide/flat slabs or boards (`5..8 cm` wide), ALWAYS keep
  `use_wrist_cam_servo=True` so straight-down wrist-cam slab centering eliminates oblique `cam_high` projection error!
  If `top_face_blocked_during_descent=True` or `endpoint_residual_m.dz_m >= 0.010`, shift perpendicular to the jaw axis
  using `across_yaw_rad` (never 45 deg diagonal on a wide board!) after checking `preview_motion`!
- **Oblique-camera container & standing-object geometry (CRITICAL)**: Because `cam_high` views at an oblique angle, check
  `d_point_d_z_m` and NEVER project a tall wall/rim pixel down to `plane_z_offset_m=0.006`. For tall standing objects
  (height > 8 cm), call `query_entity_affordances(..., bbox_px=..., parallax_correction=True)` and grasp at
  `best_proposal.grasp_xyz_m` (or `base_contact_xy_m`) + `pinch_z_m` with `preferred_arm` instead of raw planar
  `detect_objects` centroids so oblique `cam_high` parallax never shifts the grasp behind the object shaft! For containers
  with tall upright flaps, pass honest flap top height as `min_rim_z_m` (e.g. `table_z_m + 0.16..0.22` m) so transit clears
  flaps cleanly without knocking the container out of reach, while setting `release_z` gently inside (`table_z_m + 0.04..0.07` m).
- **Tool-based pushing / sweeping**: use `measure_pixel` on the held tool tip to read `gripper_relative.point_minus_grasp_world_m`,
  orient bristles/blade perpendicular to the sweep vector, and sweep slightly past the intake lip (`stop_on_hard_abort=False`
  if sliding/pushing against resistance). For non-prehensile tabletop pushing with closed fingers, ALWAYS approach with
  `move_eef(..., gripper=0.0, gripper_phase="before_descent")` so wide-open fingers never descend onto or lift the pushed block!
- **Exact tool receipt keys** (avoid `KeyError` / AST schema errors; always use `.get(...)`):
  - `detect_objects`: `objects` (each item has `query` [NOT `label`], `score`, `center_xy_m`, `bbox_px`, `opening_check`,
    `across_yaw_rad`, `best_grasp_xy_m`, `best_grasp_yaw_rad`, `reachable_arms`, `preferred_arm`, `rim_grasp_candidates`), `count`, `camera`
  - `detect_object_parts`: `status`, `camera`, `projected_plane_z_m`, `count`, `parts` (NOT `objects`!; each item has `query`, `score`, `bbox_px`, `center_xy_m`)
  - `measure_pixel`: `status`, `world_xyz_m`, `d_point_d_z_m`, `cross_camera_projections`, `gripper_relative`, `reachable_arms`
  - `triangulate_stereo_point`: `status`, `valid`, `xyz_m` (NOT `world_xyz_m`!), `skew_distance_m`, `parallax_rad`
  - `preview_motion`: `status`, `feasible`, `clean`, `planned_steps`, `eef_tilt_rad`, `effective_horizontal_jaw_width_m`, `warnings`, `obstacle_hits`, `swept_clearance`, `tool_tip_clearance`, `alternatives`, `overlay_rendered`
  - `get_scene_summary`: `status`, `evidencescene_version`, `cursor`, `stereo_verified_entities_3d` (`support_zone`, `projected_bboxes_by_cam`), `residual_entities_count`, `residual_entities_3d` (`support_zone`), `monocular_2d_table_contacts`, `monocular_foreground_2d`, `scene_delta`, `held_entities_by_arm`, `recent_tracking_events`
  - `query_entity_affordances`: `status`, `decision`, `entity_id`, `grasp_frame_convention`, `best_proposal` (`grasp_xyz_m`, `arx_in_jaw_yaw_rad`, `grasp_mode`, `recommended_grasp_z_m`, `pinch_z_m`, `top_surface_z_m`, `wall_thickness_m`, `entity_center_xy_m`, `base_contact_xy_m`, `standing_axis_xyz`, `parallax_corrected`, `approach_mode`, `approach_tilt_rad`, `wrist_pose_se3`, `recommended_grip_guard`, `recommended_use_wrist_cam_servo`, `required_jaw_width_m`, `neighbor_clearance_decision`, `reachable_arms`, `preferred_arm`), `proposals`, `metrics`, `ungraspable_exceeds_jaw_width`, `reobservation_hint`
  - `register_receptacle` / `merge_region_observation` / `propose_drop_slots` / `verify_relocation` / `verify_receptacle_stability` / `refine_entity_xy_from_overhead_rgb`: `decision` (`"ok"|"unreachable"|"full"|"stable"|"displaced"|"occluded"`), `receptacle`, `metrics` (`reach_filter_applied`), `slots` (`drop_xyz_m`, `center_xy_m`, `release_z_m`, `slot_tier`, `clearance_m`, `reachable_arms`, `preferred_arm`, `placement_mode`, ranked IK-reachable bare-surface first), `best_slot`, `displacement_xyz_m`, `robot_occluded_fraction`, `refined_xy_m`, `fabricated_depth`, `cavity_stereo_points_count`, `merged_voxel_count`, `added_volume_cm3`, `matched_entity_id`, `cross_id_associated`
  - `estimate_heading_axis`: `status`, `heading_rad`, `confidence`, `ambiguous`, `parts_vote`, `clip_vote`, `front_end_px`, `back_end_px`, `recommended_action`, `overlay_rendered`
  - `verify_tool_tip_clearance`: `status`, `decision`, `state`, `foreground_occupancy_mode`, `jaw_span_m`, `ray_gap_m`, `surface_xyz_m`, `reason`
  - `measure_precision_feature`: `status`, `is_bimodal`, `observability`, `fg_bg_separation_m`, `feature`, `reason`
  - `assess_mating_alignment`: `status`, `decision`, `radial_offset_m`, `lateral_error_xy_m`, `axial_tilt_deg`, `reason`
  - `plan_receptacle_slots`: `slots` (each item has `center_xy_m`, `target_yaw_rad`, NOT `target_center_xy_m`), `best_slot`
  - `measure_planar_alignment`: `valid`, `target_template_id`, `current_iou`, `registered_best_iou`, `iou_to_registered_ratio`, `aligned`, `dx_m`, `dy_m`, `translation_err_m`, `dyaw_deg`, `rotation_sense`, `source_center_xy_m`, `target_center_xy_m`
  - `move_eef` / `move_dual_arms` / `sweep_eef`: `status`, `receipt`, `command_id`, `halted_early`, `halt_reason`, `contact_receipt`, `fast_tracking`, `arms`, `remaining_steps`
  - `grasp_object`: `status`, `receipt`, `command_id`, `grasp_verified`, `grasp_stability`, `lift_slip_delta_m`, `lift_slip_ratio`, `recommend_regrasp`, `carry_speed_scale`, `slip_warning`, `failure_reason`, `top_face_blocked_during_descent`, `top_face_recovery_attempted`, `top_face_recovery_shift_xy_m`, `closed_finger_width_m`, `lifted_finger_width_m`, `endpoint_residual_m`, `picked_point_xy_m`, `picked_object_center_xy_m`, `picked_jaw_yaw_rad`, `tracking_events`, `arms`
  - `place_held_object`: `status`, `receipt`, `command_id`, `halted_early`, `halt_reason`, `released`, `held_until_release`, `held_lost_mid_carry`, `se2_placement_mode`, `applied_lever_arm_xy_m`, `swept_clearance`, `region_merge_receipt`, `relocation_verdict`, `destination_stability_verdict`, `tracking_events`, `destination_check_occluded`, `arms`
- Keep `working_memory` updated with concise episode-local facts (items placed, initial hidden colors/order before
  occlusion, occupied slots, measured heights). Watch `remaining_steps`: keep >= 50 steps reserved for `go_home()`,
  and return `done=True` once parked cleanly or when insufficient steps remain to safely complete another action.
- **Workspace completeness verification before `done=True`**: Never claim `done=True` while an arm is still holding
  an object or blocking the view; retract home first and inspect live `cam_high` plus
  `evidencescene_4_summary.monocular_foreground_2d` against the instruction to confirm NO required tabletop objects
  remain untouched at their Turn-1 positions!

## Output Format (STRICT)
Return ONLY ONE fenced Python code block defining `def run_policy(mcp, params):` using ONLY safe Python
builtins (NO `import`, NO `class`, NO `with`, NO `lambda`, NO function names starting with `_`, NO `print`).
`run_policy(mcp, params)` MUST return a JSON-serializable dict:
```python
{
    "done": False,
    "summary": "concise factual report of actions and observed outcomes",
    "working_memory": {},
    "next_focus": "what to check or execute on the next turn",
}
```
"""


def prompt_sha256() -> str:
    return hashlib.sha256(ROBO_DOJO_SIRA_SYSTEM_PROMPT.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SeparateAgentConfig:
    provider: str = "codex_cli"
    model: str = "gpt-6.2-astra"
    reasoning_effort: str = "medium"
    max_turns: int = 16
    llm_timeout_s: float = 180.0
    max_calls_per_turn: int = 24
    min_remaining_steps_to_act: int = 55
    auto_finalize: bool = True
    enforce_completeness_done_gate: bool = True
    persistent_session: bool = True
    session_reset_every: int = 12
    version_tag: str = AGENT_VERSION


def _read_camera_image(client: McpClient, camera: str) -> Image.Image | None:
    _, resp, _ = client.rpc("resources/read", {"uri": f"sira://cameras/{camera}"})
    contents = ((resp.get("result") or {}).get("contents") or []) if isinstance(resp, dict) else []
    if not contents:
        return None
    item = contents[0]
    blob = item.get("blob")
    if isinstance(blob, str) and blob:
        return Image.open(io.BytesIO(base64.b64decode(blob))).convert("RGB")
    return None


def _draw_pixel_grid(img: Image.Image, *, step_px: int = 80, label: str = "", label_scale: float = 1.0) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    for x in range(step_px, w, step_px):
        for y in range(0, h, 8):
            draw.line([(x, y), (x, min(h - 1, y + 3))], fill=(255, 230, 40), width=1)
        lbl_x = str(int(round(x * label_scale)))
        draw.rectangle([x - 14, 2, x + 16, 14], fill=(15, 15, 15))
        draw.text((x - 12, 3), lbl_x, fill=(255, 235, 60))
    for y in range(step_px, h, step_px):
        for x in range(0, w, 8):
            draw.line([(x, y), (min(w - 1, x + 3), y)], fill=(255, 230, 40), width=1)
        lbl_y = str(int(round(y * label_scale)))
        draw.rectangle([2, y - 6, 28, y + 6], fill=(15, 15, 15))
        draw.text((4, y - 5), lbl_y, fill=(255, 235, 60))
    if label:
        draw.rectangle([2, h - 18, min(w - 2, 10 + 7 * len(label)), h - 2], fill=(15, 15, 15))
        draw.text((6, h - 16), label, fill=(255, 255, 255))
    return out


def save_annotated_multiview(client: McpClient, out_path: Path) -> Path:
    """Read live RGB frames over MCP resources and save a 3-camera annotated montage PNG."""
    high = _read_camera_image(client, "cam_high")
    left_w = _read_camera_image(client, "cam_left_wrist")
    right_w = _read_camera_image(client, "cam_right_wrist")

    if high is None:
        high = Image.new("RGB", (640, 480), (30, 30, 30))
    if high.size != (640, 480):
        high = high.resize((640, 480), Image.BILINEAR)
    high_ann = _draw_pixel_grid(high, step_px=80, label="cam_high (640x480)", label_scale=1.0)

    def _wrist_tile(im: Image.Image | None, name: str) -> Image.Image:
        if im is None:
            im = Image.new("RGB", (320, 240), (25, 25, 25))
        else:
            im = im.resize((320, 240), Image.BILINEAR)
        return _draw_pixel_grid(im, step_px=80, label=f"{name} (native 640x480)", label_scale=2.0)

    lw_ann = _wrist_tile(left_w, "cam_left_wrist")
    rw_ann = _wrist_tile(right_w, "cam_right_wrist")

    canvas = Image.new("RGB", (640, 480 + 240), (12, 12, 12))
    canvas.paste(high_ann, (0, 0))
    canvas.paste(lw_ann, (0, 480))
    canvas.paste(rw_ann, (320, 480))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    return out_path


def _read_overlay_image(client: McpClient, out_path: Path) -> Path | None:
    _, resp, _ = client.rpc("resources/read", {"uri": "sira://overlays/latest"})
    contents = ((resp.get("result") or {}).get("contents") or []) if isinstance(resp, dict) else []
    if not contents:
        return None
    item = contents[0]
    blob = item.get("blob")
    if isinstance(blob, str) and blob:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(base64.b64decode(blob))
        return out_path
    return None


def _compact_receipt_preview(raw_preview: str, *, max_chars: int = 1100) -> str:
    """Preserve critical diagnostic fields (`lifted_finger_width_m`, `endpoint_residual_m`, `swept_clearance`, etc.)
    by stripping bulky `arms.*.joints_rad` / `base_xyz_m` before capping length."""
    txt = str(raw_preview or "")
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            cleaned = dict(obj)
            arms = cleaned.get("arms")
            if isinstance(arms, dict):
                compact_arms: dict[str, Any] = {}
                for a_name, a_val in arms.items():
                    if isinstance(a_val, dict):
                        compact_arms[a_name] = {
                            k: a_val[k]
                            for k in ("fingertip_xyz_m", "in_jaw_yaw_rad", "tilt_from_topdown_rad", "finger_width_m", "gripper_cmd")
                            if k in a_val
                        }
                cleaned["arms"] = compact_arms
            cleaned.pop("coordinate_frame", None)
            txt = json.dumps(cleaned)
    except Exception:
        pass
    if len(txt) > max_chars:
        return txt[:max_chars] + "...[truncated]"
    return txt


def _summarize_turn_trace(
    turn_idx: int,
    result: Any,
    error: str | None,
    trace: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    compact: list[dict[str, Any]] = []
    for item in list(trace)[-12:]:
        compact.append(
            {
                "step": item.get("step"),
                "action": item.get("action"),
                "arguments": item.get("arguments"),
                "state": item.get("state"),
                "result": _compact_receipt_preview(str(item.get("result_preview") or ""), max_chars=1100),
            }
        )
    return {
        "turn": turn_idx,
        "result": result,
        "error": error,
        "tool_calls": compact,
    }


def _clean_policy_robot_state(instruction: str, robot_state: Mapping[str, Any]) -> dict[str, Any]:
    """Strip any non-policy identifiers; expose ONLY policy-allowed proprioceptive fields."""
    return {
        "instruction": instruction,
        "step_id": robot_state.get("step_id"),
        "remaining_steps": robot_state.get("remaining_steps"),
        "max_episode_steps": robot_state.get("max_episode_steps"),
        "table_z_m": robot_state.get("table_z_m"),
        "episode_finished": robot_state.get("episode_finished"),
        "arms": robot_state.get("arms"),
    }


_ROBODOJO_WORKSPACE_BOUNDS_2D = WorkspaceBounds2D(
    x_min_m=-0.55,
    x_max_m=0.55,
    y_min_m=-0.35,
    y_max_m=0.25,
    excluded_pixel_bands_norm=((0.0, 0.975, 1.0, 1.0),),
)


def _is_reachable_tabletop_fg_2d(comp: Mapping[str, Any]) -> bool:
    """Delegate workspace foreground bounds filtering to official `sira.execution_guards.WorkspaceBounds2D`."""
    xy = comp.get("approx_table_xy_m")
    if not isinstance(xy, (list, tuple)) or len(xy) != 2:
        return False
    if not _ROBODOJO_WORKSPACE_BOUNDS_2D.contains_world(xy):
        return False
    bbox = comp.get("bbox_px")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        try:
            bx0, by0, bx1, by1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
            if _ROBODOJO_WORKSPACE_BOUNDS_2D.is_pixel_excluded((0.5 * (bx0 + bx1), by1), (640, 480)):
                return False
            if by0 <= 85.0 and by1 <= 125.0:
                return False
        except Exception:
            pass
    return True


def _compact_es4_summary(scene_summary: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not scene_summary or scene_summary.get("status") != "ok":
        return None
    fg_raw = list(scene_summary.get("monocular_foreground_2d") or [])
    fg_filtered = [c for c in fg_raw if isinstance(c, Mapping) and _is_reachable_tabletop_fg_2d(c)]
    return {
        "evidencescene_version": scene_summary.get("evidencescene_version"),
        "cursor": scene_summary.get("cursor"),
        "stereo_verified_entities_3d": list(scene_summary.get("stereo_verified_entities_3d") or [])[:10],
        "residual_entities_count": scene_summary.get("residual_entities_count", 0),
        "residual_entities_3d": list(scene_summary.get("residual_entities_3d") or [])[:8],
        "monocular_2d_table_contacts_count": scene_summary.get("monocular_2d_table_contacts_count", 0),
        "monocular_2d_table_contacts": list(scene_summary.get("monocular_2d_table_contacts") or [])[:10],
        "monocular_foreground_2d_count": len(fg_filtered),
        "monocular_foreground_2d": fg_filtered[:8],
        "scene_delta": scene_summary.get("scene_delta"),
        "held_entities_by_arm": scene_summary.get("held_entities_by_arm") or {},
        "recent_tracking_events": list(scene_summary.get("recent_tracking_events") or [])[:6],
    }


def _wrap_llm_fn(
    llm_fn: Callable[..., Mapping[str, Any]] | None,
) -> Callable[[str, tuple[Path, ...], dict[str, Any]], Mapping[str, Any]] | None:
    if llm_fn is None:
        return None
    sig = inspect.signature(llm_fn)
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    if has_varargs or len(positional) >= 3:
        return llm_fn  # type: ignore[return-value]

    def _compat(prompt: str, images: tuple[Path, ...], _kwargs: dict[str, Any]) -> Mapping[str, Any]:
        return llm_fn(prompt, images)

    return _compat


def run_separate_episode(
    *,
    client: McpClient,
    out_dir: Path,
    config: SeparateAgentConfig,
    llm_fn: Callable[..., Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run one frozen, task-agnostic Separate-track RoboDojo episode via `SiraAgentEngine.run_online_episode`."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    turns_dir = out_path / "turns"
    turns_dir.mkdir(parents=True, exist_ok=True)

    _, st0_resp, _ = client.rpc("tools/call", {"name": "get_robot_state", "arguments": {}})
    st0 = extract_mcp_payload(st0_resp)
    instruction = str(st0.get("instruction") or "").strip()
    episode_id = str(st0.get("episode_id") or f"ep-{uuid.uuid4().hex[:8]}")

    # Thin RoboDojo adapter state (zero control loop duplication; core lives in SiraAgentEngine.run_online_episode)
    adapter_state: dict[str, Any] = {
        "pinned_init_path": None,
        "pending_overlay_path": None,
        "compact_history": [],
        "contact_aborts": 0,
        "slip_aborts": 0,
        "infra_error": None,
        "initial_fg_2d": [],
        "placed_targets_xy": [],
        "manipulation_acted": False,
        "completeness_gate_prompted": False,
        "held_gate_prompted": False,
    }

    def _observe_turn(turn_idx: int, _bb: EpisodeBlackboard, t_dir: Path) -> TurnObservation:
        _, st_resp, _ = client.rpc("tools/call", {"name": "get_robot_state", "arguments": {}})
        robot_state = extract_mcp_payload(st_resp)
        if robot_state.get("infra_error"):
            adapter_state["infra_error"] = str(robot_state["infra_error"])
            return TurnObservation(
                robot_state=robot_state,
                step_count=int(robot_state.get("step_id") or 0),
                stop_episode=True,
                stop_reason="infra_error",
            )
        if bool(robot_state.get("episode_finished")):
            return TurnObservation(robot_state=robot_state, stop_episode=True, stop_reason="episode_finished")
        rem_steps = int(robot_state.get("remaining_steps") or 0)
        if rem_steps <= int(config.min_remaining_steps_to_act) and turn_idx > 1:
            return TurnObservation(
                robot_state=robot_state,
                step_count=int(robot_state.get("step_id") or 0),
                stop_episode=True,
                stop_reason="min_remaining_steps_reserve",
            )

        grid_path = t_dir / f"turn_{turn_idx:02d}_views.png"
        save_annotated_multiview(client, grid_path)
        if turn_idx == 1:
            adapter_state["pinned_init_path"] = grid_path

        pinned: Path | None = adapter_state["pinned_init_path"]
        overlay: Path | None = adapter_state["pending_overlay_path"]
        adapter_state["pending_overlay_path"] = None

        imgs_full: list[Path] = []
        caps_full: list[str] = []
        if turn_idx > 1 and pinned is not None and pinned.is_file():
            imgs_full.append(pinned)
            caps_full.append("Image 1: Pinned Turn-1 initial unoccluded 3-camera composite (for memory/reference)")
        imgs_full.append(grid_path)
        caps_full.append(
            f"Image {len(imgs_full)}: LIVE Turn-{turn_idx} 3-camera composite (cam_high 640x480 grid + both wrists)"
        )
        if overlay is not None and overlay.is_file():
            imgs_full.append(overlay)
            caps_full.append(
                f"Image {len(imgs_full)}: Requested calibrated ROI zoom / 2D motion preview overlay (green bar = true 3D jaw span)"
            )

        imgs_delta: list[Path] = [grid_path]
        caps_delta: list[str] = [
            f"Image 1: LIVE Turn-{turn_idx} 3-camera composite (cam_high 640x480 grid + both wrists)"
        ]
        if overlay is not None and overlay.is_file():
            imgs_delta.append(overlay)
            caps_delta.append(
                "Image 2: Requested calibrated ROI zoom / 2D motion preview overlay (green bar = true 3D jaw span)"
            )

        scene_summary: dict[str, Any] | None = None
        scene_cursor: Mapping[str, Any] | None = None
        scene_delta: Mapping[str, Any] | None = None
        try:
            _, ss_resp, _ = client.rpc("tools/call", {"name": "get_scene_summary", "arguments": {"include_delta": True}})
            ss_pl = extract_mcp_payload(ss_resp)
            if isinstance(ss_pl, Mapping) and ss_pl.get("status") == "ok":
                scene_summary = _compact_es4_summary(ss_pl)
                if turn_idx == 1 and not adapter_state["initial_fg_2d"]:
                    adapter_state["initial_fg_2d"] = list(ss_pl.get("monocular_foreground_2d") or [])
                if isinstance(ss_pl.get("cursor"), Mapping):
                    scene_cursor = dict(ss_pl["cursor"])
                if isinstance(ss_pl.get("scene_delta"), Mapping):
                    scene_delta = dict(ss_pl["scene_delta"])
        except Exception:
            scene_summary = None

        return TurnObservation(
            robot_state=_clean_policy_robot_state(instruction, robot_state),
            images_full=tuple(imgs_full),
            captions_full=tuple(caps_full),
            images_delta=tuple(imgs_delta),
            captions_delta=tuple(caps_delta),
            scene_cursor=scene_cursor,
            scene_delta=scene_delta,
            evidencescene_snapshot=scene_summary,
            step_count=int(robot_state.get("step_id") or 0),
        )

    def _build_prompt(ctx: TurnPromptContext) -> str:
        bb = ctx.blackboard_view
        payload: dict[str, Any] = {
            "instruction": ctx.instruction,
            "turn": f"{ctx.turn_idx}/{ctx.max_turns}",
            "attached_images": list(ctx.image_captions),
            "robot_state": dict(ctx.robot_state),
            "working_memory": dict(bb.get("working_vars") or {}),
        }
        if ctx.is_delta:
            if adapter_state["compact_history"]:
                payload["last_turn_receipt"] = adapter_state["compact_history"][-1]
        else:
            payload["recent_turn_history"] = list(adapter_state["compact_history"])[-5:]
            if bb.get("earlier_turns_digest"):
                payload["earlier_turns_digest"] = list(bb["earlier_turns_digest"])
        if ctx.evidencescene_snapshot is not None:
            payload["evidencescene_4_summary"] = dict(ctx.evidencescene_snapshot)
        if bb.get("failed_hotspots"):
            payload["failed_hotspots"] = list(bb["failed_hotspots"])
        if ctx.pending_reconcile_warning:
            payload["reconciliation_required"] = ctx.pending_reconcile_warning
        gov_note = (
            str(ctx.last_turn_receipt.get("governance_note") or "")
            if isinstance(ctx.last_turn_receipt, Mapping)
            else ""
        )
        if gov_note:
            payload["done_gate_warning"] = gov_note

        if ctx.is_delta:
            return (
                f"## Turn {ctx.turn_idx}/{ctx.max_turns} Live Observation Update (JSON)\n```json\n"
                + json.dumps(payload, indent=2)
                + "\n```\n\nInspect all attached images (`attached_images`) and emit `def run_policy(mcp, params):`."
            )
        return (
            ROBO_DOJO_SIRA_SYSTEM_PROMPT
            + "\n\n## Current Episode Observation (JSON)\n```json\n"
            + json.dumps(payload, indent=2)
            + "\n```\n\nInspect all attached images (`attached_images`) and emit `def run_policy(mcp, params):`."
        )

    def _on_after_turn(
        turn_idx: int,
        exec_result: Any,
        exec_error: str | None,
        trace: list[dict[str, Any]],
        proxy: GovernedMcpProxy | None,
        blackboard: EpisodeBlackboard,
    ) -> dict[str, Any]:
        if proxy is not None:
            adapter_state["contact_aborts"] += len(getattr(proxy, "contact_aborts", ()) or ())
        rendered_overlay = False
        infra_err_hit: str | None = None
        if exec_error and _is_fatal_infra_text(exec_error):
            infra_err_hit = str(exec_error)[:500]
        for tr in trace:
            act_name = str(tr.get("action") or "")
            args_d = tr.get("arguments") if isinstance(tr.get("arguments"), Mapping) else {}
            prev_s = str(tr.get("result_preview") or "")
            if (
                '"infra_error": true' in prev_s
                or "'infra_error': True" in prev_s
                or '"status": "infra_error"' in prev_s
                or _is_fatal_infra_text(prev_s)
            ):
                infra_err_hit = prev_s[:500]
            if act_name in ("grasp_object", "place_held_object") and (
                '"receipt": "committed"' in prev_s
                or '"released": true' in prev_s
                or '"grasp_verified": true' in prev_s
            ):
                adapter_state["manipulation_acted"] = True
            if act_name == "place_held_object" and isinstance(args_d.get("target_center_xy_m"), list):
                txy_p = args_d["target_center_xy_m"]
                if len(txy_p) == 2 and ('"released": true' in prev_s or "'released': True" in prev_s):
                    adapter_state["placed_targets_xy"].append((float(txy_p[0]), float(txy_p[1])))
            if '"held_lost_mid_carry": true' in prev_s or "'held_lost_mid_carry': True" in prev_s:
                adapter_state["slip_aborts"] += 1
            if act_name in ("observe_roi", "preview_motion", "estimate_heading_axis") and '"status": "ok"' in prev_s:
                if act_name == "observe_roi" or '"overlay_rendered": true' in prev_s:
                    rendered_overlay = True
            if act_name == "grasp_object" and "arm" in args_d and all(k in args_d for k in ("x", "y", "z")):
                if '"grasp_verified": false' in prev_s or '"status": "limit_refusal"' in prev_s:
                    fail_r = "grasp_unverified_or_refused"
                    detail_d: dict[str, Any] = {"grip_guard": args_d.get("grip_guard", "non_empty")}
                    try:
                        parsed_g = json.loads(prev_s)
                        if isinstance(parsed_g, dict):
                            if parsed_g.get("failure_reason"):
                                fail_r = str(parsed_g["failure_reason"])
                            if parsed_g.get("top_face_blocked_during_descent"):
                                detail_d["top_face_blocked_during_descent"] = True
                            if parsed_g.get("endpoint_residual_m"):
                                detail_d["endpoint_residual_m"] = parsed_g["endpoint_residual_m"]
                            if parsed_g.get("closed_finger_width_m") is not None:
                                detail_d["closed_finger_width_m"] = parsed_g["closed_finger_width_m"]
                            if parsed_g.get("lifted_finger_width_m") is not None:
                                detail_d["lifted_finger_width_m"] = parsed_g["lifted_finger_width_m"]
                    except Exception:
                        pass
                    blackboard.record_failed_hotspot(
                        effector_id=str(args_d["arm"]),
                        action=act_name,
                        xyz_m=[float(args_d["x"]), float(args_d["y"]), float(args_d["z"])],
                        reason=fail_r,
                        turn=turn_idx,
                        detail=detail_d,
                    )
                elif '"grasp_verified": true' in prev_s:
                    blackboard.clear_failed_hotspot(
                        effector_id=str(args_d["arm"]),
                        xy_m=[float(args_d["x"]), float(args_d["y"])],
                    )
            elif act_name == "place_held_object" and "arm" in args_d and isinstance(args_d.get("target_center_xy_m"), list):
                txy = args_d["target_center_xy_m"]
                if len(txy) == 2:
                    if '"released": false' in prev_s or '"held_lost_mid_carry": true' in prev_s or '"status": "limit_refusal"' in prev_s:
                        blackboard.record_failed_hotspot(
                            effector_id=str(args_d["arm"]),
                            action=act_name,
                            xyz_m=[float(txy[0]), float(txy[1]), float(args_d.get("release_z", 0.80))],
                            reason="place_failed_or_slipped",
                            turn=turn_idx,
                        )
                    elif '"released": true' in prev_s:
                        blackboard.clear_failed_hotspot(effector_id=str(args_d["arm"]), xy_m=txy)

        if rendered_overlay:
            ov_out = turns_dir / f"turn_{turn_idx:02d}_overlay.png"
            adapter_state["pending_overlay_path"] = _read_overlay_image(client, ov_out)

        adapter_state["compact_history"].append(_summarize_turn_trace(turn_idx, exec_result, exec_error, trace))

        _, st_post_resp, _ = client.rpc("tools/call", {"name": "get_robot_state", "arguments": {}})
        st_post = extract_mcp_payload(st_post_resp)
        step_after = int(st_post.get("step_id") or 0)
        if st_post.get("infra_error"):
            infra_err_hit = str(st_post["infra_error"])[:500]
        if infra_err_hit:
            adapter_state["infra_error"] = infra_err_hit
            return {
                "step_after": step_after,
                "episode_ended": True,
                "stop_reason": "infra_error",
            }
        return {
            "step_after": step_after,
            "episode_ended": bool(st_post.get("episode_finished")),
            "stop_reason": "episode_finished" if bool(st_post.get("episode_finished")) else "",
        }

    def _workspace_completeness_done_gate(
        exec_result: Any,
        turn_idx: int,
        max_turns: int,
        blackboard: EpisodeBlackboard,
        _proxy: GovernedMcpProxy | None,
    ) -> tuple[bool, str | None]:
        """Task-neutral completeness gate on live `cam_high` before allowing `done=True`."""
        if not config.enforce_completeness_done_gate or turn_idx >= max_turns or adapter_state["infra_error"]:
            return True, None
        if not adapter_state["manipulation_acted"]:
            return True, None
        try:
            _, st_g_resp, _ = client.rpc("tools/call", {"name": "get_robot_state", "arguments": {}})
            st_g = extract_mcp_payload(st_g_resp)
        except Exception:
            return True, None
        if bool(st_g.get("episode_finished")) or st_g.get("infra_error"):
            return True, None
        rem_steps = int(st_g.get("remaining_steps") or 0)
        if rem_steps < int(config.min_remaining_steps_to_act) + 45:
            return True, None

        # 1. Never finish while an arm is still holding an object (one-time guard)
        if not adapter_state["held_gate_prompted"]:
            arms_g = st_g.get("arms") if isinstance(st_g.get("arms"), Mapping) else {}
            for a_name in ("left", "right"):
                a_info = arms_g.get(a_name) if isinstance(arms_g.get(a_name), Mapping) else {}
                fw = float(a_info.get("finger_width_m") or 0.0)
                g_cmd = float(a_info.get("gripper_cmd") if a_info.get("gripper_cmd") is not None else 1.0)
                if g_cmd < 0.5 and 0.0018 < fw < 0.080:
                    adapter_state["held_gate_prompted"] = True
                    return (
                        False,
                        f"workspace_completeness_check: {a_name} arm is still holding an object "
                        f"(finger_width_m={fw:.4f}m). Place/release it and retract clear before returning done=True.",
                    )

        # 2. One-time check for Turn-1 tabletop foreground objects still untouched at their initial spots
        if adapter_state["completeness_gate_prompted"]:
            return True, None
        wm_vars = blackboard.export_vars_copy()
        if bool(wm_vars.get("workspace_completeness_checked")) or (
            isinstance(exec_result, Mapping) and bool(exec_result.get("completeness_verified"))
        ):
            return True, None
        init_fg = [
            c for c in (adapter_state.get("initial_fg_2d") or []) if isinstance(c, Mapping) and _is_reachable_tabletop_fg_2d(c)
        ]
        if not init_fg:
            return True, None
        try:
            _, ss_g_resp, _ = client.rpc(
                "tools/call",
                {"name": "get_scene_summary", "arguments": {"include_delta": False, "force_refresh": True}},
            )
            ss_g = extract_mcp_payload(ss_g_resp)
            live_fg_raw = list(ss_g.get("monocular_foreground_2d") or []) if ss_g.get("status") == "ok" else []
            live_fg = [c for c in live_fg_raw if isinstance(c, Mapping) and _is_reachable_tabletop_fg_2d(c)]
        except Exception:
            return True, None
        if not live_fg:
            return True, None

        placed_xys: list[tuple[float, float]] = list(adapter_state.get("placed_targets_xy") or [])
        unmoved: list[dict[str, Any]] = []
        for c0 in init_fg:
            area0 = int(c0.get("area_px") or 0)
            xy0 = c0.get("approx_table_xy_m")
            if not (120 <= area0 <= 22000) or not isinstance(xy0, (list, tuple)) or len(xy0) != 2:
                continue
            x0, y0 = float(xy0[0]), float(xy0[1])
            # Exclude destinations/bases where items were already placed onto/into
            if any(((x0 - px) ** 2 + (y0 - py) ** 2) ** 0.5 <= 0.11 for px, py in placed_xys):
                continue
            # Check if a live foreground component still sits at this Turn-1 tabletop spot
            matched_live = None
            for cl in live_fg:
                xyl = cl.get("approx_table_xy_m")
                if not isinstance(xyl, (list, tuple)) or len(xyl) != 2:
                    continue
                if ((float(xyl[0]) - x0) ** 2 + (float(xyl[1]) - y0) ** 2) ** 0.5 <= 0.035:
                    matched_live = cl
                    break
            if matched_live is not None:
                unmoved.append(
                    {
                        "approx_table_xy_m": [round(x0, 3), round(y0, 3)],
                        "bbox_px": matched_live.get("bbox_px"),
                    }
                )
        if unmoved:
            adapter_state["completeness_gate_prompted"] = True
            items_s = "; ".join(
                f"xy={u['approx_table_xy_m']} bbox_px={u['bbox_px']}" for u in unmoved[:4]
            )
            return (
                False,
                f"workspace_completeness_check: {len(unmoved)} tabletop foreground object(s) remain unmoved "
                f"at their Turn-1 positions ({items_s}) with {rem_steps} steps remaining. Inspect live cam_high "
                "against the instruction: if any remaining object is still required by the task, act on it first; "
                "if they are intentionally excluded, confirm and return done=True.",
            )
        return True, None

    def _on_finalize(
        mcp_client: McpClient,
        _tool_specs: list[dict[str, Any]],
        _journal_path: Path,
        _blackboard: EpisodeBlackboard,
    ) -> dict[str, Any] | None:
        if adapter_state["infra_error"]:
            return {"status": "infra_error", "detail": str(adapter_state["infra_error"])}
        if not config.auto_finalize:
            return None
        _, st_end_resp, _ = mcp_client.rpc("tools/call", {"name": "get_robot_state", "arguments": {}})
        st_end = extract_mcp_payload(st_end_resp)
        if bool(st_end.get("episode_finished")):
            return None
        if int(st_end.get("remaining_steps") or 0) > 12:
            _, home_resp, _ = mcp_client.rpc(
                "tools/call",
                {"name": "go_home", "arguments": {"transit_z": 0.96, "command_id": f"sira-auto-home-{episode_id}"}},
            )
            home_pl = extract_mcp_payload(home_resp)
            if home_pl.get("status") == "limit_refusal" and "unreconciled" in str(home_pl.get("violated_limit", "")):
                mcp_client.rpc("tools/call", {"name": "query_command_status", "arguments": {"command_id": ""}})
                mcp_client.rpc(
                    "tools/call",
                    {"name": "go_home", "arguments": {"transit_z": 0.96, "command_id": f"sira-auto-home2-{episode_id}"}},
                )
        _, fin_resp, _ = mcp_client.rpc(
            "tools/call",
            {
                "name": "finish_episode",
                "arguments": {"command_id": f"sira-auto-finish-{episode_id}", "park_at_home": True},
            },
        )
        return extract_mcp_payload(fin_resp)

    online_cfg = OnlineEpisodeConfig(
        provider=config.provider,
        model=config.model,
        reasoning_effort=config.reasoning_effort,
        max_turns=int(config.max_turns),
        llm_timeout_s=float(config.llm_timeout_s),
        max_calls_per_turn=int(config.max_calls_per_turn),
        entry_fn="run_policy",
        persistent_session=bool(config.persistent_session),
        session_reset_every=int(config.session_reset_every),
        exclude_tools=("reset_task", "verify_task"),
        enforce_subgoal_done_gate=True,
        max_llm_retries=2,
        retry_backoff_s=1.5,
        recent_digest_excluded=5,
        version_tag=config.version_tag,
        verbose=True,
    )

    t_ep0 = time.monotonic()
    core_summary = SiraAgentEngine.run_online_episode(
        instruction=instruction,
        out_dir=out_path,
        observe_turn=_observe_turn,
        client=client,
        config=online_cfg,
        system_prompt=ROBO_DOJO_SIRA_SYSTEM_PROMPT,
        prompt_builder=_build_prompt,
        delta_prompt_builder=_build_prompt,
        on_after_turn=_on_after_turn,
        done_gate=_workspace_completeness_done_gate,
        on_finalize=_on_finalize,
        extra_params_fn=lambda t_idx, _bb: {"command_prefix": f"sira-{episode_id}-t{t_idx:02d}"},
        llm_fn=_wrap_llm_fn(llm_fn),
    )

    try:
        _, st_final_resp, _ = client.rpc("tools/call", {"name": "get_robot_state", "arguments": {}})
        st_final = extract_mcp_payload(st_final_resp)
    except Exception:
        st_final = {"step_id": 0, "remaining_steps": 0, "episode_finished": False, "evidence_source": "simulator"}

    turns_out: list[dict[str, Any]] = []
    for raw_t in core_summary.get("turns") or []:
        t_rec = dict(raw_t)
        sb = int(t_rec.get("steps_before") or 0)
        sa = int(t_rec.get("steps_after") or sb)
        sd = int(t_rec.get("steps_delta", max(0, sa - sb)))
        tc = int(t_rec.get("trace_count", len(t_rec.get("trace") or [])))
        t_rec.setdefault("step_before", sb)
        t_rec.setdefault("step_after", sa)
        t_rec.setdefault("steps_executed", sd)
        t_rec.setdefault("tool_call_count", tc)
        turns_out.append(t_rec)

    summary = {
        "engine": core_summary.get("engine", "SiraAgentEngine.run_online_episode"),
        "agent_version": config.version_tag,
        "track": "RoboDojo-Agent (Separate, task-agnostic)",
        "prompt_sha256": prompt_sha256(),
        "provider": config.provider,
        "model": config.model,
        "reasoning_effort": config.reasoning_effort,
        "server_info": core_summary.get("server_info") or {},
        "episode_id": episode_id,
        "instruction": instruction,
        "persistent_session_enabled": bool(core_summary.get("persistent_session_enabled", False)),
        "session_resumed_turns": int(core_summary.get("session_resumed_turns", 0)),
        "turns_executed": int(core_summary.get("turns_executed", 0)),
        "total_tool_calls": int(core_summary.get("total_tool_calls", 0)),
        "contact_aborts": int(adapter_state["contact_aborts"]),
        "slip_aborts": int(adapter_state["slip_aborts"]),
        "actor_done": bool(core_summary.get("actor_done", False)),
        "stop_reason": str(core_summary.get("stop_reason") or ""),
        "infra_error": adapter_state["infra_error"],
        "final_step_id": int(st_final.get("step_id") or 0),
        "final_remaining_steps": int(st_final.get("remaining_steps") or 0),
        "episode_finished": bool(st_final.get("episode_finished")),
        "finalize_receipt": core_summary.get("finalize_receipt"),
        "wall_seconds": round(time.monotonic() - t_ep0, 3),
        "evidence_source": str(st_final.get("evidence_source") or "simulator"),
        "blackboard_final": core_summary.get("blackboard_final"),
        "turns": turns_out,
    }
    (out_path / "episode_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mcp-url", required=True, help="HTTP MCP endpoint (e.g. http://127.0.0.1:18890/mcp)")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for turn artifacts and episode_summary.json")
    parser.add_argument("--provider", default="codex_cli")
    parser.add_argument("--model", default="gpt-6.2-astra")
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--max-turns", type=int, default=16)
    parser.add_argument("--llm-timeout-s", type=float, default=180.0)
    args = parser.parse_args(argv)

    client = McpClient(transport="http", url=args.mcp_url, timeout_s=600.0)
    cfg = SeparateAgentConfig(
        provider=args.provider,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        max_turns=args.max_turns,
        llm_timeout_s=args.llm_timeout_s,
    )
    summary = run_separate_episode(client=client, out_dir=args.output_dir, config=cfg)
    print(
        json.dumps(
            {
                "engine": summary["engine"],
                "episode_id": summary["episode_id"],
                "turns_executed": summary["turns_executed"],
                "total_tool_calls": summary["total_tool_calls"],
                "final_step_id": summary["final_step_id"],
                "episode_finished": summary["episode_finished"],
                "wall_seconds": summary["wall_seconds"],
                "prompt_sha256": summary["prompt_sha256"][:16],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
