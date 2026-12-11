# RoboColiseum SIRA Agent `v3.10` (`evidencescene` v4.5 `70fb78af`) — 5-Case Verification & Forensic Receipt (2026-12-07)

> **Evidence boundary**: Local Genie Sim simulator evaluation (`evidence_source: "simulator"`, `official_submission: false`, `hardware_approval: false`). Raw run directory: `~/.cache/sira-runs/robocoliseum/frozen-v3_10-es45-5case-verify` (compared vs `v3.9` at `~/.cache/sira-runs/robocoliseum/frozen-v3_9-es421-5case-verify`). Perception runtime: `evidencescene` v4.5 (`70fb78af`, modular 5-layer DAG built on `b35f46be`) with **`0 / 129` ES ingest errors**.

## 1. Scorecard & Measured `v3.9 -> v3.10` Deltas

| Board / Task (Inst) | `v3.9 -> v3.10` PBW | Stages (`v3.10`) | Disp (Turns / Rows) | ES p50 ms (`v3.9 -> v3.10`) | Arm / Base / Posture / Depth Blks | ES Tools (`aff/rec/rel/rev/prec`) | Turn Errors |
|---|---:|---|---:|---:|---|---|---|
| `finemanip` / `insert_coin` (1) | `1.0000` -> `0.3200` | `PickUp=1.0`, `Inside=0.0` | `30` (`31/56`, `685r`) | `210.1 -> 217.8` | `0 / 0 / 0 / 1` | `5 / 1 / 0 / 0 / 33` | T13 `KeyError:'queries'`, T19 `evicted rev 8` |
| `dexmanip` / `stack_bowls` (1) | `0.1600` -> `0.1600` | `PickUp=1.0*`, `Stack=0.0` | `9` (`9/56`, `196r`) | `80.4 -> 82.5` (`37` caps) | `0 / 0 / 0 / 0` | `4 / 1 / 0 / 0 / 8` | T05 AST `SyntaxError` |
| `wbc` / `transport_cartons` (0) | `0.0000` -> `0.0000` | `0/7` (both cartons held) | `33` (`26/56`, `940r`) | **`523.8 -> 225.0 (-57%)`** | `0 / 2 / 1 / 0` | `13 / 3 / 0 / 0 / 0` | T19 `KeyError:'queries'` |
| `wbc` / `open_the_door` (0) | `0.1600` -> **`0.3200`** | **`3/4`** (`Ch->PP->Ch=1.0`, `PP4=0.0`) | `33` (`30/56`, `918r`) | **`243.0 -> 201.8 (-17%)`** | `0 / 6 / 0 / 0` | `0 / 0 / 0 / 17 / 12` | `0` |
| `crsemb` / `hang_cups` (3) | `0.1600` -> `0.0000` | `PickUp=0.0`, `Hang=0.0` | `24` (`27/56`, `481r`) | **`315.2 -> 187.6 (-41%)`** | `0 / 0 / 0 / 1` | `10 / 0 / 0 / 0 / 26` | `0` |

- **Aggregate**: **4-board equal-weighted PBW = `0.1600`** (down from `0.3500` in `v3.9`; raw 5-case mean `0.1600`; E2E `0/5`; `0` invalid; `0` unknown dispatch outcomes; **`0 / 129` ES ingest errors**; total wall `5905.1 s`).
- `*` **Scoring transparency on `stack_bowls`**: Genie Sim credited `PickUpOnGripper=1.0` to `left_gripper` (`benchmark_bowl_723d62c1`) even though the policy only actuated `right_gripper`; the episode ended early at `d08` (`196` rows) via Genie Sim's `Onfloor` failure checker after the right hand pushed the green bowl (`benchmark_bowl_42b32f32`) off the table (`z=0.0697 m`, `z_diff=-0.70 m`).

## 2. Verified `v3.10` + ES v4.5 Wins

1. **ES v4.5 `es-aau` (multi-finger capsules & wide-room perf)**:
   - **`0` arm `swept_clearance_blocked` dispatches across ALL 5 cases** (down from `5` in `v3.9`), including `stack_bowls` running `37` articulated Wuji URDF finger capsules at `82.5 ms` p50.
   - **`transport_cartons` ingest p50 slashed `-57%`** (`523.8 -> 225.0 ms`; `volumetric_graph_ms` slashed **`-83%`**: `223.8 -> 38.7 ms`); `hang_cups` p50 `-41%`; `open_the_door` p50 `-17%`.
2. **ES v4.5 `es-pnh` (`preserve_fixtures=True` + `reanchor_revolute_fixture`)**:
   - `open_the_door` doubled its PBW (`0.1600 -> 0.3200`, `3/4` stages `0.75` avg): `door_at_latch` survived VO epochs (`closed 0.011 rad -> open -0.476 rad` through T16) and preserved transformed `hinge_xyz_m` through T30 (epoch 14).
3. **SIRA Core `sira-ax6` upper-body posture guard**:
   - In `transport_cartons` T20 (`cart20_lower_shoulders`), `posture_swept_clearance_blocked` caught `robot_capsule_13_vs_obj_1 = 0.0059 m < 0.015 m` **before crouching**, preventing the exact `v3.9` T14 cart-tipping failure.
4. **SIRA Core `sira-p7q` (`SiraEvidenceSceneBridge.verify_tool_tip_clearance`)**:
   - Zero false depth-guard blocks; both blocks were accurate true positives (`hang_cups` T04 after the cup shifted `15 cm` away `ray_gap=0.117 m`; `insert_coin` T25 hovering `5.3 cm` above the coin on the lid `ray_gap=0.053 m`).

## 3. Trace-Level Forensic Failure Classification by Owner

### A. `EvidenceScene` Root Causes (`2` newly filed `es-*` beads + `2` corroborated open `es-*` beads)

1. **`es-e1p` (NEW, P1 bug) — Exact `intent_norm` matching in `grasp_pipeline.py:413,513,598,672,777` silently bypassed ALL specialized 6-DoF grasp synthesizers across 3/4 boards**:
   - `grasp_pipeline.py:413` only runs `intent_norm = str(intent).strip().lower()` and gates `_synthesize_rim_pinch_proposals` (`es-s9w`, L598) on `intent_norm in ("grasp", "grasp_rim", "transport")`, `handle_radial` (L513) on `("grasp", "grasp_handle", "pour", "transport", "transport_liquid", "use")`, and `thin_edge_pinch` (L672) on `("grasp", "transport", "use")`.
   - **`stack_bowls` T01–T03 & T06**: `"grasp the green bowl by its rim for nesting"`, `"pick"`, and even literal `"rim_pinch"` (with `prior_label_or_spec_id="bowl"`) **all bypassed `es-s9w` rim-pinch synthesis**, returning `insufficient_grasp_geometry`/`unknown` -> forced manual rim attempts that pushed the green bowl off the table (`Onfloor`, `d08`).
   - **`insert_coin` T21**: `"pinch the flat coin across its exposed edges"` bypassed `thin_edge_pinch` -> `insufficient_grasp_geometry` during recovery.
   - **`hang_cups` T01/T02/T05/T26**: `"pinch the exposed pink cup handle"`, `"pinch handle"`, `"grasp exposed handle"`, `"pinch the upper handle bridge"` **all bypassed `handle_radial`** -> returned body-only or `blocked` on the tipped cup -> 5 empty pinches and `PickUpOnGripper=0.0`.
2. **`es-wk8` (NEW, P1 bug) — Byte-budget RGB-D eviction crashed `verify_relocation(..., before_cursor=rev 8)` in `insert_coin` T19**:
   - Under ES's default `max_retained_rgbd_bytes = 96 MiB` (`runtime.py:58`, `rgbd_pool.py:298`), 3-camera RGB-D frames evict older revisions after ~12–16 ingests even when `max_retained_rgbd_revisions = 36`.
   - At T19 (`rev 28`), `relocation_stability.py:166-173` raised an unhandled `RevisionConflict("Requested before_cursor revision 8 is unavailable or evicted")` immediately after `coin19_release`, crashing the turn (whereas L175-181 already falls back gracefully when `receptacle.baseline_cursor` is evicted).
3. **`es-7vr` (CORROBORATED OPEN, P1 bug) — `preview_motion` `check_swept_clearance` self/near-contact false blocks on `insert_coin` & `hang_cups`**:
   - In `insert_coin` T07/T10/T21/T28/T30, `check_swept_clearance` returned `decision="blocked"` (`measured_collision_detected=True`, `safe_travel_fraction=0.7059` at T07, blocked across all 3 over-slot wrist postures at T10) with held coin `obj_4`, preventing low descent over the slot and forcing release from **`7.3 cm` above the slot** (`T19`, `pinch_z=0.989 m` vs `slot_z=0.916 m`) so the coin bounced onto the lid. Similarly blocked `hang_cups` T03 (`safe_travel_fraction=0.0667` on `obj_5`) & T20.
4. **`es-ojb` (CORROBORATED OPEN, P1 bug) — Viewpoint-sensitive `query_revolute_fixture` returned `unknown` across `open_the_door` T22–T30**:
   - After crossing/turning at the doorway (`epochs 6..14`), `door_at_latch` kept valid transformed `hinge_xyz_m` (`es-pnh`), yet returned `decision="unknown"`, `opening_angle_rad=null`, `panel_point_xyz_m=null` on 10 consecutive calls.

### B. `SIRA Core` Root Causes (`3` newly filed `sira-*` beads)

1. **`sira-cac` (NEW, P1 bug) — `check_posture_and_base_swept_clearance` (`src/sira/execution_guards.py:647-666`) caused 8 false/coarse chassis blocks across BOTH `wbc` cases**:
   - 2D `chassis_footprint_xy_m` ignores obstacle Z-bounds (`oxyz[2]`) and approximates extended door jambs/walls/overhangs as isotropic centroid spheres (`obstacles_xyz_r`), producing repeated phantom negative clearances (`-0.0415 m` to `-0.1750 m`) in **`open_the_door` (6 blocks at T18/T22/T23/T25/T26x2)** while entering an already-open doorway and **`transport_cartons` (2 blocks at T16/T22)** while flanking the open cart side.
   - Single-waypoint base drives also lack intermediate interpolation (`n_steps=1 -> safe_travel_fraction=0.0`) and retreating-move allowance.
2. **`sira-3bo` (NEW, P1 bug) — `SiraEvidenceSceneBridge` (`src/sira/evidencescene_bridge.py:173,2164-2245`) neither pins baseline cursors nor catches `RevisionConflict` fail-closed**:
   - Allowed `insert_coin` T19 `verify_relocation(..., before_turn=5)` to propagate an unhandled MCP `RuntimeError` when rev 8 was byte-evicted.
3. **`sira-xi1` (NEW, P2 feature) — Dispatch- & step-budget-aware VO chunking (`mobile_relocalization.py`) & trajectory pacing (`trajectory_blending.py`)**:
   - Unconditional VO chunking (`0.55 m / 45°`) spent extra dispatches (`pair15_turn_c0/c1/c2`, `cart24_c0/c1`, `doorway_travel_24_0_c0/c1`, `turn_toward_room_door_29_c0/c1`) so both `transport_cartons` (holding both cartons at cart face) and `open_the_door` (Stage 4 interior close) ran out of `max_dispatches=32` **1–2 dispatches before completion**.
   - `hang_cups` emitted `481` simulation rows across `24` dispatches (`SpeedDynamicsPolicy retimed=0`), exceeding Genie Sim's `PickUpOnGripper` `stage_step_out=450`.

### C. `Thin Host` (`benchmarks/robocoliseum/`) Observations (Parked — zero edits until post-P0/P1/P2 resume)

- `mcp_host.py:3133` (`_scene_obstacles_for_whole_body_guard`) projected entity OBBs up to `z<=1.15 m` into centroid spheres (`rad <= 0.175 m`), amplifying `sira-cac` doorway false blocks; once `sira-cac` lands, pass true OBBs + `chassis_height_z_range_m` or EvidenceScene `ClearanceField`.
- `mcp_host.py` `query_pixels` >12-item rejection omitted `"queries": []`, triggering `KeyError: 'queries'` in `insert_coin` T13 & `transport_cartons` T19.
- `run_v34_panel.py` hardcoded `max_dispatches=32` even for multi-stage WBC tasks whose native Genie Sim dispatch baseline is `80–96`.
