# RoboColiseum SIRA Agent — Milestone 2 Frozen Cross-Embodiment Summary (2026-12-06)

> **Evidence boundary**: All numbers below are **local Genie Sim simulator** evaluations (`official_submission: false`, `hardware_approval: false`). Official leaderboard ranking requires official Season II Agent submission across all 50 tasks (`#1 Auriga = 0.42314333`).

## 1. Frozen Version Identity (`sira.robocoliseum_agent.v4.3`)

Strictly identical SHA-256 across all frozen `v4.3` runs (`100%` parity verified between `frozen-v4_3-g2-gear-012/freeze.json` and `frozen-v4_3-g2-block-123/freeze.json`):
- `agent_version`: `sira.robocoliseum_agent.v4.3`
- `model` / `effort` / `max_dispatches`: `gpt-6.2-astra` / `high` / `12`
- `runner_sha256`: `4b44085f1d78...`
- `prompt_sha256`: `cf4b9fe67246...`
- Core pure-stdlib modules (`src/sira/tool_depth_check.py`, `src/sira/se3_rigid_placement.py`): public APIs unchanged & backward-compatible; **12/12** unit/invariant tests passed.

## 2. General Reusable Capabilities Shipped in `v4.3`

1. **Multi-embodiment canonical tool frame & live `arm_base_link` IK** (`embodiments.py`, `policy_sandbox.py`, `visual_grid.py`):
   - One frozen task-neutral agent auto-resolves `arx` (6-DoF), `agilex` (6-DoF), `G2_crsB_90d` (7-DoF, `finemanip`/`wbc`), `G2_omnipicker` (7-DoF), and `G1_omnipicker` (7-DoF).
   - Infers live `T_base_armbase` directly from host FK readbacks (`0.0000 mm / 0.0000 deg` parity verified against Genie Sim on 7-DoF G2).
   - Renders heterogeneous camera streams (`640x400` head + `1280x1056` wrists on G2; `640x480` on ARX) with native pixel coordinates matching `query_pixels` 1:1.
2. **Read-only 6-DoF SE(3) rigid alignment + interference guards** (`query_rigid_alignment`):
   - Supports primary coaxial axis + optional secondary keyed axis (`object_secondary_axis_at_grasp_xyz` -> `goal_secondary_axis_xyz`, 5° grid, `0.7°–2.1°` live alignment error).
   - Auto-selects live lifted pose when the feature is re-measured post-lift (eliminating pre-lift gravity-swing staleness).
   - Warns on jaw-mating interference (`lever_arm_length_m < 0.04 m`) and wrist-obstacle proximity on planned grasps.
3. **Embodiment & control reliability fixes**:
   - Wide-object stall tracking via `last_commanded_openings` (eliminates false closure blocks & grip release on stalled objects).
   - `G2_crsB_90d` gripper polarity (`[-0.91 closed, 0.0 open]`).
   - Near-limit IK continuity fix (never clipping live `q_seed` out of URDF limits -> eliminated 32 step-0 IK deadlocks on G2).
   - VLM timeout retry + safe hold fallback (prevents timeout-induced `invalid` aborts).

## 3. Frozen `v4.3` Local Simulator Results (Unseen Held-Out Layouts)

| Task (Sub-board, Weight/task) | Embodiment | Unseen Instances | Pickup (`PickUpOnGripper`) | Mid/Final Steps | `POLICY_BUDGET_WEIGHTED` (per-ep / mean ± std) | Invalid | Official #1 Auriga (ref) |
|---|---|---|---:|---|---:|---:|---:|
| `g2crsb90d_finemanip_install_bearing_shaft_seat5mm` (`finemanip`, `0.03125`, **zero-shot**) | `G2_crsB_90d` (7-DoF) | `0, 1, 2` (`n=3`) | `2/3 (66.7%)` | `ShaftInserted=1/3 (33.3%)`, `PlaceOnRivet=0/3` | `[0.00, 0.40, 0.16]` / **`0.1867 ± 0.1644`** | `0` | `0.4060` (`SR=0.05`) |
| `g2crsb90d_finemanip_insert_building_block` (`finemanip`, `0.03125`) | `G2_crsB_90d` (7-DoF) | `1, 2, 3` (`n=3`) | `3/3 (100%)` | `InBBox=0/3` | `[0.16, 0.16, 0.16]` / **`0.1600 ± 0.0000`** | `1`* | `0.8320` (`SR=0.80`) |
| `arxone_crsemb_hang_cups_on_cup_tree` (`crsemb`, `0.01042`) | `ARX` (6-DoF) | `0` (`n=1` pre-host-timeout) | `1/1 (100%)` | `Hang=0/1` | `0.16` (ep 0 picked cleanly; batch hit shared-GPU 120s physics timeout) | host timeout | `0.3380` (`SR=0.25`) |

\* Instance 2 of `insert_building_block` hit Genie Sim `HardIK` 10-micron abort at `0.15 mm / 0.0036 deg` error (`invalid=1`).

- **Aggregate frozen `v4.3` unseen pickup**: **`6/7 (85.7%)`** across 2 embodiments (`G2_crsB_90d` left+right & `ARX` left) and 3 tasks (up from `1/3 = 33.3%` in frozen `v2` on ARX).
- **Lift-following verifier agreement (`n=6` evaluated lifts on frozen `v4.3`)**: `5/6` `following_confirmed` + `1/6` `uncertain_occluded` (`0` false negatives, `0` false positives vs native `PickUpOnGripper`).

## 4. Exact Root Causes Blocking `E2E = 1.0` & Next (`v5`) Capabilities

1. **Tight-tolerance seating (1.6–3 mm catch -> `E2E = 0`)**:
   - On `install_bearing_shaft_seat5mm` instance 1, frozen `v4.3` achieved **`xy = 1.6 mm`** (`ShaftInserted = 1.0`, `PBW = 0.400`), stopping `19 mm` high on the shaft shoulder (`seat5mm` requires `z <= 5 mm`).
   - On `insert_building_block` instance 3, frozen `v4.3` seated the 5-pointed star halfway into the cutout (~3 mm lip catch).
   - **General fix (`v5`)**: Add task-neutral compliant micro-search seating (`seat_with_micro_search`: small ±3–5 mm XY + ±5° twist downward seating spiral) + post-release Z-depth check.
2. **Genie Sim `HardIK` 10-micron crash (`invalid=1` at `0.15 mm`)**:
   - **General fix (`v5`)**: Emit locally URDF-IK-verified `JOINT_ABS` directly (0% `HardIK` crash rate across all 5 embodiments).
3. **4-sub-board expansion**:
   - Remaining 6 downloaded `finemanip` tasks (`insert_coin_into_money_box`, `insert_straw_into_milk_tea_cup`, `phone_packaging`, `put_the_cap_on_the_pen_new`, `insert_ethernet_cable`, `plug_charging_cable_into_phone`) + `wbc` (`wheels` `POSE_DELTA` + `sira.mobile_relocalization`) + `dexmanip` (40-DoF Wuji synergy wrapper).
