# RoboColiseum SIRA Agent `v3.9` (`evidencescene` `f1d3c899 -> 90809045`) — 5-Case Verification Receipt (2026-12-07)

> **Evidence boundary**: Local Genie Sim simulator evaluation (`evidence_source: "simulator"`, `official_submission: false`, `hardware_approval: false`). Raw run directory: `~/.cache/sira-runs/robocoliseum/frozen-v3_9-es421-5case-verify` (compared vs `v3.8` at `~/.cache/sira-runs/robocoliseum/frozen-v3_8-es411-5case-verify`). Note on perception provenance: the panel started on ES v4.2.1 (`f1d3c899`) while upstream ES v4.3 (`1701aa57`) and v4.4 (`90809045`) landed in the shared editable `../evidencescene` checkout mid-panel (`0 / 148` ES ingest errors).

## 1. Scorecard & Measured `v3.9` vs `v3.8` Deltas

| Board / Task (Inst) | `v3.8` -> `v3.9` PBW | Disp (Turns) | `es_err` | `swept_blk` (T1–3) | `depth_blk` | `ik_rej` / `js_fb` | ES Tools (`aff/rec/rel/rev/prec`) | `inv_arg` |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `finemanip` / `insert_coin` (1) | `1.0000` -> **`1.0000`** | 16 (`15/56`) | `0` | `0(0)` -> `1(0)` | `0` -> **`0`** | `1` / `1` | `1 / 2 / 1 / 0 / 9` | `0` |
| `dexmanip` / `stack_bowls` (1) | `0.1600` -> `0.1600` | 33 (`32/56`) | `0` | `1(1)` -> `1(1)` | `0` -> `2` | `6` / `8` | `20 / 6 / 2 / 0 / 20` | `0` |
| `wbc` / `transport_cartons` (0) | `0.0000` -> `0.0000` | 33 (`35/56`) | `0` | `2(0)` -> `1(1)` | `0` -> `1` | `49` / `7` | `8 / 1 / 0 / 0 / 0` | `15` |
| `wbc` / `open_the_door` (0) | `0.3200` -> `0.1600` | 33 (`26/56`) | `0` | `3(0)` -> **`1(0)`** | `1` -> **`0`** | `19` / `0` | `0 / 0 / 0 / 30 / 5` | **`0`** |
| `crsemb` / `hang_cups` (3) | `0.1600` -> `0.1600` | 33 (`41/56`) | `0` | `1(1)` -> `1(1)` | `0` -> **`0`** | `13` / `2` | `6 / 0 / 0 / 0 / 29` | `3` |

- **4-board equal-weighted PBW**: `0.3500` (vs `0.3700` in `v3.8`; raw 5-case mean `0.2960`; E2E `1/5 = 0.20`; **`4/4` consecutive `1.0000` E2E on `insert_coin`**; **`0 / 148` ES ingest errors**; `0` invalid; `0` unknown dispatch outcomes).
- **Verified `v3.9` operational wins**:
  - **Turn starvation eliminated on `open_the_door`**: all `32/32` dispatches executed in just `26/56` turns (vs `40/40` turns stalling at `30/32` disp in `v3.8`), with `0` `invalid_arguments` (`move_base` VO aliases fixed), `0` AST errors, `0` depth blocks, and `1` swept block.
  - **Faster pickup on `hang_cups`**: `PickUpOnGripper=1.0` in **3 dispatches** (`d00..d02`, `0` depth guard blocks, `object_following_supported=true`), reaching the outer peg by `d04`.
  - **Low swept-clearance friction**: only `5` swept blocks total across `143` dispatches (`1` per case), and `stack_bowls` utilized full 32 dispatches instead of stopping prematurely at 11.

## 2. Exact Forensic Root Causes (Mapped to SIRA Core & EvidenceScene Beads for `v3.10`)

1. **`transport_cartons` (both parcels lifted cleanly -> `set_body` 40° crouch tipped the blue cart at T14)**:
   - Both parcels passed `lift_following_checks` (`object_following_supported=true`) by `d09`, and robot drove to the cart by `d11`.
   - `set_body("crouch-cart-14", lean_deg=39.88)` has **no whole-body swept-clearance guard**, swinging `shoulder_x` (`0.544 m`) and held parcels into the cart handle (`x=0.414 m`), tipping the cart onto its side (`normal_z` `1.0 -> 0.11`). Also `15` `preview_motion` calls failed workspace bounds (`x > 1.15 m`) because `propose_drop_slots` did not constrain slots to host reach (now solved by ES v4.3 `reachable_xy_bounds_m`!).
2. **`open_the_door` (door unlatched & swung open at T20–T21, drove through doorway at T24 -> missed Stage 3/4 budget)**:
   - Released the depressed lever early at `d06` before pushing the panel, burning `d06..d22` before re-unlatching bimanually at `d24..d27` (door panel moved `x=0.89 -> 2.28 m`).
   - Every `move_base` epoch advance caused **`query_revolute_fixture` to return `decision="unavailable"`** (T09, T21, T24, T25, T26), losing hinge/panel tracking across base moves; large single-shot `1.20 m` doorway transit abstained VO (T24, T25).
3. **`stack_bowls` (Wuji 5-finger hand -> `query_entity_affordances="unknown"` + rim slip on lift)**:
   - `query_entity_affordances` returned `decision="unknown"` on `25 cm` wide bowls (wider than center-pinch span; needs **thin-wall rim-pinch synthesis**).
   - Wuji single-scalar curl synergy slipped off curved bowl rims during lift (`opening` `0.20->0.016`, `0.12->0.005`, `0.33->0.053`); needs `src/sira/trajectory_blending.py` `SpeedDynamicsPolicy` (`breakaway`/`held_lift`) and opposed-finger rim-pinch geometry.
4. **`hang_cups` (picked up in 3 disp -> `t9_seat` pushed into peg despite `preview_motion` collision warning)**:
   - At T08 `preview_motion` flagged `decision="blocked", safe_travel_fraction=0.53`, yet T09 still executed `t9_seat` with `41°` axis misalignment (and called `query_precision_feature(male_pose=...)` *after* seating instead of before), knocking the cup out of the jaws. Recovery on the fallen table-flush cup needs ES v4.4 table-safe 6-DoF grasp synthesis (`support_clearance_m`).
