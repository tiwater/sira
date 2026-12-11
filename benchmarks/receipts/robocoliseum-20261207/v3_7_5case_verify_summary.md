# RoboColiseum SIRA Agent `v3.7` — Targeted 5-Case Verification Receipt (2026-12-07)

> **Evidence boundary**: Local Genie Sim simulator evaluation (`evidence_source: "simulator"`, `official_submission: false`, `hardware_approval: false`). Raw episode artifacts live outside git at `~/.cache/sira-runs/robocoliseum/frozen-v3_7-5case-verify` (compared against `~/.cache/sira-runs/robocoliseum/frozen-v3_6-8case-diag`).

## 1. Frozen Identity
- `agent_version`: `sira.robocoliseum_agent.v3.7` (`model=gpt-6.2-astra`, `effort=high`, `max_dispatches=32`)
- `evidencescene`: `4.0.0` at `8f39dbba` (runtime identical to `0a217c3e`; 3 docs-only commits on top)
- `exit_code`: `0` (`5/5` completed cleanly, `0` invalid, `0` unknown dispatch outcomes, `0 / 135` `es_ingest_errors`, `1h29m34s` wall)

## 2. Scorecard & Telemetry (`v3.7` vs `v3.6` on Identical 5 Cases)

| Board / Task (Instance) | `v3.6` PBW | `v3.7` PBW | Stages (`v3.7`) | Disp | `es_err` | Ingest `p50 / p95 / max` ms (`max_vox`) | VO Admitted | Early Self-Blk (T1–3) | Intruder Turns |
|---|---:|---:|---|---:|---:|---|---:|---:|---:|
| `finemanip` / `insert_coin_into_money_box` (1) | `1.0000` | **`1.0000`** | `PickUp=1, Inside=1` | 16 | `0` | `186.9 / 637.9 / 657.8` (`184,704`) | n/a | `1` | `0` |
| `dexmanip` / `stack_bowls` (1, Wuji) | `0.1600` | `0.1600` | `PickUp=1, Stack=0` | 25 | `0` | `38.5 / 53.6 / 97.6` (`65,536`) | n/a | `1` | `2` |
| `wbc` / `transport_cartons_to_table` (0) | `0.0000` | `0.0000` | `0/7` (2 parcels picked) | 29 | **`0`** (was 28/34) | `184.8 / 262.9 / 331.2` (`184,504`) | **`8/10`** (was ~0%) | `1` | `15` |
| `wbc` / `open_the_door` (0) | `0.3200` | `0.3200` | `3/4` (`PushPull` #4=0) | 33 | `0` | `194.6 / 278.6 / 431.6` (`182,295`) | **`10/10`** (was 0%) | `0` | `6` |
| `crsemb` / `hang_cups_on_cup_tree` (3, ARX) | `0.1600` | `0.1600` | `PickUp=1, Hang=0` | 32 | `0` | `177.3 / 231.8 / 244.5` (`101,693`) | n/a | `1` | `17` |

- **4-board equal-weighted PBW**: `0.3700` (raw 5-case mean `0.3280`; identical to `v3.6` baseline on the same 5 cases).
- **Verified `0a217c3e` infrastructure breakthroughs**:
  1. **Zero voxel-budget crashes (`0 / 135`)**: adaptive `surfel_voxel_budget` scaled smoothly up to `184,704` (`transport_cartons` went from `28/34 = 82%` ingest crashes -> `0/29`).
  2. **Wide-baseline indoor RGB-D VO jump**: **`18 / 20 (90.0%)` admitted** (`10/10` on `open_the_door`, `44–223` inliers; `8/10` + `2` honest abstentions on `transport_cartons`, `32–250` inliers; `0` errors).
  3. **Live `trax-2o9` tip-clearance & lift-evacuation**: verified real pickups on `insert_coin` (`1.0000` E2E) and both arms on `transport_cartons`, and caught 6 empty-air closures via `depth_guard_blocks`.

## 3. Exact Remaining Geometry / Perception / Control Gaps Blocking `>= 90%`

1. **Unmasked robot wrist-camera housings, open jaw rails, and splayed Wuji fingers (caused 4/5 early `swept_clearance_blocked` + false intruder bursts)**:
   - Forensics of `first_blocking_xyz_m` on T2/T3 proved all 4 early blocks hit the robot's own unmasked hardware sticking outside `distal_radius_m=0.050` / palm-only capsule: open CTEK jaw tips (`insert_coin`, `+4.4 cm` past `cur_tc`), splayed 5-finger Wuji hand (`stack_bowls`, `+7.3 cm`), bulky G2 wrist camera bracket (`transport_cartons`, `8.5 cm` lateral), and ARX wrist camera housing (`hang_cups`, `12.1 cm` behind `cur_tc`).
   - **Action (`v3.8`)**: Generate true URDF collision-mesh envelopes + two open lateral jaw-rail capsules from measured `cur_open` (covering jaw tips in 3D across `head` and wrists while keeping the central pinch pocket open) + widened forearm/wrist-camera radius (`0.080–0.090 m`).
2. **Moving-wrist peripheral frustum border clutter triggering 4D tracking noise (`hang_cups`: 48 `intruder_interference`, 247 `planar_displacement`, 100 `occlusion_reentry`)**:
   - Intruder locations (`[0.242, 0.399, -0.209]`, `[0.596, -0.299, -0.209]`) sit on the tabletop/rack-base edges entering/exiting the moving wrist FOV.
   - **Action (ES v4.1)**: Suppress `intruder_interference` / `planar_displacement` for clusters visible ONLY near a moving wrist camera's frustum border unless corroborated by a static view or persisted >= 2 ticks inside interior FOV.
3. **Single-ray `verify_tool_tip_clearance` false-blocking thin handles/rims (`hang_cups`: 4 `depth_guard_blocked` on recovery handle pinches)**:
   - A center ray through a 6–8 mm open cup handle loop hits the table behind the hole (`observed_free`), blocking valid handle grasps.
   - **Action (ES v4.1 + `v3.8`)**: Support an optional jaw-span / patch-foreground mode in `verify_tool_tip_clearance` so thin handles/rims spanning the open pads classify as `occupied`.
4. **7-DoF WBC Cartesian IK stiffness (`transport_cartons`: 47 `ik_rejections`; `open_the_door`: 25 `ik_rejections`) & articulated revolute door geometry**:
   - `transport_cartons` successfully lifted 2 parcels off the shelf, then burned budget on 47 straight-line Cartesian IK rejections reaching the low cart deck (`z=0.14 m`) and `open_the_door` passed 3/4 stages before burning 25 IK rejections trying to reach/pull the door closed from behind.
   - **Action (ES v4.1 + `v3.8`)**: Add joint-space / nullspace-roll trajectory fallback + coordinated base-standoff reachability hints in `mcp_host.py`, and expose EvidenceScene's native `assess_revolute` / `register_revolute` query for hinged doors/lids.
