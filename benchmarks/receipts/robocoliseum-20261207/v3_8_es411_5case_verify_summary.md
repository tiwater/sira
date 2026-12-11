# RoboColiseum SIRA Agent `v3.8` (`evidencescene@77e834f4` ES v4.1.1) — 5-Case Verification Receipt (2026-12-07)

> **Evidence boundary**: Local Genie Sim simulator evaluation (`evidence_source: "simulator"`, `official_submission: false`, `hardware_approval: false`). Raw run directory: `~/.cache/sira-runs/robocoliseum/frozen-v3_8-es411-5case-verify` (vs `v3.7` at `~/.cache/sira-runs/robocoliseum/frozen-v3_7-5case-verify`).

## 1. Scorecard & Measured `v3.8` vs `v3.7` Deltas

| Board / Task (Inst) | `v3.7` -> `v3.8` PBW | Disp | `es_err` | `swept_blk` (T1–3) | `depth_blk` | `ik_rej` / `js_fb` | ES 4.1 Tools (`aff/rec/rel/rev`) | VO Admitted | 4D Intruder Turns |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `finemanip` / `insert_coin` (1) | `1.0000` -> **`1.0000`** | 15 | `0` | `1(1)` -> **`0(0)`** | `1` -> **`0`** | `3` / `2` | `1 / 1 / 1 / 0` | n/a | `0` -> `0` |
| `dexmanip` / `stack_bowls` (1) | `0.1600` -> `0.1600` | 11 | `0` | `1(1)` -> `1(1)` | `1` -> **`0`** | `0` / `3` | `3 / 2 / 0 / 0` | n/a | `2` -> `2` |
| `wbc` / `transport_cartons` (0) | `0.0000` -> `0.0000` | 33 | `0` | `2(1)` -> `2(`**`0`**`)` | `0` -> `0` | `47` -> **`14`** / `1` | `7 / 3 / 1 / 0` | **`9/10`** | `15` -> **`3`** (-80%) |
| `wbc` / `open_the_door` (0) | `0.3200` -> `0.3200` | 30 | `0` | `2(0)` -> `3(0)` | `0` -> `1` | `25` -> `27` / **`20`** (+3 standoff) | `4 / 0 / 0 / 25` | **`16/18`** | `6` -> `6` (4D `51->18`) |
| `crsemb` / `hang_cups` (3) | `0.1600` -> `0.1600` | 33 | `0` | `1(1)` -> `1(1)` | `4` -> **`0`** (-100%) | `1` -> `10` / `5` | `5 / 0 / 0 / 0` | n/a | `17` -> **`14`** (`48->35` intr) |

- **4-board equal-weighted PBW**: `0.3700` (raw 5-case mean `0.3280`; `3/3` consecutive `1.0000` E2E passes on `insert_coin`; `0 / 122` `es_ingest_errors`; `0` invalid; `0` unknown outcomes).
- **Verified `v3.8` + ES v4.1.1 wins**:
  - **Open lateral jaw-rail + wrist-housing 3D capsules**: eliminated early T1–3 self-blocks on `insert_coin` (`1->0`, `0` total swept blocks) and `transport_cartons` (`1->0`), slashing `transport_cartons` intruder turns `-80%` (`15->3`) and `open_the_door` 4D tracking noise `-65%` (`51->18`).
  - **ES v4.1.1 `any_span` tip clearance (`77e834f4`)**: eliminated `100%` of false thin-handle `depth_guard_blocked` events (`hang_cups` `4->0`, `insert_coin` `1->0`, `stack_bowls` `1->0`) and sped up `hang_cups` pickup to **4 dispatches** (`PickUpOnGripper=1.0`).
  - **7-DoF IK joint-space fallback + standoff hints**: fired **31 times** (`open_the_door=20`, `hang_cups=5`, `stack_bowls=3`, `insert_coin=2`, `transport_cartons=1`), slashing `transport_cartons` IK rejections **`-70%` (`47->14`)**, and emitted 3 IK-verified `recommended_base_standoff` hints on `open_the_door`.
  - **ES v4.1 tool adoption**: `20` `query_entity_affordances`, `6` `query_receptacle_slots`, `2` `verify_relocation`, `25` `query_revolute_fixture`; WBC indoor VO **`25/28 (89.3%)` admitted** (`0` errors).
- **Perf note for ES v4.1.1**: `open_the_door` ingest p50 rose from `194.6 ms` (`v3.7`) to `432.0 ms` (`v3.8`) due to `volumetric_graph_ms` jumping from `40.7 ms -> 257.9 ms` under `camera_fusion_policy="auto"` on wide multi-camera rooms (while `insert_coin` `176.4 ms` and `stack_bowls` `35.7 ms` got faster!).

## 2. Exact Task-Completion Bottlenecks Still Blocking `PBW >= 0.90`
1. **`open_the_door` (3/4 stages passed, stopped at Turn 40 / 30 dispatches right at the handle)**: hit `max_turns=40` after burning 10 zero-dispatch query turns + 3 AST error turns (`getattr`/`callable`) + 1 `invalid_arguments` on `move_base` (`dyaw_deg=-38` with dx/dy combined). Raising `max_turns` headroom (`max_dispatches + 16`) & fixing `move_base` arg bounds/chaining unlocks Stage 4 `PushPull=1.0` -> **`E2E = 1.0`**.
2. **`transport_cartons` (both parcels lifted, released beside cart at `z=0.05 m`)**: descending over the cart's handlebar/side rail while carrying a wide carton triggered `swept_clearance_blocked` on the rail, causing the agent to lower beside the cart instead of entering from the open cart side / lifting over the rim height (`rim_z + carton_height`).
3. **`stack_bowls` (Wuji 40-DoF, 11 disp before `Stack` step_out)**: Wuji knocked/tilted the blue bowl on the first rim close, and Wuji's splayed fingers still caused a T2 self-block (`dorsal_off` only covered `-jaw_dir`, not splayed fingers along `±normal`).
4. **`hang_cups` (`PickUp=1.0` in 4 disp, `Hang=0.0`)**: threading a 25 mm cup handle loop over a 15 mm slanted peg failed on blind open-loop release; needs pre-release visual servoing verifying peg tip INSIDE the held handle loop before opening jaws.
