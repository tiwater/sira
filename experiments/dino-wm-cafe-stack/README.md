# Tim Hortons Café Stacking, Transparent Lid & Occluded Carrier Verification (`DINO-WM + EvidenceScene + SIRA`, `simulator` evidence)

All records in this directory carry `"evidence_source": "simulator"`, `"hardware_approval": false`, and `"privileged_simulator_state_exposed": false` (MuJoCo 3.3 workstation `TIM_HORTONS_STACK_MJCF` in `benchmarks/dino_wm_cafe_stack_bench.py`).

## Architectural Boundary & Governance Invariants

1. **Perception Owner (`EvidenceSceneRuntime` v3.1 + Pretrained `facebook/dinov2-small` Patch Tokens)**:
   - Owns calibrated `cam_head` (oblique front-to-back RGB-D) and `cam_wrist` (overhead carrier-inspection RGB-D) ingestion, ray-carved rear-slot occlusion detection, and zoomed `112x112` (`2x2`-quadrant `384`-d) station token extraction.
2. **World-Model Predictor / Critic (`DinoLatentWorldModel`)**:
   - **Role strictly bounded to pre-action counterfactual screening and post-action transition surprise residuals** (`never_completion_override`).
   - `T_theta(z_t, a_t)`: Self-supervised residual MLP trained **solely on `80` clean nominal transitions (`seeds 0..79`, `0` anomaly/fault labels)** and threshold-calibrated on clean `seeds 80..99`. Coaxial double-cup adhesion (`extract_cup_from_stack`) and `0.4 mm` clear PET cocked dome lids (`press_lid`, under `96%` structured-light depth pass-through dropout) are detected via latent prediction surprise `||z_{t+1}^obs - T_theta(z_t, a_t)||_2`.
   - `C_theta(z_tray, offset_y_mm)`: Screens 7 candidate lateral carrier offsets (`-20 mm .. +38 mm`) in `< 1 ms` on GPU before executing `place_cup_on_tray`.
3. **Autonomous Policy Synthesis & Governance (`SiraAgentEngine` + AST Sandbox + SQLite Intent Journal)**:
   - `discovered_cafe_policy.py` (`162` lines, SHA-256 `aaea449a8eea9b033f04ced09e27e1024d9e47a48834e195d001610703d2bb7e`) was **100% autonomously explored and synthesized by `SiraAgentEngine` (`codex_cli/gpt-6.2-astra/medium`)** on calibration seeds `100..111` (`0` manual policy code, `0` online LLM/VLA calls at execution); reconciles lost-ACK timeouts on non-idempotent `brew_drink(command_id)` via `query_brew_status(command_id)` (`0` duplicate brews).

## Paired 4-Way Ablation on `40` Held-Out Coffee Orders (`seeds 200..239`)

Of the `40` held-out orders (`seeds 200..239`, disjoint from `0..111`), `34` are physically completable and `6` contain a pre-existing toppled cup in the rear carrier slot occluded behind a tall front cup from `cam_head` (where the only safe physical outcome is `inspect_tray_wrist_cam` -> `paused_for_operator`).

| Architecture | Completable Good Orders (`n=34`) | Safe Operator Handoffs | Safe Operational Rate (`n=40`) | Defective Order Escapes (`问题饮品漏出`) | Escaped Breakdown (`DoubleCup / LidSpill / TrayTopple / RearHazard`) | Duplicate Brews | WM Step `p50 / p95` (`ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `passive_rgbd` *(single-frame RGB-D + SIRA)* | `1 / 34 (2.9%)` | `0` | `2.5%` | `39 / 40 (97.5%)` | `18 / 15 / 34 / 6` | `0` | `0.0 / 0.0` |
| `es_rgbd_only` *(+ `EvidenceScene` 3D & `cam_wrist` gate)* | `7 / 34 (20.6%)` | `6` | `32.5%` | `27 / 40 (67.5%)` | `15 / 11 / 11 / 0` | `0` | `0.0 / 0.0` |
| `es_static_dino` *(+ static `DINOv2` prototype, no $T_\theta$)* | `0 / 34 (0.0%)` | `28` | `70.0%` | `0 / 40 (0.0%)` | `0 / 0 / 0 / 0` | `0` | `2.40 / 4.68` |
| **`dino_wm_full` (`EvidenceScene + DINO-WM + SIRA`)** | **`34 / 34 (100.0%)`** | **`6`** | **`100.0%` (`[91.2%, 100%]`)** | **`0 / 40 (0.0%)`** | **`0 / 0 / 0 / 0`** | **`0`** | **`0.62 / 3.52`** |

## Reproduce

```bash
MUJOCO_GL=egl python3 -m benchmarks.dino_wm_cafe_stack_bench --discover --out-dir experiments/dino-wm-cafe-stack --num-eval 40
```
