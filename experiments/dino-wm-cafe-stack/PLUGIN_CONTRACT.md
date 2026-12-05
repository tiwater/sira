# `EvidenceScene <-> DINO-WM <-> SIRA` Keyframe Gate Plugin Specification (`v1`)

This document specifies the production plugin boundary implemented in `src/sira/world_model_contract.py` (pure Python stdlib contract + MCP tool binder) and `src/sira/dino_wm_adapter.py` (optional PyTorch + `facebook/dinov2-small` keyframe adapter).

---

## 1. Producer & State Ownership Map

| Layer | Owner Module | Authoritative State Owned | Hard Prohibitions (`AGENTS.md`) |
| :--- | :--- | :--- | :--- |
| **Perception Owner** | `EvidenceSceneRuntime` / `spatial_contract.py` | Calibrated `cam_head`, `cam_left_wrist`, `cam_right_wrist` frames, `SceneCursor(scene_id, epoch, revision)`, `ClockTimestamp(clock_id, ns)`, 3D ray-carved occlusion | Never infers unobservable geometry or executes policy control flow |
| **World-Model Gate** | `world_model_contract.py` + `dino_wm_adapter.py` | Cursor-bound `LatentKeyframeState`, advisory `TransitionSurpriseAssessment`, pre-action `CounterfactualScreeningResult`, SHA-256 checkpoint manifest | `authoritative_completion = False` always; never fabricates scene state; never permits automatic retry of non-idempotent actions (`action_idempotent=False`) |
| **Policy Execution** | `SIRA` (`sandbox.py` + SQLite Journal) | Deterministic AST-validated skill branching (`separate_stuck_cup`, `reseat_and_press_lid`, `paused_for_operator`) and non-idempotent intent reconciliation | Never bypasses host capability contracts or retries `unknown` non-idempotent outcomes without reconciliation |
| **Host Actuation** | RealMan 001 Controller / MuJoCo Host | `100-200 Hz` joint/impedance servoing, gripper I/O, hardware force/torque safety stops | Never waits on Python/vision inference inside the real-time servo loop |

---

## 2. Recording Clean RealMan 001 Episodes (`0` Fault Labels Required)

To fit `DinoWorldModelGateAdapter` on a physical RealMan 001 coffee cell (`training_evidence_source="recorded_data"` or `"physical_robot"`, `hardware_approval=False` until separate safety sign-off), record `50-80` normal, successful drink cycles into the standard directory layout:

```text
realman_nominal_coffee_runs/
  ep_0001/
    transitions.jsonl
    step_0000_cam_head.png
    step_0000_cam_left_wrist.png
    step_0000_cam_right_wrist.png
    step_0001_cam_head.png
    step_0001_cam_left_wrist.png
    step_0001_cam_right_wrist.png
    ...
  ep_0002/
    ...
```

Each line in `transitions.jsonl` records a discrete action transition between two keyframe indices:

```json
{"before_step": 0, "after_step": 1, "action_name": "extract_cup", "action_vec": [1, 0, 0, 0, 0], "focus_roi_ids": ["dispenser_rim", "brew_skirt"]}
{"before_step": 2, "after_step": 3, "action_name": "press_lid", "action_vec": [0, 1, 0, 0, 0], "focus_roi_ids": ["brew_lid_rim"]}
```

*(Optional)* For pre-action counterfactual clearance screening (`wm_screen_actions`), include `risk_samples.jsonl`:

```json
{"step": 3, "action_vec": [0, 0, 1, 0.0, 0], "risk_label": 1.0}
{"step": 3, "action_vec": [0, 0, 1, 0.75, 0], "risk_label": 0.0}
```

### One-Command Self-Supervised Fitting & Conformal Calibration

```python
from pathlib import Path
from sira.world_model_contract import StationROISpec
from sira.dino_wm_adapter import DinoWorldModelGateAdapter

rois = (
    StationROISpec("dispenser_rim", "cam_head", (0.575, 0.400, 0.825, 0.900)),
    StationROISpec("brew_lid_rim", "cam_head", (0.494, 0.283, 0.681, 0.633)),
    StationROISpec("carrier_slot", "cam_right_wrist", (0.200, 0.200, 0.800, 0.800)),
)

gate = DinoWorldModelGateAdapter(roi_specs=rois, action_dim=5, evidence_source="recorded_data")
manifest = gate.fit_from_recorded_directory(
    Path("realman_nominal_coffee_runs"),
    calib_fraction=0.20,
    training_evidence_source="recorded_data",
    epochs=80,
)
gate.save_checkpoint(Path("checkpoints/realman_tim_hortons_wm_v1"))
```

---

## 3. Calling the Gate from a SIRA Governed Policy (`~1.5 ms` per Check)

Register the three read-only MCP tools onto the station's `MCPServer` via `register_world_model_mcp_tools(server, gate)`:

- `wm_capture_keyframe() -> {"keyframe_id": "kf_1_4_1", "cursor": {...}, "encode_latency_ms": 1.21}`
- `wm_assess_transition(before_keyframe_id, after_keyframe_id, action_name, action_vec, action_idempotent) -> {"status": "nominal" | "surprise_alert" | "stale_or_discontinuous_cursor", "auto_recovery_permitted": bool, "requires_reconciliation_or_handoff": bool}`
- `wm_screen_actions(keyframe_id, action_name, candidates, action_vecs) -> {"status": "ok", "recommended_action": {"offset_y_mm": 30.0}, "infer_latency_ms": 0.23}`

Example governed SIRA skill pattern:

```python
def run_policy(mcp, params):
    kf0 = mcp.wm_capture_keyframe()
    mcp.extract_cup_from_stack()
    kf1 = mcp.wm_capture_keyframe()

    chk = mcp.wm_assess_transition(
        before_keyframe_id=kf0["keyframe_id"],
        after_keyframe_id=kf1["keyframe_id"],
        action_name="extract_cup",
        action_vec=[1.0, 0.0, 0.0, 0.0, 0.0],
        action_idempotent=True,
    )
    if chk["requires_reconciliation_or_handoff"]:
        return {"status": "paused_for_operator", "reason": chk["reason"]}
    if chk["anomaly_detected"] and chk["auto_recovery_permitted"]:
        mcp.separate_stuck_cup()
```
