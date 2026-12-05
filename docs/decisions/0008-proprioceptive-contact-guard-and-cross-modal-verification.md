# ADR 0008: Proprioceptive Contact Guard, Post-Stop Interaction Disambiguation, and Read-Only Spatial Cross-Verification

- **Date:** 2026-12-05
- **Status:** Accepted
- **Scope:** `sira` (`v0.4.0`: `src/sira/contact_guard.py`, `src/sira/attribution.py`, `src/sira/sandbox.py`, `src/sira/mujoco_robosuite_driver.py`, `src/sira/evidencescene_client.py`, `src/sira/evidencescene_server.py`) and `evidencescene` (`v3.5.0`: `evidencescene/contact_verification.py`, `evidencescene/spatial_runtime.py`).

---

## 1. Existing Producer & State Ownership Before Integration

Per `AGENTS.md`, producer and state ownership across the three runtime planes is documented prior to adding contact-guarded actuation and cross-modal verification:

| Plane / Owner | Modules | Existing Owned State & Authority | Strict Prohibitions |
| :--- | :--- | :--- | :--- |
| **Perception Owner (`EvidenceScene`)** | `evidencescene.spatial_runtime.EvidenceSceneRuntime`, `evidencescene.spatial_relations.SpatialRelationEvaluator`, `src/sira/evidencescene_server.py` | Calibrated RGB-D surfel fusion (`RevisableSurfelMap`), persistent planar support surfaces (`PersistentPlanarSurfaceReconstructor`), SE(3)-gated `ObjectSurface` snapshots, ray-visibility (`free` vs `unknown`), and monotonic `SceneCursor`. | Zero actuation; never publishes motion commands; never fabricates unobserved surface geometry in occluded regions. |
| **SIRA Governance & Policy Execution** | `src/sira/sandbox.py` (`GovernedMCPProxy`), `src/sira/journal.py`, `src/sira/attribution.py`, `src/sira/recovery.py` | Pure-stdlib AST policy sandbox (`0` online LLM calls), SQLite WAL intent-before-dispatch journaling, query-first crash reconciliation, and 4-layer failure attribution (`perception`, `policy`, `control`, `device`). | Zero robot- or domain-specific imports in core (`make check-stdlib check-arch`); never claims physical completion or safety certification (`hardware_approval=False`) from local journals or syntax checks; never auto-retries non-idempotent actions on `unknown` / partial outcomes. |
| **Host Actuation Owner** | `src/sira/mujoco_robosuite_driver.py`, `src/sira/mujoco_so101_driver.py`, `src/sira/host_driver.py`, `robot-ros2` edge nodes | Real-time joint/Cartesian setpoint stepping (`OSC_POSE` / PD servo loops), actuator effort/current & encoder readouts, workspace limit checks, and authoritative per-command execution receipts (`query_command_status`). | Never rewrites perception ground truth; never hides partial segment halts or sensor faults behind generic success receipts. |

---

## 2. Host Contact Guard Capability Contract (`sira.contact_guard.v1`)

### 2.1 Proprioceptive Setpoint-Lag Guard & Controlled Virtual Preload
High-rate axis-wise compliance runs strictly inside the **Host Actuation** loop (`src/sira/contact_guard.py` + host drivers):
1. **Pre-Contact Static Tare (`tare_contact`)**: Captures static baseline effort/current $I_0$ (or gravity-compensated joint residual $\tau_{\text{meas}} - \tau_{\text{bias}}(q)$) and optional wrist wrench bias $F_0$ at near-zero velocity before contact phases.
2. **Accepted Reference Tracking (`x_ref` vs `x_meas`)**: Motion increments advance an accepted reference $x_{\text{ref}}$ rather than resetting to $x_{\text{meas}}$ each step.
3. **Axis-Wise Soft Clipping with Virtual Preload**: When axis $k \in \{x, y, z\}$ exceeds `soft_lag_limit_m` (or `soft_effort_limit`):
   - If `preload_hold_policy == "sustained_preload"`, $x_{\text{ref},k}$ is clamped to $x_{\text{meas},k} + \operatorname{sign}(\Delta x_k)\,\delta_{\text{preload},k}$ (`2–3 mm` controlled virtual penetration), maintaining observable light preload while allowing non-overloaded tangential axes to continue sliding.
   - If `preload_hold_policy == "unloaded_kissing"`, $x_{\text{ref},k}$ relaxes to $x_{\text{meas},k}$ after contact confirmation to prevent thermal/integral buildup in high-ratio servos.
4. **Hard Guard Abort**: Exceeding `hard_lag_limit_m` or `hard_effort_limit` halts motion immediately (`status="hard_guard_aborted"`), recording `halted_segment_index` and requiring reconciliation on non-idempotent batches.

### 2.2 Post-Stop Interaction Disambiguation (`post_stop_state`)
To resolve static ambiguity after stopping against a surface or wall, every guarded receipt classifies `post_stop_state` into:
- `free_space`: Motion completed without triggering any soft or hard contact guard.
- `sustained_preload`: Normal axis remains blocked against virtual preload ($|x_{\text{ref},n} - x_{\text{meas},n}| \ge \delta_{\text{min}}$ and/or tared effort residual $|\Delta \tau|$ stays elevated, or micro-unloading stiffness slope $\Delta \text{effort} / \Delta x$ exceeds threshold).
- `unloaded_kissing`: Contact was detected and reference was explicitly unloaded to $x_{\text{meas}}$ with near-zero residual effort.
- `contact_lost`: Previously clipped normal axis resumed advancing and consumed its virtual preload ($|x_{\text{ref},n} - x_{\text{meas},n}| \to 0$ with baseline effort, or tangential friction vanished with normal drop-off), indicating that the contacted door/object yielded or the end-effector slid off the surface edge.
- `hard_guard_aborted`: Motion halted on hard safety threshold; further non-idempotent dispatch requires explicit status reconciliation.

For high-gear-ratio servos where gearbox stiction masks static current deltas, `probe_contact_state` executes a bounded sub-millimeter (`0.5–1.0 mm`) retract-and-restore micro-pulse and classifies contact persistence via `evaluate_micro_unloading_probe`.

### 2.3 Dual-Source Observer-vs-Sensor Cross-Validation (`observer_sensor_status`)
- Without a hardware F/T sensor (`measured_wrench_n=None`): emits `no_sensor_observer_only`.
- With a hardware F/T sensor: cross-checks proprioceptive lag/effort against `measured_wrench_n`, distinguishing `consistent`, `sensor_drift_or_untared` (large wrench reported in free space with zero lag and zero effort delta), and `sensor_blind_or_upstream_link_collision` (large kinematic jam/effort spike while wrist F/T reads near zero). Device-level sensor mismatches map to `layer="device", auto_repair_eligible=False` in `src/sira/attribution.py`.

---

## 3. Read-Only Spatial Cross-Modal Verification (`evidencescene.contact_verification.v1`)

`evidencescene` (`v3.5.0`) provides a strictly read-only verification module (`evidencescene/contact_verification.py` and `EvidenceSceneRuntime.verify_contact_event`) that cross-checks a host `ContactActionReceipt` (including pre-unload `push_direction_xyz`) against observed 3D scene geometry and calibrated depth rays without issuing commands or fabricating surfaces:
- `expected_surface_contact`: Contact locus lies within `surface_tol_m` of an observed planar support surface or tracked `ObjectSurface` with consistent outward surface normal opposition (`opp_cos >= -0.35`, disambiguated via observing `surface_cameras` rays and `[5%, 95%]` volumetric slab bounds).
- `multi_view_ray_conflict`: Simultaneous conflict between a camera observing the surface and another calibrated camera observing free space (`consistent=False`, `ray_free_contradiction=True`), requiring multi-view calibration or transient-occluder reconciliation.
- `unexpected_free_space_obstruction`: Contact guard tripped inside a 3D region actively observed as `free` space by calibrated depth rays (`consistent=False`, `ray_free_contradiction=True`).
- `direction_inconsistent_contact`: Contact locus is near a measured surface, but `push_direction_xyz` points strongly away from the disambiguated outward surface normal (`opp_cos < -0.35`, `consistent=False`).
- `unobserved_occlusion_contact`: Contact locus falls in an uninspected or occluded region (`observability="unknown"`, `consistent=None`); abstains from fabricating geometry and reports explicit occlusion provenance.
- `surface_yielded_or_separated`: Host reports `contact_lost` after prior contact, flagging scene change for re-observation.
- `unreported_surface_penetration_or_stale_map`: Host reports `free_space` while penetrating past a measured surface beyond `penetration_tol_m` (`consistent=False`).
- `consistent_free_motion`: Free-space motion receipt agrees with spatial evidence (`consistent=True`).
