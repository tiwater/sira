# SIRA UI v2

The optional web console provides a React Router v8 application, shadcn/ui components, Tailwind CSS v4, a unified Three.js WebGL2 spatial stage, and a pure-stdlib Python HTTP/SSE adapter (`sira_console`).

## Three-Plane Ownership

1. **Plane 1 — Perception Owner (`EvidenceScene 4.x`)**: Owns calibrated RGB-D reconstruction, volumetric 3D entity graphs (`ObjectState3D` + relation edges), tri-state swept collision clearance (`clear / unknown / blocked`), sub-centimeter precision mating, and 4D tracking + Schur-gated visual odometry. Rendered natively in `SpatialStage` alongside the Multi-Camera Matrix.
2. **Plane 2 — SIRA Policy & Governance (`SiraAgentEngine` / `OnlineEpisodeController` / `EpisodeBlackboard`)**: Owns governed multi-turn online episodes (`SubgoalLedger`, `VisitedStationMap`, `FailedHotspotRegistry`), offline skill distillation, SQLite WAL intent journaling, HITL takeover/reconciliation, and the Git-backed knowledge repository.
3. **Plane 3 — Robot Host (`SceneHostDriver` / MCP)**: Supplies live camera observations, authoritative 4x4 link kinematics, and physical command receipts.

## Navigation Views (6 High-Density Workspaces)

- **Operations (`/ops`)**: Unified control deck for **Online Episode** (live `OnlineEpisodeController` + `EpisodeBlackboard` + turn scrubber), **Live HITL** (operator takeover, clarification, and unknown-receipt reconciliation), and **Skill Distillation** (iterative explore, synthesize, multi-seed verification, and speed refinement).
- **Skills & Knowledge (`/skills`)**: Verified/candidate skill catalog, zero-LLM deterministic replay with contract/kinematics preflight gating, Git commit diff/rollback, and addressable Facts & Constraints documents.
- **Audit & Governance (`/audit`)**: Unified timeline correlating SQLite WAL intent journals, spatial cursors, LLM draft traces (`Draft — Not Hardware Approval`), perception blocks, and host capability/physics disclosures.
- **Benchmarks & Replay (`/benchmarks`)**: Multi-suite 3-Plane leaderboard tracker (`benchmarks/receipts/leaderboard-progress.json`), archived suite comparisons, and zero-simulator turn-by-turn episode receipt replay.
- **MCP Inspector (`/mcp`)**: Zero-code host discovery, tool safety classification (`siraReconciliationRequired`), and live JSON-RPC wire inspection.
- **Settings (`/settings`)**: Model availability, task-neutral scenario library, author-reviewer round cap (`$XDG_CONFIG_HOME/sira/policy-review.json`),appearance, and architecture reference.

## Develop & Package

```sh
npm ci --prefix ui
npm run build --prefix ui
python -m pip install -e . -e ./ui
sira-ui --driver fixture --config examples/single_cup_coffee_config.json --workspace /tmp/sira-fixture
```

Set `SIRA_UI_DISABLE_CUSTOM_HOSTS=1` before launch to restrict the console to configured and preset hosts.

### RealMan RM75 simulator

For named-object perception, install `evidencescene[sam3]` and the SIRA `mujoco` extra in the Python environment that runs `sira-ui`. The simulator uses locally cached SAM3 weights. Launch from the repository root:

```sh
sira-ui --driver mujoco_realman_cafe --config examples/single_cup_coffee_config.json \
  --workspace workspaces/realman-ui --allow-sim-reset
```

To check perception before running a policy, use the MCP Inspector to reset `pour_coffee_midair` on a development seed and call `es_get_scene_summary` with `refresh: true` and the desired `concepts`. Check `concept_segmenter_available`, `warnings` and `entity_states_3d` together. Geometry-only observations can also return `status: ok`. Add `--allow-actuation` when launching a console for simulated execution.
