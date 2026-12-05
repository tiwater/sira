# ADR 0006: Decoupled ROS 2 Edge (`robot-ros2`) + Zenoh + EvidenceScene + SIRA `zenoh_mcp` Architecture

- **Date:** 2026-12-04
- **Status:** Accepted
- **Scope:** Embodiment-agnostic physical and multi-host robot integration pairing the standalone edge repository `robot-ros2` with SIRA's optional `zenoh_mcp` transport adapter (`src/sira/zenoh_mcp_driver.py`) and pure-stdlib `RemoteMCPHostDriver` (`src/sira/remote_mcp_driver.py`), configured via `workspace/robots.json`.

---

## 1. Existing Producer, Repository & Machine Ownership Separation

To keep each repository strictly aligned with a single machine role and prevent robot-specific serial or vision code from entering SIRA:

1. **Edge Robot Host (`robot-ros2` + `zenoh-bridge-ros2dds` — zero MCP/LLM/CV dependencies):**
   - Each physical robot embodiment lives as an isolated ROS 2 package inside `robot-ros2` (`robots/so101_ros2/`, future `robots/realman_ros2/`, etc.) and runs **only** on the edge robot workstation.
   - Owns actuator bus I/O, joint/Cartesian kinematic limits, zero-twitch torque pre-latching, velocity/torque caps, overload cutoff, deadman watchdog, raw camera & encoder topics (`sensor_msgs/msg/CompressedImage`, `sensor_msgs/msg/JointState`), cooperative SQLite `command_id` deduplication, and a protocol-neutral capability manifest (`manifest_json`).
   - Adding a new robot embodiment requires **only** a PR to `robot-ros2` with zero code changes in SIRA.

2. **Zenoh Data Bus & Independent Spatial Perception (`EvidenceScene` Subscriber):**
   - `zenoh-bridge-ros2dds` routes OMG CDR streams across `robots/<id>/{kinematics_json, joint_states, cameras/*, cmd_request, cmd_response, manifest_json}`.
   - The independent spatial perception subscriber consumes read-only camera and kinematics topics and publishes provenance-tagged `evidencescene.spatial_snapshot.v1` states (`robots/<id>/scene/snapshot`) with explicit freshness (`age_s`) and observability rank—never fabricating unobserved geometry and never publishing to actuation topics.

3. **Consumer / Brain Host (`SIRA`: `zenoh_mcp_driver.py` + Pure-Stdlib Governance Core):**
   - SIRA's embodiment-agnostic optional adapter `src/sira/zenoh_mcp_driver.py` (`sira[zenoh]`, configured via `workspace/robots.json`) subscribes directly to Zenoh (`robots/<id>/**`) and encapsulates discovered capabilities in-process into SIRA's native **MCP JSON-RPC 2.0** (`MCPServer`, SHA-256 contract digest, `idempotentHint` / `destructiveHint` safety annotations) plus camera and 3D Twin streams—requiring zero intermediate HTTP proxy daemons on the consumer host.
   - All SIRA governance modules (`policy.py`, `sandbox.py`, `journal.py`, `agent_engine.py`, `knowledge_base.py`, `hitl.py`, `attribution.py`) remain **100% pure Python 3.10 stdlib** (`make check-stdlib` & `make check-arch`), enforcing AST sandboxing (`0` online LLM calls), write-ahead SQLite `Journal` intent persistence, query-first crash reconciliation (`query_command_status`), and governed HITL takeover.

---

## 2. Provenance & Safety Invariants

- **`evidence_source` Integrity:** `ZenohMCPHostDriver` and `RemoteMCPHostDriver` emit `evidence_source="physical_robot"` **only** when the edge node reports verified live hardware bus and camera identities (`physical_hardware_verified=True` and fresh telemetry `<= 5.0 s`). Mocked, loopback, or stale sessions strictly emit `"fixture"` or `"simulator"`.
- **Non-Certification:** `hardware_approval` is unconditionally `False`; syntax validation and experimental HIL execution are never claimed as commercial safety certification.
- **No Blind Retry:** On timeout or `"unknown"` receipt for any non-idempotent action, SIRA queries `query_command_status(command_id)` and halts fail-closed (`still_unknown` / `reconciliation_required`) when unresolved.
