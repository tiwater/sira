# Writing code for the SIRA policy sandbox

Use this guide when reading or generating SIRA Code-as-Policies (CaP) Python. The first four sections address the model inside Stage 1. The last section is for an engineer diagnosing what that model saw. Only the Stage 1 engine authors executable policies. Stage 2 replays a verified freeze with zero online code generation. [System architecture](ARCHITECTURE.md) · [Contribution and benchmark rules](AGENTS.md)

## 1. Find what you can call in this run

Start with the entry point requested in the current prompt and the block headed `DYNAMICALLY DISCOVERED MCP TOOLS`. The host, robot configuration and mounted knowledge can change between runs. A name appearing in an old trace, a skill's source, or this guide does not establish that it exists now.

| You need to… | Where to look | How to use it |
| --- | --- | --- |
| Read the robot, query a spatial service or issue a command | Current prompt's tool list, including each tool's input schema and annotations | Call the listed method on `mcp` with its declared keyword arguments. |
| Compute from values already in memory | The pre-injected math summary and the sandbox's builtins | Use `math`, `robo` and supported Python builtins directly. No import step. |
| Reuse a verified behavior | The EKB knowledge block, then `skills.list_available()` inside the policy | Call `skills.invoke(name, params)` only for a mounted name whose input and return contract you understand. |
| Know what actually happened | Current sensor readings, spatial receipts, command status and independent verification | Preserve missing or ambiguous observations. A prior EKB fact or a default argument is insufficient evidence for the current scene. |

SIRA already acts as the MCP client. It discovers the host, filters out harness operations such as reset and scoring, and puts the policy-visible schemas into the generation prompt. You return Python text. The governed runtime executes its `mcp` calls through a proxy. **This path requires no MCP installation on the model side.** Repository Markdown is a reference for readers with repository access. The product model receives the context assembled for each call. [Discovery](src/sira/embodied_world.py) · [Prompt assembly](src/sira/evolution_engine.py)

## 2. Read a tool contract and inspect a result

Read `schema=` for argument names, required fields, types and enums. Read `returns=` for the advertised output shape. The latter is a compact view of `outputSchema`. A nested `object`, `any`, or absent return shape leaves details unspecified. Use a bounded read-only probe if a field matters. Keep the frame, units and scene cursor with geometry when supplied. Check the receipt's validity or ambiguity before using its values. [Schema renderer](src/sira/mcp_protocol.py)

When available, `get_robot_state.camera_poses` identifies each synchronized camera observation and its optical convention. `frame_from_camera_4x4` maps optical coordinates into the named robot frame. A non-null `parent_effector_id` identifies the effector rigidly carrying the camera. Use the observation ID, clock and timestamp when associating this pose with imagery.

For example, on a host listing `get_robot_state` with no required arguments and an integer `remaining_steps` output, this Stage 1 probe answers one question without moving the robot.

```python
def run_probe(mcp):
    state = mcp.get_robot_state()
    remaining = state.get("remaining_steps")
    if isinstance(remaining, bool) or not isinstance(remaining, int):
        return {"remaining_steps": None, "summary": "No integer step budget in the receipt"}
    return {"remaining_steps": remaining}
```

A reported zero is a measured value. A missing field stays unknown. The probe never substitutes a fresh budget for either case.

## 3. Use the Python environment that runs the code

| Available namespace | What it provides | Example |
| --- | --- | --- |
| Safe builtins and `math` | Ordinary arithmetic, iteration, containers and math functions | `enumerate(values)`, `math.isfinite(value)` |
| `robo.se3` | Vector operations, rotations, quaternions and rigid transforms | `robo.se3.vec3_dist(a, b)` takes two 3-vectors. `quat_to_mat3` expects quaternion order `xyzw`. |
| `robo.waypoints` | Geometric waypoint lists calculated from supplied values | `robo.waypoints.linear_interp(start_xyz, goal_xyz, max_step_m=step_m)` excludes the starting point. |
| `robo.kinematics` | Helpers operating on supplied arm poses or base geometry | `robo.kinematics.select_arm(target_xyz, eef_poses_by_arm)` returns an arm name. |
| `robo.guards` | Budget checks and helpers for interpreting supplied observations | `robo.guards.has_step_budget(remaining_steps, estimated_needed_steps, reserve_steps=reserve)` takes step counts. |

The `robo` functions compute locally. A waypoint list still needs feasibility and clearance evidence from the current host. In swept clearance, `safe_travel_distance_m` describes the continuously certified prefix. `first_collision_path_distance_m` and `first_unobserved_path_distance_m` locate the first corresponding sampled TCP poses along the translational path. An initial visibility gap can yield a zero prefix with a positive collision distance. `first_blocking_xyz_m` locates the observed obstacle surface in the scene frame. Pure rotation can change contact at zero translation. A guard can evaluate a supplied measurement, but only fresh observations can verify a physical outcome.

The prompt's library summary renders exported signatures directly via `inspect.signature` from [sandbox library](src/sira/robo_std.py). Respect keyword-only parameters (for example, `linear_interp(start_xyz, goal_xyz, *, max_step_m=...)` requires `max_step_m=` as a keyword argument; passing a third positional argument raises `TypeError`).

Write ordinary functions, conditionals, bounded loops and JSON-compatible return values. Use the injected names directly. The sandbox excludes imports, package installation, filesystem and network access, dynamic lookup such as `getattr`, and `print`. An installed host package such as NumPy is outside the policy namespace. Return diagnostics as data. The exact builtin list is `SAFE_BUILTINS` in the [sandbox implementation](src/sira/sandbox.py).

## 4. Satisfy the requested entry point

- **Exploration** uses `run_probe(mcp)`. Return a small dictionary of measured facts. Stay within the prompt's call budget. The canonical probe runtime mounts an empty skills namespace.
- **Synthesis and repair** use `run_policy(mcp, params)`. Read the objective from `params["instruction"]`. Return a JSON-serializable dictionary with `status` set to `completed`, `paused_for_operator` or `failed`, and a factual `summary`. Follow the requested fenced-Python response format. The independent verifier decides whether the task passed.
- **Skill composition** uses the current mount. An EKB entry labelled `ADVISORY_SIM_PRIOR` supplies background evidence. Only an active, compatible skill can execute. The runtime checks the frozen source and uses the caller's governed proxy for nested calls. An empty `skills.list_available()` is valid.
- **Uncertain command outcomes** require the original command ID. If a non-idempotent write returns `unknown`, query its status using the advertised reconciliation tool and that ID. If the outcome remains unknown, stop further actuation and report the uncertainty. A successful submission or a successful status query alone does not establish task completion.

The AST preflight catches problems such as undeclared MCP methods and some invalid reads from closed output schemas. Runtime checks, local robot interlocks and independent verification still apply after preflight. [Universal response contract](src/sira/universal_prompt.py) · [Governed runtime](src/sira/governed_runtime.py) · [Skill compatibility](src/sira/knowledge_base.py)

## 5. Diagnose discovery and turn failures into regressions

From the repository root, an engineer can print every exported `robo` signature for this checkout with the following command. This runs in the development shell, outside generated code.

```sh
PYTHONPATH=src python - <<'PY'
from inspect import signature
from sira.robo_std import ROBO_SANDBOX_NAMESPACE

for group_name in dir(ROBO_SANDBOX_NAMESPACE):
    group = getattr(ROBO_SANDBOX_NAMESPACE, group_name)
    for name in dir(group):
        print(f"robo.{group_name}.{name}{signature(getattr(group, name))}")
PY
```

For a development run, start with its workspace's `traces/llm_calls.jsonl`. Select the record for the failing `origin` and iteration. Compare its `prompt`, `extracted_source` and `extracted_sha256` with preflight diagnostics and the execution record. The canonical AST-fix prompt includes the violations, live MCP schemas, `ROBO_STD_API_SUMMARY`, and the rejected draft. Inspect the actual retry record when diagnosing a repeated error. [Trace writer and prompt builders](src/sira/evolution_engine.py)

| First observed mismatch | Regression to keep |
| --- | --- |
| The producer advertises a capability, but the model receives a missing or incorrect schema | Compare the producer contract, policy-visible catalog and rendered prompt on a development fixture. Include a harness-only tool that must stay hidden. |
| The model follows a displayed helper signature and the sandbox rejects its arguments | Compare the advertised call with the exported function signature and execute the documented form in the sandbox. Check the repair prompt if the failure recurs there. |
| The EKB describes a skill that the policy cannot invoke | Capture its compatibility status, current contract digest, evidence tier and mounted names. Exercise both a compatible and an incompatible mount. |
| Available interfaces satisfy their contracts and the generated behavior still fails | Preserve the independent verdict and failing development trace. Exercise the engine's repair and verification on a fresh development variation. Keep the expected outcome independent of the generated source text. |

Record the first divergence and its evidence tier. Add confirmed benchmark-derived defects to the runnable regression catalog. Keep held-out traces quarantined and use an independent development reproduction. The benchmark session records the result. The engine generates the next candidate. [Failure handoff rules](AGENTS.md#41-benchmark-failure-and-engine-iteration) · [Incident regression catalog and replay commands](tests/fixtures/benchmark-regressions/README.md)
