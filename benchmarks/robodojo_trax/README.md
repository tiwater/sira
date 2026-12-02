# RoboDojo ACT tracking experiment

RoboDojo produces three RGB views, observed ARX X5 joint positions, physics transitions and scores. The published XPolicyLab ACT sweep_blocks checkpoint owns the visual encoding and proposes absolute joint/gripper targets. The frozen TRAX program consumes those proposals and observed joint angles. XPolicyLab applies the resulting target through the simulator's existing joint executor. The adapter reads no task objects, contact state, layout files or scores. This is a simulator-only experiment.

The preselected intervention reduces excess tracking error during large joint movements, preserving each arm's proposed direction. The largest target displacement per arm is limited to 0.12 radians per observation. This is a pilot parameter, chosen before evaluation, and has no hardware approval. Grippers keep their proposed commands. The matched control uses the unmodified upstream ACT model with the same weights and temporal aggregation. Report task score and full success for both arms, the number of changed proposals and the frozen policy digest.

Install this directory as XPolicyLab/policy/trax_sweep inside the pinned benchmark environment. Copy ACT/deploy.yml to trax_sweep/deploy.yml and change policy_name to trax_sweep. Put the TRAX package on the policy server's Python path. The native episode and observation transport are shared with ACT.

### TRAX-controlled review of recorded simulator failures

RoboDojo owns the native score and observer trace in each rollout archive. TRAX reads the trace locally and computes measurements. It calls Codex CLI with gpt-6-astra at medium effort to select measurements, then supplies the selected values, native scores and baseline policy for a diagnosis and a candidate. The worker receives no raw trace or camera recording. TRAX records both requests and responses, checks the candidate against its sandbox AST rules and writes an unapproved draft for a subsequent simulator trial. The review command operates on recordings and earns no new benchmark trials.

From the repository root, use a fresh output directory for each review. A failed call leaves its journal in that directory.

```sh
trax review-robodojo \
  experiments/robodojo-act-tracking/pickup-diagnosis/aggregated/rollout.zip \
  experiments/robodojo-act-tracking/pickup-diagnosis/chunked/rollout.zip \
  --policy benchmarks/robodojo_trax/frozen_policy.py \
  --output workspace/robodojo-review
```

### Fresh-plan ablation

The published ACT implementation can either average overlapping plans or take a target from its most recent plan. The frozen TRAX experiment asks whether executing the first target from each fresh observation improves performance. Query cadence stays at one model call per control tick. The RGB encoder, weights, action space, frozen tracking policy, joint executor and task scorer are shared with the baseline. No object state from the scorer enters either arm.

The experiment design and rationale are in `experiments/robodojo-act-tracking/replanning/design.json`. The design was generated through `python -m trax.chunk_planning --chunk-size 50 --output design.json` before candidate evaluation. Use that frozen file to reproduce the comparison. With the pinned simulator environment active, run:

```sh
python benchmarks/robodojo_trax/evaluate_replanning.py \
  --root "$ROBODOJO_ROOT" --checkpoint "$ACT_CHECKPOINT" \
  --design experiments/robodojo-act-tracking/replanning/design.json \
  --reference experiments/robodojo-act-tracking/esi-sweep-reference.json \
  --output workspace/robodojo-replanning
```

The runner checks the twenty layout hashes, checkpoint and normalization, installs the adapter under a unique simulator policy name, and collects each native split. Each split records the client exit status and requires the server to have logged the expected design digest. The policy server requires the TRAX package on its Python path. On headless hosts, activate the host's Vulkan environment before launching the runner.

### Online simulator pilot

The pilot uses the native client to obtain the task instruction, three camera views, and reported joint state. ACT owns the fresh and temporally averaged absolute joint proposals. At each review TRAX sends selected RGB pixels, the instruction, numeric joints, and those two proposals to Codex CLI with Astra medium. The scene geometry, reward, and native verifier stay outside the model request. Reported gripper channels represent prior controls.

The worker selects one proposal mode and a review interval of 10, 25, 50, or 100 control steps. ACT queries every step in either mode. TRAX validates that the reply refers to the pending packet digest, validates the choice, and runs the frozen joint limiter before passing a target to the native simulator executor. The pilot permits twelve reviews per episode and holds the last mode for any remaining steps. A missing or invalid reply ends the trial before the dependent command. A simulator reset starts a fresh review history. Each native request has a unique nonce and the controller reuses a persisted reply for any retransmission of that packet.

Run the evaluation command above with `--online-pilot /path/to/unique-mailbox` in a separately prepared simulator environment. This mode runs one standard development layout. On the controller machine, run the following command with an explicitly authorized Colab session and its matching remote mailbox path. The local archive contains simulator pixels and should be handled accordingly.

```sh
python -m benchmarks.robodojo_trax.serve_reviews --session "$PILOT_SESSION" \
  --mailbox "$REMOTE_MAILBOX" --output workspace/online-reviews
```

The online pilot and the twenty-layout ablation have separate native reports. Count only the latter toward the formal comparison.

For the matched development repeat, add `--include-action-contract` on the controller and use new mailbox and output directories. This adds the native action units and opening convention to the prompt and asks the reviewer to compare both targets to the observed state. Each episode still has at most twelve reviews and selects between the same two native proposals under the same limiter. Different model choices change subsequent observations, so packet-by-packet agreement is not a paired outcome after the trajectories diverge.

For a matched temporal-observation condition, add `--compare-views` on the controller with a fresh mailbox and output directory. The simulator client owns review order and identifies the preceding review packet in each new packet. TRAX retrieves that exact packet from its local archive and gives the worker the earlier and current camera views. The first review has current views only. The worker records a visible change (or uncertainty) and an observable prerequisite before selecting an ACT mode. The review log links the prior prediction to this assessment. These are worker interpretations of simulator images. Episode success still comes from the native scorer.

### Frozen π0.5 controller

For the shared-host experiment, RoboDojo owns observations, execution receipts, bounded corrections and the native score. The identified OpenPI service owns the proposed joint chunk. TRAX schedules each review through the workstation Codex CLI. The controller uses the pinned ESI client protocol through authenticated loopback forwards. Use a fresh output directory and start freshly seeded policy and simulator services for each independent controller arm.

### Native EEF carry review and settling recovery

RoboDojo supplies the wrist RGB, normalized finger opening, measured wrist poses, tick identities and per-step execution acknowledgements. TRAX evaluates this information before requesting another waypoint. The native host owns motion planning, execution, collision checks and completion receipts. Both experimental options default to zero.

* With `--waypoints PATH --carry-reviews 1`, a measured lift of 5 cm during a continuous acknowledged closure arms a wrist check. A positive-to-zero opening transition on the same arm triggers one comparison of the earlier and current wrist images. The local controller sends only the montage and instruction using `GEMINI_API_KEY` or an interactive credential prompt. A maintained grasp resumes the nominal controller. A loss, ambiguous reply, expired five-second decision deadline or exhausted review budget requests handoff and ends development dispatch. The before-and-after ticks, image digest, choice and latency are recorded. An external operator must accept control and verify handback.
* With `--waypoints PATH --settling-checks 1`, a native finger stability timeout can request one new bounded EEF hold. Reconciliation checks the request and tick identities, complete acknowledgements, consecutive finger samples, unchanged grip setpoints and current wrist poses within the host's original arrival tolerances. The new request keeps both acknowledged grip setpoints and reached wrist targets. The host applies its normal per-command step budget and finger-stability checks, and the controller advances the waypoint only if the host confirms completion. A second timeout on the hold yields dispatch. A successful hold confirms settling only.
* Native outcome records count read-only decision calls separately from deterministic settling checks. An armed assisted policy is ineligible for the paired unassisted release gate. The original native episode horizon applies to all physical simulation steps, including recovery. These are simulator host contracts.

The opt-in development flag `--wrist-reference PATH` updates the first grasp once. Compile its training image, wrist-camera calibration, and grasp point with `python -m benchmarks.robodojo_trax.wrist_refinement DEMO PLAN HEAD_REFERENCE OUTPUT`. Use it alongside `--waypoints` and reset-time `--grasp-reference`. At the acknowledged open approach apex, TRAX projects a matched wrist pixel onto the demonstrated grasp plane using the observed link6 pose. The development gates require an appearance score of at least 0.8 and a correction within 5 cm. These limits were chosen after inspecting a development layout. The native host verifies subsequent motion. Object retention still requires observation after lift. The separate `--observe-before-approach` ablation defers the first head-image registration until the demonstrated open apex.

With `--align-before-descent`, reset-time translation and optional yaw reach their full value at the demonstrated open apex and stay fixed during descent to the first closure. The subsequent fade to the next grip event is unchanged. This tests approach geometry with the same reset image, grasp target, host capabilities, and episode budget.

With `--pace-from-demo`, the EEF controller derives each segment's requested duration from the elapsed host ticks and the demonstrated interval. A split waypoint shares the remaining duration across its outstanding motion. The adapter checks the training and host rates (25 Hz), limits requests to the host's one-to-five-tick range, and leaves trajectory expansion and arrival verification to the host. The default controller requests one tick.

The offline `reach_retrieval` module ranks appearance-matched first grasps by the demonstrated arm's proximity to the match in the reset image, then by the required image displacement. Its inputs are a demonstration library, a public reset observation directory, the frozen head-camera reference, and the host URDF. The resulting ranking supplies candidates for semantic review. Pixel distance alone cannot establish kinematic reach or collision clearance.

The offline `reach_preview` command takes a training plan, its grasp reference, a public reset observation directory, the X5 robot asset directory, and a new output path. It compares four combinations of translation, optional yaw and alignment timing through first closure. It uses the pinned RoboDojo robot-only solver and self-collision geometry. Every preview runs without actuation. A pass is a candidate for a fresh native episode. The native host still checks both arms, motion and measured arrival.

For a simulator stage regression, run `python -m benchmarks.robodojo_trax.stage_review DEMO NATIVE_DIR ARM OUTPUT_DIR`. The offline TRAX teacher compares overhead and active-wrist images from the training and replay stages. The record preserves both image hashes, selected frames and ticks, the prompt, and separate lift and release judgments. The stage requires an acknowledged closure and subsequent 5 cm rise. A model judgment cannot authorize actuation or establish an official task score.

With `--align-grasp-orientation --rotate-approach`, the grasp-centered variant rotates the wrist path about the registered grasp as well as rotating the wrist pose. It reaches the same closure target as wrist-only orientation registration. Both variants restore the original path by the next grip event.

The development option `--object-reference` consumes a reset reference built from a hash-verified training episode by `python -m benchmarks.robodojo_trax.object_registration DEMO PLAN OUTPUT`. Use it with `--grasp-reference`. At reset, the policy segments the foreground near the proposed grasp, rectifies it on the training grasp plane, and transfers the grasp according to the object's long axis and end-to-end contrast. Incomplete foreground, weak contrast and inconsistent silhouettes yield before motion. The recorded-data experiment also supplies detector boxes to evaluate how often the correct object part is recovered.

The native simulator short-motion host accepts a normalized `gripper_opening` in addition to binary intent. In the pinned GPT-only client a dispatch with both binary intents open forwards these normalized values to the short-segment executor. A dispatch containing a closed intent instead enters the host's discrete closure and settling protocol. For the pre-closure aperture ablation the training file owns the recorded openings, TRAX supplies only the open-approach setpoints, and the host retains closure timing, ACKs, motion checks, and stability checks.

The stock GPT-only client maps every closed EEF target to a new discrete close intent, including closed-to-closed carry waypoints. The native short-motion RPC also supports the explicit keep intent and retains the supplied opening setpoint. TRAX can test this second contract in a separate simulator ablation. The host owns issued joint actions, ACKs, IK, self-collision checks, measured arrival and fresh closure settling. The experimental client may preserve an acknowledged zero gripper setpoint only after verified arrival on the immediately preceding dispatch. The native host continues to settle every new closure. This adapter changes gripper-event semantics and requires a separate comparator.

Use `python -m benchmarks.robodojo_trax.stage_contract TRAINING_SHEET PLAN OUTPUT` to draft an offline review criterion from the training image and task instruction. Pass that record as `--contract` to `stage_review` to use the same object, landmark and release relation across replays. The controller checks the reference image hash before a review call. These image judgments support regression triage; the native evaluator owns task success.

For the development handover ablation, compile a free-hand acquisition reference with `python -m benchmarks.robodojo_trax.regrasp_phase DEMO PLAN URDF --source-box X0 Y0 X1 Y1 --freeze-reference OUTPUT.npz`. The box is a training-reset annotation. The compiler binds it to the demonstration digest and the projected finger anchor at the subsequent closure. Use `--acquisition-reference OUTPUT.npz` on the waypoint runner. After the free hand reaches its highest open waypoint between release and reacquisition, TRAX checks the host receipt, reads the current head image and attempts translation-only correspondence. It moves the free hand at the open height before descending and restores the original path by the next grip event. The held peer retains its frozen targets. Weak or ambiguous evidence ends dispatch. The peak of 0.60, required margin of 0.10 and maximum 0.35 m translation are development parameters. This diagnostic uses a training-height prior. Contact and retention require separate verification.

For the joint-execution comparison, RoboDojo supplies acknowledged 14-channel joint/gripper targets, observed joints and the native FK and chunk-step services. TRAX freezes a contiguous prefix from a VLA-free development replay, selects the released executor configuration, and binds each dispatched chunk to the episode and current tick. The native host owns all actuation, ACKs and scoring. The prescribed stage endpoint returns control for inspection. These simulator mechanism trials use development resets and have no official task denominator.

The full-skill development comparator freezes task demonstrations with `python -m benchmarks.robodojo_trax.demo_bank TASK BANK_DIR DEMO...`. The bank contains reset RGB descriptors and recorded joint/gripper commands. Run `python -m benchmarks.robodojo_trax.joint_prefix run BANK_DIR esi-v2 OUTPUT --port PORT --layout LAYOUT --bank-mode nearest`. The fixed comparator uses `--bank-mode first`. The nearest controller compares fresh head RGB to training resets after subtracting their shared background. The controller owns skill selection, and the native simulator owns FK, execution and scoring.

Both variants send the chosen skill once. When the native horizon extends past the skill, the benchmark keeps its last acknowledged setpoint only while both hands are observed open and both arms are observed within 0.05 radians of a near-reset final command. It records each stationary chunk separately. Failure to verify rest ends the run incomplete. No operator service is attached. The active skill and stationary tick counts and the native score can be recovered with `python -m benchmarks.robodojo_trax.full_skill_report CONTROLLER_DIR SIMULATOR_DIR`.

### Task-agnostic MCP embodiment for `TraxAgentEngine`

`benchmarks/robodojo_trax/mcp_embodiment.py` wraps the native RoboDojo Dual ARX X5 + RGB session as a standard MCP JSON-RPC 2.0 server (`MCPServer`) so unmodified `TraxAgentEngine` (`src/trax/agent_engine.py`) can explore, compile, journal, and execute Python skills (`def run_policy(mcp, params):`) without task-specific scripts or demonstration trajectories.

Ownership and capability boundaries follow `docs/architecture.md` §4:
* **Perception owner (`CalibratedVisionOwner`)**: Uses camera calibration from `RoboDojo/env_cfg/camera/` + `X5A.urdf`, local open-vocabulary detection (`LocalDetector`), and GrabCut foreground contours (with projected robot links excluded) to project 2D detections and part queries onto `z = table_z_m + plane_z_offset_m`. Reads no scene layout files, `scene_query`, PhysX contact truth, object meshes, or task reward code.
* **Policy & governance (`TraxAgentEngine` + `GovernedMCPProxy`)**: Discovers MCP tools dynamically, runs AST-sandboxed probes and compiled policies, journals non-idempotent intents in SQLite WAL before dispatch, reconciles unknown receipts via `query_command_status`, and versions promoted skills in `ExecutableKnowledgeBase`.
* **Host actuation (`RoboDojoBimanualMCPHost`)**: Validates `ArmFK` IK, joint bounds, `RobotSelfCollision`, and inter-arm sphere clearance before issuing any `chunk_step` (`joint_fk_rdp_significant_gripper_v2` with dense gripper transitions), returning `limit_refusal` on infeasible motions with zero physics steps. `verify_task` finalizes development episodes before reading `evaluation_outcome.json` and is omitted during published-panel single-episode runs.
