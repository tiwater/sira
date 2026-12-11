# Matched CLI pilot on ARX

The two conditions run the same public Genie Sim hanging-cup task on instance 3, seed 1, with one fresh simulator reset per condition. The earlier ARX adapter owns the wire representation, Genie Sim owns observations, actuation and scoring, and the SIRA sandbox bounds the right-arm proposal. Both models receive the earlier pilot's prompt and the same observation fields. Each sees only its own rollout history. The three current JPEGs are decoded at native resolution and placed in a lossless PNG grid in head, left wrist and right wrist order. The fourth tile is blank.

Codex receives the grid as an image attachment with model `gpt-6-astra` and high reasoning effort. Antigravity selects `gemini-4-carbon-high` in a fresh `agy acp` session and receives the same PNG grid as an image attachment. The agy client may convert uploaded PNGs to JPEG and reopen its own uploaded image. The worker checks any tool reads against the supplied observation before accepting an action. A separate synthetic image with known text checked each CLI's vision path before running either simulator episode.

Each agent gets up to 12 decisions plus a final hold. Each chunk contains 18 native waypoints. The simulator pauses physics during inference. Astra used CLI, adapter and native deadlines of 210, 235 and 245 seconds. After two Carbon timeouts before any dispatch, the retry used 900, 925 and 940 seconds. These are local wall-clock budgets. The number of decisions and the simulated time per action are identical. Native rollouts provide simulator evidence.

## Observed outcomes on layout 3

| Model | Returned actions | Time per returned action | Native outcome |
| --- | ---: | ---: | --- |
| Astra high | 12 | 19–39 s | Pickup 0, hang 0, E2E 0. All twelve commanded a fully open gripper. A final hold accounts for the thirteenth dispatch. |
| Carbon high | 7 | 7.0–11.2 min | Invalid. The eighth CLI call timed out at 900 s. Action seven commanded closure, with 19.3% opening on readback. At termination the evaluator measured a 1.1 mm change in cup height against its greater-than-20 mm lift criterion. |

The adapter attempted to read `delta_rad` from the worker's timeout record. This masked the timeout in the native error message. Both the worker error and native result are preserved. Only Astra has a valid end-to-end score. The two independent simulator resets produced slightly different RGB frames. These runs exercise the pilot joint controller and provide one public layout of evidence for deciding whether to invest in a submission.

[Comparison](results-20261205/comparison.json) · [Astra actions](results-20261205/astra/model-calls.json) · [Carbon actions and timeout](results-20261205/carbon/model-calls.json) · [Carbon pickup diagnostic](results-20261205/carbon/pickup-diagnostic.txt)

The [GPT-6.2 Astra high follow-up](results-20261205/astra62/summary.json) used the original joint-increment interface on an independent reset of layout 3. It returned all 12 decisions (15.8 s mean), first commanded closure at decision four, reopened at seven and commanded closure again at ten. Native pickup, hang and end-to-end scores were zero.

## Carbon output monitoring

For new local Carbon runs, each nonempty ACP thought or answer text delta resets a 300-second inactivity timer. The per-turn `progress.json` holds the elapsed time and cumulative chunk and character counts. Empty updates, usage notifications, and process liveness leave the timer alone. A full ACP turn must end with a final answer before the worker parses an action. A stalled worker produces an explicit error that the simulator adapter propagates.

Use `ARX_CARBON_IDLE_SECONDS` on the model worker to adjust the inactivity window. Start the local simulator adapter with `serve_episode.py blind RUN_DIR --response-idle-seconds 325` for the default 300-second worker window. The adapter extends its own wait when the chunk count advances. For the pinned local Genie Sim checkout, apply [the opt-in receive patch](geniesim-local-recv.patch) using `git apply` and set `GENIESIM_INFER_RECV_TIMEOUT_SEC=none` in the native benchmark process. The adapter then owns the inactivity deadline while the native client waits on its single outstanding request. Disconnected transports still surface errors. These settings apply to the local simulator. A hosted evaluation may enforce its own deadline.

The [eighth-decision replay](diagnostics/carbon-turn-08-progress.json) preserves the last logged event of the interrupted native call and the outcome of a new model session with the same recorded observation and seven prior actions. The new call returned an action after 609.8 seconds and 55 nonempty content chunks. No command was dispatched during replay.

## Running a condition

Start the ARX pilot endpoint in blind mode in the simulator environment with a fresh output directory shared with the host. Mount the task asset directory read-only at both the importable package path and the authored USD path `/geniesim_assets`. Verify every absolute asset reference in the selected scene resolves inside the container before starting. Use its port with the official task `arxone_crsemb_hang_cups_on_cup_tree`. Pass `--benchmark.instance_ids=3`, `--benchmark.num_episode=1`, `--benchmark.pause_physics_during_inference=true` and `--app.headless=true`, with the timing settings for the selected condition. For new RoboColiseum pilot runs, `python cli_worker.py RUN_DIR` selects GPT-6.2 Astra with high reasoning effort. The explicit model selectors are `astra62` (GPT-6.2 Astra), `astra` (the original GPT-6 Astra baseline) and `carbon`, placed before `RUN_DIR`. The host runner needs Pillow and an authenticated CLI. A `stop-model` file in the output directory ends a waiting worker after an early native termination.

## Excluded attempts

The first layout-2 launch had unresolved USD payload paths and lacked a visible table, cup and rack. The original Qwen episode used the same incomplete mount. The corrected pair uses a new public layout and verifies the three payload paths before starting. See [the excluded layout record](excluded-asset-mount/reason.json).

On the corrected layout, the first Carbon print-mode invocation opened the image and exceeded 210 seconds before returning an action. The native evaluator recorded zero dispatches and one invalid attempt. A recorded-image probe subsequently verified the agy ACP transport. During the new reset, an initial ACP request was interrupted before any dispatch to support agy's readback of its own uploaded image. The replacement process also exceeded 210 seconds without a dispatch. The 900-second run starts from a fresh reset with an empty history. Both 210-second timeouts are recorded independently. See [the ACP timeout receipt](diagnostics/carbon-acp-timeout/native.json). See [the native invalid-attempt record](diagnostics/first-carbon-timeout/native.json).

## Season II Agent comparison target

The acceptance criterion is a SIRA result on the official Season II Agent overall leaderboard strictly above Auriga at the time of comparison. On 6 December 2026 Auriga ranked first at 0.4231433333333333. The [reference snapshot](results-20261206/comparison-target.json) includes all four component scores and the organizer's standalone Astra 6.2 result. Local public-layout episodes are development evidence.

On layout 3 the [tool-frame condition](results-20261206/astra62-tool-frames/summary.json) returned all 12 decisions. The right center rose 17.1 cm after the first closure. Native pickup and hang both scored zero. A separate fresh reset replayed the original Astra 6.2 baseline proposals with synchronized RGB-D capture. At its first closure the head and right-wrist depth samples placed the visible handle 11.3 and 11.7 cm below the gripper center in base_link. The handle samples were manually identified offline. The robot received no annotated coordinates. EvidenceScene's fixed-head tracker returned a cup estimate in the first lift interval and lost the cup in the next frame. The measured height gap and the unknown tracking outcome exercise different parts of the grasp check. [Camera views](results-20261206/astra62-baseline-rgbd-replay/before-first-close.jpg) · [Per-frame measurements](results-20261206/astra62-baseline-rgbd-replay/sensor-check.json)
