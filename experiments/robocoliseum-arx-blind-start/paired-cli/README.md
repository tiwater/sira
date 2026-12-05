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

## Running a condition

Start the ARX pilot endpoint in blind mode in the simulator environment with a fresh output directory shared with the host. Mount the task asset directory read-only at both the importable package path and the authored USD path `/geniesim_assets`. Verify every absolute asset reference in the selected scene resolves inside the container before starting. Use its port with the official task `arxone_crsemb_hang_cups_on_cup_tree`. Pass `--benchmark.instance_ids=3`, `--benchmark.num_episode=1`, `--benchmark.pause_physics_during_inference=true` and `--app.headless=true`, and configure the timeouts above. Run `python cli_worker.py astra RUN_DIR` or `ARX_CLI_TIMEOUT_SECONDS=900 python cli_worker.py carbon RUN_DIR` on the host. The host runner needs Pillow and an authenticated CLI. A `stop-model` file in the output directory ends a waiting worker after an early native termination.

## Excluded attempts

The first layout-2 launch had unresolved USD payload paths and lacked a visible table, cup and rack. The original Qwen episode used the same incomplete mount. The corrected pair uses a new public layout and verifies the three payload paths before starting. See [the excluded layout record](excluded-asset-mount/reason.json).

On the corrected layout, the first Carbon print-mode invocation opened the image and exceeded 210 seconds before returning an action. The native evaluator recorded zero dispatches and one invalid attempt. A recorded-image probe subsequently verified the agy ACP transport. During the new reset, an initial ACP request was interrupted before any dispatch to support agy's readback of its own uploaded image. The replacement process also exceeded 210 seconds without a dispatch. The 900-second run starts from a fresh reset with an empty history. Both 210-second timeouts are recorded independently. See [the ACP timeout receipt](diagnostics/carbon-acp-timeout/native.json). See [the native invalid-attempt record](diagnostics/first-carbon-timeout/native.json).
