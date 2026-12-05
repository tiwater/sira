# Local ARX simulation pilot

Genie Sim produces the images, joint and gripper readbacks, task instructions, physics and native result. The local vision-language model proposes a right-arm joint increment and a gripper opening from three RGB views and the supplied instruction. SIRA's Python policy sandbox bounds these values. The experimental CoRobot endpoint translates the output into simulator action chunks. This pilot does not implement the production MCP execution or recovery path.

The endpoint accepts only the simulator tags `arx_sim` and `arx_gripper`. The first six joint values and the first gripper channel belong to the passive left side. The right side accepts six absolute targets in radians and a gripper value from 0 (closed) to −3.5 (open). The policy uses a normalized opening internally. No Cartesian command is exposed. An available TCP pose is recorded in its reported frame. An empty pose is preserved. The transport keeps one episode in a fresh output directory. After disconnect or partial execution the process must stop and retain the trace.

The known-layout probe requests a small positive change on right joint 1 and a partial right-gripper closure, reads both back, and returns toward the measured starting values. The blind condition has a budget of 12 model calls. Each accepted command ramps the right joints across 18 waypoints. A final hold signals the local end of the attempt. Instances 0 and 1 were selected for the probe and blind condition respectively. The model receives no native scoring feedback. This is a single-case diagnostic under a fixed local budget.

## Running the pilot

Mount an empty run directory into the official Genie Sim 6.2 environment and make the SIRA source importable there. Run `serve_episode.py probe RUN_DIR` inside that environment, and pass the loopback port written to `RUN_DIR/port` to the official client with `--infer-host`. Run the task named above with `--benchmark.instance_ids=0 --benchmark.num_episode=1 --app.headless=true` and a fresh benchmark output directory.

For the blind case use a second empty directory shared between the GPU model worker and the simulator. Start `local_model.py CHECKPOINT_DIR RUN_DIR` with PyTorch, Transformers and Pillow. Once `model-loaded` exists, start the simulator endpoint in `blind` mode and use instance 1. The result files include the official score, model responses, measured joint state and commanded targets. The calibration probe's final notification error and the adapter versions used for both conditions are recorded in `results-20261205/run.json`.

## Scene asset correction

The original probe and Qwen run used a container that exposed the task assets only through the Python package path. The authored scene loads the table, cup and rack through absolute USD payloads under `/geniesim_assets`. The original head image shows the wall and floor. Retain these runs for transport and command diagnostics only. Exclude the task scores from model capability comparisons. The paired CLI pilot records the corrected asset mount.
