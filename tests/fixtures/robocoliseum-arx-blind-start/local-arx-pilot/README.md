# Local ARX simulation pilot

Genie Sim produces the images, joint and gripper readbacks, task instructions, physics and native result. The local vision-language model proposes a right-arm joint increment and a gripper opening from three RGB views and the supplied instruction. SIRA's Python policy sandbox bounds these values. The experimental CoRobot endpoint translates the output into simulator action chunks. This pilot does not implement the production MCP execution or recovery path.

The endpoint accepts only the simulator tags `arx_sim` and `arx_gripper`. The first six joint values and the first gripper channel belong to the passive left side. The right side accepts six absolute targets in radians and a gripper value from 0 (closed) to −3.5 (open). The policy uses a normalized opening internally. No Cartesian command is exposed. Genie Sim owns the flange readbacks in `states.end_pose`. Its ARX URDF owns the fixed transforms from the left and right flanges to their respective gripper centers. The pilot can compose these transforms with a reported flange pose to describe the robot in `base_link`. The resulting centers are kinematic estimates. Genie Sim owns contact and task outcomes. EvidenceScene owns any scene observations it supplies. The transport keeps one episode in a fresh output directory. After disconnect or partial execution the process must stop and retain the trace.

The known-layout probe requests a small positive change on right joint 1 and a partial right-gripper closure, reads both back, and returns toward the measured starting values. The blind condition has a budget of 12 model calls. Each accepted command ramps the right joints across 18 waypoints. A final hold signals the local end of the attempt. Instances 0 and 1 were selected for the probe and blind condition respectively. The model receives no native scoring feedback. This is a single-case diagnostic under a fixed local budget.

## Running the pilot

Mount an empty run directory into the official Genie Sim 6.2 environment and make the SIRA source importable there. Run `serve_episode.py probe RUN_DIR` inside that environment, and pass the loopback port written to `RUN_DIR/port` to the official client with `--infer-host`. Run the task named above with `--benchmark.instance_ids=0 --benchmark.num_episode=1 --app.headless=true` and a fresh benchmark output directory.

For the blind case use a second empty directory shared between the GPU model worker and the simulator. Start `local_model.py CHECKPOINT_DIR RUN_DIR` with PyTorch, Transformers and Pillow. Once `model-loaded` exists, start the simulator endpoint in `blind` mode and use instance 1. The result files include the official score, model responses, measured joint state and commanded targets. The calibration probe's final notification error and the adapter versions used for both conditions are recorded in `results-20261205/run.json`.

## ARX-One tool frames

The endpoint reads `app/robot_cfg/arx/arx.urdf` from the importable `geniesim_benchmark` package. A separate host can supply the matching simulator asset with `--urdf PATH`. The description reader uses NumPy and SciPy. Each run with a description writes `robot-description.json` with the URDF SHA-256 and both fixed flange-to-center transforms. Each model observation and terminal snapshot retains the native `end_pose` and adds `gripper_center_pose` in `base_link`, with positions in metres and quaternions in xyzw order. A missing flange produces a null center for that hand. With neither an installed simulator package nor an explicit URDF, the pilot emits a null `gripper_center_pose`. A malformed or missing configured asset stops startup.

The [archived Astra 6.2 simulation](../paired-cli/results-20261205/astra62/model-calls.json) has 12 paired readbacks. For each hand at each turn, we compared flange-derived centers with forward kinematics from the six recorded joint angles through the complete URDF chain. Across 24 poses the maximum discrepancies were 5.5e-9 m and 4.5e-14 degrees. Both calculations use the same robot description. This replay checks frame composition, handedness and joint ordering. Cup motion, grasp success and physical accuracy require separate evidence.

To reproduce the check, set `GENIESIM_ARX_URDF` to the ARX URDF from Genie Sim commit `4b0790ead644863c380e7b9e2c1ea25b2a57087e` and run `python -m pytest -q tests/test_geniesim_arx_description.py` at the SIRA repository root.

## Scene asset correction

The original probe and Qwen run used a container that exposed the task assets only through the Python package path. The authored scene loads the table, cup and rack through absolute USD payloads under `/geniesim_assets`. The original head image shows the wall and floor. Retain these runs for transport and command diagnostics only. Exclude the task scores from model capability comparisons. The paired CLI pilot records the corrected asset mount.
