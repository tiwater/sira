# Sweep blocks pickup diagnosis

On standard layout 0, the left gripper closed and the arm moved away while the brush remained on the table. Switching to native 50-step ACT chunks changed arm motion and displaced the dustpan. Neither replay picked up the brush or moved any of the three cubes. Both ran the full 1,000 steps and scored zero. [Head camera comparison](paired-frames.jpg)

| Measurement | Temporal aggregation (original) | Native 50-step chunks |
| --- | ---: | ---: |
| Native Score / 100 | 0 | 0 |
| Maximum brush origin rise over frame 0 (mm) | 0.0211 | 0 |
| Maximum brush origin displacement (mm) | 17.08 | 0 |
| Maximum dustpan origin displacement (mm) | 0 | 46.04 |
| First left close command at or below 0.30 (step) | 48 | 43 |
| Fifth consecutive post-close RGB match in the pickup area (frame) | 88 | 90 |

**Scope and ownership.** These are two diagnostic simulator replays on a previously examined layout. They carry zero additional weight in the 20-layout comparison. RoboDojo produced RGB, robot state and native scoring. XPolicyLab ACT proposed actions, the frozen TRAX program limited arm displacement, and the native joint executor applied the targets. Both runs used the same checkpoint, policy digest, scene asset, seed, budget and initial tool and cube poses. The experimental switch changed ACT's query cadence and action selection together. The baseline queries every step and aggregates overlapping predictions. The second run queries every 50 steps and advances through that chunk. [Run identity](provenance.json)

**How the measurements were obtained.** An observer in the evaluation client sampled immediately before the first command and after each native action. The trace records rigid-object origins and quaternions from the layout manager, real arm link6 poses and prismatic finger-joint positions from the robot manager, and the issued joint/gripper targets. Only the observer wrote these measurements. The policy server continued receiving its standard native observations. The task's gripper state field is populated from the previous control, while the observer read the actual joint positions separately. Maximum rise uses the largest sampled difference in origin height from frame 0; maximum displacement uses the largest sampled Euclidean distance from that frame. Each archive contains the native result, the 1,001 timestamp-ordered samples indexed by simulator step and the three full native camera recordings. [Original run](aggregated/rollout.zip) · [Chunked run](chunked/rollout.zip)

**RGB-only object visibility review.** A reviewer selected the brush-head patch on the initial head-camera image, with top-left pixel (187, 138), width 48 and height 34. Following the first left close command at or below 0.30, the offline check searches within 16 pixels of the initial patch for a normalized grayscale correlation of at least 0.90 in five consecutive frames. Parameters were selected on the original replay and applied unchanged to the second replay. A match means the brush-head appearance is still visible near the original site. Occlusion or a missing match leaves the pickup outcome unknown. Tool motion and actual finger state were used separately for the post-run diagnosis. This detector has only been exercised on two failed trials of the same camera and layout. Successful lifts and other scenes are needed to measure false alarms before using it in policy execution.

Replay the check from the repository root with Python and OpenCV installed.

```sh
python -m benchmarks.robodojo_trax.pickup_review experiments/robodojo-act-tracking/pickup-diagnosis/aggregated/rollout.zip --roi 187 138 48 34
python -m benchmarks.robodojo_trax.pickup_review experiments/robodojo-act-tracking/pickup-diagnosis/chunked/rollout.zip --roi 187 138 48 34
```
