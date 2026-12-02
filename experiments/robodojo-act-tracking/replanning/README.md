# TRAX replanning on RoboDojo Sweep blocks

## Formal twenty-layout comparison

| Controller | Standard successes | Random successes | Total successes | Mean native Score / 100 |
| --- | ---: | ---: | ---: | ---: |
| ACT + frozen TRAX, temporally averaged baseline | 0/10 | 0/10 | 0/20 | 0.00 |
| ACT + frozen TRAX, newest plan every step | 0/10 | 0/10 | 0/20 | 0.00 |
| ESI hybrid controller, author-reported | Unpublished | Unpublished | 2/20 | 10.00 |

The new arm trails ESI by 10 percentage points in completion and 10.00 native score points. The runner checked the checkpoint, normalization and twenty layout hashes and checked the running policy server's frozen design identity. It used one Colab L4, seed 0 and a 1,000-step budget per layout. The original baseline ran on a T4. The two TRAX arms share the ACT checkpoint and frozen joint limiter. The newer arm queries every tick and executes the first target of the newest chunk. The original arm queries every tick and averages overlapping predictions. The ESI aggregate used its authors' hybrid controller and a different learned policy. Its per-layout winners are unavailable. This comparison measures complete systems on Sweep blocks and does not isolate the contribution of the respective frameworks. [Frozen design](design.json) · [Native splits and comparison](formal.json) · [Original baseline](../comparison.json) · [ESI source and case manifest](../esi-sweep-reference.json)

## Live visual planning on the development layout

TRAX ran two separate simulator episodes on standard layout 0 and seed 0. Both used the official ACT checkpoint. At each review, TRAX passed the native instruction, three RGB views, reported arm and gripper channels, and fresh and averaged ACT targets to Astra medium through Codex CLI. The worker selected the proposal mode and time to the next review. TRAX bound each reply to the observation packet, applied the same frozen joint limiter as the baseline and passed the selected target to the native executor. RoboDojo produced the score. The worker had no reward, scene-object pose, or task-specific recovery script.

| Development pilot | Reviews | Steps using newest plan | Steps using averaged plan | Native success | Score / 100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Visual review | 12 | 975 | 25 | 0/1 | 0 |
| Visual review with action contract | 12 | 0 | 1,000 | 0/1 | 0 |

The second prompt added the host action units, the 0-closed to 1-open convention, and an instruction to compare the concrete effects of the proposals. At step 55 the visual-only run selected a left opening of 1.031, which the native host clips to 1.000. The contract run selected 0.170. Both runs started from identical reported joints and the same instruction. Their initial head-camera image hashes differed, and their trajectories diverged as they executed different commands. These are two development trials with a stochastic model. They measure command choice and native outcome in these runs. [Review targets with packet digests](review-targets.csv) · [Visual pilot](online-pilot.json) · [Contract pilot](contract-pilot.json)

Both policies spent all twelve reviews by step 125, then continued in the selected mode through the 1,000-step budget. The two ACT proposals differed on 999 ticks in each trial. The planning interface could switch between those two targets. It had no way to request a third corrective trajectory after an observed failure. Both pilots are excluded from the twenty-layout comparison.

## Native process exits

Both formal split clients and both development clients exited with signal 11 during simulator shutdown after saving their native results. Every expected layout was present in its split. The recovered per-layout records matched the final formal report. The two formal native result files have the same SHA-256 because their ten layout IDs, failure flags and scores serialize identically. They came from separate task directories and policy-server launches. Both dedicated Colab sessions were released after the reports were saved.
