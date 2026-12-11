# Paired repair feedback experiment

Both arms started from the policy retained after eight repair rounds. Each used two offline repair calls with the same model, eight reset scenarios and eight continuous development cycles. Seed 53 had already been inspected and was used only for development in this experiment. Three fresh continuous shift seeds were reserved for evaluation. The physical quality oracle and production actions were identical across arms.

The control used the prior physical-cycle score and clipped failure traces. The revised benchmark counts completions confirmed by the independent verifier and rejects any increase in false completions or loss of verified autonomous output on development. Each repair prompt includes terminal sensor evidence, policy decisions, action outcomes, offline verifier labels and a successful example where available. The simulator host owns the RGB-D observation and actuation APIs. TRAX owns the policy decision. The independent simulator verifier supplies labels to training and scoring only.

Both arms retained the starting policy. The second paired-feedback proposal was also evaluated separately to diagnose its rejection. All 60 fresh cycles per policy used the frozen source. The same source selected by both arms shares one evaluation. This is one training run per arm and simulator evidence only.

| Frozen policy | Verified autonomous | False completions | Operator pauses |
|---|---:|---:|---:|
| Starting policy, retained by both arms | 36 | 17 | 7 |
| Rejected second paired-feedback proposal | 27 | 5 | 28 |

Of the 28 pauses, 15 occurred when the policy could not confirm the fold axes, and 13 when it could not confirm the final packet geometry. A pause is a request for intervention. This benchmark does not model a staffed shift or measure downtime.

[Training decisions and cycle outcomes](results.json) · [Cases delivered to the first repair prompt](development-examples.json) · [Rejected proposal](rejected_second_proposal.py)
