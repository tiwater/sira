# Paired evaluation against RAX

The primary endpoint is the difference in autonomous completion between SIRA with recovery and author-release RAX, averaged equally across private task families. The secondary contrast turns recovery off with the same SIRA skills. A handoff, timeout, execution error or unfinished job contributes zero autonomous completions. An evaluator interruption with unknown outcome must be reconciled and documented before scoring.

## Before task reveal

An independent evaluator keeps entire task families private, checks training and demonstration exposure, verifies the RAX release and dependency identities, and freezes the three system bundles. Each bundle includes prompts, skills, model versions, executor and recovery settings. Archive the RAX revision and evidence that it actually runs. If training exposure or implementation identity cannot be established, record the limitation and withhold the official comparison.

Commit the raw manifest hash independently before release. Its contract hash covers simulator and scorer revisions, observations (including goal images), action interface, wall time, model and action budgets, pricing, and the reset and stopping rules. Record one initial state and seed per case. Disallow development resets, cross-case learning and repeat attempts. Allow within-episode exploration and correction under the shared contract. Balance execution order across methods. The evaluator enforces limits, observes scoring and retains raw traces and all interventions independently of the agent.

## Scoring

Run `python3 -m benchmarks.rax_comparison MANIFEST.json PRECOMMITTED_SHA256 RECEIPTS.jsonl`. The manifest contains `evidence_source` (simulator), `contract_sha256`, a `cases` array of unique `id` and `family` records, and a `systems` object keyed by `trax_replay`, `trax_recovery` and `rax`. Every system specifies `system_sha256`. Both SIRA entries specify the same `skills_sha256`. RAX specifies `implementation` equal to `author_release`.

Each evaluator receipt specifies `arm`, `case`, `manifest_sha256`, `contract_sha256`, `system_sha256`, `outcome`, `wall_s` and `cost_usd`. Allowed outcomes are success, failure, timeout, handoff and error. Include exploration and recovery in cost. Report successful completion latency alongside every terminal count.

The scorer reports family-level differences, paired wins and losses, and descriptive costs and latencies. For a superiority claim, preregister a practically meaningful margin, acceptable cost and latency ceilings, sample size, and a family-level uncertainty procedure before reveal. Require the lower confidence bound to exceed the margin and both operational ceilings to hold. Treat cases within a family as correlated. A small pilot supports descriptive comparisons only. Physical deployments require separate evidence.

## Development experiment: does an independent policy reviewer help?

SIRA can evaluate this question before freezing any entry for the RAX panel. Use simulator development tasks and start both arms from the identical failing policy, skills, observations and initial states. Randomize arm order within each task. Keep separate knowledge stores. Fix the same total model-token, wall-time and simulator-reset budgets. Count reviewer calls and time spent generating probes. Record cases where the budget expires without an accepted candidate.

- **Author only.** Give the author the entire development budget, including an opportunity to critique its own draft.
- **Author plus reviewer.** Give a fresh reviewer the candidate diff, host observation and action contract, and paired passing and failing development traces. Withhold the author's rationale to reduce anchoring. Ask for one concrete counterexample, the evidence that would distinguish it from the author's assumed failure mode, and one previously successful behavior at risk. An “insufficient evidence” response may request one development probe. SIRA dispatches approved simulator checks and returns their observations to the author. The reviewer has no actuation or promotion authority.

For example, a transport policy may assume that a successful initial lift implies the object is still held on arrival. A reviewer can propose two development cases with similar initial lifts and different retention outcomes, then check whether the policy distinguishes them using its permitted observations. The development team can use the outcome to revise a shared skill. Hard-coding case IDs, reset seeds, or layout coordinates does not resolve the assumption.

In the planar MuJoCo pilot, freeze one Astra draft per replicate and share it with both reviewers. Each reviewer first names a falsifiable prediction and selects one of two development probes: additional stationary holds or goal changes. Give the author measured passing and failing examples from that probe. Each proposal is run against the same original development cases and probe cases as the incumbent. Match case IDs and validate outcomes before counting gains and losses.

An edit needs at least one recovered case, zero regressions, and agreement from both agents on its exact fingerprint after they see the measurements. Either agent can challenge it. Feed the objection back into the next round. Both may endorse keeping the incumbent. The original pilot used a two-round limit. New runs capture the global policy-review limit (default five) or the explicit CLI override. A timeout, invalid signoff or unresolved disagreement keeps the incumbent. The call ledger records elapsed time for errors and timeouts. The direct arm's generation time is charged to every arm using that draft.

Commit fresh panel seeds before model calls and reveal them after all selections freeze. The three planar trajectories and evaluation logic are public; new seeds support a within-plant transfer check. Reserve independent private families for claims of task-general improvement. The pilot caps model-call time and dialogue rounds. It does not enforce equal dollar or token expenditure.

Use a failed development case and a previously passing control for an inexpensive screen. Freeze each arm's selected candidate before a separate evaluator runs both on the same fresh task-family panel, under a fixed acceptance rule. Neither agent gets evaluator cases, seeds, traces, or scores during selection. Retire the panel after any result is revealed. A different seed for a known task measures within-task robustness.

Measure autonomous completions, paired gains and regressions, and false completion reports using the independent verifier. Measure calls, resets and elapsed time to the candidate that ultimately qualifies. Include unsuccessful attempts and timeouts. Compare per family. A reviewer earns a place in training if it improves qualification within the same resource budget across fresh families. Replay of a frozen skill requires no reviewer call.

### Planar simulator pilot results

Three independent Astra medium drafts each ran on the same 36 fresh layouts across three related trajectories. All three workflows started from the same draft within each replicate. The figures below describe the 108 draft–layout pairs per workflow.

| Training workflow | Completed | Paired gains / losses vs. direct | Median model time per draft |
| --- | ---: | ---: | ---: |
| Astra direct | 100/108 | — | 15 s |
| Astra with an Astra medium reviewer | 103/108 | 3 / 0 | 215 s |
| Astra with a Carbon low reviewer | 100/108 | 0 / 0 | 261 s |

All three gains came from one draft on the three-station transfer trajectory. The two review dialogues for that draft converged on the same candidate fingerprint. The first proposal in the Carbon dialogue lost three previously passing development cases. Carbon challenged it, and the author revised it. The second proposal recovered four development cases with zero losses. Astra signed that same revision in its own dialogue. Carbon challenged the remaining two failures, so the two-round limit kept the original. Four other review dialogues ended on Astra call timeouts and also kept their originals. Median time includes unsuccessful calls.

This measures coefficient tuning on one planar MuJoCo plant. The result isolates a disagreement about when to accept an improvement. It leaves open whether a reviewer should sign an eligible improvement and separately request another round. That distinction can be tested on a fresh panel with the same time budget. [Protocol and recorded outcomes](../tests/fixtures/rax-comparison/reviewer-transfer-v2/)

### Two versus five rounds on a matched panel

One Carbon dialogue reached the round cap. SIRA replayed the five saved calls with matching role and prompt hashes, charged the recorded call time, then continued with live Astra and Carbon calls. The other five dialogues had already signed or timed out. Both caps were evaluated on 300 new layouts per draft from the same three planar trajectories. New seeds were committed before the continuation.

Carbon challenged round 3 after it recovered three development cases and lost three. Both agents signed in round 4 after the next revision recovered five cases with zero regressions (29/30). The five additional calls took 129 seconds. For this draft the two-round selection passed 280/300 and the five-round selection passed 293/300, with 13 gains and zero losses. The candidate proposed in round 2, independently selected by the Astra reviewer, passed exactly the same 293 layouts.

The final Carbon selection passed 100/100 return-to-station layouts, 100/100 moving-station layouts and 93/100 three-station transfers. Each failed transfer exceeded the relative-speed threshold on at least one segment. Four layouts also exceeded the position threshold. Reviewer agreement qualifies a candidate for evaluation. An autonomous panel with an all-layout acceptance requirement fails on any missed assignment. These trials did not measure whether an online monitor could catch each failure in time for operator intervention, or whether supervision could complete the task. [Paired results and failure measurements](../tests/fixtures/rax-comparison/reviewer-round-limit-5/)
