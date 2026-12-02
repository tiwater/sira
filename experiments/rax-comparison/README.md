# RAX comparison evidence

## Official-release integration

The Colab CPU preflight checked out the author's [LIBERO-PRO native revision](https://github.com/robot-agent-exploration/rax/tree/1767412c5300b9358059ae6a39740c3c28d2b8b9). Importing the released benchmark registry returned 40 tasks. The release's bubblewrap isolation probe and the user-namespace probe both exited successfully. These checks produced zero robot trials.

The [Colab L4 diagnostic receipt](colab-l4-doctor.json) records a successful simulator reset on public LIBERO-Spatial task 0, layout 0. Both cameras returned 256 × 256 RGB frames. The diagnostic sent 20 control steps and measured a 0.0603 m end-effector descent. It then explicitly closed the episode with reason `doctor`; the recorded incomplete outcome is excluded from controller evaluation. Colab released the runtime.

Run `colab run --gpu L4 benchmarks/rax_colab_doctor.py` from the project root for the public simulator diagnostic. It fetches the pinned RAX revision and invokes its released setup and doctor scripts. The doctor moves the arm and checks observations on a known case; it does not score a controller. For a sealed head-to-head use the [paired evaluation protocol](../../docs/rax-comparison.md).

## Retrospective simulator audit

Run `python3 -m benchmarks.rax_archive_audit` to reproduce [the paired counts and task file hashes](archive-audit.json). TRAX and the local RAX-Protocol adaptation both passed 71 cases, only TRAX passed 17, only the adaptation passed 9, and both failed 3. The two-sided exact McNemar test across the 100 initial-state pairs gives p = 0.1686. The ten tasks each contributed ten initial states. This trial-level test does not establish transfer across independent task families.

Both methods developed solutions on the evaluated tasks. The archived adaptation used a host-state API. The author-release runner uses camera observations. The archive has no weight in the official unseen-task panel.
