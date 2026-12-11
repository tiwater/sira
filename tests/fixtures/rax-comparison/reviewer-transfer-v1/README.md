# Cross-model development review pilot

TRAX invoked GPT-6.2 Astra through Codex CLI for all revisions, and either Astra or Gemini 4 Carbon through Antigravity for a separate review where assigned. Each arm ran three times with the arm order rotated. The reviewer and author saw a fixed controller contract, the same incumbent and five single-station development traces. The model selected the four gains of an existing feedback controller. No model-generated Python was executed.

The local MuJoCo 3.3.0 plant has two force-driven slide joints. Model calls finished before scoring on return-to-station, moving-target tracking and three-station transfer. Each scenario uses twelve deterministic starting configurations with variation in mass, damping, force disturbance and goal positions. Every frozen policy runs on the same 36 cases. The three scenario types share the same plant and success predicate. They provide a transfer check within planar motion control.

An episode passes only if every segment satisfies both position and velocity tolerances for its final 20 consecutive steps. A generation failure counts as an unsuccessful assignment. Model calls take place during development; replay uses the frozen coefficients.

The report contains repeated drafts, repeated cases and correlated scenarios. It is descriptive evidence about gain selection. A production claim requires independent task-family selection, manipulation skills with discrete actions and perception uncertainty, and enough independent drafts to characterize provider variance. The two reviewer arms use two generation calls each; the direct arm uses one. The pilot does not enforce equal token or dollar spend.

Reproduce frozen rollouts with the policies in `frozen.json` and `benchmarks.reviewer_transfer.rollout`. The archived v1 reviewer advised before the author generated its final coefficients. The current runner freezes the author draft first and requires an explicit author decision and a paired development screen. To run that newer protocol, use `python -m benchmarks.reviewer_transfer OUTPUT_DIR` in an environment with TRAX, MuJoCo and the authenticated CLI providers.
