# Permanent Incident Problem Bank & Cross-Repo Regressions

For historical benchmark code, the [reuse inventory](../../../docs/benchmark-code-reuse.md) identifies current owners, archived examples and independently replayable controls.

This catalog (`cases.json`) is SIRA's **monotonic engineering reliability ratchet** (Tier 0 of [docs/self-improvement.md](../../../docs/self-improvement.md)): every confirmed Plane 1–4 incident discovered in exploration, benchmark runs, or code review is reduced to an explicit invariant with positive and negative controls and permanently registered here so self-improvement never regresses into reactive firefighting.

## Commands

- Full cross-repo replay (SIRA + EvidenceScene, fail on missing or skipped tests):
  ```sh
  make check-regressions
  # or: .venv/bin/python tools/run_benchmark_regressions.py --es-root ../evidencescene
  ```
- Fast schema & AST node-existence validation (zero pytest overhead):
  ```sh
  .venv/bin/python tools/run_benchmark_regressions.py --validate-only
  ```
- Targeted replay by plane, issue ID, or case slug:
  ```sh
  .venv/bin/python tools/run_benchmark_regressions.py --plane plane3 --plane plane4
  .venv/bin/python tools/run_benchmark_regressions.py --issue sira-a1q --issue es-oun
  .venv/bin/python tools/run_benchmark_regressions.py --case realman-budget-steps-vs-phys-steps
  ```
- Audit closed P0/P1 `beads` bugs not yet indexed in `cases.json`:
  ```sh
  .venv/bin/python tools/run_benchmark_regressions.py --audit-beads
  ```

## Incident-to-Invariant Ratchet Rules

1. Follow [benchmark failure and engine iteration rules](../../../AGENTS.md#41-benchmark-failure-and-engine-iteration) for triage and handoff. Record task, split, seed, revisions, and trace in the original evaluation record. Keep held-out observations quarantined and reproduce on independent development data.
2. For every confirmed P0/P1 Plane 1–4 defect, reduce the failure to a deterministic regression with independent expected outcomes plus positive and negative controls, and add an entry to `cases.json` with required fields:
   - `issue_ids`: linked `beads` IDs (`["sira-..."]` / `["es-..."]`)
   - `planes`: owning architectural planes (`plane1`..`plane4`)
   - `benchmark`, `incident_evidence`, `source`, `owner`, `invariant`, `replay_evidence`, `open_coverage`, `sira`, `evidencescene`
3. Reuse an existing entry when a recurring failure exercises the same invariant; append new `issue_ids` and tests rather than duplicating slugs.
4. Keep `fixture`, `simulator`, `recorded_data`, and `physical_robot` evidence tiers strictly separated. Record missing higher-tier evidence in `open_coverage` until verified.
5. For a pure policy failure (Path 1), retain the honest score and use `Objective.envelope.regression_cases` (workspace Stage-1 non-regression); reserve `cases.json` for general Plane 1–4 infrastructure, perception, contract, and self-improvement engine invariants (Path 2).

## Ownership Split

- **EvidenceScene** owns general spatial SDK regressions, native + fallback (`EVIDENCESCENE_DISABLE_NATIVE=1`) verification, and its upstream architecture check.
- **SIRA** owns this cross-repo incident catalog, Plane 1/3/4 regressions, consumer acceptance, and `make check-regressions` / `make check-arch` / `make check-stdlib`.
