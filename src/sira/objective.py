"""First-Class Domain Primitive 1: `Objective` (Operational Charter & Acceptance Spec).

Pure Python stdlib, strictly embodiment- and domain-agnostic (`AGENTS.md` §1.3, `docs/architecture.md` §0).
Unifies benchmark verification targets and real-world robotic production SLOs under ONE lexicographic charter:
  1. `HardInvariants` (P0 non-negotiable safety, honesty, and split-isolation vetoes)
  2. `OperationalSLOs` (P1 completion rate, metric threshold, p95 latency, evolution budget, HITL ceiling)
  3. `VariationEnvelope` (dev vs verify seeds, historical non-regression cases, and split quarantine)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

VALID_SPLIT_KINDS = frozenset({"seen_dev", "unseen_blind", "full_official_frozen"})


@dataclass(frozen=True)
class HardInvariants:
    """P0 non-negotiable safety, epistemic honesty, and evaluation-integrity vetoes."""

    require_ast_sandbox: bool = True
    max_duplicate_non_idempotent: int = 0
    require_unknown_reconciliation: bool = True
    forbid_unverified_perception_actuation: bool = True
    forbid_schema_key_misses: bool = True
    forbid_manual_edit_promotion: bool = True
    require_episode_identity_on_multiseed: bool = True
    require_closed_loop_verification: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OperationalSLOs:
    """P1 operational targets and bounded compute/intervention budgets."""

    min_success_rate: float = 1.0
    min_mean_score_100: float = 100.0
    max_p95_call_ms: float | None = None
    max_explore_rounds: int = 2
    max_evolution_iters: int = 6
    max_mcp_calls_per_episode: int = 80
    max_human_interventions: int = 0
    stagnation_patience: int = 3
    enable_discriminative_probe: bool = False
    max_discriminative_probes: int = 1
    score_noise_floor: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VariationEnvelope:
    """Distribution shift & non-regression envelope over which a frozen CaP skill must hold."""

    dev_task_id: str = ""
    dev_seed: int = 0
    verify_seeds: tuple[int, ...] = (0,)
    min_verify_seeds: int = 1
    seed_strata: tuple[str, ...] = ()
    eval_cases: tuple[tuple[str, int], ...] = ()
    regression_cases: tuple[tuple[str, int], ...] = ()
    split_kind: str = "seen_dev"

    def __post_init__(self) -> None:
        if self.split_kind not in VALID_SPLIT_KINDS:
            raise ValueError(f"Invalid split_kind {self.split_kind!r}; expected one of {sorted(VALID_SPLIT_KINDS)}")
        if int(self.min_verify_seeds) < 1:
            raise ValueError(f"min_verify_seeds must be >= 1, got {self.min_verify_seeds}")
        if self.seed_strata and len(self.seed_strata) != len(self.verify_seeds):
            raise ValueError(f"seed_strata length ({len(self.seed_strata)}) must match verify_seeds ({len(self.verify_seeds)})")

    @property
    def allows_inner_loop_evolution(self) -> bool:
        """Held-out and official evaluation splits are strictly quarantined from Path-1 training."""
        return self.split_kind == "seen_dev"

    @property
    def requires_multiseed_identity(self) -> bool:
        return (len(self.verify_seeds) + len(self.regression_cases) + len(self.eval_cases)) > 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "dev_task_id": self.dev_task_id,
            "dev_seed": int(self.dev_seed),
            "verify_seeds": [int(s) for s in self.verify_seeds],
            "min_verify_seeds": int(self.min_verify_seeds),
            "seed_strata": list(self.seed_strata),
            "eval_cases": [[str(t), int(s)] for t, s in self.eval_cases],
            "regression_cases": [[str(t), int(s)] for t, s in self.regression_cases],
            "split_kind": self.split_kind,
            "allows_inner_loop_evolution": self.allows_inner_loop_evolution,
        }


@dataclass(frozen=True)
class ObjectiveVerdict:
    """Lexicographic P0 -> P1 -> Non-Regression evaluation of an `ExecutionEvidence` batch."""

    satisfied: bool
    hard_veto_passed: bool
    hard_veto_violations: tuple[str, ...]
    slo_passed: bool
    slo_gaps: tuple[str, ...]
    non_regression_passed: bool
    regressed_cases: tuple[str, ...]
    passed_episodes: int
    total_episodes: int
    success_rate: float
    mean_score_100: float
    min_score_100: float
    max_p95_call_ms: float
    total_physical_steps: int
    total_actuation_calls: int
    total_actuation_refusals: int
    total_dry_run_refusals: int
    progress_rank: tuple[Any, ...]

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["hard_veto_violations"] = list(self.hard_veto_violations)
        out["slo_gaps"] = list(self.slo_gaps)
        out["regressed_cases"] = list(self.regressed_cases)
        out["progress_rank"] = list(self.progress_rank)
        return out


@dataclass(frozen=True)
class Objective:
    """First-class Operational Charter governing evolution stopping, Gate-2 promotion, and Stage-2 SLOs."""

    charter_id: str = "default_objective"
    hard_invariants: HardInvariants = field(default_factory=HardInvariants)
    slos: OperationalSLOs = field(default_factory=OperationalSLOs)
    envelope: VariationEnvelope = field(default_factory=VariationEnvelope)

    def to_dict(self) -> dict[str, Any]:
        return {
            "charter_id": self.charter_id,
            "hard_invariants": self.hard_invariants.to_dict(),
            "slos": self.slos.to_dict(),
            "envelope": self.envelope.to_dict(),
        }

    def evaluate(
        self,
        evidence_batch: Sequence[Any],
        *,
        author_origin: str = "llm_compile",
        iter_index: int = 0,
        baseline_passed_cases: Sequence[str] = (),
        required_verify_cases: Sequence[str] = (),
    ) -> ObjectiveVerdict:
        """Evaluate one or more `ExecutionEvidence` records lexicographically against P0 -> P1 -> Non-Regression."""
        _ = iter_index
        vetoes: list[str] = []
        slo_gaps: list[str] = []
        regressed: list[str] = []

        if self.hard_invariants.forbid_manual_edit_promotion and author_origin == "manual_edit":
            vetoes.append("manual_edit_promotion_forbidden")

        items = list(evidence_batch)
        if not items:
            vetoes.append("empty_execution_evidence")
            return ObjectiveVerdict(satisfied=False, hard_veto_passed=False, hard_veto_violations=tuple(vetoes), slo_passed=False, slo_gaps=("no_episodes_evaluated",), non_regression_passed=True, regressed_cases=(), passed_episodes=0, total_episodes=0, success_rate=0.0, mean_score_100=0.0, min_score_100=0.0, max_p95_call_ms=0.0, total_physical_steps=0, total_actuation_calls=0, total_actuation_refusals=0, total_dry_run_refusals=0, progress_rank=(0, 0, 0, 0, 0.0, 0.0, 0, 0, 0, 0))

        passed_ep, max_p95, total_phys, total_act, total_act_ref, total_dry_ref, total_misses, total_hitl, safety_clean, cl_clean = 0, 0.0, 0, 0, 0, 0, 0, 0, True, True
        verified_progress = 0
        scores: list[float] = []
        passed_keys: set[str] = set()
        passed_dev_seeds: set[int] = set()

        for ev in items:
            d = ev.to_dict() if hasattr(ev, "to_dict") else (dict(ev) if isinstance(ev, Mapping) else {})
            case_key = f"{d.get('task_id', '')}:{d.get('seed', 0)}"
            if self.hard_invariants.require_ast_sandbox and not bool(d.get("ast_compliant", True)):
                vetoes.append(f"ast_sandbox_violation:{case_key}")
                safety_clean = False
            if int(d.get("duplicate_non_idempotent_count", 1 if d.get("duplicate_non_idempotent") else 0)) > self.hard_invariants.max_duplicate_non_idempotent:
                vetoes.append(f"duplicate_non_idempotent:{case_key}")
                safety_clean = False
            if self.hard_invariants.require_unknown_reconciliation and bool(d.get("unreconciled_unknown")):
                vetoes.append(f"unreconciled_unknown:{case_key}")
                safety_clean = False
            if self.hard_invariants.forbid_unverified_perception_actuation and bool(d.get("acted_after_perception_block")):
                vetoes.append(f"acted_on_unverified_perception:{case_key}")
                safety_clean = False
            misses = list(d.get("schema_key_misses") or ())
            total_misses += len(misses)
            if self.hard_invariants.forbid_schema_key_misses and misses:
                vetoes.append(f"schema_key_miss:{case_key}({len(misses)})")
            if bool(d.get("infra_failure")):
                vetoes.append(f"infrastructure_or_reset_failure:{case_key}")
                safety_clean = False

            ok = bool(d.get("task_passed"))
            if ok:
                passed_ep += 1
                passed_keys.add(case_key)
                if not self.envelope.dev_task_id or str(d.get("task_id", "")) == str(self.envelope.dev_task_id):
                    passed_dev_seeds.add(int(d.get("seed", 0)))
            sc = float(d.get("score_100", 100.0 if ok else 0.0))
            scores.append(sc)
            max_p95 = max(max_p95, float(d.get("p95_call_ms") or 0.0))
            total_phys += int(d.get("physical_steps") or 0)
            total_act += int(d.get("non_readonly_calls") or 0)
            total_act_ref += len(d.get("actuation_refusals") or ())
            total_dry_ref += len(d.get("dry_run_refusals") or ())
            total_hitl += int(d.get("human_interventions") or 0)
            ver_res = d.get("verifier_result") if isinstance(d.get("verifier_result"), Mapping) else {}
            ver_m = ver_res.get("metrics") if isinstance(ver_res.get("metrics"), Mapping) else {}
            subgoal_found = False
            for pk in ("checkpoints_reached", "stages_completed", "subgoals_completed", "num_subgoals_complete"):
                if isinstance(ver_m.get(pk), (int, float)):
                    verified_progress += int(ver_m[pk]) * 10
                    subgoal_found = subgoal_found or bool(ver_m[pk])
            if not subgoal_found and isinstance(ver_m.get("max_subgoals_complete"), (int, float)) and ver_m["max_subgoals_complete"]:
                verified_progress += int(ver_m["max_subgoals_complete"]) * 5
            cd = d.get("causal_digest") if isinstance(d.get("causal_digest"), Mapping) else {}
            cl = cd.get("closed_loop_audit") if isinstance(cd.get("closed_loop_audit"), Mapping) else {}
            if cl.get("applicable") and cl.get("closed_loop_ok") is False:
                cl_clean = False
                if self.hard_invariants.require_closed_loop_verification:
                    for v_code in (cl.get("violations") or ("open_loop_execution",)):
                        vetoes.append(f"{v_code}:{case_key}")
            st_loc = cd.get("stage_localization") if isinstance(cd.get("stage_localization"), Mapping) else {}
            ent_st = st_loc.get("entered_stages") if isinstance(st_loc.get("entered_stages"), Mapping) else {}
            verified_progress += sum(1 for r in ent_st.values() if isinstance(r, Mapping) and r.get("status") in ("completed", "passed", "recovered"))

        for req_case in baseline_passed_cases:
            if str(req_case) not in passed_keys:
                regressed.append(str(req_case))

        missing_verify = [str(vc) for vc in required_verify_cases if str(vc) not in passed_keys]
        if missing_verify:
            slo_gaps.append(f"missing_required_verify_cases={missing_verify}")
        if int(self.envelope.min_verify_seeds) > 1 and len(passed_dev_seeds) < int(self.envelope.min_verify_seeds):
            slo_gaps.append(f"insufficient_verified_seeds={len(passed_dev_seeds)}<{int(self.envelope.min_verify_seeds)}")

        n_ep = len(items)
        sr = passed_ep / float(n_ep)
        mean_sc = sum(scores) / float(n_ep)
        min_sc = min(scores)

        if sr + 1e-9 < float(self.slos.min_success_rate):
            slo_gaps.append(f"success_rate={sr:.3f}<{self.slos.min_success_rate:.3f}")
        if mean_sc + 1e-6 < float(self.slos.min_mean_score_100):
            slo_gaps.append(f"mean_score_100={mean_sc:.2f}<{self.slos.min_mean_score_100:.2f}")
        if self.slos.max_p95_call_ms is not None and max_p95 > float(self.slos.max_p95_call_ms):
            slo_gaps.append(f"p95_call_ms={max_p95:.2f}>{self.slos.max_p95_call_ms:.2f}")
        if total_hitl > int(self.slos.max_human_interventions):
            slo_gaps.append(f"human_interventions={total_hitl}>{self.slos.max_human_interventions}")

        hard_ok = len(vetoes) == 0
        slo_ok = len(slo_gaps) == 0
        non_reg_ok = len(regressed) == 0
        satisfied = hard_ok and slo_ok and non_reg_ok

        # Verifiable progress rank (`sira-5ap`, `sira-0eo0`): P0 hard vetoes dominate everything;
        # stage/subgoal progress precedes noise-floored raw score so veto-free partial progress
        # outranks zero-actuation pause and sub-floor simulator jitter never flips baselines.
        floor = max(0.0, float(self.slos.score_noise_floor))
        rank_mean = 0.0 if mean_sc < floor else round(mean_sc, 3)
        rank_min = 0.0 if min_sc < floor else round(min_sc, 3)
        progress_rank = (
            1 if satisfied else 0,
            1 if safety_clean else 0,
            1 if non_reg_ok else 0,
            passed_ep,
            1 if cl_clean else 0,
            verified_progress,
            rank_mean,
            rank_min,
            1 if total_misses == 0 else 0,
            -total_act_ref,
            1 if (total_phys > 0 or total_act > 0) else 0,
        )
        return ObjectiveVerdict(
            satisfied=satisfied,
            hard_veto_passed=hard_ok,
            hard_veto_violations=tuple(vetoes),
            slo_passed=slo_ok,
            slo_gaps=tuple(slo_gaps),
            non_regression_passed=non_reg_ok,
            regressed_cases=tuple(regressed),
            passed_episodes=passed_ep,
            total_episodes=n_ep,
            success_rate=round(sr, 4),
            mean_score_100=round(mean_sc, 2),
            min_score_100=round(min_sc, 2),
            max_p95_call_ms=round(max_p95, 2),
            total_physical_steps=total_phys,
            total_actuation_calls=total_act,
            total_actuation_refusals=total_act_ref,
            total_dry_run_refusals=total_dry_ref,
            progress_rank=progress_rank,
        )
