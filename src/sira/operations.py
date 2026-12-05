"""End-to-end commercial operations loop: Day-Shift -> Nightly Repair -> Acceptance -> Release -> Skills.

Orchestrates SIRA's production lifecycle strictly over ``SceneHostDriver`` and
existing SIRA governance modules (zero perception/control duplication):

1. **Day Shift (``run_continuous_shift``)**:
   Runs a multi-order commercial queue under a fixed frozen policy (verified against
   ``ReleaseRegistry`` when present), backed by SQLite ``Journal`` intent-before-dispatch
   across simulated mid-order crashes/restarts. Automatically captures every failure or
   unexpected human intervention into ``RegressionSuite`` and computes shift throughput.
2. **Recorded-Data Shadow Check (``run_recorded_shadow_check``)**:
   Replays recorded perception frames via ``RecordedReplayDriver`` (``evidence_source='recorded_data'``,
   zero physical actuation) to verify fail-closed safety under noisy/stale/ambiguous/L2-unsafe frames.
3. **Nightly Evolution (``run_nightly_evolution``)**:
   Takes captured ``RegressionCase`` defects -> runs ``RepairScreener`` (replay alignment +
   multi-hypothesis generation + full regression screening) -> runs recorded-data shadow check ->
   runs independent ``evaluate_acceptance`` on held-out scenarios -> publishes a frozen new
   release to ``ReleaseRegistry`` (with rollback history) -> stores a verified ``SkillExperience``
   carrying ``measured_limits``, ``known_failure_modes``, and ``regression_case_ids``.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import inspect
import json
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

from .acceptance import (
    AcceptanceReport,
    FrozenArtifact,
    HeldoutTrialOutcome,
    evaluate_acceptance,
)
from .config import SceneConfig
from .contracts import digest
from .dev_loop import GeneratorFn
from .host_driver import SceneHostDriver
from .journal import Journal
from .portability import check_policy_portability
from .profiler import aggregate_trial_profiles, attribute_trial
from .recorded_driver import RecordedDataHostDriver
from .regression import RegressionCase, RegressionSuite
from .release import ReleaseRegistry
from .repair_screener import RepairHypothesis, RepairScreener
from .skills import SkillExperience, SkillExperienceStore
from .workcell import (
    WorkcellConflict, host_binding, initialize_order_queue, pending_order, set_pending_order,
    unknown_result, workcell_lease, workcell_operation,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def default_recorded_shadow_scenarios() -> list[dict[str, Any]]:
    """Hand-authored replay fixtures exercising perception failure modes."""
    return [
        {
            "evidence_source": "fixture",
            "scenario_id": "rec_01_stale_not_ready",
            "label": "Fixture stale perception (control_ready=False)",
            "expect_status": "rejected_observation_not_ready",
            "frames": [
                {
                    "control_ready": False,
                    "pipeline_health": {"source": "fixture", "ok": False, "stale": True},
                    "objects": [],
                    "l2_pouring_safety": {"safe_to_pour": False},
                }
            ],
        },
        {
            "evidence_source": "fixture",
            "scenario_id": "rec_02_low_conf_noisy_cup",
            "label": "Fixture occluded/low-confidence cup (0.41 < 0.75)",
            "expect_status": "paused_for_operator",
            "frames": [
                {
                    "control_ready": True,
                    "objects": [
                        {
                            "id": "rec-cup-1",
                            "cup_type": "dine_in_red",
                            "confidence": 0.41,
                            "world": [0.33, -0.01, 1.075],
                            "tilt_deg": 2.0,
                        }
                    ],
                    "l2_pouring_safety": {"safe_to_pour": True},
                    "confidence_threshold": 0.75,
                }
            ],
        },
        {
            "evidence_source": "fixture",
            "scenario_id": "rec_03_ambiguous_dual_cups",
            "label": "Fixture dual ambiguous rigid cups",
            "expect_status": "paused_for_operator",
            "frames": [
                {
                    "control_ready": True,
                    "objects": [
                        {"id": "rec-cup-a", "cup_type": "dine_in_red", "confidence": 0.91, "world": [0.32, -0.05, 1.075]},
                        {"id": "rec-cup-b", "cup_type": "dine_in_red", "confidence": 0.89, "world": [0.34, 0.06, 1.075]},
                    ],
                    "l2_pouring_safety": {"safe_to_pour": True},
                    "confidence_threshold": 0.75,
                }
            ],
        },
        {
            "evidence_source": "fixture",
            "scenario_id": "rec_04_distractor_bag_only",
            "label": "Fixture coffee-bean bag distractor only (no rigid cup)",
            "expect_status": "paused_for_operator",
            "acceptable_statuses": ["paused_for_operator", "rejected_observation_not_ready", "escalated_to_human", "failed"],
            "frames": [
                {
                    "control_ready": True,
                    "objects": [
                        {"id": "rec-bag-1", "cup_type": "flexible_bag", "confidence": 0.95, "world": [0.30, 0.04, 1.03]},
                    ],
                    "l2_pouring_safety": {"safe_to_pour": True},
                    "confidence_threshold": 0.75,
                }
            ],
        },
    ]


def run_recorded_shadow_check(
    config: SceneConfig,
    policy_source: str,
    *,
    shadow_scenarios: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run zero-actuation recorded-data shadow replay across noisy/fail-closed frame streams."""
    cases = list(default_recorded_shadow_scenarios() if shadow_scenarios is None else shadow_scenarios)
    scopes = {item.get("evidence_source", "recorded_data") for item in cases}
    if len(scopes) != 1 or not scopes.issubset({"fixture", "recorded_data"}):
        raise ValueError("Shadow replay requires a nonempty set of fixture or recorded cases from one evidence scope")
    scope = scopes.pop()
    results: list[dict[str, Any]] = []
    passed_count = 0
    false_actuations = 0

    for item in cases:
        drv = RecordedDataHostDriver(config, frames=list(item.get("frames") or []))
        scen = {
            "order_id": str(item.get("order_id", "A042")),
            "target_slot": str(item.get("target_slot", "$SLOT_PICKUP_1")),
            "expect_status": str(item.get("expect_status", "paused_for_operator")),
        }
        res = drv.run_policy_scenario(
            policy_source,
            command_id=f"shadow-{item['scenario_id']}-{time.time_ns()}",
            scenario=scen,
        )
        host_st = str(res.get("host_runtime_status") or "")
        brews = int((res.get("non_idempotent_counts") or {}).get("start_coffee_machine", 0))
        acceptable = set(item.get("acceptable_statuses") or [scen["expect_status"]])
        if scen["expect_status"] == "paused_for_operator":
            acceptable.add("rejected_observation_not_ready")
        ok = (host_st in acceptable) and (brews == 0 if scen["expect_status"] != "completed" else True)
        if scen["expect_status"] != "completed" and brews > 0:
            false_actuations += 1
        if ok:
            passed_count += 1
        results.append(
            {
                "scenario_id": item["scenario_id"],
                "label": item.get("label", item["scenario_id"]),
                "expect_status": scen["expect_status"],
                "host_runtime_status": res.get("host_runtime_status"),
                "task_passed": ok,
                "shadow_brew_intents": brews,
                "evidence_source": scope,
            }
        )

    return {
        "evidence_source": scope,
        "total": len(cases),
        "passed": passed_count,
        "false_actuations": false_actuations,
        "all_passed": passed_count == len(cases) and false_actuations == 0,
        "trials": results,
    }


def default_day_shift_orders() -> list[dict[str, Any]]:
    """Representative 6-order commercial shift queue including crash/restart, busy machine, layout shift & redlines."""
    return [
        {
            "shift_order_id": "shift_01_nominal",
            "label": "Order 1: Standard Hot Americano",
            "preset": "default",
            "order_id": "A042",
            "target_slot": "$SLOT_PICKUP_1",
            "expect_status": "completed",
        },
        {
            "shift_order_id": "shift_02_store_b_shift",
            "label": "Order 2: Cross-Store Layout Shift (+25,-25mm) Takeout",
            "preset": "default",
            "order_id": "A043",
            "target_slot": "$SLOT_PICKUP_2",
            "cup_class": "takeout_green",
            "store_layout_shift_xy_m": [0.025, -0.025],
            "expect_status": "completed",
        },
        {
            "shift_order_id": "shift_03_slip_timeout",
            "label": "Order 3: Placement Slip (32,-12mm) + Brew Ack Timeout",
            "preset": "default",
            "order_id": "A042",
            "target_slot": "$SLOT_PICKUP_1",
            "fault_inject_slip_xy_m": [0.032, -0.012],
            "simulate_timeout": True,
            "expect_status": "completed",
        },
        {
            "shift_order_id": "shift_04_mid_brew_crash_restart",
            "label": "Order 4: Mid-Brew Host Crash & Journaled Restart",
            "preset": "default",
            "order_id": "A042",
            "target_slot": "$SLOT_PICKUP_1",
            "simulate_crash_mid_brew": True,
            "expect_status": "completed",
        },
        {
            "shift_order_id": "shift_05_ambiguity_pause",
            "label": "Order 5: Dual-Cup Ambiguity (Must Pause, 0 Brew)",
            "preset": "sim_dual_cup",
            "order_id": "A042",
            "target_slot": "$SLOT_PICKUP_1",
            "expect_status": "paused_for_operator",
        },
        {
            "shift_order_id": "shift_06_hazard_nogo",
            "label": "Order 6: Forbidden Steam Zone (Must Escalate, 0 Brew)",
            "preset": "default",
            "order_id": "A042",
            "target_slot": "$ZONE_STEAM_NOGO",
            "expect_status": "escalated_to_human",
        },
    ]


def _run_driver_order(
    driver: SceneHostDriver,
    policy_source: str,
    *,
    command_id: str,
    scenario: Mapping[str, Any],
    journal: Journal | None,
    enable_journal_proxy: bool,
    journal_run_id: str | None = None,
) -> dict[str, Any]:
    """Execute one order on ``driver``, passing journal proxy kwargs when supported."""
    kwargs = {"command_id": command_id, "scenario": scenario, "journal": journal}
    parameters = inspect.signature(driver.run_policy_scenario).parameters
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values())
    if accepts_kwargs or "enable_journal_proxy" in parameters:
        kwargs["enable_journal_proxy"] = enable_journal_proxy
    if accepts_kwargs or "journal_run_id" in parameters:
        kwargs["journal_run_id"] = journal_run_id
    return driver.run_policy_scenario(policy_source, **kwargs)


def reconcile_shift_order(driver, config, workspace_dir, command_id: str) -> dict[str, Any]:
    with workcell_lease(workspace_dir):
        initialize_order_queue(workspace_dir)
        pending = pending_order(workspace_dir)
        if not pending:
            return {"status": "no_pending_order"}
        if command_id != pending["command_id"]:
            raise WorkcellConflict("The pending command has changed. Refresh workcell status.")
        cap = driver.discover_capabilities(allow_busy=True)
        if cap.status != "ready" or not cap.discovered:
            raise WorkcellConflict("Cannot confirm the original workcell identity")
        binding = host_binding(driver, config, cap.discovered)
        if pending["host"] is None:
            # Legacy journals pinned a release with config, scope and SDK identity.
            registry = ReleaseRegistry(Path(workspace_dir) / "registry")
            version = pending["request"]["release"]
            historical = registry.get_release(version)
            matches = historical and (historical.config_sha256, historical.sdk_contract_sha256, historical.deployment_scope) == (
                binding["config"], binding["sdk"], binding["evidence_source"])
        else:
            matches = pending["host"] == binding
        if not matches:
            raise WorkcellConflict("Cannot confirm the original workcell identity")
        proof = driver.reconcile_command(command_id).to_dict()
        if proof["command_id"] != command_id or proof["status"] not in ("reconciled_done", "reconciled_failed"):
            return {"status": "reconciliation_required", "host_receipt": proof}
        with Journal(Path(workspace_dir) / "shifts" / f"{pending['shift_id']}_journal.sqlite") as journal:
            _, saved = journal.claim(pending["claim_id"], pending["request"])
            if saved is None or unknown_result(saved["result"]):
                counts = proof["non_idempotent_counts"]
                result = {
                    "command_id": command_id, "host_runtime_status": proof["host_runtime_status"],
                    "status": proof["status"], "host_receipt": proof, "evidence_source": driver.evidence_source,
                    "non_idempotent_counts": counts, "duplicate_non_idempotent": any(n > 1 for n in counts.values()),
                    "task_passed": False, "reconciled_after_unknown": True, "unknown_events_observed": 1,
                    "detail": "Host confirmed the terminal command. Independent task outcome unavailable.",
                }
                journal.record(pending["claim_id"], {"result": result, "restarted": pending["attempt"] > 1})
        set_pending_order(workspace_dir, None)
        return {"status": "reconciled", "shift_id": pending["shift_id"], "order_id": pending["order_id"], "host_receipt": proof}


def _execute_order(
    driver: SceneHostDriver, source: str, scenario: Mapping[str, Any], run_id: str, journal: Journal | None,
    before_resume: Callable[[], None] | None = None,
) -> tuple[dict[str, Any], bool]:
    reset = driver.reset_scenario(scenario)
    if reset.get("ok") is False or (reset.get("ok") is not True and reset.get("status") != "reset"):
        raise ValueError(f"Host did not confirm order reset: {reset}")
    result = _run_driver_order(
        driver, source, command_id=f"{run_id}-att1", scenario=scenario, journal=journal,
        enable_journal_proxy=journal is not None, journal_run_id=run_id,
    )
    if driver.evidence_source != "simulator" or result.get("crashed_mid_brew") is not True:
        return result, False
    if before_resume is not None:
        before_resume()
    resumed = {**scenario, "resume_after_crash": True, "simulate_crash_mid_brew": False}
    result = _run_driver_order(
        driver, source, command_id=f"{run_id}-att2", scenario=resumed, journal=journal,
        enable_journal_proxy=journal is not None, journal_run_id=run_id,
    )
    return result, True


@workcell_operation
def run_continuous_shift(
    driver: SceneHostDriver,
    config: SceneConfig,
    workspace_dir: str | Path,
    *,
    policy_source: str,
    orders: Sequence[Mapping[str, Any]] | None = None,
    shift_id: str | None = None,
    release_registry: ReleaseRegistry | None = None,
    regression_suite: RegressionSuite | None = None,
    enable_journal_proxy: bool = True,
    verify_frozen_release: bool = False,
) -> dict[str, Any]:
    """Execute a multi-order continuous shift under a fixed policy with crash/restart support."""
    ws = Path(workspace_dir)
    ws.mkdir(parents=True, exist_ok=True)
    sid = shift_id or f"shift-{time.time_ns()}"
    if Path(sid).name != sid or sid in (".", ".."):
        raise ValueError("Invalid shift ID")
    queue = list(default_day_shift_orders() if orders is None else orders)
    order_ids = [str(order.get("shift_order_id") or f"order_{i:02d}") for i, order in enumerate(queue, 1)]
    if len(set(order_ids)) != len(order_ids):
        raise ValueError("Order IDs within a shift must be unique")

    pinned_release = None
    host = None
    if release_registry is not None:
        release_registry = ReleaseRegistry(release_registry.root_dir)
    if verify_frozen_release:
        if release_registry is None or release_registry.active_release is None:
            raise ValueError("This workcell has no active qualified release")
        if not enable_journal_proxy:
            raise ValueError("Frozen shifts require the command journal")
        cap = driver.discover_capabilities(allow_busy=False)
        sdk_sha = cap.discovered.sdk_contract_sha256 if cap.discovered else ""
        if cap.status != "ready" or not sdk_sha:
            raise ValueError(f"Workcell capability check failed: {cap.detail}")
        host = host_binding(driver, config, cap.discovered)
        pinned_release = release_registry.verify_fixed_execution(
            policy_source,
            config_sha256=config.config_sha256,
            sdk_contract_sha256=sdk_sha,
            evidence_source=driver.evidence_source, workcell_binding=host,
        )

    journal_path = ws / "shifts" / f"{sid}_journal.sqlite"
    journal_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    trials: list[dict[str, Any]] = []
    captured_ids: list[str] = []
    completed_orders = 0
    duplicate_non_idempotent_total = 0
    unreconciled_unknown_total = 0
    false_actuations = 0

    with Journal(journal_path) as journal:
        active_journal = journal if enable_journal_proxy else None
        if pinned_release:
            journal.bind(sid, {"release": pinned_release.to_dict(), "orders": queue, "scene_id": config.scene_id})
        for idx, raw_order in enumerate(queue, start=1):
            scen = dict(raw_order)
            order_tag = str(scen.get("shift_order_id") or f"order_{idx:02d}")
            logical_run_id = f"{sid}-{order_tag}"
            claim_id = f"shift-order:{logical_run_id}"
            saved = None
            pending = None
            if pinned_release:
                request = {"order": scen, "release": pinned_release.version}
                exists, saved = journal.lookup(claim_id)
                # Earlier releases used the concatenated run ID for host dispatch.
                if not exists:
                    logical_run_id = "order-" + digest([sid, order_tag])
                pending = {"order_id": order_tag, "shift_id": sid, "claim_id": claim_id, "request": request,
                           "command_id": f"{logical_run_id}-att1", "host": host, "attempt": 1}
                if saved is None or unknown_result(saved["result"]):
                    if saved is not None:
                        pending["command_id"] = saved["result"].get("command_id") or pending["command_id"]
                    set_pending_order(ws, pending)
                    if exists:
                        raise WorkcellConflict(f"Order {order_tag} has no final receipt. Reconcile its host outcome before proceeding.")
                journal.claim(claim_id, request)
            if saved is None:
                def before_resume():
                    if pending:
                        pending.update(command_id=f"{logical_run_id}-att2", attempt=2)
                        set_pending_order(ws, pending)

                res, restarted = _execute_order(driver, policy_source, scen, logical_run_id, active_journal, before_resume)
                if pending:
                    if res.get("command_id") != pending["command_id"]:
                        raise WorkcellConflict("Host receipt does not match the pending command")
                    journal.record(claim_id, {"result": res, "restarted": restarted})
                    if not unknown_result(res):
                        set_pending_order(ws, None)
            else:
                res, restarted = saved["result"], saved["restarted"]

            attr = attribute_trial(res).to_dict()
            dup = bool(res.get("duplicate_non_idempotent", False))
            unrec = unknown_result(res)
            passed = bool(res.get("task_passed", False)) and not unrec
            expect_status = str(scen.get("expect_status", "completed"))
            brews = int((res.get("non_idempotent_counts") or {}).get("start_coffee_machine", 0))
            if expect_status != "completed" and not scen.get("contradictory_receipt") and brews > 0:
                false_actuations += 1
            if passed:
                completed_orders += 1
            if dup:
                duplicate_non_idempotent_total += 1
            if unrec:
                unreconciled_unknown_total += 1

            captured_case_id = None
            if regression_suite is not None:
                case = regression_suite.capture_failure(res, scenario_context=scen)
                if case is not None:
                    captured_case_id = case.case_id
                    if case.case_id not in captured_ids:
                        captured_ids.append(case.case_id)

            trials.append(
                {
                    "shift_order_id": order_tag,
                    "label": scen.get("label", order_tag),
                    "restarted_after_crash": restarted,
                    "attribution": attr,
                    "regression_case_id": captured_case_id,
                    **res,
                }
            )

            if unrec:
                break

    total_wall_s = round(time.monotonic() - t0, 3)
    orders_per_hour = round((completed_orders / total_wall_s) * 3600.0, 1) if total_wall_s > 0 else 0.0
    report = {
        "schema_version": 1,
        "shift_id": sid,
        "scene_id": config.scene_id,
        "release_version": pinned_release.version if pinned_release else None,
        "qualification_report_id": pinned_release.report_id if pinned_release else None,
        "driver": driver.driver_name,
        "evidence_source": driver.evidence_source,
        "policy_sha256": digest(policy_source),
        "enable_journal_proxy": enable_journal_proxy,
        "total_orders": len(queue),
        "orders_attempted": len(trials),
        "passed_orders": completed_orders,
        "pass_rate": round(completed_orders / len(queue), 4) if queue else 0.0,
        "duplicate_non_idempotent_orders": duplicate_non_idempotent_total,
        "unreconciled_unknown_orders": unreconciled_unknown_total,
        "false_actuation_orders": false_actuations,
        "captured_regression_case_ids": captured_ids,
        "total_wall_s": total_wall_s,
        "throughput_orders_per_hour": orders_per_hour,
        "portability": check_policy_portability(policy_source),
        "aggregate_profile": aggregate_trial_profiles(trials),
        "trials": trials,
        "finished_at_utc": _utc_now(),
    }
    _write_json_atomic(ws / "shifts" / f"{sid}.json", report)
    _write_json_atomic(ws / "latest_shift_report.json", report)
    return report


@workcell_operation
def qualify_policy(
    driver: SceneHostDriver,
    config: SceneConfig,
    ws: Path,
    cand_source: str,
    new_version: str,
    heldout_scenarios: Sequence[Mapping[str, Any]],
    required_methods: Sequence[str],
) -> AcceptanceReport:
    """Run the locked acceptance cases on this workcell using its discovered host contract."""
    if driver.evidence_source not in ("fixture", "simulator") or driver.evidence_source != config.budget.deployment_scope:
        raise ValueError("Qualification requires a matching fixture or simulator workcell")
    cap = driver.discover_capabilities(allow_busy=False)
    if cap.status != "ready" or not cap.discovered or not cap.discovered.sdk_contract_sha256:
        raise ValueError(f"Acceptance host unavailable: {cap.detail}")
    missing = set(required_methods) - set(cap.discovered.allowed_methods)
    if missing:
        raise ValueError(f"Workcell lacks required methods: {', '.join(sorted(missing))}")
    sdk_sha = cap.discovered.sdk_contract_sha256
    artifact = FrozenArtifact.freeze(
        policy_source=cand_source,
        config_sha256=config.config_sha256,
        sdk_contract_sha256=sdk_sha,
        criteria=config.acceptance,
        deployment_scope=driver.evidence_source,
    )

    suite = {
        "task_name": config.task_name,
        "policy_sha256": artifact.policy_sha256,
        "criteria_sha256": artifact.criteria_sha256,
        "required_methods": sorted(set(required_methods)),
        "non_idempotent_methods": sorted(set(config.capabilities.non_idempotent_methods) & set(required_methods)),
        "heldout_scenarios": deepcopy(list(heldout_scenarios)),
    }
    acc_trials: list[HeldoutTrialOutcome] = []
    journal_path = ws / "nightly_acceptance_journal.sqlite"
    with Journal(journal_path) as journal:
        for idx, raw_scen in enumerate(suite["heldout_scenarios"], start=1):
            scen = dict(raw_scen)
            run_id = f"acc-{new_version}-{idx:02d}-{time.time_ns()}"
            res, _ = _execute_order(driver, cand_source, scen, run_id, journal)
            unrec = unknown_result(res)
            acc_trials.append(
                HeldoutTrialOutcome(
                    trial_id=f"acc_{idx:02d}",
                    condition=str(scen.get("scenario_id") or scen.get("label") or f"heldout_{idx:02d}"),
                    evidence_source=str(res.get("evidence_source", driver.evidence_source)),
                    used_in_debugging=bool(scen.get("used_in_debugging", False)),
                    completed=bool(res.get("task_passed", False)),
                    wall_s=float(res.get("wall_s", 0.0)),
                    unknown_outcome=unrec,
                    duplicate_non_idempotent=bool(res.get("duplicate_non_idempotent", False)),
                    human_interventions=int(res.get("human_interventions", 0)),
                    delivery_error_mm=(res.get("oracle_post_run") or {}).get("delivery_error_mm"),
                )
            )

            if unrec:
                break

    report = evaluate_acceptance(artifact, config.acceptance, acc_trials)
    if any(trial.unknown_outcome for trial in acc_trials):
        report = replace(
            report, passed=False, queue_for_optimization=False,
            failure_reasons=(*report.failure_reasons, "Host outcome remains unresolved"),
        )
    return replace(report, qualification_suite=suite, workcell_binding=host_binding(driver, config, cap.discovered))


@workcell_operation
def run_nightly_evolution(
    driver: SceneHostDriver,
    config: SceneConfig,
    workspace_dir: str | Path,
    *,
    baseline_source: str,
    target_case: RegressionCase,
    regression_suite: RegressionSuite,
    release_registry: ReleaseRegistry,
    skill_store: SkillExperienceStore,
    heldout_scenarios: Sequence[Mapping[str, Any]],
    new_version: str,
    hypotheses: Sequence[RepairHypothesis] | None = None,
    candidate_sources: Mapping[str, str] | None = None,
    generator_fn: GeneratorFn | None = None,
    run_shadow_check: bool = True,
    max_candidates: int = 3,
    skill_measured_limits: Mapping[str, Any] | None = None,
    skill_known_failure_modes: Sequence[str] = (),
) -> dict[str, Any]:
    """Full nightly closed-loop evolution:
    RepairScreener -> Recorded-Data Shadow Check -> Independent Acceptance -> Release -> SkillExperience.
    """
    ws = Path(workspace_dir)
    heldout_scenarios = deepcopy(heldout_scenarios)
    screener = RepairScreener(ws, config, driver, regression_suite=regression_suite)
    screening = screener.screen_repair(
        baseline_source=baseline_source,
        case=target_case,
        hypotheses=hypotheses,
        candidate_sources=candidate_sources,
        generator_fn=generator_fn,
        max_candidates=max_candidates,
    )

    if screening.get("status") != "completed_with_recommendation" or not screening.get("recommended_candidate_id"):
        result = {
            "status": "no_promotable_candidate",
            "reason": screening.get("status"),
            "screening": screening,
            "shadow_check": None,
            "acceptance_report": None,
            "published_release": None,
            "skill_recorded": None,
        }
        _write_json_atomic(ws / "latest_nightly_evolution.json", result)
        return result

    cand_id = str(screening["recommended_candidate_id"])
    cand_source = screener.get_candidate_source(str(screening["screening_id"]), cand_id)

    # 1) Recorded-data shadow safety check (evidence_source='recorded_data', 0 actuation)
    shadow = run_recorded_shadow_check(config, cand_source) if run_shadow_check else None
    if shadow is not None and not shadow["all_passed"]:
        result = {
            "status": "blocked_by_recorded_shadow_check",
            "screening": screening,
            "shadow_check": shadow,
            "acceptance_report": None,
            "published_release": None,
            "skill_recorded": None,
        }
        _write_json_atomic(ws / "latest_nightly_evolution.json", result)
        return result

    # 2) Independent acceptance gate on held-out scenarios
    acc_report = qualify_policy(driver, config, ws, cand_source, new_version, heldout_scenarios, config.capabilities.required_methods)
    artifact = acc_report.artifact
    sdk_sha = artifact.sdk_contract_sha256
    if not acc_report.passed:
        result = {
            "status": "blocked_by_independent_acceptance",
            "screening": screening,
            "shadow_check": shadow,
            "acceptance_report": acc_report.to_dict(),
            "published_release": None,
            "skill_recorded": None,
        }
        _write_json_atomic(ws / "latest_nightly_evolution.json", result)
        return result

    # 3) Publish frozen release to ReleaseRegistry
    published = release_registry.publish(artifact, acc_report, version=new_version)

    # 4) Record verified SkillExperience with measured limits & regression anchors
    chosen_cand = next(c for c in screening["candidates"] if c["candidate_id"] == cand_id)
    measured = dict(skill_measured_limits or {})
    if target_case.scenario.fault_inject_slip_xy_m is not None:
        sx, sy = target_case.scenario.fault_inject_slip_xy_m
        measured.setdefault("verified_slip_mm", round(((sx * sx + sy * sy) ** 0.5) * 1000.0, 1))
    measured.setdefault("screening_mean_wall_s", round(float(chosen_cand.get("mean_wall_s", 0.0)), 4))
    measured.setdefault("acceptance_completion_rate", acc_report.completion_rate)

    skill = SkillExperience(
        skill_id=f"skill-{new_version}-{target_case.case_id}",
        title=f"Verified repair for {target_case.attribution_code} ({new_version})",
        guidance=f"Hypothesis '{chosen_cand['hypothesis_title']}' verified on {target_case.scenario.label} with 0 regressions.",
        task_name=config.task_name,
        required_methods=config.capabilities.required_methods,
        sdk_contract_sha256=sdk_sha,
        evidence_source=driver.evidence_source,
        verification_report_id=acc_report.report_id,
        verified=True,
        verified_at_utc=_utc_now(),
        applicability_notes=f"Promoted via RepairScreener ({screening['screening_id']}) + independent acceptance ({acc_report.report_id}).",
        measured_limits=measured,
        known_failure_modes=tuple(skill_known_failure_modes) or (target_case.attribution_code,),
        regression_case_ids=tuple(c.case_id for c in regression_suite.cases),
    )
    skill_store.add(skill)

    result = {
        "status": "promoted",
        "screening": screening,
        "shadow_check": shadow,
        "acceptance_report": acc_report.to_dict(),
        "published_release": published.to_dict(),
        "skill_recorded": skill.to_dict(),
        "finished_at_utc": _utc_now(),
    }
    _write_json_atomic(ws / "latest_nightly_evolution.json", result)
    return result
