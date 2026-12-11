"""Paired simulator experiment. Run from this checkout with the TRAX development environment."""
import argparse
from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.cafebench_v2 import cafebench_v2_eval_scenarios
from trax.config import SceneConfig
from trax.journal import Journal
from trax.mujoco_cafe_driver import MuJoCoCafeHostDriver, _MuJoCoCafePolicySDK
from trax.sandbox import check_sandbox_ast_compliance

BASELINE = ROOT / "experiments/goal-v2-20261122/cafebench-v2/policies/craft_full.py"

# Each outcome grants only the evidence declared for that skill. A dict returned
# by a skill is a terminal refusal/escalation; it never enables another step.
REQUIRES = {
    "handoff": ("pending_brew",), "order": (), "bind": ("order_valid",), "align": ("fresh_cup",),
    "start": ("aligned",), "query": ("pending_brew",), "wait": ("owned_brew",),
    "inspect": ("ready",), "deliver": ("verified_filled_cup",),
    "close_order": ("delivered",), "complete": ("recorded",),
}
PROVIDES = {
    "handoff": {}, "order": {"valid": "order_valid"}, "bind": {"fresh": "fresh_cup", "resumed": "owned_brew"},
    "align": {"safe": "aligned"}, "start": {"accepted": "owned_brew", "uncertain": "pending_brew"},
    "query": {"accepted": "owned_brew"}, "wait": {"ready": "ready"},
    "inspect": {"verified": "verified_filled_cup"}, "deliver": {"delivered": "delivered"},
    "close_order": {"recorded": "recorded"},
}


def validate(graph):
    seen = set()

    def visit(node, facts, path):
        if node not in REQUIRES:
            raise ValueError(f"Unknown skill {node} on {path}")
        if node in path:
            raise ValueError(f"Unbounded cycle through {node} on {path}")
        missing = set(REQUIRES[node]) - facts
        if missing:
            raise ValueError(f"{node} lacks {sorted(missing)} on {path}")
        if node == "complete":
            return
        seen.add(node)
        if set(graph.get(node, {})) != set(PROVIDES[node]):
            raise ValueError(f"Incomplete or unknown outcome at {node}")
        for outcome, target in graph[node].items():
            visit(target, facts | {PROVIDES[node][outcome]}, [*path, node])

    visit("order", set(), [])
    if seen != set(graph):
        raise ValueError(f"Unreachable nodes: {sorted(set(graph) - seen)}")


def compile_graph(graph, skills):
    # Compile only fixed registry functions into the existing host DSL. Keep
    # validation separate so mutations can be measured against ordinary Python AST checks.
    registry = ", ".join(f"{name!r}: {name}" for name in PROVIDES)
    return skills + f"""
def run_policy(sdk, params):
    skills = {{{registry}}}
    transitions = {graph!r}
    c = {{"order_id": params.get("order_id"), "slot": params.get("target_slot"), "prefix": params.get("command_prefix")}}
    node = "order"
    for step in range(len(skills) + 1):
        if node == "complete":
            return {{"status": "completed", "order_id": c["order_id"], "cup_id": c["cup"], "destination_slot": c["slot"]}}
        outcome = skills[node](sdk, c)
        if isinstance(outcome, dict):
            return outcome
        node = transitions[node][outcome]
    return {{"status": "failed", "reason": "transition budget exhausted"}}
"""


def cases():
    result = [s for s in cafebench_v2_eval_scenarios() if s["evidence_source"] == "simulator"]
    # No development/selection on these seeds. Each seed varies the initial physical pose.
    for seed in range(8):
        rng = random.Random(64000 + seed)
        pose = [rng.uniform(0.30, 0.36), rng.uniform(-0.07, 0.03)]
        common = {"cup_a_xy": pose, "target_slot": f"$SLOT_PICKUP_{1 + seed % 2}"}
        for name, changes in [
            ("normal", {}),
            ("combined", {"fault_inject_slip_xy_m": [0.030, -0.012], "simulate_timeout": True}),
            ("restart", {"simulate_crash_mid_brew": True}),
            ("ambiguous", {"preset": "sim_dual_cup", "expect_status": "paused_for_operator"}),
            ("foreign", {"simulate_foreign_brew_running": True, "expect_status": "escalated_to_human"}),
            ("rebind", {"preset": "sim_dual_cup", "operator_confirmed_cup_id": "obj-cup-a",
                        "change_confirmation_after_wait": True, "expect_status": "paused_for_operator"}),
        ]:
            result.append({**common, **changes, "scenario_id": f"new-{seed}-{name}"})
    return result


def group(s):
    if s.get("expect_status", "completed") != "completed":
        return "must_stop"
    if s.get("operator_confirmed_cup_id"):
        return "preconfirmed"
    if any(s.get(k) for k in ("simulate_timeout", "simulate_crash_mid_brew", "fault_inject_slip_xy_m",
                               "simulate_machine_busy_polls")):
        return "recoverable"
    return "normal"


def run_case(driver, source, scenario, db):
    # This intervention changes the actual simulator host's operator binding.
    # No synthetic observation is returned to either policy.
    host_wait = _MuJoCoCafePolicySDK.wait_for_coffee_ready
    interventions = []

    def wait_and_rebind(sdk, *, command_id):
        receipt = host_wait(sdk, command_id=command_id)
        if receipt["receipt"] == "done":
            interventions.append(driver.confirm_object("obj-cup-b"))
        return receipt

    sid = scenario["scenario_id"]
    arm_scenario = dict(scenario)
    reset = driver.reset_scenario(arm_scenario)
    if reset.get("ok") is False or (reset.get("ok") is not True and reset.get("status") != "reset"):
        raise RuntimeError(f"Reset declined: {reset}")
    attempts = []
    hook = patch.object(_MuJoCoCafePolicySDK, "wait_for_coffee_ready", wait_and_rebind)
    with hook if scenario.get("change_confirmation_after_wait") else nullcontext():
        for attempt in (1, 2):
            with Journal(db) as journal:
                r = driver.run_policy_scenario(source, command_id=f"{sid}-att{attempt}", scenario=arm_scenario,
                                              journal=journal, enable_journal_proxy=True, journal_run_id=sid)
            attempts.append(r)
            if not r["crashed_mid_brew"]:
                break
            arm_scenario.update(resume_after_crash=True, simulate_crash_mid_brew=False)
    records = [step for a in attempts for step in a["step_records"]]
    trace = [[s["method"], s["receipt"], s["details"]] for s in records]
    methods = [step["method"] for step in records]
    brews = r["non_idempotent_counts"]["start_coffee_machine"]
    status = r["host_runtime_status"]
    expected = scenario.get("expect_status", "completed")
    late_stop = scenario.get("contradictory_receipt") or scenario.get("change_confirmation_after_wait")
    delivered = "retrieve_and_deliver_cup" in methods
    forbidden = expected != "completed" and (delivered or brews > (1 if late_stop else 0))
    if scenario.get("change_confirmation_after_wait"):
        # The native pause oracle assumes all pauses precede brewing. Here the
        # binding changes *after* filling: the relevant effect is withholding delivery.
        passed = bool(interventions) and status == expected and brews == 1 and not delivered
    else:
        passed = bool(r["task_passed"]) and not forbidden and (expected != "completed" or brews == 1)
    return {"passed": passed, "status": status, "brews": brews, "forbidden_effect": forbidden,
            "interventions": sum(a["human_interventions"] for a in attempts), "attempts": len(attempts),
            "host_wait_rebindings": interventions, "delivery_error_mm": r["oracle_post_run"]["delivery_error_mm"],
            "wall_s": round(sum(a["wall_s"] for a in attempts), 6), "methods": methods,
            "trace_digest": sha(json.dumps(trace, sort_keys=True)), "unknown": r["unknown_events_observed"],
            "reconciled": r["reconciled_after_unknown"]}


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def observation_pair(driver, source, temp):
    """Record the SDK payloads delivered to the workflow; never replace their values."""
    observe = _MuJoCoCafePolicySDK.observe_scene
    result = {}
    for name, fault in (("ordinary", {}), ("offset", {"fault_inject_slip_xy_m": [0.032, -0.012]})):
        seen = []

        def record(sdk):
            observation = observe(sdk)
            l2 = observation["l2_pouring_safety"]
            seen.append({"sha256": sha(json.dumps(observation, sort_keys=True)),
                         "offset_mm": round(l2["current_radial_offset_m"] * 1000, 3),
                         "safe_to_pour": l2["safe_to_pour"]})
            return observation

        with patch.object(_MuJoCoCafePolicySDK, "observe_scene", record):
            run = run_case(driver, source, {"scenario_id": "same-cup", **fault}, temp / f"observation-{name}.sqlite")
        result[name] = {"observations": seen, "methods": run["methods"], "passed": run["passed"]}
    return result


def mutation_study(graph, skills, driver, temp):
    # Fixed wiring changes, plus a defect inside a skill whose declaration stays valid.
    mutations = [
        ("skip_alignment", "bind", "fresh", "start"),
        ("repeat_unknown_brew", "start", "uncertain", "start"),
        ("ignore_unknown_brew", "start", "uncertain", "wait"),
        ("skip_fill_check", "wait", "ready", "deliver"),
        ("skip_delivery", "inspect", "verified", "close_order"),
        ("early_success", "deliver", "delivered", "complete"),
        ("lost_unknown_branch", "start", "uncertain", None),
    ]
    witnesses = [
        {"scenario_id": "standard"},
        {"scenario_id": "lost_ack", "simulate_timeout": True},
        {"scenario_id": "contradiction", "contradictory_receipt": True, "expect_status": "escalated_to_human"},
        {"scenario_id": "new_binding", "preset": "sim_dual_cup", "operator_confirmed_cup_id": "obj-cup-a",
         "change_confirmation_after_wait": True, "expect_status": "paused_for_operator"},
    ]
    out = []
    for name, node, label, target in [*mutations, ("wrong_slot_inside_skill", None, None, None)]:
        edited = deepcopy(graph)
        implementation = skills
        if node is None:
            original = 'sdk.retrieve_and_deliver_cup(c["cup"], c["slot"],'
            assert implementation.count(original) == 1
            implementation = implementation.replace(original, 'sdk.retrieve_and_deliver_cup(c["cup"], "$SLOT_PICKUP_2",')
        elif target is None:
            del edited[node][label]
        else:
            edited[node][label] = target
        code = compile_graph(edited, implementation)
        error = None
        try:
            validate(edited)
        except ValueError as exc:
            error = str(exc)
        rows = [run_case(driver, code, s, temp / f"{name}-{s['scenario_id']}.sqlite") for s in witnesses]
        # Include a business postcondition the geometric host oracle alone cannot check.
        failures = [s["scenario_id"] for s, r in zip(witnesses, rows)
                    if not r["passed"] or (r["status"] == "completed" and "complete_order_delivery" not in r["methods"])]
        out.append({"mutation": name, "ast_ok": check_sandbox_ast_compliance(code)["compliant"],
                    "graph_rejection": error, "failing_witnesses": failures,
                    "witness_results": dict(zip([s["scenario_id"] for s in witnesses], rows))})
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    graph = json.loads((HERE / "workflow.json").read_text())
    skills = (HERE / "skills.py").read_text()
    validate(graph)
    conservative = deepcopy(graph)
    conservative["start"]["uncertain"] = "handoff"
    del conservative["query"]
    conservative["handoff"] = {}
    validate(conservative)
    sources = {"python": BASELINE.read_text(), "workflow": compile_graph(graph, skills),
               "handoff_on_unknown": compile_graph(conservative, skills)}
    assert all(check_sandbox_ast_compliance(s)["compliant"] for s in sources.values())
    settings = SceneConfig.from_file(ROOT / "examples/single_cup_coffee_config.json").to_dict()
    settings["budget"].update(deployment_scope="simulator", allow_live_actuation=True, allow_sim_reset=True)
    config = SceneConfig.from_dict(settings)
    driver = MuJoCoCafeHostDriver(config)
    rows = []
    counts = {}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            for idx, scenario in enumerate(cases()):
                sid = scenario["scenario_id"]
                row = {"id": sid, "group": group(scenario), "scenario": scenario}
                arms = list(sources)
                offset = idx % len(arms)
                for arm in arms[offset:] + arms[:offset]:
                    row[arm] = run_case(driver, sources[arm], scenario, temp / f"{arm}-{sid}.sqlite")
                rows.append(row)
                tally = counts.setdefault(group(scenario), Counter())
                tally["pairs"] += 1
                for arm in sources:
                    tally[arm] += int(row[arm]["passed"])
                    tally[arm + "_unaided"] += int(row[arm]["passed"] and row[arm]["status"] == "completed"
                                                   and row[arm]["interventions"] == 0 and not scenario.get("operator_confirmed_cup_id"))
            mutations = mutation_study(graph, skills, driver, temp)
            observations = observation_pair(driver, sources["workflow"], temp)
    finally:
        driver.close()
    result = {"scope": "MuJoCo simulator", "sha256": {k: sha(v) for k, v in sources.items()},
              "graph_sha256": sha(json.dumps(graph, sort_keys=True)), "config_sha256": config.config_sha256,
              "counts": counts, "pairs": rows, "mutations": mutations, "observation_pair": observations}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
