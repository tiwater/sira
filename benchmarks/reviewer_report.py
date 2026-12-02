"""Paired descriptive outcomes and observed model-call time for frozen review arms."""

import math
from statistics import median


def _design_levels(values, name, kind):
    if not isinstance(values, (tuple, list)) or not values:
        raise ValueError(f"Empty or invalid {name}")
    if any(type(value) is not kind for value in values) or len(set(values)) != len(values):
        raise ValueError(f"Invalid or duplicate {name}")
    return values


def _model_cost(candidate):
    attempts = candidate.get("attempts")
    if not isinstance(attempts, list):
        raise ValueError("Missing model attempt ledger")
    seconds = []
    for attempt in attempts:
        duration = attempt.get("wall_s") if isinstance(attempt, dict) else None
        if type(duration) not in (int, float) or not math.isfinite(duration) or duration < 0:
            raise ValueError("Invalid model attempt duration")
        seconds.append(duration)
    return len(attempts), math.fsum(seconds)


def summarize(spec, candidates, rows):
    """Score the exact assigned panel. Review ledgers contain only post-draft calls."""
    arms = _design_levels(spec["arms"], "arm", str)
    families = _design_levels(spec["families"], "family", str)
    seeds = _design_levels(spec["seeds"], "seed", int)
    count = spec["replicates"]
    if "direct" not in arms or type(count) is not int or count < 1:
        raise ValueError("A direct author and positive replicate count are required")

    assigned_drafts = {(arm, rep) for arm in arms for rep in range(count)}
    costs = {}
    for candidate in candidates:
        arm, rep = candidate["arm"], candidate["replicate"]
        key = arm, rep
        if type(rep) is not int or key not in assigned_drafts or key in costs:
            raise ValueError(f"Unexpected or duplicate draft {key}")
        costs[key] = _model_cost(candidate)
    if costs.keys() != assigned_drafts:
        raise ValueError("Missing assigned draft ledger")

    cases = {(rep, family, seed) for rep in range(count) for family in families for seed in seeds}
    outcomes = {arm: {} for arm in arms}
    for row in rows:
        arm, rep, family, seed = row["arm"], row["replicate"], row["family"], row["seed"]
        case = rep, family, seed
        if type(rep) is not int or type(seed) is not int or arm not in outcomes or case not in cases:
            raise ValueError(f"Unexpected trial {arm} {case}")
        if case in outcomes[arm] or type(row["passed"]) is not bool:
            raise ValueError(f"Duplicate or invalid trial {arm} {case}")
        outcomes[arm][case] = row["passed"]
    for arm, trials in outcomes.items():
        if trials.keys() != cases:
            raise ValueError(f"Incomplete paired panel for {arm}")

    systems = {}
    for arm, trials in outcomes.items():
        replicates = []
        for rep in range(count):
            calls, seconds = costs[arm, rep]
            if arm != "direct":
                author_calls, author_seconds = costs["direct", rep]
                calls += author_calls
                seconds += author_seconds
            passed = sum(v for (r, _, _), v in trials.items() if r == rep)
            replicates.append({
                "replicate": rep, "passed": passed, "all_layouts_passed": passed == len(families) * len(seeds),
                "assigned": len(families) * len(seeds),
                "attempted_model_calls": calls, "model_wall_s": round(seconds, 3),
            })
        systems[arm] = {
            "passed": sum(trials.values()), "assigned": len(trials),
            "all_layouts_passed": all(trials.values()),
            "wins_vs_direct": sum(v and not outcomes["direct"][k] for k, v in trials.items()),
            "losses_vs_direct": sum(not v and outcomes["direct"][k] for k, v in trials.items()),
            "passed_by_family": {family: sum(v for (_, f, _), v in trials.items() if f == family)
                                 for family in families},
            "attempted_model_calls": sum(rep["attempted_model_calls"] for rep in replicates),
            "total_model_wall_s": round(math.fsum(rep["model_wall_s"] for rep in replicates), 3),
            "median_model_wall_s_per_draft": round(median(rep["model_wall_s"] for rep in replicates), 3),
            "replicates": replicates,
        }

    return {
        "case_layouts": len(families) * len(seeds),
        "draft_replicates": count,
        "systems": systems,
        "accounting": "Per-arm model time includes shared author generation and every recorded attempt, including failures. Summing across arms counts the common draft repeatedly.",
        "interpretation": "Descriptive paired comparisons reuse the same family/seed cases across drafts.",
    }
