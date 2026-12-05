"""Score one blinded containment decision per case, with explicit abstention and missing coverage."""

import argparse
import json
from collections import Counter
from pathlib import Path


def score(oracle, submissions):
    decisions = {}
    for row in submissions:
        key, value = row["case"], row["decision"]
        if key in decisions or key not in oracle:
            raise ValueError(f"Duplicate or unexpected case {key}")
        if value not in ("yes", "no", "unknown", "unavailable"):
            raise ValueError(f"Invalid decision {value}")
        decisions[key] = value
    if not oracle or any(type(label) is not bool for label in oracle.values()):
        raise ValueError("Expected nonempty boolean native labels")
    counts = Counter()
    for key, label in oracle.items():
        counts["positive" if label else "negative"] += 1
        decision = decisions.get(key, "missing")
        if decision == "yes":
            counts["true_positive" if label else "false_positive"] += 1
        elif decision == "no":
            counts["false_negative" if label else "true_negative"] += 1
        else:
            counts[decision] += 1
            counts[
                "positive_without_decision" if label else "negative_without_decision"
            ] += 1
    output = {
        k: counts[k]
        for k in (
            "positive",
            "negative",
            "true_positive",
            "false_positive",
            "false_negative",
            "true_negative",
            "unknown",
            "unavailable",
            "missing",
            "positive_without_decision",
            "negative_without_decision",
        )
    }
    output["cases"] = len(oracle)
    output["answered"] = len(oracle) - sum(
        counts[k] for k in ("unknown", "missing", "unavailable")
    )
    output["coverage"] = output["answered"] / len(oracle)
    output["positive_recall_over_all_positives"] = (
        counts["true_positive"] / counts["positive"] if counts["positive"] else None
    )
    output["negative_recall_over_all_negatives"] = (
        counts["true_negative"] / counts["negative"] if counts["negative"] else None
    )
    output["withheld_views_gate"] = counts["unknown"] == len(oracle)
    # Smoke gate for this small panel. Report skip/unknown separately from wrong claims.
    output["demonstrated_both_classes_without_error"] = bool(
        counts["true_positive"]
        and counts["true_negative"]
        and not (
            counts["false_positive"]
            or counts["false_negative"]
            or counts["missing"]
            or counts["unavailable"]
        )
    )
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("oracle", type=Path)
    p.add_argument("predictions", type=Path)
    p.add_argument(
        "--baseline",
        type=Path,
        help="Compare class-specific coverage and errors with a frozen JSONL submission",
    )
    p.add_argument("--require-gate", action="store_true")
    p.add_argument(
        "--withheld-views",
        action="store_true",
        help="Score an initial-only intervention; every case must explicitly abstain",
    )
    args = p.parse_args()
    oracle = json.loads(args.oracle.read_text())

    def read_predictions(path):
        return [json.loads(line) for line in path.read_text().splitlines()]

    result = score(oracle, read_predictions(args.predictions))
    if args.baseline:
        baseline = score(oracle, read_predictions(args.baseline))
        result["baseline_nonregression"] = all(
            result[k] >= baseline[k] for k in ("true_positive", "true_negative")
        ) and all(
            result[k] <= baseline[k]
            for k in ("false_positive", "false_negative", "missing", "unavailable")
        )
    print(json.dumps(result, indent=2))
    gate = (
        "withheld_views_gate"
        if args.withheld_views
        else "demonstrated_both_classes_without_error"
    )
    if args.require_gate and not (
        result[gate] and result.get("baseline_nonregression", True)
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
