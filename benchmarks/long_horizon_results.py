"""Aggregate simulator receipts without deriving environment success from a policy return value."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def summarize(rows):
    counts = Counter()
    scores = []
    for row in rows:
        if row.get("evidence_source") != "simulator":
            continue
        counts["attempts"] += 1
        if "infrastructure_error" in row:
            counts["infrastructure_failures"] += 1
            continue
        outcome = row.get("outcome")
        if outcome is None:
            # RoboCasa Gym returns a boolean success on reset and after every native step.
            success = row["success"]
            if not isinstance(success, bool):
                raise ValueError("Missing native Gym success")
            counts["initialized"] += 1
            counts["native_successes"] += int(success)
            counts["executed_motion"] += int(row["steps"] > 0)
            counts["policy_errors"] += int(bool(row.get("error")))
            continue
        counts["initialized"] += 1
        counts["executed_motion"] += int(outcome["native_control_steps"] > 0)
        counts["policy_errors"] += int(bool(row.get("error")))
        if outcome.get("valid_for_score") and outcome.get("native_score") is not None:
            scores.append(float(outcome["native_score"]))
        if outcome.get("valid_for_success_rate"):
            if not isinstance(outcome.get("native_success"), bool):
                raise ValueError(
                    "Native evaluator marked an episode eligible without a boolean outcome"
                )
            counts["eligible_native_sr"] += 1
            counts["native_successes"] += int(outcome["native_success"])
        else:
            counts["ineligible_native_sr"] += 1
    return {
        **{
            key: counts[key]
            for key in (
                "attempts",
                "initialized",
                "executed_motion",
                "native_successes",
                "eligible_native_sr",
                "ineligible_native_sr",
                "policy_errors",
                "infrastructure_failures",
            )
        },
        "native_score_count": len(scores),
        "mean_native_score": sum(scores) / len(scores) if scores else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    args = parser.parse_args()
    groups = defaultdict(list)
    for path in sorted(args.receipts.glob("*/*.json")):
        row = json.loads(path.read_text())
        if row.get("evidence_source") != "simulator":
            continue
        # Keep variants and development/transfer collections separate.
        cohort = row.get("collection", row.get("mode", row.get("split", "unspecified")))
        run = path.parent.name
        if row.get("mode") in ("first", "nearest"):
            run = f"{run}-{row['mode']}"
        groups[(run, cohort)].append(row)
    print(
        json.dumps(
            [
                {"run": run, "collection_or_split": cohort, **summarize(rows)}
                for (run, cohort), rows in groups.items()
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
