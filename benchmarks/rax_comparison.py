"""Score a complete, evaluator-owned panel. See docs/rax-comparison.md."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re

ARMS = ("trax_replay", "trax_recovery", "rax")
OUTCOMES = ("success", "failure", "timeout", "handoff", "error")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def score(manifest_bytes, commitment, trials):
    require(hashlib.sha256(manifest_bytes).hexdigest() == commitment, "Manifest differs from commitment")
    plan = json.loads(manifest_bytes)
    require(plan["evidence_source"] == "simulator", "Expected simulator panel")
    require(digest(plan["contract_sha256"]), "Missing frozen contract")
    arms = plan["systems"]
    require(set(arms) == set(ARMS), "Incorrect comparison arms")
    require(arms["rax"]["implementation"] == "author_release", "Official RAX required")
    require(all(digest(a["system_sha256"]) for a in arms.values()), "Missing system fingerprint")
    require(len({a["system_sha256"] for a in arms.values()}) == 3, "Indistinguishable system fingerprints")
    skills = arms["trax_replay"]["skills_sha256"]
    require(digest(skills) and arms["trax_recovery"]["skills_sha256"] == skills, "TRAX skill libraries differ")
    cases = {}
    for case in plan["cases"]:
        key, family = case["id"], case["family"]
        require(isinstance(key, str) and key.strip() and key not in cases, "Missing or duplicate case")
        require(isinstance(family, str) and family.strip(), "Missing task family")
        cases[key] = family
    require(bool(cases), "Empty panel")
    results = {arm: {} for arm in ARMS}
    for row in trials:
        arm, key = row["arm"], row["case"]
        require(arm in results and key in cases and key not in results[arm], "Unexpected or duplicate trial")
        require(row["manifest_sha256"] == commitment and row["contract_sha256"] == plan["contract_sha256"]
                and row["system_sha256"] == arms[arm]["system_sha256"], "Trial configuration mismatch")
        require(row["outcome"] in OUTCOMES, "Invalid terminal outcome")
        for field in ("wall_s", "cost_usd"):
            v = row[field]
            require(type(v) in (float, int) and math.isfinite(v) and v >= 0, "Invalid " + field)
        results[arm][key] = row

    totals = {}
    for arm, rows in results.items():
        require(rows.keys() == cases.keys(), "Incomplete panel for " + arm)
        counts = Counter(row["outcome"] for row in rows.values())
        times = sorted(row["wall_s"] for row in rows.values() if row["outcome"] == "success")
        totals[arm] = {"assigned": len(rows), "outcomes": {k: counts[k] for k in OUTCOMES},
                       "p95_success_s": times[math.ceil(.95 * len(times)) - 1] if times else None,
                       "usd_per_assignment": sum(r["cost_usd"] for r in rows.values()) / len(rows)}

    def compare(left, right):
        families = defaultdict(list)
        for key, family in cases.items():
            families[family].append(int(results[left][key]["outcome"] == "success")
                                    - int(results[right][key]["outcome"] == "success"))
        deltas = {f: sum(v) / len(v) for f, v in sorted(families.items())}
        return {"family_deltas": deltas, "mean_family_delta": sum(deltas.values()) / len(deltas),
                "wins": sum(v.count(1) for v in families.values()),
                "losses": sum(v.count(-1) for v in families.values())}

    return {"manifest_sha256": commitment, "systems": totals,
            "primary_recovery_vs_rax": compare("trax_recovery", "rax"),
            "secondary_recovery_vs_replay": compare("trax_recovery", "trax_replay")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("commitment", help="SHA-256 independently recorded before task reveal")
    parser.add_argument("trials", type=Path, help="Evaluator JSONL with one terminal receipt per assignment")
    args = parser.parse_args()
    try:
        report = score(args.manifest.read_bytes(), args.commitment,
                       (json.loads(line) for line in args.trials.read_text().splitlines()))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(2, f"Panel rejected: {exc}\n")
    print(json.dumps(report, indent=2, allow_nan=False))
