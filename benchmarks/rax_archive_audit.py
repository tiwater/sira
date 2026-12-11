"""Recompute the historical paired simulator comparison from individual trials."""
from collections import Counter
import hashlib
import json
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "benchmarks/receipts/trax-2.0-m1/libero-object-blind/tasks"


def audit():
    paired = Counter()
    tasks = []
    for i in range(10):
        path = TASKS / f"libero_object_t{i}.json"
        raw = path.read_bytes()
        trials = json.loads(raw)["trials"]
        methods = {}
        for method in ("craft_full", "rax_protocol"):
            rows = [r for r in trials if r["method_id"] == method]
            indexed = {r["init_idx"]: r["success"] for r in rows}
            if len(rows) != 10 or len(indexed) != 10 or not all(type(v) is bool for v in indexed.values()):
                raise ValueError(f"Incomplete or invalid trials for {path.name}: {method}")
            methods[method] = indexed
        a, b = methods.values()
        if a.keys() != b.keys():
            raise ValueError(f"Different initial states for {path.name}")
        paired.update((a[k], b[k]) for k in a)
        tasks.append({"task": path.stem, "sha256": hashlib.sha256(raw).hexdigest(),
                      "trax_successes": sum(a.values()), "rax_adapted_successes": sum(b.values())})
    wins, losses = paired[True, False], paired[False, True]
    n = wins + losses
    p = min(1, 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)
    return {"evidence": "archived LIBERO-Object simulator trials with task-specific development",
            "comparator": "local RAX-Protocol adaptation", "paired_trials": sum(paired.values()),
            "both_succeeded": paired[True, True], "both_failed": paired[False, False],
            "trax_only": wins, "rax_adapted_only": losses, "exact_mcnemar_p": p, "tasks": tasks}


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
