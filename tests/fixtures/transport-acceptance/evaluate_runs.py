"""Operator-only native outcome export and matched replay check. Run outside the prediction process."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from capture import case_id


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def native_labels(root, tasks, layouts):
    labels, provenance = {}, []
    for reset in sorted(root.glob("native/*/sim/reset.json")):
        meta = read(reset)
        task, layout = meta["task"], meta["layout_id"]
        # Operator checks that the benchmark success bit is exactly the single relation being scored.
        goal = Path(meta["bddl"]).read_text().partition("(:goal")[2].strip()
        if not re.fullmatch(
            r"\(And\s+\(In\s+\w+\s+\w+_contain_region\)\)\s*\)\s*\)",
            goal,
            re.IGNORECASE,
        ):
            raise ValueError("Native goal is not a single containment relation")
        truth = read(reset.parent / "operator_state.json")["reward"]["native_success"]
        native = read(reset.parent / "evaluation_outcome.json")
        row = read(root / f"2-{task}-{layout}.json")
        if (
            row["outcome"] != native
            or type(truth) is not bool
            or native["native_score"] != float(truth)
        ):
            raise ValueError("Inconsistent native adjudication")
        key = case_id(task, layout)
        if key in labels:
            raise ValueError("Duplicate native trial")
        labels[key] = truth
        provenance.append(
            {
                "case": key,
                "task": task,
                "layout": layout,
                "score": native["native_score"],
                "release_sent": any(
                    e["action"] == "release_and_observe"
                    and json.loads(e["result_preview"]).get("release_sent")
                    for e in row["trace"]
                ),
                "goal": goal.splitlines()[0],
                "policy_error": row["error"],
                "policy_sha256": row["policy_sha256"],
                "reference_sha256": row["reference_sha256"],
            }
        )
    if set(labels) != {
        case_id(f"libero_object_{i}", j) for i in tasks for j in layouts
    }:
        raise ValueError("Object panel incomplete")
    return labels, provenance


def trace(row):
    return [
        [entry[k] for k in ("action", "arguments", "state", "result_preview")]
        for entry in row["trace"]
    ]


def paired(root, prior):
    results = []
    for task in (0, 1, 7):
        for layout in (30, 31):
            name = f"2-libero_10_{task}-{layout}.json"
            old = read(prior / name)
            a, b = [
                read(root / f"long-{mode}" / name)
                for mode in ("available", "unavailable")
            ]
            calls = [
                [
                    d
                    for d in row["detections"]
                    if d.get("requested") == "fresh_destination"
                ]
                for row in (a, b)
            ]
            prefix_a, prefix_b = trace(a), trace(b)
            moves_after_missing = 0
            if calls[0]:
                cut = next(
                    i
                    for i, r in enumerate(a["trace"])
                    if r["action"] == "targets" and r["arguments"]["completed"]
                )
                prefix_a, prefix_b = prefix_a[:cut], prefix_b[:cut]
                if b["trace"][cut]["action"] != "targets":
                    raise ValueError(f"Expected the same destination lookup for {name}")
                moves_after_missing = sum(
                    not row["read_only"] for row in b["trace"][cut + 1 :]
                )
            if (
                a["error"]
                or b["error"]
                or moves_after_missing
                or a["outcome"]["native_score"] != old["outcome"]["native_score"]
                or trace(a) != trace(old)
                or prefix_a != prefix_b
                or a["waypoints"][: len(b["waypoints"])] != b["waypoints"]
                or [x["frame_pair_sha256"] for x in calls[0]]
                != [x["frame_pair_sha256"] for x in calls[1]]
            ):
                raise ValueError(f"Unmatched replay for {name}")
            releases = [
                sum(r["action"] == "release_and_observe" for r in row["trace"])
                for row in (a, b)
            ]
            results.append(
                {
                    "task": a["task"],
                    "layout": layout,
                    "requested_lookups": len(calls[0]),
                    "control_prefix_matches": True,
                    "actuation_after_missing_lookup": moves_after_missing,
                    "available_score": a["outcome"]["native_score"],
                    "unavailable_score": b["outcome"]["native_score"],
                    "release_calls": releases,
                    "unavailable_stop": b["result"]["reason"],
                }
            )
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--regression",
        action="store_true",
        help="Use prior Object receipts to verify the frozen regression replay",
    )
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    tasks, layouts = (
        ((2, 3, 8, 9), (30, 31)) if a.regression else ((0, 1, 4, 5), (32, 33))
    )
    labels, rows = native_labels(a.root / "run", tasks, layouts)
    for row in rows:
        f = a.root / "public" / (row["case"] + ".npz")
        row["observation_sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()
        if a.regression:
            name = f"2-{row['task']}-{row['layout']}.json"
            old, replay = read(a.prior / name), read(a.root / "run" / name)
            if any(
                old[k] != replay[k]
                for k in ("outcome", "detections", "waypoints", "result", "error")
            ) or trace(old) != trace(replay):
                raise ValueError(f"Regression control no longer reproduces {name}")
    write(a.out / "oracle.json", labels)
    write(a.out / "native.json", rows)
    if not a.regression:
        write(a.out / "requeries.json", paired(a.root, a.prior))


if __name__ == "__main__":
    main()
