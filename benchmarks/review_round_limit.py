"""Extend cap-limited review dialogues and compare both caps on one fresh MuJoCo panel."""
import argparse
import hashlib
import json
from pathlib import Path
import secrets

from benchmarks import reviewer_transfer as pilot
from benchmarks.review_calls import BudgetedCalls
from benchmarks.review_fingerprint import review_fingerprint
from trax.review_settings import review_round_limit


def dump(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def extend(record, direct, protocol, max_rounds):
    prefix = record["attempts"]
    responses = record["calls"]
    if len(prefix) != len(responses) or any(a["status"] != "completed" for a in prefix):
        raise ValueError("A cap-limited dialogue requires a complete saved prefix")
    spent = sum(a["wall_s"] for a in direct["attempts"] + prefix)
    budget = protocol["total_seconds_per_arm"] - spent
    if budget <= 0:
        raise ValueError("The archived dialogue has no remaining model time")
    live = BudgetedCalls(record["arm"], budget, protocol["seconds_per_call"], protocol["carbon_effort"])
    cursor = 0

    def resume(role, prompt):
        nonlocal cursor
        if cursor == len(prefix):
            print(f"New {role} turn {len(live.attempts) + 1}", flush=True)
            return live(role, prompt)
        attempt = prefix[cursor]
        if (role, hashlib.sha256(prompt.encode()).hexdigest()) != (attempt["role"], attempt["prompt_sha256"]):
            raise AssertionError("Archived call does not match the reconstructed role and prompt")
        response = responses[cursor]
        cursor += 1
        return response

    updated = pilot.review_draft(record["arm"], protocol["packet"], direct["policy"], direct["incumbent_checks"],
                                 max_rounds=max_rounds, invoke=resume)
    if cursor != len(prefix) or updated["rounds"][:len(record["rounds"])] != record["rounds"]:
        raise AssertionError("Archived round evidence diverged before the fork")
    return dict(updated, replicate=record["replicate"], attempts=prefix + live.attempts)


def run(source, output, max_rounds, layouts_per_family):
    max_rounds = review_round_limit(max_rounds)
    protocol_file = source / "protocol.json"
    protocol = json.loads(protocol_file.read_text())
    old_cap = protocol["max_review_rounds"]
    if max_rounds <= old_cap or layouts_per_family < 1:
        raise ValueError("Specify a higher round cap and a positive panel size")
    if pilot.mujoco.__version__ != protocol["mujoco"]:
        raise ValueError("The continuation must use the archived simulator version")
    if hashlib.sha256(Path(pilot.__file__).read_bytes()).hexdigest() != protocol["source_sha256"]:
        identity = protocol
        if "review_sha256" not in identity:
            identity = json.loads((source / "review-fingerprint.json").read_text())
        if (identity["source_sha256"] != protocol["source_sha256"]
                or identity["review_sha256"] != review_fingerprint(pilot)):
            raise ValueError("The archived review logic differs from the current implementation")
    original_file = source / "frozen.json"
    original = json.loads(original_file.read_text())
    retired = set(json.loads((source / "panel.json").read_text())["seeds"])
    seeds = sorted(secrets.SystemRandom().sample(range(1000, 2**31), layouts_per_family))
    while retired.intersection(seeds):
        seeds = sorted(secrets.SystemRandom().sample(range(1000, 2**31), layouts_per_family))
    output.mkdir(parents=True, exist_ok=False)
    commitment = hashlib.sha256(json.dumps(seeds).encode()).hexdigest()
    dump(output / "protocol.json", {
        "source_protocol_sha256": hashlib.sha256(protocol_file.read_bytes()).hexdigest(),
        "source_frozen_sha256": hashlib.sha256(original_file.read_bytes()).hexdigest(),
        "continuation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "old_cap": old_cap, "new_cap": max_rounds, "layouts_per_family": layouts_per_family,
        "families": protocol["families"], "seed_commitment": commitment,
        "continuation_rule": "Continue only incumbent_unresolved at the previous cap; preserve signed and interrupted decisions.",
        "budget": "Charge prior draft and reviewer call seconds. Apply the remaining arm deadline and original per-call limit.",
    })
    drafts = {r["replicate"]: r for r in original if r["arm"] == "direct"}
    updates = []
    for record in original:
        if record.get("selection") != "incumbent_unresolved":
            continue
        if len(record["rounds"]) != old_cap:
            raise ValueError("Unresolved dialogue did not reach the archived round cap")
        updates.append(extend(record, drafts[record["replicate"]], protocol, max_rounds))
    dump(output / "extensions.json", updates)
    fresh = {(r["replicate"], r["arm"]): r for r in updates}
    dump(output / "panel.json", {"seeds": seeds, "commitment": commitment})

    # Both caps see identical assignments. Identical policies can share a deterministic rollout.
    outcomes = {}
    rows = []
    systems = {}
    for record in original:
        arm, rep = record["arm"], record["replicate"]
        updated = fresh.get((rep, arm), record)
        old_policy, new_policy = record.get("policy"), updated.get("policy")
        counts = {"old_passed": 0, "new_passed": 0, "assigned": 0, "wins": 0, "losses": 0}
        for family in protocol["families"]:
            for seed in seeds:
                pair = []
                for policy in (old_policy, new_policy):
                    key = json.dumps(policy, sort_keys=True), family, seed
                    if key not in outcomes:
                        outcomes[key] = policy is not None and pilot.rollout(policy, family, seed)["passed"]
                    pair.append(outcomes[key])
                before, after = pair
                rows.append([arm, rep, family, seed, before, after])
                counts["assigned"] += 1
                counts["old_passed"] += before
                counts["new_passed"] += after
                counts["wins"] += after and not before
                counts["losses"] += before and not after
        systems.setdefault(arm, []).append(dict(replicate=rep, **counts))
    dump(output / "trials.json", {"columns": ["arm", "replicate", "family", "seed", "old_passed", "new_passed"], "rows": rows})
    dump(output / "summary.json", {"old_cap": old_cap, "new_cap": max_rounds, "systems": systems})
    for arm, reps in systems.items():
        print(arm, [(r["old_passed"], r["new_passed"], r["wins"], r["losses"]) for r in reps], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-rounds", type=int, help="Override the global policy-review setting for this continuation")
    parser.add_argument("--layouts-per-family", type=int, default=100)
    args = parser.parse_args()
    run(args.source, args.output, args.max_rounds, args.layouts_per_family)
