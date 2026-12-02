"""Paired MuJoCo pilot of policy review. Generation finishes before any panel rollout."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import secrets
import sys

import mujoco
import numpy as np

from benchmarks.cross_model_review import call
from benchmarks.review_calls import BudgetedCalls
from benchmarks.review_fingerprint import review_fingerprint
from benchmarks.reviewer_report import summarize
from trax.review_settings import review_round_limit

ARMS = ("direct", "astra", "carbon")
FAMILIES = ("return_to_station", "track_moving_station", "three_station_transfer")
DRAFT = {"kp": 12, "kd": 1.5, "ki": 0, "feedforward": 0}
BOUNDS = {"kp": (0, 120), "kd": (0, 30), "ki": (0, 40), "feedforward": (0, 2)}
CONTRACT = """Repair a planar Cartesian force controller in MuJoCo. Two orthogonal slide joints,
mass 0.7 to 2.5 kg, passive damping 0.1 to 0.6, unknown fixed external force up to 0.65 N/axis.
At 100 Hz you have measured position, velocity, current goal and goal velocity. The same
controller is reused through goal changes. Each axis runs
force=clip(kp*(goal-x)+kd*(feedforward*goal_velocity-v)+ki*integral,-6,6).
Integral of position error is clipped to +/-0.25 and cleared on segment transitions.
Qualify each segment by holding position error <0.035 m and relative speed <0.08 m/s
throughout the final 0.20 s. Missing any segment fails the episode.
Choose a single set of four real coefficients for all contexts. No task IDs or branches.
Allowed ranges: kp [0,120], kd [0,30], ki [0,40], feedforward [0,2]."""


def rollout(policy, family, seed):
    rng = random.Random(seed)
    mass, damping = rng.uniform(.7, 2.5), rng.uniform(.1, .6)
    force = np.array([rng.uniform(-.65, .65) for _ in range(2)])
    xml = f"""<mujoco><option timestep="0.01" gravity="0 0 0"/><worldbody><body>
      <joint type="slide" axis="1 0 0" damping="{damping}"/>
      <joint type="slide" axis="0 1 0" damping="{damping}"/>
      <geom type="sphere" size="0.05" mass="{mass}"/></body></worldbody></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    points = [np.array([rng.uniform(-.55, .55) for _ in range(2)]) for _ in range(3)]
    speed = np.zeros(2)
    if family == "development":
        segments = [(points[0], 230)]
    elif family == "development_step_change":
        segments = [(points[0], 175), (points[1], 140)]
    elif family == "return_to_station":
        segments = [(points[0], 135), (np.zeros(2), 145)]
    elif family == "track_moving_station":
        speed = np.array([rng.uniform(-.17, .17) for _ in range(2)])
        segments = [(points[0], 190)]
    elif family == "three_station_transfer":
        segments = [(p, 160) for p in points]
    else:
        raise ValueError(family)
    checks = []
    for origin, ticks in segments:
        integral = np.zeros(2)
        end_errors = []
        for tick in range(ticks):
            error = origin + speed*tick*.01 - data.qpos
            integral = np.clip(integral + error*.01, -.25, .25)
            control = policy["kp"]*error + policy["kd"]*(policy["feedforward"]*speed-data.qvel) + policy["ki"]*integral
            data.qfrc_applied[:] = np.clip(control, -6, 6) + force
            mujoco.mj_step(model, data)
            if tick >= ticks-20:
                end_errors.append((np.linalg.norm(origin+speed*(tick+1)*.01-data.qpos),
                                   np.linalg.norm(speed-data.qvel)))
        checks.append({"max_error_m": float(max(e[0] for e in end_errors)),
                       "max_relative_speed": float(max(e[1] for e in end_errors))})
    return {"passed": all(x["max_error_m"] < .035 and x["max_relative_speed"] < .08 for x in checks),
            "segments": checks}


def decode(text):
    raw = text.strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw.split("\n", 1)[1][:-3]
    obj = json.loads(raw)
    if not isinstance(obj, dict) or obj.keys() != BOUNDS.keys():
        raise ValueError("Invalid policy schema")
    for key, (lo, hi) in BOUNDS.items():
        if type(obj[key]) not in (float, int) or not lo <= obj[key] <= hi:
            raise ValueError("Out-of-range coefficient")
    return obj


def case_result(policy, family, seed):
    return {"case": f"{family}/{seed}", **rollout(policy, family, seed)}


def development_checks(policy):
    return [case_result(policy, family, seed)
            for family in ("development", "development_step_change") for seed in range(5)]


PROBES = {"stationary": "development", "goal_change": "development_step_change"}


def development_probe(policy, probe):
    return [case_result(policy, PROBES[probe], seed) for seed in range(10, 30)]


def indexed_checks(rows):
    cases = {}
    for row in rows:
        key = row["case"]
        if not isinstance(key, str) or not key or key in cases or type(row["passed"]) is not bool:
            raise ValueError("Invalid or duplicate development case")
        cases[key] = row
    if not cases:
        raise ValueError("Empty development panel")
    return cases


def evidence(rows):
    """Keep full measurements in the receipt and a few concrete witnesses in the dialogue."""
    cases = indexed_checks(rows)
    failed = [r for r in cases.values() if not r["passed"]]
    passed = [r for r in cases.values() if r["passed"]]
    return {"passed": len(passed), "total": len(cases), "failing_examples": failed[:3],
            "passing_control": passed[:1]}


def parse_verdict(text, choices):
    raw = text.strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw.split("\n", 1)[-1][:-3]
    verdict = json.loads(raw)
    if not isinstance(verdict, dict) or verdict.get("decision") not in choices:
        raise ValueError("Missing or invalid verdict")
    if not isinstance(verdict.get("reason"), str) or not verdict["reason"].strip():
        raise ValueError("Missing rationale")
    return verdict


def review_draft(arm, packet, incumbent, checks, *, invoke=call, screen=development_checks,
                 probe=development_probe, max_rounds):
    if max_rounds < 1:
        raise ValueError("Expected at least one review round")
    record = {"arm": arm, "incumbent": incumbent, "policy": incumbent, "calls": [], "rounds": [],
              "consensus": False, "max_rounds": max_rounds, "probe_checks": {}}
    context = packet + "\nFrozen Astra policy: " + json.dumps(incumbent)
    history = []
    def ask(role, prompt):
        response = invoke(role, prompt)
        record["calls"].append(response)
        return response["text"]

    def sign(role, dialogue, sha):
        vote = parse_verdict(ask(role, dialogue + '\nConsidering the measured gains, losses and remaining risks, '
            'sign or challenge this exact resolution. A changed policy needs a gain and zero losses. '
            'Return only JSON {"decision":"agree" or "challenge","reason":"specific rationale",'
            '"policy_sha256":"' + sha + '"}.'),
            ("agree", "challenge"))
        if vote.get("policy_sha256") != sha:
            raise ValueError("Signoff fingerprint mismatch")
        return vote

    try:
        context += "\nInitial development screen: " + json.dumps(evidence(checks))
        advisory = parse_verdict(ask(arm, context + '\nAs reviewer, identify a falsifiable concern. Pick '
            'one diagnostic: stationary holds or goal changes on additional development seeds. '
            'Predict the observable failure and name a passing behavior to preserve. Do not prescribe gains. '
            'Return only JSON {"decision":"stationary" or "goal_change","reason":"prediction and control"}.'),
            tuple(PROBES))
        probe_name = advisory["decision"]
        extra = probe(incumbent, probe_name)
        record["probe_checks"][probe_name] = extra
        reference = indexed_checks(checks + extra)
        context += "\nMeasured reviewer probe: " + json.dumps(evidence(extra))
        history.append({"review": advisory})
        for number in range(1, max_rounds + 1):
            turn = {"round": number}
            record["rounds"].append(turn)
            dialogue = context + "\nDialogue: " + json.dumps(history)
            author = parse_verdict(ask("astra", dialogue +
                '\nAs author, assess the concern against the measurements. Endorse keeping the draft '
                'or propose a specific change. Explain the mechanism and the risk to passing cases. '
                'Return JSON {"decision":"keep" or "revise","reason":"rationale",'
                '"policy":null for keep or the complete coefficient object}.'),
                ("keep", "revise"))
            turn["author"] = author
            if author["decision"] == "keep" and author.get("policy") is not None:
                raise ValueError("Keep decision contains an edit")
            candidate = incumbent if author["decision"] == "keep" else decode(json.dumps(author["policy"]))
            fingerprint = hashlib.sha256(json.dumps(candidate, sort_keys=True).encode()).hexdigest()
            turn["policy_sha256"] = fingerprint
            changed = candidate != incumbent
            results = indexed_checks(screen(candidate) + probe(candidate, probe_name)) if changed else reference
            if results.keys() != reference.keys():
                raise ValueError("Development case identities differ")
            gains = [k for k in reference if results[k]["passed"] and not reference[k]["passed"]]
            losses = [k for k in reference if reference[k]["passed"] and not results[k]["passed"]]
            eligible = not changed or (bool(gains) and not losses)
            turn.update(candidate_checks=list(results.values()), gains=gains, losses=losses)
            history.append({"author": author, "policy_sha256": fingerprint,
                            "gained_cases": gains, "lost_cases": losses, "eligible": eligible,
                            "candidate_evidence": evidence(results.values())})
            dialogue = context + "\nDialogue and paired screen: " + json.dumps(history)
            reviewer = sign(arm, dialogue + "\nYou are the reviewer.", fingerprint)
            turn["reviewer"] = reviewer
            history.append({"reviewer": reviewer})
            if reviewer["decision"] != "agree" or not eligible:
                continue
            if changed:
                final = sign("astra", dialogue + "\nReviewer signoff: " + json.dumps(reviewer)
                             + "\nYou are the author. Reassess your own edit after seeing its results.", fingerprint)
                turn["author_signoff"] = final
                history.append({"author_signoff": final})
                if final["decision"] != "agree":
                    continue
            record.update(consensus=True, policy=candidate, selection=(
                "accepted_after_screen" if changed else "agreed_to_keep"))
            return record
        record["selection"] = "incumbent_unresolved"
    except (TimeoutError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        record.update(selection="incumbent_after_error", error=str(exc)[:200])
    return record


def run(out, max_rounds=None, replicates=3, total_s=480, per_call_s=200, carbon_effort="medium"):
    max_rounds = review_round_limit(max_rounds)
    if replicates < 1 or total_s <= 0 or per_call_s <= 0:
        raise ValueError("Replicates and budgets must be positive")
    out.mkdir(exist_ok=False, parents=True)
    seeds = sorted(secrets.SystemRandom().sample(range(1000, 2**31), 12))
    commitment = hashlib.sha256(json.dumps(seeds).encode()).hexdigest()
    dev = [rollout(DRAFT, "development", i) for i in range(5)]
    packet = CONTRACT + "\nIncumbent: " + json.dumps(DRAFT) + "\nSingle-station development traces: " + json.dumps(dev)
    spec = {"evidence": "planar slide simulator pilot", "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "review_sha256": review_fingerprint(sys.modules[__name__]),
            "mujoco": mujoco.__version__, "packet": packet, "families": FAMILIES, "seed_commitment": commitment,
            "replicates": replicates, "arms": ARMS, "max_review_rounds": max_rounds,
            "total_seconds_per_arm": total_s, "seconds_per_call": per_call_s, "carbon_effort": carbon_effort}
    (out/"protocol.json").write_text(json.dumps(spec, indent=2))
    candidates = []
    for rep in range(spec["replicates"]):
        direct = BudgetedCalls("direct", total_s, per_call_s)
        record = {"attempts": direct.attempts, "replicate": rep, "arm": "direct", "calls": []}
        try:
            author = direct("astra", packet + "\nAs policy author return only the JSON coefficient object.")
            record["calls"].append(author)
            record["policy"] = decode(author["text"])
        except (TimeoutError, RuntimeError, ValueError) as exc:
            record["error"] = str(exc)[:200]
        candidates.append(record)
        checks = development_checks(record["policy"]) if "policy" in record else []
        record["incumbent_checks"] = checks
        for arm in (("astra", "carbon") if rep % 2 == 0 else ("carbon", "astra")):
            remaining = total_s - sum(a["wall_s"] for a in direct.attempts)
            if checks and remaining > 0:
                calls = BudgetedCalls(arm, remaining, per_call_s, carbon_effort)
                reviewed = review_draft(arm, packet, record["policy"], checks, max_rounds=max_rounds, invoke=calls)
                reviewed["attempts"] = calls.attempts
            else:
                reviewed = {"arm": arm, "calls": [], "attempts": [], "selection": "review_unavailable",
                            "error": "No valid author draft or review time remaining"}
                if checks:
                    reviewed["policy"] = record["policy"]
            candidates.append(dict(replicate=rep, **reviewed))
            (out/"frozen.json").write_text(json.dumps(candidates, indent=2))
            print(rep, arm, reviewed["selection"], flush=True)

    spec["seeds"] = seeds
    (out/"panel.json").write_text(json.dumps({"seeds": seeds, "commitment": commitment}, indent=2))
    rows = []
    for family in FAMILIES:
        for seed in spec["seeds"]:
            base = rollout(DRAFT, family, seed)["passed"]
            for record in candidates:
                r = rollout(record["policy"], family, seed) if "policy" in record else {"passed": False, "segments": []}
                rows.append(dict(arm=record["arm"], replicate=record["replicate"], family=family, seed=seed, baseline=base, **r))
    (out/"trials.json").write_text(json.dumps(rows, indent=2))
    summary = summarize(spec, candidates, rows)
    (out/"summary.json").write_text(json.dumps(summary, indent=2))
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        print(arm, sum(r["passed"] for r in group), "/", len(group))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-review-rounds", type=int, help="Override the global policy-review setting for this run")
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--total-seconds", type=float, default=480)
    parser.add_argument("--per-call-seconds", type=float, default=200)
    parser.add_argument("--carbon-effort", choices=("medium", "low"), default="medium")
    args = parser.parse_args()
    run(args.output, args.max_review_rounds, args.replicates, args.total_seconds, args.per_call_seconds, args.carbon_effort)
