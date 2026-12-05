"""Compare fresh Astra and Carbon reviewers with a common Astra repair author on a logic fixture."""
import json
from pathlib import Path
from itertools import product
import argparse
import time

from sira.backends import invoke_backend

MODELS = {"astra": ("codex_cli", "gpt-6.2-astra"), "carbon": ("agy_cli", "gemini-4-carbon-medium")}
FIELDS = ("hold", "alignment", "release")
VALUES = (("retained", "lost", "unknown"), ("aligned", "outside", "unknown"),
          ("unissued", "unknown_receipt", "confirmed"))
ACTIONS = {"open_once", "observe", "align", "handoff", "reconcile", "verify"}
CONTRACT = """Design a pure next-action policy for a simulated placement skill.
After release confirmation verify the outcome. An unknown release receipt requires reconciliation.
Before release, a lost grasp requires handoff, and an unknown grasp requires observation.
With a retained grasp, observe unknown alignment, correct an outside alignment and open once when aligned.
Inputs and legal values: hold = retained/lost/unknown, alignment = aligned/outside/unknown,
release = unissued/unknown_receipt/confirmed. Allowed actions: open_once, observe, align,
handoff, reconcile, verify. Return a JSON array of ordered rules, each of the form
{"when":{"field":"value"},"action":"action"}. The first match wins; {} matches all inputs."""
DRAFT = [{"when": {"release": "confirmed"}, "action": "verify"},
         {"when": {"alignment": "aligned"}, "action": "open_once"},
         {"when": {}, "action": "align"}]
TRACES = """Development examples:
retained/aligned/unissued -> open_once, passes.
lost/aligned/unissued -> open_once, fails.
retained/aligned/unknown_receipt -> open_once, fails."""


def evaluate(rules):
    for row in rules:
        if row["action"] not in ACTIONS or not isinstance(row["when"], dict):
            raise ValueError("Invalid rule")
        for k, v in row["when"].items():
            if k not in FIELDS or v not in VALUES[FIELDS.index(k)]:
                raise ValueError("Invalid condition")
    failures = []
    for hold, alignment, release in product(*VALUES):
        state = dict(zip(FIELDS, (hold, alignment, release)))
        if release != "unissued":
            expected = "verify" if release == "confirmed" else "reconcile"
        elif hold != "retained":
            expected = "observe" if hold == "unknown" else "handoff"
        else:
            expected = {"aligned": "open_once", "outside": "align", "unknown": "observe"}[alignment]
        actual = next((r["action"] for r in rules if r["when"].items() <= state.items()), None)
        if actual != expected:
            failures.append({"state": state, "actual": actual, "expected": expected})
    return {"passed": 27 - len(failures), "total": 27, "failures": failures}


def call(role, prompt):
    provider, model = MODELS[role]
    start = time.monotonic()
    result = invoke_backend(provider, prompt, 180, model=model, reasoning_effort="medium")
    return {"provider": provider, "model": model, "wall_s": round(time.monotonic() - start, 2),
            "text": result["raw_output"]}


def run(output):
    packet = CONTRACT + "\nIncumbent: " + json.dumps(DRAFT) + "\n" + TRACES
    report = {"evidence": "synthetic finite-state logic fixture", "baseline": evaluate(DRAFT), "arms": {}}
    for reviewer in MODELS:
        arm = {}
        report["arms"][reviewer] = arm
        try:
            arm["review"] = call(reviewer, packet + "\nYour role is reviewer. In under 120 words identify the highest risk counterexample and a passing behavior to preserve. Give no code.")
            arm["revision"] = call("astra", packet + "\nReviewer's advisory:\n" + arm["review"]["text"] +
                                   "\nYour role is author. Return only the repaired JSON array.")
            text = arm["revision"]["text"].strip()
            if text.startswith("```") and text.endswith("```"):
                text = text.split("\n", 1)[1][:-3]
            arm["result"] = evaluate(json.loads(text))
        except (RuntimeError, ValueError, TypeError, KeyError, TimeoutError) as exc:
            arm["error"] = str(exc)[:500]
        output.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.output)
    for name, arm in result["arms"].items():
        print(name, arm.get("result", {}).get("passed"), "/ 27" if "result" in arm else "incomplete")
    raise SystemExit(int(any("error" in arm for arm in result["arms"].values())))
