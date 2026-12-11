"""One-round Door/Nut repair ablation. Run prepare, generate, then evaluate in order."""
import argparse
import json
from pathlib import Path

from sira.contracts import digest
from sira.llm import make_live_llm_fn
from .cafebench import _write_json_atomic
from .robosuite_bench import _paired_operation_evidence, _robo_craft_prompt, run_robosuite_rollout

TASKS = ("Door", "NutAssemblySquare")
ARMS = ("tail", "pair")
DEV = tuple(range(301, 311))
HELD_OUT = tuple(range(401, 421))
MODEL = "gpt-6-astra"
POLICIES = Path(__file__).resolve().parents[1] / "benchmarks/receipts/trax-2.0-m1/robosuite-v4/policies"


def paired_counts(before: dict[int, bool], after: dict[int, bool]) -> dict:
    if before.keys() != after.keys():
        raise ValueError("Mismatched seed sets")
    return {
        "fixed": sorted(k for k in before if not before[k] and after[k]),
        "broken": sorted(k for k in before if before[k] and not after[k]),
        "passed": sum(after.values()),
        "total": len(after),
    }


def evaluate_source(task: str, source: str, seeds: tuple[int, ...]) -> dict[int, bool]:
    return {seed: run_robosuite_rollout(task, seed, source)["turn1_success"] for seed in seeds}


def run(stage: str, out: Path, task: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    baseline = (POLICIES / f"{task}_craft_full.py").read_text()
    if stage == "prepare":
        runs = [run_robosuite_rollout(task, s, baseline, capture_operations=True) for s in DEV]
        if not _paired_operation_evidence(task, runs):
            raise ValueError(f"{task}: no success/failure pair on predefined development seeds")
        prompt_digests = {}
        for arm in ARMS:
            prompt = _robo_craft_prompt(task, baseline, runs, [], [], 1, paired_evidence=arm == "pair")
            (out / f"{arm}.txt").write_text(prompt)
            prompt_digests[arm] = digest(prompt)
        _write_json_atomic(out / "development.json", {
            "policy": digest(baseline), "runs": runs, "prompts": prompt_digests,
        })
        return
    dev = json.loads((out / "development.json").read_text())
    if dev["policy"] != digest(baseline):
        raise ValueError("Starting policy changed")
    if stage == "generate":
        generate = make_live_llm_fn(model=MODEL, timeout_s=600, max_retries=0)
        for arm in ARMS:
            prompt = (out / f"{arm}.txt").read_text()
            if digest(prompt) != dev["prompts"][arm]:
                raise ValueError("Prepared prompt changed")
            path = out / f"{arm}.json"
            if path.exists():
                if json.loads(path.read_text())["prompt_digest"] != digest(prompt):
                    raise ValueError("Prompt changed after generation")
                continue
            result = generate(prompt)
            _write_json_atomic(path, {**result, "prompt_digest": digest(prompt)})
        return
    before = {r["seed"]: r["turn1_success"] for r in dev["runs"]}
    frozen = {"baseline": baseline}
    candidates = {}
    report = {"task": task, "evidence_source": "simulator", "model": MODEL, "dev": {}, "held_out": {}}
    for arm in ARMS:
        artifact = json.loads((out / f"{arm}.json").read_text())
        expected = (out / f"{arm}.txt").read_text()
        if artifact["model"] != MODEL or artifact["reasoning_effort"] != "medium":
            raise ValueError("Model configuration differs between preparation and evaluation")
        if artifact["prompt_digest"] != digest(expected) or digest(expected) != dev["prompts"][arm]:
            raise ValueError("Generated policy does not match this development prompt")
        candidate = artifact["source"]
        candidates[arm] = candidate
        changes = paired_counts(before, evaluate_source(task, candidate, DEV))
        accepted = bool(changes["fixed"] and not changes["broken"])
        frozen[arm] = candidate if accepted else baseline
        report["dev"][arm] = {
            **changes,
            "accepted": accepted,
            "candidate": digest(candidate),
            "prompt_chars": len(expected),
            "model_calls": 1,
            "candidate_resets": len(DEV),
        }
    # Freeze both choices before observing any held-out outcomes.
    sources = dict.fromkeys([baseline, *candidates.values()])
    outcomes = {src: evaluate_source(task, src, HELD_OUT) for src in sources}
    for arm, src in frozen.items():
        report["held_out"][arm] = {
            "policy": digest(src),
            "outcomes": outcomes[src],
            **paired_counts(outcomes[baseline], outcomes[src]),
        }
    report["held_out_candidates"] = {
        arm: {"outcomes": outcomes[src], **paired_counts(outcomes[baseline], outcomes[src])}
        for arm, src in candidates.items()
    }
    report["candidate_pair_vs_tail"] = paired_counts(outcomes[candidates["tail"]], outcomes[candidates["pair"]])
    report["pair_vs_tail"] = paired_counts(outcomes[frozen["tail"]], outcomes[frozen["pair"]])
    _write_json_atomic(out / "report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "generate", "evaluate"))
    parser.add_argument("out", type=Path)
    parser.add_argument("task", choices=TASKS)
    args = parser.parse_args()
    run(args.stage, args.out / args.task, args.task)
