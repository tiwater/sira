"""TRAX controller for offline RoboDojo diagnosis and simulator repair drafts."""
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

from .backends import invoke_backend
from .sandbox import check_sandbox_ast_compliance


def measurements(rows):
    if not rows or any(row["step"] != i for i, row in enumerate(rows)):
        raise ValueError("Expected a consecutive trace starting at step zero")
    result = {}
    for name, pose in rows[0]["objects"].items():
        points = [r["objects"][name][:3] for r in rows]
        result[f"{name}.max_rise_mm"] = 1000 * max(p[2] - pose[2] for p in points)
        result[f"{name}.max_displacement_mm"] = 1000 * max(math.dist(p, pose[:3]) for p in points)
    for arm, initial in rows[0]["end_link"].items():
        result[f"{arm}.max_link_travel_mm"] = 1000 * max(
            math.dist(row["end_link"][arm][:3], initial[:3]) for row in rows
        )
        result[f"{arm}.min_finger_opening_sum_mm"] = 1000 * min(
            sum(row["finger_joints"][arm]) for row in rows
        )
    if not all(math.isfinite(v) for v in result.values()):
        raise ValueError("Non-finite measurement")
    return result


def review(archives, policy, output, *, worker=invoke_backend):
    policy_bytes = policy.read_bytes()
    source = policy_bytes.decode("utf-8")
    policy_hash = hashlib.sha256(policy_bytes).hexdigest()
    runs = []
    for path in archives:
        with ZipFile(path) as bundle:
            trace = bundle.read("trace.jsonl")
            native = json.loads(bundle.read("native.json"))
        rows = [json.loads(line) for line in trace.splitlines()]
        manifest = path.parent.parent / "provenance.json"
        identity = {}
        if manifest.is_file():
            provenance = json.loads(manifest.read_text())
            arm = path.parent.name
            if provenance["policy_sha256"] != policy_hash:
                raise ValueError("Supplied policy differs from the rollout manifest")
            if len(rows) > provenance["action_budget"] + 1:
                raise ValueError("Recorded steps exceed the manifest action budget")
            if native["details"]["0"]["layout_id"] != provenance["layout_id"]:
                raise ValueError("Recorded layout differs from the rollout manifest")
            identity = {"arm": arm, "configuration": provenance["arms"][arm],
                        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
        runs.append({"identity": identity, "archive": str(Path(path.parent.name) / path.name), "trace_sha256": hashlib.sha256(trace).hexdigest(),
                     "native": native, "samples": len(rows), "measurements": measurements(rows)})
    if not runs:
        raise ValueError("Supply at least one recorded rollout")
    log = {"controller": "trax", "evidence": "recorded simulator trajectories",
           "model": "gpt-6-astra", "reasoning_effort": "medium", "provider": "codex_cli",
           "runs": runs, "baseline_sha256": policy_hash,
           "calls": [], "status": "started"}
    output.mkdir(parents=True, exist_ok=False)

    def save():
        tmp = output / "report.tmp"
        tmp.write_text(json.dumps(log, indent=2, allow_nan=False) + "\n")
        tmp.replace(output / "report.json")

    def ask(prompt):
        call = {"prompt": prompt}
        log["calls"].append(call)
        save()
        result = worker("codex_cli", prompt, 180, model=log["model"], reasoning_effort="medium")
        call["response"] = result["raw_output"]
        save()
        return json.loads(result["raw_output"])

    save()
    try:
        keys = sorted(set.intersection(*(set(r["measurements"]) for r in runs)))
        query = ask("Analyze recorded RoboDojo sweep_blocks outcomes. Choose relevant measurements "
                    'to diagnose failure. Return only JSON {"metrics":["metric key", ...]}. '
                    + json.dumps({"available": keys, "native": [r["native"] for r in runs]}))
        selected = query["metrics"]
        if not isinstance(selected, list) or not selected or any(not isinstance(k, str) or k not in keys for k in selected):
            raise ValueError("Worker requested unavailable measurements")
        evidence = [{k: r["measurements"][k] for k in selected} for r in runs]
        draft = ask("Return only a JSON object with nonempty string fields diagnosis, uncertainty, "
                    "next_test, source. Diagnose from these offline measurements in rollout order. "
                    "Propose one falsifiable simulator test and its candidate Python run_policy(sdk, params). "
                    "At execution only measured and proposal joint vectors are available. Preserve the "
                    "input/output keys and vector shapes, preserve gripper proposals. No observer state, "
                    "hardcoded poses, sdk calls or imports. A candidate is an untested hypothesis. "
                    + json.dumps({"measurements": evidence, "native": [r["native"] for r in runs],
                                  "baseline": source}))
        for field in ("diagnosis", "uncertainty", "next_test", "source"):
            if not isinstance(draft.get(field), str) or not draft[field].strip():
                raise ValueError(f"Missing worker field {field}")
        log["draft"] = draft
        check = check_sandbox_ast_compliance(draft["source"])
        log["validation"] = {"sandbox_ast": check}
        if check["compliant"]:
            (output / "candidate.py").write_text(draft["source"].rstrip() + "\n")
            log["status"] = "awaiting_simulator_trial"
        else:
            log["status"] = "draft_rejected"
    except Exception as exc:
        log.update(status="failed", error=str(exc))
        raise
    finally:
        save()
    return log["status"]
