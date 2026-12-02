"""Join the native RoboDojo evaluator output to a completed TRAX controller trace.

The single-owner simulator writes evaluation_outcome.json beside its summary.json.
The RPC finish receipt omits the native score. This join runs after dispatch ends.
"""
import argparse
import json
import os
import tempfile
from pathlib import Path


def validated_outcome(trace, server_summary, verdict):
    result = trace["result"]
    if not trace.get("episode_id") or result.get("episode_id") != trace["episode_id"]:
        raise ValueError("Controller receipt lacks a matching episode identity")
    for field in ("episode_id", "step_id", "terminated", "truncated", "success", "evaluation_case", "reason"):
        if server_summary[field] != result[field]:
            raise ValueError(f"Native summary differs from controller receipt on {field}")
    complete = result["terminated"] or result["truncated"]
    if (type(complete) is not bool or verdict["complete"] is not complete or
            server_summary["complete"] is not complete or
            verdict["native_control_steps"] != result["step_id"] or
            verdict["evaluation_case"] != result["evaluation_case"] or
            verdict["reason"] != result["reason"]):
        raise ValueError("Native evaluator differs from the final episode status")
    eligible = verdict["valid_for_success_rate"]
    score = verdict["native_score"]
    success = verdict["native_success"]
    if eligible is True:
        if (not complete or verdict["status"] != "native_completed" or success is not result["success"]
                or type(success) is not bool or type(score) not in (int, float) or not 0 <= score <= 1):
            raise ValueError("Invalid completed native verdict")
    elif eligible is not False or score is not None or success is not None:
        raise ValueError("Invalid ineligible native verdict")
    return dict(native_success=success, raw_native_score=score,
                native_score_100=None if score is None else 100 * score)


def archive(controller, simulator):
    read = lambda path: json.loads(path.read_bytes())
    trace = read(controller / "trax/summary.json")
    summary = read(simulator / "summary.json")
    verdict = read(simulator / "evaluation_outcome.json")
    metrics = validated_outcome(trace, summary, verdict)
    path = controller / "trax/native-evaluator.json"
    data = dict(server_summary=summary, evaluation_outcome=verdict)
    # The command is repeatable against the same archived episodes.
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        try:
            os.link(stream.name, path)
        except FileExistsError:
            if read(path) != data:
                raise ValueError("A different evaluator result already exists")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("controller", type=Path)
    parser.add_argument("simulator", type=Path)
    args = parser.parse_args()
    print(json.dumps(archive(args.controller, args.simulator), allow_nan=False))
