"""Select a frozen, task-independent replanning interval for chunk policies."""
import argparse
import json
from pathlib import Path

from .backends import invoke_backend


def validate_interval(value, chunk_size):
    if type(value) is not int or not 1 <= value <= chunk_size:
        raise ValueError("Replanning interval must be an integer within the proposal horizon")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, required=True)
    args = parser.parse_args()
    if args.chunk_size < 1:
        parser.error("chunk size must be positive")
    prompt = (
        f"A generic visual imitation policy predicts {args.chunk_size} absolute joint targets per observation. "
        "Its baseline queries every step and averages overlapping plans, weighting older predictions more. "
        "Design one controlled ablation to isolate the effect of averaging on responsiveness to new evidence. "
        "The alternative executes the latest plan for an integer interval before querying again. "
        "Choose its interval in steps. Explain which factor is held constant, the hypothesis and what "
        "would falsify it. Use no task-specific assumptions. Reply with a JSON object containing exactly "
        "interval (integer), hypothesis (string), falsifier (string)."
    )
    with args.output.open("x") as out:
        report = {"prompt": prompt, "chunk_size": args.chunk_size, "status": "started"}
        try:
            response = invoke_backend("codex_cli", prompt, 150, model="gpt-6-astra", reasoning_effort="medium")
            report["generation"] = response
            selection = json.loads(response["raw_output"])
            validate_interval(selection["interval"], args.chunk_size)
            if selection["interval"] != 1:
                raise ValueError("Changing query frequency would confound the aggregation ablation")
            if not all(isinstance(selection[k], str) and selection[k].strip() for k in ("hypothesis", "falsifier")):
                raise ValueError("Incomplete experiment rationale")
            report.update(status="frozen", selection=selection)
        except Exception as exc:
            report.update(status="failed", error=str(exc))
            raise
        finally:
            json.dump(report, out, indent=2)
            out.write("\n")


if __name__ == "__main__":
    main()
