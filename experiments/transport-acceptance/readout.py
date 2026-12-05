"""Blinded RGB readout. This process receives only observations and the public instruction."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from sira.backends import invoke_backend

PROMPT = """The instruction identifies a target and a receptacle. Inspect the provided public
camera images, in order: initial fixed view, initial wrist view, final fixed view, final wrist view.
At the final observation, is the requested target inside the requested receptacle?
Return JSON with decision equal to yes, no, or unknown, and a short visual reason.
Use unknown when identity or the relation is occluded, ambiguous, or unsupported.
Use no only with positive contrary evidence. No robot actions. Instruction: """


def predict(meta, arrays, initial_only=False):
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        paths = []
        for phase in ("before",) if initial_only else ("before", "after"):
            for camera in ("agentview", "robot0_eye_in_hand"):
                path = Path(td) / f"{phase}-{camera}.png"
                Image.fromarray(arrays[f"{phase}_{camera}"]).resize(
                    (512, 512), Image.Resampling.NEAREST
                ).save(path)
                paths.append(path)
        prompt = PROMPT
        if initial_only:
            prompt = prompt.replace(
                "initial fixed view, initial wrist view, final fixed view, final wrist view.",
                "initial fixed view and initial wrist view. The final observations are unavailable.",
            )
        response = invoke_backend(
            "codex_cli",
            prompt + meta["instruction"],
            90,
            model="gpt-6.2-astra",
            reasoning_effort="medium",
            images=tuple(paths),
        )
        reply = json.loads(
            response["raw_output"]
            .strip()
            .removeprefix("```json")
            .removesuffix("```")
            .strip()
        )
        if reply["decision"] not in ("yes", "no", "unknown") or not isinstance(
            reply["reason"], str
        ):
            raise ValueError("Malformed visual assessment")
        return {k: reply[k] for k in ("decision", "reason")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--public", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--initial-only",
        action="store_true",
        help="Withhold both final views for the abstention control",
    )
    args = p.parse_args()
    cases = sorted(args.public.glob("*.npz"))
    if not cases:
        p.error("No sensor recordings")
    with args.output.open("x") as out:
        for f in cases:
            meta = json.loads(f.with_suffix(".json").read_text())
            with np.load(f, allow_pickle=False) as obs:
                try:
                    row = predict(meta, obs, args.initial_only)
                except (
                    ValueError,
                    KeyError,
                    TypeError,
                    TimeoutError,
                    RuntimeError,
                ) as e:
                    row = {"decision": "unavailable", "reason": type(e).__name__}
            out.write(json.dumps({"case": f.stem, **row}) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
