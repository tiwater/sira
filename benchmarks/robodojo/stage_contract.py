"""Freeze the visible postcondition for an offline skill-stage regression."""
import argparse
import hashlib
import json
from pathlib import Path

from sira.backends import invoke_backend


PROMPT = """The image shows one demonstrated stage in chronological columns: reset, closure,
lift, release, withdrawal. The upper row is overhead, the lower row is the active wrist.
Use the instruction to select the fixed landmark relevant to the stage, if one is visible.
Describe only the minimum visible object effect needed to reproduce this stage. Distinguish an
intermediate release from final task completion. Other movable items may change location across
episodes. Do not use their distance or position as a requirement unless the task explicitly
relates the manipulated item to them. If the image and task do not establish a location, record
unclear. Return a JSON object with string fields object, lift_evidence, landmark, release_relation."""


def compile_contract(image, instruction, worker=invoke_backend):
    response = worker("codex_cli", PROMPT+"\nTask instruction: "+instruction, 180, model="gpt-6-astra",
                      reasoning_effort="medium", images=(image,))
    data = json.loads(response["raw_output"].strip().removeprefix("```json").removesuffix("```"))
    fields = {"object","lift_evidence","landmark","release_relation"}
    if set(data) != fields or any(not isinstance(v,str) or not v.strip() for v in data.values()):
        raise ValueError("Incomplete proposed stage contract")
    return dict(reference_sha256=hashlib.sha256(image.read_bytes()).hexdigest(), instruction=instruction,
                prompt=PROMPT, model="gpt-6-astra", postcondition=data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("image",type=Path)
    cli.add_argument("plan",type=Path)
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    contract = compile_contract(args.image,json.loads(args.plan.read_bytes())["instruction"])
    with args.output.open("x") as stream:
        json.dump(contract,stream,indent=2)
        stream.write("\n")
