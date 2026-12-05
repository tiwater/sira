"""Offline review of a demonstrated manipulation stage on public simulator RGB."""
import argparse
import hashlib
import io
import json
from pathlib import Path

from PIL import Image

from .lift_observation import sample_demonstration, sample_native


def sheet(pairs, output):
    canvas = Image.new("RGB", (320 * len(pairs), 480))
    for column, pair in enumerate(pairs):
        for row, rgb in enumerate(pair):
            rgb = rgb.convert("RGB")
            rgb.thumbnail((320, 240))
            canvas.paste(rgb, (320 * column, 240 * row))
    canvas.save(output, quality=91)


def training_sheet(path, arm, output):
    import h5py
    event = sample_demonstration(path, arm, .05)
    if event is None:
        raise ValueError("Training stage has no five-centimetre first lift")
    with h5py.File(path) as f:
        grip = f[f"action/{arm}_ee_joint_states"][:, 0]
        release = next(t for t in range(event["lift_tick"], len(grip)) if grip[t] >= .5)
        times = [0, event["close_tick"], event["lift_tick"], release, min(release + 10, len(grip)-1)]
        pairs = [[Image.open(io.BytesIO(bytes(f[f"vision/{camera}/colors"][t]))) for camera in
                  ("cam_head", f"cam_{arm}_wrist")] for t in times]
        sheet(pairs, output)
    return times


def native_sheet(path, arm, output):
    event = sample_native(path, arm, .05)
    if event is None:
        raise ValueError("No verified first-lift observation")
    history = json.loads((path/"history.json").read_bytes())
    reset = json.loads((path/"observations/000/observation.json").read_bytes())
    frames = {0: path/"observations/000"}
    release = None
    last_tick = 0
    for receipt in history:
        t = receipt["end_tick"]
        if receipt["start_tick"] != last_tick or t < last_tick:
            raise ValueError("Noncontiguous native stage history")
        last_tick = t
        folder = path/"observations"/f'{receipt["decision"]+1:03}'
        if not receipt["executed_steps"] or not receipt["correction_result"]["final_arrival_verified"]:
            break
        obs = json.loads((folder/"observation.json").read_bytes())
        if obs["episode_id"] != reset["episode_id"] or obs["step_id"] != t:
            raise ValueError("Unmatched native observation")
        frames[t] = folder
        if t > event["lift_tick"] and release is None and not receipt["executed_gripper_closed"][-1][arm]:
            release = t
        if release is not None and t >= release+10:
            break
    times = [0, event["close_tick"], event["lift_tick"]]
    if release is not None:
        times.append(release)
        if max(frames) > release:
            times.append(max(frames))
    sheet([[Image.open(frames[t]/f"cam_{view}.png") for view in ("high", f"{arm}_wrist")] for t in times], output)
    return times


PROMPT = """The first image is a training demonstration. The second is an independent simulator replay.
Columns advance in time: reset, first closure, measured wrist lift, then release and a later view if available.
Top rows are overhead views, bottom rows show the active wrist. Infer the first-stage object and release
location from the training images. Inspect the replay independently. Does that same object follow the
hand through the lift? Does it reach the demonstrated intermediate release location relative to its surroundings?
Use only visible evidence. Empty fingers beside a target cannot establish transport. Return JSON with keys
object, training_release_location, held_at_lift, staged_after_release, evidence. For both verdicts use
yes, no, or unclear. An absent release column requires unclear for staged_after_release.
This is a retrospective observation review, no actuation."""


def transport_verdict(held_at_lift, staged_after_release):
    values = (held_at_lift, staged_after_release)
    if any(value not in {"yes", "no", "unclear"} for value in values):
        raise ValueError("Invalid stage verdict")
    if "no" in values:
        return "no"
    return "unclear" if "unclear" in values else "yes"


def review(source, replay, *, contract=None):
    from sira.backends import invoke_backend
    prompt = PROMPT
    if contract is not None:
        if hashlib.sha256(source.read_bytes()).hexdigest() != contract["reference_sha256"]:
            raise ValueError("Stage contract belongs to a different training reference")
        prompt += (" Compare the replay against this frozen training postcondition. Only use its named "
                   "landmark and release relation for staging. If the views cannot establish either effect, "
                   "record unclear. Postcondition: " + json.dumps(contract["postcondition"]))
    response = invoke_backend("codex_cli", prompt, 180, model="gpt-6-astra", reasoning_effort="medium",
                              images=(source, replay))
    result = json.loads(response["raw_output"].strip().removeprefix("```json").removesuffix("```"))
    result["transport_stage"] = transport_verdict(result["held_at_lift"], result["staged_after_release"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo", type=Path)
    parser.add_argument("native", type=Path)
    parser.add_argument("arm", choices=("left","right"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--contract", type=Path, help="Stage postcondition frozen before reviewing replay")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    source, replay = (args.output/n for n in ("reference.jpg","episode.jpg"))
    training_times = training_sheet(args.demo, args.arm, source)
    observed_times = native_sheet(args.native, args.arm, replay)
    contract = json.loads(args.contract.read_bytes()) if args.contract else None
    verdict = review(source, replay, contract=contract)
    if len(observed_times) < 4 and verdict["staged_after_release"] != "unclear":
        raise ValueError("Stage verdict requires an observed release")
    result = dict(evidence_source="retrospective simulator image review", model="gpt-6-astra",
                  training_frames=training_times, native_ticks=observed_times,
                  image_sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in (source,replay)],
                  prompt=PROMPT, verdict=verdict)
    if args.contract:
        result.update(stage_contract=contract, contract_sha256=hashlib.sha256(args.contract.read_bytes()).hexdigest())
    (args.output/"review.json").write_text(json.dumps(result, indent=2)+"\n")
