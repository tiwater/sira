"""Run TRAX reviews against a native RoboDojo host and a frozen OpenPI service."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from trax.backends import invoke_backend


def review(rollout, packet, worker=invoke_backend, *, feedback=None):
    from hybrid_rollout.robodojo.robodojo_server.gate_assessment import GATE_INSTRUCTION
    from hybrid_rollout.robodojo.skill_auto_infer import motion, output_contract
    from hybrid_rollout.robodojo.skill_auto_infer.input_view import teacher_view

    view = teacher_view(packet)
    observation = {k: view[k] for k in ("instruction", "current_state", "current_eef", "student_eef_trajectory")}
    observation["decision_id"] = view["decision_id"]
    prior = packet.get("previous_result")
    if prior:
        observation["previous"] = {k: prior[k] for k in ("source_detail", "executed_steps", "assessment") if k in prior}
    schemas = {"robodojo_execute": output_contract.compact_response_schema()}
    if packet["motion_tools"]["available"]:
        schemas.update({s["name"]: s["inputSchema"] for s in motion.tool_specs()})
    prompt = (
        GATE_INSTRUCTION + "\nChoose one host tool. Return JSON with tool and arguments. "
        "Use English. Use the current decision_id. Student prefixes span 1–15 steps, short corrections "
        "1–5. The native host determines termination. Cartesian positions are metres in environment "
        "coordinates, quaternions are wxyz, opening 0 is closed. A short EEF target is within 5 cm and 0.35 radians of the current pose. Give the next observable prerequisite. "
        "Images are in head, left wrist, right wrist order within each set. "
        + ("Earlier views precede current views. " if prior else "Only current views are available. ")
        + ("\nYour prior draft was rejected before execution: " + feedback if feedback else "")
        + "\nTool arguments: " + json.dumps(schemas) + "\nObservations: " + json.dumps(observation, allow_nan=False)
    )
    with TemporaryDirectory() as directory:
        images = []
        sets = [packet["previous_observation"]["images"]] if prior else []
        for records in [*sets, packet["images"]]:
            by_camera = {r["camera"]: Path(r["path"]) for r in records}
            for camera in rollout.camera_keys:
                source = by_camera[camera].resolve()
                if not source.is_relative_to(rollout.output):
                    raise ValueError("Image outside the current rollout")
                path = Path(directory) / f"{len(images)}.png"
                with Image.open(source) as im:
                    rgb = im.convert("RGB")
                    rgb.thumbnail((480, 480), Image.Resampling.LANCZOS)
                    Image.frombytes("RGB", rgb.size, rgb.tobytes()).save(path)
                images.append(path)
        result = worker("codex_cli", prompt, 180, model="gpt-6-astra",
                        reasoning_effort="medium", images=tuple(images))
    call = json.loads(result["raw_output"])
    if call["tool"] not in schemas or not isinstance(call["arguments"], dict):
        raise ValueError("Unavailable tool or invalid arguments")
    return call


def run(args):
    from hybrid_rollout.robodojo.io import InputError
    from hybrid_rollout.robodojo.pi05_server.client import Pi05Client
    from hybrid_rollout.robodojo.robodojo_server.client import RoboDojoTools
    from hybrid_rollout.robodojo.skill_auto_infer.cycle import dispatch
    from hybrid_rollout.robodojo.skill_auto_infer.motion import MotionMixin
    from hybrid_rollout.robodojo.skill_auto_infer.output_contract import expand_arguments
    from hybrid_rollout.robodojo import settings

    class Host(MotionMixin, RoboDojoTools):
        pass

    if (settings.MODEL, settings.EFFORT) != ("gpt-6-astra", "medium"):
        raise ValueError("Host teacher identity differs from experiment")
    args.output.mkdir(parents=True, exist_ok=False)
    student = Pi05Client(args.student_port, args.checkpoint)
    try:
        if student.metadata["checkpoint_sha256"] != args.checkpoint_sha256:
            raise ValueError("Unexpected frozen checkpoint")
        rollout = Host(args.output, args.task, student, sim_port=args.sim_port,
                       seed=args.seed, max_decisions=0,
                       prompt_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        try:
            start = expand_arguments(rollout, "robodojo_start", {"task": args.task})
            packet = dispatch(rollout, "robodojo_start", start, rollout.timing, 0)
            index = 0
            while not packet["rollout_finished"]:
                if not rollout.require_native_termination:
                    raise ValueError("Frozen native evaluation case required")
                index += 1
                feedback = None
                for draft in range(3):
                    try:
                        call = review(rollout, packet, feedback=feedback)
                        name, arguments = call["tool"], call["arguments"]
                        (args.output / f"trax_review_{index:04d}_{draft}.json").write_text(json.dumps(call) + "\n")
                        if name == "robodojo_execute":
                            payload = arguments if set(arguments) == {"response"} else {"response": arguments}
                            expanded = expand_arguments(rollout, name, payload)
                            rollout.validate(expanded["response"], rollout.request)
                            if expanded["response"]["mode"] == "stop":
                                raise InputError("Native termination required")
                        break
                    except (InputError, ValueError, KeyError, TypeError) as exc:
                        if draft == 2:
                            raise
                        feedback = str(exc)
                # Once dispatch begins, an exception may follow an executed step.
                # A draft retry above can never repeat that step.
                if name == "robodojo_execute":
                    packet = dispatch(rollout, name, expanded, rollout.timing, index)
                else:
                    packet = rollout.execute_motion(name, arguments, rollout.timing, index)
        finally:
            rollout.close()
    finally:
        student.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--checkpoint-sha256", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--sim-port", type=int, required=True)
    p.add_argument("--student-port", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    run(p.parse_args())
