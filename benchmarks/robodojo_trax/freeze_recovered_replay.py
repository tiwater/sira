"""Freeze acknowledged commands from a completed simulator recovery stage for replay."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def freeze(directory, output):
    controller = directory / "replay"
    native = directory / "simulator"

    def read(path):
        return json.loads(path.read_bytes())

    run = read(controller / "run.json")
    trial = read(controller / "pickup-outcome.json")
    result = read(controller / "result.json")
    reset = read(native / "reset.json")
    summary = read(native / "summary.json")
    episode = run["episode_id"]
    if (any(v["episode_id"] != episode for v in (trial, result, reset, summary))
            or trial["reason"] != "bounded_pickup_ended" or reset["step_id"] != 0
            or result["reason"] != "pickup_development_probe"
            or trial["end_tick"] != result["native_ticks"] or trial["end_tick"] != summary["step_id"]
            or run["pickup_trial_sha256"] != trial["skill_sha256"]
            or not reset["metadata"]["no_rollback"] or not trial["dispatched"]
            or trial["dispatched"] != trial["end_tick"] - trial["start_tick"]):
        raise ValueError("Recovery stage identity or terminal state mismatch")

    commands = []
    digest = hashlib.sha256()
    for phase in ("", "pickup-"):
        if phase and len(commands) != trial["start_tick"]:
            raise ValueError("Nominal replay does not reach the recovery boundary")
        for file in sorted(controller.glob(phase + "receipt-*.json")):
            receipt = read(file)
            intent = read(file.with_name(file.name.replace("receipt-", "intent-")))
            start = len(commands)
            count = receipt["count"] if phase else receipt["ack_count"]
            end = receipt["end_tick"] if phase else receipt["step_id"]
            requested = intent["count"] if phase else len(intent["source_frames"])
            if (receipt["episode_id"] != episode or receipt["request_id"] != intent["request_id"]
                    or start != intent["start_tick"] or end != start + count or not 0 < count <= requested):
                raise ValueError("Discontinuous command receipt")
            for tick in range(start, end):
                raw = (native / episode / f"action_{tick:06}.json").read_bytes()
                row = json.loads(raw)
                if (row["valid"] is not True or row["step_id"] != tick + 1 or row["source"] != "student"
                        or row["student_prediction_id"] != receipt["request_id"]):
                    raise ValueError("Native action disagrees with acknowledged command")
                digest.update(hashlib.sha256(raw).digest())
                commands.append(row["executed_action"])
    actions = np.asarray(commands, dtype=np.float32)
    if (actions.shape != (trial["end_tick"], 14) or not np.isfinite(actions).all()
            or np.any((actions[:, [6, 13]] < 0) | (actions[:, [6, 13]] > 1))):
        raise ValueError("Incomplete native joint command sequence")
    with output.open("xb") as stream:
        np.savez_compressed(stream, actions=actions, layout=run["layout"], task=run["task"],
                            instruction=reset["instruction"], control_dt=reset["metadata"]["control_dt"],
                            source_episode=episode, skill_sha256=trial["skill_sha256"],
                            nominal_source=run["source_episode"], trace_sha256=digest.hexdigest(),
                            recovery_start_tick=trial["start_tick"])


def freeze_registered_prefix(directory, output, end_tick):
    """Retain a reviewed stage of a completed, dense, camera-registered replay."""
    from .full_skill_report import report

    controller, native = directory / "replay", directory / "simulator"
    score = report(controller, native)
    registration = score.get("phase_registration") or score["contact_registration"]
    reset = json.loads((native / "reset.json").read_bytes())
    episode = score["episode_id"]
    if (not registration or not registration.get("registered_actions_sha256")
            or score["native_status"] != "native_completed" or score["model_calls"] != 0
            or not 0 < end_tick <= score["active_skill_ticks"]
            or reset["episode_id"] != episode or not reset["metadata"]["no_rollback"]):
        raise ValueError("Expected an acknowledged full registered replay and a measured stage boundary")
    trace = hashlib.sha256()
    commands = []
    for file in sorted(controller.glob("receipt-*.json")):
        receipt = json.loads(file.read_bytes())
        start = len(commands)
        for tick in range(start, receipt["step_id"]):
            raw = (native / episode / f"action_{tick:06}.json").read_bytes()
            row = json.loads(raw)
            if (row["valid"] is not True or row["step_id"] != tick + 1 or row["source"] != "student"
                    or row["student_prediction_id"] != receipt["request_id"]):
                raise ValueError("Native action disagrees with acknowledged command")
            if tick < end_tick:
                trace.update(hashlib.sha256(raw).digest())
            commands.append(row["executed_action"])
    actions = np.asarray(commands, dtype=np.float32)
    if (actions.shape != (score["active_skill_ticks"], 14) or not np.isfinite(actions).all()
            or hashlib.sha256(actions.tobytes()).hexdigest() != registration["registered_actions_sha256"]):
        raise ValueError("Acknowledged commands differ from registered plan")
    with output.open("xb") as stream:
        np.savez_compressed(stream, actions=actions[:end_tick], task=score["task"], layout=score["layout"],
                            source_episode=episode, instruction=reset["instruction"], control_dt=reset["metadata"]["control_dt"],
                            parent_sha256=score["prefix_sha256"], registration_sha256=registration["reference_sha256"],
                            trace_sha256=trace.hexdigest())


def validated_dense_probe(directory, parent):
    """Bind a fully acknowledged dense prefix to its observed endpoint for offline revision."""
    controller, native = directory / "replay", directory / "simulator"

    def read(path):
        return json.loads(path.read_bytes())

    run = read(controller / "run.json")
    result = read(controller / "result.json")
    summary = read(native / "summary.json")
    reset = read(native / "reset.json")
    episode = run["episode_id"]
    parent_digest = hashlib.sha256(parent.read_bytes()).hexdigest()
    with np.load(parent, allow_pickle=False) as archive:
        skill = dict(archive)
    actions = skill["actions"]
    n = len(actions)
    if (any(row["episode_id"] != episode for row in (result, summary, reset))
            or run["prefix_sha256"] != parent_digest or run["preset"] != "dense"
            or run["model_calls"] or run["source_episode"] != str(skill["source_episode"])
            or run["task"] != str(skill["task"]) or run["layout"] != int(skill["layout"])
            or not reset["metadata"]["no_rollback"] or reset["step_id"] != 0
            or result["reason"] != "prefix_exhausted" or summary["reason"] != result["reason"]
            or not n or (n, n, n) != (summary["step_id"], result["native_ticks"], run["source_frames"])):
        raise ValueError("Dense probe identity or endpoint mismatch")
    trace = hashlib.sha256()
    tick = 0
    for file in sorted(controller.glob("intent-*.json")):
        intent = read(file)
        receipt = read(file.with_name(file.name.replace("intent-", "receipt-")))
        end = receipt["step_id"]
        if (intent["episode_id"] != episode or receipt["episode_id"] != episode
                or receipt["request_id"] != intent["request_id"] or intent["start_tick"] != tick
                or not tick < end <= n or receipt["ack_count"] != end - tick
                or intent["source_frames"] != list(range(tick, end))):
            raise ValueError("Discontinuous dense probe receipt")
        for index in range(tick, end):
            raw = (native / episode / f"action_{index:06}.json").read_bytes()
            row = json.loads(raw)
            if (row["valid"] is not True or row["step_id"] != index + 1 or row["source"] != "student"
                    or row["student_prediction_id"] != receipt["request_id"]
                    or not np.array_equal(row["executed_action"], actions[index])):
                raise ValueError("Native command differs from the reviewed dense prefix")
            trace.update(hashlib.sha256(raw).digest())
        tick = end
    if tick != n:
        raise ValueError("Missing dense probe receipts")
    skill.update(source_episode=episode, trace_sha256=trace.hexdigest(), replay_parent_sha256=parent_digest)
    return skill


def freeze_dense_probe(directory, parent, output):
    skill = validated_dense_probe(directory, parent)
    with output.open("xb") as stream:
        np.savez_compressed(stream, **skill)


def validated_selected_replay(directory, parent, through_tick=None, *, allow_horizon_prefix=False):
    """Freeze the acknowledged active commands of a complete, unmodified selected skill."""
    from .full_skill_report import report

    controller, native = directory / "replay", directory / "simulator"
    score = report(controller, native)
    run = json.loads((controller / "run.json").read_bytes())
    reset = json.loads((native / "reset.json").read_bytes())
    episode = score["episode_id"]
    digest = hashlib.sha256(parent.read_bytes()).hexdigest()
    if (score["native_status"] != "native_completed" or run["prefix_sha256"] != digest
            or run["preset"] not in ("dense", "esi-v2", "esi-v2-free-motion") or run["model_calls"] != 0
            or reset["episode_id"] != episode or not reset["metadata"]["no_rollback"]
            or reset["step_id"] != 0 or run.get("contact_registration") or run.get("phase_reference_sha256")):
        raise ValueError("Expected a completed selected replay of the frozen parent")
    with np.load(parent, allow_pickle=False) as archive:
        actions = archive["actions"]
        if (run["task"] != str(archive["task"]) or run["layout"] != int(archive["layout"])
                or run["source_episode"] != str(archive["source_episode"])
                or run["source_frames"] != len(actions)):
            raise ValueError("Selected skill identity mismatch")
    keep = score["active_skill_ticks"] if through_tick is None else through_tick
    if type(keep) is not int or not 0 < keep <= score["active_skill_ticks"]:
        raise ValueError("Invalid acknowledged prefix boundary")
    trace = hashlib.sha256()
    selected = []
    for file in sorted(controller.glob("intent-*.json")):
        intent = json.loads(file.read_bytes())
        receipt = json.loads(file.with_name(file.name.replace("intent-", "receipt-")).read_bytes())
        for frame in intent["source_frames"][:receipt["ack_count"]]:
            if not 0 <= frame < len(actions) or (selected and frame <= selected[-1]):
                raise ValueError("Selected source index repeated, out of bounds or out of order")
            tick = len(selected)
            raw = (native / episode / f"action_{tick:06}.json").read_bytes()
            row = json.loads(raw)
            if (row["valid"] is not True or row["step_id"] != tick + 1 or row["source"] != "student"
                    or row["student_prediction_id"] != receipt["request_id"]
                    or not np.array_equal(row["executed_action"], actions[frame])):
                raise ValueError("Native command differs from selected source frame")
            selected.append(frame)
            if tick < keep:
                trace.update(hashlib.sha256(raw).digest())
    horizon_prefix = (allow_horizon_prefix and through_tick is not None
                      and score["active_skill_ticks"] == score["native_ticks"] == score["native_horizon"]
                      and score["disposition"] == "terminal")
    if not selected or (selected[-1] != len(actions)-1 and not horizon_prefix) or len(selected) != score["active_skill_ticks"]:
        raise ValueError("Selected skill did not reach the final source frame")
    if run["preset"] == "dense" and selected != list(range(selected[-1]+1)):
        raise ValueError("Dense replay skipped source commands")
    selected = selected[:keep]
    return dict(actions=actions[selected], selected_source_frames=selected, task=run["task"],
                layout=run["layout"], instruction=reset["instruction"], control_dt=reset["metadata"]["control_dt"],
                source_episode=episode, source_selector=run["preset"], parent_sha256=digest, trace_sha256=trace.hexdigest())


def freeze_selected_replay(directory, parent, output):
    frozen = validated_selected_replay(directory, parent)
    with output.open("xb") as stream:
        np.savez_compressed(stream, **frozen)
    return len(frozen["actions"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("output", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--selected-parent", type=Path)
    mode.add_argument("--registered-prefix", type=int, metavar="END_TICK")
    mode.add_argument("--dense-probe-parent", type=Path)
    args = cli.parse_args()
    if args.selected_parent:
        freeze_selected_replay(args.directory, args.selected_parent, args.output)
    elif args.dense_probe_parent:
        freeze_dense_probe(args.directory, args.dense_probe_parent, args.output)
    elif args.registered_prefix is None:
        freeze(args.directory, args.output)
    else:
        freeze_registered_prefix(args.directory, args.output, args.registered_prefix)
