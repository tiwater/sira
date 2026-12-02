"""Compare dense and ESI v2 execution of the same VLA-free simulator skill prefix."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .eef_development import save_new


def compile_prefix(rollout, end_tick, output):
    from .eef_revise import load_trace

    trace = load_trace(rollout)
    run = json.loads((rollout/"native/run.json").read_bytes())
    if (run["pi05_enabled"] is not False or run["pi05_inference_calls"] != 0
            or trace["model_calls_used"] != 0 or not run["no_rollback"]):
        raise ValueError("Expected frozen VLA-free replay with no online model calls")
    history = json.loads((rollout/"native/history.json").read_bytes())
    pieces = []
    tick = 0
    for i, item in enumerate(history):
        receipt = item["simulator_decision_receipt"]
        if (receipt["episode_id"] != trace["episode_id"] or receipt["decision"] != i
                or item["decision"] != i or item["start_tick"] != tick
                or receipt["step_id"] != tick or item["source"] != "gpt_eef"
                or item["correction_result"].get("ack_rows_missing", 0) != 0):
            raise ValueError("Source receipt discontinuity")
        with np.load(rollout/f"native/execution_{i:03}.npz", allow_pickle=False) as data:
            block = data["actions"]
        tick = item["end_tick"]
        if (block.shape != (tick-item["start_tick"], 14) or len(block) != item["executed_steps"]
                or len(block) == 0 or not np.isfinite(block).all()
                or np.any((block[:, [6, 13]] < 0) | (block[:, [6, 13]] > 1))):
            raise ValueError("Invalid acknowledged source actions")
        pieces.append(block)
        if tick >= end_tick:
            break
    if tick != end_tick or not pieces:
        raise ValueError("Choose a positive source decision endpoint")
    with output.open("xb") as stream:
        np.savez_compressed(stream, actions=np.concatenate(pieces), task=trace["task"],
                            instruction=run["instruction"], layout=trace["layout"], control_dt=run["control_dt"],
                            trace_sha256=trace["trace_sha256"], source_episode=trace["episode_id"],
                            skill_sha256=trace["skill_sha256"])


def check_ack(result, episode, tick, sent):
    rows = result["steps"]
    if (result["episode_id"] != episode or not 0 < len(rows) <= len(sent)
            or result["step_id"] != tick + len(rows)):
        raise ValueError("Inconsistent chunk receipt")
    for i, (row, target) in enumerate(zip(rows, sent)):
        state = np.asarray(row["obs"]["states"])
        if (row["valid"] is not True or row["step_id"] != tick+i+1 or row["source"] != "student"
                or not np.array_equal(row["executed_action"], target)
                or state.shape != (14,) or not np.isfinite(state).all()
                or (i != len(rows)-1 and (row["terminated"] or row["truncated"]))):
            raise ValueError("Cannot reconcile native execution")
    if len(rows) < len(sent) and not (rows[-1]["terminated"] or rows[-1]["truncated"]):
        raise ValueError("Unexplained partial native execution")
    return rows


def parked_at_rest(state, command, reset_state):
    """Allow the identical acknowledged open, near-home setpoint to remain active."""
    q, target, home = (np.asarray(v) for v in (state, command, reset_state))
    if any(v.shape != (14,) or not np.isfinite(v).all() for v in (q,target,home)):
        return False
    joints = [0,1,2,3,4,5,7,8,9,10,11,12]
    return bool(np.all(target[[6,13]] >= .99) and np.all(q[[6,13]] >= .95)
                and np.max(abs(target[joints]-home[joints])) <= .05
                and np.max(abs(q[joints]-target[joints])) <= .05)


def retain_gripper_timing(indices, commands, previous_opening, *, fully_open=.95):
    """Thin free motion while preserving the source timing of commanded grasps."""
    opening = commands[:, [6, 13]]
    previous = np.vstack((previous_opening, opening[:-1]))
    protected = np.any((opening < fully_open) | (previous < fully_open), axis=1)
    return np.union1d(indices, np.flatnonzero(protected))


def protected_source_mask(intervals, length):
    """Mark half-open source intervals that a composed skill must replay densely."""
    ranges = np.asarray(intervals)
    if (ranges.ndim != 2 or ranges.shape[1] != 2 or ranges.dtype.kind not in "iu"
            or np.any(ranges < 0) or np.any(ranges[:, 1] > length)
            or np.any(ranges[:, 0] >= ranges[:, 1])
            or np.any(ranges[1:, 0] < ranges[:-1, 1])):
        raise ValueError("Invalid protected source intervals")
    mask = np.zeros(length, dtype=bool)
    for start, end in ranges:
        mask[start:end] = True
    return mask


def execute(prefix, preset, sim, output, *, layout=None, bank_mode=None, contact_reference=None, robot=None, pickup_trial=None, detector_path=None, eval_manifest=None, case_file=None, identity_model=None, finish_at_rest=False, review_points=None, review_profile_sha256=None, phase_reference=None):
    from hybrid_rollout.robodojo.downsampling import HybridDownsampling, configuration
    from hybrid_rollout.robodojo.flywheel.action_downsampling import algorithm_version, configuration_dict

    output.mkdir(parents=True, exist_ok=False)
    manifest_path = prefix/"bank.json" if bank_mode else prefix
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if bank_mode:
        manifest = json.loads(manifest_path.read_bytes())
        task, source_layout, dt = manifest["task"], None, .04
    else:
        with np.load(prefix, allow_pickle=False) as data:
            task, dt = str(data["task"]), float(data["control_dt"])
            source_layout = int(data["layout"]) if "layout" in data else None
    if review_points and (preset != "dense" or bank_mode or pickup_trial or eval_manifest or case_file
                          or any(type(t) is not int or t <= 0 for t in review_points)):
        raise ValueError("Observation reviews require positive dense simulator development checkpoints")
    layout = source_layout if layout is None else layout
    if type(layout) is not int or layout < 0:
        raise ValueError("Expected a nonnegative development layout")
    identity = None
    runtime_task = task
    if eval_manifest is not None or case_file is not None:
        from hybrid_rollout.robodojo.evaluation import read_panel, case_identity
        if not (eval_manifest and case_file and bank_mode and preset == "esi-v2") or pickup_trial:
            raise ValueError("A panel trial needs a complete frozen policy, manifest and case")
        panel = read_panel(eval_manifest)
        selected = json.loads(case_file.read_bytes())
        case = selected["case"]
        identity = case_identity(panel,case)
        if (case not in panel["cases"] or identity != selected["identity"] or
                task != case["task"] or layout != case["reset_seed"]):
            raise ValueError("Bank, layout or requested identity differs from the frozen case")
        runtime_task = identity["runtime_task"]
    meta = sim.request("metadata")
    if identity and meta["max_episode_steps"] != panel["native_step_limit"]:
        raise ValueError("Native horizon differs from the panel")
    if (meta["task"] != runtime_task or meta["control_dt"] != dt
            or meta.get("scene_query", {}).get("enabled") or meta.get("pi_force_hold", {}).get("enabled")
            or meta.get("step_budget", {}).get("step_limit_overridden")):
        raise ValueError("Incompatible native host")
    config = None
    if preset in ("esi-v2", "esi-v2-free-motion"):
        config = configuration(dict(ROLLOUT_ACTION_DOWNSAMPLING="error",
                                    ROLLOUT_DOWNSAMPLING_CONFIG='{"gripper_epsilon":0.005}'))
        if algorithm_version(config) != "joint_fk_rdp_significant_gripper_v2":
            raise ValueError("Wrong native selector version")
    reset = sim.request("reset", seed=layout, source="student", policy_version="trax-joint-prefix/"+digest)
    episode, tick = reset["episode_id"], reset["step_id"]
    if tick != 0 or not episode or reset["metadata"].get("evaluation_case") != identity:
        raise ValueError("Native reset differs from the requested case identity")
    if identity and (reset["metadata"]["layout_id"], reset["metadata"]["eval_seed"]) != (layout, identity["eval_seed"]):
        raise ValueError("Native reset seeds differ from the panel")
    def rpc(op, **fields):
        return sim.request(op, episode_id=episode, step_id=tick, **fields)
    selector = HybridDownsampling(config, rpc) if config else None
    obs = rpc("teacher_observation")
    choice = None
    if bank_mode:
        from PIL import Image
        from .demo_bank import select
        prefix, choice = select(prefix, Image.fromarray(obs["cam_high"]), bank_mode)
    digest = hashlib.sha256(prefix.read_bytes()).hexdigest()
    with np.load(prefix, allow_pickle=False) as data:
        artifact = dict(data)
    actions = artifact["actions"].astype(np.float32)
    if (actions.ndim != 2 or actions.shape[1] != 14 or not len(actions)
            or not np.isfinite(actions).all() or np.any((actions[:, [6,13]] < 0) | (actions[:, [6,13]] > 1))
            or str(artifact["task"]) != task or float(artifact["control_dt"]) != dt
            or (bank_mode and not bool(artifact.get("full_training_episode", False)))):
        raise ValueError("Invalid frozen joint skill")
    if review_points and max(review_points) >= len(actions):
        raise ValueError("Observation review falls outside the replay")
    if obs["instruction"].strip() != str(artifact["instruction"]).strip():
        raise ValueError("Source instruction differs from native reset")
    contact = None
    if contact_reference is not None:
        from .joint_registration import retarget
        if robot is None:
            raise ValueError("Contact registration requires robot geometry")
        with np.load(contact_reference, allow_pickle=False) as data:
            reference = dict(data)
        if bank_mode is None and (preset != "dense" or str(reference.get("prefix_sha256")) != digest):
            raise ValueError("Dense contact registration requires the exact frozen native skill")
        if str(reference["source_episode"]) != str(artifact["source_episode"]):
            raise ValueError("Contact reference belongs to a different training skill")
        before = time.monotonic()
        try:
            detector = None
            if "parent_label" in reference:
                from .scene_retrieval import LocalDetector
                if detector_path is None or detector_path.name != str(reference["detector_revision"]):
                    raise ValueError("Expected the frozen parent detector revision")
                detector = LocalDetector(detector_path)
            actions, contact = retarget(actions,reference,obs["cam_high"],obs,robot, parent_detector=detector)
            del detector
        except ValueError as exc:
            reason = "unresolved_contact_registration"
            save_new(output/"registration-abstention.json",dict(episode_id=episode,step_id=tick,
                     source_episode=str(artifact["source_episode"]),reason=str(exc)))
            save_new(output/"run.json", dict(episode_id=episode, task=task, layout=layout, preset=preset,
                     finish_at_rest=finish_at_rest, contact_registration=dict(status="abstained", reason=str(exc)),
                     bank_selection=choice, source_frames=len(actions), prefix_sha256=digest,
                     source_episode=str(artifact["source_episode"]), evaluation_case=identity, model_calls=0))
            final = rpc("finish_pilot", reason=reason)
            save_new(output/"result.json",dict(episode_id=episode,native_ticks=tick,
                     last_skill_tick=0, stationary_ticks=0, reason=reason, result=final,
                     wall_seconds=time.monotonic()-before))
            return
        contact.update(planning_seconds=time.monotonic()-before,
                       reference_sha256=hashlib.sha256(contact_reference.read_bytes()).hexdigest(),
                       registered_actions_sha256=hashlib.sha256(actions.tobytes()).hexdigest())
    trial_frame = None
    if pickup_trial is not None:
        with np.load(pickup_trial, allow_pickle=False) as data:
            trial_frame = int(data["review_frame"])
            if (str(data["nominal_source"]) != str(artifact["source_episode"]) or
                    not 0 < trial_frame < len(actions) or trial_frame % 15 or
                    robot is None or detector_path is None):
                raise ValueError("Pickup probe differs from frozen nominal skill or chunk boundary")
    phase_tick = None
    phase_digest = None
    if phase_reference is not None:
        from .registered_stage import phase_start, plan_phase
        if preset != "dense" or bank_mode or identity or pickup_trial or robot is None:
            raise ValueError("Scheduled registration requires a dense simulator development skill")
        with np.load(phase_reference, allow_pickle=False) as data:
            phase = dict(data)
        phase_digest = hashlib.sha256(phase_reference.read_bytes()).hexdigest()
        phase_tick = phase_start(phase, actions)
    protected = None
    if "protected_source_intervals" in artifact:
        protected = protected_source_mask(artifact["protected_source_intervals"], len(actions))
    state = obs["states"]
    home = np.asarray(state).copy()
    save_new(output/"run.json", dict(episode_id=episode, task=task, layout=layout, preset=preset,
             finish_at_rest=finish_at_rest,contact_registration=contact,bank_selection=choice,source_layout=source_layout, source_frames=len(actions), prefix_sha256=digest, source_episode=str(artifact["source_episode"]),
             selection_config=configuration_dict(config) if config else None, model_calls=0,
             **(dict(dense_gripper_timing_below=.95) if preset == "esi-v2-free-motion" else {}),
             **(dict(protected_source_intervals=artifact["protected_source_intervals"].tolist())
                if protected is not None else {}),
             evaluation_case=identity,
             **(dict(phase_tick=phase_tick, phase_reference_sha256=phase_digest) if phase_reference else {}),
             **(dict(review_ticks=sorted(review_points), review_profile_sha256=review_profile_sha256) if review_points else {}),
             pickup_trial_sha256=hashlib.sha256(pickup_trial.read_bytes()).hexdigest() if pickup_trial else None,
             evidence_source="native simulator published panel" if identity else "native simulator development"))
    start = time.monotonic()
    reason = "prefix_exhausted"
    boundaries = sorted(set(range(0, len(actions), 15)).union(review_points or (), [len(actions)]))
    for i, next_frame in zip(boundaries, boundaries[1:]):
        if review_points and i in review_points:
            if tick != i:
                raise ValueError("Observation review clock differs from acknowledged execution")
            started = time.monotonic()
            review = review_points[i](rpc("teacher_observation"))
            save_new(output/f"review-{i:04}.json", dict(episode_id=episode, tick=tick,
                     elapsed_seconds=time.monotonic()-started, decision=review))
            if review.get("continue") is not True:
                reason = "observation_review_handoff"
                break
        if i == phase_tick:
            if tick != i:
                raise ValueError("Phase review clock differs from acknowledged execution")
            started = time.monotonic()
            current = rpc("teacher_observation")
            try:
                actions, screen = plan_phase(actions, phase, current, robot)
                phase_result = dict(status="admitted", **screen)
            except ValueError as exc:
                phase_result = dict(status="abstained", reason=str(exc))
            save_new(output/"phase-registration.json", dict(episode_id=episode, tick=tick,
                     reference_sha256=phase_digest, seconds=time.monotonic()-started, **phase_result))
            if phase_result["status"] == "abstained":
                reason = "unresolved_phase_registration"
                break
        if i == trial_frame:
            from .pickup_trial import run_trial
            current = rpc("teacher_observation")
            tick = run_trial(pickup_trial, detector_path, robot, current, sim, episode, tick, output, identity_model=identity_model)
            reason = "pickup_development_probe"
            break
        window = actions[i:i+50]
        count = next_frame - i
        indices = np.arange(count)
        if selector:
            indices, _ = selector.select(window, count, state, tick, output/f"selection-{i:04}.json")
        if preset == "esi-v2-free-motion":
            previous = actions[i-1, [6, 13]] if i else home[[6, 13]]
            indices = retain_gripper_timing(indices, window[:count], previous)
        if protected is not None:
            indices = np.union1d(indices, np.flatnonzero(protected[i:i+count]))
        sent = window[indices]
        key = f"{episode}-{tick}-{i}"
        save_new(output/f"intent-{i:04}.json", dict(episode_id=episode,start_tick=tick,
                 source_frames=(i+np.asarray(indices)).tolist(), request_id=key))
        result = rpc("chunk_step", actions=sent, student_prediction_id=key)
        rows = check_ack(result, episode, tick, sent)
        tick = result["step_id"]
        if selector:
            selector.acknowledge(rows, state, tick)
        state = rows[-1]["obs"]["states"]
        save_new(output/f"receipt-{i:04}.json", dict(episode_id=episode, step_id=tick,
                 ack_count=len(rows),request_id=key,terminated=bool(rows[-1]["terminated"]),
                 truncated=bool(rows[-1]["truncated"])))
        if rows[-1]["terminated"] or rows[-1]["truncated"]:
            reason = "terminal"
            break
    last_skill_tick = tick
    if (bank_mode or finish_at_rest) and reason == "prefix_exhausted":
        reason = "unverified_park"
        while tick < meta["max_episode_steps"] and parked_at_rest(state, actions[-1], home):
            count = min(15, meta["max_episode_steps"] - tick)
            sent = np.repeat(actions[-1:,:], count, axis=0)
            key = f"{episode}-park-{tick}"
            save_new(output/f"park-intent-{tick:04}.json",dict(episode_id=episode,
                     start_tick=tick,request_id=key,source_frame=len(actions)-1,count=count))
            rows = check_ack(rpc("chunk_step", actions=sent, student_prediction_id=key), episode,tick,sent)
            tick = rows[-1]["step_id"]
            save_new(output/f"park-receipt-{tick:04}.json",dict(episode_id=episode,end_tick=tick,
                     request_id=key,ack_count=len(rows)))
            state = rows[-1]["obs"]["states"]
            if rows[-1]["terminated"] or rows[-1]["truncated"]:
                reason = "terminal"
                break
    final = rpc("finish_pilot", reason=reason)
    save_new(output/"result.json",dict(episode_id=episode,native_ticks=tick,wall_seconds=time.monotonic()-start,
                                     reason=reason, last_skill_tick=last_skill_tick, stationary_ticks=tick-last_skill_tick, result=final))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    compile_cli = sub.add_parser("compile")
    compile_cli.add_argument("rollout", type=Path)
    compile_cli.add_argument("end_tick", type=int)
    compile_cli.add_argument("output", type=Path)
    run_cli = sub.add_parser("run")
    run_cli.add_argument("prefix", type=Path)
    run_cli.add_argument("preset", choices=["dense", "esi-v2", "esi-v2-free-motion"])
    run_cli.add_argument("output", type=Path)
    run_cli.add_argument("--finish-at-rest", action="store_true", help="Continue at a verified open home pose to the native horizon")
    run_cli.add_argument("--port", type=int, required=True)
    run_cli.add_argument("--layout", type=int, help="Independent native development layout")
    run_cli.add_argument("--bank-mode", choices=["first","nearest"], help="Full training skill with observed rest at native horizon")
    run_cli.add_argument("--contact-reference", type=Path)
    run_cli.add_argument("--phase-reference", type=Path)
    run_cli.add_argument("--robot", type=Path)
    run_cli.add_argument("--pickup-trial", type=Path)
    run_cli.add_argument("--identity-model", type=Path, help="Local crop encoder for ambiguous pickup proposals")
    run_cli.add_argument("--detector-path", type=Path)
    run_cli.add_argument("--eval-manifest",type=Path)
    run_cli.add_argument("--case-file",type=Path)
    args = cli.parse_args()
    if args.command == "run" and args.identity_model and not args.pickup_trial:
        cli.error("Crop identity comparison requires a pickup trial")
    if args.command == "run" and ((args.pickup_trial and not args.detector_path) or
                                  (args.detector_path and not (args.pickup_trial or args.contact_reference))):
        cli.error("Use the local detector with a pickup trial or a parent-constrained contact reference")
    if args.command == "run" and bool(args.robot) != bool(args.contact_reference or args.phase_reference or args.pickup_trial):
        cli.error("Supply --robot for contact registration or the pickup trial")
    if args.command == "compile":
        compile_prefix(args.rollout, args.end_tick, args.output)
    else:
        from hybrid_rollout.robodojo.robodojo_server.protocol import RPCClient
        client = RPCClient("127.0.0.1",args.port,timeout=600)
        try:
            execute(args.prefix,args.preset,client,args.output,layout=args.layout,bank_mode=args.bank_mode,contact_reference=args.contact_reference,phase_reference=args.phase_reference,robot=args.robot,pickup_trial=args.pickup_trial,detector_path=args.detector_path,eval_manifest=args.eval_manifest,case_file=args.case_file,identity_model=args.identity_model,finish_at_rest=args.finish_at_rest)
        finally:
            client.close()
