"""TRAX-controlled development rollouts on the native VLA-free RoboDojo host.

The upstream GPTOnlyTools owns the simulator connection, IK and command receipts.
TRAX records intent before calling act. An interrupted attempt must be inspected;
the runner never resumes it by resending the command. This entry point collects
development interventions, not unassisted replay or formal evaluation scores.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

from .eef_correction import review_request


def save_new(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, allow_nan=False, indent=2)
        stream.write("\n")


def collect(host, output, limit, *, head_axes=None, reviewer=review_request, required_control_dt=None):
    if type(limit) is not int or limit < 1:
        raise ValueError("Expected a positive development review budget")
    output.mkdir(parents=True, exist_ok=False)
    packet = host.start(**host.next_call())
    if required_control_dt is not None and host.meta["control_dt"] != required_control_dt:
        raise ValueError("Paced replay requires matching simulator and demonstration rates")
    episode_id = packet["episode_id"]
    previous = None
    attempts = 0
    disposition = "review_budget"
    while attempts < limit and not packet["rollout_finished"]:
        start = time.monotonic()
        reviewed = reviewer(packet, head_axes=head_axes, previous=previous)
        request = packet["request_id"]
        if reviewed["request_id"] != request:
            raise ValueError("Review belongs to a different observation")
        action = reviewed["response"]
        if action is not None and action.get("request_id") != request:
            raise ValueError("Command belongs to a different observation")
        stem = f"decision-{attempts:03d}"
        save_new(output / (stem + ".json"), dict(episode_id=episode_id, step_id=packet["step_id"],
                 review_seconds=time.monotonic()-start, **reviewed))
        attempts += 1
        if action is None:
            disposition = "abstained"
            break
        # The native host rechecks observation identity and motion bounds. No retry
        # follows an exception, which can occur after physical simulator steps.
        before = packet["step_id"]
        arguments = dict(packet["next_call"], response=action)
        previous = (packet, reviewed)
        packet = host.act(**arguments)
        if packet["episode_id"] != episode_id or packet["step_id"] < before:
            raise ValueError("Simulator identity or clock changed during dispatch")
        receipt = packet["previous_result"]
        if receipt["start_tick"] != before or receipt["end_tick"] != packet["step_id"]:
            raise ValueError("Correction receipt does not match dispatched tick interval")
        save_new(output / (stem + "-receipt.json"), receipt)
        if not packet["rollout_finished"] and packet["step_id"] == before:
            disposition = "zero_progress"
            break
    if packet["rollout_finished"]:
        disposition = "native_terminal" if packet["result"].get("reason") == "terminal" else "host_finished"
        result = packet["result"]
    else:
        result = host.finish(disposition)
    record = dict(disposition=disposition, episode_id=episode_id, reviews=attempts, result=result)
    save_new(output / "summary.json", record)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument("layout", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=19113)
    parser.add_argument("--max-reviews", type=int, required=True)
    parser.add_argument("--head-axes", type=Path)
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--waypoints", type=Path, help="Compiled, VLA-free dual-arm training demonstration")
    policy.add_argument("--skill", type=Path, help="Frozen TRAX EEF policy; nominal replay makes zero model calls")
    parser.add_argument("--recovery-calls", type=int, default=0, help="Maximum reviews when the frozen skill abstains")
    parser.add_argument("--carry-reviews", type=int, default=0,
                        help="Maximum Gemini temporal wrist reviews on closed-gripper anomalies")
    parser.add_argument("--settling-checks", type=int, default=0,
                        help="Maximum reconciled holds following a measured finger timeout")
    parser.add_argument("--acquisition-reference", type=Path, help="Frozen free-hand acquisition reference")
    parser.add_argument("--grasp-reference", type=Path, help="Development ablation using a frozen RGB grasp reference")
    parser.add_argument("--align-grasp-orientation", action="store_true",
                        help="Align the grasp orientation to the registered image patch")
    parser.add_argument("--keep-acknowledged-grip", action="store_true", help="Experimental host keep intent for verified closed-to-closed carries")
    parser.add_argument("--pace-from-demo", action="store_true", help="Use the training waypoint intervals to pace native EEF commands")
    parser.add_argument("--object-reference", type=Path, help="Register an elongated object from its segmented silhouette and end contrast")
    parser.add_argument("--rotate-approach", action="store_true", help="Rotate the demonstrated wrist path around the matched grasp")
    parser.add_argument("--align-before-descent", action="store_true", help="Reach the registered grasp alignment at the open approach apex")
    parser.add_argument("--wrist-reference", type=Path, help="Refine the reset registration at the verified open apex")
    parser.add_argument("--observe-before-approach", action="store_true",
                        help="Register the first grasp from an acknowledged open-gripper observation pose")
    parser.add_argument("--simulator-output", type=Path, help="Join the colocated native evaluator output after the episode ends")
    args = parser.parse_args()
    if args.acquisition_reference and not args.waypoints:
        parser.error("--acquisition-reference requires --waypoints")
    if args.grasp_reference and not args.waypoints:
        parser.error("--grasp-reference requires --waypoints")
    if args.align_grasp_orientation and not args.grasp_reference:
        parser.error("--align-grasp-orientation requires --grasp-reference")
    if args.observe_before_approach and not args.grasp_reference:
        parser.error("--observe-before-approach requires --grasp-reference")
    if args.object_reference and (not args.grasp_reference or args.observe_before_approach):
        parser.error("--object-reference requires reset-time --grasp-reference")
    if args.rotate_approach and not args.align_grasp_orientation:
        parser.error("--rotate-approach requires --align-grasp-orientation")
    if args.keep_acknowledged_grip and not args.waypoints:
        parser.error("--keep-acknowledged-grip requires --waypoints")
    if args.pace_from_demo and not args.waypoints:
        parser.error("--pace-from-demo requires --waypoints")
    if args.align_before_descent and (not args.grasp_reference or args.observe_before_approach):
        parser.error("--align-before-descent requires reset registration")
    if args.wrist_reference and (not args.grasp_reference or args.observe_before_approach):
        parser.error("--wrist-reference requires reset-time --grasp-reference")
    if args.carry_reviews < 0 or (args.carry_reviews and not args.waypoints):
        parser.error("--carry-reviews requires a nonnegative count and waypoint replay")
    if args.settling_checks < 0 or (args.settling_checks and not args.waypoints):
        parser.error("--settling-checks requires a nonnegative count and waypoint replay")
    nominal = args.skill or args.waypoints
    if args.recovery_calls and not nominal:
        parser.error("--recovery-calls requires --skill or --waypoints")
    reviewer = review_request
    if args.skill:
        from .eef_replay import FrozenSkill
        reviewer = FrozenSkill(args.skill.read_text(), recovery_calls=args.recovery_calls)
    root = args.output.resolve()
    if args.waypoints:
        from .eef_replay import WaypointSkill
        reviewer = WaypointSkill(args.waypoints, recovery_calls=args.recovery_calls,
                                 grasp_reference=args.grasp_reference, align_grasp_orientation=args.align_grasp_orientation,
                                 settling_checks=args.settling_checks, observe_before_approach=args.observe_before_approach,
                                 align_before_descent=args.align_before_descent, pace_from_demo=args.pace_from_demo,
                                 rotate_approach=args.rotate_approach, object_reference=args.object_reference,
                                 acquisition_reference=args.acquisition_reference)
    if args.wrist_reference:
        from .wrist_refinement import WristRefinement
        reviewer = WristRefinement(reviewer, args.wrist_reference)
    import os
    if args.carry_reviews:
        from functools import partial
        from getpass import getpass
        from .carry_review import CarryGate, MODEL, review_pair
        credential = os.environ.get("GEMINI_API_KEY") or getpass("Gemini decision API key: ")
        if not credential:
            parser.error("Carry review requires a decision API credential")
        reviewer = CarryGate(reviewer, limit=args.carry_reviews, review=partial(review_pair, credential=credential))
    # The upstream client's metadata defaults describe the authors' teacher.
    # Set metadata to the transport actually used by TRAX before importing it.
    os.environ.update(ROLLOUT_MODEL="gpt-6-astra", ROLLOUT_REASONING_EFFORT="medium",
                      ROLLOUT_AUTH_PROFILE="codex_a")
    from hybrid_rollout.robodojo.robodojo_server.gpt_only_client import GPTOnlyTools
    adapter_digest = hashlib.sha256(Path(__file__).with_name("eef_correction.py").read_bytes()).hexdigest()
    root.mkdir(parents=True, exist_ok=False)
    axes = json.loads(args.head_axes.read_bytes()) if args.head_axes else None
    save_new(root / "controller.json", dict(
        task=args.task, layout=args.layout, mode="frozen_replay" if nominal else "development_collection",
        skill_sha256=reviewer.digest if nominal else None, correction_adapter_sha256=adapter_digest,
        native_client="GPTOnlyTools", student=None, recovery_calls=args.recovery_calls if nominal else None,
        review_budget=args.max_reviews, nominal_head_axes=axes,
        reviewer_model="gpt-6-astra" if not nominal or args.recovery_calls else None,
        reviewer_reasoning_effort="medium" if not nominal or args.recovery_calls else None,
        **(dict(carry_intent_contract="verified_closed_setpoint_v1",
                carry_intent_adapter_sha256=hashlib.sha256(Path(__file__).with_name("carry_intent.py").read_bytes()).hexdigest())
           if args.keep_acknowledged_grip else {}),
        **(dict(pace_from_demo=True) if args.pace_from_demo else {}),
        **(dict(settling_check_budget=args.settling_checks,
                settling_adapter_sha256=hashlib.sha256(Path(__file__).with_name("settling_check.py").read_bytes()).hexdigest())
           if args.settling_checks else {}),
        **(dict(carry_review_budget=args.carry_reviews, carry_review_model=MODEL,
                carry_adapter_sha256=hashlib.sha256(Path(__file__).with_name("carry_review.py").read_bytes()).hexdigest())
           if args.carry_reviews else {}),
    ))
    native = root / "native"
    native.mkdir()
    client = GPTOnlyTools
    if args.keep_acknowledged_grip:
        from .carry_intent import carry_client_type
        client = carry_client_type()
    host = client(native, args.task, sim_port=args.port, seed=args.layout,
                        max_decisions=0)
    try:
        collect(host, root / "trax", args.max_reviews, head_axes=axes, reviewer=reviewer,
                required_control_dt=.04 if args.pace_from_demo else None)
    finally:
        host.close()
    if args.simulator_output:
        from .native_outcome import archive
        archive(root, args.simulator_output)
