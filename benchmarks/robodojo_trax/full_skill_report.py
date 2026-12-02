"""Join a full VLA-free skill execution to its native development score."""
import argparse
import hashlib
import json
from pathlib import Path

from .native_outcome import validated_outcome


def panel_reset_record(simulator, identity, episode):
    reset = json.loads((simulator/"reset.json").read_bytes())
    fingerprint = json.loads((simulator/"initial_observation_fingerprint.json").read_bytes())
    layout_hash = hashlib.sha256((simulator/"scene_layout.json").read_bytes()).hexdigest()
    metadata = reset["metadata"]
    if (reset["episode_id"] != episode or reset["step_id"] != 0 or
            metadata["evaluation_case"] != identity or fingerprint["evaluation_case"] != identity or
            metadata["layout_id"] != identity["layout_id"] or metadata["eval_seed"] != identity["eval_seed"] or
            metadata["task"] != identity["runtime_task"] or layout_hash != identity["layout_sha256"]):
        raise ValueError("Published case reset, scene or observation differs from the native trace")
    return dict(layout_sha256=layout_hash, initial_observation=fingerprint["fields"])


def report(controller, simulator):
    def read(path):
        return json.loads(path.read_bytes())
    run, final = (read(controller/name) for name in ("run.json", "result.json"))
    selection = run.get("bank_selection")
    review_handoff = run.get("review_ticks") and final["reason"] == "observation_review_handoff"
    if not selection and (run.get("finish_at_rest") or review_handoff) and run.get("evaluation_case") is None:
        selection = dict(mode="registered_replay" if run.get("contact_registration") else "frozen_replay", bank_sha256=None)
    if run["episode_id"] != final["episode_id"] or not selection:
        raise ValueError("Expected full skill and matching episode identity")
    verdict = read(simulator/"evaluation_outcome.json")
    metrics = validated_outcome(final, read(simulator/"summary.json"), verdict)
    identity = run.get("evaluation_case")
    if verdict["evaluation_case"] != identity:
        raise ValueError("Native verdict differs from the requested panel identity")
    reset_record = panel_reset_record(simulator,identity,run["episode_id"]) if identity else None
    last = final["last_skill_tick"]
    tick = 0
    for kind in ("skill","park"):
        pattern = "intent-*.json" if kind=="skill" else "park-intent-*.json"
        for f in sorted(controller.glob(pattern)):
            intent = read(f)
            if intent["start_tick"] != tick or intent["episode_id"] != run["episode_id"]:
                raise ValueError("Intent clock or episode drift")
            if kind=="skill":
                receipt = read(f.with_name(f.name.replace("intent","receipt")))
                max_count = len(intent["source_frames"])
                next_tick = receipt["step_id"]
            else:
                max_count = intent["count"]
                if intent["source_frame"] != run["source_frames"]-1:
                    raise ValueError("Stationary intent changed the final skill frame")
                # Native termination may shorten the last chunk.
                next_tick = min(tick + max_count, final["native_ticks"])
                receipt = read(controller/f"park-receipt-{next_tick:04}.json")
                if receipt["end_tick"] != next_tick:
                    raise ValueError("Stationary receipt clock drift")
            if (receipt["request_id"] != intent["request_id"] or receipt["episode_id"] != run["episode_id"]
                    or not 0 < receipt["ack_count"] <= max_count or tick+receipt["ack_count"] != next_tick):
                raise ValueError("Unmatched native chunk receipt")
            tick = next_tick
        if kind=="skill" and tick != last:
            raise ValueError("Executed skill duration differs from final declaration")
    if tick != final["native_ticks"] or tick-last != final["stationary_ticks"]:
        raise ValueError("Native horizon accounting differs")
    reviews = [read(path) for path in sorted(controller.glob("review-[0-9]*.json"))]
    if "review_ticks" in run:
        expected = [at for at in run["review_ticks"] if at < tick or
                    (at == tick and final["reason"] == "observation_review_handoff")]
        if [review["tick"] for review in reviews] != expected:
            raise ValueError("Missing or unexpected observation review")
    for review in reviews:
        at = review["tick"]
        if review["episode_id"] != run["episode_id"] or not 0 <= at <= tick:
            raise ValueError("Review identity or clock drift")
        dispatched = (controller/f"intent-{at:04}.json").exists()
        if dispatched != (review["decision"]["continue"] is True):
            raise ValueError("Review and subsequent dispatch disagree")
    phase = None
    if run.get("phase_tick") is not None and (tick > run["phase_tick"] or final["reason"] == "unresolved_phase_registration"):
        phase = read(controller/"phase-registration.json")
        if (phase["episode_id"] != run["episode_id"] or phase["tick"] != run["phase_tick"]
                or phase["reference_sha256"] != run["phase_reference_sha256"]
                or (phase["status"] == "admitted") != (tick > phase["tick"])):
            raise ValueError("Registered phase and subsequent dispatch disagree")
    return dict(**(dict(phase_registration=phase) if phase else {}), **(dict(observation_reviews=reviews) if reviews else {}), evidence_source="native simulator", split="published_panel" if identity else "development", evaluation_case=identity, reset_record=reset_record,
                eligible_for_matched_panel=bool(identity and reset_record and verdict.get("valid_for_official_success_rate") is True),
                valid_for_official_success_rate=verdict.get("valid_for_official_success_rate"), **metrics,
                task=run["task"],layout=run["layout"],episode_id=run["episode_id"],
                mode="observation_gated_replay" if reviews else selection["mode"],chosen_source=run["source_episode"],
                prefix_sha256=run["prefix_sha256"],bank_sha256=selection["bank_sha256"],
                contact_registration=run.get("contact_registration"),model_calls=run["model_calls"],native_ticks=tick,active_skill_ticks=last,
                stationary_ticks=tick-last, disposition=final["reason"],wall_seconds=final["wall_seconds"],
                native_horizon=verdict["native_step_limit"],native_status=verdict["status"],
                success_during_stationary_hold=bool(metrics["native_success"] and tick>last))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("controller",type=Path)
    parser.add_argument("simulator",type=Path)
    args=parser.parse_args()
    print(json.dumps(report(args.controller,args.simulator),indent=2,allow_nan=False))
