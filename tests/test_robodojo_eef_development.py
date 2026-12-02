import pytest
pytest.importorskip("PIL")
pytest.importorskip("cv2")
pytest.importorskip("numpy")
pytest.importorskip("scipy")

import pytest

from benchmarks.robodojo_trax.eef_development import collect


class Host:
    def __init__(self, fail=False):
        self.calls = 0
        self.fail = fail

    def next_call(self):
        return {"task": "fixture"}

    def start(self, **kwargs):
        return dict(episode_id="test", step_id=12, rollout_finished=False,
                    request_id="current", next_call={"observation_path":"fixture"})

    def act(self, **kwargs):
        self.calls += 1
        if self.fail:
            raise TimeoutError("unknown outcome")
        return dict(episode_id="test", step_id=15, rollout_finished=True,
                    previous_result={"start_tick":12,"end_tick":15},
                    result={"reason":"terminal","success":True})


def reviewer(packet, **kwargs):
    return {"request_id":"current","response":{"request_id":"current"}}


def test_replay_native_receipt_and_unknown_outcome(tmp_path):
    host = Host()
    record = collect(host, tmp_path/"completed", 1, reviewer=reviewer)
    assert record["disposition"] == "native_terminal" and host.calls == 1
    host = Host(fail=True)
    path = tmp_path/"interrupted"
    with pytest.raises(TimeoutError):
        collect(host, path, 1, reviewer=reviewer)
    assert (path/"decision-000.json").is_file()
    assert not (path/"decision-000-receipt.json").exists()
    with pytest.raises(FileExistsError):
        collect(host, path, 1, reviewer=reviewer)
    assert host.calls == 1


def test_frozen_replay_only_consults_recovery_on_abstention():
    from benchmarks.robodojo_trax.eef_replay import FrozenSkill

    source = 'def run_policy(sdk, params):\n    return {"abstain": True, "reason": "Need object identity"}'
    packet = dict(request_id="current", current_eef={}, instruction="Lift the object", step_id=2)
    frozen = FrozenSkill(source, recovery_calls=1, recovery=reviewer)
    first = frozen(packet, previous=None, head_axes=None)
    second = frozen(packet, previous=None, head_axes=None)
    assert first["origin"] == "bounded_recovery" and first["response"] is not None
    assert second["origin"] == "frozen_skill" and second["response"] is None
    assert frozen.calls == 1 and first["skill_sha256"] == second["skill_sha256"]


def test_frozen_skill_resumes_after_a_known_correction():
    from benchmarks.robodojo_trax.eef_replay import FrozenSkill

    source = '''
def run_policy(sdk, params):
    if params["previous_motion"] is None:
        return {"abstain": True, "reason": "Acquisition stalled"}
    return {"arm": "left", "delta_m": [0,0,0.01], "grip": "closed",
            "reason": "Resume test lift", "verify": "Check object motion"}
'''
    pose=dict(position=[0,0,0], quaternion_wxyz=[1,0,0,0], frame="environment_origin",
              link="link6", gripper_opening_command=1.0)
    packet=dict(request_id="current", current_eef={"left":pose, "right":pose}, instruction="Lift", step_id=2)
    frozen=FrozenSkill(source, recovery_calls=1, recovery=reviewer)
    assert frozen(packet, previous=None, head_axes=None)["origin"]=="bounded_recovery"
    packet.update(request_id="next",step_id=7,previous_result={"correction_result":{"status":"targets_reached_not_grasp_verified"}})
    resumed=frozen(packet,previous=None,head_axes=None)
    assert resumed["origin"]=="frozen_skill" and resumed["response"]["request_id"]=="next"
    assert resumed["recovery_calls"]==1


def test_waypoint_replay_yields_after_unverified_recovery(tmp_path):
    import json
    from benchmarks.robodojo_trax.eef_replay import WaypointSkill

    plan = tmp_path / "skill.json"
    plan.write_text(json.dumps(dict(schema=1, waypoints=[{}], task="fixture", instruction="lift")))
    policy = WaypointSkill(plan, recovery_calls=2, recovery=reviewer)
    packet = dict(task="fixture", instruction="lift", episode_id="episode", request_id="current",
                  step_id=59, previous_result={"correction_result": {
                      "final_arrival_verified": False, "status": "finger_stability_timeout"}})
    previous = (dict(episode_id="episode", step_id=49, request_id="before"),
                dict(request_id="before", origin="bounded_recovery"))
    out = policy(packet, previous=previous, head_axes=None)
    assert out["response"] is None and "finger_stability_timeout" in out["draft"]["reason"]
    assert policy.index == 0 and policy.calls == 0 and policy.remaining == 2


def test_paced_replay_checks_host_rate_before_actuation(tmp_path):
    host = Host()
    host.meta = {"control_dt": .05}
    with pytest.raises(ValueError, match="rates"):
        collect(host, tmp_path/"paced", 1, reviewer=reviewer, required_control_dt=.04)
    assert host.calls == 0


def test_demo_cadence_respects_host_budget_and_measured_elapsed_time(tmp_path):
    import json
    from benchmarks.robodojo_trax.eef_replay import WaypointSkill

    pose = dict(position=[0., 0., 0.], quaternion_wxyz=[1., 0., 0., 0.], gripper_closed=False)
    plan = dict(schema=1, task="fixture", instruction="reach", frequency_hz=25,
                waypoints=[dict(frame=f, arms={side: dict(pose, position=[x, 0., 0.]) for side in
                                              ("left", "right")}) for f, x in [(0, 0.), (12, .099)]])
    path = tmp_path/"plan.json"
    path.write_text(json.dumps(plan))
    skill = WaypointSkill(path, pace_from_demo=True)
    obs = dict(task="fixture", instruction="reach", episode_id="ep", step_id=0, request_id="a",
               remaining_steps=100, current_eef={s: dict(pose, frame="environment_origin", link="link6",
                                                        gripper_opening_command=1.) for s in ("left","right")})
    first = skill(obs, previous=None, head_axes=None)
    def fresh(prior, decision, tick, x, remaining):
        packet = dict(prior, step_id=tick, remaining_steps=remaining, request_id=str(tick),
                      current_eef={s:dict(v,position=[x,0.,0.]) for s,v in prior["current_eef"].items()},
                      previous_result=dict(correction_result=dict(final_arrival_verified=True)))
        return packet, skill(packet, previous=(prior,decision), head_axes=None)
    obs, command = fresh(obs, first, 2, 0., 98)
    assert command["response"]["steps"] == 5 and not command["waypoint_endpoint"]
    obs, command = fresh(obs, command, 11, .049, 89)
    assert command["response"]["steps"] == 3
    _, command = fresh(obs, command, 12, .098, 1)
    assert command["response"]["steps"] == 1


def test_preclose_replays_recorded_aperture_only_during_open_approach(tmp_path):
    import json
    from benchmarks.robodojo_trax.eef_replay import WaypointSkill

    pose = dict(position=[0.,0.,0.],quaternion_wxyz=[1.,0.,0.,0.],gripper_closed=False)
    path = tmp_path/"skill.json"
    path.write_text(json.dumps(dict(schema=1, task="fixture", instruction="reach",
        waypoints=[dict(frame=i,arms={"left":pose,"right":dict(pose,gripper_closed=(i==2))})
                   for i in range(4)], preclose_openings={"1":{"right":.64}})))
    policy = WaypointSkill(path)
    prior = None
    for i in range(4):
        obs = dict(task="fixture",instruction="reach",request_id=str(i),step_id=i,episode_id="a",
                   current_eef={s:dict(pose,frame="environment_origin",link="link6",gripper_opening_command=1.)
                                for s in ("left","right")})
        if prior:
            obs["previous_result"] = dict(correction_result=dict(final_arrival_verified=True))
        command = policy(obs, previous=prior, head_axes=None)
        target = command["response"]["target"]
        assert target["right"].get("gripper_opening") == (.64 if i==1 else None)
        assert target["right"]["gripper_closed"] == (i==2)
        assert "gripper_opening" not in target["left"]
        prior = obs, command
