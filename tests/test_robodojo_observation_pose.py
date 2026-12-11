import pytest
pytest.importorskip("cv2")
pytest.importorskip("numpy")
pytest.importorskip("scipy")

from pathlib import Path

import numpy as np
import pytest

from benchmarks.robodojo.eef_replay import WaypointSkill


@pytest.mark.skip(reason="RoboDojo testbed is paused by operator decision and its .npz trials were removed from tests/fixtures/robodojo-eef-correction (commit f0218d3); this case cannot run without them.")
def test_observation_motion_requires_open_grips_and_reconciled_arrival():
    bank = (Path(__file__).resolve().parents[1] /
            "tests/fixtures/robodojo-eef-correction/native-pack-development/selected-object")
    policy = WaypointSkill(bank/"waypoints.json", grasp_reference=bank/"reference.npz", observe_before_approach=True)
    pose = dict(position=[.30, -.35, .92], quaternion_wxyz=[1,0,0,0],
                gripper_opening_command=1., frame="environment_origin", link="link6")
    initial = dict(episode_id="episode", step_id=0, request_id="a", task=policy.plan["task"],
                   instruction=policy.plan["instruction"], current_eef={arm: dict(pose, position=goal["position"], quaternion_wxyz=goal["quaternion_wxyz"])
                                for arm, goal in policy.plan["waypoints"][0]["arms"].items()})
    ambiguous = dict(initial, current_eef={"right":dict(pose, gripper_opening_command=.5), "left":pose})
    assert policy(ambiguous, previous=None, head_axes=None)["response"] is None
    command = policy(initial, previous=None, head_axes=None)
    for side, target in command["response"]["target"].items():
        assert target["gripper_closed"] is False
        assert np.linalg.norm(np.array(target["position"]) - initial["current_eef"][side]["position"]) <= .049001
        if side == "left":
            assert target["position"] == initial["current_eef"][side]["position"]
    packet = dict(initial, step_id=2, request_id="b",
                  previous_result=dict(start_tick=0, end_tick=2, response=command["response"],
                                       correction_result=dict(final_arrival_verified=False)))
    assert policy(packet, previous=(initial,command), head_axes=None)["response"] is None
    assert policy.registration is None
    with pytest.raises(ValueError, match="Previous dispatch"):
        policy(dict(packet, episode_id="mismatch"), previous=(initial,command), head_axes=None)


@pytest.mark.skip(reason="RoboDojo testbed is paused by operator decision and its .npz trials were removed from tests/fixtures/robodojo-eef-correction (commit f0218d3); this case cannot run without them.")
def test_head_registration_uses_verified_apex_image(monkeypatch, tmp_path):
    import cv2
    from benchmarks.robodojo import grasp_registration

    bank = (Path(__file__).resolve().parents[1] /
            "tests/fixtures/robodojo-eef-correction/native-pack-development/selected-object")
    policy = WaypointSkill(bank / "waypoints.json", grasp_reference=bank / "reference.npz",
                           observe_before_approach=True)
    observed = []

    def capture(plan, reference, image, **kwargs):
        observed.append(int(image[0, 0, 0]))
        return {}

    monkeypatch.setattr(grasp_registration, "register", capture)
    def packet(index, tick):
        pose = policy.plan["waypoints"][index]["arms"]
        path = str(tmp_path / f"{tick}.png")
        assert cv2.imwrite(path, np.full((16, 16, 3), tick, np.uint8))
        return dict(task=policy.plan["task"], instruction=policy.plan["instruction"],
                    episode_id="a", step_id=tick, request_id=str(tick),
                    images=[dict(camera="cam_high", path=path)],
                    current_eef={side: dict(target, frame="environment_origin", link="link6",
                                            gripper_opening_command=1.) for side, target in pose.items()})
    previous = None
    for tick in range(policy.observation_index + 2):
        current = packet(min(tick, policy.observation_index), tick)
        if previous:
            prior, decision = previous
            current["previous_result"] = dict(start_tick=prior["step_id"], end_tick=tick,
                                               response=decision["response"],
                                               correction_result=dict(final_arrival_verified=True))
        decision = policy(current, previous=previous, head_axes=None)
        previous = current, decision
    assert observed == [policy.observation_index + 1]
    assert policy.registration["observation_tick"] == observed[0]
