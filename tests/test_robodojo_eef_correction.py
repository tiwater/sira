import pytest
pytest.importorskip("scipy")

import json

import pytest

from benchmarks.robodojo_trax.eef_correction import bind, review_request


def test_eef_only_observation_bound_review(tmp_path):
    observation = tmp_path / "observation.json"
    observation.touch()
    images = []
    for camera in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
        path = tmp_path / (camera + ".png")
        path.touch()
        images.append(dict(camera=camera, path=str(path)))
    pose = dict(position=[0.1, 0.2, 0.3], quaternion_wxyz=[1,0,0,0],
                gripper_opening_command=1.0, frame="environment_origin", link="link6")
    packet = dict(observation_path=str(observation), request_id="current", current_eef={"left":pose, "right":pose},
                  images=images, rollout_finished=False, next_call={"tool":"robodojo_act"},
                  evaluation_method="gpt_only", instruction="Pick up the tool.")
    draft = dict(arm="left", delta_m=[0,0,0.02], grip="open", reason="Clearance visible", verify="Check clearance")

    def worker(backend, prompt, timeout, **kwargs):
        assert backend == "codex_cli" and len(kwargs["images"]) == 3
        return {"raw_output":json.dumps(draft)}

    result = review_request(packet, worker=worker)
    action = result["response"]
    assert action["request_id"] == "current" and action["steps"] == 1
    assert action["target"]["left"]["position"] == pytest.approx([0.1,0.2,0.32])
    assert action["target"]["right"]["position"] == pose["position"]
    assert bind(packet, {"abstain":True, "reason":"Occluded"}) is None
    with pytest.raises(ValueError):
        bind(packet, {**draft, "delta_m":[0.051,0,0]})
    packet["current_eef"]["right"] = {**pose,"gripper_opening_command":0.4}
    assert bind(packet, draft) is None
    with pytest.raises(ValueError):
        review_request({**packet,"rollout_finished":True}, worker=worker)


def test_environment_rotation_composes_before_measured_orientation():
    from math import cos, sin, sqrt

    c = sqrt(0.5)
    pose = dict(position=[0,0,0], quaternion_wxyz=[c,c,0,0],
                gripper_opening_command=1, frame="environment_origin",link="link6")
    packet = dict(request_id="id",current_eef={"left":pose,"right":pose})
    draft = dict(arm="right",delta_m=[0,0,0],rotation_rad=[0,0,.2],grip="open",
                 reason="Observed misalignment",verify="Check alignment")
    targets=bind(packet,draft)["target"]
    assert targets["right"]["quaternion_wxyz"] == pytest.approx([c*cos(.1),c*cos(.1),c*sin(.1),c*sin(.1)])
    assert targets["left"]["quaternion_wxyz"] == pose["quaternion_wxyz"]
    with pytest.raises(ValueError):
        bind(packet,{**draft,"rotation_rad":[0,0,.36]})
