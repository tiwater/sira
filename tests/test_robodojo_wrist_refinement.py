import pytest
pytest.importorskip("cv2")
pytest.importorskip("numpy")
pytest.importorskip("scipy")

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from benchmarks.robodojo.eef_replay import WaypointSkill
from benchmarks.robodojo.wrist_refinement import WristRefinement


BANK = (Path(__file__).resolve().parents[1] /
        "tests/fixtures/robodojo-eef-correction/native-pack-development/selected-object")


@pytest.mark.skip(reason="RoboDojo testbed is paused by operator decision and its .npz trials were removed from tests/fixtures/robodojo-eef-correction (commit f0218d3); this case cannot run without them.")
def test_wrist_geometry_and_abstention(tmp_path):
    skill = WaypointSkill(BANK / "waypoints.json", grasp_reference=BANK / "reference.npz")
    review = WristRefinement(skill, BANK / "wrist-reference.npz")
    # Measured link6 pose at the reference exposure in training episode 4, frame 20.
    pose = dict(position=[.21601114, -.27454418, .99381953],
                quaternion_wxyz=[.38802963, -.37911698, .06873184, .83724493],
                frame="environment_origin", link="link6",
                gripper_opening_command=1.)
    path = str(tmp_path / "wrist.png")
    with np.load(BANK / "wrist-reference.npz") as ref:
        assert cv2.imwrite(path, ref["image"])
    packet = dict(step_id=20, current_eef={review.arm: pose},
                  images=[dict(camera=f"cam_{review.arm}_wrist", path=path)])
    skill.registration = dict(close_frame=66, restore_frame=132, proposed_shift_m=[0., 0., 0.])
    assert np.linalg.norm(review.refine(packet)["residual_m"]) < .001
    pose["gripper_opening_command"] = .3
    before = json.dumps(skill.plan)
    assert "residual_m" not in review.refine(packet)
    pose["gripper_opening_command"] = 1.
    assert cv2.imwrite(path, np.zeros(review.shape, np.uint8))
    assert "residual_m" not in review.refine(packet)
    assert json.dumps(skill.plan) == before
    packet.update(episode_id="other", previous_result={})
    prior = dict(episode_id="original", step_id=10)
    decision = dict(waypoint=review.index, waypoint_endpoint=True)
    with pytest.raises(ValueError, match="Unmatched"):
        review(packet, previous=(prior, decision), head_axes=None)
