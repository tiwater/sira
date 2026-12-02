import pytest
pytest.importorskip("cv2")
pytest.importorskip("numpy")
pytest.importorskip("scipy")

import pytest

from benchmarks.robodojo_trax.regrasp_phase import handover_acquisitions


def points(states):
    return {"waypoints": [
        {"frame": i, "arms": {
            "left": {"gripper_closed": left, "position": [0, 0, height]},
            "right": {"gripper_closed": right, "position": [0, 0, height]}}}
        for i, (left, right, height) in enumerate(states)]}


@pytest.mark.parametrize("reverse", [False, True])
def test_only_open_wrist_apex_between_release_and_close(reverse):
    states = [(True, True, 10), (False, True, 1), (False, True, 3),
              (False, True, 2), (True, True, 4)]
    if reverse:
        states = [(right, left, z) for left, right, z in states]
    [phase] = handover_acquisitions(points(states))
    assert phase["arm"] == ("right" if reverse else "left")
    assert (phase["release"], phase["observe"], phase["close"]) == (1, 2, 4)


def test_peer_release_invalidates_acquisition():
    assert handover_acquisitions(points([(True, True, 0), (False, True, 1),
                                         (False, False, 2), (True, True, 1)])) == []


def test_acquisition_reconciles_and_translates_only_free_hand(tmp_path):
    import copy
    import cv2
    import numpy as np
    from benchmarks.robodojo_trax.regrasp_registration import AcquisitionReference

    plan = points([(True, True, 0), (False, True, 1), (False, True, 3),
                   (True, True, 2), (True, True, 2), (True, False, 2)])
    plan["source_sha256"] = "source"
    patch = np.random.default_rng(42).integers(10, 230, (21, 21, 3), dtype=np.uint8)
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[40:61, 50:71] = patch
    image_path = tmp_path/"high.png"
    cv2.imwrite(str(image_path), image)
    path = tmp_path/"ref.npz"
    camera = np.eye(4)
    camera[2, 3] = 1.
    np.savez(path, **handover_acquisitions(plan)[0], source_sha256="source", shape=image.shape,
             world=[0, 0, 0], camera=camera, intrinsic=[[100, 0, 50], [0, 100, 50], [0, 0, 1]],
             patch=patch, mask=np.ones((21, 21), np.uint8), grasp=[50, 50], origin=[40, 40])
    reference = AcquisitionReference(path, plan)
    action = dict(request_id="r", mode="eef", steps=1, target={
        "left": dict(gripper_closed=False), "right": dict(gripper_closed=True)})
    packet = dict(step_id=9, current_eef={"left": dict(gripper_opening_command=1)},
                  images=[dict(camera="cam_high", path=str(image_path))],
                  previous_result=dict(start_tick=6, end_tick=8, response=action,
                                       correction_result=dict(final_arrival_verified=True)))
    prior = (dict(step_id=6), dict(response=action))
    original = copy.deepcopy(plan)
    with pytest.raises(ValueError, match="arrival"):
        reference.align(plan, packet, prior)
    assert plan == original
    packet["previous_result"]["end_tick"] = 9
    image[5:26, 5:26] = patch
    cv2.imwrite(str(image_path), image)
    with pytest.raises(ValueError, match="ambiguous"):
        reference.align(plan, packet, prior)
    assert plan == original
    image[5:26, 5:26] = 0
    cv2.imwrite(str(image_path), image)
    reference.align(plan, packet, prior)
    assert reference.result["observation_tick"] == 9
    assert [p["arms"]["left"]["position"][0] for p in plan["waypoints"]] == pytest.approx(
        [0, 0, .1, .1, .05, 0])
    assert [p["arms"]["right"] for p in plan["waypoints"]] == [
        p["arms"]["right"] for p in original["waypoints"]]


def test_donated_posture_preserves_finger_anchor_and_restores_peer_and_release():
    import copy
    import numpy as np
    from scipy.spatial.transform import Rotation
    from benchmarks.robodojo_trax.acquisition_posture import apply_posture
    from benchmarks.robodojo_trax.demonstration import rotation, wxyz

    plan = points([(False, True, 0), (False, True, 1), (True, True, 1),
                   (True, True, 2), (True, False, 2)])["waypoints"]
    for p in plan:
        p["arms"]["left"]["quaternion_wxyz"] = [1, 0, 0, 0]
    old = copy.deepcopy(plan)
    anchor = [.12, 0., 0.]
    donor = wxyz(Rotation.from_euler("y", [20., 40., 60.], degrees=True))
    apply_posture(plan, "left", 0, 2, 4, dict(anchor=anchor, donor_quaternions=donor))
    for p, source, angle in zip(plan, old, [20, 40, 60, 30, 0]):
        t = p["arms"]["left"]
        q = rotation(t["quaternion_wxyz"])
        assert np.rad2deg(q.magnitude()) == pytest.approx(angle)
        assert np.asarray(t["position"]) + q.apply(anchor) == pytest.approx(
            np.asarray(source["arms"]["left"]["position"]) + anchor)
        assert p["arms"]["right"] == source["arms"]["right"]
    assert plan[-1] == old[-1]
