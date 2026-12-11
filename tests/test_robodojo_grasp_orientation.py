import json
from copy import deepcopy
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")
pytest.importorskip("scipy")

from benchmarks.robodojo.demonstration import rotation
from benchmarks.robodojo.grasp_orientation import planar_yaw, register_orientation
from benchmarks.robodojo.grasp_registration import register


def test_planar_rotation_sign_for_overhead_camera():
    camera = np.eye(4)
    camera[2, 3] = 2.
    intrinsic = np.diag([300., 300., 1.])
    yaw = planar_yaw(camera, intrinsic, np.array([0., 0., 1.]),
                     np.array([11., 23.]), 30.)
    assert np.degrees(yaw) == pytest.approx(30.)


@pytest.mark.skip(reason="RoboDojo testbed is paused by operator decision and its .npz trials were removed from tests/fixtures/robodojo-eef-correction (commit f0218d3); this case cannot run without them.")
def test_registered_rotation_preserves_grasp_location_and_handoff():
    root = Path(__file__).resolve().parents[1] / "tests/fixtures/robodojo-eef-correction"
    plan = json.loads((root / "nominal/sweep_blocks.json").read_bytes())
    ref = root / "nominal/sweep-reference.npz"
    image = cv2.imread(str(root / "native-sweep-development/tick-000.png"))
    translated, oriented = deepcopy(plan), deepcopy(plan)
    register(translated, ref, image)
    result = register_orientation(oriented, ref, image)
    assert abs(result["planar_yaw_rad"]) > .01
    side = result["arm"]
    with np.load(ref) as data:
        grasp = data["grasp"]
    for source, before, after in zip(plan["waypoints"], translated["waypoints"], oriented["waypoints"]):
        if before["frame"] == result["close_frame"]:
            pose = source["arms"][side]
            offset = rotation(pose["quaternion_wxyz"]).inv().apply(grasp - pose["position"])
            def tip(point):
                wrist = point["arms"][side]
                return rotation(wrist["quaternion_wxyz"]).apply(offset) + wrist["position"]
            np.testing.assert_allclose(tip(before), tip(after), atol=1e-10)
        if before["frame"] >= result["restore_frame"] or before["frame"] == 0:
            assert after == before


def test_alignment_finishes_before_descent_and_preserves_release():
    from benchmarks.robodojo.grasp_registration import approach_weight

    assert [approach_weight(frame, 60, 100, 20) for frame in (0, 10, 20, 40, 60, 80, 100)] == [
        0., .5, 1., 1., 1., .5, 0.]


@pytest.mark.skip(reason="RoboDojo testbed is paused by operator decision and its .npz trials were removed from tests/fixtures/robodojo-eef-correction (commit f0218d3); this case cannot run without them.")
def test_rigid_approach_rotates_descent_about_registered_grasp():
    from scipy.spatial.transform import Rotation
    from benchmarks.robodojo.observation_pose import observation_index

    root = Path(__file__).resolve().parents[1] / "tests/fixtures/robodojo-eef-correction"
    plan = json.loads((root/"nominal/sweep_blocks.json").read_bytes())
    ref = root/"nominal/sweep-reference.npz"
    image = cv2.imread(str(root/"native-sweep-development/tick-000.png"))
    apex = plan["waypoints"][observation_index(plan)]["frame"]
    rigid, wrist = deepcopy(plan), deepcopy(plan)
    result = register_orientation(rigid, ref, image, aligned_by=apex, rotate_approach=True)
    register_orientation(wrist, ref, image, aligned_by=apex)
    arm = result["arm"]
    turn = Rotation.from_rotvec([0, 0, result["planar_yaw_rad"]])
    def displacement(skill):
        points = {p["frame"]: np.asarray(p["arms"][arm]["position"]) for p in skill["waypoints"]}
        return points[result["close_frame"]] - points[apex]
    np.testing.assert_allclose(displacement(rigid), turn.apply(displacement(plan)), atol=1e-10)
    for a, b in zip(rigid["waypoints"], wrist["waypoints"]):
        if a["frame"] == result["close_frame"]:
            np.testing.assert_allclose(a["arms"][arm]["position"], b["arms"][arm]["position"], atol=1e-10)
        if a["frame"] == 0 or a["frame"] >= result["restore_frame"]:
            assert a == b
