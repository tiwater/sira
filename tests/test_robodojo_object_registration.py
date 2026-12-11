from pathlib import Path

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from benchmarks.robodojo.object_registration import locate, plane_projection, project


@pytest.mark.skip(reason="RoboDojo testbed is paused by operator decision and its .npz trials were removed from tests/fixtures/robodojo-eef-correction (commit f0218d3); this case cannot run without them.")
def test_segment_registration_recovers_training_identity_and_declines_blank():
    bank = (Path(__file__).resolve().parents[1] /
            "tests/fixtures/robodojo-eef-correction/native-pack-development/layout11-selection")
    with np.load(bank/"object-reference.npz") as data:
        source = data["image"]
    with np.load(bank/"reference.npz") as data:
        grasp = data["grasp"]
        expected = project(plane_projection(data["camera"], data["intrinsic"], grasp[2]), grasp[:2])
    same = locate(source, source.copy(), bank/"reference.npz")
    assert same["mask_iou"] > .98
    assert abs(same["world_yaw_rad"]) < .01
    np.testing.assert_allclose(same["pixel"], expected, atol=.5)
    with pytest.raises(ValueError):
        locate(source, np.zeros_like(source), bank/"reference.npz")


def test_grabcut_cannot_use_foreground_outside_complete_detector_box():
    from benchmarks.robodojo.object_registration import boxed_component

    im = np.full((120, 180, 3), 180, np.uint8)
    cv2.rectangle(im, (45, 35), (95, 65), (13, 33, 58), -1)
    cv2.rectangle(im, (96, 42), (109, 55), (13, 33, 58), -1)
    m, _ = boxed_component(im, [40, 30, 97, 70], constrain_to_box=True)
    assert m[50,70] and not m[50,100]
    with pytest.raises(ValueError,match="complete"):
        boxed_component(im,[0,30,97,70],constrain_to_box=True)


def test_wrist_framing_moves_only_to_recover_a_clipped_footprint():
    from benchmarks.robodojo.pickup_trial import frame_shift

    camera = np.eye(4)
    camera[2, 3] = 1
    calibration = dict(grasp=np.zeros(3), camera=camera, wrist_mount=np.eye(4),
                       intrinsic=np.array([[100., 0., 50.], [0., 100., 50.], [0., 0., 1.]]))
    calibration["wrist_target_intrinsic"] = calibration["intrinsic"]
    box = [30, 30, 70, 70]
    shape = (101, 101, 3)
    np.testing.assert_allclose(frame_shift(calibration, camera, box, shape), 0.)
    displaced = camera.copy()
    displaced[0, 3] = .35
    np.testing.assert_allclose(frame_shift(calibration, displaced, box, shape), [-.35, 0.], atol=1e-12)
    with pytest.raises(ValueError):
        frame_shift(calibration, displaced, [0, 0, 100, 100], shape)


@pytest.mark.parametrize(("xy", "yaw", "admitted"), [
    ([.02, .01], np.pi - .02, True),
    ([.02, .01], np.pi / 2, False),
    ([.08, .01], np.pi, False),
    ([.3, .1], np.pi, False),
])
def test_wrist_direction_requires_colocated_overhead_support(monkeypatch, xy, yaw, admitted):
    from benchmarks.robodojo import pickup_trial

    monkeypatch.setattr(pickup_trial, "wrist_reading",
                        lambda *args: ({"world_yaw_rad": yaw}, np.array(xy), np.eye(3)))
    def hypothesis(*args, view_half_turn, **kwargs):
        return {"pixel": [0., 0.], "world_yaw_rad": -np.pi if view_half_turn else 0.}

    monkeypatch.setattr(pickup_trial, "locate", hypothesis)
    args = ({"source_bgr": None, "source_box": None}, {}, None, {}, None, [-.2, -.2, .2, .2])
    if admitted:
        assert pickup_trial.cross_view_contact(*args)["world_yaw_rad"] == yaw
    else:
        with pytest.raises(ValueError):
            pickup_trial.cross_view_contact(*args)


def test_raised_bridge_checks_every_segment_and_lifts_before_transfer():
    from scipy.spatial.transform import Rotation
    from benchmarks.robodojo.pickup_trial import raised_bridge

    def pose(q):
        matrix = np.eye(4)
        matrix[:3, 3] = q[:3]
        matrix[:3, :3] = Rotation.from_rotvec(q[3:]).as_matrix()
        return matrix

    class Guard:
        def __init__(self):
            self.segments = []

        def validate_path(self, segment):
            self.segments.append(segment.copy())

    guard = Guard()
    start = np.zeros(6)
    goal = np.array([.04, 0., -.01, 0., 0., .1])
    path = raised_bridge(start, goal, pose, (-np.ones(6), np.ones(6)), guard, np.zeros(3), .03)
    assert len(path) == len(guard.segments)
    assert np.all(path[(path[:, 0] > .002) & (path[:, 0] < .038), 2] > .027)
    np.testing.assert_allclose(path[-1], goal, atol=.001)


def test_end_features_detect_half_turn_displacement_and_occlusion():
    from benchmarks.robodojo.stationary_appearance import compare

    image = np.full((140, 180, 3), 200, np.uint8)
    rng = np.random.default_rng(41)
    image[54:86, 42:138] = rng.integers(0, 125, (32, 96, 3), dtype=np.uint8)
    box = [39, 51, 141, 89]
    assert compare(image, image.copy(), box)["supported"]
    rotated = image.copy()
    rotated[54:86, 42:138] = image[54:86, 42:138][::-1, ::-1]
    assert not compare(image, rotated, box)["supported"]
    assert not compare(image, np.roll(image, 10, axis=1), box)["supported"]
    obscured = image.copy()
    obscured[:, 90:] = 200
    assert not compare(image, obscured, box)["supported"]


def test_carry_rejects_transit_below_held_object():
    from benchmarks.robodojo.held_placement import heading_carry

    with pytest.raises(ValueError, match="carry envelope"):
        heading_carry(np.zeros(6), lambda _: np.eye(4), None, None, np.zeros(3),
                      np.array([0., 0., .12]), 0., .08, .2)


def test_bridge_subdivision_preserves_joint_step_limit():
    from benchmarks.robodojo.pickup_trial import raised_bridge

    def pose(q):
        result = np.eye(4)
        result[0, 3] = .025 * q[0]
        return result

    class Guard:
        def validate_path(self, segment):
            assert np.max(abs(np.diff(segment, axis=0))) <= .1

    args = (np.array([0.]), np.array([.8]), pose, ([-1.], [1.]), Guard(), np.zeros(3), 0.)
    with pytest.raises(ValueError, match="joint step"):
        raised_bridge(*args)
    path = raised_bridge(*args, subdivide=True)
    np.testing.assert_allclose(path[-1], args[1], atol=.001)
