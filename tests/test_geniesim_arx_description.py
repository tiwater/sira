"""Tool frame fixtures and optional replay against the matching Genie Sim checkout."""
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

np = pytest.importorskip("numpy")
Rotation = pytest.importorskip("scipy.spatial.transform").Rotation
from benchmarks.robocoliseum.geniesim_arx_description import ArxToolDescription


@pytest.fixture
def urdf(tmp_path):
    robot = ET.Element("robot", name="fixture")
    for side, sign in (("l", 1), ("r", -1)):
        flange, base, center = (f"arm_{side}_end_link", f"gripper_{side}_base_link", f"gripper_{side}_center")
        for name in (flange, base, center):
            ET.SubElement(robot, "link", name=name)
        for parent, child, xyz, rpy in (
            (flange, base, "1 0 0", f"0 0 {sign * np.pi/2}"),
            (base, center, "0.2 0 0", f"{np.pi/2} 0 0"),
        ):
            joint = ET.SubElement(robot, "joint", name=child + "_joint", type="fixed")
            ET.SubElement(joint, "parent", link=parent)
            ET.SubElement(joint, "child", link=child)
            ET.SubElement(joint, "origin", xyz=xyz, rpy=rpy)
    path = tmp_path / "fixture.urdf"
    ET.ElementTree(robot).write(path)
    return path


def test_composes_both_fixed_joints_and_preserves_handedness(urdf):
    robot = ArxToolDescription.from_urdf(urdf)
    pose = {"position": [0, 0, 0], "orientation": [0, 1, 0, 0]}
    obs = robot.observation({"base_link": {"left_arm": pose, "right_arm": pose}})
    for arm, sign in (("left_arm", 1), ("right_arm", -1)):
        center = obs["centers"][arm]
        np.testing.assert_allclose(center["position_m"], [-1, sign * 0.2, 0], atol=1e-12)
        axes = Rotation.from_quat(center["quaternion_xyzw"]).as_matrix()
        np.testing.assert_allclose(axes, [[0, 0, -sign], [sign, 0, 0], [0, -1, 0]], atol=1e-12)
    assert robot.manifest().urdf_sha256 == obs["urdf_sha256"]


@pytest.mark.parametrize("old,new", [('type="fixed"', 'type="revolute"'),
                                      ('parent link="arm_r_end_link"', 'parent link="arm_l_end_link"'),
                                      ('xyz="0.2 0 0"', 'xyz="nan 0 0"')])
def test_invalid_tool_chain(urdf, old, new):
    urdf.write_text(urdf.read_text().replace(old, new))
    with pytest.raises(ValueError):
        ArxToolDescription.from_urdf(urdf)


def test_only_available_base_frame_poses_produce_centers(urdf):
    robot = ArxToolDescription.from_urdf(urdf)
    pose = {"position": [0, 0, 0], "orientation": [0, 0, 0, 1]}
    for obs in (None, {"arm_base_link": {"right_arm": pose}}, {"base_link": {"right_arm": {}}}):
        assert robot.observation(obs)["centers"] == {"left_arm": None, "right_arm": None}
    half = {"base_link": {"left_arm": pose}}
    centers = robot.observation(half)["centers"]
    assert centers["left_arm"] and centers["right_arm"] is None
    for invalid in ([1, 1, 0, 0], [0, 0, 0, 0], [float("nan"), 0, 0, 1]):
        with pytest.raises(ValueError):
            robot.observation({"base_link": {"right_arm": {**pose, "orientation": invalid}}})


@pytest.mark.skipif("GENIESIM_ARX_URDF" not in os.environ, reason="requires the recorded simulator's URDF")
def test_recorded_centers_match_full_joint_chain():
    path = Path(os.environ["GENIESIM_ARX_URDF"])
    robot = ArxToolDescription.from_urdf(path)
    assert robot.urdf_sha256 == "d957e5705e116c147a184ffef0dd2753fe323d4a91535988cc63f1a2d4f75983"
    by_child = {j.find("child").get("link"): j for j in ET.parse(path).getroot().findall("joint")}
    archive = (Path(__file__).resolve().parents[1] / "tests/fixtures/robocoliseum-arx-blind-start"
               / "paired-cli/results-20261205/astra62")
    calls = json.loads((archive / "model-calls.json").read_text())
    commands = {c["turn"]: c for c in map(json.loads, (archive / "commands.jsonl").read_text().splitlines())}
    assert len(calls) == 12
    for call in calls:
        q = commands[call["turn"]]["arm_readback"]
        obs = call["observation"]
        assert q[6:] == obs["right_arm"]
        centers = robot.observation(obs["end_pose"])["centers"]
        for arm, side, joints in (("left_arm", "l", q[:6]), ("right_arm", "r", q[6:])):
            chain = []
            child = f"gripper_{side}_center"
            while child != "base_link":
                joint = by_child[child]
                chain.append(joint)
                child = joint.find("parent").get("link")
            angles = iter(joints)
            world = np.eye(4)
            for joint in reversed(chain):
                origin = joint.find("origin")
                rpy = np.fromstring(origin.get("rpy"), sep=" ")
                local = np.eye(4)
                local[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
                local[:3, :3] = Rotation.from_euler("ZYX", rpy[::-1]).as_matrix()
                if joint.get("type") == "revolute":
                    axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                    local[:3, :3] = local[:3, :3] @ Rotation.from_rotvec(next(angles) * axis).as_matrix()
                world = world @ local
            assert next(angles, None) is None
            center = centers[arm]
            np.testing.assert_allclose(center["position_m"], world[:3, 3], rtol=0, atol=1e-7)
            rotation = Rotation.from_quat(center["quaternion_xyzw"])
            np.testing.assert_allclose(rotation.as_matrix(), world[:3, :3], rtol=0, atol=1e-9)
