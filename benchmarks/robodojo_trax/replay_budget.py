"""Preview the ESI v2 command budget of a frozen dual-arm simulator skill."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

from .joint_prefix import protected_source_mask


def preview(actions, initial_state, fk, protected):
    from hybrid_rollout.robodojo.downsampling import configuration
    from hybrid_rollout.robodojo.flywheel.action_downsampling import ActionDownsampler, algorithm_version

    config = configuration(dict(ROLLOUT_ACTION_DOWNSAMPLING="error",
                                ROLLOUT_DOWNSAMPLING_CONFIG='{"gripper_epsilon":0.005}'))
    if algorithm_version(config) != "joint_fk_rdp_significant_gripper_v2":
        raise ValueError("Expected the frozen RoboDojo ESI v2 selector")
    selector = ActionDownsampler(config, fk)
    selected = []
    state = np.asarray(initial_state)
    for start in range(0, len(actions), 15):
        window = actions[start:start+50]
        indices, _ = selector.select(window[:15], state, lookahead=window)
        keep = np.union1d(indices, np.flatnonzero(protected[start:start+15]))
        selected.extend((start+keep).tolist())
        selector.acknowledge(window[keep], state)
        state = window[keep[-1]]
    return selected


def local_fk(robot):
    import yaml
    from hybrid_rollout.robodojo.robodojo_server.kinematics import ArmFK

    cfg = yaml.safe_load((robot/"robot_config.yml").read_text())
    model = ArmFK(robot/"X5A.urdf", cfg["arm_joints_name"], cfg["base_link"], cfg["ee_link"])
    @lru_cache(maxsize=8192)
    def matrix(key):
        return model.matrix(np.frombuffer(key, dtype=np.float32))
    def batch(rows):
        rows = np.asarray(rows, np.float32)
        return np.stack([[matrix(row[:6].tobytes()), matrix(row[7:13].tobytes())] for row in rows])
    return batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("skill", "reset_observation", "robot"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    with np.load(args.skill, allow_pickle=False) as data:
        actions = data["actions"].astype(np.float32)
        protected = (protected_source_mask(data["protected_source_intervals"], len(actions))
                     if "protected_source_intervals" in data else np.zeros(len(actions), bool))
    with np.load(args.reset_observation, allow_pickle=False) as obs:
        selected = preview(actions, obs["states"], local_fk(args.robot), protected)
    print(json.dumps(dict(scope="Kinematic command-budget preview, using the last selected target as the next initial state. Requires validation against native ACKs.",
                          skill_sha256=hashlib.sha256(args.skill.read_bytes()).hexdigest(),
                          urdf_sha256=hashlib.sha256((args.robot/"X5A.urdf").read_bytes()).hexdigest(),
                          active_commands=len(selected), source_frames=selected)))


if __name__ == "__main__":
    main()
