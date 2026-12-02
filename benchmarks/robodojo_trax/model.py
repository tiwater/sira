"""Simulator-only XPolicyLab adapter for a frozen TRAX program over ACT proposals."""
import hashlib
import json
from pathlib import Path

import numpy as np
from XPolicyLab.policy.ACT.model import Model as ActionModel
from trax.sandbox import check_sandbox_ast_compliance, execute_sandboxed_python

JOINT_WIDTHS = {
    "left_arm_joint_state": 6,
    "right_arm_joint_state": 6,
    "left_ee_joint_state": 1,
    "right_ee_joint_state": 1,
}


def vectors(values):
    result = {}
    for key, width in JOINT_WIDTHS.items():
        arr = np.asarray(values[key])
        if arr.shape != (width,) or not np.isfinite(arr).all():
            raise ValueError(f"Invalid simulator vector {key}: expected {width} finite values")
        result[key] = arr.tolist()
    return result


class Model(ActionModel):
    def __init__(self, model_cfg):
        # ACT owns visual inference and joint proposals. TRAX may schedule a
        # fresh chunk each step, using the same cameras, weights and executor.
        design_path = model_cfg.get("trax_replanning_design")
        design = None
        if design_path:
            path = Path(__file__).parent / design_path
            design = json.loads(path.read_bytes())
            if (design.get("status") != "frozen" or design.get("selection", {}).get("interval") != 1
                    or type(design["selection"]["interval"]) is not int
                    or design.get("chunk_size") != model_cfg["chunk_size"]):
                raise ValueError("Expected a frozen per-step plan for this ACT horizon")
            model_cfg = {**model_cfg, "temporal_agg": False}
        super().__init__(model_cfg)
        if design is not None:
            self.model.query_frequency = design["selection"]["interval"]
            print("TRAX_REPLANNING " + json.dumps({
                "interval": self.model.query_frequency, "temporal_agg": self.model.temporal_agg,
                "design_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }), flush=True)
        self.source = Path(__file__).with_name("frozen_policy.py").read_text()
        check = check_sandbox_ast_compliance(self.source)
        if not check["compliant"]:
            raise ValueError(check["issues"])
        self.policy_digest = hashlib.sha256(self.source.encode()).hexdigest()
        self.reset()

    def reset(self):
        super().reset()
        self.measured = None
        self.calls = 0
        self.changed = 0

    def update_obs(self, obs):
        self.measured = None
        current = vectors(obs["state"])
        super().update_obs(obs)
        self.measured = current

    def get_action(self):
        if self.measured is None:
            raise RuntimeError("A fresh observation is required for every decision")
        current, self.measured = self.measured, None
        proposed = super().get_action()
        if len(proposed) != 1:
            raise ValueError("Expected one temporally aggregated ACT target")
        original = vectors(proposed[0])
        result, error = execute_sandboxed_python(
            self.source, None, entry_fn="run_policy",
            params={"measured": current, "proposal": original},
        )
        if error:
            raise RuntimeError(error)
        checked = vectors(result)
        self.calls += 1
        self.changed += int(any(
            not np.allclose(checked[key], original[key], rtol=0, atol=1e-6) for key in JOINT_WIDTHS
        ))
        if self.calls == 1 or self.calls % 50 == 0:
            print("TRAX_DECISIONS " + json.dumps({
                "sha256": self.policy_digest, "calls": self.calls, "changed": self.changed,
            }), flush=True)
        return [{key: np.asarray(value, dtype=np.float32) for key, value in checked.items()}]
