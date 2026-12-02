import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


@pytest.mark.parametrize("enabled", [True, False])
def test_act_replanning_preserves_observer_executor_and_reset(monkeypatch, tmp_path, enabled):
    pytest.importorskip("numpy")
    from benchmarks import robodojo_trax

    class ActionModel:
        def __init__(self, cfg):
            self.model = SimpleNamespace(temporal_agg=cfg["temporal_agg"], query_frequency=50)
            self.obs = None

        def reset(self):
            self.obs = None

        def update_obs(self, obs):
            self.obs = obs

        def get_action(self):
            return [self.obs["state"]]

    fake = ModuleType("XPolicyLab.policy.ACT.model")
    fake.Model = ActionModel
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    path = Path(robodojo_trax.__file__).with_name("model.py")
    spec = importlib.util.spec_from_file_location("native_adapter", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    design = {"status": "frozen", "chunk_size": 50, "selection": {"interval": 1}}
    design_path = tmp_path / "design.json"
    design_path.write_text(json.dumps(design))
    cfg = {"chunk_size": 50, "temporal_agg": True}
    if enabled:
        cfg["trax_replanning_design"] = str(design_path)
    model = mod.Model(cfg)
    assert model.model.temporal_agg is (not enabled)
    assert model.model.query_frequency == (1 if enabled else 50)
    state = {key: [0.0] * width for key, width in mod.JOINT_WIDTHS.items()}
    model.update_obs({"state": state})
    assert set(model.get_action()[0]) == set(state)
    model.reset()
    with pytest.raises(RuntimeError, match="fresh observation"):
        model.get_action()
    if enabled:
        cfg["chunk_size"] = 25
        with pytest.raises(ValueError, match="ACT horizon"):
            mod.Model(cfg)


def test_comparison_requires_both_complete_native_splits():
    from benchmarks.robodojo_trax.evaluate_replanning import score_comparison

    rows = {str(i): {"layout_id": i, "success": i == 3, "score": float(i == 3)} for i in range(10)}
    native = {"eval_time": 10, "details": rows}
    report = {"splits": {"sweep_blocks": {"native": native}}}
    ref = {"scored_cases": 20, "successes": 2, "score_out_of_100": 10}
    with pytest.raises(ValueError, match="Both"):
        score_comparison(report, ref)
    report["splits"]["sweep_blocks_random"] = {"native": native}
    assert score_comparison(report, ref)["score_difference"] == 0
    rows["8"]["layout_id"] = 7
    with pytest.raises(ValueError, match="duplicated"):
        score_comparison(report, ref)
