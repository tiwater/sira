import json
from zipfile import ZipFile

import pytest

from trax.rollout_review import review


def inputs(tmp_path):
    archive = tmp_path / "rollout.zip"
    row = {"step": 0, "objects": {"broom": [0, 0, 0]}, "end_link": {}, "finger_joints": {}}
    with ZipFile(archive, "w") as bundle:
        bundle.writestr("trace.jsonl", json.dumps(row))
        bundle.writestr("native.json", '{"score":0}')
    policy = tmp_path / "baseline.py"
    policy.write_text('def run_policy(sdk, params):\n    return params["proposal"]')
    return archive, policy


@pytest.mark.parametrize("bad", [False, True])
def test_controller_owns_draft_gate(tmp_path, bad):
    archive, policy = inputs(tmp_path)
    prompts = []
    output = tmp_path / "run"

    def worker(provider, prompt, timeout, *, model, reasoning_effort):
        assert (provider, model, reasoning_effort) == ("codex_cli", "gpt-6-astra", "medium")
        prompts.append(prompt)
        if len(prompts) == 1:
            value = {"metrics": ["broom.max_rise_mm"]}
        else:
            assert '"broom.max_rise_mm": 0' in prompt
            value = dict(diagnosis="test", uncertainty="test", next_test="test",
                         source=("import os\n" if bad else "") + policy.read_text())
        return {"raw_output": json.dumps(value)}

    status = review([archive], policy, output, worker=worker)
    assert status == ("draft_rejected" if bad else "awaiting_simulator_trial")
    assert (output / "candidate.py").exists() == (not bad)
    with pytest.raises(FileExistsError):
        review([archive], policy, output, worker=worker)
    assert len(prompts) == 2


def test_unknown_metric_retains_failure(tmp_path):
    archive, policy = inputs(tmp_path)
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="unavailable"):
        review([archive], policy, output,
               worker=lambda *a, **kw: {"raw_output": '{"metrics":["imagined_contact"]}'})
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "failed"
    assert len(report["calls"]) == 1
    assert not (output / "candidate.py").exists()


def test_recorded_policy_identity_drift_blocks_worker(tmp_path):
    arm = tmp_path / "aggregated"
    arm.mkdir()
    archive, policy = inputs(arm)
    (tmp_path / "provenance.json").write_text('{"policy_sha256":"different"}')
    with pytest.raises(ValueError, match="differs from the rollout manifest"):
        review([archive], policy, tmp_path / "review", worker=lambda *a: pytest.fail())
