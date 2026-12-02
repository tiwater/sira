import json
import pytest
from benchmarks.robodojo_trax.native_outcome import archive, validated_outcome


def test_incomplete_native_episode_and_authoritative_fractional_score(tmp_path):
    server = tmp_path / "sim"
    trax = tmp_path / "run/trax"
    server.mkdir()
    trax.mkdir(parents=True)
    receipt = dict(episode_id="run-a", step_id=21, success=False, terminated=False, truncated=False,
                   evaluation_case=None, reason="abstained")
    summary = dict(receipt, complete=False)
    verdict = dict(complete=False, status="incomplete", evaluation_case=None, native_control_steps=21,
                   reason="abstained", valid_for_success_rate=False, native_score=None, native_success=None)
    trace = dict(episode_id="run-a", result=receipt)
    assert validated_outcome(trace, summary, verdict)["native_success"] is None
    with pytest.raises(ValueError):
        validated_outcome(trace, dict(summary, episode_id="run-b"), verdict)
    with pytest.raises(ValueError):
        validated_outcome(trace, summary, dict(verdict, native_score=0.0))

    receipt.update(truncated=True, reason="terminal")
    summary.update(receipt, complete=True)
    verdict.update(complete=True, status="native_completed", reason="terminal", valid_for_success_rate=True,
                   native_score=0.4, native_success=False)
    for path, value in [(server/"summary.json", summary), (server/"evaluation_outcome.json", verdict),
                        (trax/"summary.json", trace)]:
        path.write_text(json.dumps(value))
    assert archive(trax.parent, server)["native_score_100"] == 40.0
    assert archive(trax.parent, server)["native_success"] is False
    (server/"evaluation_outcome.json").write_text(json.dumps(dict(verdict, native_score=0.2)))
    with pytest.raises(ValueError):
        archive(trax.parent, server)


def test_panel_record_binds_scene_bytes_and_fingerprint_to_reset(tmp_path):
    import hashlib
    from benchmarks.robodojo_trax.full_skill_report import panel_reset_record

    scene = b'{"test":"layout"}'
    identity = dict(runtime_task="task_random",layout_id=4,eval_seed=0,
                    layout_sha256=hashlib.sha256(scene).hexdigest())
    (tmp_path/"scene_layout.json").write_bytes(scene)
    metadata = dict(task="task_random",layout_id=4,eval_seed=0,evaluation_case=identity)
    (tmp_path/"reset.json").write_text(json.dumps(dict(episode_id="run",step_id=0,metadata=metadata)))
    stamp = tmp_path/"initial_observation_fingerprint.json"
    stamp.write_text(json.dumps(dict(evaluation_case=identity,fields={"states":"fixture"})))
    assert panel_reset_record(tmp_path,identity,"run")["layout_sha256"] == identity["layout_sha256"]
    stamp.write_text(json.dumps(dict(evaluation_case=None,fields={})))
    with pytest.raises(ValueError):
        panel_reset_record(tmp_path,identity,"run")
    stamp.write_text(json.dumps(dict(evaluation_case=identity,fields={})))
    (tmp_path/"scene_layout.json").write_bytes(b"different layout")
    with pytest.raises(ValueError):
        panel_reset_record(tmp_path,identity,"run")
