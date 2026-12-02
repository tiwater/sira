import pytest
pytest.importorskip("numpy")

import json

import numpy as np
import pytest

from benchmarks.robodojo_trax.freeze_recovered_replay import freeze


def test_compile_requires_a_contiguous_native_recovery(tmp_path):
    replay = tmp_path / "replay"
    native = tmp_path / "simulator"
    episode = "test-episode"
    run = native / episode
    replay.mkdir()
    run.mkdir(parents=True)

    def write(path, **values):
        path.write_text(json.dumps(values))

    write(replay / "run.json", episode_id=episode, task="test-task", layout=10,
          source_episode="training-source", pickup_trial_sha256="test-skill")
    write(replay / "pickup-outcome.json", episode_id=episode, start_tick=1, end_tick=2,
          dispatched=1, skill_sha256="test-skill", reason="bounded_pickup_ended")
    write(replay / "result.json", episode_id=episode, native_ticks=2, reason="pickup_development_probe")
    write(native / "reset.json", episode_id=episode, step_id=0, instruction="test instruction",
          metadata=dict(no_rollback=True, control_dt=.04))
    write(native / "summary.json", episode_id=episode, step_id=2)
    write(replay / "intent-0000.json", request_id="nominal", start_tick=0, source_frames=[0])
    write(replay / "receipt-0000.json", request_id="nominal", episode_id=episode, ack_count=1, step_id=1)
    write(replay / "pickup-intent-000.json", request_id="recovery", start_tick=1, count=1)
    write(replay / "pickup-receipt-000.json", request_id="recovery", episode_id=episode, count=1, end_tick=2)
    for i, key in enumerate(("nominal", "recovery")):
        write(run / f"action_{i:06}.json", valid=True, step_id=i + 1, source="student",
              student_prediction_id=key, executed_action=[float(i)] * 14)
    output = tmp_path / "frozen.npz"
    freeze(tmp_path, output)
    with np.load(output) as skill:
        np.testing.assert_array_equal(skill["actions"], [[0.] * 14, [1.] * 14])
    write(replay / "pickup-receipt-000.json", request_id="superseded", episode_id=episode, count=1, end_tick=2)
    rejected = tmp_path / "rejected.npz"
    with pytest.raises(ValueError, match="receipt"):
        freeze(tmp_path, rejected)
    assert not rejected.exists()


@pytest.mark.parametrize("stationary_ticks", [0, 3])
def test_registered_prefix_rejects_changed_executed_commands(tmp_path, monkeypatch, stationary_ticks):
    import hashlib
    from benchmarks.robodojo_trax import full_skill_report
    from benchmarks.robodojo_trax.freeze_recovered_replay import freeze_registered_prefix

    episode = "registered"
    replay = tmp_path / "replay"
    native = tmp_path / "simulator"
    replay.mkdir()
    (native / episode).mkdir(parents=True)
    actions = np.zeros((2, 14), dtype=np.float32)
    digest = hashlib.sha256(actions.tobytes()).hexdigest()
    score = dict(episode_id=episode, task="example", layout=13, model_calls=0,
                 native_status="native_completed", native_ticks=2 + stationary_ticks, active_skill_ticks=2, stationary_ticks=stationary_ticks,
                 prefix_sha256="parent", contact_registration=dict(registered_actions_sha256=digest,
                                                                    reference_sha256="geometry"))
    monkeypatch.setattr(full_skill_report, "report", lambda *args: score)
    (native / "reset.json").write_text(json.dumps(dict(episode_id=episode, instruction="move",
                                                       metadata=dict(no_rollback=True, control_dt=.04))))
    (replay / "receipt-0000.json").write_text(json.dumps(dict(step_id=2, request_id="request")))
    for i, action in enumerate(actions):
        path = native / episode / f"action_{i:06}.json"
        row = dict(valid=True, step_id=i+1, source="student", student_prediction_id="request",
                   executed_action=action.tolist())
        path.write_text(json.dumps(row))
    output = tmp_path / "verified.npz"
    freeze_registered_prefix(tmp_path, output, 1)
    with np.load(output) as frozen:
        np.testing.assert_array_equal(frozen["actions"], actions[:1])
    row["executed_action"][0] = .1
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="registered plan"):
        freeze_registered_prefix(tmp_path, tmp_path / "invalid.npz", 1)
    assert not (tmp_path / "invalid.npz").exists()


def test_dense_probe_requires_receipts_and_exact_execution(tmp_path):
    import hashlib
    from benchmarks.robodojo_trax.freeze_recovered_replay import freeze_dense_probe

    native = tmp_path / "simulator"
    replay = tmp_path / "replay"
    (native / "probe").mkdir(parents=True)
    replay.mkdir()
    parent = tmp_path / "skill.npz"
    actions = np.zeros((1, 14), dtype=np.float32)
    np.savez(parent, actions=actions, source_episode="parent", task="test", layout=2)
    def record(path, **fields):
        path.write_text(json.dumps(dict(episode_id="probe", **fields)))
    record(replay / "run.json", prefix_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),
           preset="dense", model_calls=0, source_episode="parent", task="test", layout=2, source_frames=1)
    record(replay / "result.json", reason="prefix_exhausted", native_ticks=1)
    record(native / "summary.json", reason="prefix_exhausted", step_id=1)
    record(native / "reset.json", step_id=0, metadata=dict(no_rollback=True))
    record(replay / "intent-0000.json", start_tick=0, source_frames=[0], request_id="request")
    record(replay / "receipt-0000.json", step_id=1, ack_count=1, request_id="request")
    action = native / "probe" / "action_000000.json"
    record(action, source="student", step_id=1, valid=True, student_prediction_id="request",
           executed_action=actions[0].tolist())
    output = tmp_path / "verified.npz"
    freeze_dense_probe(tmp_path, parent, output)
    with np.load(output) as data:
        assert str(data["source_episode"]) == "probe"
        np.testing.assert_array_equal(data["actions"], actions)
    record(action, source="student", step_id=1, valid=True, student_prediction_id="request",
           executed_action=[1.] * 14)
    with pytest.raises(ValueError, match="Native command"):
        freeze_dense_probe(tmp_path, parent, tmp_path / "invalid.npz")
    record(replay / "receipt-0000.json", step_id=1, ack_count=1, request_id="stale")
    with pytest.raises(ValueError, match="receipt"):
        freeze_dense_probe(tmp_path, parent, tmp_path / "invalid.npz")
    assert not (tmp_path / "invalid.npz").exists()


def test_freeze_selected_replay_binds_acknowledged_targets_to_original_indices(tmp_path, monkeypatch):
    import hashlib
    from benchmarks.robodojo_trax import full_skill_report
    from benchmarks.robodojo_trax.freeze_recovered_replay import freeze_selected_replay

    controller, native = tmp_path / "replay", tmp_path / "simulator"
    controller.mkdir()
    (native / "case").mkdir(parents=True)
    parent = tmp_path / "parent.npz"
    actions = np.arange(42, dtype=np.float32).reshape(3, 14) / 42
    np.savez(parent, actions=actions, task="pick", layout=7, source_episode="source")
    def write(path, **data):
        path.write_text(json.dumps(data))
    digest = hashlib.sha256(parent.read_bytes()).hexdigest()
    write(controller/"run.json", prefix_sha256=digest, preset="esi-v2", model_calls=0, task="pick",
          layout=7, source_episode="source", source_frames=3)
    write(native/"reset.json", episode_id="case", metadata=dict(no_rollback=True, control_dt=.04),
          step_id=0, instruction="pick")
    monkeypatch.setattr(full_skill_report, "report", lambda *_: dict(episode_id="case",
                        native_status="native_completed", active_skill_ticks=2))
    write(controller/"intent-0000.json", source_frames=[0, 2])
    write(controller/"receipt-0000.json", request_id="chunk", ack_count=2)
    for i, frame in enumerate([0, 2]):
        write(native/"case"/f"action_{i:06}.json", valid=True, step_id=i+1, source="student",
              student_prediction_id="chunk", executed_action=actions[frame].tolist())
    out = tmp_path/"frozen.npz"
    freeze_selected_replay(tmp_path, parent, out)
    with np.load(out) as data:
        np.testing.assert_array_equal(data["actions"], actions[[0, 2]])
        np.testing.assert_array_equal(data["selected_source_frames"], [0, 2])
    from benchmarks.robodojo_trax.freeze_recovered_replay import validated_selected_replay
    partial = validated_selected_replay(tmp_path, parent, through_tick=1)
    np.testing.assert_array_equal(partial["actions"], actions[[0]])
    assert partial["trace_sha256"] != validated_selected_replay(tmp_path, parent)["trace_sha256"]
    for boundary in (-1, 3):
        with pytest.raises(ValueError, match="prefix boundary"):
            validated_selected_replay(tmp_path, parent, through_tick=boundary)
    write(controller/"intent-0000.json", source_frames=[0, 1])
    with pytest.raises(ValueError, match="Native command"):
        freeze_selected_replay(tmp_path, parent, tmp_path/"stale.npz")

    write(native/"case"/"action_000001.json", valid=True, step_id=2, source="student",
          student_prediction_id="chunk", executed_action=actions[1].tolist())
    monkeypatch.setattr(full_skill_report, "report", lambda *_: dict(episode_id="case",
                        native_status="native_completed", active_skill_ticks=2, native_ticks=2,
                        native_horizon=2, disposition="terminal"))
    with pytest.raises(ValueError, match="final source frame"):
        validated_selected_replay(tmp_path, parent, through_tick=2)
    truncated = validated_selected_replay(tmp_path, parent, through_tick=2, allow_horizon_prefix=True)
    np.testing.assert_array_equal(truncated["actions"], actions[:2])
