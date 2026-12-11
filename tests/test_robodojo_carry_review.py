import pytest
pytest.importorskip("PIL")
pytest.importorskip("cv2")
pytest.importorskip("numpy")
pytest.importorskip("scipy")

import gzip
import hashlib
import json
import shutil
from copy import deepcopy
from pathlib import Path

import pytest
from benchmarks.robodojo.carry_review import CarryGate, carry_transitions
from benchmarks.robodojo.eef_development import collect
from benchmarks.robodojo.eef_replay import WaypointSkill

ROOT = Path(__file__).resolve().parents[1] / "tests/fixtures/robodojo-eef-correction"
CARRY = ROOT / "native-sweep-development/hold24"


def packets():
    with gzip.open(CARRY / "carry-ack-prefix.json.gz", "rt") as stream:
        return json.load(stream)


@pytest.mark.skip(reason="RoboDojo testbed is paused by operator decision and its .npz trials were removed from tests/fixtures/robodojo-eef-correction (commit f0218d3); this case cannot run without them.")
def test_native_incident_stops_waypoint_replay_before_receiver_closure(tmp_path):
    records = packets()
    with (CARRY / "paired-carry-review.json").open() as stream:
        saved, = [r for r in json.load(stream)["rows"] if r["first"] == "before"]

    for record in records:
        p = record["packet"]
        tick = p["step_id"]
        directory = tmp_path / str(tick)
        directory.mkdir()
        observation = directory / "observation.json"
        observation.write_text(json.dumps(p))
        p.update(observation_path=str(observation), images=[], rollout_finished=False, next_call={})
        if tick == 0:
            p["images"].append(dict(camera="cam_high", path=str(ROOT / "native-sweep-development/tick-000.png")))
        if tick in (148, 156):
            image = directory / "cam_left_wrist.png"
            shutil.copyfile(CARRY / "handoff" / f"tick-{tick}-left_wrist.png", image)
            p["images"].append(dict(camera="cam_left_wrist", path=str(image)))

    class ArchivedHost:
        index = 0

        def next_call(self):
            return {}

        def start(self):
            return records[0]["packet"]

        def act(self, response):
            expected = records[self.index]["decision"]["response"]
            assert response["request_id"] == expected["request_id"]
            for arm in ("left", "right"):
                for field in ("position", "quaternion_wxyz"):
                    assert response["target"][arm][field] == pytest.approx(expected["target"][arm][field], abs=1e-9)
                assert response["target"][arm]["gripper_closed"] is expected["target"][arm]["gripper_closed"]
            self.index += 1
            return records[self.index]["packet"]

        def finish(self, disposition):
            return dict(reason=disposition, step_id=records[self.index]["packet"]["step_id"])

    def cached_review(jpeg, instruction):
        assert hashlib.sha256(jpeg).hexdigest() == saved["input_sha256"]
        return dict(status="reviewed", choice=saved["answer"], input_sha256=saved["input_sha256"])

    host = ArchivedHost()
    plan = ROOT / "nominal"
    skill = WaypointSkill(plan / "sweep_blocks.json", grasp_reference=plan / "sweep-reference.npz")
    gate = CarryGate(skill, limit=1, review=cached_review)
    trace = tmp_path / "trace"
    result = collect(host, trace, len(records), reviewer=gate)
    assert result["result"] == dict(reason="abstained", step_id=156)
    assert host.index == 37 and gate.remaining == 0
    last = json.loads((trace / "decision-037.json").read_bytes())
    assert last["response"] is None and last["draft"]["handoff_requested"]
    assert last["carry_reviews"][0]["result"]["choice"] == "lost"


def test_trigger_requires_continuous_acknowledged_closure_and_bound_identity():
    records = packets()
    prior, current = records[36], records[37]["packet"]
    def check(packet):
        return carry_transitions(prior["packet"], packet, prior["decision"])
    assert check(current) == ["left"]
    changed = deepcopy(current)
    changed["previous_result"]["executed_gripper_closed"][0]["left"] = False
    assert check(changed) == []
    changed = deepcopy(current)
    changed["previous_result"]["executed_gripper_closed"].pop()
    with pytest.raises(ValueError, match="acknowledgements"):
        check(changed)
    with pytest.raises(ValueError, match="executed command"):
        check(dict(current, episode_id="different"))


def test_carry_deadline_discards_late_observation():
    import io
    import threading
    from benchmarks.robodojo.carry_review import review_pair

    release = threading.Event()
    def late_response(*args, **kwargs):
        release.wait(timeout=2.)
        return io.BytesIO(b'{"answers":{"change":{"choice":"maintained"}}}')

    try:
        result = review_pair(b"fixture", "inspect", credential="fixture", deadline_seconds=.03,
                             opener=late_response)
        assert result["status"] == "deadline_exceeded" and result["choice"] is None
        assert result["elapsed_seconds"] < 1.
    finally:
        release.set()
