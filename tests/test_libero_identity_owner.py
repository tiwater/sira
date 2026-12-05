from types import SimpleNamespace

import numpy as np
from PIL import Image

from benchmarks.libero_joint_grounding import IdentityGroundedHost


def make_host():
    names = ("agentview", "robot0_eye_in_hand")
    obs = {
        "step_id": 0,
        "instruction": "place both objects in the container",
        "camera_intrinsics": {c: {"width": 40, "height": 40} for c in names},
        "camera_poses": {c: {"position_m": [0, i, 0]} for i, c in enumerate(names)},
    }
    for i, c in enumerate(names):
        obs[c] = np.full((40, 40, 3), i * 32, np.uint8)
        obs[c + "_depth_m"] = np.full((40, 40), 1 + i, dtype=float)
    sim = SimpleNamespace(request=lambda op: obs, episode_id="A", step_id=0)
    host = IdentityGroundedHost(sim, None, 256)
    host.wrist_enabled = True
    return host, Image.fromarray(obs["agentview"])


def initial():
    return {
        "sources": [
            {"label": "stationary", "camera": "agentview", "point": [250, 250]},
            {
                "label": "wrist target",
                "camera": "robot0_eye_in_hand",
                "point": [720, 700],
            },
        ],
        "destination_camera": "agentview",
        "destination": [700, 350],
    }


def test_sources_stay_in_their_producing_view_and_the_remaining_target_is_reobserved():
    host, frame = make_host()
    host.identify = lambda _: initial()
    first = host.ground_packet(frame, [])
    assert [s["label"] for s in first["sources"]] == ["wrist target", "stationary"]
    host.obs["camera_poses"]["robot0_eye_in_hand"]["position_m"][0] = 1
    host.obs["step_id"] = 20
    host.perceive = lambda image, prompt: [500, 550]
    next_packet = host.ground_packet(frame, ["wrist target"])
    (remaining,) = next_packet["sources"]
    assert remaining["label"] == "stationary" and remaining["camera"] == "agentview"
    assert next_packet["destination"] == [500, 550]


def test_camera_motion_or_unknown_camera_cannot_be_used_as_fresh_identity_evidence():
    host, frame = make_host()
    packet = initial()
    packet["sources"][1]["camera"] = "unknown"
    assert not host.bind_packet(packet)
    host.identify = lambda _: initial()
    assert host.ground_packet(frame, [])
    host.obs["camera_poses"]["robot0_eye_in_hand"]["position_m"][0] = 1
    host.obs["step_id"] = 1
    assert host.ground_packet(frame, ["stationary"]) is None


def test_training_crop_comes_from_the_changed_region_at_the_observed_pickup():
    from benchmarks.libero_identity_references import changed_crop

    after = np.zeros((32, 32, 3), np.uint8)
    before = after.copy()
    before[6:10, 6:11] = [32, 80, 230]
    before[20:26, 19:25] = [180, 75, 40]
    crop = changed_crop(before, after, [8, 8])
    assert crop.size == (5, 4)
    assert np.all(np.asarray(crop) == [32, 80, 230])
    assert changed_crop(before, after, [14, 14]) is None
    assert changed_crop(before, before, [8, 8]) is None


def release_host(monkeypatch, *, jaw=0.075, fail_dispatch=False):
    from benchmarks.libero_rgbd_pilot import LiberoHost

    host, _ = make_host()
    host.open_width = 0.08
    host.release_episode = host.sim.episode_id
    host.state = lambda: {"width": jaw}
    opens = []

    def grip(self, value):
        opens.append(value)
        if fail_dispatch:
            raise ConnectionError("Native reply lost")
        return self.state()

    monkeypatch.setattr(LiberoHost, "grip", grip)

    def advance(delta, grip, ticks):
        assert delta == [0, 0, 0] and grip == -1
        host.sim.step_id += ticks

    host.step = advance
    return host, opens


def test_release_waits_for_measurements_and_never_releases_twice(monkeypatch):
    host, opens = release_host(monkeypatch)
    assert host.release_and_observe() == {
        "status": "settled",
        "release_sent": True,
        "observation_ticks": 10,
    }
    assert host.release_and_observe()["status"] == "unarmed"
    assert opens == [-1]


def test_lost_response_or_unconfirmed_opening_requires_reconciliation(monkeypatch):
    import pytest

    host, opens = release_host(monkeypatch, fail_dispatch=True)
    with pytest.raises(ConnectionError):
        host.release_and_observe()
    assert host.release_and_observe()["status"] == "unarmed" and opens == [-1]
    host, opens = release_host(monkeypatch, jaw=0.02)
    assert host.release_and_observe()["status"] == "opening_unconfirmed"
    assert host.sim.step_id == 0 and opens == [-1]


def test_intermediate_release_reports_only_measured_opening_and_consumes_authority(
    monkeypatch,
):
    host, opens = release_host(monkeypatch)
    assert host.release_and_observe(final=False) == {
        "status": "opened",
        "release_sent": True,
        "observation_ticks": 0,
    }
    assert host.release_and_observe()["status"] == "unarmed" and opens == [-1]


def test_reset_and_unstable_or_missing_depth_never_produce_a_settled_receipt(
    monkeypatch,
):
    host, opens = release_host(monkeypatch)
    host.sim.episode_id = "new episode"
    assert host.release_and_observe()["status"] == "unarmed" and not opens
    host, _ = release_host(monkeypatch)

    def moving(_, grip, ticks):
        host.obs = {
            **host.obs,
            "agentview_depth_m": host.obs["agentview_depth_m"] + 0.02,
        }
        host.sim.step_id += ticks

    host.step = moving
    result = host.release_and_observe()
    assert (
        result["status"] == "settling_unconfirmed" and result["observation_ticks"] == 40
    )
    host, _ = release_host(monkeypatch)
    host.obs["agentview_depth_m"][0, 0] = np.nan
    assert host.release_and_observe()["status"] == "observation_unavailable"
