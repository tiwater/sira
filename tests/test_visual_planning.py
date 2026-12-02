import hashlib
import io
import json
from zipfile import ZipFile

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("PIL")
from PIL import Image, PngImagePlugin

from benchmarks.robodojo_trax import online_deploy
from trax.visual_planning import CAMERAS, CHANNELS, review_packet, validate_decision


def vectors(n):
    return {k: [n] * width for k, width in CHANNELS.items()}


@pytest.mark.parametrize("with_contract", [False, True])
def test_only_approved_fields_and_pixels_reach_worker(tmp_path, with_contract):
    vals = vectors(0.1)
    payload = {"instruction": "Move to the indicated destination.", "reported_joints": {**vals, "secret": "private"},
               "proposals": {"fresh": vals, "aggregate": vals, "extra": "private"}, "score": "private"}
    meta = PngImagePlugin.PngInfo()
    meta.add_text("private", "not a pixel")
    png = io.BytesIO()
    Image.new("RGB", (8, 6)).save(png, format="PNG", pnginfo=meta)
    packet = tmp_path / "request.zip"
    with ZipFile(packet, "w") as z:
        z.writestr("input.json", json.dumps(payload))
        z.writestr("observer.json", "private")
        for cam in CAMERAS:
            z.writestr(cam + ".png", png.getvalue())

    def worker(provider, prompt, timeout, **kwargs):
        assert provider == "codex_cli" and kwargs["reasoning_effort"] == "medium"
        assert "private" not in prompt and "secret" not in prompt and payload["instruction"] in prompt
        assert ("0 closed and 1 open" in prompt) == with_contract
        assert [p.stem for p in kwargs["images"]] == list(CAMERAS)
        for p in kwargs["images"]:
            with Image.open(p) as image:
                assert image.size == (8, 6) and "private" not in image.info
        return dict(raw_output=json.dumps(dict(mode="fresh", review_after=10, observation="unknown", next_check="read")),
                    model="fixture", generator="fixture", reasoning_effort="medium")

    assert review_packet(packet, include_action_contract=with_contract, worker=worker)["decision"]["mode"] == "fresh"


@pytest.mark.parametrize("mode,interval", [("move_arm", 10), ("fresh", True), ("aggregate", 0)])
def test_unavailable_commands_are_rejected(mode, interval):
    with pytest.raises(ValueError):
        validate_decision(dict(mode=mode, review_after=interval, observation="x", next_check="y"))


def test_online_client_executes_only_selected_governed_proposal(tmp_path, monkeypatch):
    monkeypatch.setenv("TRAX_REVIEW_MAILBOX", str(tmp_path))
    reviews = []

    def choose(mailbox, obs, current, proposals, step, previous):
        assert previous == ("fixture" if step else None)
        reviews.append(step)
        mode = "fresh" if step == 0 else "aggregate"
        return "fixture", dict(mode=mode, review_after=10, observation="unknown", next_check="inspect",
                               observed_change="unknown", prerequisite="visible approach")

    class Host:
        def __init__(self):
            self.issued = []

        def get_obs(self):
            return {"state": vectors(0)}

        def take_action(self, action):
            self.issued.append(action)

        def is_episode_end(self):
            return len(self.issued) == 13

    class Client:
        def call(self, func_name, **kwargs):
            if func_name == "get_action":
                return {"fresh": vectors(0.3), "aggregate": vectors(0.05)}

    # The native installation supplies the frozen limiter next to deploy.py.
    monkeypatch.setattr(online_deploy, "request_review", choose)
    host = Host()
    online_deploy.eval_one_episode(host, Client())
    assert reviews == [0, 10]
    assert np.allclose(host.issued[0]["left_arm_joint_state"], 0.12)
    assert np.allclose(host.issued[-1]["left_arm_joint_state"], 0.05)
    log = json.loads((tmp_path / "finished.json").read_text())
    assert log["mode_steps"] == {"fresh": 10, "aggregate": 3}
    first, second = log["reviews"]
    assert first["previous_next_check"] is None
    assert second["previous_next_check"] == first["next_check"]
    assert second["previous_packet_sha256"] == first["packet_sha256"]


def test_compare_views_preserves_order_and_requires_exact_previous_packet(tmp_path):
    def packet(name, shade, previous):
        path = tmp_path / name
        png = io.BytesIO()
        Image.new("RGB", (2, 2), (shade, 0, 0)).save(png, format="PNG")
        data = dict(instruction="Move", reported_joints=vectors(0),
                    proposals={mode: vectors(0) for mode in ("fresh", "aggregate")},
                    previous_packet_sha256=previous)
        with ZipFile(path, "w") as archive:
            archive.writestr("input.json", json.dumps(data))
            for cam in CAMERAS:
                archive.writestr(cam + ".png", png.getvalue())
        return path

    def worker(provider, prompt, timeout, *, images, **kwargs):
        shades = []
        for path in images:
            with Image.open(path) as im:
                shades.append(im.getpixel((0, 0))[0])
        assert shades == ([1] * 3 if len(images) == 3 else [1] * 3 + [2] * 3)
        assert ("first review" in prompt) == (len(images) == 3)
        result = dict(mode="fresh", review_after=10, observation="unknown", next_check="inspect",
                      prerequisite="visible approach", observed_change="unknown")
        return dict(raw_output=json.dumps(result), generator="fixture", model="fixture", reasoning_effort="medium")

    first = packet("first.zip", 1, None)
    assert review_packet(first, compare_views=True, worker=worker)["previous_packet_sha256"] is None
    digest = hashlib.sha256(first.read_bytes()).hexdigest()
    second = packet("second.zip", 2, digest)
    with pytest.raises(FileNotFoundError):
        review_packet(second, compare_views=True, worker=worker)
    archived = first.rename(tmp_path / (digest + ".zip"))
    result = review_packet(second, compare_views=True, worker=worker)
    assert result["previous_packet_sha256"] == digest
    assert result["decision"]["observed_change"] == "unknown"
    archived.write_bytes(b"wrong observation")
    with pytest.raises(ValueError, match="digest mismatch"):
        review_packet(second, compare_views=True, worker=worker)
