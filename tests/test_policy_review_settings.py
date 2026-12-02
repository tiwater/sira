import json
from types import SimpleNamespace

import pytest

from trax.review_settings import review_round_limit
from ui.python.trax_console.server import ui_get, ui_post


def test_review_setting_shared_across_workspaces_and_process_reads(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    apps = [SimpleNamespace(workspace_dir=tmp_path / name) for name in ("first", "second")]
    route = "/trax/api/settings/review"
    assert json.loads(ui_get(apps[0], route, {}).body)["max_review_rounds"] == 5
    assert ui_post(apps[0], route, b'{"max_review_rounds":7}').status == 200
    assert json.loads(ui_get(apps[1], route, {}).body)["max_review_rounds"] == 7
    assert review_round_limit(2) == 2
    assert review_round_limit() == 7
    for invalid in (True, "5", -1, 0, 1.5, 2**60):
        body = json.dumps({"max_review_rounds": invalid}).encode()
        assert ui_post(apps[0], route, body).status == 400
    assert review_round_limit() == 7


def test_new_run_snapshots_saved_cap(tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    from benchmarks import reviewer_transfer as pilot
    from trax.review_settings import save_review_round_limit

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    save_review_round_limit(7)
    def stop_at_generation(*args):
        save_review_round_limit(9)
        raise AssertionError("stop before model call")
    monkeypatch.setattr(pilot, "BudgetedCalls", stop_at_generation)
    for name, override, expected in [("global", None, 7), ("override", 3, 3)]:
        out = tmp_path / name
        with pytest.raises(AssertionError, match="stop before model call"):
            pilot.run(out, max_rounds=override)
        assert json.loads((out / "protocol.json").read_text())["max_review_rounds"] == expected
