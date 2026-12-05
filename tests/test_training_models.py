import json

import pytest

from sira import agent_engine, model_profiles
from sira.agent_engine import SiraAgentEngine


def test_discovery_includes_nonrecommended_models_and_requires_cli_auth(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    monkeypatch.setattr(model_profiles.shutil, "which", lambda name, path=None: name)
    models = [{"slug": name, "supported_reasoning_levels": [{"effort": "high"}]}
              for name in ("gpt-6.2-astra", "unrequested-model")]
    models[0]["display_name"] = "GPT-6.2-Astra"
    (tmp_path / "models_cache.json").write_text(json.dumps({"models": models}))
    replies = {"codex": "Logged in using ChatGPT", "agy": "gemini-4-carbon-high\tCarbon\ngemini-4-hydrogen-high\tHydrogen",
               "dsh-tui": '{"ok":true,"data":{"configured":false}}'}
    monkeypatch.setattr(model_profiles, "_query", lambda binary, *args: replies[binary])
    codex, agy, dsh = model_profiles.discover_profiles()
    assert [entry["model"] for entry in codex["options"]] == ["gpt-6.2-astra", "unrequested-model"]
    assert [entry["model"] for entry in agy["options"]] == ["gemini-4-carbon-high", "gemini-4-hydrogen-high"]
    assert [group["label"] for group in model_profiles.model_groups(codex)] == ["GPT-6.2 Astra", "Unrequested Model"]
    assert not dsh["options"]
    replies["codex"] = "Not logged in"
    assert not model_profiles.discover_profiles()[0]["options"]


def test_availability_persists_and_run_keeps_its_profile(tmp_path, monkeypatch):
    profile = model_profiles.ModelProfile("agy_cli", "gemini-4-hydrogen-high", "high")
    key = "agy_cli/gemini-4-hydrogen"
    catalog = [{"provider": "agy_cli", "label": "AGY", "status": "Available", "options": [profile.option("Hydrogen (High)")]}]
    monkeypatch.setattr(agent_engine, "discover_profiles", lambda: catalog)
    engine = SiraAgentEngine(tmp_path, lambda: None)
    assert not engine.model_settings()["providers"][0]["models"][0]["enabled"]
    assert engine.start_closed_loop_async({"model_profile": profile.id})["status"] == "unavailable"
    engine.set_model_availability(key, True)
    loaded = SiraAgentEngine(tmp_path, lambda: None)
    monkeypatch.setattr(agent_engine.threading.Thread, "start", lambda self: None)
    assert loaded.start_closed_loop_async({"model_profile": profile.id})["status"] == "started"
    loaded.set_model_availability(key, False)
    assert loaded._model_profile == profile
    assert loaded.start_explore_async({"model_profile": "unknown"})["status"] == "busy"
    loaded._busy = False
    assert loaded.start_explore_async({"model_profile": profile.id})["status"] == "unavailable"
