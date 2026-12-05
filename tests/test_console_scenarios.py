from uuid import uuid4

import pytest

from sira.ui.scenarios import ScenarioConflict, ScenarioLibrary


def test_scenario_library_persists_and_rejects_stale_edits(tmp_path):
    library = ScenarioLibrary(tmp_path)
    defaults = library.records()
    original = defaults[0]
    custom = dict(original, id=str(uuid4()), revision=0, name="Custom")
    library.change("create", custom)
    second = ScenarioLibrary(tmp_path)
    saved = second.records()[-1]
    assert saved == dict(custom, revision=1)
    second.change("update", dict(saved, name="Renamed", rounds=3))
    for operation in ("update", "delete"):
        with pytest.raises(ScenarioConflict):
            library.change(operation, saved)
    current = library.records()
    assert current[:-1] == defaults
    assert current[-1] == dict(saved, name="Renamed", rounds=3, revision=2)
    for record in current:
        library.change("delete", record)
    assert ScenarioLibrary(tmp_path).records() == []
