"""Host-user defaults for author–reviewer policy development across TRAX workspaces."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


DEFAULT_REVIEW_ROUNDS = 5


def _path():
    config_home = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(config_home) / "trax" / "policy-review.json"


def _positive_integer(value):
    if type(value) is not int or not 1 <= value <= 2**53 - 1:
        raise ValueError("Enter a positive whole number of review rounds within the supported integer range.")
    return value


def review_round_limit(override=None):
    if override is not None:
        return _positive_integer(override)
    try:
        data = json.loads(_path().read_text())
    except FileNotFoundError:
        return DEFAULT_REVIEW_ROUNDS
    return _positive_integer(data["max_review_rounds"])


def save_review_round_limit(value):
    value = _positive_integer(value)
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            json.dump({"max_review_rounds": value}, handle)
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    return value
