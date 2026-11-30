"""Training model choices. The local CLIs own their authentication and model catalogs."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelProfile:
    provider: str
    model: str
    reasoning_effort: str

    @property
    def id(self):
        return "/".join((self.provider, self.model, self.reasoning_effort))

    def option(self, label):
        return {"id": self.id, "label": label, **asdict(self)}


DEFAULT = ModelProfile("codex_cli", "gpt-6-astra", "medium")


def cli_binary(provider):
    names = {"codex_cli": ("TRAX_CODEX_BIN", "codex"), "agy_cli": ("TRAX_AGY_BIN", "agy"),
             "dsh_cli": ("TRAX_DSH_BIN", "dsh-tui")}
    variable, default = names[provider]
    return os.environ.get(variable, default)


def agent_environment():
    env = os.environ.copy()
    # Console services can supply CLI networking without changing host transport routing.
    for name in ("PATH", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
        override = env.get("TRAX_AGENT_" + name)
        if override:
            env[name] = override
            if name != "PATH":
                env[name.lower()] = override
    return env


def _query(binary, *args):
    result = subprocess.run([binary, *args], stdin=subprocess.DEVNULL, capture_output=True,
                            text=True, timeout=15, check=True, env=agent_environment())
    # Codex emits login status on stderr. Never expose raw CLI output via HTTP.
    return (result.stdout or result.stderr).strip()


def dsh_profile_args():
    profile = os.environ.get("TRAX_DSH_PROFILE")
    return ["--profile", profile] if profile else []


def _codex_label(entry):
    slug = entry["slug"]
    label = (entry.get("display_name") or "").strip()
    if not label or label == slug:
        words = slug.split("-")
        label = " ".join(word.upper() if word.lower() == "gpt" else word.capitalize() for word in words)
    # The catalog uses both GPT-6.1 Terra and GPT-6.2-Astra.
    return re.sub(r"^GPT[- ]([\d.]+)[- ]", r"GPT-\1 ", label)


def _options(provider, binary):
    if provider == "codex_cli":
        if "logged in using chatgpt" not in _query(binary, "login", "status").lower():
            return []
        home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
        models = json.loads((home / "models_cache.json").read_text())["models"]
        return [ModelProfile(provider, m["slug"], level["effort"]).option(_codex_label(m))
                for m in models if m.get("visibility", "list") != "hide"
                for level in (m.get("supported_reasoning_levels") or [{"effort": "default"}])
                if level["effort"] in {"none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra", "default"}]
    if provider == "agy_cli":
        options = []
        for line in _query(binary, "models").splitlines():
            model, sep, label = line.partition("\t")
            if sep and model and label.strip():
                suffix = model.rsplit("-", 1)[-1]
                effort = suffix if suffix in {"low", "medium", "high", "xhigh", "max"} else "default"
                options.append(ModelProfile(provider, model, effort).option(label.strip()))
        return options
    auth = json.loads(_query(binary, "cli", "auth", "status", "--json", *dsh_profile_args()))
    if not auth.get("ok") or not auth["data"].get("configured"):
        return []
    catalog = json.loads(_query(binary, "cli", "models", "list", "--provider", "deepseek-official", "--json", *dsh_profile_args()))
    return [ModelProfile(provider, m["id"], "default").option(m.get("name") or m["id"])
            for group in catalog["data"] if group["provider"] == "deepseek-official" for m in group["models"]]


def discover_profiles():
    providers = []
    for provider, label in (("codex_cli", "Codex CLI"), ("agy_cli", "Gemini via Antigravity"), ("dsh_cli", "DeepSeek DSH")):
        binary = shutil.which(cli_binary(provider), path=agent_environment().get("PATH"))
        options = []
        if binary:
            try:
                options = _options(provider, binary)
            except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
                pass
        providers.append({"provider": provider, "label": label, "options": options,
                          "status": "Available" if options else "Login or model catalog unavailable" if binary else "Not installed"})
    return providers


def load_profile(workspace):
    path = workspace / "training-model.json"
    if not path.exists():
        return DEFAULT
    return ModelProfile(**json.loads(path.read_text()))


def model_groups(provider):
    groups = {}
    for option in provider["options"]:
        model, effort = option["model"], option["reasoning_effort"]
        family = model.removesuffix("-" + effort) if provider["provider"] == "agy_cli" else model
        key = provider["provider"] + "/" + family
        name = option["label"]
        if provider["provider"] == "agy_cli" and effort != "default":
            name = re.sub(r" \([^()]+\)$", "", name)
        recommended = bool(re.fullmatch(r"gpt-[\d.]+-astra|gemini-[\d.]+-(carbon|neon|argon)|deepseek-v[\d.]+-pro", family))
        group = groups.setdefault(key, {"key": key, "label": name, "recommended": recommended, "profiles": []})
        group["profiles"].append(option)
    return list(groups.values())


class ModelAvailability:
    def __init__(self, workspace):
        self.path = workspace / "model-availability.sqlite3"
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS availability (model TEXT PRIMARY KEY, enabled INTEGER NOT NULL)")

    def overrides(self):
        with closing(sqlite3.connect(self.path)) as db:
            return {key: bool(enabled) for key, enabled in db.execute("SELECT model, enabled FROM availability")}

    def set(self, key, enabled):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT OR REPLACE INTO availability VALUES (?,?)", (key, int(enabled)))
