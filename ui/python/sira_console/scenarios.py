"""Workspace scenario definitions supporting both online multi-turn episodes and skill distillation."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
from typing import Any, Mapping
from uuid import UUID

from sira.agent_engine import DEFAULT_TASK_PROFILES

VALID_SCENARIO_MODES = ("skill_distill", "online_episode")


class ScenarioConflict(ValueError):
    pass


class ScenarioLibrary:
    def __init__(self, workspace: Path) -> None:
        self.path = Path(workspace) / "scenarios.sqlite3"
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            exists = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='scenarios'"
            ).fetchone()
            if exists:
                cols = {row[1] for row in db.execute("PRAGMA table_info(scenarios)").fetchall()}
                if "mode" not in cols:
                    db.execute("ALTER TABLE scenarios ADD COLUMN mode TEXT NOT NULL DEFAULT 'skill_distill'")
                if "max_turns" not in cols:
                    db.execute("ALTER TABLE scenarios ADD COLUMN max_turns INTEGER NOT NULL DEFAULT 16")
                return
            db.execute(
                """CREATE TABLE scenarios (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    instruction TEXT NOT NULL,
                    rounds INTEGER NOT NULL,
                    revision INTEGER NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'skill_distill',
                    max_turns INTEGER NOT NULL DEFAULT 16
                )"""
            )
            db.executemany(
                "INSERT INTO scenarios VALUES (?,?,?,?,2,1,'skill_distill',16)",
                [
                    (key, profile["label"], key, profile["instruction"])
                    for key, profile in DEFAULT_TASK_PROFILES.items()
                ],
            )

    def records(self) -> list[dict[str, Any]]:
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute("SELECT * FROM scenarios ORDER BY rowid")]

    def change(self, operation: str, body: Mapping[str, Any]) -> None:
        key, revision = body.get("id"), body.get("revision")
        if not isinstance(key, str) or type(revision) is not int:
            raise ValueError("A scenario ID and revision are required.")
        with closing(sqlite3.connect(self.path)) as db, db:
            if operation == "delete":
                cursor = db.execute("DELETE FROM scenarios WHERE id=? AND revision=?", (key, revision))
            else:
                name, instruction = body.get("name"), body.get("instruction")
                raw_task = body.get("task_id")
                rounds = body.get("rounds", 2)
                mode = str(body.get("mode") or "skill_distill").strip()
                max_turns = body.get("max_turns", 16)
                if not isinstance(name, str) or not 1 <= len(name.strip()) <= 160:
                    raise ValueError("Enter a scenario name of up to 160 characters.")
                if not isinstance(instruction, str) or not instruction.strip():
                    raise ValueError("A task instruction is required.")
                if mode not in VALID_SCENARIO_MODES:
                    raise ValueError("Choose a valid scenario execution mode.")
                task = str(raw_task or "").strip() if isinstance(raw_task, str) else ""
                if mode == "skill_distill" and task not in DEFAULT_TASK_PROFILES:
                    raise ValueError("Choose a supported verification task for skill distillation, or switch mode to Online Episode.")
                if not task:
                    task = "online_task"
                if type(rounds) is not int or not 1 <= rounds <= 12:
                    raise ValueError("Choose a valid exploration round count (1-12).")
                if type(max_turns) is not int or not 1 <= max_turns <= 64:
                    raise ValueError("Choose a valid online turn budget (1-64).")
                values = (name.strip(), task, instruction.strip(), rounds, mode, max_turns)
                if operation == "create":
                    if revision != 0 or str(UUID(key)) != key:
                        raise ValueError("Invalid new scenario identity.")
                    cursor = db.execute(
                        "INSERT OR IGNORE INTO scenarios VALUES (?,?,?,?,?,1,?,?)",
                        (key, values[0], values[1], values[2], values[3], values[4], values[5]),
                    )
                elif operation == "update":
                    cursor = db.execute(
                        """UPDATE scenarios
                           SET name=?, task_id=?, instruction=?, rounds=?, mode=?, max_turns=?, revision=revision+1
                           WHERE id=? AND revision=?""",
                        (*values, key, revision),
                    )
                else:
                    raise ValueError("Unknown scenario operation.")
            if cursor.rowcount != 1:
                raise ScenarioConflict("The scenario changed. Reopen its current definition before saving.")
