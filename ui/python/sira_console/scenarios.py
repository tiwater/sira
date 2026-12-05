"""Workspace scenario definitions. The engine retains the running task and its verifier."""
from contextlib import closing
import sqlite3
from uuid import UUID

from sira.agent_engine import DEFAULT_TASK_PROFILES


class ScenarioConflict(ValueError):
    pass


class ScenarioLibrary:
    def __init__(self, workspace):
        self.path = workspace / "scenarios.sqlite3"
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='scenarios'").fetchone():
                return
            db.execute("""CREATE TABLE scenarios (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, task_id TEXT NOT NULL,
                instruction TEXT NOT NULL, rounds INTEGER NOT NULL, revision INTEGER NOT NULL)""")
            db.executemany("INSERT INTO scenarios VALUES (?,?,?,?,2,1)", [
                (key, profile["label"], key, profile["instruction"]) for key, profile in DEFAULT_TASK_PROFILES.items()
            ])

    def records(self):
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute("SELECT * FROM scenarios ORDER BY rowid")]

    def change(self, operation, body):
        key, revision = body.get("id"), body.get("revision")
        if not isinstance(key, str) or type(revision) is not int:
            raise ValueError("A scenario ID and revision are required.")
        with closing(sqlite3.connect(self.path)) as db, db:
            if operation == "delete":
                cursor = db.execute("DELETE FROM scenarios WHERE id=? AND revision=?", (key, revision))
            else:
                name, instruction = body.get("name"), body.get("instruction")
                task, rounds = body.get("task_id"), body.get("rounds")
                if not isinstance(name, str) or not 1 <= len(name.strip()) <= 160:
                    raise ValueError("Enter a scenario name of up to 160 characters.")
                if not isinstance(instruction, str) or not instruction.strip():
                    raise ValueError("A task instruction is required.")
                if task not in DEFAULT_TASK_PROFILES or type(rounds) is not int or rounds not in (1, 2, 3):
                    raise ValueError("Choose a supported task and exploration round count.")
                values = (name.strip(), task, instruction.strip(), rounds)
                if operation == "create":
                    if revision != 0 or str(UUID(key)) != key:
                        raise ValueError("Invalid new scenario identity.")
                    cursor = db.execute("INSERT OR IGNORE INTO scenarios VALUES (?,?,?,?,?,1)", (key, *values))
                elif operation == "update":
                    cursor = db.execute("""UPDATE scenarios SET name=?, task_id=?, instruction=?, rounds=?,
                        revision=revision+1 WHERE id=? AND revision=?""", (*values, key, revision))
                else:
                    raise ValueError("Unknown scenario operation.")
            if cursor.rowcount != 1:
                raise ScenarioConflict("The scenario changed. Reopen its current definition before saving.")
