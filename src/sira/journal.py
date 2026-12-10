"""Durable command intent and receipts; uncertainty never authorizes redispatch."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from .contracts import canonical, digest


class Journal:
    def __init__(self, path: str | Path):
        self.db = sqlite3.connect(str(path), timeout=10)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("CREATE TABLE IF NOT EXISTS commands (id TEXT PRIMARY KEY, request TEXT NOT NULL, receipt TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, binding TEXT NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS run_facts (run_id TEXT, name TEXT, value TEXT NOT NULL, PRIMARY KEY(run_id, name))")
        self.db.commit()

    def bind(self, run_id: str, binding: dict) -> None:
        value = digest(binding)
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO runs VALUES (?, ?)", (run_id, value))
            old = self.db.execute("SELECT binding FROM runs WHERE id=?", (run_id,)).fetchone()[0]
            if old != value:
                raise ValueError("Run identity cannot be reused with different policy, parameters or deployment")

    def fact(self, run_id: str, name: str):
        row = self.db.execute("SELECT value FROM run_facts WHERE run_id=? AND name=?", (run_id, name)).fetchone()
        return json.loads(row[0]) if row else None

    def remember(self, run_id: str, name: str, value):
        """Atomically retain the first value, including across competing attempts."""
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO run_facts VALUES (?, ?, ?)", (run_id, name, canonical(value)))
            return self.fact(run_id, name)

    def command(self, command_id: str):
        row = self.db.execute("SELECT request, receipt FROM commands WHERE id=?", (command_id,)).fetchone()
        return (json.loads(row[0]), json.loads(row[1]) if row[1] else None) if row else None

    def lookup(self, command_id: str) -> tuple[bool, dict | None]:
        row = self.db.execute("SELECT receipt FROM commands WHERE id=?", (command_id,)).fetchone()
        return (False, None) if row is None else (True, json.loads(row[0]) if row[0] else None)

    def unresolved_for_run(self, run_tag: str) -> tuple[str, str] | None:
        prefix = run_tag + "::"
        row = self.db.execute(
            "SELECT id, request FROM commands WHERE receipt IS NULL AND substr(id, 1, ?) = ? ORDER BY rowid LIMIT 1",
            (len(prefix), prefix),
        ).fetchone()
        return (row[0], json.loads(row[1])["command_id"]) if row else None

    def claim(self, command_id: str, request: dict) -> tuple[bool, dict | None]:
        value = canonical(request)
        with self.db:
            inserted = self.db.execute("INSERT OR IGNORE INTO commands VALUES (?, ?, NULL)", (command_id, value)).rowcount == 1
            old, receipt = self.db.execute("SELECT request, receipt FROM commands WHERE id=?", (command_id,)).fetchone()
            if old != value:
                raise ValueError("Command identity collision: action or arguments changed")
        # Transaction is committed before any physical dispatch.
        return inserted, json.loads(receipt) if receipt else None

    def record(self, command_id: str, receipt: dict) -> None:
        with self.db:
            self.db.execute("UPDATE commands SET receipt=? WHERE id=?", (canonical(receipt), command_id))

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
