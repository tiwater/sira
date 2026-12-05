"""Local workcell admission and the order whose host outcome is outstanding."""
from __future__ import annotations

from contextlib import closing, contextmanager
from contextvars import ContextVar
from functools import wraps
import inspect
import json
import os
from pathlib import Path
import sqlite3

from .contracts import canonical


class WorkcellConflict(RuntimeError):
    pass


# Reuse a reservation only on a nested call in its owning process.
_owner = ContextVar("trax_workcell_owner", default=None)


class WorkcellReservation:
    def __init__(self, workspace):
        self.path = Path(workspace).resolve() / "runtime"
        self.path.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path / "workcell_lock.sqlite", timeout=0, check_same_thread=False)
        try:
            self.db.execute("BEGIN IMMEDIATE")
        except sqlite3.Error as exc:
            self.db.close()
            if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                raise WorkcellConflict("Another controller is using this workcell") from exc
            raise

    @contextmanager
    def use(self):
        token = _owner.set((os.getpid(), self.path))
        try:
            yield
        finally:
            _owner.reset(token)

    def close(self):
        self.db.close()


@contextmanager
def workcell_lease(workspace):
    if _owner.get() == (os.getpid(), Path(workspace).resolve() / "runtime"):
        yield
        return
    with closing(WorkcellReservation(workspace)) as reservation, reservation.use():
        yield


def unknown_result(result):
    unknown = {"unknown", "unknown_outcome", "reconciliation_required", "disconnected", "running", "timeout", "crashed_mid_brew"}
    return (
        result.get("status") in unknown or result.get("host_runtime_status") in unknown
        or (int(result.get("unknown_events_observed", 0)) > 0 and result.get("reconciled_after_unknown") is not True)
    )


def host_binding(driver, config, capabilities):
    return {
        "config": config.config_sha256, "driver": driver.driver_name, "evidence_source": driver.evidence_source,
        "authority": capabilities.execution_authority, "sdk": capabilities.sdk_contract_sha256,
        "device": capabilities.device_bundle_id, "bundle": capabilities.device_bundle_sha256,
    }


def _legacy_pending(workspace):
    for path in sorted((Path(workspace) / "shifts").glob("*_journal.sqlite")):
        sid = path.name.removesuffix("_journal.sqlite")
        prefix = f"shift-order:{sid}-"
        with closing(sqlite3.connect(path)) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='commands'").fetchone():
                continue
            for claim, raw, receipt in db.execute("SELECT id, request, receipt FROM commands WHERE id GLOB 'shift-order:*'"):
                if not claim.startswith(prefix):
                    continue
                result = json.loads(receipt)["result"] if receipt else {}
                if receipt and not unknown_result(result):
                    continue
                command = result.get("command_id") or claim.removeprefix("shift-order:") + "-att1"
                yield {"shift_id": sid, "order_id": claim[len(prefix):], "claim_id": claim, "request": json.loads(raw),
                       "command_id": command, "attempt": 2 if command.endswith("-att2") else 1, "host": None}


def initialize_order_queue(workspace):
    # Called under admission, before any new order. Import all older unresolved
    # claims together, so opening a different shift cannot erase their evidence.
    path = Path(workspace) / "runtime" / "pending_order.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='pending'").fetchone():
            return
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE pending(id INTEGER PRIMARY KEY, payload TEXT NOT NULL)")
        db.executemany("INSERT INTO pending(payload) VALUES (?)", ((canonical(p),) for p in _legacy_pending(workspace)))


def pending_order(workspace):
    path = Path(workspace) / "runtime" / "pending_order.sqlite"
    if not path.exists():
        return next(_legacy_pending(workspace), None)
    with closing(sqlite3.connect(path)) as db:
        # The database may have just been created by the first writer.
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='pending'").fetchone():
            return None
        row = db.execute("SELECT payload FROM pending ORDER BY id LIMIT 1").fetchone()
        return json.loads(row[0]) if row else None


def set_pending_order(workspace, order):
    """Called only inside the exclusive lease. Commit independently of its lifetime."""
    path = Path(workspace) / "runtime" / "pending_order.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        if order is None:
            db.execute("DELETE FROM pending WHERE id=(SELECT MIN(id) FROM pending)")
        else:
            db.execute("INSERT OR REPLACE INTO pending VALUES (1, ?)", (canonical(order),))


def require_clear_workcell(workspace, *, allow_hitl=False):
    initialize_order_queue(workspace)
    pending = pending_order(workspace)
    if pending:
        raise WorkcellConflict(
            f"Order {pending['order_id']} has no final receipt. Reconcile command {pending['command_id']} before proceeding."
        )
    runtime = Path(workspace) / "runtime"
    if not allow_hitl and any((runtime / f).exists() for f in ("pending_clarification.json", "hitl_gate_state.json")):
        raise WorkcellConflict("Resolve the outstanding operator intervention in Execution first")


def workcell_operation(fn):
    """Operations accepting (driver, config, workspace, ...) share Engine admission."""
    signature = inspect.signature(fn)
    workspace_arg = "workspace_dir" if "workspace_dir" in signature.parameters else "ws"

    @wraps(fn)
    def guarded(*args, **kwargs):
        workspace = signature.bind(*args, **kwargs).arguments[workspace_arg]
        with workcell_lease(workspace):
            require_clear_workcell(workspace)
            return fn(*args, **kwargs)
    return guarded
