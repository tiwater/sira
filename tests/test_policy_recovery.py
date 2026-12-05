from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from sira.journal import Journal
from sira.recovery import PolicyRecovery, RecoveryRequired


def test_uncertain_delivery_queries_original_and_checks_evidence(tmp_path):
    db = tmp_path / "journal.sqlite"
    args = {"cup_id": "A", "target_slot": "1"}
    dispatched = []
    queries = []

    def lost_ack():
        dispatched.append("command-A")
        raise TimeoutError

    def perform(run, host_reply):
        def query(cid):
            queries.append(cid)
            return host_reply
        return run.perform("deliver", "command-A", args, args, lost_ack, query)

    with Journal(db) as j, pytest.raises(RecoveryRequired):
        perform(PolicyRecovery(j, "order"), {})
    with Journal(db) as j:
        run = PolicyRecovery(j, "order")
        for bad in ({"command_id": "foreign", "receipt": "done", **args},
                    {"command_id": "command-A", "receipt": "done", "cup_id": "B", "target_slot": "1"},
                    {"command_id": "command-A", "receipt": "unknown"}):
            with pytest.raises(RecoveryRequired):
                perform(run, bad)
        good = {"command_id": "command-A", "receipt": "done", **args}
        assert perform(run, good) == good
        assert perform(run, None) == good
        with pytest.raises(RecoveryRequired):
            perform(PolicyRecovery(j, "another-order"), good)
    assert dispatched == ["command-A"]
    assert queries == ["command-A"] * 4


def test_competing_attempt_queries_inflight_command_without_dispatch(tmp_path):
    db = tmp_path / "journal.sqlite"
    inflight, release = Event(), Event()

    def first():
        def dispatch():
            inflight.set()
            assert release.wait(5)
            return {"command_id": "cmd", "receipt": "done"}
        with Journal(db) as j:
            return PolicyRecovery(j, "order").perform("close", "cmd", {}, {}, dispatch, None)

    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(first)
        try:
            assert inflight.wait(5)
            with Journal(db) as j, pytest.raises(RecoveryRequired):
                PolicyRecovery(j, "order").perform("close", "cmd", {}, {}, lambda: pytest.fail("duplicate"),
                                                   lambda cid: {"command_id": cid, "receipt": "unknown"})
        finally:
            release.set()
        assert result.result()["receipt"] == "done"


@pytest.mark.parametrize("status", ["done", "completed"])
def test_restart_after_partial_transport_checks_original_object_on_every_terminal_reply(tmp_path, status):
    database = tmp_path / "resume.sqlite"
    args = {"source_id": "parcel-a", "destination_id": "shelf-b"}
    dispatches, queries = [], []

    def release():
        dispatches.append("release")
        raise TimeoutError("command delivered before client restart")

    def run(response):
        def query(command_id):
            queries.append(command_id)
            return {"receipt": status, "command_id": command_id, **response}
        with Journal(database) as journal:
            recovery = PolicyRecovery(journal, "transport")
            return recovery.perform("release", "release-1", args, args, release, query, asynchronous=True)

    with pytest.raises(RecoveryRequired):
        run({})
    for wrong in (dict(args, source_id="parcel-b"), dict(args, destination_id="shelf-c"), {}):
        with pytest.raises(RecoveryRequired):
            run(wrong)
    assert run(args)["receipt"] == status
    assert run({})["receipt"] == status  # recovered receipt survives another restart
    assert dispatches == ["release"] and queries == ["release-1"] * 4
