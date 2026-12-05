"""Run-scoped identity and reconciliation for Python SDKs backed by a durable Journal."""
from collections.abc import Callable, Mapping

from .journal import Journal


class RecoveryRequired(Exception):
    """Execution needs authoritative evidence before another effect is permitted."""


class PolicyRecovery:
    def __init__(self, journal: Journal, run_id: str):
        self.journal = journal
        self.run_id = run_id

    def bind(self, name, value):
        if self.journal.remember(self.run_id, name, value) != value:
            raise RecoveryRequired(f"Original {name} binding differs")

    def receipt(self, step: str, query: Callable, *, refresh=False):
        """Resolve an existing effect using its original identity. Never dispatch it here."""
        entry = self.journal.command(f"{self.run_id}:{step}")
        if entry is None:
            return None
        request, saved = entry
        command_id = request.get("command_id")
        if not command_id:
            raise RecoveryRequired(f"{step}: original command identity unavailable")
        if saved and saved.get("phase") == "recorded" and not refresh:
            reply = saved.get("response")
        else:
            try:
                reply = query(command_id)
            except Exception as exc:
                raise RecoveryRequired(f"{step}: original command could not be queried") from exc
        reply = self._validate(step, request, reply)
        if (not saved or refresh) and reply.get("receipt") in ("done", "completed", "rejected"):
            self.journal.record(f"{self.run_id}:{step}", {"phase": "recorded", "command_id": command_id, "response": reply})
        return reply

    @staticmethod
    def _validate(step, request, reply):
        if not isinstance(reply, Mapping) or reply.get("command_id") != request["command_id"]:
            raise RecoveryRequired(f"{step}: host receipt has a different command identity")
        if reply.get("receipt") in ("done", "completed") and any(
            k not in reply or reply[k] != v for k, v in request["evidence"].items()
        ):
            raise RecoveryRequired(f"{step}: host receipt does not confirm original arguments")
        return dict(reply)

    def perform(self, step, command_id, arguments, evidence, dispatch, query, *, asynchronous=False):
        """Claim one named effect. An asynchronous first reply can be resolved by the policy."""
        if not isinstance(command_id, str) or not command_id:
            raise RecoveryRequired(f"{step}: missing host command identity")
        key = f"{self.run_id}:{step}"
        request = {"command_id": command_id, "arguments": arguments, "evidence": evidence}
        try:
            # A host command ID cannot belong to two steps or two logical orders.
            self.journal.bind("host-command:" + command_id, {"run_id": self.run_id, "step": step})
            fresh, _ = self.journal.claim(key, request)
        except ValueError as exc:
            raise RecoveryRequired(f"{step}: command identity or arguments changed") from exc
        if fresh:
            try:
                reply = dispatch()
            except Exception as exc:
                raise RecoveryRequired(f"{step}: host dispatch outcome is unresolved") from exc
            reply = self._validate(step, request, reply)
        else:
            reply = self.receipt(step, query)
        confirmed = ("done", "completed", "running", "rejected") if asynchronous else ("done", "rejected")
        if reply.get("receipt") not in confirmed:
            if fresh and asynchronous:
                return reply
            raise RecoveryRequired(f"{step}: host cannot confirm the original command")
        if fresh:
            self.journal.record(key, {"phase": "recorded", "command_id": command_id, "response": reply})
        return reply
