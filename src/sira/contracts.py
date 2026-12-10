"""Transport-neutral contracts. Adapters own all observations and physical actions."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping, Protocol


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def record_fields(record, declared_type, **serialized):
    """Export declared receipt fields, preserving explicit wire conversions and field order."""
    return {f.name: serialized[f.name] if f.name in serialized else getattr(record, f.name) for f in fields(declared_type)}


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


@dataclass(frozen=True)
class Receipt:
    command_id: str
    status: str
    evidence: Mapping[str, Any]

    def __post_init__(self):
        if self.status not in {"done", "running", "unknown", "rejected"}:
            raise ValueError("Invalid receipt status")
        if not self.command_id or not isinstance(self.evidence, Mapping):
            raise ValueError("Receipt requires an identity and evidence mapping")
        canonical(dict(self.evidence))

    def to_dict(self) -> dict:
        return asdict(self)


class Adapter(Protocol):
    """Query must not reissue commands. Verify must inspect current external state.

    execute must enforce robot/device interlocks independently of generated code.
    SIRA neither estimates geometry nor treats a dispatch acknowledgement as proof.
    """
    capabilities: frozenset[str]

    def observe(self) -> dict: ...
    def execute(self, action: str, arguments: dict, command_id: str) -> Receipt: ...
    def query(self, command_id: str) -> Receipt: ...
    def verify(self, goal: dict) -> dict: ...
