"""Pure-stdlib HTTP client for the standalone EvidenceScene spatial state service.

Speaks the EvidenceScene Machine Spatial API v2 (``/v2/scenes/<id>/...``, wire protocol
``es.service.v2``) over plain ``urllib``, without importing any EvidenceScene internal
Python/NumPy/C11 modules into SIRA core.

Ownership (AGENTS.md §2): EvidenceScene (Plane 2) owns calibrated ingestion, cursor-pinned
spatial queries, and committed state. This module is transport only — it never infers,
caches, or fabricates scene state, and it fails closed when the service speaks another wire
protocol, answers with an error, or hosts an ambiguous set of scenes.

Scope: the snapshot/surfel/entity/delta read plane, contact verification, the explicit reset
and surface-selection writes, and service discovery. SIRA's own callers still route clearance
and precision metrology through ``evidencescene_bridge`` (``SceneClient``), which is the one
Plane-3 encapsulation point; those are not duplicated here.
"""
from __future__ import annotations

import json
from typing import Any, Mapping, Sequence
from urllib.parse import quote, urlencode
import urllib.error
import urllib.request

PROTOCOL_VERSION = "es.service.v2"


class EvidenceSceneServiceError(RuntimeError):
    """Fail-closed transport, protocol, or service error from the EvidenceScene v2 API."""

    def __init__(self, message: str, *, status: int | None = None, code: str | None = None,
                 cursor: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.cursor = dict(cursor) if isinstance(cursor, Mapping) else None


class EvidenceSceneClient:
    """Thin pure-stdlib HTTP client for EvidenceScene ``/v2`` (``es.service.v2``)."""

    def __init__(self, base_url: str, *, scene_id: str | None = None, timeout_s: float = 12.0) -> None:
        cleaned = (base_url or "").strip().rstrip("/")
        if not cleaned:
            raise ValueError("EvidenceScene base_url must be non-empty")
        self.base_url = cleaned
        self.timeout_s = float(timeout_s)
        self._scene_id = (scene_id or "").strip() or None
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @property
    def scene_id(self) -> str | None:
        """Bound scene id (``None`` until the single hosted scene has been resolved)."""
        return self._scene_id

    def _request(
        self,
        method: str,
        path: str,
        *,
        query: Mapping[str, Any] | None = None,
        body: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        if query:
            qs = urlencode({k: v for k, v in query.items() if v is not None})
            if qs:
                url = f"{url}?{qs}"
        headers = {"Accept": "application/json", "X-EvidenceScene-Protocol": PROTOCOL_VERSION}
        data: bytes | None = None
        if body is not None:
            data = json.dumps(dict(body), separators=(",", ":"), allow_nan=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, method=method, headers=headers)
        try:
            with self._opener.open(req, timeout=self.timeout_s) as resp:
                status = int(getattr(resp, "status", 0) or 0)
                server_proto = (resp.headers.get("X-EvidenceScene-Protocol") or "").strip()
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            server_proto = (exc.headers.get("X-EvidenceScene-Protocol") or "").strip() if exc.headers else ""
            raw = exc.read() if exc.fp is not None else b""
        except (urllib.error.URLError, OSError) as exc:
            raise EvidenceSceneServiceError(
                f"EvidenceScene transport error for {method} {path}: {exc}",
                code="transport",
            ) from exc

        # Fail closed: an absent header is a mismatch, never a pass.
        if server_proto != PROTOCOL_VERSION:
            raise EvidenceSceneServiceError(
                f"EvidenceScene protocol mismatch for {method} {path}: "
                f"server={server_proto or '<absent>'!r}, client={PROTOCOL_VERSION!r}",
                status=status,
                code="protocol_mismatch",
            )
        parsed: Any = None
        if raw:
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise EvidenceSceneServiceError(
                    f"EvidenceScene returned non-JSON for {method} {path}: {exc}",
                    status=status,
                    code="invalid_json",
                ) from exc
        if status >= 400:
            err = parsed.get("error") if isinstance(parsed, Mapping) else None
            err = err if isinstance(err, Mapping) else {}
            raise EvidenceSceneServiceError(
                f"EvidenceScene {method} {path} failed ({status}): {err.get('message') or parsed}",
                status=status,
                code=str(err.get("code") or "service_error"),
                cursor=err.get("cursor") if isinstance(err.get("cursor"), Mapping) else None,
            )
        if not isinstance(parsed, Mapping):
            raise EvidenceSceneServiceError(
                f"EvidenceScene returned a non-object JSON body for {method} {path}",
                status=status,
                code="invalid_body",
            )
        body_proto = parsed.get("protocol_version")
        if body_proto is not None and str(body_proto) != PROTOCOL_VERSION:
            raise EvidenceSceneServiceError(
                f"EvidenceScene protocol mismatch in body for {method} {path}: "
                f"server={body_proto!r}, client={PROTOCOL_VERSION!r}",
                status=status,
                code="protocol_mismatch",
            )
        return dict(parsed)

    def _scene_path(self, *suffix: str) -> str:
        if not self._scene_id:
            self._scene_id = self._resolve_single_scene_id()
        return "/v2/scenes/" + "/".join(quote(part, safe="") for part in (self._scene_id, *suffix))

    def _resolve_single_scene_id(self) -> str:
        ids = [str(scene.get("scene_id") or "").strip() for scene in self.list_scenes()]
        ids = [scene_id for scene_id in ids if scene_id]
        if len(ids) != 1:
            raise EvidenceSceneServiceError(
                f"EvidenceScene service hosts {len(ids)} scene(s); pass scene_id explicitly instead of "
                f"guessing which scene is authoritative",
                code="ambiguous_scene",
            )
        return ids[0]

    @staticmethod
    def _cursor_body(
        at_cursor: Mapping[str, Any] | None,
        expected_cursor: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if at_cursor is not None:
            body["at_cursor"] = dict(at_cursor)
        if expected_cursor is not None:
            body["expected_cursor"] = dict(expected_cursor)
        return body

    # ------------------------------------------------------------------
    # Service plane
    # ------------------------------------------------------------------

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/v2/health")

    def list_scenes(self) -> list[dict[str, Any]]:
        res = self._request("GET", "/v2/scenes")
        return [dict(scene) for scene in (res.get("scenes") or []) if isinstance(scene, Mapping)]

    # ------------------------------------------------------------------
    # Read plane (cursor-pinned, read-only)
    # ------------------------------------------------------------------

    def get_snapshot(
        self,
        *,
        at_cursor: Mapping[str, Any] | None = None,
        expected_cursor: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Committed scene snapshot (``view/snapshot``); ``at_cursor`` reads a pinned revision."""
        return self._request(
            "POST",
            self._scene_path("view", "snapshot"),
            body=self._cursor_body(at_cursor, expected_cursor),
        )

    def get_surfels(self, *, expected_cursor: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Surfel cloud of the current HEAD revision (``view/surfels``)."""
        return self._request(
            "POST",
            self._scene_path("view", "surfels"),
            body=self._cursor_body(None, expected_cursor),
        )

    def changes_since(self, *, epoch: int, revision: int, wait_s: float | None = None) -> dict[str, Any]:
        """Change batch after ``epoch``/``revision`` (optional long-poll via ``wait_s``)."""
        return self._request(
            "GET",
            self._scene_path("changes"),
            query={
                "epoch": int(epoch),
                "revision": int(revision),
                "wait_s": None if wait_s is None else float(wait_s),
            },
        )

    def get_entity_states(
        self,
        *,
        entity_id: str | None = None,
        at_cursor: Mapping[str, Any] | None = None,
        expected_cursor: Mapping[str, Any] | None = None,
        include_lifecycles: bool = True,
        include_tracks: bool = True,
        include_projected_bboxes: bool = True,
    ) -> dict[str, Any]:
        """Atomic MVCC readout of 3D entity states, lifecycles, and 4D tracks (``query/entities``)."""
        return self._request(
            "POST",
            self._scene_path("query", "entities"),
            body={
                "entity_id": entity_id,
                "include_lifecycles": bool(include_lifecycles),
                "include_tracks": bool(include_tracks),
                "include_projected_bboxes": bool(include_projected_bboxes),
                **self._cursor_body(at_cursor, expected_cursor),
            },
        )

    def compute_scene_delta(
        self,
        *,
        before_cursor: Mapping[str, Any],
        after_cursor: Mapping[str, Any] | None = None,
        entity_ids: Sequence[str] | None = None,
        expected_cursor: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Occlusion-honest structured delta between two cursors (``query/changes``)."""
        return self._request(
            "POST",
            self._scene_path("query", "changes"),
            body={
                "before_cursor": dict(before_cursor),
                "after_cursor": None if after_cursor is None else dict(after_cursor),
                "entity_ids": None if entity_ids is None else [str(e) for e in entity_ids],
                **self._cursor_body(None, expected_cursor),
            },
        )

    def verify_contact_event(
        self,
        contact: Mapping[str, Any],
        *,
        surface_tol_m: float = 0.022,
        free_margin_m: float = 0.028,
        expect_contact: bool = True,
        at_cursor: Mapping[str, Any] | None = None,
        expected_cursor: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Cross-check a host contact receipt against measured 3D geometry (``query/verify``)."""
        return self._request(
            "POST",
            self._scene_path("query", "verify"),
            body={
                "kind": "contact",
                "contact": dict(contact),
                "surface_tol_m": float(surface_tol_m),
                "free_margin_m": float(free_margin_m),
                "expect_contact": bool(expect_contact),
                **self._cursor_body(at_cursor, expected_cursor),
            },
        )

    # ------------------------------------------------------------------
    # Write plane (explicit, caller-owned mutations)
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        reason: str = "host_reset",
        expected_cursor: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            self._scene_path("reset"),
            body={"reason": str(reason), **self._cursor_body(None, expected_cursor)},
        )

    def select_surface_target(
        self,
        *,
        entity_id: str,
        point_index: int | None = None,
        target_xyz_m: Sequence[float] | None = None,
        reviewer_id: str = "operator",
        expected_cursor: Mapping[str, Any] | None = None,
        reason: str = "operator_selection",
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            self._scene_path("write", "select_surface_target"),
            body={
                "entity_id": str(entity_id),
                "point_index": None if point_index is None else int(point_index),
                "target_xyz_m": None if target_xyz_m is None else [float(v) for v in target_xyz_m[:3]],
                "reviewer_id": str(reviewer_id),
                "reason": str(reason),
                **self._cursor_body(None, expected_cursor),
            },
        )
