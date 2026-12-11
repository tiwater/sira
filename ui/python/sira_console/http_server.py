"""Pure-stdlib HTTP & SSE server for SIRA UI v2 (`ui_get`, `ui_post`, `create_ui_server`)."""
from __future__ import annotations

import gzip
import hashlib
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from typing import Any, Mapping
from urllib.parse import urlparse

from sira.workcell import WorkcellConflict, WorkcellReservation, require_clear_workcell
from sira.workspace_registry import validate_workspace_id

from .app import SiraUIApp
from .handlers.get_routes import dispatch_get_api_route
from .handlers.post_routes import dispatch_post_route
from .handlers.workspace_api import (
    WorkspaceNotFoundError,
    extract_requested_workspace_id,
    resolve_scoped_app,
    split_workspace_route_prefix,
)

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_STATIC_MIME: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}
_SPA_EXACT_ROUTES = frozenset(
    {
        "/",
        "/index.html",
        "/ops",
        "/train",
        "/evolve",
        "/run",
        "/execution",
        "/skills",
        "/knowledge",
        "/audit",
        "/diagnostics",
        "/governance",
        "/benchmarks",
        "/mcp",
        "/settings",
        "/evidencescene/viewer",
    }
)
_SPA_PREFIX_ROUTES = ("/ops/", "/evolve/", "/run/", "/skills/", "/audit/", "/benchmarks/", "/settings/")


@dataclass
class UIResponse:
    body: bytes = b""
    status: int = 200
    headers: dict[str, str] = field(default_factory=dict)


def _byte_response(
    data: bytes,
    content_type: str,
    status: int = 200,
    *,
    cache_control: str = "no-store",
    etag: str = "",
) -> UIResponse:
    headers = {"Content-Type": content_type, "Cache-Control": cache_control}
    if etag:
        headers["ETag"] = etag
    return UIResponse(data, status, headers)


def _json_response(payload: Any, status: int = 200) -> UIResponse:
    return _byte_response(
        json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8"),
        "application/json; charset=utf-8",
        status,
    )


def _read_static_asset(rel_name: str) -> tuple[bytes, str] | None:
    cleaned = (rel_name or "").strip().lstrip("/")
    if not cleaned or ".." in Path(cleaned).parts:
        return None
    root = _STATIC_DIR.resolve()
    cand = (root / cleaned).resolve()
    try:
        cand.relative_to(root)
    except ValueError:
        return None
    if not cand.is_file():
        return None
    return cand.read_bytes(), _STATIC_MIME.get(cand.suffix.lower(), "application/octet-stream")


def _strip_subpath(path: str) -> str:
    return path[len("/sira") :] if path.startswith("/sira/") else path


def ui_get(app: SiraUIApp, target: str, headers: Mapping[str, str]) -> UIResponse:
    parsed = urlparse(target)
    raw_path = parsed.path
    if raw_path in ("/", "/index.html", "/sira"):
        return UIResponse(status=HTTPStatus.FOUND, headers={"Location": "/sira/"})
    stripped_path = _strip_subpath(raw_path)
    url_wid, path = split_workspace_route_prefix(stripped_path)
    if url_wid is not None:
        try:
            url_wid = validate_workspace_id(url_wid)
        except ValueError as exc:
            return _json_response({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

    if path in ("/favicon.ico", "/favicon.svg"):
        asset = _read_static_asset("favicon.svg")
        if asset is not None:
            return _byte_response(asset[0], asset[1], cache_control="public, max-age=3600")
    if path == "/static/index.html":
        return UIResponse(status=HTTPStatus.FOUND, headers={"Location": "/sira/"})
    if path in _SPA_EXACT_ROUTES or path.startswith(_SPA_PREFIX_ROUTES):
        if not raw_path.startswith("/sira/"):
            location = "/sira" + raw_path + ("?" + parsed.query if parsed.query else "")
            return UIResponse(status=HTTPStatus.FOUND, headers={"Location": location})
        asset = _read_static_asset("dist/index.html")
        if asset is None:
            return _json_response(
                {"error": "Build the frontend with npm run build --prefix ui before starting sira-ui."},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )
        return _byte_response(asset[0], asset[1])

    if path in ("/evidencescene", "/evidencescene/"):
        return UIResponse(status=HTTPStatus.FOUND, headers={"Location": raw_path.rstrip("/") + "/viewer"})
    if path.startswith("/evidencescene/"):
        sub = path[len("/evidencescene") :]
        status, data, mime, etag = app.proxy_evidencescene(
            "GET", sub, query=parsed.query, if_none_match=headers.get("If-None-Match") or ""
        )
        if status == HTTPStatus.NOT_MODIFIED:
            return UIResponse(status=HTTPStatus.NOT_MODIFIED, headers={"ETag": etag} if etag else {})
        cc = "public, max-age=3600" if "/robot/assets/" in sub else "no-store"
        return _byte_response(data, mime, status=status, cache_control=cc, etag=etag)

    if path.startswith("/assets/"):
        path = "/static/dist" + path
    if path.startswith("/static/"):
        asset = _read_static_asset(path[len("/static/") :])
        return (
            _json_response({"error": "Static asset not found"}, HTTPStatus.NOT_FOUND)
            if asset is None
            else _byte_response(asset[0], asset[1], cache_control="public, max-age=60")
        )

    req_wid = extract_requested_workspace_id(url_wid, parsed.query, headers)
    if path == "/api/workspaces" and req_wid is not None:
        try:
            validate_workspace_id(req_wid)
        except ValueError as exc:
            return _json_response({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        scoped_app: Any = app
    else:
        try:
            scoped_app = resolve_scoped_app(app, req_wid)
        except WorkspaceNotFoundError as exc:
            return _json_response({"error": str(exc)}, HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            return _json_response({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

    return dispatch_get_api_route(
        scoped_app,
        path,
        parsed.query,
        headers,
        _json_response,
        _byte_response,
        UIResponse,
        _STATIC_MIME,
    )


def ui_post(
    app: SiraUIApp,
    target: str,
    raw: bytes,
    *,
    headers: Mapping[str, str] | None = None,
) -> UIResponse:
    parsed = urlparse(target)
    stripped_path = _strip_subpath(parsed.path)
    url_wid, path = split_workspace_route_prefix(stripped_path)
    if url_wid is not None:
        try:
            url_wid = validate_workspace_id(url_wid)
        except ValueError as exc:
            return _json_response({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
    if path.startswith("/evidencescene/"):
        status, data, mime, etag = app.proxy_evidencescene("POST", path[len("/evidencescene") :], query=parsed.query, body=raw)
        return _byte_response(data, mime, status=status, etag=etag)
    req_wid = extract_requested_workspace_id(url_wid, parsed.query, headers)
    try:
        scoped_app = app if path.startswith("/api/workspaces") else resolve_scoped_app(app, req_wid)
        body = json.loads(raw) if raw.strip() else {}
        return dispatch_post_route(scoped_app, path, body, _json_response)
    except WorkspaceNotFoundError as exc:
        return _json_response({"error": str(exc)}, HTTPStatus.NOT_FOUND)
    except WorkcellConflict as exc:
        return _json_response({"error": str(exc)}, HTTPStatus.CONFLICT)
    except Exception as exc:  # noqa: BLE001
        return _json_response({"error": str(exc)}, HTTPStatus.BAD_REQUEST)


_COMPRESSIBLE_PREFIXES = (
    "application/javascript",
    "text/javascript",
    "text/css",
    "text/html",
    "application/json",
    "image/svg+xml",
    "application/xml",
    "text/plain",
    "application/octet-stream",
)
_GZIP_CACHE: dict[tuple[int, bytes], bytes] = {}
_GZIP_CACHE_LOCK = threading.Lock()


def _maybe_gzip(body: bytes, content_type: str, accept_encoding: str) -> tuple[bytes, bool]:
    if len(body) < 1024 or "gzip" not in (accept_encoding or "").lower():
        return body, False
    ctype = (content_type or "").split(";", 1)[0].strip().lower()
    if not any(ctype.startswith(p) for p in _COMPRESSIBLE_PREFIXES):
        return body, False
    key = (len(body), hashlib.blake2b(body, digest_size=12).digest())
    with _GZIP_CACHE_LOCK:
        cached = _GZIP_CACHE.get(key)
    if cached is None:
        cached = gzip.compress(body, compresslevel=6)
        with _GZIP_CACHE_LOCK:
            if len(_GZIP_CACHE) >= 64:
                _GZIP_CACHE.clear()
            _GZIP_CACHE[key] = cached
    if len(cached) >= len(body):
        return body, False
    return cached, True


def create_ui_server(app: SiraUIApp, *, host: str = "127.0.0.1", port: int = 8860) -> ThreadingHTTPServer:
    admission = threading.Lock()
    reservation = None

    def active() -> bool:
        return app.agent.busy or app.episodes.busy or not app.hitl.can_start_or_reset()[0]

    def release_when_idle(owned: WorkcellReservation) -> None:
        nonlocal reservation
        while True:
            time.sleep(0.1)
            with admission:
                if reservation is not owned:
                    return
                if not active():
                    owned.close()
                    reservation = None
                    return

    def dispatch(target: str, raw: bytes, req_headers: Mapping[str, str] | None = None) -> UIResponse:
        nonlocal reservation
        parsed = urlparse(target)
        url_wid, path = split_workspace_route_prefix(_strip_subpath(parsed.path))
        if (
            path.startswith(("/api/settings/", "/api/scenarios/", "/api/workspaces"))
            or path in ("/api/mcp/inspect", "/api/mcp/read_resource")
        ):
            return ui_post(app, target, raw, headers=req_headers)
        req_wid = extract_requested_workspace_id(url_wid, parsed.query, req_headers)
        try:
            target_app = resolve_scoped_app(app, req_wid)
        except WorkspaceNotFoundError as exc:
            return _json_response({"error": str(exc)}, HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            return _json_response({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        if not admission.acquire(blocking=False):
            raise WorkcellConflict("A workcell command is in progress")
        try:
            first = reservation is None
            if first:
                reservation = WorkcellReservation(target_app.workspace_dir)
            try:
                with reservation.use():
                    if first:
                        target_app.hitl.refresh_recovery()
                    execution = path.startswith("/api/execution/")
                    if path != "/api/shift/reconcile":
                        require_clear_workcell(target_app.workspace_dir, allow_hitl=execution)
                    if target_app.agent.using_execution_host and path not in ("/api/evolve/abort", "/api/ops/episode/abort"):
                        raise WorkcellConflict("Training is using this workcell")
                    if not execution and path not in ("/api/evolve/abort", "/api/ops/episode/abort") and not target_app.hitl.can_start_or_reset()[0]:
                        raise WorkcellConflict("Finish the active operator intervention in Execution")
                    return ui_post(app, target, raw, headers=req_headers)
            finally:
                if first:
                    if active():
                        threading.Thread(target=release_when_idle, args=(reservation,), daemon=True).start()
                    else:
                        reservation.close()
                        reservation = None
        finally:
            admission.release()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _reply(self, result: UIResponse, *, head_only: bool = False) -> None:
            try:
                body = result.body
                ctype = result.headers.get("Content-Type", "")
                use_gz = False
                if "Content-Encoding" not in result.headers:
                    body, use_gz = _maybe_gzip(body, ctype, self.headers.get("Accept-Encoding", ""))
                self.send_response(result.status)
                for name, value in result.headers.items():
                    self.send_header(name, value)
                if use_gz:
                    self.send_header("Content-Encoding", "gzip")
                    self.send_header("Vary", "Accept-Encoding")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if not head_only:
                    self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _serve_sse(self, include_episode: bool, target_app: Any) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-store")
            self.send_header("Connection", "keep-alive")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            last_seq = -1
            try:
                while not getattr(app, "_closed", False):
                    cur_seq = target_app.combined_stream_seq() if include_episode else target_app.agent.stream_seq
                    if cur_seq != last_seq:
                        last_seq = cur_seq
                        evolve_json = json.dumps(target_app.get_agent_state(), ensure_ascii=False)
                        self.wfile.write(f"event: evolve_state\ndata: {evolve_json}\n\n".encode("utf-8"))
                        if include_episode:
                            ep_json = json.dumps(target_app.episodes.get_state(), ensure_ascii=False, default=str)
                            self.wfile.write(f"event: ops_episode\ndata: {ep_json}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    else:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                    if getattr(app, "_closed", False):
                        break
                    if include_episode:
                        target_app.wait_for_stream_change(last_seq, timeout_s=2.0)
                    else:
                        target_app.agent.wait_for_stream_seq(last_seq, timeout_s=2.0)
            except (BrokenPipeError, ConnectionResetError, OSError, ValueError):
                return

        def do_HEAD(self) -> None:
            self._reply(ui_get(app, self.path, self.headers), head_only=True)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            url_wid, sub = split_workspace_route_prefix(_strip_subpath(parsed.path))
            if sub in ("/api/stream", "/api/evolve/stream"):
                req_wid = extract_requested_workspace_id(url_wid, parsed.query, self.headers)
                try:
                    scoped = resolve_scoped_app(app, req_wid)
                except WorkspaceNotFoundError as exc:
                    self._reply(_json_response({"error": str(exc)}, HTTPStatus.NOT_FOUND))
                    return
                except ValueError as exc:
                    self._reply(_json_response({"error": str(exc)}, HTTPStatus.BAD_REQUEST))
                    return
                self._serve_sse(include_episode=(sub == "/api/stream"), target_app=scoped)
                return
            self._reply(ui_get(app, self.path, self.headers))

        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            try:
                self._reply(dispatch(self.path, raw, self.headers))
            except WorkcellConflict as exc:
                self._reply(_json_response({"error": str(exc)}, HTTPStatus.CONFLICT))

    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    return srv
