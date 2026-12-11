"""GET API route dispatcher for SIRA UI v2 (`dispatch_get_api_route`)."""
from __future__ import annotations

from http import HTTPStatus
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import parse_qs

from sira.benchmark import render_benchmark_html
from sira.review_settings import review_round_limit

from .audit_mcp_api import normalize_embodiments_snapshot, normalize_mcp_catalog, offline_receipt
from .evaluation_api import resolve_archive_html_report
from .spatial_api import driver_supports_sim_scene, driver_supports_sim_view
from .workspace_api import build_enriched_kb_snapshot, build_workspaces_payload

OBSERVATION_ID_HEADER = "X-Sira-Observation-Id"


def _read_episode_turn_media(workspace_dir: Path, sub: str, mime_map: Mapping[str, str]) -> tuple[bytes, str] | None:
    parts = Path(sub.strip("/")).parts
    if len(parts) != 3 or any(".." in p for p in parts):
        return None
    ep_id, turn_dir, fname = parts
    base = (workspace_dir / "episodes").resolve()
    cand = (base / ep_id / "turns" / turn_dir / fname).resolve()
    try:
        cand.relative_to(base)
    except ValueError:
        return None
    if not cand.is_file():
        return None
    return cand.read_bytes(), mime_map.get(cand.suffix.lower(), "application/octet-stream")


def dispatch_get_api_route(
    app: Any,
    path: str,
    query: str,
    headers: Mapping[str, str],
    json_response: Callable[[Any, int], Any],
    byte_response: Callable[..., Any],
    ui_response_cls: Any,
    mime_map: Mapping[str, str],
) -> Any:
    if path == "/api/workspaces":
        root_app = getattr(app, "_root_app", app)
        return json_response(
            build_workspaces_payload(root_app, requested_workspace_id=getattr(app, "active_workspace_id", None)),
            200,
        )
    if path == "/api/settings/review":
        try:
            return json_response({"max_review_rounds": review_round_limit()}, 200)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            return json_response({"error": str(exc)}, int(HTTPStatus.INTERNAL_SERVER_ERROR))
    if path == "/api/settings/models":
        return json_response(app.agent.model_settings(refresh="refresh" in query), 200)
    if path == "/api/state":
        return json_response(app.get_state(), 200)
    if path == "/api/live":
        return json_response(app.get_live(), 200)
    if path == "/api/spatial/state":
        return json_response(app.build_unified_spatial_state(), 200)
    if path == "/api/ops/episode":
        return json_response(app.episodes.get_state(), 200)
    if path == "/api/ops/episodes":
        return json_response({"episodes": app.episodes.list_episodes(limit=25)}, 200)
    if path.startswith("/api/ops/episode_media/"):
        media = _read_episode_turn_media(app.workspace_dir, path[len("/api/ops/episode_media/") :], mime_map)
        return (
            json_response({"error": "Episode frame not found"}, int(HTTPStatus.NOT_FOUND))
            if media is None
            else byte_response(media[0], media[1], cache_control="public, max-age=300")
        )
    if path == "/api/benchmarks/overview":
        return json_response(app.load_benchmarks_overview(), 200)
    if path == "/api/benchmarks/replay":
        qs = parse_qs(query)
        bundle = app.load_receipt_replay((qs.get("target") or qs.get("receipt") or [""])[0])
        return json_response({"error": "Receipt bundle not found"}, int(HTTPStatus.NOT_FOUND)) if bundle is None else json_response(bundle, 200)
    if path == "/api/evolve/state":
        return json_response(app.get_agent_state(), 200)
    if path == "/api/execution/state":
        return json_response(app.get_execution_state(), 200)
    if path == "/api/embodiments":
        snap = normalize_embodiments_snapshot(app.embodiments.snapshot())
        return json_response({**snap, "custom_hosts_enabled": app.custom_hosts_enabled}, 200)
    if path == "/api/mcp/state":
        with app._lock:
            catalog = normalize_mcp_catalog(app.mcp.get_state())
            if app._mcp_catalog_id is None:
                catalog.update(tools=[], resources=[], prompt_contract_preview="", endpoint_label="")
            return json_response({**catalog, "catalog_id": app._mcp_catalog_id}, 200)
    if path == "/api/kb/state":
        return json_response(build_enriched_kb_snapshot(app), 200)
    if path == "/api/audit/ledger":
        return json_response(app.get_audit_ledger_snapshot(), 200)
    if path == "/api/diagnostics/receipt":
        document = offline_receipt(app.workspace_dir, (parse_qs(query).get("name") or [""])[0])
        return json_response(document, 200) if document else json_response({"error": "Development receipt unavailable"}, 404)
    if path == "/api/diagnostics/traces":
        return json_response(app.get_persisted_diagnostics(), 200)
    if path == "/api/kb/diff":
        qs = parse_qs(query)
        sha = (qs.get("sha") or [""])[0]
        return json_response({"sha": sha, "diff": app.agent.kb.git_diff(sha, (qs.get("parent") or [None])[0])}, 200)
    if path == "/api/kb/file":
        rel = (parse_qs(query).get("path") or [""])[0]
        return json_response({"path": rel, "content": app.read_kb_or_archive_file(rel)}, 200)
    if path == "/api/robot/urdf":
        urdf_xml = app.fetch_robot_urdf()
        return (
            json_response({"error": "Active embodiment does not expose a URDF resource"}, int(HTTPStatus.NOT_FOUND))
            if urdf_xml is None
            else byte_response(urdf_xml.encode("utf-8"), "application/xml; charset=utf-8")
        )
    if path in ("/api/scene/reconstruction", "/api/scene/snapshot"):
        payload = app.fetch_scene_reconstruction() if path.endswith("/reconstruction") else app.fetch_scene_snapshot()
        return json_response({"error": "Scene data unavailable"}, int(HTTPStatus.NOT_FOUND)) if payload is None else json_response(payload, 200)
    if path.startswith("/api/robot/assets/"):
        asset = app.fetch_robot_asset(path[len("/api/robot/assets/") :])
        if asset is None:
            return json_response({"error": "Robot asset not found"}, int(HTTPStatus.NOT_FOUND))
        data, mime, etag = asset
        if etag and headers.get("If-None-Match") == etag:
            return ui_response_cls(status=HTTPStatus.NOT_MODIFIED, headers={"ETag": etag})
        return byte_response(data, mime, cache_control="public, max-age=3600", etag=etag)
    if path == "/api/compare/policy":
        try:
            return json_response(app.compare_archived_policy(parse_qs(query)), 200)
        except KeyError as exc:
            return json_response({"error": str(exc)}, int(HTTPStatus.NOT_FOUND))
    if path.startswith("/archive-reports/"):
        html_bytes = resolve_archive_html_report(app.workspace_dir, path.removeprefix("/archive-reports/").removesuffix(".html"))
        if html_bytes is not None:
            resp = byte_response(html_bytes, "text/html; charset=utf-8")
            resp.headers["Content-Security-Policy"] = "sandbox; default-src 'none'; style-src 'unsafe-inline'; img-src data:"
            return resp
        return json_response({"error": "Archived report unavailable"}, int(HTTPStatus.NOT_FOUND))
    if path == "/benchmark_report.html":
        bm = app._load_benchmark()
        return (
            byte_response(render_benchmark_html(bm).encode("utf-8"), "text/html; charset=utf-8")
            if bm
            else byte_response(b"<h3>No benchmark report generated yet.</h3>", "text/html; charset=utf-8", 404)
        )
    if path.startswith("/api/policy/"):
        try:
            return json_response(app.get_policy(path[len("/api/policy/") :]), 200)
        except KeyError:
            return json_response({"error": "Unknown policy"}, int(HTTPStatus.NOT_FOUND))
    if path == "/api/sim-view":
        with app._lock:
            observation_id, driver = app.observation_id, app.driver
            render = getattr(driver, "render_sim_view", None)
        if not driver_supports_sim_view(driver) or not callable(render):
            return json_response({"error": "Simulator view unavailable"}, int(HTTPStatus.NOT_FOUND))
        params = parse_qs(query)
        try:
            az = float(params.get("azimuth", ["60"])[0])
            el = float(params.get("elevation", ["-24"])[0])
            dist = float(params.get("distance", ["1.25"])[0])
            if not (-360 <= az <= 360 and -89 <= el <= 0 and 0.25 <= dist <= 4):
                raise ValueError
        except ValueError:
            return json_response({"error": "Invalid observer camera parameters"}, int(HTTPStatus.BAD_REQUEST))
        try:
            frame = render(az, el, dist)
        except (RuntimeError, TimeoutError) as exc:
            return json_response({"error": str(exc)}, int(HTTPStatus.SERVICE_UNAVAILABLE))
        resp = byte_response(frame, "image/jpeg")
        resp.headers[OBSERVATION_ID_HEADER] = observation_id
        return resp
    if path in ("/api/sim-scene/manifest", "/api/sim-scene/poses"):
        with app._lock:
            observation_id, driver = app.observation_id, app.driver
            fn = getattr(driver, "get_sim_scene_manifest" if path.endswith("/manifest") else "get_sim_scene_poses", None)
        if not driver_supports_sim_scene(driver) or not callable(fn):
            return json_response({"error": "Simulator 3D scene unavailable"}, int(HTTPStatus.NOT_FOUND))
        try:
            payload = fn()
        except (RuntimeError, TimeoutError) as exc:
            return json_response({"error": str(exc)}, int(HTTPStatus.SERVICE_UNAVAILABLE))
        resp = json_response(payload, 200)
        resp.headers[OBSERVATION_ID_HEADER] = observation_id
        return resp
    if path.startswith(("/api/sim-scene/mesh/", "/api/sim-scene/tex/")):
        is_mesh = path.startswith("/api/sim-scene/mesh/")
        raw_id = path[len("/api/sim-scene/mesh/" if is_mesh else "/api/sim-scene/tex/") :]
        with app._lock:
            driver = app.driver
            fn = getattr(driver, "get_sim_scene_mesh" if is_mesh else "get_sim_scene_texture", None)
        if not driver_supports_sim_scene(driver) or not callable(fn):
            return json_response({"error": "Simulator 3D scene asset unavailable"}, int(HTTPStatus.NOT_FOUND))
        try:
            asset_id = int(raw_id)
        except ValueError:
            return json_response({"error": "Invalid asset id"}, int(HTTPStatus.BAD_REQUEST))
        asset = fn(asset_id)
        if asset is None:
            return json_response({"error": "Simulator scene asset not found"}, int(HTTPStatus.NOT_FOUND))
        data, mime, etag = asset
        if etag and headers.get("If-None-Match") == etag:
            return ui_response_cls(status=HTTPStatus.NOT_MODIFIED, headers={"ETag": etag})
        return byte_response(data, mime, cache_control="public, max-age=3600", etag=etag)
    if path.startswith("/api/camera/"):
        observation_id = app.observation_id
        img = app.fetch_camera_cached(path[len("/api/camera/") :])
        if img is None:
            return json_response({"error": "Camera unavailable"}, int(HTTPStatus.NOT_FOUND))
        if observation_id != app.observation_id:
            return json_response({"error": "Host changed while reading camera"}, int(HTTPStatus.CONFLICT))
        resp = byte_response(img[0], img[1])
        resp.headers[OBSERVATION_ID_HEADER] = observation_id
        return resp
    return json_response({"error": "Not found"}, int(HTTPStatus.NOT_FOUND))
