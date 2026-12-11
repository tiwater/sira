"""Plane 1 Perception & Spatial Stage endpoints (EvidenceScene v4 Pillars 1-5 + Host Kinematics)."""
from __future__ import annotations

from http import HTTPStatus
import json
from pathlib import Path
from typing import Any, Mapping
import urllib.error
import urllib.request

from sira.plugin import rewrite_urdf_mesh_uris
from sira.spatial_contract import extract_entity_list


def driver_supports_sim_view(driver: Any) -> bool:
    check = getattr(driver, "sim_view_available", None)
    if callable(check):
        try:
            return bool(check())
        except Exception:  # noqa: BLE001
            return False
    return callable(getattr(driver, "render_sim_view", None))


def driver_supports_sim_scene(driver: Any) -> bool:
    check = getattr(driver, "sim_scene_available", None)
    if callable(check):
        try:
            return bool(check())
        except Exception:  # noqa: BLE001
            return False
    return callable(getattr(driver, "get_sim_scene_manifest", None))


def read_mcp_json_resource(app: Any, suffix: str) -> dict[str, Any] | None:
    """Discover and read a JSON MCP resource matching `suffix` (e.g. `/scene/state`)."""
    raw = read_mcp_text_resource(app, suffix)
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        return None


def read_mcp_text_resource(app: Any, suffix: str) -> str | None:
    """Discover and read a text MCP resource matching `suffix` without hardcoding legacy URI prefixes."""
    try:
        client, _ = app._resolve_active_mcp_client()
        candidates = [f"sira://{suffix.lstrip('/')}"]
        try:
            _, list_resp, _ = client.rpc("resources/list", {})
            resources = (list_resp.get("result") or {}).get("resources") or []
            for item in resources:
                if isinstance(item, Mapping):
                    uri = str(item.get("uri") or "")
                    if uri.endswith(suffix) and uri not in candidates:
                        candidates.insert(0, uri)
        except Exception:  # noqa: BLE001
            pass
        for uri in candidates:
            try:
                _, resp, _ = client.rpc("resources/read", {"uri": uri})
                contents = (resp.get("result") or {}).get("contents") or []
                if contents and contents[0].get("text"):
                    return str(contents[0]["text"])
            except Exception:  # noqa: BLE001
                continue
    except Exception:  # noqa: BLE001
        return None
    return None


def fetch_robot_urdf(app: Any) -> str | None:
    raw_urdf = read_mcp_text_resource(app, "/robot/urdf")
    if not raw_urdf:
        return None
    return rewrite_urdf_mesh_uris(raw_urdf, asset_url_prefix="api/robot/assets")


def fetch_robot_kinematics(app: Any) -> dict[str, Any] | None:
    """Fetch authoritative 4x4 robot visual mesh transforms from EvidenceScene service or active host."""
    in_proc = getattr(app.driver, "handle_evidencescene_request", None)
    if callable(in_proc):
        try:
            st, raw, _, _ = in_proc("GET", "/v1/robot/kinematics")
            if int(st) == 200 and raw:
                return json.loads(raw.decode("utf-8"))
        except Exception:  # noqa: BLE001
            pass
    if app.evidencescene_url:
        try:
            with app._opener.open(f"{app.evidencescene_url}/v1/robot/kinematics", timeout=2.5) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:  # noqa: BLE001
            pass
    kin_fn = getattr(app.driver, "get_robot_kinematics_snapshot", None)
    if callable(kin_fn):
        try:
            data = kin_fn()
            return data if isinstance(data, dict) else None
        except Exception:  # noqa: BLE001
            return None
    return None


def fetch_scene_snapshot(app: Any) -> dict[str, Any] | None:
    """Fetch committed SpatialSnapshot (Schema v1/v2) from active host or EvidenceScene service."""
    local_snapshot = getattr(app.driver, "get_local_spatial_snapshot", None)
    if callable(local_snapshot):
        return local_snapshot()
    in_proc = getattr(app.driver, "handle_evidencescene_request", None)
    if callable(in_proc):
        fn = getattr(app.driver, "get_spatial_snapshot_dict", None)
        if callable(fn):
            return fn()
    if app.evidencescene_url:
        try:
            with app._opener.open(f"{app.evidencescene_url}/v1/snapshot", timeout=3.5) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:  # noqa: BLE001
            pass
    fn = getattr(app.driver, "get_spatial_snapshot_dict", None)
    if callable(fn):
        return fn()
    if app.driver.driver_name == "http" and hasattr(app.driver, "config"):
        base = app.driver.config.host.normalized_base_url
        try:
            with app._opener.open(f"{base}/scene/snapshot", timeout=5.0) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:  # noqa: BLE001
            return None
    return None


def fetch_scene_reconstruction(app: Any) -> dict[str, Any] | None:
    fn = getattr(app.driver, "reconstruct_scene_evidencescene", None)
    if callable(fn):
        return fn()
    if app.driver.driver_name == "http" and hasattr(app.driver, "config"):
        base = app.driver.config.host.normalized_base_url
        try:
            with app._opener.open(f"{base}/scene/reconstruction", timeout=8.0) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:  # noqa: BLE001
            return None
    return None


def proxy_evidencescene(
    app: Any,
    method: str,
    subpath: str,
    *,
    query: str = "",
    body: bytes | None = None,
    if_none_match: str = "",
) -> tuple[int, bytes, str, str]:
    in_proc = getattr(app.driver, "handle_evidencescene_request", None)
    if callable(in_proc):
        return in_proc(method, subpath, query=query, body=body, if_none_match=if_none_match)
    cleaned = "/" + subpath.lstrip("/")
    url = f"{app.evidencescene_url}{cleaned}"
    if query:
        url = f"{url}?{query}"
    headers: dict[str, str] = {}
    if body is not None:
        headers["Content-Type"] = "application/json"
    if if_none_match:
        headers["If-None-Match"] = if_none_match
    req = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with app._opener.open(req, timeout=10.0) as resp:
            data = resp.read()
            mime = resp.headers.get("Content-Type") or "application/octet-stream"
            etag = resp.headers.get("ETag") or ""
            return int(resp.status), data, mime, etag
    except urllib.error.HTTPError as exc:
        err_body = exc.read()
        mime = exc.headers.get("Content-Type") if exc.headers else "application/json; charset=utf-8"
        etag = exc.headers.get("ETag") if exc.headers else ""
        return int(exc.code), err_body, mime or "application/json; charset=utf-8", etag or ""
    except Exception as exc:  # noqa: BLE001
        payload = json.dumps(
            {"error": f"EvidenceScene service unavailable at {app.evidencescene_url}: {exc}"}
        ).encode("utf-8")
        return int(HTTPStatus.BAD_GATEWAY), payload, "application/json; charset=utf-8", ""


def select_scene_surface(app: Any, body: Mapping[str, Any]) -> dict[str, Any]:
    in_proc = getattr(app.driver, "handle_evidencescene_request", None)
    if callable(in_proc):
        _, raw, _, _ = in_proc("POST", "/v1/select_surface", body=json.dumps(dict(body)).encode("utf-8"))
        return json.loads(raw.decode("utf-8"))
    if app.evidencescene_url:
        req = urllib.request.Request(
            f"{app.evidencescene_url}/v1/select_surface",
            data=json.dumps(dict(body)).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        with app._opener.open(req, timeout=8.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    fn = getattr(app.driver, "low_level_select_surface_target", None)
    if callable(fn):
        return fn(
            expected_cursor=body.get("expected_cursor"),
            entity_id=str(body.get("entity_id") or "auto"),
            point_index=int(body["point_index"]) if body.get("point_index") is not None else None,
            target_xyz_m=body.get("target_xyz_m"),
            reviewer_id=str(body.get("reviewer_id") or "ui_operator"),
            reason=str(body.get("reason") or "3d_twin_surface_selection"),
        )
    if app.driver.driver_name == "http" and hasattr(app.driver, "config"):
        base = app.driver.config.host.normalized_base_url
        req = urllib.request.Request(
            f"{base}/scene/select_surface",
            data=json.dumps(dict(body)).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        with app._opener.open(req, timeout=8.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    raise ValueError("Active host does not support EvidenceScene surface selection")


def fetch_robot_asset(app: Any, rel_path: str) -> tuple[bytes, str, str] | None:
    resolver = getattr(app.driver, "resolve_robot_asset", None)
    if callable(resolver):
        return resolver(rel_path)
    if app.driver.driver_name == "http" and hasattr(app.driver, "config"):
        cleaned = (rel_path or "").strip().lstrip("/")
        if not cleaned or ".." in Path(cleaned).parts:
            return None
        base = app.driver.config.host.normalized_base_url
        url = f"{base}/assets/robot/{cleaned}"
        try:
            with app._opener.open(url, timeout=8.0) as resp:
                data = resp.read()
                mime = resp.headers.get("Content-Type") or "application/octet-stream"
                etag = resp.headers.get("ETag") or ""
                return data, mime, etag
        except Exception:  # noqa: BLE001
            return None
    return None


def build_unified_spatial_state(app: Any) -> dict[str, Any]:
    """Aggregate Plane 1 EvidenceScene v4 Pillars 1-5, host kinematics, and multi-camera metadata."""
    with app._lock:
        obs_id = app.observation_id
        driver = app.driver
    obs = driver.observe_scene()
    local_snapshot = getattr(driver, "get_local_spatial_snapshot", None)
    snap = local_snapshot() if callable(local_snapshot) else fetch_scene_snapshot(app)
    kin = fetch_robot_kinematics(app)
    mcp_state = read_mcp_json_resource(app, "/scene/state") or {}

    entities_3d: dict[str, Any] = {}
    relation_edges: list[Any] = []
    tracks_4d: dict[str, Any] = {}
    surfaces: dict[str, Any] = {}
    cursor: dict[str, Any] | None = None
    selected_target: Any = None
    vo_status: Any = None
    latest_clearance: Any = None
    latest_precision: Any = None
    latest_contact: Any = None
    latest_delta: Any = None

    if isinstance(snap, Mapping):
        cursor = snap.get("cursor") if isinstance(snap.get("cursor"), Mapping) else None
        raw_e3d = snap.get("entity_states_3d")
        if isinstance(raw_e3d, Mapping):
            entities_3d = dict(raw_e3d)
        raw_edges = snap.get("volumetric_relations") or snap.get("relation_edges")
        if isinstance(raw_edges, list):
            relation_edges = list(raw_edges)
        raw_tracks = snap.get("tracks_4d") or snap.get("entity_tracks_4d")
        if isinstance(raw_tracks, Mapping):
            tracks_4d = dict(raw_tracks)
        if isinstance(snap.get("surfaces"), Mapping):
            surfaces = dict(snap["surfaces"])
        selected_target = snap.get("selected_surface_target")
        vo_status = snap.get("vo_alignment") or snap.get("latest_vo_alignment")
        latest_clearance = snap.get("latest_clearance_verdict")
        latest_precision = snap.get("latest_mating_verdict")
        latest_contact = snap.get("latest_contact_verdict")
        latest_delta = snap.get("latest_scene_delta")

    # Overlay any live online-episode ES4 telemetry captured by SIRA UI's episode runner
    ep_es = app.episodes.latest_spatial_overlay()
    if ep_es:
        entities_3d = entities_3d or dict(ep_es.get("entities_3d") or {})
        relation_edges = relation_edges or list(ep_es.get("relation_edges") or [])
        latest_delta = latest_delta or ep_es.get("scene_delta")
        if not callable(local_snapshot):
            latest_clearance = latest_clearance or ep_es.get("latest_clearance")
        latest_precision = latest_precision or ep_es.get("latest_precision")
        latest_contact = latest_contact or ep_es.get("latest_contact")
        tracks_4d = tracks_4d or dict(ep_es.get("tracks_4d") or {})
        vo_status = vo_status or ep_es.get("vo_status")
        if not callable(local_snapshot):
            cursor = cursor or ep_es.get("cursor")

    # Synthesize fallback entity descriptors from observed scene objects when ES4 volumetric daemon is absent
    fallback_objects = extract_entity_list(snap) if isinstance(snap, Mapping) else []
    if not fallback_objects:
        obs_d = obs.to_dict()
        raw_objs = obs_d.get("objects")
        if isinstance(raw_objs, list):
            fallback_objects = [o for o in raw_objs if isinstance(o, Mapping)]

    return {
        "schema": "sira.spatial_stage.v2",
        "observation_id": obs_id,
        "driver": driver.driver_name,
        "evidence_source": driver.evidence_source,
        "cursor": cursor,
        "cameras": list(driver.list_cameras()),
        "sim_observer_available": driver_supports_sim_scene(driver),
        "sim_view_available": driver_supports_sim_view(driver),
        "kinematics": kin,
        "scene_observation": {**obs.to_dict(), "raw_snapshot": obs.raw_snapshot},
        "mcp_scene": mcp_state.get("scene") if isinstance(mcp_state, Mapping) else None,
        "mcp_robot": mcp_state.get("robot") if isinstance(mcp_state, Mapping) else None,
        "es4": {
            "available": bool(snap is not None or ep_es),
            "schema_version": snap.get("schema_version") if isinstance(snap, Mapping) else None,
            "entities_3d": entities_3d,
            "fallback_entities": fallback_objects,
            "relation_edges": relation_edges,
            "tracks_4d": tracks_4d,
            "surfaces": surfaces,
            "selected_surface_target": selected_target,
            "vo_status": vo_status,
            "latest_clearance": latest_clearance,
            "latest_precision_mating": latest_precision,
            "latest_contact_verdict": latest_contact,
            "latest_delta": latest_delta,
        },
    }
