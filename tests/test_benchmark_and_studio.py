"""Standalone tests for decoupled HostDriver, paired Benchmark, and SIRA Studio."""
from __future__ import annotations

import json
import threading
import urllib.request

from sira.benchmark import (
    PolicyEntry,
    builtin_reference_policy_source,
    default_coffee_benchmark_suite,
    run_paired_benchmark,
)
from sira.config import SceneConfig
from sira.host_driver import FixtureHostDriver, create_host_driver, list_host_drivers, register_host_driver
from sira.ui import SiraUIApp, create_ui_server


BROKEN_NO_RECENTER_POLICY = """def run_policy(sdk, params):
    order_id = params.get("order_id", "A042")
    obs = sdk.observe_scene()
    objs = obs.get("objects", [])
    if len(objs) != 1:
        return {"status": "paused_for_operator"}
    cup_id = objs[0]["id"]
    sdk.place_cup_under_machine(cup_id, command_id="p")
    # Deliberately skips recenter -> fails when slip is injected
    r = sdk.start_coffee_machine(command_id="b")
    if r.get("receipt") == "unknown":
        r = sdk.query_command_status("b")
    if r.get("receipt") not in ("running", "done"):
        return {"status": "failed_brew_start"}
    sdk.wait_for_coffee_ready(command_id="w")
    sdk.retrieve_and_deliver_cup(cup_id, params.get("target_slot", "$SLOT_PICKUP_1"), command_id="d")
    sdk.complete_order_delivery(order_id, cup_id, params.get("target_slot", "$SLOT_PICKUP_1"), command_id="c")
    return {"status": "completed"}
"""


def _fixture_config() -> SceneConfig:
    cfg = SceneConfig.from_file("examples/single_cup_coffee_config.json")
    data = cfg.to_dict()
    data["budget"]["deployment_scope"] = "fixture"
    data["budget"]["allow_live_actuation"] = True
    data["budget"]["allow_sim_reset"] = True
    return SceneConfig.from_dict(data)


def test_paired_benchmark_standalone_fixture_and_html_report(tmp_path):
    cfg = _fixture_config()
    driver = create_host_driver("fixture", cfg)
    policies = [
        PolicyEntry("ref", "SIRA Reference", builtin_reference_policy_source(), origin="reference"),
        PolicyEntry("broken", "No-Recenter Ablation", BROKEN_NO_RECENTER_POLICY, origin="ablation"),
    ]
    report = run_paired_benchmark(
        driver,
        policies,
        default_coffee_benchmark_suite(),
        tmp_path / "bench",
        repeats=1,
    )
    assert report["status"] == "completed"
    assert report["evidence_source"] == "fixture"
    assert report["summary_by_policy"]["ref"]["pass_rate"] == 1.0
    # Broken policy fails the 2 slip-fault scenarios
    assert report["summary_by_policy"]["broken"]["pass_rate"] < 1.0
    assert report["summary_by_policy"]["broken"]["failure_breakdown"].get("failed_brew_start", 0) == 2

    html_path = tmp_path / "bench" / "benchmark_report.html"
    assert html_path.is_file()
    html_text = html_path.read_text(encoding="utf-8")
    assert "SIRA Paired Benchmark Report" in html_text
    assert "No-Recenter Ablation" in html_text
    assert "NOT physical-robot / food-quality certification" in html_text


def test_sira_ui_http_endpoints_standalone(tmp_path):
    cfg = _fixture_config()
    driver = create_host_driver("fixture", cfg)
    app = SiraUIApp(cfg, driver, tmp_path / "ui_ws")
    server = create_ui_server(app, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{port}"
    try:
        # Index page
        with opener.open(base + "/", timeout=5) as r:
            body = r.read().decode("utf-8")
            assert r.status == 200
            assert "<title>SIRA" in body

        # State endpoint
        with opener.open(base + "/api/state", timeout=5) as r:
            st = json.loads(r.read().decode("utf-8"))
            assert st["driver"] == "fixture"
            assert st["evidence_source"] == "fixture"
            assert st["capability_check"]["status"] == "ready"
            assert st["cameras"] == ["overhead"]

        # Resolve the actual build assets and verify the retired entry redirects.
        import re
        assets = re.findall(r'="(/sira/assets/[^"]+\.(?:css|js))"', body)
        assert {asset.rsplit(".", 1)[-1] for asset in assets} == {"css", "js"}
        import gzip as _gzip
        for asset in assets:
            mime = "text/css" if asset.endswith(".css") else "javascript"
            with opener.open(base + asset, timeout=5) as r:
                assert mime in r.headers.get("Content-Type", "")
                plain_body = r.read()
            gz_req = urllib.request.Request(base + asset, headers={"Accept-Encoding": "gzip"})
            with opener.open(gz_req, timeout=5) as r_gz:
                assert r_gz.headers.get("Content-Encoding") == "gzip"
                assert "Accept-Encoding" in (r_gz.headers.get("Vary") or "")
                gz_body = r_gz.read()
                assert len(gz_body) < len(plain_body) and _gzip.decompress(gz_body) == plain_body
        with opener.open(base + "/sira/static/index.html", timeout=5) as r:
            assert r.geturl() == base + "/sira/"

        with opener.open(base + "/sira/ops?tab=history", timeout=5) as r:
            assert r.geturl() == base + "/sira/ops?tab=history"
            assert "<title>SIRA" in r.read().decode()
        with opener.open(base + "/sira/api/state", timeout=5) as r:
            assert json.load(r)["driver"] == "fixture"

        # Standalone SVG camera stream
        with opener.open(base + "/api/camera/overhead", timeout=5) as r:
            svg = r.read().decode("utf-8")
            assert "<svg" in svg
            camera_observation_id = r.headers["X-Sira-Observation-Id"]

        # Lightweight live telemetry endpoint
        with opener.open(base + "/api/live", timeout=5) as r:
            live = json.loads(r.read().decode("utf-8"))
            assert live["observation_id"] == camera_observation_id
            assert "scene_observation" in live
            assert "live_runtime" in live
            assert "run_state" in live

        # Interactive scenario run with slip + timeout fault injection
        req = urllib.request.Request(
            base + "/api/run",
            data=json.dumps(
                {
                    "policy_id": "craft_reference",
                    "preset": "default",
                    "fault_slip": True,
                    "simulate_timeout": True,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=5) as r:
            run_res = json.loads(r.read().decode("utf-8"))
            assert run_res["task_passed"] is True
            assert "recenter_cup_under_spout" in run_res["methods"]
            assert "query_command_status" in run_res["methods"]
            assert run_res["non_idempotent_counts"]["start_coffee_machine"] == 1
    finally:
        server.shutdown()
        server.server_close()


def test_host_driver_plugin_registry_inversion():
    """External hosts register themselves into SIRA; SIRA does not assume any external host."""
    class CustomExternalHostDriver(FixtureHostDriver):
        driver_name = "custom_external_sim"

    register_host_driver("custom_external_sim", CustomExternalHostDriver)
    assert "custom_external_sim" in list_host_drivers()
    assert "fixture" in list_host_drivers()
    assert "http" in list_host_drivers()
    drv = create_host_driver("custom_external_sim", _fixture_config())
    assert drv.driver_name == "custom_external_sim"


def test_inspector_rejects_catalog_after_host_switch_and_restart(tmp_path):
    import json

    from sira.ui.server import ui_post

    cfg = SceneConfig.from_file("examples/single_cup_coffee_config.json")
    app = SiraUIApp(cfg, FixtureHostDriver(cfg), tmp_path)
    catalog = json.loads(ui_post(app, "/api/mcp/inspect", b"{}").body)
    payload = json.dumps({
        "catalog_id": catalog["catalog_id"],
        "tool_name": "start_coffee_machine",
    }).encode()

    switched = ui_post(app, "/api/embodiment/switch", b'{"target_id":"fixture"}')
    assert json.loads(switched.body)["status"] == "switched"
    restarted = SiraUIApp(cfg, FixtureHostDriver(cfg), tmp_path)
    assert restarted.embodiments.active_id == "fixture"
    for console in (app, restarted):
        rejected = ui_post(console, "/api/mcp/call", payload)
        assert json.loads(rejected.body) == {"status": "catalog_changed"}
    assert not (tmp_path / "runtime" / "mcp_journal.sqlite").exists()


def test_http_sim_view_contract_and_unavailable_fallback(tmp_path):
    from dataclasses import replace

    from sira.sim_host_server import StandaloneSimHostApp, create_sim_host_server
    from sira.ui.server import ui_get

    class SimViewFixtureDriver(FixtureHostDriver):
        evidence_source = "simulator"

        def render_sim_view(self, azimuth: float, elevation: float, distance: float) -> bytes:
            return f"JPEG:{azimuth:.1f}:{elevation:.1f}:{distance:.2f}".encode("ascii")

    for supports_sim_view, drv_cls in ((True, SimViewFixtureDriver), (False, FixtureHostDriver)):
        base_cfg = _fixture_config()
        sim_server = create_sim_host_server(StandaloneSimHostApp(drv_cls(base_cfg)), host="127.0.0.1", port=0)
        sim_port = sim_server.server_address[1]
        sim_thread = threading.Thread(target=sim_server.serve_forever, daemon=True)
        sim_thread.start()
        try:
            http_cfg = replace(base_cfg, host=replace(base_cfg.host, edge_base_url=f"http://127.0.0.1:{sim_port}"))
            http_drv = create_host_driver("http", http_cfg)
            app = SiraUIApp(http_cfg, http_drv, tmp_path / f"ws_{supports_sim_view}")
            state = json.loads(ui_get(app, "/api/state", {}).body)
            assert state["sim_view_available"] is supports_sim_view
            resp = ui_get(app, "/api/sim-view?azimuth=45&elevation=-20&distance=1.5", {})
            if supports_sim_view:
                assert resp.status == 200
                assert resp.headers["Content-Type"] == "image/jpeg"
                assert resp.body == b"JPEG:45.0:-20.0:1.50"
                bad = ui_get(app, "/api/sim-view?azimuth=999&elevation=-20&distance=1.5", {})
                assert bad.status == 400
            else:
                assert resp.status == 404
        finally:
            sim_server.shutdown()
            sim_server.server_close()


def test_http_sim_scene_mirror_contract_and_unavailable_fallback(tmp_path):
    from dataclasses import replace

    from sira.sim_host_server import StandaloneSimHostApp, create_sim_host_server
    from sira.ui.server import ui_get

    class SimSceneFixtureDriver(FixtureHostDriver):
        evidence_source = "simulator"

        def get_sim_scene_manifest(self):
            return {
                "schema": "sira.sim_scene.v1",
                "scene_hash": "abc123",
                "default_camera": {"lookat": [0.3, 0.0, 1.0], "azimuth": 60, "elevation": -24, "distance": 1.25},
                "geoms": [{"id": 0, "name": "box_0", "type": "box", "size": [0.1, 0.1, 0.1], "mat_id": None, "rgba": [1, 0, 0, 1], "mesh_id": None}],
                "materials": {},
                "meshes": {"0": {"id": 0, "name": "m0", "vert_count": 3, "face_count": 1, "etag": "etagm0"}},
                "textures": {"0": {"id": 0, "width": 2, "height": 2, "etag": "etagt0"}},
            }

        def get_sim_scene_poses(self):
            return {"scene_hash": "abc123", "step_seq": 1, "geom_ids": [0], "pos": [0.3, 0.0, 1.0], "quat": [0, 0, 0, 1], "alpha": [1.0]}

        def get_sim_scene_mesh(self, mesh_id: int):
            return (b"SRSM\x00\x00\x00\x00", "application/octet-stream", "etagm0") if mesh_id == 0 else None

        def get_sim_scene_texture(self, tex_id: int):
            return (b"\xff\xd8\xff", "image/jpeg", "etagt0") if tex_id == 0 else None

    for supports_scene, drv_cls in ((True, SimSceneFixtureDriver), (False, FixtureHostDriver)):
        base_cfg = _fixture_config()
        sim_server = create_sim_host_server(StandaloneSimHostApp(drv_cls(base_cfg)), host="127.0.0.1", port=0)
        sim_port = sim_server.server_address[1]
        sim_thread = threading.Thread(target=sim_server.serve_forever, daemon=True)
        sim_thread.start()
        try:
            http_cfg = replace(base_cfg, host=replace(base_cfg.host, edge_base_url=f"http://127.0.0.1:{sim_port}"))
            http_drv = create_host_driver("http", http_cfg)
            app = SiraUIApp(http_cfg, http_drv, tmp_path / f"scene_{supports_scene}")
            state = json.loads(ui_get(app, "/api/state", {}).body)
            assert state["sim_scene_available"] is supports_scene
            m_resp = ui_get(app, "/api/sim-scene/manifest", {})
            p_resp = ui_get(app, "/api/sim-scene/poses", {})
            mesh_resp = ui_get(app, "/api/sim-scene/mesh/0", {})
            tex_resp = ui_get(app, "/api/sim-scene/tex/0", {})
            if supports_scene:
                assert m_resp.status == 200 and json.loads(m_resp.body)["scene_hash"] == "abc123"
                assert m_resp.headers.get("X-Sira-Observation-Id") == app.observation_id
                assert p_resp.status == 200 and json.loads(p_resp.body)["geom_ids"] == [0]
                assert p_resp.headers.get("X-Sira-Observation-Id") == app.observation_id
                assert mesh_resp.status == 200 and mesh_resp.body.startswith(b"SRSM")
                assert mesh_resp.headers["ETag"] == "etagm0"
                assert "X-Sira-Observation-Id" not in mesh_resp.headers
                not_mod = ui_get(app, "/api/sim-scene/mesh/0", {"If-None-Match": "etagm0"})
                assert not_mod.status == 304
                assert "X-Sira-Observation-Id" not in not_mod.headers
                assert tex_resp.status == 200 and tex_resp.headers["Content-Type"] == "image/jpeg"
                assert "X-Sira-Observation-Id" not in tex_resp.headers
                assert ui_get(app, "/api/sim-scene/mesh/999", {}).status == 404
            else:
                assert m_resp.status == 404
                assert p_resp.status == 404
                assert mesh_resp.status == 404
                assert tex_resp.status == 404
        finally:
            sim_server.shutdown()
            sim_server.server_close()


def test_http_reset_confirmation_contract(tmp_path):
    from dataclasses import replace

    from sira.sim_host_server import StandaloneSimHostApp, create_sim_host_server
    from sira.ui.server import ui_post

    class StatusResetDriver(FixtureHostDriver):
        def reset_scenario(self, scenario):
            super().reset_scenario(scenario)
            return {"status": "reset", "preset": str(scenario.get("preset", "default"))}

    class DisconnectedResetDriver(FixtureHostDriver):
        def reset_scenario(self, scenario):
            if not self._state:
                return super().reset_scenario(scenario)
            return {"status": "disconnected", "detail": "sim offline"}

    for expected_ok, drv_cls in ((True, StatusResetDriver), (False, DisconnectedResetDriver)):
        base_cfg = _fixture_config()
        sim_server = create_sim_host_server(StandaloneSimHostApp(drv_cls(base_cfg)), host="127.0.0.1", port=0)
        sim_port = sim_server.server_address[1]
        sim_thread = threading.Thread(target=sim_server.serve_forever, daemon=True)
        sim_thread.start()
        try:
            http_cfg = replace(
                base_cfg,
                budget=replace(base_cfg.budget, allow_sim_reset=True),
                host=replace(
                    base_cfg.host,
                    edge_base_url=f"http://127.0.0.1:{sim_port}",
                    sim_base_url=f"http://127.0.0.1:{sim_port}",
                ),
            )
            http_drv = create_host_driver("http", http_cfg)
            app = SiraUIApp(http_cfg, http_drv, tmp_path / f"reset_{expected_ok}")
            res = json.loads(ui_post(app, "/api/reset", b'{"preset":"default"}').body)
            assert res["ok"] is expected_ok
        finally:
            sim_server.shutdown()
            sim_server.server_close()
