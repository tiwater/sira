"""Unit, provenance, crash-reconciliation, and `workspace/robots.json` tests for `RemoteMcpHostDriver`."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from typing import Any
from urllib.parse import urlparse

from sira.config import (
    CapabilityRequirementConfig,
    HostConnectionConfig,
    ObjectBindingConfig,
    SceneConfig,
)
from sira.embodiments import EmbodimentManager
from sira.host_driver import FixtureHostDriver, create_host_driver, list_host_drivers
from sira.journal import Journal
from sira.remote_mcp_driver import RemoteMcpHostDriver
from sira.zenoh_mcp_driver import (
    ZenohBusHub,
    ZenohMcpHostDriver,
    decode_compressed_image,
    decode_joint_state,
    decode_std_string,
    encode_compressed_image,
    encode_joint_state,
    encode_std_string,
)


class _MockRemoteMcpState:
    def __init__(self, *, evidence_source: str = "fixture") -> None:
        self.evidence_source = evidence_source
        self.command_status: dict[str, str] = {}
        self.triggered_commands: list[str] = []


def _start_mock_remote_gateway(state: _MockRemoteMcpState) -> tuple[ThreadingHTTPServer, str]:
    tools = [
        {
            "name": "get_scene_objects",
            "description": "Read scene",
            "inputSchema": {"type": "object", "properties": {}},
            "annotations": {"readOnlyHint": True, "idempotentHint": True},
        },
        {
            "name": "activate_station",
            "description": "Non-idempotent station cycle",
            "inputSchema": {"type": "object", "properties": {"command_id": {"type": "string"}}, "required": ["command_id"]},
            "annotations": {"readOnlyHint": False, "idempotentHint": False, "destructiveHint": True},
        },
        {
            "name": "query_command_status",
            "description": "Query command ledger",
            "inputSchema": {"type": "object", "properties": {"command_id": {"type": "string"}}, "required": ["command_id"]},
            "annotations": {"readOnlyHint": True, "idempotentHint": True},
        },
    ]

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            p = urlparse(self.path).path
            if p == "/robots/arm_a/capabilities":
                self._json(
                    200,
                    {
                        "status": "ready",
                        "evidence_source": state.evidence_source,
                        "execution_authority": "ros2-zenoh-arm_a",
                        "perception_owner": "evidencescene-zenoh-subscriber",
                        "allowed_methods": [t["name"] for t in tools],
                        "cameras": ["overhead", "wrist"],
                    },
                )
            elif p == "/robots/arm_a/scene":
                self._json(
                    200,
                    {
                        "status": "ok",
                        "control_ready": True,
                        "age_s": 0.04,
                        "evidence_source": state.evidence_source,
                        "objects": [{"id": "cube_1", "appearance": "yellow_block", "world_m": [0.26, 0.02, 0.80]}],
                        "zones": {"target_zone_a": [0.28, -0.10, 0.78]},
                        "live_runtime": {"robot_id": "arm_a", "step_seq": 12},
                    },
                )
            elif p == "/robots/arm_a/cameras/overhead.jpg":
                jpg = b"\xff\xd8\xff\xd9"
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
            elif p == "/robots/arm_a/assets/robot/assets/link.stl":
                stl = b"solid link\nendsolid link\n"
                self.send_response(200)
                self.send_header("Content-Type", "model/stl")
                self.send_header("ETag", '"abc123"')
                self.send_header("Content-Length", str(len(stl)))
                self.end_headers()
                self.wfile.write(stl)
            elif p == "/robots/arm_a/v1/snapshot":
                self._json(
                    200,
                    {
                        "schema_version": "evidencescene.spatial_snapshot.v1",
                        "cursor": {"scene_id": "zenoh-arm_a", "epoch": 1, "revision": 3},
                        "evidence_source": state.evidence_source,
                        "entities": {"cube_1": {"world_m": [0.26, 0.02, 0.80]}},
                    },
                )
            else:
                self._json(404, {"error": p})

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
            req_id = body.get("id")
            method = body.get("method")
            params = body.get("params") or {}
            if method == "tools/list":
                self._json(200, {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools}})
            elif method == "tools/call":
                tname = params.get("name")
                targs = params.get("arguments") or {}
                if tname == "get_scene_objects":
                    res = {"status": "ok", "control_ready": True, "objects": [{"id": "cube_1"}]}
                elif tname == "activate_station":
                    cid = str(targs["command_id"])
                    state.triggered_commands.append(cid)
                    rcpt = state.command_status.get(cid, "done")
                    res = {"ok": True, "receipt": rcpt, "command_id": cid}
                elif tname == "query_command_status":
                    cid = str(targs["command_id"])
                    rcpt = state.command_status.get(cid, "unknown")
                    res = {"ok": True, "receipt": rcpt, "command_id": cid}
                else:
                    res = {"ok": False, "status": "unknown_tool"}
                self._json(
                    200,
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"content": [{"type": "text", "text": json.dumps(res)}], "structuredContent": res},
                    },
                )
            else:
                self._json(200, {"jsonrpc": "2.0", "id": req_id, "result": {}})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/robots/arm_a"


def _cfg() -> SceneConfig:
    return SceneConfig(
        scene_id="remote-mcp-test",
        task_name="tabletop_pick_place",
        host=HostConnectionConfig(edge_base_url="http://127.0.0.1:8080"),
        objects=(ObjectBindingConfig(name="obj", semantic_classes=("yellow_block",)),),
        capabilities=CapabilityRequirementConfig(
            required_methods=("get_scene_objects",),
            non_idempotent_methods=("activate_station",),
        ),
    )


def test_remote_mcp_registry_offline_fallback_and_provenance() -> None:
    cfg = _cfg()
    assert "remote_mcp" in list_host_drivers()
    offline_drv = create_host_driver("remote_mcp", cfg)
    assert offline_drv.driver_name == "remote_mcp"
    assert offline_drv.evidence_source == "fixture"
    assert offline_drv.discover_capabilities().status == "disconnected"

    st_fix = _MockRemoteMcpState(evidence_source="fixture")
    srv1, url1 = _start_mock_remote_gateway(st_fix)
    try:
        drv_fix = RemoteMcpHostDriver(cfg, base_url=url1)
        assert drv_fix.evidence_source == "fixture"
        assert drv_fix.list_cameras() == ("overhead", "wrist")
        assert drv_fix.fetch_camera_image("overhead") == (b"\xff\xd8\xff\xd9", "image/jpeg")
        assert drv_fix.resolve_robot_asset("../secret") is None
        asset = drv_fix.resolve_robot_asset("assets/link.stl")
        assert asset is not None and asset[1] == "model/stl"
    finally:
        srv1.shutdown()
        srv1.server_close()

    st_phys = _MockRemoteMcpState(evidence_source="physical_robot")
    srv2, url2 = _start_mock_remote_gateway(st_phys)
    try:
        drv_phys = RemoteMcpHostDriver(cfg, base_url=url2)
        assert drv_phys.evidence_source == "physical_robot"
        rt = drv_phys.get_live_runtime()
        assert rt["hardware_approval"] is False
        assert drv_phys.reset_scenario({})["status"] == "physical_manual_staging_required"
    finally:
        srv2.shutdown()
        srv2.server_close()


def test_remote_mcp_policy_execution_and_crash_reconciliation(tmp_path: Path) -> None:
    st = _MockRemoteMcpState(evidence_source="fixture")
    st.command_status["cmd_reconcile_done"] = "done"
    srv, url = _start_mock_remote_gateway(st)
    try:
        drv = RemoteMcpHostDriver(_cfg(), base_url=url)
        bad_res = drv.run_policy_scenario("import os\ndef run_policy(mcp, p): return {}\n", command_id="c_bad", scenario={})
        assert bad_res["status"] == "failed"
        assert bad_res["detail"] == "ast_sandbox_violation"

        good_src = (
            "def run_policy(mcp, params):\n"
            "    obs = mcp.get_scene_objects()\n"
            "    r = mcp.activate_station(command_id='cmd_1')\n"
            "    return {'obs_count': len(obs['objects']), 'rcpt': r['receipt']}\n"
        )
        good_res = drv.run_policy_scenario(good_src, command_id="c_ok", scenario={})
        assert good_res["status"] == "completed"
        assert good_res["non_idempotent_counts"] == {"activate_station": 1}
        assert good_res["policy_return"] == {"obs_count": 1, "rcpt": "done"}

        with Journal(tmp_path / "j.sqlite") as journal:
            journal.claim("cmd_reconcile_done", {"tool": "activate_station"})
            rec_done = drv.reconcile_command("cmd_reconcile_done", journal=journal)
            assert rec_done.status == "reconciled_done"

            journal.claim("cmd_missing", {"tool": "activate_station"})
            rec_unk = drv.reconcile_command("cmd_missing", journal=journal)
            assert rec_unk.status == "still_unknown"
    finally:
        srv.shutdown()
        srv.server_close()


def test_workspace_robots_json_embodiment_discovery_and_hot_switch(tmp_path: Path) -> None:
    st = _MockRemoteMcpState(evidence_source="physical_robot")
    srv, url = _start_mock_remote_gateway(st)
    try:
        (tmp_path / "robots.json").write_text(
            json.dumps(
                {
                    "robots": [
                        {
                            "id": "office_arm",
                            "label": "Office Arm (ROS 2 + Zenoh)",
                            "driver": "remote_mcp",
                            "base_url": url,
                            "evidencescene_url": url,
                            "domain": "physical",
                            "evidence_source": "physical_robot",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        cfg = _cfg()
        mgr = EmbodimentManager(cfg, FixtureHostDriver(cfg), tmp_path)
        target_ids = [t["id"] for t in mgr.list_targets()]
        assert "office_arm" in target_ids

        switched_drv, meta = mgr.switch(target_id="office_arm")
        assert switched_drv.driver_name == "remote_mcp"
        assert switched_drv.evidence_source == "physical_robot"
        assert meta["domain"] == "physical"
    finally:
        srv.shutdown()
        srv.server_close()


def test_zenoh_mcp_driver_cdr_and_in_process_mcp_encapsulation() -> None:
    import time
    from sira.mcp_protocol import McpClient, build_driver_mcp_server

    assert decode_std_string(encode_std_string('{"ok":true}')) == '{"ok":true}'
    img = decode_compressed_image(
        encode_compressed_image(sec=10, nanosec=20, frame_id="cam", fmt="jpeg", data=b"\xff\xd8\xff\xd9")
    )
    assert img.data == b"\xff\xd8\xff\xd9"
    js = decode_joint_state(
        encode_joint_state(sec=1, nanosec=2, frame_id="base", name=["j1", "j2"], position=[0.1, -0.2], effort=[3.0, 4.0])
    )
    assert js.name == ("j1", "j2")

    hub = ZenohBusHub(None, with_perception=False)
    rb = hub.robot("mock_ros2_arm")
    rb.manifest = {
        "robot_id": "mock_ros2_arm",
        "robot_model": "generic_6dof",
        "physical_hardware_verified": False,
        "urdf_xml": "<robot name='mock_ros2_arm'/>",
        "capabilities": [
            {
                "name": "get_robot_state",
                "description": "Read state",
                "input_schema": {"type": "object", "properties": {}},
                "safety": {"read_only": True, "idempotent": True, "initial_observation": True},
            },
            {
                "name": "activate_station",
                "description": "Non-idempotent trigger",
                "input_schema": {"type": "object", "properties": {"command_id": {"type": "string"}}},
                "safety": {"read_only": False, "idempotent": False, "destructive": True, "requires_reconciliation": True},
            },
        ],
    }
    rb.manifest_ts = time.time()
    rb.kinematics = {"available": True, "estop_cleared": True, "ee_pos_m": [0.24, 0.0, 0.85], "meshes": []}
    rb.kinematics_ts = time.time()

    drv = ZenohMcpHostDriver(_cfg(), robot_id="mock_ros2_arm", hub=hub)
    assert drv.evidence_source == "fixture"
    cap = drv.discover_capabilities()
    assert cap.status == "ready"
    assert cap.discovered is not None
    assert "activate_station" in cap.discovered.allowed_methods

    mcp_srv = build_driver_mcp_server(drv, threading.RLock())
    client = McpClient(transport="local", local_server=mcp_srv)
    _, tools_resp, _ = client.rpc("tools/list", {})
    tools = {t["name"]: t for t in tools_resp["result"]["tools"]}
    assert tools["activate_station"]["annotations"]["idempotentHint"] is False
    assert tools["activate_station"]["annotations"]["traxReconciliationRequired"] is True

    code, raw_kin, _, _ = drv.handle_evidencescene_request("GET", "/v1/robot/kinematics")
    assert code == 200
    assert json.loads(raw_kin.decode("utf-8"))["ee_pos_m"] == [0.24, 0.0, 0.85]
