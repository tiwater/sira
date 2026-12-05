"""End-to-end tests for SIRA <-> EvidenceScene v3.0 SceneStore integration on LeRobot SO-101."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("MUJOCO_GL", "egl")

from sira.config import SceneConfig
from sira.knowledge_base import ExecutableKnowledgeBase
from sira.mcp_protocol import MCPClient, build_driver_mcp_server
from sira.spatial_contract import SpatialRequirementSpec, parse_spatial_snapshot_meta

def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


HAS_MUJOCO = _has_module("mujoco")
HAS_ES_V3 = _has_module("evidencescene") and _has_module("evidencescene.spatial_runtime")


def test_twin_release_manifest_matches_distributed_meshes() -> None:
    root = Path("assets/robots/so101")
    manifest_path = Path("ui/python/sira_console/static/so101-meshes.json")
    if not manifest_path.is_file():
        manifest_path = Path("src/sira/ui/static/so101-meshes.json")
    manifest = json.loads(manifest_path.read_text())
    assert manifest == {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (root / "assets").glob("*.stl")
    }


@pytest.mark.skipif(not (HAS_MUJOCO and HAS_ES_V3), reason="Requires optional mujoco and evidencescene v3 spatial_state")
def test_so101_unified_scene_store_task_observability_revalidation_and_active_perception() -> None:
    from sira.mujoco_so101_driver import MuJoCoSO101HostDriver

    cfg = SceneConfig.from_file(Path("examples/single_cup_coffee_config.json"))
    drv = MuJoCoSO101HostDriver(cfg)
    try:
        # 1. One Spatial State, Two Interfaces: reconstruction, snapshot, and MCP scene objects share exact cursor
        recon = drv.reconstruct_scene_evidencescene()
        snap = drv.get_spatial_snapshot_dict()
        objs = drv.low_level_get_scene_objects()

        assert recon["cameras_used"] == ["front_top", "wrist"]
        assert recon["cursor"] == snap["cursor"] == objs["cursor"]
        assert snap["clock_id"] == "mujoco-time"
        assert "fixed_tabletop" in snap["entities"]
        assert "red_cylinder" in snap["entities"]
        # Measured triangulated tabletop mesh + measured solid entity primitives (no raw point soup required)
        assert recon["measured_mesh"]["ready"] is True
        assert recon["measured_mesh"]["triangle_count"] > 100
        assert recon["entities"]["red_cylinder"]["measured_primitive"]["shape"] == "cylinder"
        assert recon["entities"]["brown_block"]["measured_primitive"]["shape"] == "box"

        # Verify pure-stdlib SIRA consumer parser parses EvidenceScene v3 snapshot natively
        meta = parse_spatial_snapshot_meta(snap)
        assert meta.schema_version == 1
        assert meta.cursor is not None
        assert meta.cursor.epoch == snap["cursor"]["epoch"]
        assert meta.cursor.revision == snap["cursor"]["revision"]
        assert meta.observation_time is not None
        assert meta.observation_time.clock_id == "mujoco-time"

        # 2. Task-conditioned observability: symmetric cylinder body_grasp satisfied (rank=5), handle_grasp unsatisfied!
        body = drv.low_level_assess_spatial_requirements("red_cylinder", "body_grasp")
        assert body["status"] == "satisfied"
        assert body["observability"]["rank"] == 5
        assert all(st == "observable" for st in body["observability"]["status_by_row"])

        handle = drv.low_level_assess_spatial_requirements("red_cylinder", "handle_grasp")
        assert handle["status"] == "unsatisfied"
        assert "unobservable" in handle["observability"]["status_by_row"]

        # 3. Active perception forecast (H + B^T B) recommends a reachable wrist viewpoint to satisfy handle_grasp
        ap = drv.low_level_evaluate_wrist_viewpoints(handle["assessment_id"])
        assert ap["selected_candidate"] is not None
        assert ap["recommended_ee_xyz_m"] is not None
        assert ap["reason"] == "least_motion_wrist_viewpoint_meeting_requirements"
        assert any(c["predicted_to_meet_requirements"] for c in ap["candidates"])

        # 4. Human-in-the-loop surface target selection + revision-aware revalidation
        sel1 = drv.low_level_select_surface_target(
            entity_id="fixed_tabletop",
            target_xyz_m=[0.34, -0.09, 1.00],
            reviewer_id="operator_test",
            reason="pick_left_zone",
        )
        assert sel1["ok"] is True
        from evidencescene.spatial_state import RevisionConflict
        with pytest.raises(RevisionConflict):
            drv.low_level_select_surface_target(entity_id="fixed_tabletop", point_index=0, expected_cursor=snap["cursor"])
        assert drv.get_spatial_snapshot_dict()["cursor"] == sel1["cursor"]
        assert sel1["cursor"]["revision"] > snap["cursor"]["revision"]

        plan1 = drv.low_level_assess_spatial_requirements(task_mode="selected_point", expected_cursor=sel1["cursor"])
        assert plan1["status"] == "satisfied"
        reval_ok = drv.low_level_revalidate_spatial_requirements(plan1["assessment_id"])
        assert reval_ok["decision"] == "target_available"

        # Operator moves target -> stale plan MUST invalidate with surface_selection_changed
        sel2 = drv.low_level_select_surface_target(
            entity_id="fixed_tabletop",
            target_xyz_m=[0.34, 0.09, 1.00],
            reviewer_id="operator_test",
            reason="pick_right_zone",
        )
        assert sel2["ok"] is True
        reval_stale = drv.low_level_revalidate_spatial_requirements(plan1["assessment_id"])
        assert reval_stale["decision"] == "invalidate_plan"
        assert reval_stale["reason"] == "surface_selection_changed"

        # 5. Reset increments epoch and invalidates old assessments (resnapshot_required)
        prev_epoch = sel2["cursor"]["epoch"]
        drv.reset_scenario({"preset": "default"})
        snap_after = drv.get_spatial_snapshot_dict()
        assert snap_after["cursor"]["epoch"] == prev_epoch + 1
        reval_reset = drv.low_level_revalidate_spatial_requirements(plan1["assessment_id"])
        assert reval_reset["decision"] == "invalidate_plan"
        assert reval_reset["resnapshot_required"] is True

        # 6. MCP server exposes trax://scene/snapshot and all 4 EvidenceScene v3 tools over JSON-RPC
        server = build_driver_mcp_server(drv)
        client = MCPClient(transport="local", local_server=server)
        _, tools_resp, _ = client.rpc("tools/list", {})
        tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
        assert {
            "assess_spatial_requirements",
            "revalidate_spatial_requirements",
            "evaluate_wrist_viewpoints",
            "select_surface_target",
        }.issubset(tool_names)

        _, res_resp, _ = client.rpc("resources/read", {"uri": "trax://scene/snapshot"})
        snap_via_mcp = json.loads(res_resp["result"]["contents"][0]["text"])
        assert snap_via_mcp["schema_version"] == 1
        assert snap_via_mcp["cursor"] == snap_after["cursor"]

        # 7. Camera occlusion propagates cleanly into EvidenceScene v3.1 RGB-D ingestion (`unavailable_poses`)
        drv.apply_physical_interference(kind="occlude_camera", params={"mode": "persistent"})
        snap_occl = drv.get_spatial_snapshot_dict(refresh=True)
        assert "red_cylinder" not in snap_occl["entities"]
        assert snap_occl["unavailable_poses"]["red_cylinder"]["reason"] == "insufficient_visible_surfels"
        drv.apply_physical_interference(kind="human_clear_occlusion", params={})
        snap_cleared = drv.get_spatial_snapshot_dict(refresh=True)
        assert "red_cylinder" in snap_cleared["entities"]
    finally:
        drv.close()


def test_knowledge_base_persists_declarative_spatial_requirements(tmp_path: Path) -> None:
    kb = ExecutableKnowledgeBase(tmp_path)
    req = SpatialRequirementSpec(entity_id="red_cylinder", task_mode="body_grasp", max_age_ms=1500.0, max_stddev_m=0.008)
    res = kb.promote_verified_skill_to_main(
        embodiment_id="so101-test",
        evidence_source="simulator",
        mcp_tools_sha256="abcdef1234567890",
        task_id="pick_red",
        task_instruction="Pick the red cylinder",
        policy_source="def run_policy(mcp, params):\n    return {'status': 'done'}\n",
        verify_result={"passed": True, "detail": "ok", "metrics": {}},
        verified_seeds=(0, 1, 2),
        min_verified_seeds=3,
        spatial_requirements=(req.to_dict(),),
    )
    assert res["promoted"] is True
    meta_path = tmp_path / "knowledge" / "skills" / "so101-test" / "pick_red" / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["spatial_requirements"] == [req.to_dict()]
    skill_md = (meta_path.parent / "SKILL.md").read_text(encoding="utf-8")
    assert "spatial_requirements:" in skill_md


@pytest.mark.skipif(not (HAS_MUJOCO and HAS_ES_V3), reason="Requires optional mujoco and evidencescene v3 service")
def test_three_service_architecture_sim_host_evidencescene_and_trax_ui(tmp_path: Path) -> None:
    """Verify full 3-service separation: Sim Host -> EvidenceScene Runtime Service -> SIRA UI proxy."""
    import threading
    import urllib.request

    from evidencescene.spatial_runtime import EvidenceSceneRuntime
    from sira.evidencescene_server import EvidenceSceneHTTPApp, create_evidencescene_server
    from evidencescene.surface.mesh_codec import decode_surface_mesh_binary
    from sira.mujoco_so101_driver import MuJoCoSO101HostDriver
    from sira.sim_host_server import StandaloneSimHostApp, create_sim_host_server
    from sira.ui.server import SiraUIApp, create_ui_server

    cfg = SceneConfig.from_file(Path("examples/single_cup_coffee_config.json"))
    driver = MuJoCoSO101HostDriver(cfg)
    sim_server = create_sim_host_server(StandaloneSimHostApp(driver), host="127.0.0.1", port=0)
    sim_port = sim_server.server_address[1]
    sim_url = f"http://127.0.0.1:{sim_port}"

    es_rt = EvidenceSceneRuntime("sim_world")
    es_app = EvidenceSceneHTTPApp(es_rt, sensor_host_url=sim_url)
    es_server = create_evidencescene_server(es_app, host="127.0.0.1", port=0)
    es_port = es_server.server_address[1]
    es_url = f"http://127.0.0.1:{es_port}"

    # Wire sim_host spatial MCP tools to the standalone EvidenceScene HTTP service
    driver.set_evidencescene_url(es_url)

    ui_app = SiraUIApp(cfg, driver, tmp_path / "ws", evidencescene_url=es_url)
    ui_server = create_ui_server(ui_app, host="127.0.0.1", port=0)
    ui_port = ui_server.server_address[1]
    ui_url = f"http://127.0.0.1:{ui_port}"

    threads = [
        threading.Thread(target=s.serve_forever, daemon=True)
        for s in (sim_server, es_server, ui_server)
    ]
    for t in threads:
        t.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        # 1. SIRA serves its own renderer and assets under the existing embed URL
        with opener.open(f"{ui_url}/trax/evidencescene/viewer", timeout=5) as r:
            assert r.status == 200
            assert "EvidenceScene v3" in r.read().decode("utf-8")

        for asset in ("viewer.js", "estm_decoder.js", "viewer.css"):
            with opener.open(f"{ui_url}/trax/evidencescene/static/{asset}", timeout=5) as r:
                assert r.status == 200 and r.read()

        # 2. EvidenceScene pulls raw calibrated RGB-D from Sim Host and serves unified SpatialSnapshot + ESTM binary mesh
        with opener.open(f"{ui_url}/trax/evidencescene/v1/snapshot?refresh=1", timeout=12) as r:
            snap_human = json.loads(r.read().decode("utf-8"))
        assert snap_human["schema_version"] == 1
        assert snap_human["surfaces"]["tabletop"]["ready"] is True
        assert snap_human["surfaces"]["tabletop"]["triangle_count"] > 100

        with opener.open(f"{ui_url}/trax/evidencescene/v1/surfaces/tabletop.estm", timeout=5) as r:
            decoded_mesh = decode_surface_mesh_binary(r.read())
        assert decoded_mesh["ready"] is True
        assert decoded_mesh["cursor"] == snap_human["cursor"]

        # 3. Authoritative robot kinematics (19 visual meshes, zero frontend FK) + STL assets load 200 OK
        with opener.open(f"{ui_url}/trax/evidencescene/v1/robot/kinematics", timeout=5) as r:
            kin = json.loads(r.read().decode("utf-8"))
        assert kin["available"] is True
        assert len(kin["meshes"]) == 19
        sample_asset = kin["meshes"][0]["asset_path"]
        with opener.open(f"{ui_url}/trax/evidencescene/v1/robot/assets/{sample_asset}", timeout=5) as r:
            assert r.status == 200
            assert len(r.read()) > 500

        # 4. Human selection committed on EvidenceScene viewer is immediately visible via SIRA host MCP snapshot (same cursor!)
        req = urllib.request.Request(
            f"{ui_url}/trax/evidencescene/v1/select_surface",
            data=json.dumps({"entity_id": "fixed_tabletop", "target_xyz_m": [0.34, -0.08, 1.0]}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with opener.open(req, timeout=5) as r:
            sel = json.loads(r.read().decode("utf-8"))
        assert sel["ok"] is True

        snap_machine = driver.get_spatial_snapshot_dict(refresh=False)
        assert snap_machine["cursor"] == sel["cursor"]
        assert snap_machine["selected_surface_target"]["entity_id"] == "fixed_tabletop"
    finally:
        ui_server.shutdown(); ui_server.server_close()
        es_server.shutdown(); es_server.server_close()
        sim_server.shutdown(); sim_server.server_close()
        ui_app.close()
        driver.close()
