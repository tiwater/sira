"""State, execution, and leaderboard skill catalog builders for `SiraUIApp`."""
from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Mapping, Sequence

from sira.autonomy import AutonomyPromotionLedger
from sira.portability import check_policy_portability
from sira.profiler import aggregate_trial_profiles
from sira.regression import RegressionSuite
from sira.release import ReleaseRegistry
from sira.workcell import pending_order

from ..journal_reader import read_optional_json
from .spatial_api import (
    driver_supports_sim_scene,
    driver_supports_sim_view,
    read_mcp_json_resource,
)

STARTER_TABLETOP_POLICY = (
    "def pick_and_place(mcp, obj, zone, table_z):\n"
    "    ox, oy = obj['world_m'][0], obj['world_m'][1]\n"
    "    zx, zy = zone[0], zone[1]\n"
    "    mcp.set_gripper(open_ratio=1.0)\n"
    "    mcp.move_ee(x=ox, y=oy, z=table_z + 0.155, steps=80)\n"
    "    mcp.move_ee(x=ox, y=oy, z=table_z + 0.052, steps=80)\n"
    "    mcp.set_gripper(open_ratio=0.0)\n"
    "    mcp.move_ee(x=ox, y=oy, z=table_z + 0.16, steps=80)\n"
    "    mcp.move_ee(x=zx, y=zy, z=table_z + 0.16, steps=80)\n"
    "    mcp.move_ee(x=zx, y=zy, z=table_z + 0.055, steps=80)\n"
    "    mcp.move_ee(x=zx, y=zy, z=table_z + 0.055, steps=80)\n"
    "    mcp.set_gripper(open_ratio=1.0)\n"
    "    mcp.move_ee(x=zx, y=zy, z=table_z + 0.16, steps=80)\n"
    "    mcp.go_home()\n\n"
    "def run_policy(mcp, params):\n"
    "    scene = mcp.get_scene_objects()\n"
    "    objs = scene.get('objects') or []\n"
    "    if not objs:\n"
    "        return {'status': 'no_objects'}\n"
    "    target = objs[0]\n"
    "    zone = (scene.get('zones') or {}).get('target_zone_a') or [0.38, -0.17, 1.0]\n"
    "    table_z = scene.get('table_top_z_m') or 1.0\n"
    "    pick_and_place(mcp, target, zone, table_z)\n"
    "    return {'status': 'completed', 'picked': target.get('id')}\n"
)


def list_executable_policies(agent_st: Mapping[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [
        {
            "id": f"skill:{sk['skill_py_path']}",
            "label": f"Skill · {sk.get('skill_name')} ({sk.get('status')})",
            "kind": "skill",
            "skill_py_path": sk["skill_py_path"],
            "task_id": sk.get("task_id") or sk.get("skill_name"),
        }
        for sk in (agent_st.get("available_skills") or [])
        if isinstance(sk, Mapping) and sk.get("skill_py_path")
    ]
    out.extend(
        {
            "id": f"iter:{it['iter_index']}",
            "label": f"Revision · {it.get('label')}",
            "kind": "iteration",
            "iter_index": it["iter_index"],
        }
        for it in reversed(list(agent_st.get("iterations") or []))
        if isinstance(it, Mapping) and (it.get("ast_check") or {}).get("compliant")
    )
    out.append(
        {
            "id": "builtin:starter_pick_first",
            "label": "Baseline · Pick first tabletop object (v1)",
            "kind": "builtin",
        }
    )
    return out


def build_execution_state(app: Any) -> dict[str, Any]:
    hitl_st = app.hitl.get_state()
    agent_st = app.get_agent_state()
    telem = read_mcp_json_resource(app, "/scene/state") or {}
    scene = telem.get("scene") if isinstance(telem.get("scene"), Mapping) else telem
    robot = telem.get("robot") if isinstance(telem.get("robot"), Mapping) else {}
    tasks = telem.get("tasks") if isinstance(telem.get("tasks"), Mapping) else {}
    task_profiles = dict(agent_st.get("task_profiles") or {})
    task_instructions = dict(agent_st.get("task_instructions") or {})
    for tid, meta in tasks.items():
        if isinstance(meta, Mapping):
            task_profiles.setdefault(str(tid), str(meta.get("label") or tid))
            task_instructions.setdefault(str(tid), str(meta.get("instruction") or ""))
    raw_objs = (scene or {}).get("objects") if isinstance(scene, Mapping) else None
    if isinstance(raw_objs, Mapping):
        objs = [
            {
                "id": str(k),
                "object_id": str(k),
                "label": str(k),
                "world_m": list(v.get("pos") or v.get("world_m") or v.get("center_world_m") or []),
            }
            for k, v in raw_objs.items()
            if isinstance(v, Mapping)
        ]
    elif isinstance(raw_objs, Sequence) and not isinstance(raw_objs, (str, bytes)):
        objs = [dict(o) for o in raw_objs if isinstance(o, Mapping)]
    else:
        objs = []
    deduced = app.hitl.deduce_current_operations(
        scene_override=scene if isinstance(scene, Mapping) else None,
        robot_override=robot if isinstance(robot, Mapping) else None,
    )
    return {
        **hitl_st,
        "pending_order": pending_order(app.workspace_dir),
        "deduced_operations": deduced,
        "scene_objects": objs,
        "scene_zones": dict((scene or {}).get("zones") or {}) if isinstance(scene, Mapping) else {},
        "scene_observability_status": str((scene or {}).get("status") or "ok") if isinstance(scene, Mapping) else "ok",
        "scene_occupied_zones": dict((scene or {}).get("occupied_zones") or {}) if isinstance(scene, Mapping) else {},
        "robot_state": dict(robot),
        "executable_policies": list_executable_policies(agent_st),
        "task_profiles": task_profiles,
        "task_instructions": task_instructions,
        "compiler_busy": bool(agent_st.get("busy")),
        "compiler_busy_detail": str(agent_st.get("busy_detail") or ""),
        "last_hitl_compile_report": agent_st.get("last_hitl_compile_report"),
    }


def start_execution_job_helper(app: Any, body: Mapping[str, Any]) -> dict[str, Any]:
    agent_st = app.get_agent_state()
    sel_id = str(body.get("policy_ref") or "builtin:starter_pick_first").strip()
    source = str(body.get("policy_source") or "").strip()
    if not source:
        if sel_id.startswith("skill:"):
            source = app.read_kb_or_archive_file(sel_id[len("skill:") :])
        elif sel_id.startswith("iter:"):
            idx = int(sel_id[len("iter:") :])
            iters = list(agent_st.get("iterations") or [])
            if 0 <= idx < len(iters):
                source = str(iters[idx].get("source") or "")
        else:
            source = STARTER_TABLETOP_POLICY
    if not source.strip():
        return {"ok": False, "status": "missing_policy", "detail": "Selected policy source is empty."}
    task_id = str(body.get("task_id") or "pick_green_and_place_zone").strip()
    task_instruction = str(body.get("task_instruction") or "").strip() or str(
        (agent_st.get("task_instructions") or {}).get(task_id) or ""
    )
    return app.hitl.start_job(
        policy_source=source,
        policy_id=sel_id,
        task_id=task_id,
        task_instruction=task_instruction,
        seed=int(body.get("seed", 0)),
        step_delay_ms=int(body.get("step_delay_ms", 450)),
        pause_before_actuation=bool(body.get("pause_before_actuation", False)),
        reset_before_run=bool(body.get("reset_before_run", True)),
    )


def build_host_state(app: Any) -> dict[str, Any]:
    cap = app.driver.discover_capabilities(allow_busy=True)
    obs = app.driver.observe_scene()
    bm = app._load_benchmark()
    p2_tput = read_optional_json(app.workspace_dir / "phase2_profile_and_throughput.json")
    if p2_tput and p2_tput.get("aggregate_profile"):
        profiler_data = p2_tput["aggregate_profile"]
    elif bm and bm.get("trials"):
        profiler_data = aggregate_trial_profiles(bm["trials"])
    else:
        profiler_data = aggregate_trial_profiles([])
    reg_path = app.workspace_dir / "regression_suite.json"
    reg_cases = [c.to_dict() for c in RegressionSuite(reg_path).cases] if reg_path.is_file() else []
    portability = {pid: check_policy_portability(pol.source) for pid, pol in app._policies.items()}
    reg_dir = app.workspace_dir / "registry"
    active_rel_id = ReleaseRegistry(reg_dir).active_version_id if (reg_dir / "registry.json").is_file() else None
    auto_path = app.workspace_dir / "autonomy_ledger.json"
    promo_gate = (
        AutonomyPromotionLedger(auto_path).check_promotion(
            policy_sha256=app._policies["active_release"].source_sha256,
            target_stage="physical_live",
        )
        if (auto_path.is_file() and active_rel_id and "active_release" in app._policies)
        else None
    )
    scr_root = app.workspace_dir / "screening"
    scr_sessions = [
        item
        for p in (sorted(scr_root.glob("*/session.json")) if scr_root.is_dir() else ())
        if (item := read_optional_json(p)) is not None
    ]
    emb_snap = app.embodiments.snapshot()
    active_emb = next((t for t in (emb_snap.get("targets") or []) if t.get("id") == emb_snap.get("active_id")), None)
    spec_obj = getattr(app, "active_workspace_spec", None)
    return {
        "observation_id": app.observation_id,
        "workspace": spec_obj.to_dict() if hasattr(spec_obj, "to_dict") else None,
        "driver": app.driver.driver_name,
        "evidence_source": app.driver.evidence_source,
        "active_embodiment": (
            {
                "id": active_emb.get("id"),
                "label": active_emb.get("label"),
                "evidence_source": active_emb.get("evidence_source"),
            }
            if isinstance(active_emb, dict)
            else None
        ),
        "active_release": active_rel_id,
        "capability_check": cap.to_dict(),
        "scene_observation": {**obs.to_dict(), "raw_snapshot": obs.raw_snapshot},
        "live_runtime": app.driver.get_live_runtime(),
        "run_state": app._snapshot_run_state(),
        "cameras": list(app.driver.list_cameras()),
        "sim_view_available": driver_supports_sim_view(app.driver),
        "sim_scene_available": driver_supports_sim_scene(app.driver),
        "policies": [p.to_meta() for p in app._policies.values()],
        "benchmark": bm,
        "workspace_summary": read_optional_json(app.workspace_dir / "summary.json"),
        "registry": read_optional_json(app.workspace_dir / "registry" / "registry.json"),
        "phase2_profiler": profiler_data,
        "regression_cases": reg_cases,
        "portability_checks": portability,
        "autonomy_physical_gate": promo_gate,
        "pending_order": pending_order(app.workspace_dir),
        "latest_shift_report": read_optional_json(app.workspace_dir / "latest_shift_report.json"),
        "screening_sessions": scr_sessions,
    }


def run_single_scenario_helper(app: Any, body: Mapping[str, Any]) -> dict[str, Any]:
    pol_id = str(body.get("policy_id") or "craft_reference")
    pol = app._policies[pol_id]
    preset = str(body.get("preset") or "default")
    slip = body.get("fault_inject_slip_xy_m") or ([0.038, -0.012] if body.get("fault_slip") else None)
    scenario = {
        "preset": preset,
        "cup_a_xy": body.get("cup_a_xy"),
        "cup_b_xy": body.get("cup_b_xy"),
        "order_id": str(body.get("order_id") or "A042"),
        "target_slot": str(body.get("target_slot") or "$SLOT_PICKUP_1"),
        "fault_inject_slip_xy_m": slip,
        "simulate_timeout": bool(body.get("simulate_timeout")),
        "expect_status": "paused_for_operator" if preset == "sim_dual_cup" else "completed",
    }
    with app._lock:
        app.driver.reset_scenario(scenario)
        return app.driver.run_policy_scenario(
            pol.source,
            command_id=f"ui-{pol.policy_id}-{time.time_ns()}",
            scenario=scenario,
        )
