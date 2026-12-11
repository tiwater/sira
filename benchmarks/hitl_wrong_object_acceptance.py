#!/usr/bin/env python3
"""Reproducible end-to-end HITL wrong-object pick acceptance benchmark (`evidence_source="simulator"`).

Executes the live operator intervention & closed-loop LLM compilation acceptance workflow on
`MuJoCoSO101HostDriver`:
  1. Baseline skill `v1` (which succeeds on single-object `pick_and_place_zone` for `red_cylinder`)
     is run on dual-object `pick_green_and_place_zone` (`seed=0`).
  2. When `v1` proposes `move_ee` toward `red_cylinder`, operator triggers `Take over`, receives
     explicit host stop/control confirmation, uses `Select target -> Pick up` on `green_cylinder`,
     and calls `Return control` — resuming placement automatically (`human_interventions == 1`).
  3. Live `SiraAgentEngine` compiles revised 0-LLM skill `v2` from the persisted `CorrectionRecord`
     and verifies `v2` unaided (`human_interventions == 0`, `0` online LLM calls) across:
     - `pick_green_and_place_zone` `seed=0` (original positions),
     - `pick_green_and_place_zone` `seed=1` (objects moved & swapped XY positions),
     - `pick_green_and_place_zone` `seed=2` & `seed=3` (held-out shifted & swapped positions),
     - `pick_and_place_zone` `seed=0` & `seed=1` (preserving previously correct `red_cylinder` picks).
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import time
from typing import Any

from sira.agent_engine import SiraAgentEngine
from sira.config import SceneConfig
from sira.contracts import digest
from sira.hitl import DISPOSITION_SKILL_DEFECT, HITLSessionController
from sira.mcp_protocol import McpClient, build_driver_mcp_server
from sira.mujoco_so101_driver import MuJoCoSO101HostDriver

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "benchmarks" / "receipts" / "hitl-wrong-object-pick"

BASELINE_V1_POLICY = """def pick_and_place(mcp, obj, zone, table_z):
    ox, oy = obj["world_m"][0], obj["world_m"][1]
    zx, zy = zone[0], zone[1]
    mcp.set_gripper(open_ratio=1.0)
    mcp.move_ee(x=ox, y=oy, z=table_z + 0.155, steps=80)
    mcp.move_ee(x=ox, y=oy, z=table_z + 0.052, steps=80)
    mcp.set_gripper(open_ratio=0.0)
    mcp.move_ee(x=ox, y=oy, z=table_z + 0.16, steps=80)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.16, steps=80)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.055, steps=80)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.055, steps=80)
    mcp.set_gripper(open_ratio=1.0)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.16, steps=80)
    mcp.go_home()

def run_policy(mcp, params):
    scene = mcp.get_scene_objects()
    objs = scene.get("objects") or []
    if not objs:
        return {"status": "no_objects"}
    target = objs[0]
    zone = (scene.get("zones") or {}).get("target_zone_a") or [0.38, -0.17, 1.0]
    table_z = scene.get("table_top_z_m") or 1.0
    pick_and_place(mcp, target, zone, table_z)
    return {"status": "completed", "picked": target.get("id")}
"""


def _sanitize(obj: Any) -> Any:
    """Strip any local machine paths from archived JSON artifacts per AGENTS.md."""
    if isinstance(obj, str):
        if "/tmp/" in obj or "/home/" in obj:
            return Path(obj).name
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    return obj


def main() -> int:
    cfg = SceneConfig.from_file(REPO_ROOT / "examples" / "single_cup_coffee_config.json")
    cfg_d = cfg.to_dict()
    cfg_d["budget"]["deployment_scope"] = "simulator"
    cfg_d["budget"]["allow_live_actuation"] = True
    cfg_d["budget"]["allow_sim_reset"] = True
    driver = MuJoCoSO101HostDriver(SceneConfig.from_dict(cfg_d))

    lock = threading.RLock()
    mcp_srv = build_driver_mcp_server(driver, lock)
    mcp_factory = lambda: (McpClient(transport="local", local_server=mcp_srv), "local:mujoco_so101")  # noqa: E731

    try:
        with tempfile.TemporaryDirectory(prefix="trax-hitl-exp-") as tmp:
            ws = Path(tmp)
            hitl = HITLSessionController(ws, driver_getter=lambda: driver, mcp_client_factory=mcp_factory)

            # 1. Confirm baseline v1 passes previously working red pick (`pick_and_place_zone`)
            hitl.start_job(policy_source=BASELINE_V1_POLICY, policy_id="v1_baseline", task_id="pick_and_place_zone", seed=0)
            assert hitl.wait_for_state(("completed_unassisted", "failed"), timeout_s=25.0) == "completed_unassisted"
            pre_control_res = hitl.get_state()["last_result"]

            # 2. Run baseline v1 on dual-object `pick_green_and_place_zone` (unassisted failure baseline)
            hitl.start_job(policy_source=BASELINE_V1_POLICY, policy_id="v1_baseline", task_id="pick_green_and_place_zone", seed=0)
            assert hitl.wait_for_state(("completed_unassisted", "failed"), timeout_s=25.0) == "failed"
            unassisted_v1_fail = hitl.get_state()["last_result"]

            # 3. Live HITL intervention: `Take over` -> `Select target -> Pick up` (`green_cylinder`) -> `Return control`
            hitl.start_job(
                policy_source=BASELINE_V1_POLICY,
                policy_id="v1_baseline",
                task_id="pick_green_and_place_zone",
                seed=0,
                step_delay_ms=400,
            )
            for _ in range(80):
                prop = hitl.get_state().get("pending_proposal")
                if prop and prop.get("tool") == "move_ee":
                    break
                time.sleep(0.05)

            ack = hitl.request_takeover(reason="Policy proposed move_ee toward red_cylinder instead of green_cylinder")
            assert ack["ok"] is True
            sel = hitl.select_target("green_cylinder")
            assert sel["ok"] is True
            pick = hitl.execute_selected_pick()
            assert pick["ok"] is True and pick["verified_hold"] is True
            hb = hitl.return_control(disposition=DISPOSITION_SKILL_DEFECT, operator_note="Pick green_cylinder per order")
            assert hb["ok"] is True
            assert hitl.wait_for_state(("completed_assisted", "failed"), timeout_s=25.0) == "completed_assisted"
            assisted_res = hitl.get_state()["last_result"]
            corr_rec = hitl.corrections.get(assisted_res["correction_id"])
            assert corr_rec is not None

            # 4. Real live LLM compilation from the captured HITL CorrectionRecord + unaided multi-layout replay
            engine = SiraAgentEngine(ws, mcp_factory)
            t_compile = time.monotonic()
            compile_rep = engine.compile_and_verify_from_correction_sync(
                correction_id=corr_rec.correction_id,
                verify_seeds=(0, 1, 2, 3),
                control_tasks=("pick_and_place_zone",),
            )
            compile_wall_s = round(time.monotonic() - t_compile, 3)

            iters = engine.get_state()["iterations"]
            v2_source = str(iters[-1]["source"])
            llm_meta = iters[-1].get("llm_meta") or {}
            llm_calls_used = len(engine.get_state()["llm_calls"])

            OUT_DIR.mkdir(parents=True, exist_ok=True)
            (OUT_DIR / "v1_defective_policy.py").write_text(BASELINE_V1_POLICY, encoding="utf-8")
            (OUT_DIR / "v2_revised_skill.py").write_text(v2_source.rstrip() + "\n", encoding="utf-8")
            (OUT_DIR / "correction_record.json").write_text(
                json.dumps(_sanitize(corr_rec.to_dict()), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            # Strip verbose mcp_trace from archived trial summary for compact readability
            clean_rep = dict(_sanitize(compile_rep))
            clean_rep["trials"] = [
                {k: v for k, v in t.items() if k != "mcp_trace"}
                for t in (clean_rep.get("trials") or [])
            ]
            report = {
                "experiment_id": "hitl-wrong-object-pick-so101-v1",
                "evidence_source": "simulator",
                "simulator_engine": "mujoco",
                "embodiment_id": "trax-mujoco-so101-sim",
                "hardware_approval": False,
                "compiler_model": {
                    "provider": llm_meta.get("provider"),
                    "model": llm_meta.get("model"),
                    "reasoning_effort": llm_meta.get("reasoning_effort"),
                    "llm_calls_used_offline": llm_calls_used,
                    "compile_and_verify_wall_s": compile_wall_s,
                },
                "baseline_v1": {
                    "sha256": digest(BASELINE_V1_POLICY)[:16],
                    "control_red_pick_seed0_passed": bool(pre_control_res["task_passed_unassisted"]),
                    "green_pick_seed0_unassisted_passed": bool(unassisted_v1_fail["task_passed"]),
                    "green_pick_seed0_detail": (unassisted_v1_fail.get("verify_result") or {}).get("detail"),
                },
                "hitl_intervention": {
                    "correction_id": corr_rec.correction_id,
                    "host_confirmed_takeover": True,
                    "proposed_wrong_target": (corr_rec.pre_intervention.get("proposed_call") or {}).get("inferred_target_id"),
                    "operator_selected_target": corr_rec.intervention.get("selected_target_id"),
                    "verified_hold": corr_rec.intervention.get("verified_hold"),
                    "resumption_mode": corr_rec.post_intervention.get("resumption_mode"),
                    "job_completed_once": bool(assisted_res["task_passed"]),
                    "human_interventions": int(assisted_res["human_interventions"]),
                    "regression_case_id": assisted_res["regression_case_id"],
                },
                "revised_v2_unaided_verification": clean_rep,
            }
            (OUT_DIR / "acceptance_report.json").write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            print(json.dumps({"ok": compile_rep["ok"], "resolved": compile_rep["resolved"], "trials": len(compile_rep["trials"])}, indent=2))
            return 0 if compile_rep["ok"] else 1
    finally:
        driver.close()


if __name__ == "__main__":
    raise SystemExit(main())
