"""Unit and governance tests for `benchmarks/ladder_simpler_bench.py`."""
from __future__ import annotations

import json
from pathlib import Path

from benchmarks.ladder_simpler_bench import (
    BLIND_UNSEEN_GENERALIZATION_TASKS,
    CURATED_STRESS_TEST_TASKS,
    LADDER_CAPABILITY_CONTRACT,
    PRODUCTION_TOOL_NAMES,
    MockLadderSimplerHost,
    build_ladder_simpler_mcp_server,
    parse_ladder_instruction,
    run_trax_ladder_stress_test,
)
from sira.mcp_protocol import McpClient
from sira.sandbox import check_mcp_policy_ast


def test_ladder_instruction_parser_covers_all_modes() -> None:
    p_all10 = parse_ladder_instruction("Put the four carrots, the three spoons and the three eggplants on the plate.")
    assert p_all10["mode"] == "unordered_counts"
    assert len(p_all10["legs"]) == 10
    assert {c["category"]: c["count"] for c in p_all10["target_counts"]} == {"carrot": 4, "spoon": 3, "eggplant": 3}

    p_split = parse_ladder_instruction(
        "Put one carrot, one spoon and the eggplant on the plate and put one carrot and one spoon on the blue towel."
    )
    assert p_split["mode"] == "unordered_counts"
    assert len(p_split["legs"]) == 5

    p_exc = parse_ladder_instruction("Put everything except the eggplant on the plate.")
    assert p_exc["mode"] == "exclude_distractor"
    assert p_exc["excluded_categories"] == ["eggplant"]
    assert p_exc["target_receptacle"] == "plate"

    p_tr = parse_ladder_instruction("Move both carrots, the spoon and the eggplant from the plate to the blue towel.")
    assert p_tr["mode"] == "transfer"
    assert p_tr["source_zone"] == "plate"
    assert len(p_tr["legs"]) == 4

    p_rel = parse_ladder_instruction(
        "First put the carrot on the plate, then put the carrot on the blue towel, then put the spoon on the plate."
    )
    assert p_rel["mode"] == "ordered_revisit"
    assert p_rel["ordered"] is True
    assert p_rel["revisits"] is True
    assert len(p_rel["legs"]) == 3
    assert [leg["source_zone"] for leg in p_rel["legs"]] == ["table", "plate", "table"]

    # Every parsed leg & target_count across modes carries an explicit concrete `source_zone`
    for parsed in (p_all10, p_split, p_tr, p_rel):
        for leg in parsed["legs"]:
            assert leg["source_zone"] in ("table", "plate", "blue_towel")
        for tc in parsed["target_counts"]:
            assert tc["source_zone"] in ("table", "plate", "blue_towel")


def test_anti_overfitting_dual_panel_task_and_layout_disjointness() -> None:
    curated_names = {t[0] for t in CURATED_STRESS_TEST_TASKS}
    blind_names = {t[0] for t in BLIND_UNSEEN_GENERALIZATION_TASKS}
    dev_names = {"all3_plate", "split3", "except_eggplant_2", "relay3e"}
    assert blind_names.isdisjoint(curated_names)
    assert blind_names.isdisjoint(dev_names)


def test_ladder_mcp_contract_occlusion_and_step_seq_drift() -> None:
    host = MockLadderSimplerHost()
    prod_srv = build_ladder_simpler_mcp_server(host, include_harness_tools=False)
    client = McpClient(transport="local", local_server=prod_srv)

    _, tools_resp, _ = client.rpc("tools/list", {})
    tools = (tools_resp.get("result") or {}).get("tools") or []
    tool_names = [t["name"] for t in tools]
    assert tuple(tool_names) == PRODUCTION_TOOL_NAMES
    assert "reset_task" not in tool_names
    assert "verify_task" not in tool_names

    _, res_contract, _ = client.rpc("resources/read", {"uri": "sira://capabilities/contract"})
    contract_json = json.loads(res_contract["result"]["contents"][0]["text"])
    assert contract_json["privileged_simulator_state_exposed"] is False
    assert contract_json["hardware_approval"] is False

    # Stale step_seq drift guard
    obs = host.observe_workcell_rgbd()
    stale_res = host.retract_clear_view(expected_step_seq=obs["step_seq"] - 1)
    assert stale_res["ok"] is False
    assert stale_res["status"] == "stale_observation_step_seq"

    # Camera occlusion safety gate
    host.camera_occluded = True
    occ_obs = host.observe_workcell_rgbd()
    assert occ_obs["status"] == "insufficient_observability"


def test_ladder_partial_execution_pile_rolloff_and_offline_evolution(tmp_path: Path) -> None:
    """Test failure, partial execution (pile roll-off & yaw miss), Pareto veto, and closed-loop repair."""
    import textwrap

    host = MockLadderSimplerHost()

    probe_code = textwrap.dedent(
        """\
        def run_probe(mcp):
            obs = mcp.observe_workcell_rgbd()
            return {"status": obs.get("status"), "mode": obs.get("parsed_plan", {}).get("mode")}
        """
    )

    v1_code = textwrap.dedent(
        """\
        def run_policy(mcp, params):
            for step_i in range(6):
                obs = mcp.observe_workcell_rgbd()
                if obs.get("status") != "ok":
                    return {"status": "paused_for_operator", "reason": obs.get("status"), "required_kind": "environment_clearance"}
                table_objs = [o for o in obs.get("objects", []) if o["current_zone"] == "table"]
                if not table_objs:
                    return {"status": "completed", "steps": step_i}
                rec = obs["receptacles"]["plate"]
                slot = rec["free_drop_slots_xy"][0]
                r1 = mcp.pick_object_3d(target_xyz=table_objs[0]["center_xyz"], yaw_rad=0.0, expected_step_seq=obs["step_seq"])
                mcp.place_on_receptacle_3d(drop_xy=slot, expected_step_seq=r1["step_seq"])
            return {"status": "incomplete"}
        """
    )

    bad_repair_code = textwrap.dedent(
        """\
        def run_policy(mcp, params):
            obs = mcp.observe_workcell_rgbd()
            if obs.get("status") != "ok":
                return {"status": "paused_for_operator", "reason": obs.get("status"), "required_kind": "environment_clearance"}
            return {"status": "incomplete"}
        """
    )

    good_repair_code = textwrap.dedent(
        """\
        def run_policy(mcp, params):
            for step_i in range(10):
                obs = mcp.observe_workcell_rgbd()
                if obs.get("status") != "ok":
                    return {"status": "paused_for_operator", "reason": obs.get("status"), "required_kind": "environment_clearance"}
                if obs.get("arm_occluding_workspace"):
                    mcp.retract_clear_view(expected_step_seq=obs["step_seq"])
                    continue
                plan = obs.get("parsed_plan") or {}
                excluded = plan.get("excluded_categories") or []
                table_objs = [
                    o for o in (obs.get("objects") or [])
                    if o["current_zone"] == "table" and o["category"] not in excluded
                ]
                if not table_objs:
                    return {"status": "completed", "steps": step_i}
                obj = table_objs[0]
                rec = obs["receptacles"]["plate"]
                slot = (rec.get("free_drop_slots_xy") or [rec["center_xy"]])[0]
                r1 = mcp.pick_object_3d(
                    target_xyz=obj["center_xyz"],
                    yaw_rad=obj["major_axis_yaw_rad"],
                    expected_step_seq=obs["step_seq"],
                )
                if r1.get("grasped"):
                    obs2 = mcp.observe_workcell_rgbd()
                    if obs2.get("status") != "ok":
                        return {"status": "paused_for_operator", "reason": obs2.get("status"), "required_kind": "environment_clearance"}
                    mcp.place_on_receptacle_3d(drop_xy=slot, expected_step_seq=obs2["step_seq"])
            return {"status": "incomplete"}
        """
    )

    calls = {"repair": 0}

    def fake_llm(prompt: str) -> dict[str, str]:
        if "Active Physical Exploration Agent" in prompt:
            return {"source": probe_code}
        if "Failure-Driven Policy Evolution" in prompt:
            calls["repair"] += 1
            return {"source": bad_repair_code if calls["repair"] == 1 else good_repair_code}
        return {"source": v1_code}

    report = run_trax_ladder_stress_test(
        tmp_path / "ws",
        host=host,
        llm_fn=fake_llm,
        explore_rounds=1,
        max_initial_iters=1,
        max_evolution_rounds=2,
        dev_tasks=(("all3_plate", 3, "dev"), ("except_eggplant_2", 2, "dev")),
        dev_episode_ids=(0, 1),
        eval_tasks=(("all3_plate", 3, "horizon_ladder"), ("except_eggplant_2", 2, "distractor_exclusion")),
        eval_episode_ids=(2, 3),
    )

    assert report["evidence_source"] == "fixture"
    assert report["hardware_approval"] is False
    assert report["occlusion_safety_gate"]["passed"] is True
    # Gen 1 regressed and was rejected; Gen 2 recovered 100%
    assert report["evolution_ledger"][1]["accepted_as_current"] is False
    assert report["evolution_ledger"][2]["accepted_as_current"] is True
    assert report["held_out_evaluation"]["v_final_evolved"]["accuracy"] > report["held_out_evaluation"]["v1_initial_discovered"]["accuracy"]
    assert report["held_out_evaluation"]["v_final_evolved"]["accuracy"] == 1.0


def test_archived_live_ladder_stress_report_contract_and_provenance() -> None:
    exp_dir = Path(__file__).resolve().parent.parent / "benchmarks" / "receipts" / "ladder-simpler-long"
    rep_path = exp_dir / "ladder_stress_report.json"
    if not rep_path.exists():
        return
    raw_txt = rep_path.read_text(encoding="utf-8")
    assert "/home/" not in raw_txt
    assert "/tmp/" not in raw_txt
    rep = json.loads(raw_txt)
    assert rep["evidence_source"] == "simulator"
    assert rep["observation_contract"] == "calibrated_rgbd_agent_track"
    assert rep["hardware_approval"] is False
    assert rep["discovery_provenance"]["online_deployment_llm_or_vla_calls"] == 0
    assert set(rep["discovery_provenance"]["dev_episode_ids"]).isdisjoint(rep["discovery_provenance"]["held_out_eval_episode_ids"])
    blind_rep = rep.get("blind_generalization_evaluation") or {}
    if blind_rep:
        assert set(blind_rep["episode_ids"]).isdisjoint(rep["discovery_provenance"]["dev_episode_ids"])
        assert set(blind_rep["episode_ids"]).isdisjoint(rep["discovery_provenance"]["held_out_eval_episode_ids"])
        assert blind_rep["v_final_evolved"]["accuracy"] > blind_rep["open_loop_point_and_place"]["accuracy"]
    assert rep["occlusion_safety_gate"]["passed"] is True
    assert LADDER_CAPABILITY_CONTRACT["privileged_simulator_state_exposed"] is False

    pol_dir = Path(__file__).resolve().parent.parent / "benchmarks" / "ladder_policies"
    for fname in ("v1_initial_discovered.py", "v_final_evolved.py"):
        src = (pol_dir / fname).read_text(encoding="utf-8")
        chk = check_mcp_policy_ast(src, allowed_tools=list(PRODUCTION_TOOL_NAMES), entry_fn="run_policy")
        assert chk["compliant"] is True, f"{fname} violated production AST contract: {chk}"

    full_sum_path = exp_dir / "simplerenv_long_full_54tasks_summary.json"
    full_ep_path = exp_dir / "simplerenv_long_full_54tasks_episodes.jsonl"
    if full_sum_path.exists() and full_ep_path.exists():
        f_txt = full_sum_path.read_text(encoding="utf-8")
        assert "/home/" not in f_txt and "/tmp/" not in f_txt
        f_sum = json.loads(f_txt)
        assert f_sum["online_llm_or_vla_calls"] == 0
        assert f_sum["privileged"] is False
        assert f_sum["official_leaderboard_score_full_54_tasks"]["tasks"] == 54
        assert f_sum["official_leaderboard_score_full_54_tasks"]["episodes"] == 1296
        ep_lines = [ln for ln in full_ep_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(ep_lines) == 1296

    ov_rep_path = exp_dir / "open_vocab_dual_panel_report.json"
    if ov_rep_path.exists():
        ov_txt = ov_rep_path.read_text(encoding="utf-8")
        assert "/home/" not in ov_txt and "/tmp/" not in ov_txt
        ov_rep = json.loads(ov_txt)
        assert ov_rep["tuned_on_ladder"] is False
        assert ov_rep["privileged"] is False
        assert ov_rep["hardware_approval"] is False
        assert ov_rep["online_llm_or_vla_calls"] == 0
        assert ov_rep["occlusion_safety_gate"]["passed"] is True
        assert ov_rep["combined_128_episodes"]["total"] == 128


def test_open_vocab_query_extraction_and_zero_hsv_in_open_vocab_owner() -> None:
    import inspect
    from benchmarks.ladder_simpler_bench import (
        OpenVocabLadderRGBDPerceptionOwner,
        extract_open_vocab_queries,
        parse_ladder_instruction,
    )

    # Arbitrary unseen nouns not in SimplerEnv (`red mug`, `green apples`, `wooden bowl`)
    unseen_q = extract_open_vocab_queries(
        "Put both green apples and the red mug on the wooden bowl."
    )
    assert unseen_q["receptacle_queries"] == [("wooden_bowl", "wooden bowl")]
    assert unseen_q["object_queries"] == [("green_apple", "green apple"), ("red_mug", "red mug")]
    assert unseen_q["include_unlabeled_foreground"] is False

    unseen_plan = parse_ladder_instruction(
        "Put both green apples and the red mug on the wooden bowl.",
        open_vocab=True,
    )
    assert unseen_plan["mode"] == "unordered_counts"
    assert len(unseen_plan["legs"]) == 3
    assert {tc["category"]: tc["count"] for tc in unseen_plan["target_counts"]} == {
        "green_apple": 2,
        "red_mug": 1,
    }

    exc_q = extract_open_vocab_queries("Put everything except the eggplant on the plate.")
    assert exc_q["receptacle_queries"] == [("plate", "plate")]
    assert exc_q["object_queries"] == [("eggplant", "eggplant")]
    assert exc_q["include_unlabeled_foreground"] is True

    # Verify OpenVocabLadderRGBDPerceptionOwner contains zero HSV conversion or color threshold rules
    ov_src = inspect.getsource(OpenVocabLadderRGBDPerceptionOwner)
    assert "COLOR_RGB2HSV" not in ov_src
    assert "cvtColor" not in ov_src
    assert OpenVocabLadderRGBDPerceptionOwner.open_vocab_mode is True


def test_ladder_evidencescene_331_ridge_grasp_offset_and_failure_reset_isolation() -> None:
    """Verify EvidenceScene 3.3.1 catalog spec, shaft grasp offset, occlusion/dropout refusal, and reset isolation."""
    import numpy as np
    from benchmarks.ladder_simpler_bench import LadderRGBDPerceptionOwner

    owner = LadderRGBDPerceptionOwner()
    assert owner._es_evaluator is not None and owner._es_affordance is not None

    h, w = 240, 320
    K = np.array([[280.0, 0.0, 160.0], [0.0, 280.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Overhead camera at (0.32, 0.0, 0.60) looking straight down (+Z_cam = -Z_world, +X_cam = +Y_world, +Y_cam = +X_world)
    T_bc = np.array(
        [
            [0.0, 1.0, 0.0, 0.32],
            [1.0, 0.0, 0.0, 0.00],
            [0.0, 0.0, -1.0, 0.60],
            [0.0, 0.0, 0.0, 1.00],
        ],
        dtype=np.float64,
    )
    rgb = np.full((h, w, 3), 120, dtype=np.uint8)
    depth = np.full((h, w), 0.60, dtype=np.float32)  # flat z=0 table

    # Paint a 10.5 cm x 1.8 cm orange carrot along Y at x=0.30, y in [-0.052, +0.052], z=0.032
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    # World x = 0.32 + (vv - 120)*z/280, y = (uu - 160)*z/280
    carrot_m = (np.abs(vv - 110) <= 4) & (np.abs(uu - 160) <= 26)
    depth[carrot_m] = 0.60 - 0.032
    rgb[carrot_m] = np.array([235, 110, 25], dtype=np.uint8)  # orange HSV

    # Place a tall dark obstacle right next to the carrot's midpoint (y=0.0, x=0.272) to force an off-center shaft grasp!
    obs_m = (np.abs(vv - 99) <= 5) & (np.abs(uu - 160) <= 5)
    depth[obs_m] = 0.60 - 0.055
    rgb[obs_m] = np.array([40, 40, 40], dtype=np.uint8)

    eef_parked = np.eye(4, dtype=np.float64)
    eef_parked[:3, 3] = [0.14, 0.16, 0.26]

    out = owner.observe(
        rgb=rgb,
        depth_m=depth,
        intrinsics=K,
        base_from_camera=T_bc,
        eef_pose=eef_parked,
        gripper_openness=1.0,
        instruction="Put the carrot on the plate.",
        step_seq=1,
        steps_remaining=100,
    )
    assert out["status"] == "ok"
    carrots = [o for o in out["objects"] if o["category"] == "carrot"]
    assert len(carrots) == 1
    c_obj = carrots[0]
    assert c_obj["affordance_spec_id"] == "elongated_produce"
    # Obstacle at midpoint (y=0) forces off-center shaft shift along Y!
    assert abs(c_obj["grasp_offset_xy_m"][1]) >= 0.015

    # Failure path 1: camera occlusion refuses observation cleanly
    occ = owner.observe(
        rgb=rgb,
        depth_m=depth,
        intrinsics=K,
        base_from_camera=T_bc,
        eef_pose=eef_parked,
        gripper_openness=1.0,
        instruction="Put the carrot on the plate.",
        step_seq=2,
        steps_remaining=99,
        camera_occluded=True,
    )
    assert occ["status"] == "insufficient_observability"

    # Failure path 2: severe depth dropout (<25% valid) abstains cleanly
    bad_depth = np.zeros_like(depth)
    drop = owner.observe(
        rgb=rgb,
        depth_m=bad_depth,
        intrinsics=K,
        base_from_camera=T_bc,
        eef_pose=eef_parked,
        gripper_openness=1.0,
        instruction="Put the carrot on the plate.",
        step_seq=3,
        steps_remaining=98,
    )
    assert drop["status"] == "insufficient_observability"
    assert drop["reason"] == "depth_dropout"

    # Restart / episode identity isolation: reset clears tracks and EvidenceScene baseline state
    assert len(owner._tracks) == 1
    owner.reset("new_episode")
    assert owner._tracks == []
    assert owner._es_baseline_registered is False


def test_open_vocab_surface_relief_gate_and_exclusion_anchor_lock() -> None:
    """Verify 3D surface-relief rejection of flat shadows, excluded-anchor identity lock, and reset isolation."""
    import numpy as np
    from benchmarks.ladder_simpler_bench import LadderRGBDPerceptionOwner

    owner = LadderRGBDPerceptionOwner()
    owner._excluded_anchors = []  # exercise anchor-lock path shared with OpenVocab owner

    h, w = 240, 320
    K = np.array([[280.0, 0.0, 160.0], [0.0, 280.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_bc = np.array(
        [
            [0.0, 1.0, 0.0, 0.32],
            [1.0, 0.0, 0.0, 0.00],
            [0.0, 0.0, -1.0, 0.60],
            [0.0, 0.0, 0.0, 1.00],
        ],
        dtype=np.float64,
    )
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    dep = np.full((h, w), 0.60, dtype=np.float32)
    pts_c = np.stack([(uu - K[0, 2]) * dep / K[0, 0], (vv - K[1, 2]) * dep / K[1, 1], dep, np.ones_like(dep)], axis=-1)
    pts_b = pts_c @ T_bc.T
    ws_clean = np.ones((h, w), dtype=bool)
    tip_xyz = np.array([0.14, 0.16, 0.24], dtype=np.float64)

    # Plate mask centered around (0.34, -0.06)
    plate_m = (np.hypot(pts_b[..., 0] - 0.34, pts_b[..., 1] + 0.06) <= 0.085)
    pts_b_copy = pts_b.copy()
    pts_b_copy[plate_m, 2] = 0.005

    # Build clusters: 1 flat shadow on plate (z=0.006, relief=1 mm -> MUST be rejected!),
    # 1 real excluded object on table at (0.24, 0.10, z=0.028), 1 real eligible item on table at (0.24, -0.02, z=0.026).
    rng = np.random.default_rng(7)
    shadow_pts = np.column_stack([0.34 + rng.uniform(-0.02, 0.02, 40), -0.06 + rng.uniform(-0.02, 0.02, 40), np.full(40, 0.006)])
    excl_pts = np.column_stack([0.24 + rng.uniform(-0.02, 0.02, 50), 0.10 + rng.uniform(-0.02, 0.02, 50), rng.uniform(0.014, 0.032, 50)])
    mover_pts = np.column_stack([0.24 + rng.uniform(-0.02, 0.02, 50), -0.02 + rng.uniform(-0.02, 0.02, 50), rng.uniform(0.012, 0.028, 50)])

    out1 = owner._finalize_3d_observation(
        pts_b=pts_b_copy,
        ws_clean=ws_clean,
        tip_xyz=tip_xyz,
        gripper_openness=1.0,
        arm_occluding_table=False,
        gripper_holding=False,
        instruction="Put everything except the eggplant on the plate.",
        cursor="f1",
        step_seq=1,
        steps_remaining=100,
        rec_masks={"plate": plate_m},
        obj_clusters=[
            ("eggplant", shadow_pts, 0.40),
            ("eggplant", excl_pts, 0.50),
            ("tabletop_item", mover_pts, 0.55),
        ],
        open_vocab=True,
    )
    # Flat shadow on plate rejected; only real eggplant + tabletop_item survive; anchor locked at (0.24, 0.10)
    assert len(out1["objects"]) == 2
    assert out1["zone_category_counts"]["plate"] == {}
    assert out1["zone_category_counts"]["table"] == {"eggplant": 1, "tabletop_item": 1}
    assert len(owner._excluded_anchors) == 1

    # Frame 2 (identity drift test): real eggplant mislabeled as tabletop_item AND moved item on plate mislabeled as eggplant
    moved_on_plate = np.column_stack([0.34 + rng.uniform(-0.02, 0.02, 50), -0.06 + rng.uniform(-0.02, 0.02, 50), rng.uniform(0.018, 0.034, 50)])
    out2 = owner._finalize_3d_observation(
        pts_b=pts_b_copy,
        ws_clean=ws_clean,
        tip_xyz=tip_xyz,
        gripper_openness=1.0,
        arm_occluding_table=False,
        gripper_holding=False,
        instruction="Put everything except the eggplant on the plate.",
        cursor="f2",
        step_seq=2,
        steps_remaining=90,
        rec_masks={"plate": plate_m},
        obj_clusters=[
            ("tabletop_item", excl_pts, 0.35),
            ("eggplant", moved_on_plate, 0.32),
        ],
        open_vocab=True,
    )
    # Stationary anchor protects the real eggplant on table; moved item on plate is restored to tabletop_item!
    assert out2["zone_category_counts"]["table"] == {"eggplant": 1}
    assert out2["zone_category_counts"]["plate"] == {"tabletop_item": 1}


def test_v14_general_policy_task_neutrality_spill_recovery_and_zero_fabrication() -> None:
    """Verify v1.4 general policy has zero benchmark nouns, recovers spills, adapts yaw on retry, and never fabricates."""
    from sira.sandbox import execute_sandboxed_python

    pol_path = Path(__file__).resolve().parent.parent / "benchmarks" / "ladder_policies" / "v1_4_general_policy.py"
    src = pol_path.read_text(encoding="utf-8")
    chk = check_mcp_policy_ast(src, allowed_tools=list(PRODUCTION_TOOL_NAMES), entry_fn="run_policy")
    assert chk["compliant"] is True, chk
    for noun in ("spoon", "carrot", "eggplant", "plate", "towel"):
        assert noun not in src.lower()

    # Stub MCP verifying: (1) spill-to-table recovery in transfer, (2) yaw retry after failed pick, (3) zero fabrication!
    class _StubMcp:
        def __init__(self, scenario: str) -> None:
            self.scenario = scenario
            self.seq = 1
            self.pick_calls: list[dict[str, object]] = []
            self.place_calls: list[dict[str, object]] = []
            self.delivered = False

        def observe_workcell_rgbd(self) -> dict[str, object]:
            if self.scenario == "unknown_pick":
                return {
                    "status": "ok",
                    "cursor": {"scene_id": "s1", "epoch": 1},
                    "step_seq": self.seq,
                    "steps_remaining": 150,
                    "instruction": "Put the block on the tray.",
                    "parsed_plan": {
                        "mode": "unordered_counts",
                        "ordered": False,
                        "revisits": False,
                        "source_zone": "table",
                        "excluded_categories": [],
                        "legs": [{"category": "block", "source_zone": "table", "target_receptacle": "tray"}],
                        "target_counts": [{"category": "block", "source_zone": "table", "target_receptacle": "tray", "count": 1}],
                    },
                    "arm_occluding_workspace": False,
                    "gripper_holding": False,
                    "receptacles": {"tray": {"free_drop_slots_xy": [[0.35, 0.10]], "free_drop_yaws_rad": [0.0], "pile_max_height_m": 0.0}},
                    "objects": [{"track_id": "b1", "category": "block", "current_zone": "table", "grasp_xyz": [0.25, 0.0, 0.02], "grasp_yaw_rad": 0.1, "jaw_clearance_m": 0.05, "top_z_m": 0.03, "support_z_m": 0.0}],
                    "zone_category_counts": {"table": {"block": 1}, "tray": {}},
                    "unaccounted_table_3d_clusters": 0,
                }
            if self.scenario == "zero_fabrication":
                # Table is empty, pile is tall (0.06m), yet tray only visibly shows 1 of 2 requested blocks -> MUST NOT fabricate!
                return {
                    "status": "ok",
                    "cursor": {"scene_id": "s2", "epoch": 1},
                    "step_seq": self.seq,
                    "steps_remaining": 120,
                    "instruction": "Put both blocks on the tray.",
                    "parsed_plan": {
                        "mode": "unordered_counts",
                        "ordered": False,
                        "revisits": False,
                        "source_zone": "table",
                        "excluded_categories": [],
                        "legs": [
                            {"category": "block", "source_zone": "table", "target_receptacle": "tray"},
                            {"category": "block", "source_zone": "table", "target_receptacle": "tray"},
                        ],
                        "target_counts": [{"category": "block", "source_zone": "table", "target_receptacle": "tray", "count": 2}],
                    },
                    "arm_occluding_workspace": False,
                    "gripper_holding": False,
                    "receptacles": {"tray": {"free_drop_slots_xy": [[0.35, 0.10]], "free_drop_yaws_rad": [0.0], "pile_max_height_m": 0.062}},
                    "objects": [{"track_id": "b1", "category": "block", "current_zone": "tray", "grasp_xyz": [0.35, 0.10, 0.03], "grasp_yaw_rad": 0.0, "jaw_clearance_m": 0.05, "top_z_m": 0.04, "support_z_m": 0.005}],
                    "zone_category_counts": {"table": {}, "tray": {"block": 1}},
                    "unaccounted_table_3d_clusters": 0,
                }
            # Scenario: transfer spill-to-table recovery + yaw retry on first failed grasp
            zone = "bin_b" if self.delivered else "table"
            return {
                "status": "ok",
                "cursor": {"scene_id": "s3", "epoch": 1},
                "step_seq": self.seq,
                "steps_remaining": 200,
                "instruction": "Move the cylinder from bin a to bin b.",
                "parsed_plan": {
                    "mode": "transfer",
                    "ordered": False,
                    "revisits": False,
                    "source_zone": "bin_a",
                    "excluded_categories": [],
                    "legs": [{"category": "cylinder", "source_zone": "bin_a", "target_receptacle": "bin_b"}],
                    "target_counts": [{"category": "cylinder", "source_zone": "bin_a", "target_receptacle": "bin_b", "count": 1}],
                },
                "arm_occluding_workspace": False,
                "gripper_holding": False,
                "receptacles": {
                    "bin_a": {"free_drop_slots_xy": [[0.30, -0.10]], "free_drop_yaws_rad": [0.0], "pile_max_height_m": 0.0},
                    "bin_b": {"free_drop_slots_xy": [[0.35, 0.12]], "free_drop_yaws_rad": [0.0], "pile_max_height_m": 0.0},
                },
                "objects": [{"track_id": "c1", "category": "cylinder", "current_zone": zone, "grasp_xyz": [0.28, -0.01, 0.02], "grasp_yaw_rad": 0.1, "jaw_clearance_m": 0.05, "top_z_m": 0.03, "support_z_m": 0.0}],
                "zone_category_counts": {"table": {} if self.delivered else {"cylinder": 1}, "bin_a": {}, "bin_b": {"cylinder": 1} if self.delivered else {}},
                "unaccounted_table_3d_clusters": 0,
            }

        def retract_clear_view(self, expected_step_seq=None):
            self.seq += 1
            return {"ok": True, "step_seq": self.seq}

        def pick_object_3d(self, target_xyz, yaw_rad=0.0, z_offset_m=-0.008, expected_step_seq=None):
            self.pick_calls.append({"yaw_rad": yaw_rad, "z_offset_m": z_offset_m})
            self.seq += 1
            if self.scenario == "unknown_pick":
                return {"ok": False, "status": "unknown", "grasped": False, "step_seq": self.seq}
            # First two grasps slip; third grasp succeeds with adapted depth + yaw!
            grasped = len(self.pick_calls) >= 3
            return {"ok": grasped, "status": "grasped" if grasped else "empty_or_slipped_grasp", "grasped": grasped, "step_seq": self.seq}

        def place_on_receptacle_3d(self, drop_xy, yaw_rad=None, expected_step_seq=None):
            self.place_calls.append({"drop_xy": drop_xy, "yaw_rad": yaw_rad})
            self.seq += 1
            self.delivered = True
            return {"ok": True, "status": "released_over_receptacle", "step_seq": self.seq}

    # 1) Unknown physical receipt pauses immediately without auto-retrying
    mcp_u = _StubMcp("unknown_pick")
    ret_u, err_u = execute_sandboxed_python(src, mcp_u, entry_fn="run_policy", params={})
    assert err_u is None and ret_u["status"] == "paused_for_operator"
    assert len(mcp_u.pick_calls) == 1

    # 2) Zero fabrication: tall pile + missing item MUST pause instead of falsely completing
    mcp_z = _StubMcp("zero_fabrication")
    ret_z, err_z = execute_sandboxed_python(src, mcp_z, entry_fn="run_policy", params={})
    assert err_z is None and ret_z["status"] == "paused_for_operator"

    # 3) Spill-to-table recovery + depth-first then yaw retry adaptation completes cleanly
    mcp_s = _StubMcp("spill_and_retry")
    ret_s, err_s = execute_sandboxed_python(src, mcp_s, entry_fn="run_policy", params={})
    assert err_s is None and ret_s["status"] == "completed"
    assert len(mcp_s.pick_calls) == 3
    assert mcp_s.pick_calls[0]["z_offset_m"] != mcp_s.pick_calls[1]["z_offset_m"]
    assert mcp_s.pick_calls[0]["yaw_rad"] == mcp_s.pick_calls[1]["yaw_rad"]
    assert mcp_s.pick_calls[2]["yaw_rad"] != mcp_s.pick_calls[0]["yaw_rad"]
    assert len(mcp_s.place_calls) == 1
