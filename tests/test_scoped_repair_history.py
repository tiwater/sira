import json
from types import SimpleNamespace

from sira import probing


def test_scoped_repair_history_restart_and_isolation(tmp_path, monkeypatch):
    traces = SimpleNamespace(recordings_dir=tmp_path)
    cfg = SimpleNamespace(to_dict=lambda: {})
    objective = SimpleNamespace(charter_id="demo", envelope=cfg, hard_invariants=cfg)

    def save(prefix, row):
        (tmp_path / (prefix + "--run.json")).write_text(json.dumps(dict(row, split_kind="seen_dev")))

    def session():
        return probing.ScopedRepairHistory(traces, save, "transfer", objective)

    def evidence(eid, code):
        ev = dict(task_id="example", seed=0, evidence_id=eid, split_kind="seen_dev", skill_sha256=eid,
                  world_contract={"schema": 1}, task_passed=False, infra_failure=False,
                  return_value={"blocked_entity_id": "part"}, attribution={"code": code},
                  mcp_trace=[dict(read_only=True, action="es_query_entities", spatial_entities={
                      "part": {"visibility": "verified", "observing_camera_ids": ["head"]}},
                      outcome=dict(source="evidencescene_entities", cursor_source="step_receipt",
                                   freshness_status="fresh", cursor={"revision": 1})),
                             dict(read_only=True, action="preview_motion", outcome=dict(tool="preview_motion",
                                  cursor_source="step_receipt", cursor={"revision": 1}, decision="unknown"))])
        (tmp_path / f"sira-evidence-{eid}.json").write_text(json.dumps(ev))
        return SimpleNamespace(**ev)

    parent, child = evidence("baseline", "ambiguous"), evidence("child", "uncertain")
    scope = "run_policy.identify"
    monkeypatch.setattr(probing, "analyze_policy_subroutines", lambda *a, **kw: {"suspect_subroutines": ["run_policy.transit"]})
    initial = session()
    assert initial.previous(parent, scope, []) is None
    initial.record_tie(parent, child, scope, "")
    recovered = session()
    assert recovered.previous(parent, scope, [])["repeat"]
    assert recovered.previous(parent, scope, [])["successor_receipt"] == "child"
    for field, value in [("task_id", "another"), ("seed", 42), ("split_kind", "unseen_blind"), ("skill_sha256", "other")]:
        assert recovered.previous(SimpleNamespace(**(vars(parent) | {field: value})), scope, []) is None
    probe = {"target_evidence_id": parent.evidence_id, "supported_hypothesis_id": "visible",
             "selected_decision": "inspect", "observed_projections": [{"tool": "es_verify_contact", "decision": "verified"}]}
    assert recovered.previous(parent, scope, [probe])["repeat"] is False
    assert recovered.previous(parent, scope, [{**probe, "target_evidence_id": "other"}])["repeat"]
    parent.mcp_trace[0]["spatial_entities"]["part"]["observing_camera_ids"].append("wrist")
    assert recovered.previous(parent, scope, [])["repeat"] is False
    (tmp_path / "sira-evidence-child.json").unlink()
    assert recovered.previous(parent, scope, []) is None


def test_scoped_repair_broadens_when_equal_rank_child_exposes_downstream_policy_bug(tmp_path, monkeypatch):
    import hashlib
    from sira.embodied_world import EmbodiedWorld
    from sira.evolution_engine import EvolutionEngine
    from sira.execution_evidence import ExecutionEvidence
    from sira.governed_runtime import GovernedRuntime
    from sira.knowledge_base import ExecutableKnowledge
    from sira.objective import Objective, OperationalSLOs, VariationEnvelope
    from tests.test_six_primitives_architecture import _MiniArmDriver

    world = EmbodiedWorld(driver=_MiniArmDriver(), include_harness_tools=True)
    knowledge = ExecutableKnowledge(tmp_path)
    runtime = GovernedRuntime(world, journal_path=tmp_path / "wal.sqlite", knowledge=knowledge)
    objective = Objective(
        slos=OperationalSLOs(max_explore_rounds=0, max_evolution_iters=4),
        envelope=VariationEnvelope(dev_task_id="reach", dev_seed=0, verify_seeds=(0,), split_kind="seen_dev"),
    )
    iter0 = """def run_policy(mcp, params):
    def identify():
        return {"status": "paused_for_operator", "summary": "Target identity is not unique: bottom cup"}
    def select_grasp():
        return {"status": "paused_for_operator", "summary": "No certified grasp and approach are available."}
    res = identify()
    if res:
        return res
    return select_grasp()
"""
    iter1_scoped = "def identify():\n    return None"
    iter2_full = """def run_policy(mcp, params):
    def identify():
        return None
    def select_grasp():
        return {"status": "completed", "summary": "ok"}
    res = identify()
    if res:
        return res
    return select_grasp()
"""
    replies = iter([iter0, iter1_scoped, iter2_full])
    prompts = []

    def llm(prompt):
        prompts.append(prompt)
        return {"source": next(replies), "model": "fixture"}

    ep_n = [0]

    def execute(src, **kwargs):
        ep_n[0] += 1
        fixed_id = "return None" in src
        fixed_grasp = '"completed"' in src
        cursor = {"scene_id": "fixture", "epoch": ep_n[0], "revision": 2}
        rows = [dict(action="es_get_scene_summary", read_only=True, outcome=dict(cursor=cursor, decision="ok"))]
        if fixed_id:
            rows.append(dict(action="es_query_affordances", read_only=True, outcome=dict(cursor=cursor, decision="ready")))
        if fixed_grasp:
            ev = ExecutionEvidence(
                evidence_id=f"{kwargs['run_tag']}-{ep_n[0]}", author_origin=kwargs["author_origin"], split_kind="seen_dev",
                task_id="reach", seed=0, skill_sha256=hashlib.sha256(src.encode()).hexdigest(),
                world_contract=world.discover_contract().to_dict(),
                return_value={"status": "completed", "summary": "ok"}, mcp_trace=rows, task_passed=True, score_100=100.0,
                verifier_result={"passed": True, "score_100": 100.0},
                attribution={"layer": "none", "code": "passed", "auto_repair_eligible": False},
            )
        elif fixed_id:
            ev = ExecutionEvidence(
                evidence_id=f"{kwargs['run_tag']}-{ep_n[0]}", author_origin=kwargs["author_origin"], split_kind="seen_dev",
                task_id="reach", seed=0, skill_sha256=hashlib.sha256(src.encode()).hexdigest(),
                world_contract=world.discover_contract().to_dict(),
                return_value={"status": "paused_for_operator", "summary": "No certified grasp and approach are available.", "blocked_entity_id": "carafe", "scene_cursor": cursor},
                mcp_trace=rows, task_passed=False,
                attribution={"layer": "policy", "code": "paused_after_ready_candidate", "summary": "ES reported a ready candidate but policy paused.", "auto_repair_eligible": True},
            )
        else:
            ev = ExecutionEvidence(
                evidence_id=f"{kwargs['run_tag']}-{ep_n[0]}", author_origin=kwargs["author_origin"], split_kind="seen_dev",
                task_id="reach", seed=0, skill_sha256=hashlib.sha256(src.encode()).hexdigest(),
                world_contract=world.discover_contract().to_dict(),
                return_value={"status": "paused_for_operator", "summary": "Target identity is not unique: bottom cup", "blocked_entity_id": "carafe", "scene_cursor": cursor},
                mcp_trace=rows, task_passed=False,
                attribution={"layer": "policy", "code": "zero_actuation_self_block", "summary": "identify failed", "auto_repair_eligible": True},
            )
        ev.write_json(tmp_path / "recordings")
        return ev

    monkeypatch.setattr(runtime, "execute_episode", execute)
    out = EvolutionEngine(objective=objective, world=world, knowledge=knowledge, runtime=runtime, workspace_dir=tmp_path, llm_fn=llm).evolve()
    assert out.converged is True and len(prompts) == 3
    assert "SCOPED REPAIR: Return only the definition of run_policy.identify" in prompts[1]
    assert "SCOPED REPAIR:" not in prompts[2]
    assert "paused_after_ready_candidate" in prompts[2]


def test_objective_progress_rank_counts_real_passed_stages_and_broadening_does_not_oscillate(tmp_path, monkeypatch):
    import hashlib
    from sira.embodied_world import EmbodiedWorld
    from sira.evolution_engine import EvolutionEngine
    from sira.execution_evidence import ExecutionEvidence
    from sira.governed_runtime import GovernedRuntime
    from sira.knowledge_base import ExecutableKnowledge
    from sira.objective import Objective, OperationalSLOs, VariationEnvelope
    from tests.test_six_primitives_architecture import _MiniArmDriver

    # 1. Objective.progress_rank must recognize real self_audit stage statuses ("passed", "recovered"),
    #    not only "completed", while ignoring "undetermined"/"failed" stages.
    obj = Objective(envelope=VariationEnvelope(dev_task_id="reach", dev_seed=0, verify_seeds=(0,), split_kind="seen_dev"))
    def _ev(stages):
        return {"task_id": "reach", "seed": 0, "task_passed": False, "score_100": 0.0,
                "causal_digest": {"stage_localization": {"entered_stages": stages}}}
    r_base = obj.evaluate([_ev({"observation_and_discovery": {"status": "passed"}})]).progress_rank
    r_unk = obj.evaluate([_ev({"observation_and_discovery": {"status": "passed"}, "feasibility_and_clearance_check": {"status": "undetermined"}})]).progress_rank
    r_fail = obj.evaluate([_ev({"observation_and_discovery": {"status": "passed"}, "feasibility_and_clearance_check": {"status": "failed"}})]).progress_rank
    r_pass = obj.evaluate([_ev({"observation_and_discovery": {"status": "passed"}, "post_action_verification": {"status": "passed"}})]).progress_rank
    r_rec = obj.evaluate([_ev({"observation_and_discovery": {"status": "passed"}, "feasibility_and_clearance_check": {"status": "recovered"}})]).progress_rank
    assert r_unk == r_base and r_fail == r_base
    assert r_pass > r_base and r_rec > r_base

    # 2. Broadened repair stays broadened on subsequent ties of the same baseline SHA and carries failure detail.
    world = EmbodiedWorld(driver=_MiniArmDriver(), include_harness_tools=True)
    knowledge = ExecutableKnowledge(tmp_path)
    runtime = GovernedRuntime(world, journal_path=tmp_path / "wal.sqlite", knowledge=knowledge)
    objective = Objective(
        slos=OperationalSLOs(max_explore_rounds=0, max_evolution_iters=4),
        envelope=VariationEnvelope(dev_task_id="reach", dev_seed=0, verify_seeds=(0,), split_kind="seen_dev"),
    )
    iter0 = "def run_policy(mcp, params):\n    def identify():\n        return {'status': 'paused_for_operator', 'summary': 'ambiguous target'}\n    def act():\n        return {'status': 'paused_for_operator', 'summary': 'blocked_by_target_carafe'}\n    r = identify()\n    return r if r else act()\n"
    iter1 = "def identify():\n    return None\n"
    iter2 = "def run_policy(mcp, params):\n    return {'status': 'paused_for_operator', 'summary': 'blocked_by_target_carafe'}\n"
    iter3 = "def run_policy(mcp, params):\n    return {'status': 'completed', 'summary': 'ok'}\n"
    replies = iter([iter0, iter1, iter2, iter3])
    prompts = []
    def llm(prompt):
        prompts.append(prompt)
        return {"source": next(replies), "model": "fixture"}
    ep_n = [0]
    def execute(src, **kwargs):
        ep_n[0] += 1
        ok = "'completed'" in src
        is_it1 = "return None" in src
        is_it2 = "def identify" not in src and not ok
        code = "passed" if ok else ("swept_corridor_blocked" if is_it2 else ("paused_after_ready_candidate" if is_it1 else "zero_actuation_self_block"))
        ret_sum = "ok" if ok else ("blocked_by_target_carafe" if is_it2 else ("still_blocked" if is_it1 else "ambiguous target"))
        summ = "ok" if ok else f"detail_marker_{code}"
        ev = ExecutionEvidence(
            evidence_id=f"{kwargs['run_tag']}-{ep_n[0]}", author_origin=kwargs["author_origin"], split_kind="seen_dev",
            task_id="reach", seed=0, skill_sha256=hashlib.sha256(src.encode()).hexdigest(),
            world_contract=world.discover_contract().to_dict(),
            return_value={"status": "completed" if ok else "paused_for_operator", "summary": ret_sum},
            mcp_trace=[], task_passed=ok, score_100=100.0 if ok else 0.0,
            verifier_result={"passed": ok, "score_100": 100.0 if ok else 0.0},
            attribution={"layer": "none" if ok else "policy", "code": code, "summary": summ, "auto_repair_eligible": not ok},
        )
        ev.write_json(tmp_path / "recordings")
        return ev
    monkeypatch.setattr(runtime, "execute_episode", execute)
    out = EvolutionEngine(objective=objective, world=world, knowledge=knowledge, runtime=runtime, workspace_dir=tmp_path, llm_fn=llm).evolve()
    assert out.converged is True and len(prompts) == 4
    assert "SCOPED REPAIR:" in prompts[1]
    assert "SCOPED REPAIR:" not in prompts[2] and "SCOPED REPAIR:" not in prompts[3]
    assert "detail_marker_swept_corridor_blocked" in prompts[3]


def test_probe_provenance_preserves_nested_tainted_facts_and_catches_ungrounded_leaves():
    """Probe provenance preserves tainted nested facts while still rejecting ungrounded strings and untainted contradictions."""
    probe_src = """\
def run_probe(mcp):
    st = mcp.get_robot_state()
    facts = {}
    facts["robot"] = st
    facts["affordances"] = {}
    facts["affordances"]["bowl"] = mcp.es_query_affordances(entity_id="bowl")
    facts["note"] = "ungrounded-human-note"
    facts["frame_id"] = "mars_frame"
    return {"status": "paused_for_operator", "summary": "read-only probe", "facts": facts}
"""
    trace = [
        {"step": 1, "action": "get_robot_state", "state": "done", "probe_payload": {"frame_id": "base_link", "remaining_steps": 40}},
        {"step": 2, "action": "es_query_affordances", "state": "done", "probe_payload": {"status": "ok", "decision": "ready", "entity_id": "bowl"}},
    ]
    finding = {
        "ast_compliant": True, "runtime_error": None, "output_contract_violations": [], "mcp_trace": trace,
        "return_value": {
            "status": "paused_for_operator",
            "summary": "read-only probe",
            "facts": {
                "robot": {"frame_id": "base_link", "remaining_steps": 40},
                "affordances": {"bowl": {"status": "ok", "decision": "ready", "entity_id": "bowl", "prior_consistency": {"status": "no_prior"}}},
                "note": "ungrounded-human-note",
                "frame_id": "mars_frame",
            },
        },
    }
    prov = probing.classify_probe_finding_provenance(probe_source=probe_src, finding=finding, mcp_trace=trace, task_id="demo", seed=0)
    # Top-level probe envelope `status` must NOT falsely contradict tool `status='ok'`
    assert "status" not in prov["contradicted_probe_claims"]
    # Tainted nested measurements survive even alongside an ungrounded sibling string
    assert prov["trace_derived_values"]["facts"]["robot"]["remaining_steps"] == 40
    assert prov["trace_derived_values"]["facts"]["affordances"]["bowl"]["decision"] == "ready"
    # Ungrounded string stays quarantined; untainted contradiction is still caught
    assert prov["unverified_probe_hypotheses"]["facts"]["note"] == "ungrounded-human-note"
    assert "frame_id" in prov["contradicted_probe_claims"]["facts"]

    # Adversarial exact-leaf provenance & reassignment controls (sibling literal, leaf overwrite,
    # receipt+leaf overwrite, conditional overwrite, variable overwrite, and .update() overwrite)
    arm_trace = [{"step": 1, "action": "get_robot_state", "state": "done", "probe_payload": {"width": 0.03, "holding": False}}]
    for src, ret_val, exp_derived, bad_leaf in [
        (
            'def run_probe(mcp):\n    obs = mcp.get_robot_state()\n    facts = {"arm": {}}\n    facts["arm"]["width"] = obs["width"]\n    facts["arm"]["holding"] = True\n    return facts\n',
            {"arm": {"width": 0.03, "holding": True}}, {"arm": {"width": 0.03}}, ("arm", "holding"),
        ),
        (
            'def run_probe(mcp):\n    obs = mcp.get_robot_state()\n    facts = {"arm": {}}\n    facts["arm"]["width"] = obs["width"]\n    facts["arm"]["width"] = 0.99\n    return facts\n',
            {"arm": {"width": 0.99}}, {}, ("arm", "width"),
        ),
        (
            'def run_probe(mcp):\n    obs = mcp.get_robot_state()\n    facts = {"arm": obs}\n    facts["arm"]["holding"] = True\n    return facts\n',
            {"arm": {"width": 0.03, "holding": True}}, {"arm": {"width": 0.03}}, ("arm", "holding"),
        ),
        (
            'def run_probe(mcp):\n    obs = mcp.get_robot_state()\n    facts = {"arm": obs}\n    facts["arm"].update({"holding": True})\n    return facts\n',
            {"arm": {"width": 0.03, "holding": True}}, {"arm": {"width": 0.03}}, ("arm", "holding"),
        ),
        (
            'def run_probe(mcp):\n    obs = mcp.get_robot_state()\n    facts = {"arm": {}}\n    facts["arm"]["width"] = obs["width"]\n    if obs["holding"]:\n        facts["arm"]["width"] = 0.99\n    return facts\n',
            {"arm": {"width": 0.99}}, {}, ("arm", "width"),
        ),
        (
            'def run_probe(mcp):\n    obs = mcp.get_robot_state()\n    w = 0.99\n    if obs["holding"]:\n        w = obs["width"]\n    return {"arm": {"width": w}}\n',
            {"arm": {"width": 0.99}}, {}, ("arm", "width"),
        ),
    ]:
        adv = probing.classify_probe_finding_provenance(
            probe_source=src, finding={"ast_compliant": True, "runtime_error": None, "mcp_trace": arm_trace, "return_value": ret_val},
            mcp_trace=arm_trace, task_id="arm", seed=0,
        )
        assert adv["trace_derived_values"] == exp_derived, (src, adv["trace_derived_values"])
        assert bad_leaf[1] in adv["contradicted_probe_claims"].get(bad_leaf[0], {}), (src, adv["contradicted_probe_claims"])


def test_objective_recognizes_ladder_subgoal_progress_and_broadens_regressed_scoped_repair(tmp_path):
    """Objective ranks LADDER num_subgoals_complete/max_subgoals_complete progress and scoped repair broadens on non-improving repeats."""
    from sira.execution_evidence import ExecutionEvidence
    from sira.objective import Objective, VariationEnvelope

    obj = Objective(envelope=VariationEnvelope(dev_task_id="all1_plate", dev_seed=0, verify_seeds=(0,), split_kind="seen_dev"))

    def _ev(eid: str, metrics: dict) -> ExecutionEvidence:
        return ExecutionEvidence(
            evidence_id=eid, author_origin="llm_repair", split_kind="seen_dev", task_id="all1_plate", seed=0,
            skill_sha256=eid, world_contract={}, task_passed=False, score_100=0.0,
            verifier_result={"passed": False, "metrics": metrics},
        )

    v0 = obj.evaluate([_ev("e0", {"num_subgoals_complete": 0, "max_subgoals_complete": 0})])
    vmax = obj.evaluate([_ev("emax", {"num_subgoals_complete": 0, "max_subgoals_complete": 1})])
    v1 = obj.evaluate([_ev("e1", {"num_subgoals_complete": 1, "max_subgoals_complete": 1})])
    v2 = obj.evaluate([_ev("e2", {"num_subgoals_complete": 2, "max_subgoals_complete": 2})])
    assert v2.progress_rank > v1.progress_rank > vmax.progress_rank > v0.progress_rank

    traces = SimpleNamespace(recordings_dir=tmp_path)
    hist = probing.ScopedRepairHistory(traces, lambda p, r: None, "demo", obj)
    parent = _ev("p0", {"num_subgoals_complete": 0})
    child = _ev("c0", {"num_subgoals_complete": 0})
    note = hist.should_broaden(parent, child, "run_policy.motion", "def run_policy(mcp, params):\n    def motion(): return None\n    return motion()\n")
    assert note and "broadening next repair to full policy" in note


def test_native_score_100_extraction_and_regressed_ambiguity_rollback(tmp_path, monkeypatch):
    """`_extract_episode_score_100` reads `native_score_100` so real partial progress promotes; regressed `target_label_ambiguity` rolls back while `t=0`, infra, and repeated ambiguity still halt."""
    import hashlib
    from sira.embodied_world import EmbodiedWorld
    from sira.evolution_engine import EvolutionEngine
    from sira.execution_evidence import ExecutionEvidence, PATH_2_SYSTEM_DIAGNOSIS
    from sira.governed_runtime import GovernedRuntime, _extract_episode_score_100
    from sira.knowledge_base import ExecutableKnowledge
    from sira.objective import Objective, OperationalSLOs, VariationEnvelope
    from tests.test_six_primitives_architecture import _MiniArmDriver

    # 1. `_extract_episode_score_100` extracts `native_score_100`, preserves precedence, ignores bool.
    assert _extract_episode_score_100({"passed": False, "metrics": {"native_score_100": 2.5}}, False) == 2.5
    assert _extract_episode_score_100({"passed": False, "metrics": {"score_100": 15.0, "native_score_100": 2.5}}, False) == 15.0
    assert _extract_episode_score_100({"passed": False, "metrics": {"pbw": 0.4, "native_score_100": 2.5}}, False) == 40.0
    assert _extract_episode_score_100({"passed": False, "metrics": {"native_score_100": True}}, False) == 0.0
    assert _extract_episode_score_100({"passed": True, "metrics": {}}, True) == 100.0

    def _run_case(sub: str, script: list[tuple[str, float, str, str, bool]], *, patience: int = 2, max_iters: int = 5):
        ws = tmp_path / sub
        world = EmbodiedWorld(driver=_MiniArmDriver(), include_harness_tools=True)
        knowledge = ExecutableKnowledge(ws)
        runtime = GovernedRuntime(world, journal_path=ws / "wal.sqlite", knowledge=knowledge)
        objective = Objective(
            slos=OperationalSLOs(max_explore_rounds=0, max_evolution_iters=max_iters, stagnation_patience=patience),
            envelope=VariationEnvelope(dev_task_id="reach", dev_seed=0, verify_seeds=(0,), split_kind="seen_dev"),
        )
        prompts: list[str] = []
        idx = [0]

        def llm(prompt):
            prompts.append(prompt)
            tag = script[idx[0]][0]
            return {"source": f"def run_policy(mcp, params):\n    return {{'status': '{tag}'}}\n", "model": "fixture"}

        def execute(src, **kwargs):
            tag, nat_sc, layer, code, auto = script[idx[0]]
            idx[0] += 1
            ok = tag == "completed"
            vres = {"passed": ok, "metrics": {"native_score_100": nat_sc}}
            ev = ExecutionEvidence(
                evidence_id=f"{kwargs['run_tag']}-{idx[0]}", author_origin=kwargs["author_origin"], split_kind="seen_dev",
                task_id="reach", seed=0, skill_sha256=hashlib.sha256(src.encode()).hexdigest(),
                world_contract=world.discover_contract().to_dict(), physical_steps=100 if nat_sc > 0 or ok else 0,
                return_value={"status": "completed" if ok else "paused_for_operator", "summary": tag},
                mcp_trace=[], task_passed=ok, score_100=_extract_episode_score_100(vres, ok),
                verifier_result=vres,
                attribution={"layer": layer, "code": code, "summary": f"fault_{tag}", "auto_repair_eligible": auto},
            )
            ev.write_json(ws / "recordings")
            return ev

        monkeypatch.setattr(runtime, "execute_episode", execute)
        out = EvolutionEngine(objective=objective, world=world, knowledge=knowledge, runtime=runtime, workspace_dir=ws, llm_fn=llm).evolve()
        return out, prompts

    # 2. Positive: iter_1 native_score_100=2.5 promotes to baseline; iter_2 regressed target_label_ambiguity rolls back; iter_3 converges.
    out_ok, p_ok = _run_case("pos", [
        ("it0_zero", 0.0, "policy", "swept_corridor_blocked", True),
        ("it1_prog", 2.5, "control", "task_verification_failed", True),
        ("it2_ambig", 0.0, "perception", "target_label_ambiguity", False),
        ("completed", 100.0, "none", "passed", False),
    ])
    assert out_ok.converged is True and len(p_ok) == 4
    assert "'it1_prog'" in p_ok[2] and "'it1_prog'" in p_ok[3] and "target_label_ambiguity" in p_ok[3]

    # 3. Negative control A: t=0 ambiguity with no better baseline MUST halt immediately on Path 2.
    out_t0, p_t0 = _run_case("t0_ambig", [
        ("it0_ambig", 0.0, "perception", "target_label_ambiguity", False),
        ("completed", 100.0, "none", "passed", False),
    ])
    assert out_t0.converged is False and out_t0.route.path == PATH_2_SYSTEM_DIAGNOSIS and len(p_t0) == 1

    # 4. Negative control B: genuine perception_backend_error on a regressed candidate MUST halt immediately on Path 2.
    out_be, p_be = _run_case("backend_err", [
        ("it0_prog", 2.5, "control", "task_verification_failed", True),
        ("it1_be", 0.0, "perception", "perception_backend_error", False),
        ("completed", 100.0, "none", "passed", False),
    ])
    assert out_be.converged is False and out_be.route.path == PATH_2_SYSTEM_DIAGNOSIS and len(p_be) == 2

    # 5. Negative control C: consecutive regressed target_label_ambiguity reaching patience MUST halt on Path 2.
    out_rep, p_rep = _run_case("rep_ambig", [
        ("it0_prog", 2.5, "control", "task_verification_failed", True),
        ("it1_ambig", 0.0, "perception", "target_label_ambiguity", False),
        ("it2_ambig", 0.0, "perception", "target_label_ambiguity", False),
        ("completed", 100.0, "none", "passed", False),
    ], patience=2)
    assert out_rep.converged is False and out_rep.route.path == PATH_2_SYSTEM_DIAGNOSIS and len(p_rep) == 3


def test_progress_rank_prefers_verified_stage_progress_over_zero_actuation_pause_and_ignores_subfloor_noise() -> None:
    """`sira-0eo0` acceptance 1-3: lexicographic rank must not make "do nothing" an attractor.

    (a) a veto-free candidate that reaches a later verified stage outranks a veto-free zero-actuation pause;
    (b) a score difference below the declared noise floor never flips the baseline;
    (c) a candidate with a real hard veto still loses to everything veto-free.
    """
    from sira.objective import HardInvariants, Objective, OperationalSLOs, VariationEnvelope

    obj = Objective(
        hard_invariants=HardInvariants(),
        slos=OperationalSLOs(score_noise_floor=1.0),
        envelope=VariationEnvelope(dev_task_id="t", dev_seed=0, verify_seeds=(0,)),
    )

    def _ev(**kw):
        base = {"task_id": "t", "seed": 0, "ast_compliant": True, "task_passed": False, "score_100": 0.0}
        base.update(kw)
        return base

    pause = _ev(return_value={"status": "paused_for_operator"}, physical_steps=0, non_readonly_calls=0)
    progress = _ev(
        return_value={"status": "failed"},
        physical_steps=12,
        non_readonly_calls=3,
        causal_digest={"stage_localization": {"entered_stages": {
            "observation_and_discovery": {"status": "completed"},
            "feasibility_and_clearance_check": {"status": "completed"},
        }}},
    )
    r_pause, r_progress = obj.evaluate([pause]).progress_rank, obj.evaluate([progress]).progress_rank
    assert r_progress > r_pause, (r_progress, r_pause)

    # (b) sub-noise-floor score jitter must not decide a tie between otherwise identical candidates.
    low, high = _ev(score_100=0.1), _ev(score_100=0.9)
    assert obj.evaluate([low]).progress_rank == obj.evaluate([high]).progress_rank

    # Above the floor a real score difference still counts.
    assert obj.evaluate([_ev(score_100=5.0)]).progress_rank > obj.evaluate([_ev(score_100=0.9)]).progress_rank

    # (c) a hard veto dominates every soft signal, including verified stage progress.
    vetoed = dict(progress, acted_after_perception_block=True)
    assert obj.evaluate([vetoed]).progress_rank < r_pause
    assert obj.evaluate([vetoed]).hard_veto_passed is False
