"""Browser regressions against a built UI, including live Console/MuJoCo and intercepted fixtures.

Build with npm run build --prefix ui and install Playwright Chromium before running.
"""
import os
from pathlib import Path
from urllib.parse import urlparse

import pytest

pw = pytest.importorskip("playwright.sync_api")
DIST = Path(__file__).resolve().parents[1] / "ui/python/sira_console/static/dist"
ROOT = "http://localhost/sira/"


def _chromium_exec() -> str | None:
    return os.getenv("SIRA_TEST_CHROMIUM") or os.getenv("TRAX_TEST_CHROMIUM")


@pytest.fixture
def console():
    if not (DIST / "index.html").is_file():
        pytest.skip("Build the Training UI first")
    scenarios = [
        dict(id=name, name=name, task_id=name, instruction=name, rounds=2, revision=1)
        for name in ("First", "Second")
    ]
    state = dict(task_id="First", task_instruction="First", task_profiles={"First": "First", "Second": "Second"},
                 scenarios=scenarios, iterations=[], executed_runs=[], exploration_findings=[], available_skills=[],
                 active_iter_index=-1, step_value_summary={}, event_log=[], phase="idle", busy=False)
    controls = dict(fail=False, starts=0, manifests=0, poses=0)
    catalog = {"preferred": "astra-medium", "providers": [{"provider": "codex_cli", "label": "Codex CLI",
        "status": "Available", "models": [
            {"key": name, "label": "GPT-6.2 Sol Extended Preview" if name == "Sol" else name, "enabled": name == "Astra", "recommended": name == "Astra",
             "profiles": [{"id": name.lower() + "-" + effort, "reasoning_effort": effort} for effort in ("medium", "high")]}
            for name in ("Astra", "Sol")]}]}
    errors = []
    with pw.sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=_chromium_exec(), args=["--enable-unsafe-swiftshader"])
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        page.on("pageerror", lambda err: errors.append(str(err)))

        def serve(route):
            path = urlparse(route.request.url).path.removeprefix("/sira/")
            if path.startswith("assets/"):
                return route.fulfill(path=DIST / path)
            if not path.startswith("api/"):
                return route.fulfill(path=DIST / "index.html")
            if path == "api/settings/models":
                if route.request.method == "POST":
                    change = route.request.post_data_json
                    for model in catalog["providers"][0]["models"]:
                        if model["key"] == change["key"]:
                            model["enabled"] = change["enabled"]
                return route.fulfill(json=catalog)
            if path == "api/evolve/state":
                return route.fulfill(status=503) if controls["fail"] else route.fulfill(json=state)
            if path == "api/state":
                return route.fulfill(json=dict(driver="fixture", evidence_source="fixture", cameras=[],
                                               observation_id="fixture", sim_scene_available=True))
            if path == "api/live":
                return route.fulfill(json={"observation_id": "fixture"})
            if path == "api/run/loop":
                controls["starts"] += 1
                state.update(phase="exploring", busy=True, model_profile=route.request.post_data_json["model_profile"])
                return route.fulfill(json={"status": "started"})
            if path == "api/scenarios/delete":
                scenarios[:] = [s for s in scenarios if s["id"] != route.request.post_data_json["id"]]
                return route.fulfill(json={"ok": True})
            if path == "api/sim-scene/manifest":
                controls["manifests"] += 1
                data = dict(default_camera={"lookat": [0, 0, 0]}, textures={}, meshes={}, geoms=[])
                return route.fulfill(json=data, headers={"X-Sira-Observation-Id": "fixture"})
            if path == "api/sim-scene/poses":
                controls["poses"] += 1
                return route.fulfill(json=dict(geom_ids=[], pos=[], quat=[]), headers={"X-Sira-Observation-Id": "fixture"})
            return route.fulfill(json={})

        page.route("**/*", serve)
        yield page, state, controls
        browser.close()
        assert not errors


def test_run_preserves_webgl(console):
    page, _, controls = console
    page.goto(ROOT + "train")
    canvas = page.get_by_label("Simulator observer viewport").locator("canvas")
    pw.expect(canvas).to_be_visible()
    canvas.evaluate("node => window.originalCanvas = node")
    page.get_by_role("button", name="Run", exact=True).click()
    pw.expect(page.get_by_role("button", name="Stop", exact=True)).to_be_visible()
    page.wait_for_timeout(3200)  # Cross a live observation poll as well as the command refresh.
    assert canvas.evaluate("node => node === window.originalCanvas")
    assert controls["starts"] == controls["manifests"] == 1
    assert controls["poses"] > 1


def test_poll_failure_preserves_draft_and_blocks_dispatch(console):
    page, state, controls = console
    state.update(active_iter_index=0, phase="synthesized",
                 iterations=[dict(iter_index=0, origin="fixture", source="# initial")])
    page.goto(ROOT + "train?evidence=revisions")
    page.get_by_role("tab", name="Python").click()
    page.get_by_role("button", name="Edit Python").click()
    editor = page.get_by_role("textbox", name="Python policy")
    editor.fill("# unsaved")
    controls["fail"] = True
    pw.expect(editor).to_be_disabled()
    pw.expect(editor).to_have_value("# unsaved")
    execute = page.get_by_role("button", name="Execute policy")
    pw.expect(execute).to_be_disabled()
    controls["fail"] = False
    pw.expect(execute).to_be_enabled()
    pw.expect(editor).to_have_value("# unsaved")


def test_deleted_scenario_and_keyboard_switching(console):
    page, _, _ = console
    page.goto(ROOT + "train")
    switcher = page.get_by_role("button", name="Scenario: First")
    switcher.press("Enter")
    search = page.get_by_role("searchbox")
    pw.expect(search).to_be_focused()
    search.fill("Second")
    search.press("ArrowDown")
    page.keyboard.press("Enter")
    pw.expect(page.get_by_role("button", name="Scenario: Second")).to_be_focused()
    page.get_by_role("link", name="Scenario configuration").click()
    page.get_by_role("listitem").filter(has=page.get_by_role("heading", name="Second")).get_by_role("button", name="Delete").click()
    page.get_by_role("button", name="Delete scenario").click()
    pw.expect(page.get_by_role("heading", name="Second")).to_have_count(0)
    page.go_back()
    pw.expect(switcher).to_be_visible()
    pw.expect(page.get_by_role("button", name="Run", exact=True)).to_be_enabled()


def test_skill_switch_keeps_notes_on_narrow_screen(console):
    page, state, _ = console
    state["available_skills"] = [dict(skill_name=f"Skill {i}", skill_py_path=f"skills/{i}.py",
        skill_md_path=f"skills/{i}.md", status="active", evidence_source="fixture") for i in range(8)]
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(ROOT + "skills?tab=notes")
    page.get_by_role("button", name="Skill: Skill 0 · active").click()
    search = page.get_by_role("searchbox")
    search.fill("Skill 7")
    search.press("ArrowDown")
    page.keyboard.press("Enter")
    pw.expect(page.get_by_role("button", name="Skill: Skill 7 · active")).to_be_visible()
    pw.expect(page.get_by_role("tab", name="Notes")).to_have_attribute("aria-selected", "true")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_model_availability_and_run_choice(console):
    page, state, _ = console
    page.goto(ROOT + "settings/models")
    pw.expect(page.get_by_role("checkbox", name="Astra")).to_be_checked()
    sol = page.get_by_role("checkbox", name="GPT-6.2 Sol Extended Preview")
    pw.expect(sol).not_to_be_checked()
    sol.check()
    pw.expect(sol).to_be_checked()
    page.goto(ROOT + "train")
    page.get_by_role("button", name="Run model: Astra").click()
    label = page.get_by_role("menuitem").get_by_text("GPT-6.2 Sol Extended Preview", exact=True)
    assert label.evaluate("""el => {
        const range = document.createRange()
        range.selectNodeContents(el)
        return range.getClientRects().length === 1 && el.scrollWidth <= el.clientWidth
    }""")
    label.click()
    page.get_by_role("button", name="Reasoning effort: medium").click()
    page.get_by_role("menuitem", name="high", exact=True).click()
    page.get_by_role("link", name="Scenario configuration").click()
    pw.expect(page.get_by_role("button", name="Add scenario")).to_be_visible()
    page.get_by_role("link", name="Skills", exact=True).click()
    page.get_by_role("link", name="Evolve", exact=True).click()
    pw.expect(page.get_by_role("button", name="Reasoning effort: high")).to_be_visible()
    page.get_by_role("button", name="Run", exact=True).click()
    pw.expect(page.get_by_role("button", name="Run model: GPT-6.2 Sol Extended Preview")).to_be_disabled()
    assert state["model_profile"] == "sol-high"
    assert page.evaluate("getComputedStyle(document.documentElement).scrollbarColor").endswith("rgba(0, 0, 0, 0)")


def test_sidebar_robot_switch_stays_on_current_page(console):
    page, _, _ = console
    targets = [dict(id=name, label=name, evidence_source="simulator") for name in ("Robot A", "Robot B")]
    active = ["Robot A"]
    commands = []

    def host(route):
        route.fulfill(json=dict(active_embodiment=next(t for t in targets if t["id"] == active[0]),
                                cameras=[], driver="fixture", evidence_source="simulator"))

    def switch(route):
        commands.append(route.request.post_data_json)
        active[0] = commands[-1]["target_id"]
        route.fulfill(json={"status": "switched"})

    page.route("**/api/state", host)
    page.route("**/api/embodiments", lambda r: r.fulfill(json={"active_id": active[0], "targets": targets}))
    page.route("**/api/embodiment/switch", switch)
    page.goto(ROOT + "settings/appearance")
    trigger = page.locator('[data-slot="sidebar-header"]').get_by_role("button", name="Switch robot: Robot A")
    trigger.click()
    panel = page.get_by_role("dialog", name="Switch robot")
    panel.get_by_role("button", name="Robot A Simulator · Active").click()
    pw.expect(panel).to_have_count(0)
    assert commands == []
    trigger.click()
    panel.get_by_role("button", name="Robot B Simulator").press("Enter")
    pw.expect(panel).to_have_count(0)
    pw.expect(page.get_by_role("button", name="Switch robot: Robot B")).to_be_visible()
    assert commands == [{"target_id": "Robot B"}]
    assert page.url.endswith("/settings/appearance")
    page.get_by_role("button", name="Collapse navigation").click()
    page.get_by_role("button", name="Switch robot: Robot B").press("Enter")
    pw.expect(panel).to_be_visible()
    page.keyboard.press("Escape")
    pw.expect(panel).to_have_count(0)

def test_scenario_cancel_returns_focus_to_same_record(console):
    page, _, _ = console
    page.goto(ROOT + "settings/scenario")
    record = page.get_by_role("listitem").filter(has=page.get_by_role("heading", name="Second"))
    edit = record.get_by_role("button", name="Edit")
    edit.click()
    pw.expect(page.get_by_label("Name", exact=True)).to_be_focused()
    page.get_by_role("button", name="Cancel").click()
    pw.expect(edit).to_be_focused()


def test_inspect_specific_probe_with_keyboard(console):
    page, state, _ = console
    state["exploration_findings"] = [
        dict(round=i, llm_call_id=i, wall_s=1, ast_compliant=True, methods_called=[]) for i in (1, 2)
    ]
    page.goto(ROOT + "train")
    page.get_by_role("link", name="Inspect probe 1").press("Enter")
    summary = page.get_by_role("link", name="Inspect probe 1")
    pw.expect(summary).to_be_focused()
    pw.expect(summary).to_have_attribute("aria-expanded", "true")
    page.go_back()
    assert "probe=" not in page.url


def test_exploration_shows_actions_and_keeps_raw_receipts_folded(console):
    page, state, _ = console
    methods = ["get_robot_state", "move_ee", "get_robot_state", "revalidate_spatial_requirements"]
    finding = dict(round=1, llm_call_id=7, probe_sha256="abcd", wall_s=1, ast_compliant=True,
                   methods_called=methods, return_value={"unknown_outcomes": ["retention during lift"]})
    entries = [dict(action=methods[0], state="done", host_result={"ee_pos_m": [0, 0, 1]}),
               dict(action=methods[1], state="done", arguments=dict(x=0, y=0, z=2),
                    result_preview='{"ok": true, "tracking_error_mm": 2.26}'),
               dict(action="sqlite.journal[move_ee]", state="COMMITTED"),
               dict(action=methods[2], state="done", result_preview='{"robot_model":...'),
               dict(action=methods[3], state="unsatisfied", telemetry=dict(err="same_pose_revision"))]
    run = dict(stage="01_explore_r1", run_index=1, scenario_key="First", finding=finding,
               source_sha256="abcdef", methods=methods, journal_entries=entries)
    state.update(exploration_findings=[finding], executed_runs=[run])
    page.goto(ROOT + "train?probe=1#probe-1")
    panel = page.get_by_role("region", name="Exploration", exact=True)
    rows = panel.get_by_role("listitem")
    pw.expect(rows).to_have_count(4)
    pw.expect(rows.nth(0)).to_contain_text("End effector at (0.000, 0.000, 1.000) m")
    pw.expect(rows.nth(1)).to_contain_text("Host acknowledged the move · tracking error 2.26 mm")
    pw.expect(rows.nth(2)).to_contain_text("Read the robot")
    pw.expect(rows.nth(3)).to_contain_text("pose revision unchanged")
    pw.expect(panel).to_contain_text("retention during lift")
    pw.expect(panel.get_by_role("tablist")).to_have_count(0)
    panel.get_by_text("Technical details").click()
    panel.get_by_role("tab", name="Calls").click()
    pw.expect(panel.get_by_role("tabpanel")).to_contain_text("sqlite.journal")
    panel.get_by_text("Technical details").click()
    pw.expect(panel.get_by_role("tablist")).to_have_count(0)
    run["source_sha256"] = "different"
    pw.expect(panel).to_contain_text("Only the sequence of calls", timeout=10000)
    pw.expect(rows.nth(1)).not_to_contain_text("acknowledged")
    state.update(active_probe=dict(round=2, actions=[dict(action="move_ee", state="unknown")]))
    pw.expect(panel.get_by_role("heading", name="In progress · Round 2")).to_be_visible(timeout=10000)
    pw.expect(panel.get_by_role("list").last).to_contain_text("unknown")
    pw.expect(page.get_by_role("complementary", name="Live robot observation")).to_be_visible()
    pw.expect(page.get_by_role("heading", name="Live scene")).to_have_count(0)


def test_robot_catalog_read_can_retry_in_place(console):
    page, _, _ = console
    replies = [503, 200]
    def read(route):
        route.fulfill(status=replies.pop(0), json={"active_id": "a", "targets": [
            dict(id="a", label="Robot A", evidence_source="fixture")]})
    page.route("**/api/embodiments", read)
    page.goto(ROOT + "settings/appearance")
    page.get_by_role("button", name="Switch robot: Choose robot").click()
    panel = page.get_by_role("dialog", name="Switch robot")
    panel.get_by_role("button", name="Retry").click(timeout=3000)
    pw.expect(panel.get_by_role("button", name="Robot A Fixture · Active")).to_be_visible()
    assert replies == []

def test_resize_workspace_panes(console):
    page, _, _ = console
    page.goto(ROOT + "train")
    sidebar = page.get_by_role("separator", name="Resize sidebar")
    context = page.get_by_role("separator", name="Resize live context")
    viewer = page.get_by_role("complementary", name="Live robot observation")
    canvas = viewer.locator("canvas")
    pw.expect(canvas).to_be_visible()
    viewer_box = viewer.bounding_box()
    canvas_box = canvas.bounding_box()
    assert abs(canvas_box["y"] - viewer_box["y"]) <= 1
    assert abs((canvas_box["y"] + canvas_box["height"]) - (viewer_box["y"] + viewer_box["height"])) <= 1
    pw.expect(viewer.get_by_role("button", name="Details", exact=True)).to_have_count(0)
    canvas.evaluate("el => window.resizeCanvas = el")
    for handle, region, delta in [(sidebar, page.locator('[data-slot="sidebar-container"]'), 64),
                                  (context, viewer, -64)]:
        before = region.bounding_box()["width"]
        box = handle.bounding_box()
        x, y = box["x"] + box["width"]/2, box["y"] + box["height"]/2
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x + delta, y, steps=5)
        page.mouse.up()
        assert region.bounding_box()["width"] > before + 45
    assert canvas.evaluate("el => el === window.resizeCanvas")
    widths = [handle.get_attribute("aria-valuenow") for handle in (sidebar, context)]
    page.reload()
    for handle, width in zip((sidebar, context), widths):
        pw.expect(handle).to_have_attribute("aria-valuenow", width)
        handle.press("Home")
        pw.expect(handle).to_have_attribute("aria-valuenow", handle.get_attribute("aria-valuemin"))
    context.press("ArrowLeft")
    assert int(context.get_attribute("aria-valuenow")) > int(context.get_attribute("aria-valuemin"))
    page.get_by_role("button", name="Collapse navigation").click()
    pw.expect(sidebar).to_have_count(0)
    page.set_viewport_size({"width": 390, "height": 844})
    pw.expect(context).to_be_hidden()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_full_scenario_instruction_wraps_when_context_grows(console):
    page, state, _ = console
    instruction = "Check the station receipt before continuing. " * 12 + "\n" + "command_id_" * 18
    state["scenarios"][0]["instruction"] = instruction
    page.goto(ROOT + "train")
    page.get_by_role("separator", name="Resize live context").press("End")
    description = page.get_by_label("Scenario controls and run status").locator("p").filter(has_text="station receipt")
    toggle = page.get_by_role("button", name="Show full instruction")
    pw.expect(toggle).to_have_attribute("aria-expanded", "false")
    toggle.press("Enter")
    for width in (1280, 390):
        page.set_viewport_size({"width": width, "height": 800})
        assert description.text_content() == instruction
        assert description.evaluate("el => el.scrollHeight <= el.clientHeight && el.scrollWidth <= el.clientWidth")
        assert description.evaluate("el => el.parentElement.clientHeight >= el.offsetHeight")
    page.get_by_role("button", name="Show less").click()
    assert description.evaluate("el => el.parentElement.clientHeight < el.offsetHeight")


def test_execution_hitl_takeover_select_pick_and_webgl_continuity(console):
    page, _, _ = console
    exec_state = {
        "state": "running_policy",
        "job_id": "job-1",
        "embodiment_id": "trax-mujoco-so101-sim",
        "evidence_source": "simulator",
        "task_id": "pick_green_and_place_zone",
        "task_instruction": "Observe red_cylinder and green_cylinder, grasp ONLY green_cylinder and place on target_zone_a.",
        "seed": 0,
        "policy_id": "builtin:starter_pick_first",
        "policy_sha256": "abcd1234",
        "human_interventions": 0,
        "takeover_id": None,
        "host_authority": {"control_owner": "policy", "stopped": False, "step_seq": 12},
        "pending_proposal": {
            "step_index": 2,
            "subroutine": "pick_and_place",
            "tool": "move_ee",
            "arguments": {"x": 0.33, "y": -0.05, "z": 1.155},
            "inferred_target_id": "red_cylinder",
        },
        "selected_target": None,
        "verified_hold": False,
        "grasped_object_id": None,
        "live_trace": [{"step": 1, "action": "get_scene_objects", "state": "done"}],
        "journal_entries": [],
        "corrections": [],
        "unresolved_skill_defects": 0,
        "scene_objects": [
            {"id": "red_cylinder", "world_m": [0.33, -0.05, 1.035]},
            {"id": "green_cylinder", "world_m": [0.33, 0.07, 1.035]},
        ],
        "scene_zones": {"target_zone_a": [0.38, -0.17, 1.0]},
        "robot_state": {"ee_pos_m": [0.28, -0.02, 1.18], "gripper_open_ratio": 1.0, "grasped_object_id": None},
        "executable_policies": [{"id": "builtin:starter_pick_first", "label": "Baseline · Pick first tabletop object (v1)", "kind": "builtin"}],
        "task_profiles": {"pick_green_and_place_zone": "Pick Green Object -> Place on Target Zone A"},
        "task_instructions": {"pick_green_and_place_zone": "Pick green_cylinder and place on target_zone_a."},
        "compiler_busy": False,
        "compiler_busy_detail": "",
        "last_hitl_compile_report": None,
    }

    from sira.hitl import deduce_operations

    def _refresh_mock_deduced(st, focus=None):
        held = st.get("grasped_object_id")
        in_op = (st.get("host_authority") or {}).get("control_owner") == "operator"
        st["deduced_operations"] = deduce_operations(
            control_owner="operator" if in_op else "policy",
            holding=held,
            pending_unknown=[],
            rescan_required=False,
            scene={"status": "ok", "objects": st.get("scene_objects") or [], "zones": st.get("scene_zones") or {}},
            capabilities={"pick": True, "place": True, "manual": True, "interference": True},
            focus=focus,
        )
        st["available_actions"] = [
            *(
                [{"action_id": f"set_aside:{held}", "label": f"Set aside `{held}`", "target_kind": "none", "target_id": None, "enabled": in_op, "variant": "secondary", "dispatch": {"endpoint": "manual_action", "payload": {"action": "release_held", "params": {"mode": "set_aside"}}}}]
                if held
                else []
            ),
            *[
                {
                    "action_id": f"pick:{o['id']}",
                    "label": f"Set aside `{held}` & pick up" if (held and held != o["id"]) else "Pick up",
                    "target_kind": "object",
                    "target_id": o["id"],
                    "enabled": in_op and held != o["id"],
                    "blocked_reason": "Already held in gripper" if held == o["id"] else None,
                    "variant": "primary",
                    "dispatch": {"endpoint": "pick_selected", "payload": {"max_drift_m": 0.025, "replace_held": bool(held and held != o["id"])}},
                }
                for o in (st.get("scene_objects") or [])
            ],
            *[
                {
                    "action_id": f"place:{zid}",
                    "label": "Place held object",
                    "target_kind": "zone",
                    "target_id": zid,
                    "enabled": in_op and bool(held),
                    "blocked_reason": None if held else "Nothing held in gripper",
                    "variant": "primary",
                    "dispatch": {"endpoint": "place_selected", "payload": {"max_drift_m": 0.025}},
                }
                for zid in (st.get("scene_zones") or {}).keys()
            ],
        ]

    def handle_exec(route):
        sub = urlparse(route.request.url).path.removeprefix("/sira/api/execution/")
        if sub == "state":
            foc = (
                {"kind": "object", "id": exec_state["selected_target"]["object_id"]}
                if exec_state.get("selected_target")
                else None
            )
            _refresh_mock_deduced(exec_state, focus=foc)
            return route.fulfill(json=exec_state)
        if sub == "takeover":
            exec_state["state"] = "operator_control"
            exec_state.update(verified_hold=True, grasped_object_id="brown_block")
            exec_state["takeover_id"] = "tk-1"
            exec_state["host_authority"] = {"control_owner": "operator", "stopped": True, "step_seq": 14}
            return route.fulfill(json={"ok": True, "status": "host_confirmed_takeover"})
        if sub == "select_target":
            oid = route.request.post_data_json["object_id"]
            exec_state["selected_target"] = {"object_id": oid, "world_m": [0.33, 0.07, 1.035], "step_seq": 14}
            return route.fulfill(json={"ok": True, "status": "target_highlighted"})
        if sub in ("pick_selected", "execute_operation"):
            exec_state["verified_hold"] = True
            exec_state["grasped_object_id"] = "green_cylinder"
            return route.fulfill(json={"ok": True, "status": "picked_and_verified", "verified_hold": True})
        if sub == "return_control":
            exec_state["state"] = "completed_assisted"
            exec_state["pending_proposal"] = None
            exec_state["human_interventions"] = 1
            exec_state["unresolved_skill_defects"] = 1
            exec_state["last_result"] = {
                "status": "completed_assisted", "job_id": "job-1", "correction_id": "corr-1",
                "task_passed": True,
                "task_passed_unassisted": False,
                "human_interventions": 1,
                "wall_s": 2.4,
                "verify_result": {"passed": True, "detail": "green_cylinder zone_err=4.2mm (<=32mm)"},
            }
            exec_state["corrections"] = [
                {
                    "correction_id": "corr-1",
                    "captured_at_utc": "2026-12-01T12:00:00Z",
                    "embodiment_id": "trax-mujoco-so101-sim",
                    "evidence_source": "simulator",
                    "task_id": "pick_green_and_place_zone",
                    "task_instruction": "Pick green_cylinder",
                    "policy_id": "builtin:starter_pick_first",
                    "policy_sha256": "abcd1234",
                    "disposition": "skill_defect",
                    "regression_case_id": "reg_001_aabbcc",
                    "resolved": False,
                    "pre_intervention": {"proposed_call": {"step_index": 2, "subroutine": "pick_and_place", "tool": "move_ee", "arguments": {}, "inferred_target_id": "red_cylinder"}},
                    "intervention": {"mode": "select_target_pick", "selected_target_id": "green_cylinder", "verified_hold": True},
                }
            ]
            return route.fulfill(json={"ok": True, "status": "completed_assisted"})
        return route.fulfill(json={"ok": True})

    page.route("**/api/execution/**", handle_exec)
    page.goto(ROOT + "train")
    canvas = page.get_by_label("Simulator observer viewport").locator("canvas")
    pw.expect(canvas).to_be_visible()
    canvas.evaluate("el => window.sharedExecCanvas = el")

    # Navigate to frozen execution and verify WebGL canvas is preserved
    page.get_by_role("link", name="Run", exact=True).click()
    assert page.url.endswith("/run")
    assert canvas.evaluate("el => el === window.sharedExecCanvas")

    # Verify policy intent banner shows wrong-object target (`red_cylinder`) before takeover
    pw.expect(page.get_by_text("Proposed target: red_cylinder")).to_be_visible()

    exec_state["last_result"] = {"job_id": "previous-job", "task_passed_unassisted": True,
                                 "verify_result": {"passed": True}}

    # Click single `Take over` action -> host confirms operator control
    page.get_by_role("button", name="Take over", exact=True).click()
    pw.expect(page.get_by_text("Host-confirmed operator control")).to_be_visible()

    evidence = page.get_by_role("region", name="Current job evidence")
    pw.expect(evidence).to_contain_text("grasp ONLY green_cylinder")
    pw.expect(evidence).to_contain_text("Confirmed hold · brown_block")
    pw.expect(evidence).to_contain_text("Awaiting task verification")
    exec_state.update(verified_hold=False, grasped_object_id=None)

    exec_state["host_authority"]["control_owner"] = "policy"
    pw.expect(page.get_by_text("Manual control is locked")).to_be_visible()
    pw.expect(page.get_by_role("button", name="Return control to policy")).to_have_count(0)
    exec_state["host_authority"]["control_owner"] = "operator"
    page.get_by_role("button", name="Refresh host state").click()
    pw.expect(page.get_by_role("region", name="Operator takeover controls")).to_be_visible()

    # Select target (`green_cylinder`) -> confirm highlight -> click `Pick up` -> verify grasp
    page.get_by_role("option", name="green_cylinder xyz: [0.330, 0.070, 1.035]").click()
    pw.expect(page.get_by_text("Highlighted: green_cylinder")).to_be_visible()
    page.get_by_role("button", name="Pick up", exact=True).click()
    pw.expect(page.get_by_text("Confirmed hold · green_cylinder")).to_be_visible()

    # Return control -> completes job & records unresolved skill-defect correction
    page.get_by_role("button", name="Return control to policy").click()
    pw.expect(evidence).to_contain_text("Passed with operator assistance")
    pw.expect(page.get_by_text("Assisted completion (1 intervention — skill defect still open)")).to_be_visible()
    pw.expect(page.get_by_role("button", name="Compile & verify unaided skill")).to_be_enabled()


def test_execution_clarification_pause_and_zone_placement(console):
    page, _, _ = console
    exec_state = {
        "state": "awaiting_clarification",
        "job_id": "job-clar-1",
        "embodiment_id": "trax-mujoco-so101-sim",
        "evidence_source": "simulator",
        "task_id": "pick_ambiguous_cylinder",
        "task_instruction": "Pick the requested cylinder and place on station_pad.",
        "seed": 0,
        "policy_id": "skill:clarifying_v2",
        "policy_sha256": "eeff0011",
        "human_interventions": 0,
        "clarification_resolutions": 0,
        "takeover_id": None,
        "host_authority": {"control_owner": "policy", "stopped": True, "step_seq": 8},
        "pending_proposal": None,
        "pending_clarification": {
            "request_id": "clar-01",
            "reason": "unobservable_target_distinction",
            "question": "Two visually identical cylinders are present; select cylinder_a or cylinder_b.",
            "required_kind": "object_binding",
            "options": ["cylinder_a", "cylinder_b"],
            "candidate_details": [
                {"id": "cylinder_a", "kind": "object", "world_m": [0.33, -0.05, 1.035], "appearance": "unlabeled_gray_cylinder"},
                {"id": "cylinder_b", "kind": "object", "world_m": [0.33, 0.07, 1.035], "appearance": "unlabeled_gray_cylinder"},
            ],
            "scene_step_seq": 8,
            "authoritative_scene_state": False,
        },
        "selected_target": None,
        "selected_zone": None,
        "verified_hold": False,
        "verified_placement": False,
        "grasped_object_id": None,
        "placed_zone_id": None,
        "live_trace": [],
        "journal_entries": [],
        "corrections": [],
        "unresolved_skill_defects": 0,
        "scene_objects": [
            {"id": "cylinder_a", "world_m": [0.33, -0.05, 1.035]},
            {"id": "cylinder_b", "world_m": [0.33, 0.07, 1.035]},
        ],
        "scene_zones": {"target_zone_a": [0.38, -0.17, 1.0], "station_pad": [0.25, 0.0, 1.0]},
        "robot_state": {"ee_pos_m": [0.28, 0.0, 1.18], "gripper_open_ratio": 1.0, "grasped_object_id": None},
        "executable_policies": [{"id": "skill:clarifying_v2", "label": "Skill · clarifying_v2 (verified)", "kind": "skill"}],
        "task_profiles": {"pick_ambiguous_cylinder": "Pick Unlabeled Cylinder"},
        "task_instructions": {"pick_ambiguous_cylinder": "Pick the requested cylinder and place on station_pad."},
        "compiler_busy": False,
        "compiler_busy_detail": "",
        "last_hitl_compile_report": None,
    }

    from sira.hitl import deduce_operations

    def handle_exec(route):
        sub = urlparse(route.request.url).path.removeprefix("/sira/api/execution/")
        if sub == "state":
            foc = (
                {"kind": "zone", "id": exec_state["selected_zone"]["zone_id"]}
                if exec_state.get("selected_zone")
                else None
            )
            held = exec_state.get("grasped_object_id")
            in_op = (exec_state.get("host_authority") or {}).get("control_owner") == "operator"
            exec_state["deduced_operations"] = deduce_operations(
                control_owner="operator" if in_op else "policy",
                holding=held,
                pending_unknown=[],
                rescan_required=False,
                scene={"status": "ok", "objects": exec_state.get("scene_objects") or [], "zones": exec_state.get("scene_zones") or {}},
                capabilities={"pick": True, "place": True, "manual": True, "interference": True},
                focus=foc,
            )
            exec_state["available_actions"] = [
                {
                    "action_id": f"place:{zid}",
                    "label": "Place held object",
                    "target_kind": "zone",
                    "target_id": zid,
                    "enabled": in_op and bool(held),
                    "blocked_reason": None if held else "Nothing held in gripper",
                    "variant": "primary",
                    "dispatch": {"endpoint": "place_selected", "payload": {"max_drift_m": 0.025}},
                }
                for zid in (exec_state.get("scene_zones") or {}).keys()
            ]
            return route.fulfill(json=exec_state)
        if sub == "resolve_clarification":
            body = route.request.post_data_json
            assert body["request_id"] == exec_state["pending_clarification"]["request_id"]
            expected_rev = exec_state["pending_clarification"].get("candidate_revision", 1)
            assert body["candidate_revision"] == expected_rev
            assert body["selected_option"] == "cylinder_b"
            if expected_rev == 1 and exec_state["pending_clarification"]["request_id"] == "clar-01":
                # trax-6ad: Simulate candidate drift refreshing SAME `request_id` with rotated `candidate_revision: 2`
                exec_state["pending_clarification"] = {
                    **exec_state["pending_clarification"],
                    "candidate_revision": 2,
                    "candidate_details": [
                        {"id": "cylinder_a", "kind": "object", "world_m": [0.33, -0.05, 1.035], "appearance": "unlabeled_gray_cylinder"},
                        {"id": "cylinder_b", "kind": "object", "world_m": [0.33, 0.115, 1.035], "appearance": "unlabeled_gray_cylinder"},
                    ],
                }
                return route.fulfill(
                    json={
                        "ok": False,
                        "status": "target_identity_drift",
                        "detail": "Candidate `cylinder_b` moved 45.0mm; candidates refreshed.",
                    }
                )
            exec_state["state"] = "completed_with_clarification"
            exec_state["pending_clarification"] = None
            exec_state["clarification_resolutions"] = 1
            exec_state["last_result"] = {
                "status": "completed_with_clarification",
                "task_passed": True,
                "task_passed_unassisted": False,
                "human_interventions": 0,
                "clarification_resolutions": 1,
                "wall_s": 1.9,
                "verify_result": {"passed": True, "detail": "placed=cylinder_b"},
            }
            return route.fulfill(json={"ok": True, "status": "clarification_resolved"})
        if sub == "takeover":
            exec_state["state"] = "operator_control"
            exec_state["grasped_object_id"] = "cylinder_b"
            exec_state["host_authority"] = {"control_owner": "operator", "stopped": True, "step_seq": 10, "grasped_object_id": "cylinder_b"}
            return route.fulfill(json={"ok": True, "status": "host_confirmed_takeover"})
        if sub == "select_zone":
            zid = route.request.post_data_json["zone_id"]
            exec_state["selected_zone"] = {"zone_id": zid, "world_m": [0.25, 0.0, 1.0], "step_seq": 10}
            return route.fulfill(json={"ok": True, "status": "zone_highlighted"})
        if sub in ("place_selected", "execute_operation"):
            exec_state["verified_placement"] = True
            exec_state["placed_zone_id"] = "station_pad"
            exec_state["grasped_object_id"] = None
            exec_state["host_authority"]["grasped_object_id"] = None
            return route.fulfill(json={"ok": True, "status": "placed_and_verified", "verified_placement": True})
        return route.fulfill(json={"ok": True})

    page.route("**/api/execution/**", handle_exec)
    page.goto(ROOT + "execution")

    pw.expect(page.get_by_text("Paused — awaiting operator clarification")).to_be_visible()
    pw.expect(page.get_by_text("authoritative_scene_state=false")).to_be_visible()
    # trax-5w0: No option may be preselected before deliberate operator click
    pw.expect(page.get_by_role("button", name="Select an option above to confirm")).to_be_disabled()
    page.get_by_role("option", name="cylinder_b xyz: [0.330, 0.070, 1.035] obs: unlabeled_gray_cylinder").click()
    page.get_by_role("button", name="Confirm `cylinder_b` & resume").click()

    # trax-6ad: Same `request_id` rotated to `candidate_revision: 2` clears prior `cylinder_b` selection
    pw.expect(page.get_by_role("alert").filter(has_text="Candidate `cylinder_b` moved 45.0mm")).to_be_visible()
    pw.expect(page.get_by_role("button", name="Select an option above to confirm")).to_be_disabled()
    page.get_by_role("option", name="cylinder_b xyz: [0.330, 0.115, 1.035] obs: unlabeled_gray_cylinder").click()
    page.get_by_role("button", name="Confirm `cylinder_b` & resume").click()
    pw.expect(page.get_by_text("Completed via policy-requested clarification (1 confirmation, 0 forced takeovers)")).to_be_visible()

    # trax-5w0: A subsequent clarification request with overlapping options must NOT carry over `cylinder_b`
    exec_state["state"] = "awaiting_clarification"
    exec_state["pending_clarification"] = {
        "request_id": "clar-02",
        "reason": "unobservable_target_distinction",
        "question": "Second confirmation: choose cylinder_a or cylinder_b.",
        "required_kind": "object_binding",
        "options": ["cylinder_a", "cylinder_b"],
        "candidate_details": [
            {"id": "cylinder_a", "kind": "object", "world_m": [0.33, -0.05, 1.035], "appearance": "unlabeled_gray_cylinder"},
            {"id": "cylinder_b", "kind": "object", "world_m": [0.33, 0.07, 1.035], "appearance": "unlabeled_gray_cylinder"},
        ],
        "scene_step_seq": 6,
        "authoritative_scene_state": False,
    }
    pw.expect(page.get_by_text("Second confirmation: choose cylinder_a or cylinder_b.")).to_be_visible()
    pw.expect(page.get_by_role("button", name="Select an option above to confirm")).to_be_disabled()
    page.get_by_role("option", name="cylinder_b xyz: [0.330, 0.070, 1.035] obs: unlabeled_gray_cylinder").click()
    page.get_by_role("button", name="Confirm `cylinder_b` & resume").click()
    pw.expect(page.get_by_text("Completed via policy-requested clarification (1 confirmation, 0 forced takeovers)")).to_be_visible()

    # trax-dlm: Take over is enabled in `completed_with_clarification` and places held object in `station_pad`
    page.get_by_role("button", name="Take over", exact=True).click()
    page.get_by_role("option", name="station_pad xyz: [0.250, 0.000, 1.000]").click()
    page.get_by_role("button", name="Place held object", exact=True).click()
    pw.expect(page.get_by_text("Confirmed placement · station_pad")).to_be_visible()


def test_execution_recovery_rescan_locks_and_error_feedback(console):
    """Verify UI fixes for `trax-06g` (recovery locks), `trax-918` (manual jog rescan lock),
    and `trax-5e5` (Train interventions & Simulator disturbance error alerts).
    """
    page, _, _ = console
    exec_state = {
        "state": "takeover_unconfirmed",
        "job_id": "job-rec-1",
        "embodiment_id": "trax-mujoco-so101-sim",
        "evidence_source": "simulator",
        "task_id": "pick_and_place_zone",
        "task_instruction": "Pick red cylinder and place in target_zone_a.",
        "seed": 0,
        "policy_id": "builtin:starter_pick_first",
        "policy_sha256": "abc123",
        "human_interventions": 0,
        "rescan_required": False,
        "takeover_id": None,
        "host_authority": {
            "control_owner": "policy",
            "stopped": False,
            "detail": "Host actuator controller did not confirm stop/hold within deadline.",
        },
        "pending_proposal": None,
        "pending_clarification": None,
        "selected_target": None,
        "selected_zone": None,
        "verified_hold": False,
        "verified_placement": False,
        "grasped_object_id": None,
        "live_trace": [],
        "journal_entries": [],
        "last_error": None,
        "last_result": None,
        "corrections": [
            {
                "correction_id": "corr-5e5-1",
                "captured_at_utc": "2026-12-02T12:00:00Z",
                "embodiment_id": "trax-mujoco-so101-sim",
                "evidence_source": "simulator",
                "task_id": "pick_and_place_zone",
                "task_instruction": "Pick red cylinder",
                "policy_id": "v1",
                "policy_sha256": "abc",
                "disposition": "skill_defect",
                "resolved": False,
            }
        ],
        "unresolved_skill_defects": 1,
        "scene_objects": [{"id": "red_cylinder", "world_m": [0.33, -0.02, 1.035]}],
        "scene_zones": {"target_zone_a": [0.38, -0.17, 1.0]},
        "robot_state": {"ee_pos_m": [0.28, 0.0, 1.18], "gripper_open_ratio": 1.0, "grasped_object_id": None},
        "executable_policies": [{"id": "builtin:starter_pick_first", "label": "Starter Pick First", "kind": "builtin"}],
        "task_profiles": {"pick_and_place_zone": "Pick Red Cylinder -> Target Zone A"},
        "task_instructions": {"pick_and_place_zone": "Pick red cylinder and place in target_zone_a."},
        "compiler_busy": False,
        "compiler_busy_detail": "",
        "last_hitl_compile_report": None,
        "available_actions": [],
    }
    sim_fail = {"reject": True}

    def handle_live(route):
        return route.fulfill(
            json={
                "observation_id": "fixture",
                "environment_interference": {
                    "sensor_noise_active": False,
                    "domain_randomization_active": False,
                    "armed_bump_on_approach": False,
                    "armed_slip_on_transit": "none",
                    "camera_occlusion_active": False,
                    "events": [],
                },
                "mcp_telemetry": {"scene": {"zones": {"target_zone_a": [0.38, -0.17, 1.0]}, "occupied_zones": {}}},
            }
        )

    def handle_exec(route):
        sub = urlparse(route.request.url).path.removeprefix("/sira/api/execution/")
        if sub == "state":
            return route.fulfill(json=exec_state)
        if sub == "confirm_recovery":
            if exec_state["state"] == "takeover_unconfirmed":
                exec_state["state"] = "interrupted_restart"
                exec_state["last_error"] = "Previous session was interrupted by restart during request_operator_confirmation."
                return route.fulfill(json={"ok": True, "status": "recovery_confirmed", "state": "interrupted_restart"})
            exec_state["state"] = "idle"
            exec_state["last_error"] = None
            return route.fulfill(json={"ok": True, "status": "recovery_confirmed", "state": "idle"})
        if sub == "takeover":
            exec_state["state"] = "operator_control"
            exec_state["rescan_required"] = True
            exec_state["host_authority"] = {"control_owner": "operator", "stopped": True, "step_seq": 12}
            return route.fulfill(json={"ok": True, "status": "host_confirmed_takeover"})
        if sub == "rescan_scene":
            exec_state["rescan_required"] = False
            return route.fulfill(json={"ok": True, "status": "scene_rescanned", "rescan_required": False})
        if sub == "compile_correction":
            return route.fulfill(json={"status": "unavailable", "detail": "Synthesis provider offline in test"})
        if sub == "interference":
            if sim_fail["reject"]:
                return route.fulfill(json={"ok": False, "status": "rejected", "detail": "Simulator disturbance rejected while locked"})
            return route.fulfill(json={"ok": True})
        return route.fulfill(json={"ok": True})

    page.route("**/api/live", handle_live)
    page.route("**/api/execution/**", handle_exec)

    # 1. `trax-06g`: `takeover_unconfirmed` disables Run job / Reset / Run options & surfaces host detail
    page.goto(ROOT + "execution")
    pw.expect(page.get_by_text("Takeover unconfirmed — controls locked")).to_be_visible()
    pw.expect(page.get_by_text("Host actuator controller did not confirm stop/hold within deadline.")).to_be_visible()
    pw.expect(page.get_by_role("button", name="Run job")).to_be_disabled()
    pw.expect(page.get_by_role("button", name="Reset tabletop layout")).to_be_disabled()
    pw.expect(page.get_by_role("button", name="Run options")).to_be_disabled()

    # Transition into `interrupted_restart` -> verify badge, backend `last_error`, and disabled entry controls
    page.get_by_role("button", name="Verify stop & unlock").click()
    pw.expect(page.get_by_text("Interrupted restart — verify scene")).to_be_visible()
    pw.expect(page.get_by_text("Previous session was interrupted by restart during request_operator_confirmation.")).to_be_visible()
    pw.expect(page.get_by_role("button", name="Run job")).to_be_disabled()
    pw.expect(page.get_by_role("button", name="Take over", exact=True)).to_be_disabled()
    pw.expect(page.get_by_role("button", name="Reset tabletop layout")).to_be_disabled()

    # Confirm scene recovery -> unlocks `Run job` and `Take over`
    page.get_by_role("button", name="Verify scene & unlock").click()
    pw.expect(page.get_by_role("button", name="Run job")).to_be_enabled()
    pw.expect(page.get_by_role("button", name="Take over", exact=True)).to_be_enabled()

    # 2. `trax-918`: Manual operator motion is disabled while `rescan_required` is true
    page.get_by_role("button", name="Take over", exact=True).click()
    page.get_by_text("Manual end-effector jog (locked until scene re-scan)").click()
    pw.expect(page.get_by_role("button", name="+X 3cm")).to_be_disabled()
    pw.expect(page.get_by_role("button", name="Open jaw")).to_be_disabled()
    pw.expect(page.get_by_role("button", name="Go home")).to_be_disabled()
    page.get_by_role("button", name="Re-scan live scene").click()
    pw.expect(page.get_by_role("button", name="+X 3cm")).to_be_enabled()
    pw.expect(page.get_by_role("button", name="Go home")).to_be_enabled()

    # 3. `trax-5wv`: Job-only override is reported explicitly without claiming an open skill defect
    exec_state["state"] = "completed_assisted"
    exec_state["last_result"] = {
        "status": "completed_with_order_override",
        "task_passed": True,
        "task_passed_unassisted": False,
        "human_interventions": 1,
        "disposition": "order_override",
    }
    page.goto(ROOT + "execution")
    pw.expect(page.get_by_text("Completed with job-only override (1 intervention — skill unchanged, no open defect)")).to_be_visible()
    pw.expect(page.get_by_text("skill defect still open")).to_have_count(0)

    # 4. `trax-5e5`: Simulator disturbance rejection & Train intervention rejection surface visible alerts
    page.get_by_role("button", name="Simulator disturbances").click()
    page.get_by_role("button", name="Bump on approach").click()
    pw.expect(page.get_by_role("alert").filter(has_text="Simulator disturbance rejected while locked")).to_be_visible()

    page.goto(ROOT + "train#interventions")
    page.get_by_role("button", name="Compile & verify skill").click()
    pw.expect(page.get_by_role("alert").filter(has_text="Synthesis provider offline in test")).to_be_visible()





def test_live_console_operator_completes_job_in_mujoco(tmp_path):
    import threading

    from sira.config import SceneConfig
    from sira.engine_api import SiraEngineService
    from sira.hitl import CorrectionStore
    from sira.mujoco_so101_driver import MuJoCoSO101HostDriver
    from sira.workcell import WorkcellConflict
    from sira_console.server import SiraUIApp, create_ui_server

    pytest.importorskip("mujoco")
    if not (DIST / "index.html").is_file():
        pytest.skip("Build the Training UI first")
    settings = SceneConfig.from_file("examples/single_cup_coffee_config.json").to_dict()
    settings["budget"].update(deployment_scope="simulator", allow_live_actuation=True, allow_sim_reset=True)
    config = SceneConfig.from_dict(settings)
    driver = MuJoCoSO101HostDriver(config)
    app = SiraUIApp(config, driver, tmp_path)
    service = SiraEngineService(config, driver, tmp_path)
    server = create_ui_server(app, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with pw.sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=_chromium_exec(),
                                                 args=["--enable-unsafe-swiftshader"])
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            errors = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.goto(f"http://127.0.0.1:{server.server_port}/sira/execution")
            page.get_by_role("button", name="Run options").click()
            page.get_by_label("Pause before first motion").check()
            page.keyboard.press("Escape")
            page.get_by_role("button", name="Run job").click()
            pw.expect(page.get_by_text("Host-confirmed operator control")).to_be_visible(timeout=20000)
            # A second Engine must not reset the scene between an operator's clicks.
            with pytest.raises(WorkcellConflict):
                service.execute_scenario({"policy_source": "pass"})
            # A replacement controller sees the durable recovery gate before it can start.
            from sira.hitl import HITLSessionController
            restarted = HITLSessionController(tmp_path, driver_getter=lambda: driver,
                                               mcp_client_factory=app._resolve_active_mcp_client)
            assert restarted.can_start_or_reset()[1]["status"] == "recovery_required"
            page.reload()
            page.get_by_role("option", name="green_cylinder", exact=False).click()
            page.get_by_role("button", name="Pick up", exact=True).click()
            pw.expect(page.get_by_text("Confirmed hold ·", exact=False)).to_contain_text("green_cylinder")
            page.get_by_role("button", name="Return control to policy").click()
            pw.expect(page.get_by_text("Assisted completion", exact=False)).to_be_visible(timeout=20000)
            result = app.hitl.get_state()["last_result"]
            assert result["task_passed"] and not result["task_passed_unassisted"]
            assert result["human_interventions"] == 1
            record = CorrectionStore(tmp_path).get(result["correction_id"])
            assert record.evidence_source == "simulator" and not record.resolved
            assert not errors
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
        app.close()
        driver.close()


def test_browser_recovers_lost_order_receipt_without_redispatch(tmp_path, monkeypatch):
    import threading

    from sira.benchmark import builtin_reference_policy_source
    from sira.config import SceneConfig
    from sira.engine_api import SiraEngineService
    from sira.host_driver import FixtureHostDriver
    from sira.operations import qualify_policy
    from sira_console.server import SiraUIApp, create_ui_server

    if not (DIST / "index.html").is_file():
        pytest.skip("Build the Training UI first")
    settings = SceneConfig.from_file("examples/single_cup_coffee_config.json").to_dict()
    settings["budget"].update(deployment_scope="fixture", allow_sim_reset=True, allow_live_actuation=True)
    config = SceneConfig.from_dict(settings)
    driver = FixtureHostDriver(config)
    service = SiraEngineService(config, driver, tmp_path)
    source = builtin_reference_policy_source()
    verdict = qualify_policy(driver, config, tmp_path, source, "v1", [{}, {"preset": "sim_pose_offset"}],
                             config.capabilities.required_methods)
    service.registry.publish(verdict.artifact, verdict, version="v1")
    dispatch = driver.run_policy_scenario
    commands = []

    def lose_response(source, *, command_id, scenario, journal):
        result = dispatch(source, command_id=command_id, scenario=scenario, journal=journal)
        commands.append(result["command_id"])
        assert result["non_idempotent_counts"]["start_coffee_machine"] == 1
        raise ConnectionError("lost receipt")

    monkeypatch.setattr(driver, "run_policy_scenario", lose_response)
    order = {"shift_id": "opening", "orders": [{"shift_order_id": "coffee-17"}]}
    with pytest.raises(ConnectionError):
        service.run_shift(order)
    app = SiraUIApp(config, driver, tmp_path)
    server = create_ui_server(app, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with pw.sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=_chromium_exec())
            page = browser.new_page()
            page.goto(f"http://127.0.0.1:{server.server_port}/sira/execution")
            region = page.get_by_role("region", name="Order recovery")
            pw.expect(region).to_contain_text("coffee-17")
            pw.expect(page.get_by_role("button", name="Run job")).to_have_count(0)
            region.get_by_role("button", name="Check host receipt").click()
            pw.expect(page.get_by_role("button", name="Run job")).to_be_enabled()
            pw.expect(page.get_by_text("Receipt confirmed for order coffee-17.", exact=False)).to_be_visible()
            browser.close()
        assert service.run_shift(order)["trials"][0]["status"] == "reconciled_done"
        assert len(commands) == 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
        app.close()


def test_archive_shows_towel_training_and_shift_results(console):
    from sira_console.server import _load_m1_archive_summary

    page, state, _ = console
    repo = Path(__file__).resolve().parents[1]
    archives = _load_m1_archive_summary(repo / "workspace")
    state["m1_archive"] = {"towel_shift": archives["towel_shift"]}
    page.goto(ROOT + "benchmarks?view=summaries")
    row = page.get_by_role("row").filter(has_text="SIRA final policy")
    pw.expect(row).to_contain_text("17/20")
    pw.expect(row).to_contain_text("8 / —")
    pw.expect(row).to_contain_text("2 probe rounds")
    pw.expect(row).to_contain_text("0 mid-shift resets")
    pw.expect(row).to_contain_text("2 operator pauses")
    pw.expect(row).to_contain_text("2.52")
    pw.expect(page.get_by_role("row").filter(has_text="SIRA initial policy")).to_contain_text("0/20")


def test_revision_overview_binds_gate_to_task_index_and_source(console):
    page, state, _ = console
    sha_a, sha_b = "a" * 64, "b" * 64
    gate = dict(task_id="First", iter_index=0, source_sha256=sha_a, evidence_source="fixture",
                seeds=[0, 1, 2], passed_seeds=[0, 2], p50_s=1, p95_s=2, results=[])
    baseline = dict(iter_index=0, source_sha256=sha_a, task_passed=False, evidence_source="fixture",
                    attribution=dict(layer="perception", summary="Target not observed"))
    state.update(phase="executed", active_iter_index=1, iterations=[
        dict(iter_index=0, source_sha256=sha_a, source="# A", origin="draft", seed_verification=gate),
        dict(iter_index=1, source_sha256=sha_b, source="# B", origin="repair", revision_baseline=baseline),
    ], step_value_summary=dict(last_multiseed=gate))
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(ROOT + "train")
    overview = page.get_by_role("tabpanel", name="Overview")
    pw.expect(overview).to_contain_text("Baseline failure · Target not observed")
    pw.expect(overview).to_contain_text("No check recorded for this revision")
    pw.expect(page.get_by_role("complementary", name="Live robot observation")).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    overview.get_by_role("button", name="Inspect baseline revision").click()
    pw.expect(overview).to_contain_text("2/3 passed · fixture")
    legacy = {k: v for k, v in gate.items() if k not in ("source_sha256", "iter_index")}
    state["iterations"][0]["seed_verification"] = None
    state["step_value_summary"]["last_multiseed"] = legacy
    page.reload()
    pw.expect(overview).to_contain_text("No check recorded for this revision")
    page.get_by_text("Run history and checks", exact=True).click()
    pw.expect(page.get_by_text("Historical check · revision not recorded", exact=False)).to_be_visible()
    page.route("**/api/execution/state", lambda r: r.fulfill(json={"state": "operator_control"}))
    page.goto(ROOT + "train")
    pw.expect(page.get_by_role("button", name="Verify 3 seeds")).to_be_disabled()
    pw.expect(page.get_by_role("link", name="View the job")).to_have_attribute("href", "/sira/execution")
    pw.expect(overview).to_contain_text("Selected · Rev 1")


def test_scene_labels_require_matching_poses_and_follow_the_observer(console):
    page, _, _ = console
    state = dict(step=4, fail=False, identity="fixture", scene_hash="table", embedded=False)
    observed = dict(evidence_source="simulator", frame_id="sim_world", step_seq=4, status="ok",
                    objects=[{"id": "fixture_part", "world_m": [0.13, 0.05, 0.05]}])
    headers = {"X-Sira-Observation-Id": "fixture"}
    page.route("**/api/live", lambda r: r.fulfill(json={"observation_id": "fixture",
               "mcp_telemetry": {"scene": observed}}))
    delayed_textures = []
    page.route("**/sim-scene/tex/**", lambda route: delayed_textures.append(route))
    page.route("**/sim-scene/manifest", lambda r: r.fulfill(headers=headers, json={
        "scene_hash": "table", "default_camera": {"lookat": [0, 0, 0]}, "geoms": [], "meshes": {},
        "textures": {"1": {"id": 1, "etag": "delayed-texture"}}}))

    def poses(route):
        payload = dict(step_seq=state["step"], scene_hash=state["scene_hash"], geom_ids=[], pos=[], quat=[], alpha=[])
        if state["embedded"]:
            payload["object_observation"] = {**observed, "status": "insufficient_observability", "objects": []}
        route.fulfill(status=503 if state["fail"] else 200, json=payload,
                      headers={"X-Sira-Observation-Id": state["identity"]})

    page.route("**/sim-scene/poses", poses)
    page.goto(ROOT + "train")
    scene = page.get_by_label("Simulator observer viewport")
    labels = scene.get_by_role("group", name="Simulator object observations")
    marker = labels.get_by_text("fixture_part")
    toggle = scene.get_by_role("button", name="Object labels")
    pw.expect(marker).to_be_visible()
    loading = scene.get_by_text("Loading scene geometry and textures…")
    pw.expect(loading).to_be_visible()
    assert len(delayed_textures) == 1
    delayed_textures[0].fulfill(status=404, body="")
    pw.expect(loading).to_have_count(0)
    initial = marker.get_attribute("style")
    scene.press("ArrowRight")
    page.wait_for_function("(s) => document.querySelector('.sim-object-label')?.getAttribute('style') !== s", arg=initial)
    toggle.click()
    pw.expect(marker).to_have_count(0)
    toggle.click()
    pw.expect(marker).to_be_visible()
    observed["objects"][0]["grasped"] = True
    pw.expect(marker).to_have_text("fixture_part · held", timeout=8000)
    for key, mismatch in [("step", 5), ("scene_hash", "other"), ("identity", "new-host"), ("identity", ""),
                          ("fail", True), ("embedded", True)]:
        original = state[key]
        state[key] = mismatch
        pw.expect(marker).to_have_count(0)
        state[key] = original
        pw.expect(marker).to_be_visible()


def test_live_step_monitor_streams_llm_draft_and_inflight_mcp_calls(console):
    page, state, _ = console
    state.update(
        phase="synthesizing",
        busy=True,
        busy_detail="Stage 2: Compiling exploration findings into modular Python policy...",
        live_pipeline=[
            {"id": "discover", "label": "1. MCP discovery", "status": "done", "detail": "12 tools · 4 resources"},
            {"id": "explore", "label": "2. Physical explore", "status": "done", "detail": "2/2 rounds · 6 calls"},
            {"id": "synthesize", "label": "3. Policy synthesis", "status": "active", "detail": "LLM compile (#3)"},
            {"id": "execute", "label": "4. Governed execute", "status": "pending", "detail": "Awaiting policy"},
        ],
        live_steps=[
            {"seq": 1, "phase": "discover", "kind": "mcp_discover", "badge": "MCP", "status": "done",
             "title": "Discover host MCP tools & resources", "detail": "12 tools · 4 resources · office_so101", "duration_ms": 9.0},
            {"seq": 2, "phase": "explore", "kind": "observation", "badge": "OBS", "status": "done",
             "title": "Explore R1/2 · Read initial robot & scene state", "detail": "Read get_robot_state + 1 camera frame", "duration_ms": 24.0},
            {"seq": 3, "phase": "synthesize", "kind": "llm_call", "badge": "LLM", "status": "running",
             "title": "Compile Python policy from exploration findings", "detail": "Reasoning: Checking tabletop clearance before descending", "elapsed_ms": 4200.0},
        ],
        pending_llm_call={
            "call_id": 3,
            "origin": "llm_compile",
            "model": "gpt-5.4",
            "reasoning_effort": "medium",
            "stream_status": "generating_code",
            "prompt_chars": 4120,
            "response_chars": 210,
            "elapsed_s": 4.2,
            "reasoning_preview": "Checking tabletop clearance before descending to grasp height.",
            "draft_preview": "```python\ndef run_policy(mcp, params):\n    obs = mcp.get_robot_state()\n",
        },
    )
    page.goto(ROOT + "train")
    monitor = page.get_by_role("region", name="Live step monitor")
    pw.expect(monitor).to_be_visible()
    pw.expect(monitor).to_contain_text("Discover host MCP tools & resources")
    pw.expect(monitor).to_contain_text("Compile Python policy from exploration findings")
    pw.expect(monitor).to_contain_text("Reasoning: Checking tabletop clearance before descending")
    monitor.get_by_text("Inspect live model draft", exact=False).click()
    pw.expect(monitor).to_contain_text("def run_policy(mcp, params):")

    # Transition live into governed MCP execution with atomic per-call steps and an in-flight move
    state.update(
        phase="executing",
        busy_detail="Execute Rev 0 · Step #2 `move_ee` in flight...",
        pending_llm_call=None,
        live_pipeline=[
            {"id": "discover", "label": "1. MCP discovery", "status": "done", "detail": "12 tools · 4 resources"},
            {"id": "explore", "label": "2. Physical explore", "status": "done", "detail": "2/2 rounds · 6 calls"},
            {"id": "synthesize", "label": "3. Policy synthesis", "status": "done", "detail": "Rev 0 · AST ok"},
            {"id": "execute", "label": "4. Governed execute", "status": "active", "detail": "Execute Rev 0 · 2 calls"},
        ],
        live_steps=[
            *state["live_steps"][:2],
            {"seq": 3, "phase": "synthesize", "kind": "llm_call", "badge": "LLM", "status": "done",
             "title": "Compile Python policy from exploration findings", "detail": "Returned 28 Python lines", "duration_ms": 6100.0},
            {"seq": 4, "phase": "synthesize", "kind": "ast_check", "badge": "AST", "status": "done",
             "title": "Rev 0 · AST sandbox preflight check", "detail": "COMPLIANT · tools: get_robot_state, move_ee", "duration_ms": 2.0},
            {"seq": 5, "phase": "execute", "kind": "mcp_tool", "badge": "MCP", "status": "done",
             "title": "Execute Rev 0 · #1 get_robot_state()", "detail": "ee=(0.180, 0.000, 0.170) m", "duration_ms": 14.0},
            {"seq": 6, "phase": "execute", "kind": "mcp_tool", "badge": "WAL", "status": "running",
             "title": "Execute Rev 0 · #2 move_ee(x=0.220, y=0.000, z=0.140)", "detail": "SQLite WAL intent claimed · awaiting host completion…", "elapsed_ms": 1300.0},
        ],
        active_mcp_run={
            "kind": "policy_exec",
            "label": "Execute Rev 0",
            "iter_index": 0,
            "call_count": 2,
            "non_idempotent_count": 1,
            "elapsed_s": 2.1,
            "in_flight": {
                "step": 2,
                "action": "move_ee",
                "arguments": {"x": 0.22, "y": 0.0, "z": 0.14},
                "state": "in_flight",
                "non_idempotent": True,
                "journal_id": "it0-move_ee-2",
                "elapsed_ms": 1300.0,
            },
            "actions": [
                {
                    "step": 1,
                    "action": "get_robot_state",
                    "state": "ok",
                    "latency_ms": 14.0,
                    "result_preview": '{"ee_pos_m": [0.18, 0.0, 0.17]}',
                }
            ],
        },
    )
    pw.expect(monitor).to_contain_text("Step #2 in flight")
    pw.expect(monitor).to_contain_text("WAL INTENT")
    pw.expect(monitor).to_contain_text("Request an end-effector move to (0.220, 0.000, 0.140) m")
    pw.expect(monitor).to_contain_text("Execute Rev 0 · #1 get_robot_state()")
    pw.expect(monitor).to_contain_text("ee=(0.180, 0.000, 0.170) m")


def test_user_choices_persist_across_reload_and_about_project_page(console):
    page, _, _ = console
    page.goto(ROOT + "settings/models")
    page.get_by_role("checkbox", name="GPT-6.2 Sol Extended Preview").check()

    page.goto(ROOT + "train")
    page.get_by_role("button", name="Scenario: First").press("Enter")
    page.get_by_role("searchbox").fill("Second")
    page.keyboard.press("ArrowDown")
    page.keyboard.press("Enter")
    pw.expect(page.get_by_role("button", name="Scenario: Second")).to_be_visible()

    page.get_by_role("button", name="Run model: Astra").click()
    page.get_by_role("menuitem").get_by_text("GPT-6.2 Sol Extended Preview", exact=True).click()
    page.get_by_role("button", name="Reasoning effort: medium").click()
    page.get_by_role("menuitem", name="high", exact=True).click()
    page.get_by_role("tab", name="State").click()

    # Full browser reload preserves scenario, model, reasoning effort, and viewer tab from localStorage
    page.reload()
    pw.expect(page.get_by_role("button", name="Scenario: Second")).to_be_visible()
    pw.expect(page.get_by_role("button", name="Run model: GPT-6.2 Sol Extended Preview")).to_be_visible()
    pw.expect(page.get_by_role("button", name="Reasoning effort: high")).to_be_visible()
    pw.expect(page.get_by_role("tab", name="State")).to_have_attribute("aria-selected", "true")

    # Settings -> About renders project-page layout and remembers last visited settings section
    page.goto(ROOT + "settings/about")
    about = page.get_by_role("region", name="About")
    pw.expect(about.get_by_role("heading", name="SIRA", exact=True)).to_be_visible()
    pw.expect(about).to_contain_text("Verifier-Guided Self-Improvement for Robot Agents")
    pw.expect(about.get_by_role("link", name="Project site")).to_be_visible()
    pw.expect(about.get_by_role("region", name="Architecture planes")).to_be_visible()
    pw.expect(about.get_by_role("region", name="Citation")).to_contain_text("@article{tiwater2026sira")

    page.goto(ROOT + "settings")
    pw.expect(about.get_by_role("heading", name="SIRA", exact=True)).to_be_visible()


def test_v2_operations_blackboard_es4_pillars_audit_and_benchmarks(console):
    page, _, _ = console
    page.route(
        "**/api/ops/episode",
        lambda r: r.fulfill(
            json={
                "running": False,
                "status": "completed",
                "episode_id": "ep_20261207_v2",
                "instruction": "Acquire green cylinder and verify tabletop placement.",
                "turn_idx": 2,
                "max_turns": 12,
                "elapsed_s": 5.4,
                "evidence_source": "simulator",
                "completion_readiness": {"declared_count": 1, "verified_count": 1, "ready_to_finish": True},
                "blackboard": {
                    "current_turn": 2,
                    "vars": {"target_id": "green_cylinder"},
                    "subgoals": [
                        {
                            "subgoal_id": "sg_pick_green",
                            "description": "Grasp green_cylinder cleanly",
                            "status": "verified",
                            "proof_cursor": {"epoch": 1, "revision": 8},
                            "proof_summary": "gripper hold confirmed",
                            "created_turn": 1,
                            "updated_turn": 2,
                        }
                    ],
                    "stations": [
                        {
                            "station_id": "st_home",
                            "base_world_xy_m": [0.0, 0.0],
                            "base_yaw_rad": 0.0,
                            "first_turn": 1,
                            "last_turn": 2,
                            "visit_count": 2,
                            "observed_entity_ids": ["green_cylinder"],
                            "blocked_directions": [],
                        }
                    ],
                    "failed_hotspots": [
                        {
                            "hotspot_id": "hs_1",
                            "action": "grasp_object",
                            "center_xyz_m": [0.32, -0.08, 0.98],
                            "fail_count": 1,
                            "last_reason": "swept_clearance_blocked",
                        }
                    ],
                    "turn_digest": [],
                },
                "turns": [
                    {
                        "turn": 1,
                        "code": "obs = mcp.get_scene_state()",
                        "is_draft": True,
                        "hardware_approval": False,
                        "trace": [{"action": "get_scene_state", "status": "ok"}],
                    },
                    {
                        "turn": 2,
                        "code": "mcp.grasp_object(target='green_cylinder')",
                        "is_draft": True,
                        "hardware_approval": False,
                        "result": {"done": True},
                        "trace": [{"action": "grasp_object", "status": "ok"}],
                    },
                ],
                "journal_entries": [],
                "recent_episodes": [],
            }
        ),
    )
    page.route(
        "**/api/spatial/state",
        lambda r: r.fulfill(
            json={
                "schema": "sira.spatial_state.v2",
                "observation_id": "fixture",
                "driver": "fixture",
                "evidence_source": "simulator",
                "cursor": {"epoch": 1, "revision": 8},
                "cameras": [],
                "sim_observer_available": True,
                "sim_view_available": False,
                "es4": {
                    "available": True,
                    "schema_version": 4,
                    "entities_3d": {
                        "green_cylinder": {
                            "entity_id": "green_cylinder",
                            "obb": {"center_xyz_m": [0.31, 0.04, 1.02], "extents_xyz_m": [0.03, 0.03, 0.07]},
                            "visibility": "verified",
                        },
                        "rear_mug": {
                            "entity_id": "rear_mug",
                            "obb": {"center_xyz_m": [0.42, 0.11, 1.04], "extents_xyz_m": [0.04, 0.04, 0.09]},
                            "visibility": "occluded",
                        },
                    },
                    "fallback_entities": [],
                    "relation_edges": [
                        {
                            "subject_id": "green_cylinder",
                            "object_id": "tabletop",
                            "relation": "supported_by",
                            "confidence": 0.96,
                        }
                    ],
                    "tracks_4d": {
                        "green_cylinder": {
                            "entity_id": "green_cylinder",
                            "samples": [{"centroid_xyz_m": [0.31, 0.04, 1.02]}],
                            "is_settling": False,
                        }
                    },
                    "surfaces": {},
                    "latest_clearance": {"decision": "clear", "min_clearance_m": 0.042, "observed_free_ratio": 0.97},
                },
            }
        ),
    )
    page.route(
        "**/api/audit/ledger",
        lambda r: r.fulfill(
            json={
                "ledger_path": "workspace/traces/self_audit_ledger.jsonl",
                "evidence_source": "simulator",
                "records": [],
                "journal_entries": [
                    {
                        "source_db": "episodes/ep_20261207_v2/intents.sqlite3",
                        "id": "wal-1",
                        "tool": "grasp_object",
                        "command_id": "cmd-grasp-1",
                        "status": "committed",
                        "spatial_cursor": {"epoch": 1, "revision": 8},
                        "latency_ms": 18.4,
                    }
                ],
                "mcp_safety": {
                    "tools_sha256": "deadbeef12345678",
                    "total_tools": 6,
                    "journaled_tools": ["grasp_object"],
                    "destructive_tools": [],
                    "read_only_tools": ["get_scene_state"],
                    "actuation_tools": ["grasp_object"],
                    "tools": [
                        {
                            "name": "grasp_object",
                            "read_only": False,
                            "idempotent": False,
                            "destructive": False,
                            "journaled": True,
                        }
                    ],
                },
            }
        ),
    )
    page.route(
        "**/api/benchmarks/overview",
        lambda r: r.fulfill(
            json={
                "schema": "sira.benchmarks_overview.v2",
                "leaderboard_progress": {
                    "as_of": "2026-12-07",
                    "leaderboards_summary": [
                        {
                            "id": "robocoliseum",
                            "name": "RoboColiseum",
                            "priority": "P1 · Promoted",
                            "official_url": "https://robocoliseum.example",
                            "official_metric": "Pass Rate",
                            "official_leader": "Baseline",
                            "sira_stage": "ES4 Swept Clearance + Blackboard",
                            "hardware": "Simulator",
                            "frozen_version": "sira-v2",
                            "status_kind": "active",
                        }
                    ],
                    "axes": [
                        {
                            "axis_id": "rc_main",
                            "group": "RoboColiseum",
                            "label_top": "High-Difficulty Manipulation",
                            "label_sub": "Unseen Perturbations",
                            "metric_label": "Success %",
                            "scale": 100,
                            "sira_value": 72.5,
                            "sira_version": "sira-v2 + es4",
                            "sample_text": "29/40",
                            "scope": "full_frozen",
                            "scope_label": "Full Frozen",
                            "leader_name": "Prior Leader",
                            "leader_value": 68.0,
                            "receipt_path": "robocoliseum/summary.json",
                        }
                    ],
                },
                "radar_views": {
                    "overall_radar": {
                        "title": "4-Leaderboard Total Score Radar",
                        "axes": [
                            {"axis_id": "ov_ladder", "group": "LADDER", "label_top": "P0 · LADDER", "label_sub": "3-Suite Mean", "metric_label": "SR %", "scale": 100, "sira_value": 57.2, "sira_version": "v2.4", "sample_text": "3 suites", "scope": "partial_unseen", "scope_label": "2 Full + 1 Lite", "leader_name": "Astra", "leader_value": 63.3},
                            {"axis_id": "ov_rc", "group": "RoboColiseum", "label_top": "P1 · RoboColiseum", "label_sub": "4-Board PBW", "metric_label": "PBW×100", "scale": 100, "sira_value": 35.0, "sira_version": "v3.9", "sample_text": "4 boards", "scope": "diagnostic", "scope_label": "5-Case", "leader_name": "Auriga", "leader_value": 42.3, "receipt_path": "robocoliseum/summary.json"},
                            {"axis_id": "ov_rd", "group": "RoboDojo", "label_top": "P2 · RoboDojo", "label_sub": "4-Dim Avg", "metric_label": "Score", "scale": 100, "sira_value": 27.1, "sira_version": "v2.1", "sample_text": "4 dims", "scope": "diagnostic", "scope_label": "Gate6", "leader_name": "WorldScape", "leader_value": 45.9},
                            {"axis_id": "ov_rc365", "group": "RoboCasa365", "label_top": "P3 · RoboCasa365", "label_sub": "Target50", "metric_label": "SR %", "scale": 100, "sira_value": 48.0, "sira_version": "v3.5", "sample_text": "3 splits", "scope": "diagnostic", "scope_label": "Composite", "leader_name": "HexaShell", "leader_value": 79.5},
                        ],
                    },
                    "board_radars": [
                        {
                            "board_id": "RoboColiseum",
                            "priority": "P1",
                            "title": "RoboColiseum · 4 Sub-Boards",
                            "subtitle": "v3.9 4-board equal PBW 35.0* vs #1 Auriga 42.3",
                            "axes": [
                                {"axis_id": "rc_f", "group": "RoboColiseum", "label_top": "FineManip", "label_sub": "Unseen", "metric_label": "PBW", "scale": 100, "sira_value": 37.0, "sira_version": "v5.4", "sample_text": "n=8", "scope": "partial_unseen", "scope_label": "Unseen", "leader_name": "Auriga", "leader_value": 60.7},
                                {"axis_id": "rc_w", "group": "RoboColiseum", "label_top": "WBC", "label_sub": "Mobile", "metric_label": "PBW", "scale": 100, "sira_value": 8.0, "sira_version": "v3.9", "sample_text": "n=1", "scope": "diagnostic", "scope_label": "5-Case", "leader_name": "Auriga", "leader_value": 51.5},
                                {"axis_id": "rc_c", "group": "RoboColiseum", "label_top": "CrSemb", "label_sub": "Cross", "metric_label": "PBW", "scale": 100, "sira_value": 16.0, "sira_version": "v3.9", "sample_text": "n=2", "scope": "diagnostic", "scope_label": "5-Case", "leader_name": "Auriga", "leader_value": 37.1},
                                {"axis_id": "rc_d", "group": "RoboColiseum", "label_top": "DexManip", "label_sub": "Dex", "metric_label": "PBW", "scale": 100, "sira_value": 16.0, "sira_version": "v3.9", "sample_text": "n=1", "scope": "diagnostic", "scope_label": "5-Case", "leader_name": "Auriga", "leader_value": 20.1},
                            ],
                        }
                    ],
                },
                "test_runs": [
                    {
                        "run_id": "robocoliseum:v3_9",
                        "recorded_utc": "2026-12-07T08:00:00Z",
                        "suite": "RoboColiseum",
                        "track": "High-Difficulty Manipulation",
                        "scope": "full_frozen",
                        "sira_version": "sira-v2 + es4",
                        "evidencescene_version": "4.10.1",
                        "evidence_source": "simulator",
                        "official_submission": False,
                        "metric_name": "Success %",
                        "score": 72.5,
                        "passed": 29,
                        "total": 40,
                        "receipt_path": "benchmarks/receipts/robocoliseum/summary.json",
                        "notes": "0 ES errors, swept clearance enabled",
                    }
                ],
                "m1_archive": {},
                "replay_bundles": [
                    {
                        "id": "robocoliseum/summary.json",
                        "kind": "leaderboard_receipt",
                        "group": "RoboColiseum",
                        "label": "RoboColiseum · High-Difficulty Manipulation",
                        "evidence_source": "simulator",
                        "official_submission": False,
                        "path": "robocoliseum/summary.json",
                    }
                ],
            }
        ),
    )
    page.route(
        "**/api/benchmarks/replay**",
        lambda r: r.fulfill(
            json={
                "kind": "leaderboard_receipt",
                "path": "robocoliseum/summary.json",
                "evidence_source": "simulator",
                "official_submission": False,
                "hardware_approval": False,
                "summary": {"passed": 29, "total": 40},
                "episodes": [{"task_id": "coliseum_drawer_01", "passed": True}],
                "notes_markdown": "ES4 Pillar 2 prevented occluded collision.",
            }
        ),
    )

    # 1. Default `/sira/` opens Stage 1. Online episode stays at /ops.
    page.goto(ROOT)
    pw.expect(page.get_by_role("region", name="Stage 1 charter")).to_be_visible()
    page.goto(ROOT + "ops")
    vp = page.get_by_label("Simulator observer viewport")
    vb = vp.bounding_box()
    cb = vp.locator("canvas").bounding_box()
    assert vb and cb and abs(cb["width"] - vb["width"]) < 2 and abs(cb["height"] - vb["height"]) < 2
    bb = page.get_by_role("region", name="Episode blackboard inspector")
    pw.expect(bb).to_be_visible()
    pw.expect(bb).to_contain_text("sg_pick_green")
    pw.expect(bb).to_contain_text("proof ep 1·rev 8")
    pw.expect(bb).to_contain_text("Draft — Not Hardware Approval")
    bb.get_by_role("option", name="T1").click()
    pw.expect(bb).to_contain_text("obs = mcp.get_scene_state()")

    # 2. SpatialStage ES4 Pillars tab surfaces epistemic visibility (`occluded`) & swept clearance
    page.get_by_role("tab", name="ES4 Pillars").click()
    stage = page.get_by_role("complementary", name="Live robot observation")
    pw.expect(stage).to_contain_text("rear_mug")
    pw.expect(stage).to_contain_text("occluded")

    # 3. Unified `/audit` view surfaces WAL Intent Journal + Spatial Cursor + Query-first policy
    page.get_by_role("link", name="Evidence", exact=True).click()
    pw.expect(page.get_by_text("cmd-grasp-1")).to_be_visible()
    pw.expect(page.get_by_text("ep 1 · rev 8")).to_be_visible()
    pw.expect(page.get_by_text("Query-first (no blind retry)")).to_be_visible()

    # 4. `/benchmarks` renders Overall Total Radar + Per-Leaderboard Sub-Radars + Gap + Unified Test Ledger + Replay
    page.get_by_role("link", name="Verify", exact=True).click()
    pw.expect(page.get_by_role("img", name="Overall four-leaderboard total score radar")).to_be_visible()
    pw.expect(page.get_by_role("img", name="RoboColiseum sub-dimension radar")).to_be_visible()
    pw.expect(page.get_by_role("region", name="Four-plane ownership")).to_be_visible()
    pw.expect(page.get_by_text("High-Difficulty Manipulation", exact=False)).to_be_visible()
    pw.expect(page.get_by_text("+4.5")).to_be_visible()
    page.get_by_role("tab", name="Unified Test Ledger (1)").click()
    ledger = page.get_by_role("region", name="Unified benchmark test ledger")
    pw.expect(ledger).to_contain_text("benchmarks/receipts/test-runs.jsonl")
    pw.expect(ledger).to_contain_text("0 ES errors, swept clearance enabled")
    ledger.get_by_role("button", name="Inspect").click()
    replay = page.get_by_role("region", name="Offline receipt and episode replay")
    pw.expect(replay).to_contain_text("0-Simulator Offline Replay")
    pw.expect(replay).to_contain_text("coliseum_drawer_01")
    pw.expect(replay).to_contain_text("ES4 Pillar 2 prevented occluded collision.")

