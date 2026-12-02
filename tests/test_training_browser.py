"""Browser regressions against a built UI and intercepted fixture responses.

Build with npm run build --prefix ui and install Playwright Chromium before running.
"""
import os
from pathlib import Path
from urllib.parse import urlparse

import pytest

pw = pytest.importorskip("playwright.sync_api")
DIST = Path(__file__).resolve().parents[1] / "ui/python/trax_console/static/dist"
ROOT = "http://localhost/trax/"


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
        browser = playwright.chromium.launch(executable_path=os.getenv("TRAX_TEST_CHROMIUM"), args=["--enable-unsafe-swiftshader"])
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        page.on("pageerror", lambda err: errors.append(str(err)))

        def serve(route):
            path = urlparse(route.request.url).path.removeprefix("/trax/")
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
                return route.fulfill(json=data, headers={"X-Trax-Observation-Id": "fixture"})
            if path == "api/sim-scene/poses":
                controls["poses"] += 1
                return route.fulfill(json=dict(geom_ids=[], pos=[], quat=[]), headers={"X-Trax-Observation-Id": "fixture"})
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
    page.get_by_role("link", name="Train", exact=True).click()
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
    summary = page.locator("summary").filter(has_text="Probe 1 ·")
    pw.expect(summary).to_be_focused()
    assert summary.evaluate("el => el.parentElement.open")
    page.go_back()
    assert "probe=" not in page.url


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

    def handle_exec(route):
        sub = urlparse(route.request.url).path.removeprefix("/trax/api/execution/")
        if sub == "state":
            return route.fulfill(json=exec_state)
        if sub == "takeover":
            exec_state["state"] = "operator_control"
            exec_state["takeover_id"] = "tk-1"
            exec_state["host_authority"] = {"control_owner": "operator", "stopped": True, "step_seq": 14}
            return route.fulfill(json={"ok": True, "status": "host_confirmed_takeover"})
        if sub == "select_target":
            oid = route.request.post_data_json["object_id"]
            exec_state["selected_target"] = {"object_id": oid, "world_m": [0.33, 0.07, 1.035], "step_seq": 14}
            return route.fulfill(json={"ok": True, "status": "target_highlighted"})
        if sub == "pick_selected":
            exec_state["verified_hold"] = True
            exec_state["grasped_object_id"] = "green_cylinder"
            return route.fulfill(json={"ok": True, "status": "picked_and_verified", "verified_hold": True})
        if sub == "return_control":
            exec_state["state"] = "completed_assisted"
            exec_state["pending_proposal"] = None
            exec_state["human_interventions"] = 1
            exec_state["unresolved_skill_defects"] = 1
            exec_state["last_result"] = {
                "status": "completed_assisted",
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

    # Navigate to dedicated Execution page via sidebar and verify WebGL canvas is preserved
    page.get_by_role("link", name="Execution", exact=True).click()
    assert page.url.endswith("/execution")
    assert canvas.evaluate("el => el === window.sharedExecCanvas")

    # Verify policy intent banner shows wrong-object target (`red_cylinder`) before takeover
    pw.expect(page.get_by_text("Proposed target: red_cylinder")).to_be_visible()

    # Click single `Take over` action -> host confirms operator control
    page.get_by_role("button", name="Take over", exact=True).click()
    pw.expect(page.get_by_text("Host-confirmed operator control")).to_be_visible()

    # Select target (`green_cylinder`) -> confirm highlight -> click `Pick up` -> verify grasp
    page.get_by_role("option", name="green_cylinder xyz: [0.330, 0.070, 1.035]").click()
    pw.expect(page.get_by_text("Highlighted: green_cylinder")).to_be_visible()
    page.get_by_role("button", name="Pick up", exact=True).click()
    pw.expect(page.get_by_text("Verified grasp: robot holds `green_cylinder`")).to_be_visible()

    # Return control -> completes job & records unresolved skill-defect correction
    page.get_by_role("button", name="Return control & finish job").click()
    pw.expect(page.get_by_text("Assisted completion (1 intervention — skill defect still open)")).to_be_visible()
    pw.expect(page.get_by_role("button", name="Compile & verify unaided skill")).to_be_enabled()

