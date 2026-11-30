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
    trigger = page.get_by_role("button", name="Switch robot: Robot A")
    trigger.click()
    panel = page.get_by_role("dialog", name="Switch robot")
    panel.get_by_role("button", name="Robot B Simulator").click()
    assert commands == []
    panel.get_by_role("button", name="Switch robot", exact=True).click()
    pw.expect(page.get_by_role("button", name="Switch robot: Robot B")).to_be_visible()
    assert commands == [{"target_id": "Robot B"}]
    assert page.url.endswith("/settings/appearance")
    page.get_by_role("button", name="Collapse navigation").click()
    page.get_by_role("button", name="Switch robot: Robot B").press("Enter")
    pw.expect(panel).to_be_visible()
    page.keyboard.press("Escape")
    pw.expect(panel).to_have_count(0)
