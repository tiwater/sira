"""Time a real browser selection through planner revalidation in the SO-101 simulator.

Run from the TRAX checkout with the console, EvidenceScene, MuJoCo, Playwright and Chromium installed.
"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from time import perf_counter_ns

import numpy as np
from playwright.sync_api import sync_playwright

from evidencescene.spatial_runtime import EvidenceSceneRuntime
from trax.config import SceneConfig
from trax.evidencescene_server import EvidenceSceneHTTPApp, create_evidencescene_server
from trax.mujoco_so101_driver import MuJoCoSO101HostDriver
from trax.sim_host_server import StandaloneSimHostApp, create_sim_host_server
from trax.ui.server import TraxUIApp, create_ui_server


def serve(stack, server):
    stack.callback(server.server_close)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    stack.callback(server.shutdown)
    return f"http://127.0.0.1:{server.server_port}"


def run(config, chromium, repeats):
    with ExitStack() as stack:
        driver = MuJoCoSO101HostDriver(config)
        stack.callback(driver.close)
        host = serve(stack, create_sim_host_server(StandaloneSimHostApp(driver), host="127.0.0.1", port=0))
        scene = EvidenceSceneHTTPApp(EvidenceSceneRuntime("sim_world"), sensor_host_url=host)
        service = serve(stack, create_evidencescene_server(scene, host="127.0.0.1", port=0))
        driver.set_evidencescene_url(service)
        temp = stack.enter_context(TemporaryDirectory())
        console = TraxUIApp(config, driver, Path(temp), evidencescene_url=service)
        stack.callback(console.close)
        ui = serve(stack, create_ui_server(console, host="127.0.0.1", port=0))
        pw = stack.enter_context(sync_playwright())
        browser = pw.chromium.launch(executable_path=chromium, args=[
            "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        stack.callback(browser.close)
        page = browser.new_page(viewport={"width": 960, "height": 720})
        page.goto(ui + "/trax/evidencescene/viewer")
        page.wait_for_function("window.__esViewer?.drawnView?.meshes.some(m => m.entity === 'fixed_tabletop')")
        results = []
        for i in range(2 * (1 + repeats)):
            entity = ("fixed_tabletop", "red_cylinder")[i % 2]
            # The camera pose and simulator scenario are fixed. Pick a visible pixel
            # near each projected object; include ray picking in the timed real click.
            pixel = page.evaluate("""id => {
                const v = window.__esViewer, rect = v.canvas.getBoundingClientRect();
                const goal = id === 'red_cylinder' ? v.snapshot.entities[id].world_m : [.34,-.09,1];
                const p = goal.map((n,i) => n-v.worldOrigin[i]), m = v.lastViewProj;
                const c = [0,1,2,3].map(i => m[i]*p[0]+m[4+i]*p[1]+m[8+i]*p[2]+m[12+i]);
                const x = rect.left + rect.width*(1+c[0]/c[3])/2;
                const y = rect.top + rect.height*(1-c[1]/c[3])/2;
                for (let j=-14; j<=14; j+=3) for (let k=-14; k<=14; k+=3) {
                    if (v._pickRenderedSurface(x+k,y+j)?.entity_id === id) return [x+k,y+j];
                }
                throw Error('No visible pixel for ' + id);
            }""", entity)
            page.locator(".settings-trigger").click()
            page.locator("#btn-pick").click()
            with page.expect_response(lambda r: r.url.endswith("/v1/select_surface")) as response:
                start = perf_counter_ns()
                page.mouse.click(*pixel)
            selected = response.value.json()
            if not selected["ok"] or selected["selected_surface_target"]["entity_id"] != entity:
                raise RuntimeError(f"Wrong selection for {entity}: {selected}")
            plan = driver.low_level_assess_spatial_requirements(task_mode="selected_point", expected_cursor=selected["cursor"])
            try:
                check = driver.low_level_revalidate_spatial_requirements(plan["assessment_id"])
                elapsed = (perf_counter_ns() - start) / 1e6
            finally:
                driver.low_level_release_assessment(plan["assessment_id"])
            expected = "hold" if entity == "red_cylinder" else "target_available"
            if check["decision"] != expected or check["cursor"] != selected["cursor"]:
                raise RuntimeError(f"Unexpected handoff for {entity}: {check}")
            if expected == "hold" and check["scene_point_m"] is not None:
                raise RuntimeError("Unobservable off-axis target returned coordinates")
            old = selected["selected_surface_target"]["source_cursor"]
            late = page.request.post(service + "/v1/select_surface", data={
                "entity_id": entity, "point_index": 0, "expected_cursor": old})
            if late.status != 409 or driver.get_spatial_snapshot_dict()["cursor"] != selected["cursor"]:
                raise RuntimeError("Stale click changed the selected target")
            page.wait_for_function("r => window.__esViewer.drawnView.cursor.revision === r",
                                   arg=selected["cursor"]["revision"])
            if i >= 2:
                results.append(dict(entity=entity, decision=check["decision"], stale_http=late.status,
                                    revision=selected["cursor"]["revision"], click_to_check_ms=round(elapsed, 3)))
        times = [r["click_to_check_ms"] for r in results]
        return {"backend": "TRAX SO-101 MuJoCo, loopback HTTP, Chromium SwiftShader",
                "chromium": browser.version, "operator": "scripted browser clicks", "warmup_clicks": 2,
                "p50_ms": float(np.percentile(times,50)), "p95_ms": float(np.percentile(times,95)), "rows": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("examples/single_cup_coffee_config.json"))
    parser.add_argument("--chromium")
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    print(json.dumps(run(SceneConfig.from_file(args.config), args.chromium, args.repeats), indent=2))
