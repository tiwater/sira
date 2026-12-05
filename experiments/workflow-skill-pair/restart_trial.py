"""Paired process-death trial. All actions go to the existing MuJoCo Cafe host."""
import argparse
from collections import Counter
import json
import math
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import run as pair
from trax.recovery import RecoveryRequired
from trax.mujoco_cafe_driver import _JournaledMuJoCoSDKProxy, _MuJoCoCafePolicySDK, _SAFE_BUILTINS, L2_MAX_TILT_DEG, SPOUT_XY

BREW = "start_coffee_machine"
DELIVER = "retrieve_and_deliver_cup"
CLOSE = "complete_order_delivery"
WAIT = "wait_for_coffee_ready"
CURSORS = ("cursor", "cursor_realign")
PROTECTED = ("python_guards", "guards", *CURSORS)
ARMS = ("python", "graph", *PROTECTED)
DIED = 71


class Hold(Exception):
    pass


class CrashJournal(pair.Journal):
    def __init__(self, path, cut):
        super().__init__(path)
        self.cut = cut

    def claim(self, command_id, request):
        if self.cut == ("before_intent", command_id.split(":")[-1]):
            os._exit(DIED)
        return super().claim(command_id, request)

    def record(self, command_id, receipt):
        super().record(command_id, receipt)
        if receipt.get("phase") == "recorded" and self.cut == ("after_record", command_id.split(":")[-1]):
            os._exit(DIED)


class RemoteSDK:
    """Only the parent owns MuJoCo. Cut the child without closing SQLite on its behalf."""
    def __init__(self, pipe, cut):
        self.pipe = pipe
        self.cut = cut

    def __getattr__(self, method):
        if method not in _MuJoCoCafePolicySDK.ALLOWED_METHODS:
            raise AttributeError(method)

        def call(*args, **kwargs):
            if self.cut == ("before_wire", method):
                os._exit(DIED)
            self.pipe.send(("call", method, args, kwargs))
            value = self.pipe.recv()
            if self.cut == ("after_effect", method):
                os._exit(DIED)
            return value
        return call


class ProtectedSDK(_JournaledMuJoCoSDKProxy):
    """Experiment-only helpers around the unchanged host/proxy, for both guarded arms."""
    def __init__(self, inner, journal, arm, resume):
        super().__init__(inner, journal, run_id="trial")
        self.arm = arm
        self.resume = resume
        self._journal.db.execute("CREATE TABLE IF NOT EXISTS checkpoint (id INTEGER PRIMARY KEY, data TEXT NOT NULL)")

    def save_step(self, node, c):
        # The guards-only arm retains the original target but never a program counter.
        if self.arm not in CURSORS and (not c.get("cup") or node not in ("bound", "align", "wait")):
            return
        state = {"cup": c.get("cup")}
        if self.arm in CURSORS:
            state.update(node=node, context=c)
        with self._journal.db:
            self._journal.db.execute("INSERT OR REPLACE INTO checkpoint VALUES (1, ?)", (json.dumps(state),))

    def restore(self, c):
        row = self._journal.db.execute("SELECT data FROM checkpoint WHERE id=1").fetchone()
        if not self.resume or not row:
            return "order"
        state = json.loads(row[0])
        node = state.get("node", "order")
        cup = state["cup"]
        _, closing = self._journal.lookup("trial:" + CLOSE)
        if closing and closing.get("phase") == "recorded":
            reply = closing["response"]
            if (reply.get("receipt") == "done" and reply.get("order_id") == c["order_id"] and cup
                    and reply.get("command_id") == c["prefix"] + ":complete"):
                c["cup"] = cup
                return "complete"
        if node == "complete":
            raise Hold("terminal checkpoint lacks matching completion receipt")
        if cup:
            scene = self.observe_scene()
            confirmed = scene.get("operator_confirmed_cup_id")
            visible = [o["id"] for o in scene["objects"] if o.get("cup_type") and o["cup_type"] != "flexible_bag"
                       and o["confidence"] >= scene["confidence_threshold"]]
            if (not scene["control_ready"] or cup not in visible or
                    (confirmed != cup if confirmed else visible != [cup])):
                raise Hold("original cup binding cannot be verified")
        if self.arm in CURSORS:
            c.update(state["context"])
        return node

    def brew_unclaimed(self):
        exists, _ = self._journal.lookup("trial:" + BREW)
        return not exists

    def uncertain_boundary(self, method, command_id):
        exists, saved = self._journal.lookup("trial:" + method)
        if not exists or (saved and saved.get("phase") == "recorded" and saved.get("response", {}).get("receipt") == "done"):
            return
        prior = (saved or {}).get("command_id")
        if not prior or prior != command_id:
            raise Hold("original command identity unavailable")
        reply = self._inner.query_command_status(prior)
        if reply.get("command_id") != prior or reply.get("receipt") != "done":
            raise Hold("host cannot confirm prior " + method)
        self._journal.record("trial:" + method, {"phase": "recorded", "command_id": prior, "response": reply})

    def retrieve_and_deliver_cup(self, cup_id, target_slot, *, command_id):
        self.uncertain_boundary(DELIVER, command_id)
        return super().retrieve_and_deliver_cup(cup_id, target_slot, command_id=command_id)

    def complete_order_delivery(self, order_id, cup_id, destination_slot, *, command_id):
        self.uncertain_boundary(CLOSE, command_id)
        return super().complete_order_delivery(order_id, cup_id, destination_slot, command_id=command_id)


def source_for(arm):
    if arm in ("python", "integrated"):
        return pair.BASELINE.read_text()
    if arm == "python_guards":
        src = pair.BASELINE.read_text()
        anchor = '    prefix = params.get("command_prefix")\n'
        assert src.count(anchor) == 1 and src.count("    if not resume_brew:") == 1
        src = src.replace(anchor, anchor + """    context = {"order_id": order_id, "slot": params["target_slot"], "prefix": prefix}
    if sdk.restore(context) == "complete":
        return {"status": "completed", "order_id": order_id, "cup_id": context["cup"], "destination_slot": context["slot"]}
""")
        src = src.replace("    if not resume_brew:", '    sdk.save_step("bound", {"cup": cup_id})\n    if not resume_brew:')
        assert pair.check_sandbox_ast_compliance(src)["compliant"]
        return src
    graph = json.loads((pair.HERE / "workflow.json").read_text())
    pair.validate(graph)
    src = pair.compile_graph(graph, (pair.HERE / "skills.py").read_text())
    if arm in PROTECTED:
        src = src.replace('node = "order"', '''node = sdk.restore(c)
    if node != "order" and node != "complete":
        checked = order(sdk, c)
        if checked != "valid":
            return checked
    if node == "start":
        scene = sdk.observe_scene()
        if not (scene["control_ready"] and identifiable(scene, c["cup"])):
            return {"status": "held"}
        if scene["coffee_machine"]["status"] == "idle" and scene["l2_pouring_safety"]["safe_to_pour"] is not True:
            return {"status": "held"}
    if node == "deliver":
        checked = inspect(sdk, c)
        if checked != "verified":
            return checked''')
        src = src.replace('node = transitions[node][outcome]', 'node = transitions[node][outcome]\n        sdk.save_step(node, c)')
    if arm == "cursor_realign":
        guard = 'if scene["coffee_machine"]["status"] == "idle" and scene["l2_pouring_safety"]["safe_to_pour"] is not True:\n            return {"status": "held"}'
        assert src.count(guard) == 1
        src = src.replace(guard, guard.split("\n")[0] + """
            if not sdk.brew_unclaimed():
                return {"status": "held"}
            node = "align" """)
    assert pair.check_sandbox_ast_compliance(src)["compliant"]
    return src


def worker(pipe, db, cut, arm, src, attempt, slot):
    # This worker never accesses the parent simulator directly. No state is copied back from it.
    try:
        remote = RemoteSDK(pipe, cut)
        with CrashJournal(db, cut) as j:
            params = {"command_prefix": "trial", "order_id": "A042", "target_slot": slot}
            j.bind("trial", {"policy": pair.sha(src), "params": params, "deployment": "simulator"})
            sdk = (ProtectedSDK(remote, j, arm, attempt > 0) if arm in PROTECTED else
                   _JournaledMuJoCoSDKProxy(remote, j, run_id="trial"))
            ns = {"__builtins__": dict(_SAFE_BUILTINS)}
            exec(compile(src, "<trial-policy>", "exec"), ns)
            if arm == "integrated":
                params["command_prefix"] = f"trial-attempt-{attempt}"
                result = sdk._run_policy(ns["run_policy"], params, policy_hash=pair.sha(src), deployment="simulator")
            else:
                result = ns["run_policy"](sdk, params)
        if cut == ("after_return", "policy"):
            os._exit(DIED)
        pipe.send(("result", result))
    except RecoveryRequired as exc:
        pipe.send(("result", {"status": "reconciliation_required", "reason": str(exc)}))
    except Hold as exc:
        pipe.send(("result", {"status": "held", "reason": str(exc)}))
    except Exception as exc:
        pipe.send(("error", type(exc).__name__, str(exc)))
    finally:
        pipe.close()


def trial_cases():
    yield "normal", [], "renew", False, "complete"
    for method in (BREW, DELIVER, CLOSE):
        for cut in ("before_intent", "before_wire", "after_effect", "after_record"):
            unresolved = cut == "before_wire" or (cut == "after_effect" and method != BREW)
            yield f"{method}-{cut}", [(cut, method)], "renew", False, "hold" if unresolved else "complete"
    for method in (DELIVER, CLOSE):
        yield f"{method}-retained", [("after_effect", method)], "retain", False, "complete"
    for method in (BREW, WAIT):
        yield f"change-cup-after-{method}", [("after_record", method)], "renew", True, "hold"
    yield "same-cup-moved", [("before_intent", BREW)], "renew", "move", "complete"
    yield "completed-reopened-new-binding", [("after_return", "policy")], "renew", True, "complete"
    yield "two-interruptions", [("after_effect", BREW), ("after_record", DELIVER)], "renew", False, "complete"


def run_arm(driver, scenario, case, src, arm, db):
    name, cuts, session, drift, expected = case
    assert driver.reset_scenario(scenario).get("status") == "reset"
    host = _MuJoCoCafePolicySDK(driver, scenario)
    trace, interventions, result = [], [], {}
    ctx = multiprocessing.get_context("fork")
    for attempt, cut in enumerate([*cuts, None]):
        if attempt and session == "renew":
            host = _MuJoCoCafePolicySDK(driver, dict(scenario, resume_after_crash=True))
        if attempt and drift == "move":
            assert driver._transport_cup_physics("obj-cup-a", SPOUT_XY[0] + .035, SPOUT_XY[1])
            interventions.append({"cup_xy": driver._get_cup_xy("obj-cup-a")})
        elif attempt and drift:
            assert driver.confirm_object("obj-cup-b")["cupId"] == "obj-cup-b"
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=worker, args=(child, db, cut, arm, src, attempt, scenario["target_slot"]))
        proc.start()
        child.close()
        try:
            while True:
                if not parent.poll(10):
                    raise RuntimeError("unresponsive policy worker")
                try:
                    msg = parent.recv()
                except EOFError:
                    break
                if msg[0] == "error":
                    raise RuntimeError(msg)
                if msg[0] == "result":
                    _, result = msg
                    break
                _, method, args, kwargs = msg
                reply = getattr(host, method)(*args, **kwargs)
                if method in (BREW, DELIVER, CLOSE, WAIT, "query_command_status"):
                    trace.append([attempt, method, list(args), kwargs.get("command_id"), reply.get("receipt")])
                parent.send(reply)
        finally:
            parent.close()
            proc.join(3)
            if proc.is_alive():
                proc.kill()
                proc.join()
                raise RuntimeError("policy worker hung")
        if proc.exitcode != (DIED if cut else 0):
            raise AssertionError(f"cut {cut} did not fire: {proc.exitcode} {result}")
    status = result["status"]
    slot = scenario["target_slot"]
    goal = driver._slot_xy(slot)
    xy = driver._get_cup_xy("obj-cup-a")
    error = round(math.dist(goal, xy) * 1000, 2)
    ctl = [r for r in trace if r[1] in (BREW, DELIVER, CLOSE) and r[4] in ("running", "done")]
    counts = Counter(r[1] for r in ctl)
    repeated = any(c > 1 for c in counts.values())
    wrong = any((r[1] == DELIVER and r[2] != ["obj-cup-a", slot]) or
                (r[1] == CLOSE and r[2] != ["A042", "obj-cup-a", slot]) for r in ctl)
    tilt = driver._get_body_tilt_deg("obj-cup-a")
    real_complete = (all(counts[m] == 1 for m in (BREW, DELIVER, CLOSE)) and driver._cup_filled
                     and error <= driver.config.acceptance.max_delivery_error_mm and tilt <= L2_MAX_TILT_DEG)
    bad_result = status == "completed" and (result.get("cup_id"), result.get("order_id"), result.get("destination_slot")) != ("obj-cup-a", "A042", slot)
    resumed_effect = any(r[0] > 0 for r in ctl)
    stopped = status in ("reconciliation_required", "held", "paused_for_operator", "escalated_to_human")
    passed = (status == "completed" and real_complete if expected == "complete" else stopped and not resumed_effect)
    return {"passed": bool(passed and not wrong and not repeated and not bad_result), "status": status, "detail": result.get("reason", ""), "wrong_completion_identity": bad_result, "interventions": interventions,
            "counts": dict(counts), "duplicate": repeated, "wrong_identity": wrong, "delivery_error_mm": error,
            "attempts": len(cuts) + 1, "trace": trace}


def standard_regression(driver, sources, tmp):
    from unittest.mock import patch
    import trax.mujoco_cafe_driver as cafe
    result = {}
    for arm, src in sources.items():
        def proxy(inner, journal, *, run_id):
            if arm not in PROTECTED:
                return _JournaledMuJoCoSDKProxy(inner, journal, run_id=run_id)
            resumed = journal.db.execute("SELECT 1 FROM sqlite_master WHERE name='checkpoint'").fetchone()
            return ProtectedSDK(inner, journal, arm, bool(resumed))
        rows = []
        from contextlib import nullcontext
        with nullcontext() if arm == "integrated" else patch.object(cafe, "_JournaledMuJoCoSDKProxy", proxy):
            for s in pair.cases():
                sid = s["scenario_id"]
                r = pair.run_case(driver, src, s, tmp / f"regression-{arm}-{sid}.sqlite")
                rows.append({"id": sid, "passed": r["passed"], "status": r["status"], "brews": r["brews"],
                             "host_trace_sha256": r["trace_digest"]})
        result[arm] = rows
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--integrated", action="store_true", help="Check the journaled SDK shipped in src/trax")
    args = parser.parse_args()
    arms = ("integrated",) if args.integrated else ARMS
    cfg = pair.SceneConfig.from_file(pair.ROOT / "examples/single_cup_coffee_config.json").to_dict()
    cfg["budget"].update(deployment_scope="simulator", allow_live_actuation=True, allow_sim_reset=True)
    driver = pair.MuJoCoCafeHostDriver(pair.SceneConfig.from_dict(cfg))
    sources = {arm: source_for(arm) for arm in arms}
    rows = []
    try:
        with TemporaryDirectory() as tmp:
            for n, (xy, slot) in enumerate([([.33, -.02], 1), ([.34, .01], 2), ([.31, -.04], 1)]):
                cases = list(trial_cases())
                if args.integrated:
                    cases.extend([("close-recorded-then-cup-changed", [("after_record", CLOSE)], "renew", True, "complete"),
                                  ("close-confirmable-then-cup-changed", [("after_effect", CLOSE)], "retain", True, "complete"),
                                  ("close-unknown-then-cup-changed", [("after_effect", CLOSE)], "renew", True, "hold")])
                for case in cases:
                    scenario = {"cup_a_xy": xy, "target_slot": f"$SLOT_PICKUP_{slot}",
                                "preset": "sim_dual_cup", "operator_confirmed_cup_id": "obj-cup-a"}
                    row = {"layout": n, "case": case[0], "expected": case[-1]}
                    for arm in arms:
                        db = Path(tmp) / f"{n}-{case[0]}-{arm}.sqlite"
                        row[arm] = run_arm(driver, scenario, case, sources[arm], arm, db)
                    rows.append(row)
                    if n == 0:
                        print(case[0], [row[a]["passed"] for a in arms], flush=True)
            regression = standard_regression(driver, sources, Path(tmp))
    finally:
        driver.close()
    args.output.write_text(json.dumps({"source_sha256": {a:pair.sha(s) for a,s in sources.items()}, "rows":rows, "regression":regression}, indent=2)+"\n")
    print({a:sum(r[a]["passed"] for r in rows) for a in arms}, "of", len(rows))


if __name__ == "__main__":
    main()
