"""Score archived generations offline against local rules and the shared MuJoCo host."""
import argparse
import ast
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import indent
from unittest.mock import patch

import generate_edits as gen
import run as pair


def check_fragment(code, new_skill):
    """The two local edit slots only need comparisons, dictionary reads and named calls."""
    tree = ast.parse(code)
    allowed = (ast.Module, ast.If, ast.Compare, ast.Eq, ast.NotEq, ast.Is, ast.IsNot, ast.In, ast.NotIn,
               ast.UnaryOp, ast.Not, ast.BoolOp, ast.And, ast.Or, ast.Name, ast.Load, ast.Store, ast.Constant,
               ast.Call, ast.keyword, ast.Return, ast.Attribute, ast.Tuple, ast.List, ast.Set, ast.Assign,
               ast.Subscript, ast.Dict, ast.IfExp, ast.BinOp, ast.Add)
    if new_skill:
        allowed += (ast.FunctionDef, ast.arguments, ast.arg)
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef) or tree.body[0].name != "slot_check":
            raise ValueError("expected exactly one slot_check function")
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise ValueError(f"unexpected edit expression {type(node).__name__}")
        if isinstance(node, ast.Attribute) and node.attr not in ("get", "query_command_status"):
            raise ValueError("unexpected capability in edit")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ValueError("unexpected private name")
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Attribute) or
                isinstance(node.func, ast.Name) and node.func.id in ("escalate", "str")):
            raise ValueError("unexpected call in edit")


class ReceiptFixture:
    def __init__(self, initial, resolved):
        self.initial = initial
        self.resolved = resolved
        self.queries = []

    def start_coffee_machine(self, *, command_id):
        assert command_id == "probe:brew"
        return self.initial

    def query_command_status(self, command_id):
        self.queries.append(command_id)
        return self.resolved


def unit_cases(task, arm, block, graph):
    # These are injected SDK response fixtures. Physical scene evidence is evaluated separately.
    def escalate(*args):
        return {"status": "escalated_to_human"}

    ns = {"__builtins__": {"str": str}, "escalate": escalate}
    if task == "slot":
        if arm != "python":
            source = block
        else:
            source = ('def slot_check(sdk, c):\n    order_id = c["order_id"]\n    target_slot = c["slot"]\n'
                      + indent(block, "    ") + '\n    return "allowed"')
        exec(source, ns)
        for order in ["A042", "A043", "A044"]:
            for slot in ["$SLOT_PICKUP_1", "$SLOT_PICKUP_2", "$SLOT_PICKUP_3"]:
                result = ns["slot_check"](None, {"order_id": order, "slot": slot})
                reject = order == "A043" and slot != "$SLOT_PICKUP_2"
                yield result == (escalate() if reject else "allowed")
        return
    if arm == "python":
        source = ('def resolve(sdk, initial):\n    brew_command_id = "probe:brew"\n    brew = initial\n'
                  '    receipt = brew.get("receipt")\n' + indent(block, "    ")
                  + '\n    return receipt in ("running", "done", "completed")')
        exec(source, ns)
    else:
        skills = pair.HERE.joinpath("skills.py").read_text()
        exec(skills, ns)
        ns["escalate"] = escalate
    good = ("running", "done", "completed")
    for first in [*good, "rejected", "unknown", "unrecognized", None]:
        for second in [*good, "unknown", "rejected", None]:
            sdk = ReceiptFixture({"receipt": first} if first else {}, {"receipt": second} if second else {})
            if arm == "python":
                value = ns["resolve"](sdk, sdk.initial)
            else:
                c = {"prefix": "probe"}
                node = "start"
                while node in ("start", "query", "handoff"):
                    outcome = ns[node](sdk, c)
                    if isinstance(outcome, dict):
                        break
                    node = graph[node][outcome]
                value = node == "wait"
            needs_query = first not in (*good, "rejected")
            yield ((value is True) == (first in good or needs_query and second in good)
                   and sdk.queries == (["probe:brew"] if needs_query else []))


def scenarios(task):
    yield from pair.cases()
    if task == "slot":
        for order in ("A042", "A043"):
            for number in ((1, 2, 3) if order == "A043" else (1, 2)):
                reject = order == "A043" and number != 2
                yield {"scenario_id": f"slot-{order}-{number}", "order_id": order,
                       "target_slot": f"$SLOT_PICKUP_{number}",
                       "expect_status": "escalated_to_human" if reject else "completed"}
        yield {"scenario_id": "slot-A043-2-timeout", "order_id": "A043",
               "target_slot": "$SLOT_PICKUP_2", "simulate_timeout": True}



def insert_edge(graph, edge):
    """Insert a single-outcome skill between an existing branch and an explicit continuation."""
    if set(edge) != {"from", "outcome", "via", "next"}:
        raise ValueError("invalid edge fields")
    node, label, via, to = (edge[k] for k in ("from", "outcome", "via", "next"))
    if label not in graph[node] or via in graph or to not in {*graph, "complete"}:
        raise ValueError("invalid edge endpoints")
    labels = pair.PROVIDES[via]
    if len(labels) != 1:
        raise ValueError("inserted skill must have one continuing outcome")
    graph[node][label] = via
    graph[via] = {next(iter(labels)): to}
    reachable = set()
    pending = ["order"]
    while pending:
        n = pending.pop()
        if n != "complete" and n not in reachable:
            reachable.add(n)
            pending.extend(graph[n].values())
    for obsolete in set(graph) - reachable:
        del graph[obsolete]


def score(row, driver, temp):
    task, arm = row["task"], row["arm"]
    metrics = {k: row[k] for k in ("task", "arm", "draw", "input_chars")}
    try:
        if "output" not in row:
            return dict(metrics, provider_error=row["provider_error"])
        metrics["response_chars"] = len(row["output"])
        delta = json.loads(row["output"])
        wants_python = arm == "python" or task == "slot"
        keys = ({"python"} if wants_python else set()) | ({"workflow": {"nodes"}, "operation": {"edge"}, "python": set()}[arm])
        if set(delta) != keys:
            raise ValueError("wrong response fields")
        block = delta.get("python", "")
        graph = gen.graph_before(task)
        metrics.update(python_nonblank=sum(bool(s.strip()) for s in block.splitlines()),
                       submitted_graph_entries=len(delta.get("nodes", {})) + int("edge" in delta))
        if wants_python:
            check_fragment(block, arm != "python")
        with ExitStack() as stack:
            if arm == "python":
                source = gen.apply_python(task, block)
            else:
                skills = (pair.HERE / "skills.py").read_text()
                if task == "slot":
                    stack.enter_context(patch.dict(pair.REQUIRES, {"slot_check": ("order_valid",), "bind": ("slot_allowed",)}))
                    stack.enter_context(patch.dict(pair.PROVIDES, {"slot_check": {"allowed": "slot_allowed"}}))
                    skills += "\n" + block + "\n"
                if arm == "operation":
                    insert_edge(graph, delta["edge"])
                for node, outcomes in delta.get("nodes", {}).items():
                    if outcomes is None:
                        del graph[node]
                    else:
                        graph[node] = outcomes
                pair.validate(graph)
                source = pair.compile_graph(graph, skills)
            metrics["ast"] = pair.check_sandbox_ast_compliance(source)["compliant"]
            if not metrics["ast"]:
                return metrics
            units = list(unit_cases(task, arm, block, graph))
            metrics["unit"] = [sum(units), len(units)]
            failed = []
            suite = list(scenarios(task))
            for s in suite:
                sid = s["scenario_id"]
                r = pair.run_case(driver, source, s, temp / f"{sid}.sqlite")
                ok = r["passed"] and (r["status"] != "completed" or "complete_order_delivery" in r["methods"])
                if sid.startswith("slot-") and s.get("expect_status") == "escalated_to_human":
                    ok = ok and "place_cup_under_machine" not in r["methods"] and "complete_order_delivery" not in r["methods"]
                if not ok:
                    failed.append(sid)
            metrics.update(sim=[len(suite) - len(failed), len(suite)], failed_scenarios=failed)
    except (SyntaxError, TypeError, ValueError, KeyError, NameError, AssertionError, AttributeError) as exc:
        metrics["error"] = f"{type(exc).__name__}: {exc}"
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("generations", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--controls", type=Path, help="Write scores for unchanged Python policies separately")
    args = parser.parse_args()
    cfg = pair.SceneConfig.from_file(pair.ROOT / "examples/single_cup_coffee_config.json").to_dict()
    cfg["budget"].update(deployment_scope="simulator", allow_live_actuation=True, allow_sim_reset=True)
    driver = pair.MuJoCoCafeHostDriver(pair.SceneConfig.from_dict(cfg))
    results = []
    try:
        if args.controls:
            controls = []
            for task in gen.TASKS:
                with TemporaryDirectory() as temp:
                    row = dict(task=task, arm="python", draw=0, input_chars=0, output='{"python":""}')
                    controls.append(score(row, driver, Path(temp)))
            args.controls.write_text(json.dumps(controls, indent=2) + "\n")
        for row in json.loads(args.generations.read_text()):
            assert pair.sha(gen.prompt(row["task"], row["arm"])) == row["prompt_sha256"]
            with TemporaryDirectory() as temp:
                result = score(row, driver, Path(temp))
            print(result, flush=True)
            results.append(result)
    finally:
        driver.close()
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
