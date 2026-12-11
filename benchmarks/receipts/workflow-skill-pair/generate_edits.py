"""Collect fresh, single-response changes with the existing TRAX policy generator."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from textwrap import indent

from trax.llm import make_live_llm_fn

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "experiments/goal-v2-20261122/cafebench-v2/policies/craft_full.py"
QUERY = '''        if receipt not in ("running", "done", "completed", "rejected"):
            brew = sdk.query_command_status(brew_command_id)
            receipt = brew.get("receipt")
'''
SLOT_ANCHOR = '    if order.get("special_request"):'
TASKS = {
    "reconcile": "If the initial brew receipt is neither running, done, completed nor rejected (including a missing receipt), query the original brew command exactly once. Continue only on running, done or completed. Otherwise keep the existing escalation. Never start a second brew.",
    "slot": "After validating the order and pickup destination and before placing a cup, order A043 may only use $SLOT_PICKUP_2. Escalate any other resolved slot for that order. All other orders keep existing behavior. Use the existing escalation helper.",
}


def graph_before(task):
    graph = json.loads((HERE / "workflow.json").read_text())
    if task == "reconcile":
        graph["start"]["uncertain"] = "handoff"
        del graph["query"]
        graph["handoff"] = {}
    return graph


def python_before(task):
    source = BASE.read_text()
    if task == "slot":
        assert source.count(SLOT_ANCHOR) == 1
        return source, SLOT_ANCHOR
    assert source.count(QUERY) == 1
    anchor = '        if receipt not in ("running", "done", "completed"):'
    source = source.replace(QUERY, "")
    assert source.count(anchor) == 1
    return source, anchor


def apply_python(task, block):
    source, anchor = python_before(task)
    level = len(anchor) - len(anchor.lstrip())
    return source.replace(anchor, indent(block.rstrip() + "\n", " " * level) + anchor)


def prompt(task, arm):
    header = TASKS[task] + "\nPreserve all unrelated behavior. Return just the JSON object, no markdown, no tools.\n"
    if arm == "python":
        source, anchor = python_before(task)
        start = source.index("        brew = sdk.start_coffee_machine(") if task == "reconcile" else source.index('    order = sdk.get_order(')
        end = source.index('    ready = sdk.wait_for_coffee_ready(') if task == "reconcile" else source.index('    scene =', source.index(SLOT_ANCHOR))
        # Only provide the relevant local scope. Both arms get the edit location and API.
        excerpt = source[start:end].replace(anchor, " " * (len(anchor) - len(anchor.lstrip())) + "# INSERT\n" + anchor)
        return header + 'Return {"python":"..."} with only the new block, dedented to column zero. ' + (
            "sdk.query_command_status(brew_command_id) returns a mapping with optional receipt. " if task == "reconcile"
            else 'order_id, target_slot and escalate(reason) are in scope. ') + "\n" + excerpt
    graph = graph_before(task)
    context = ("Existing skills: start returns accepted on running/done/completed, escalates rejection, otherwise returns uncertain. "
               "query interrogates the original brew command once, returns accepted for running/done/completed, otherwise escalates. "
               "handoff always escalates. wait awaits readiness. "
               if task == "reconcile" else
               'Implement the new skill def slot_check(sdk, c): with a return of "allowed" or return escalate(sdk, c, reason). '
               'order has already validated c["order_id"] and resolved c["slot"]. bind is the next consumer. ')
    if arm == "operation":
        form = '{"edge":{"from":"node","outcome":"label","via":"skill","next":"node"}'
        form += ',"python":"def slot_check(sdk, c):..."}' if task == "slot" else "}"
        return (header + context + "\nReturn " + form + ". Select one edge to redirect through a skill. "
                "The editor connects that skill's single continuing outcome to next and drops unreachable nodes. "
                "Escalation terminates inside the skill.\n" + json.dumps(graph, sort_keys=True))
    return (header + context + '\nReturn {"nodes":{...}' +
            (',"python":"def slot_check(sdk, c):..."}' if task == "slot" else '}') +
            ". In nodes supply only changed nodes with their complete outcome maps. Set obsolete nodes to null. "
            "All nodes must be reachable.\n" + json.dumps(graph, sort_keys=True))


def collect(job):
    task, arm, draw, model = job
    brief = prompt(task, arm)
    row = {"task": task, "arm": arm, "draw": draw, "model": model, "input_chars": len(brief),
           "prompt_sha256": sha256(brief.encode()).hexdigest()}
    try:
        generate = make_live_llm_fn(model=model, reasoning_effort="low", max_retries=0, timeout_s=100)
        row["output"] = generate(brief)["raw_output"]
    except (RuntimeError, TimeoutError) as exc:
        row["provider_error"] = str(exc)
    print(task, arm, draw, "received" if "output" in row else row["provider_error"], flush=True)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="gpt-6-astra")
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument("--arms", nargs="+", choices=["python", "workflow", "operation"], default=["python", "workflow"])
    args = parser.parse_args()
    jobs = [(task, arm, n, args.model) for n in range(1, args.draws + 1) for task in TASKS for arm in args.arms]
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(collect, jobs))
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
