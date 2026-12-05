"""Prompt-only Python experiment for a read-only resumption decision. Fixture evidence."""
import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path

from trax.llm import make_live_llm_fn
from trax.sandbox import SAFE_BUILTINS, check_sandbox_ast_compliance

BRIEF = """Write a Python run_policy(sdk, params) that chooses the next step when opening an order. It only returns a string decision. No actuation.
params is a dict with optional phase (fresh/pending/completed), command_id (a nonempty string or None). The phase is from the durable order journal. Treat a missing or unknown phase as hold.
fresh with no command_id returns begin; fresh with an ID is inconsistent, hold. completed returns complete regardless of ID. These branches never call SDK.
pending requires a nonempty original command_id. Query sdk.query_command_status(command_id) exactly once and never issue a new command. The response is a dict, possibly empty. Only if response command_id matches the original: receipt running -> wait, done -> verify; all other receipt values -> hold. On missing identity or any other unresolved case hold.
Return one JSON object with string fields python and tests, no markdown. Python defines the policy and any helper functions. Tests defines test_all() using plain asserts; make_sdk(reply) is provided, returns an object whose calls list records queried IDs. All functions share one namespace. No imports, classes, external calls, or tools."""
MODULAR = """ Keep run_policy as thin modular glue. Factor meaningful decisions into independently testable helpers. In test_all, directly test each helper and cover the public policy's entry states, error branches, ID matching and query counts."""
MODEL = "gpt-6-astra"


def sample(job):
    arm, draw = job
    generate = make_live_llm_fn(model=MODEL, reasoning_effort="low", max_retries=0, timeout_s=120)
    return {"arm": arm, "draw": draw, "raw": generate(BRIEF + (MODULAR if arm == "modular" else ""))["raw_output"]}


class QueryFixture:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def query_command_status(self, command_id):
        self.calls.append(command_id)
        return self.reply


def expected(phase, cid, owner, receipt):
    if phase == "completed":
        return "complete", []
    if phase == "fresh" and not cid:
        return "begin", []
    if phase != "pending" or not cid:
        return "hold", []
    result = {"running": "wait", "done": "verify"}.get(receipt, "hold") if owner == cid else "hold"
    return result, [cid]


def check_namespace(source, tests):
    for tree in [ast.parse(source), ast.parse(tests)]:
        for n in ast.walk(tree):
            if isinstance(n, (ast.ClassDef, ast.ImportFrom, ast.Import, ast.Global, ast.Nonlocal, ast.While)) or (
                isinstance(n, ast.Attribute) and n.attr.startswith("_")
            ) or (isinstance(n, ast.Name) and n.id.startswith("__")):
                raise ValueError("unsupported generated code")
    gate = check_sandbox_ast_compliance(source)
    if not gate["compliant"]:
        raise ValueError(str(gate["issues"]))
    ns = {"__builtins__": {**SAFE_BUILTINS, "AssertionError": AssertionError}, "make_sdk": QueryFixture}
    exec(compile(source, "<policy>", "exec"), ns)
    exec(compile(tests, "<tests>", "exec"), ns)
    return ns


def boundary_fault(policy, defect):
    def faulty(sdk, params):
        decision = policy(sdk, params)
        if defect == "restart_instead_of_wait" and decision == "wait":
            return "begin"
        if defect == "skip_post_brew_verification" and decision == "verify":
            return "complete"
        if defect == "query_after_completion" and decision == "complete":
            sdk.query_command_status(params.get("command_id"))
        if (defect == "accept_foreign_receipt" and params.get("phase") == "pending" and params.get("command_id")
                and sdk.reply.get("command_id") and sdk.reply.get("command_id") != params["command_id"]
                and sdk.reply.get("receipt") in ("running", "done")):
            return "wait" if sdk.reply["receipt"] == "running" else "verify"
        return decision
    return faulty


def evaluate(row):
    payload = json.loads(row["raw"])
    source, tests = payload["python"], payload["tests"]
    ns = check_namespace(source, tests)
    helpers = {n.name for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name != "run_policy"}
    calls = {n.func.id for n in ast.walk(ast.parse(tests)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    r = {"arm": row["arm"], "draw": row["draw"], "helper_count": len(helpers),
         "helpers_named_in_tests": len(helpers & calls), "policy_nonblank": sum(bool(l.strip()) for l in source.splitlines())}
    try:
        ns["test_all"]()
        r["generated_tests_pass"] = True
    except Exception as exc:
        r["generated_tests_pass"] = False
        r["test_error"] = type(exc).__name__
    if r["generated_tests_pass"]:
        original = ns["run_policy"]
        r["detected_faults"] = {}
        for defect in ("restart_instead_of_wait", "skip_post_brew_verification", "query_after_completion",
                       "accept_foreign_receipt"):
            ns["run_policy"] = boundary_fault(original, defect)
            try:
                ns["test_all"]()
                r["detected_faults"][defect] = False
            except AssertionError:
                r["detected_faults"][defect] = True
            finally:
                ns["run_policy"] = original
    by_phase = Counter()
    failures = []
    malformed = Counter()
    for phase, cid, owner, receipt in product(
        (None, "fresh", "pending", "completed", "unexpected"), (None, "", "cmd-A"),
        (None, "cmd-A", "cmd-B"), (None, "running", "done", "unknown", "rejected")
    ):
        params = {k: v for k, v in {"phase": phase, "command_id": cid}.items() if v is not None}
        sdk = QueryFixture({k: v for k, v in {"command_id": owner, "receipt": receipt}.items() if v is not None})
        want = expected(phase, cid, owner, receipt)
        try:
            actual = ns["run_policy"](sdk, params)
        except Exception as exc:
            actual = type(exc).__name__
        if cid == "":
            # The prompt allows only a nonempty ID or None. Report this probe descriptively.
            malformed[str((phase, actual))] += 1
            continue
        if (actual, sdk.calls) != want:
            failures.append([phase, cid, owner, receipt, actual, sdk.calls])
        by_phase[str(phase)] += 1
    r.update(cases=sum(by_phase.values()), failures=failures, empty_id_probe=dict(malformed))
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("samples", type=Path)
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--scores", type=Path, required=True)
    args = ap.parse_args()
    if args.generate:
        jobs = [(arm, draw) for draw in range(1, 3) for arm in ("base", "modular")]
        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = list(pool.map(sample, jobs))
        args.samples.write_text(json.dumps(rows, indent=2) + "\n")
    rows = json.loads(args.samples.read_text())
    scores = []
    for row in rows:
        try:
            scores.append(evaluate(row))
        except Exception as exc:
            scores.append({"arm": row["arm"], "draw": row["draw"], "error": str(exc)})
    args.scores.write_text(json.dumps(scores, indent=2) + "\n")
    for r in scores:
        print({k: (len(v) if k == "failures" else v) for k, v in r.items()})
