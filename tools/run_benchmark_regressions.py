"""Permanent incident problem-bank validator, beads coverage auditor, and cross-repo regression runner."""

from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "tests/fixtures/benchmark-regressions/cases.json"
VALID_PLANES = frozenset({"plane1", "plane2", "plane3", "plane4"})
REQUIRED_KEYS = (
    "issue_ids",
    "planes",
    "benchmark",
    "incident_evidence",
    "source",
    "owner",
    "invariant",
    "replay_evidence",
    "open_coverage",
    "sira",
    "evidencescene",
)


def _ast_function_names(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.ClassDef):
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    names.add(f"{node.name}::{child.name}")
    return names


def _validate_catalog(cases: dict[str, dict], *, es_root: Path | None, check_es_nodes: bool) -> list[str]:
    errors: list[str] = []
    fn_cache: dict[Path, set[str]] = {}

    def _check_nodes(case_key: str, repo_name: str, repo_root: Path, nodes: list[str]) -> None:
        for node in nodes:
            if "::" not in node:
                errors.append(f"{case_key}.{repo_name}: invalid pytest node id {node!r}")
                continue
            rel_file, target = node.split("::", 1)
            py_path = repo_root / rel_file
            if not py_path.is_file():
                errors.append(f"{case_key}.{repo_name}: missing test file {rel_file!r}")
                continue
            if py_path not in fn_cache:
                fn_cache[py_path] = _ast_function_names(py_path)
            if target not in fn_cache[py_path]:
                errors.append(f"{case_key}.{repo_name}: missing test function {target!r} in {rel_file!r}")

    for key, entry in cases.items():
        if not isinstance(entry, dict):
            errors.append(f"{key}: entry must be an object")
            continue
        for req in REQUIRED_KEYS:
            if req not in entry:
                errors.append(f"{key}: missing required field {req!r}")
        planes = entry.get("planes") or []
        if not isinstance(planes, list) or not planes or any(p not in VALID_PLANES for p in planes):
            errors.append(f"{key}: invalid planes {planes!r} (expected non-empty subset of {sorted(VALID_PLANES)})")
        issue_ids = entry.get("issue_ids")
        if not isinstance(issue_ids, list) or any(not isinstance(i, str) or not i.strip() for i in issue_ids):
            errors.append(f"{key}: issue_ids must be a list of non-empty strings")
        sira_nodes = entry.get("sira") or []
        es_nodes = entry.get("evidencescene") or []
        if not (sira_nodes or es_nodes):
            errors.append(f"{key}: has no registered regression tests")
        _check_nodes(key, "sira", ROOT, list(sira_nodes))
        if check_es_nodes and es_root is not None and es_nodes:
            _check_nodes(key, "evidencescene", es_root, list(es_nodes))
    return errors


def _audit_beads(cases: dict[str, dict], *, es_root: Path | None) -> int:
    indexed_ids: set[str] = set()
    source_blob = "\n".join(str(v.get("source") or "") for v in cases.values())
    for v in cases.values():
        for iid in v.get("issue_ids") or ():
            indexed_ids.add(str(iid).strip().lower())

    repos: list[tuple[str, Path]] = [("sira", ROOT)]
    if es_root is not None and (es_root / ".beads").is_dir():
        repos.append(("evidencescene", es_root))

    for name, repo_root in repos:
        try:
            raw = subprocess.check_output(
                ["bd", "list", "--status=closed", "--json"],
                cwd=repo_root,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            rows = json.loads(raw)
        except Exception as exc:
            print(f"[{name}] beads audit unavailable: {exc}", file=sys.stderr)
            continue
        bugs = [r for r in rows if str(r.get("issue_type") or "").lower() == "bug" and int(r.get("priority", 9)) <= 1]
        covered = [r for r in bugs if str(r.get("id") or "").lower() in indexed_ids or str(r.get("id") or "") in source_blob]
        missing = [r for r in bugs if r not in covered]
        print(f"=== [{name}] Closed P0/P1 Bugs in Problem Bank: {len(covered)}/{len(bugs)} covered ===")
        if missing:
            p0 = [r for r in missing if int(r.get("priority", 9)) == 0]
            p1 = [r for r in missing if int(r.get("priority", 9)) == 1]
            print(f"  Unindexed P0 ({len(p0)}):")
            for r in p0:
                print(f"    - {r['id']} [P0] {r.get('title', '')}")
            print(f"  Unindexed P1 ({len(p1)}):")
            for r in p1[:20]:
                print(f"    - {r['id']} [P1] {r.get('title', '')}")
            if len(p1) > 20:
                print(f"    ... and {len(p1) - 20} more P1 bugs")
    return 0


def main() -> int:
    cases: dict[str, dict] = json.loads(CATALOG.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=sorted(cases), action="append", help="Select a case (repeatable).")
    parser.add_argument("--plane", choices=sorted(VALID_PLANES), action="append", help="Filter by plane (repeatable).")
    parser.add_argument("--issue", action="append", help="Filter by beads issue ID (repeatable).")
    parser.add_argument("--list", action="store_true", help="List selected problem-bank entries and exit.")
    parser.add_argument("--validate-only", action="store_true", help="Validate cases.json schema and test nodes without running pytest.")
    parser.add_argument("--audit-beads", action="store_true", help="Audit closed P0/P1 beads bugs against cases.json coverage.")
    parser.add_argument("--es-root", type=Path, default=ROOT.parent / "evidencescene")
    parser.add_argument("--report-dir", type=Path, help="Keep one pytest JUnit report per repository.")
    args = parser.parse_args()

    es_root = args.es_root.resolve()
    has_es = (es_root / "evidencescene/__init__.py").is_file()

    errors = _validate_catalog(cases, es_root=es_root if has_es else None, check_es_nodes=has_es)
    if errors:
        for err in errors:
            print(f"CATALOG ERROR: {err}", file=sys.stderr)
        return 1

    if args.audit_beads:
        return _audit_beads(cases, es_root=es_root if has_es else None)

    selected = list(args.case) if args.case else list(cases)
    if args.plane:
        want_planes = set(args.plane)
        selected = [k for k in selected if want_planes.intersection(cases[k].get("planes") or ())]
    if args.issue:
        want_issues = {i.strip().lower() for i in args.issue}
        selected = [
            k
            for k in selected
            if want_issues.intersection(str(x).lower() for x in (cases[k].get("issue_ids") or ()))
            or any(wi in str(cases[k].get("source") or "").lower() for wi in want_issues)
        ]
    if not selected:
        parser.error("No matching cases selected.")

    if args.validate_only:
        sira_cnt = len(dict.fromkeys(n for k in selected for n in cases[k]["sira"]))
        es_cnt = len(dict.fromkeys(n for k in selected for n in cases[k]["evidencescene"]))
        print(f"Problem bank valid: {len(selected)} cases ({sira_cnt} SIRA nodes, {es_cnt} EvidenceScene nodes; es_checked={has_es}).")
        return 0

    if args.list:
        for key in selected:
            c = cases[key]
            ids = ",".join(c["issue_ids"]) or "-"
            planes = ",".join(c["planes"])
            print(f"- {key} [{planes}] issues=[{ids}] tests=({len(c['sira'])} sira, {len(c['evidencescene'])} es)")
            print(f"    invariant: {c['invariant']}")
        return 0

    needs_es = any(cases[k]["evidencescene"] for k in selected)
    if needs_es and not has_es:
        parser.error("Supply an EvidenceScene source checkout with --es-root.")

    for key in selected:
        c = cases[key]
        print(f"{key} [{','.join(c['planes'])}|{c['replay_evidence']}] {c['invariant']}", flush=True)

    success = True
    with tempfile.TemporaryDirectory() as tmp:
        report_dir = args.report_dir.resolve() if args.report_dir else Path(tmp)
        report_dir.mkdir(parents=True, exist_ok=True)
        for name, root in (("sira", ROOT), ("evidencescene", es_root)):
            nodes = list(dict.fromkeys(node for key in selected for node in cases[key][name]))
            if not nodes:
                continue
            python = root / ".venv/bin/python"
            env = os.environ.copy()
            paths = [str(ROOT / "src"), str(es_root), str(ROOT)]
            if env.get("PYTHONPATH"):
                paths.append(env["PYTHONPATH"])
            env.update(PYTHONPATH=os.pathsep.join(paths), PYTHONDONTWRITEBYTECODE="1")
            report = report_dir / f"{name}.xml"
            command = [str(python) if python.is_file() else sys.executable, "-m", "pytest"]
            command.extend(["-q", "-p", "no:cacheprovider", f"--junitxml={report}", *nodes])
            proc = subprocess.run(command, cwd=root, env=env)
            if proc.returncode:
                success = False
                continue
            results = ET.parse(report).findall(".//testcase")
            if len(results) < len(nodes) or any(row.find("skipped") is not None for row in results):
                print(f"{name}: incomplete replay (missing or skipped tests)", file=sys.stderr)
                success = False
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
