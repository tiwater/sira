#!/usr/bin/env python3
"""Static AST & lexical architecture boundary checker for SIRA (`make check-arch`).

Enforces production layer invariants on every CI run:
  1. Core pure-stdlib invariant (optional MuJoCo/perception adapters explicitly allowlisted)
  2. Strict one-way UI isolation (`src/sira/*.py` never imports `sira.ui` or `sira_console`)
  3. Clean UI boundary (`ui/python/sira_console/**/*.py` never imports private `_symbols`, `coffee_loop`, or `benchmarks`)
  4. Embodiment- & domain-agnostic core (`mcp_protocol`, `plugin`, `sandbox`, `attribution`,
     `agent_engine`, `knowledge_base` contain zero hardcoded robot model or coffee terms
     and zero benchmark imports)

LOC ratchets are advisory (non-blocking warnings, operator decision 2026-12-11); file-count, allowlist,
and purity violations still fail the run.
"""
from __future__ import annotations

import ast
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SIRA_SRC = REPO_ROOT / "src" / "sira"
SIRA_UI = REPO_ROOT / "ui" / "python" / "sira_console"
BENCHMARKS_DIR = REPO_ROOT / "benchmarks"
DRIVERS_DIR = BENCHMARKS_DIR / "drivers"

# Ratchet-locked legacy benchmark adapters (LOC & file counts may ONLY decrease, never increase — AGENTS.md §3).
LEGACY_BENCHMARK_LOC_RATCHETS: dict[str, tuple[tuple[str, ...], int]] = {
    "benchmarks/robodojo": (("robodojo/*.py",), 28065),
    "benchmarks/robocoliseum": (("robocoliseum/*.py",), 3238),
    "benchmarks/robocasa365": (("robocasa365*.py",), 0),
    "benchmarks/ladder": (("ladder*.py", "ladder_policies/*.py"), 7461),
}
LEGACY_NON_DRIVER_BENCHMARK_MAX_FILES = 147
LEGACY_NON_DRIVER_BENCHMARK_MAX_LOC = 59093
LEGACY_RECEIPTS_PY_MAX_FILES = 393
LEGACY_RECEIPTS_PY_MAX_LOC = 84062
LEGACY_LADDER_POLICIES_MAX_FILES = 3
LEGACY_LADDER_POLICIES_MAX_LOC = 1083

ALLOWED_PLANE1_DRIVER_FILES = frozenset(
    {
        "__init__.py",
        "_ladder_arm.py",
        "ladder_robolab_driver.py",
        "ladder_robotarena_driver.py",
        "ladder_simpler_driver.py",
        "robocoliseum_driver.py",
    }
)
FORBIDDEN_DRIVER_IMPORT_PREFIXES = (
    "cv2",
    "torch",
    "transformers",
    "openai",
    "anthropic",
    "sam3",
    "sira.llm",
    "sira.agent_engine",
    "sira.sandbox",
    "sira.canonical_mcp_host",
)

# Ratchet-locked legacy vision adapter files in src/sira/ (prevent smuggling benchmark code into old files).
LEGACY_SIRA_VISION_RATCHETS: dict[str, int] = {
    "visual_planning.py": 135,
    "visual_binding.py": 105,
    "dino_wm_adapter.py": 732,
}

# Explicit src/sira/*.py module allowlist & LOC ceilings (sira-jn0, AGENTS.md §3).
ALLOWED_SIRA_CORE_MODULES = frozenset(
    {
        "__init__.py",
        "__main__.py",
        # Six First-Class Domain Primitives & Universal CaP Prompt
        "objective.py",
        "embodied_world.py",
        "evolution_engine.py",
        "knowledge_base.py",
        "governed_runtime.py",
        "execution_evidence.py",
        "universal_prompt.py",
        # Plane 3 Canonical MCP & EvidenceScene Bridge
        "robot_driver.py",
        "canonical_mcp_host.py",
        "evidencescene_bridge.py",
        "evidencescene_client.py",
        "mcp_protocol.py",
        "remote_mcp_driver.py",
        "zenoh_mcp_driver.py",
        # Plane 4 Governance, AST Sandbox, Attribution, Journal & Audit Core
        "robo_std.py",
        "sandbox.py",
        "attribution.py",
        "journal.py",
        "self_audit.py",
        "repair_screener.py",
        "probing.py",
        "hitl.py",
        "workspace_registry.py",
        "llm.py",
        "backends.py",
        "model_profiles.py",
        "agent_engine.py",
        "episode_state.py",
        "online_controller.py",
        "execution_guards.py",
        "contact_guard.py",
        "contracts.py",
        "spatial_contract.py",
        "world_model_contract.py",
        "manipulation_contract.py",
        "kinematics_helpers.py",
        "trajectory_blending.py",
        "dual_arm_scheduler.py",
        "open_vocab_recall.py",
        # Built-in CLI, UI Console Facades & Paper Reproducibility Drivers
        "acceptance.py",
        "autonomy.py",
        "benchmark.py",
        "cli.py",
        "coffee_loop.py",
        "config.py",
        "dev_loop.py",
        "dino_wm_adapter.py",
        "edge_adapter.py",
        "embodiments.py",
        "engine_api.py",
        "fixtures.py",
        "host_driver.py",
        "mujoco_cafe_driver.py",
        "mujoco_realman_cafe_driver.py",
        "mujoco_robosuite_driver.py",
        "mujoco_so101_driver.py",
        "mujoco_towel_driver.py",
        "operations.py",
        "plugin.py",
        "policy.py",
        "portability.py",
        "profiler.py",
        "recorded_driver.py",
        "recovery.py",
        "regression.py",
        "release.py",
        "review_settings.py",
        "rollout_review.py",
        "runtime.py",
        "sim_host_server.py",
        "skills.py",
        "teaching.py",
        "visual_binding.py",
        "visual_planning.py",
        "workcell.py",
    }
)
# Re-baselined (2026-12-09, operator sign-off) after the canonical Plane-3/Plane-4 capability
# additions for sira-2ss / sira-y98 / sira-uo7 / sira-zsv / sira-5wn, the nested es_query_affordances
# contract (sira-0pd) and dynamic MCP-callable AST checking; ceilings may only ratchet down.
# Operator decision (2026-12-10): the LOC ratchets are GUIDANCE, not a hard gate. Re-baselined to land the four
# P0 sandbox security fixes (policy-visible proxy facade, format-field escape gate, args-based duplicate-intent
# key, journal claim honoured + definitive rejection is not an unknown physical outcome) and Stage-1 exposure
# recording for every entry path. Per-file numbers keep a small headroom; they should still trend down.
# Operator decision (2026-12-11): LOC ratchets are ADVISORY — violations print a non-blocking warning instead of
# failing CI, so a ceiling with no headroom can no longer block a legitimate change. File-count, allowlist, and
# purity gates stay blocking. Re-baselined to keep the EvidenceScene v2 client read plane complete after the
# /v1 -> /v2 port (changes, entities, scene delta, contact verification restored); +55 LOC headroom.
SIRA_CORE_MAX_TOTAL_LOC = 56780
SIRA_CORE_FILE_LOC_CEILINGS: dict[str, int] = {
    "objective.py": 320,
    "embodied_world.py": 380,
    "evolution_engine.py": 815,  # +30: validated contract evidence carried across repairs
    "governed_runtime.py": 460,
    "execution_evidence.py": 300,
    "universal_prompt.py": 60,
    "robo_std.py": 700,
    "robot_driver.py": 200,
    "canonical_mcp_host.py": 1960,  # +25: capture-bound camera mount binding for viewpoint reachability  # +90: semantic tools, passthroughs, dual verdict, viewpoint reachability
    "evidencescene_bridge.py": 3880,
    "agent_engine.py": 3870,
    "sandbox.py": 1735,  # +10: opaque policy-visible journal handle (blind boundary)  # +20: pending-unknown reconciliation (policy-dispatched id, terminal-outcome rule)
    "knowledge_base.py": 1150,
}

# Paper-reproducibility built-in demo drivers grandfathered from new-MCP macro scan.
LEGACY_MCP_GRANDFATHERED_FILES = frozenset(
    {
        "host_driver.py",
        "mujoco_cafe_driver.py",
        "mujoco_so101_driver.py",
        "mujoco_robosuite_driver.py",
        "mujoco_towel_driver.py",
    }
)

# Forbidden composite manipulation macro & task-shaped vision tool prefixes/names (AGENTS.md §3).
FORBIDDEN_MCP_TOOL_PREFIXES = (
    "pick_",
    "place_",
    "grasp_",
    "push_",
    "pull_",
    "insert_",
    "stack_",
    "pour_",
    "wm_verify_",
    "wm_capture_",
)
FORBIDDEN_MCP_TOOL_EXACT = frozenset(
    {
        "spiral_seat",
        "retract_clear_view",
        "measure_planar_alignment",
        "estimate_heading_axis",
        "plan_push_strokes",
        "plan_receptacle_slots",
        "detect_objects",
        "detect_object_parts",
        "classify_crop",
    }
)

NEW_DRIVER_MAX_LOC = 800
CANONICAL_TOOL_DESC_MAX_CHARS = 200
CANONICAL_ACTUATION_HANDLER_MAX_LOC = 120
UNIVERSAL_PROMPT_MAX_LINES = 60
UNIVERSAL_PROMPT_MAX_CHARS = 4000
UNIVERSAL_PROMPT_FORBIDDEN_NOUNS = (
    "bowl",
    "bottle",
    "sneaker",
    "flap",
    "carrot",
    "spoon",
    "coin",
    "t-shape",
    "45 deg",
    "turn 1",
)
ACTUATION_FORBIDDEN_VISION_TOKENS = frozenset({"cv2", "PIL", "Image", "rgb_u8", "camera_rgb", "render_overlay"})

OPTIONAL_SIM_FILES = frozenset(
    {
        "mujoco_cafe_driver.py",
        "mujoco_realman_cafe_driver.py",
        "mujoco_so101_driver.py",
        "mujoco_robosuite_driver.py",
        "mujoco_towel_driver.py",
        "evidencescene_bridge.py",
        "visual_planning.py",
        "visual_binding.py",
        "dino_wm_adapter.py",
        "zenoh_mcp_driver.py",
    }
)
# Only lazy CLI entrypoints and the built-in MuJoCo cloth UI demo wrapper may touch `benchmarks`.
BENCHMARK_IMPORT_EXEMPT_FILES = frozenset({"cli.py", "mujoco_towel_driver.py"})
STDLIB_PLUS_LOCAL = set(sys.stdlib_module_names) | {"sira", "__future__"}

AGNOSTIC_CORE_FILES = (
    "objective.py",
    "embodied_world.py",
    "evolution_engine.py",
    "governed_runtime.py",
    "execution_evidence.py",
    "plugin.py",
    "mcp_protocol.py",
    "workspace_registry.py",
    "robot_driver.py",
    "universal_prompt.py",
    "canonical_mcp_host.py",
    "robo_std.py",
    "remote_mcp_driver.py",
    "zenoh_mcp_driver.py",
    "spatial_contract.py",
    "world_model_contract.py",
    "manipulation_contract.py",
    "contact_guard.py",
    "trajectory_blending.py",
    "dual_arm_scheduler.py",
    "execution_guards.py",
    "evidencescene_client.py",
    "evidencescene_bridge.py",
    "episode_state.py",
    "online_controller.py",
    "open_vocab_recall.py",
    "kinematics_helpers.py",
    "visual_binding.py",
    "visual_planning.py",
    "dino_wm_adapter.py",
    "rollout_review.py",
    "sandbox.py",
    "attribution.py",
    "agent_engine.py",
    "knowledge_base.py",
    "llm.py",
    "self_audit.py",
    "hitl.py",
)

FORBIDDEN_DOMAIN_TOKENS = (
    # Legacy SO-101 / coffee domain tokens
    "so101",
    "shoulder_pan",
    "start_coffee_machine",
    "place_cup_under_machine",
    "recenter_cup_under_spout",
    "espresso_machine",
    "OVEN_REQUIRED_METHODS",
    # Benchmark suites & robot embodiment tokens prohibited in general core
    "robocasa",
    "robocoliseum",
    "robodojo",
    "simplerenv",
    "libero",
    "geniesim",
    "robotarena",
    "robolab",
    "pandaomron",
    "arx5",
    "widowx",
    "agibot",
    "ladder-home",
    # Smuggled benchmark object / task / helper tokens
    "yellow_cube",
    "orange_red_block",
    "sweep_blocks",
    "push_t",
    "pack_objects_into_box",
    "plan_corridor_egress_waypoints",
    "build_libero_camera_observations",
    "panda_wrist_valid_mask",
)


def _iter_imports(tree: ast.AST) -> list[tuple[int, str, list[str]]]:
    rows: list[tuple[int, str, list[str]]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                rows.append((getattr(node, "lineno", 0), alias.name, []))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            names = [a.name for a in node.names]
            prefix = "." * node.level + mod
            rows.append((getattr(node, "lineno", 0), prefix, names))
    return rows


def _is_forbidden_mcp_tool_name(name: str) -> bool:
    low = str(name or "").strip().lower()
    if low in FORBIDDEN_MCP_TOOL_EXACT:
        return True
    return any(low.startswith(pref) for pref in FORBIDDEN_MCP_TOOL_PREFIXES)


def _const_str(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _const_str(node.left)
        right = _const_str(node.right)
        if left is not None and right is not None:
            return left + right
    return None


def _check_mcp_tool_specs(tree: ast.AST, rel_path: str, *, enforce_desc_cap: bool, errors: list[str]) -> None:
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        fn_name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
        if fn_name not in ("McpToolSpec", "MCP" + "ToolSpec", "register_es_tool"):
            continue
        kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
        name_val = _const_str(kw.get("name")) or (_const_str(node.args[0]) if node.args else None)
        if name_val and _is_forbidden_mcp_tool_name(name_val):
            errors.append(
                f"[forbidden-macro] {rel_path}:{getattr(node, 'lineno', 0)} declares forbidden manipulation/task MCP tool `{name_val}`"
            )
        if enforce_desc_cap:
            desc_val = _const_str(kw.get("description")) or (_const_str(node.args[1]) if len(node.args) > 1 else None)
            if desc_val is not None and len(desc_val) > CANONICAL_TOOL_DESC_MAX_CHARS:
                errors.append(
                    f"[tool-desc-cap] {rel_path}:{getattr(node, 'lineno', 0)} tool `{name_val or '?'}` description is {len(desc_val)} chars (> {CANONICAL_TOOL_DESC_MAX_CHARS})"
                )


def _check_single_promotion_entry(errors: list[str]) -> None:
    """EKB `main` may be published ONLY by the Six-Primitive trunk (+ HITL correction distillation).

    `docs/self-improvement.md` §2 fixes ONE Stage-1 trunk (`EvolutionEngine`) and ONE promotion entry. A parallel
    legacy loop that can mint a frozen Stage-2 skill under a weaker gate is an evaluation-integrity hole.
    """
    allowed = {("evolution_engine.py", "evolve"), ("agent_engine.py", "compile_and_verify_from_correction_sync")}
    for scan_dir in (SIRA_SRC, REPO_ROOT / "tools"):
        if not scan_dir.is_dir():
            continue
        for py_path in sorted(scan_dir.rglob("*.py")):
            if "__pycache__" in py_path.parts:
                continue
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            parent: dict[int, ast.AST] = {}
            for node in ast.walk(tree):
                for child in ast.iter_child_nodes(node):
                    parent[id(child)] = node
            for call in [c for c in ast.walk(tree) if isinstance(c, ast.Call)
                         and isinstance(c.func, ast.Attribute) and c.func.attr == "promote_verified_skill_to_main"]:
                node, enclosing = call, set()
                while id(node) in parent:
                    node = parent[id(node)]
                    if isinstance(node, ast.FunctionDef):
                        enclosing.add(node.name)
                if not any((py_path.name, fn_name) in allowed for fn_name in enclosing):
                    rel = py_path.as_posix() if REPO_ROOT not in py_path.parents else py_path.relative_to(REPO_ROOT).as_posix()
                    errors.append(
                        f"[single-promotion-entry] {rel}:{call.lineno} "
                        f"`promote_verified_skill_to_main` outside the trunk (enclosing={sorted(enclosing) or ['<module>']})"
                    )


def _check_scored_dispatch(runner: ast.FunctionDef, engine: ast.AST, errors: list[str]) -> None:
    def calls(node, method):
        return [sub for sub in ast.walk(node) if isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute) and sub.func.attr == method]

    def qualified(call, receiver):
        return isinstance(call.func.value, ast.Name) and call.func.value.id == receiver

    dispatch = calls(runner, "execute_compiled_policy")
    case_loops = [node for node in runner.body if isinstance(node, ast.For)
                  and any(isinstance(n, ast.Name) and n.id == "eval_tasks" for n in ast.walk(node.iter))]
    if (len(dispatch) != 1 or not qualified(dispatch[0], "SiraAgentEngine")
            or not any(isinstance(stmt, ast.Assign) and stmt.value is dispatch[0]
                       for loop in case_loops for stmt in loop.body)):
        errors.append("[six-primitive-wiring] each scored case must directly dispatch once through SiraAgentEngine.execute_compiled_policy")
    methods = [fn for cls in engine.body if isinstance(cls, ast.ClassDef) and cls.name == "SiraAgentEngine"
               for fn in cls.body if isinstance(fn, ast.FunctionDef) and fn.name == "execute_compiled_policy"]
    delegated = calls(methods[0], "execute_episode") if len(methods) == 1 else []
    if len(delegated) == 1 and qualified(delegated[0], "episode_runtime"):
        for stmt in methods[0].body:
            if isinstance(stmt, ast.If) and any(isinstance(n, ast.Name) and n.id == "episode_runtime"
                                                for n in ast.walk(stmt.test)):
                if isinstance(stmt.body[-1], ast.Return) and stmt.body[-1].value is delegated[0]:
                    return
    errors.append("[six-primitive-wiring] compiled scored branch must return one episode_runtime.execute_episode dispatch")


def _check_two_phase_cap_gates(errors: list[str], advisories: list[str]) -> None:
    # 5: Legacy benchmarks/ strict +0 file ratchet across ALL non-driver files (AGENTS.md §3).
    # LOC ratchets are ADVISORY (operator decision 2026-12-11): they print a non-blocking warning so a
    # ceiling with no headroom cannot fail CI; file-count, allowlist, and purity gates stay blocking.
    if BENCHMARKS_DIR.is_dir():
        for label, patterns, max_loc in (
            (k, v[0], v[1]) for k, v in LEGACY_BENCHMARK_LOC_RATCHETS.items()
        ):
            files = sorted({p for pat in patterns for p in BENCHMARKS_DIR.glob(pat) if p.is_file()})
            total_loc = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in files)
            if total_loc > max_loc:
                advisories.append(
                    f"[bench-ratchet] {label} is {total_loc} LOC (advisory ratchet cap {max_loc} LOC; legacy adapters should only shrink)"
                )
        non_driver_py = sorted(
            p
            for p in BENCHMARKS_DIR.rglob("*.py")
            if p.is_file()
            and "drivers" not in p.relative_to(BENCHMARKS_DIR).parts
            and "receipts" not in p.relative_to(BENCHMARKS_DIR).parts
            and "__pycache__" not in p.parts
        )
        if len(non_driver_py) > LEGACY_NON_DRIVER_BENCHMARK_MAX_FILES:
            errors.append(
                f"[bench-no-new-files] benchmarks/ (non-driver) has {len(non_driver_py)} .py files "
                f"(exceeds frozen cap {LEGACY_NON_DRIVER_BENCHMARK_MAX_FILES}; new benchmark scripts are forbidden)"
            )
        non_driver_loc = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in non_driver_py)
        if non_driver_loc > LEGACY_NON_DRIVER_BENCHMARK_MAX_LOC:
            advisories.append(
                f"[bench-total-ratchet] benchmarks/ (non-driver) is {non_driver_loc} LOC "
                f"(advisory ratchet cap {LEGACY_NON_DRIVER_BENCHMARK_MAX_LOC} LOC)"
            )
        for p in non_driver_py:
            rel_parts = p.relative_to(BENCHMARKS_DIR).parts
            for part in rel_parts[:-1]:
                if part.endswith("_policies") and part != "ladder_policies":
                    errors.append(
                        f"[bench-no-static-policies] Handwritten policy directory `{part}` is forbidden ({p.relative_to(REPO_ROOT).as_posix()})"
                    )
        rec_dir = BENCHMARKS_DIR / "receipts"
        if rec_dir.is_dir():
            rec_py = sorted(p for p in rec_dir.rglob("*.py") if p.is_file() and "__pycache__" not in p.parts)
            rec_loc = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in rec_py)
            if len(rec_py) > LEGACY_RECEIPTS_PY_MAX_FILES:
                errors.append(
                    f"[bench-receipts-frozen] benchmarks/receipts has {len(rec_py)} .py files "
                    f"(frozen historical paper archive cap: {LEGACY_RECEIPTS_PY_MAX_FILES} files)"
                )
            if rec_loc > LEGACY_RECEIPTS_PY_MAX_LOC:
                advisories.append(
                    f"[bench-receipts-loc] benchmarks/receipts is {rec_loc} LOC "
                    f"(advisory ratchet cap: {LEGACY_RECEIPTS_PY_MAX_LOC} LOC)"
                )
        lp_dir = BENCHMARKS_DIR / "ladder_policies"
        if lp_dir.is_dir():
            lp_files = sorted(p for p in lp_dir.glob("*.py") if p.is_file())
            lp_loc = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in lp_files)
            if len(lp_files) > LEGACY_LADDER_POLICIES_MAX_FILES:
                errors.append(
                    f"[bench-static-policies-frozen] benchmarks/ladder_policies has {len(lp_files)} files "
                    f"(frozen cap: {LEGACY_LADDER_POLICIES_MAX_FILES} files)"
                )
            if lp_loc > LEGACY_LADDER_POLICIES_MAX_LOC:
                advisories.append(
                    f"[bench-static-policies-loc] benchmarks/ladder_policies is {lp_loc} LOC "
                    f"(advisory ratchet cap: {LEGACY_LADDER_POLICIES_MAX_LOC} LOC)"
                )

    # 6: Explicit src/sira/ module allowlist, per-file LOC caps, total LOC ceiling, and vision ratchets (sira-jn0)
    if SIRA_SRC.is_dir():
        sira_py_files = sorted(p for p in SIRA_SRC.rglob("*.py") if "__pycache__" not in p.parts)
        total_sira_loc = 0
        for p in sira_py_files:
            rel_sira = p.relative_to(SIRA_SRC).as_posix()
            if rel_sira not in ALLOWED_SIRA_CORE_MODULES:
                errors.append(
                    f"[sira-core-allowlist] src/sira/{rel_sira} is not in ALLOWED_SIRA_CORE_MODULES (requires architectural sign-off)"
                )
            loc = len(p.read_text(encoding="utf-8").splitlines())
            total_sira_loc += loc
            file_cap = SIRA_CORE_FILE_LOC_CEILINGS.get(rel_sira)
            if file_cap is not None and loc > file_cap:
                advisories.append(
                    f"[sira-core-file-loc] src/sira/{rel_sira} is {loc} LOC (advisory ceiling {file_cap} LOC)"
                )
        if total_sira_loc > SIRA_CORE_MAX_TOTAL_LOC:
            advisories.append(
                f"[sira-core-total-loc] src/sira/ total is {total_sira_loc} LOC (advisory ceiling {SIRA_CORE_MAX_TOTAL_LOC} LOC)"
            )
    for fname, max_loc in LEGACY_SIRA_VISION_RATCHETS.items():
        path = SIRA_SRC / fname
        if path.is_file():
            loc = len(path.read_text(encoding="utf-8").splitlines())
            if loc > max_loc:
                advisories.append(
                    f"[sira-vision-ratchet] src/sira/{fname} is {loc} LOC (advisory ratchet cap {max_loc} LOC)"
                )

    # 7: Forbidden composite manipulation macros across non-grandfathered src/sira/*.py
    for path in sorted(SIRA_SRC.glob("*.py")):
        if path.name in LEGACY_MCP_GRANDFATHERED_FILES:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        _check_mcp_tool_specs(
            tree,
            f"src/sira/{path.name}",
            enforce_desc_cap=(path.name == "canonical_mcp_host.py"),
            errors=errors,
        )

    # 8: New Plane-1 thin drivers under benchmarks/drivers/*.py (<= 800 LOC, allowlisted files, 0 MCP/vision/LLM/prompts)
    if DRIVERS_DIR.is_dir():
        for path in sorted(DRIVERS_DIR.rglob("*.py")):
            rel_driver = path.relative_to(DRIVERS_DIR).as_posix()
            rel = path.relative_to(REPO_ROOT).as_posix()
            if rel_driver not in ALLOWED_PLANE1_DRIVER_FILES:
                errors.append(
                    f"[driver-allowlist] {rel} is not in ALLOWED_PLANE1_DRIVER_FILES (requires operator architectural sign-off; no helper splitting)"
                )
            if path.name == "__init__.py":
                continue
            src = path.read_text(encoding="utf-8")
            loc = len(src.splitlines())
            if loc > NEW_DRIVER_MAX_LOC:
                errors.append(f"[driver-loc] {rel} is {loc} LOC (must be <= {NEW_DRIVER_MAX_LOC} LOC)")
            tree = ast.parse(src, filename=str(path))
            _check_mcp_tool_specs(tree, rel, enforce_desc_cap=True, errors=errors)
            for lineno, mod, _ in _iter_imports(tree):
                clean_mod = mod.lstrip(".")
                if any(clean_mod == pref or clean_mod.startswith(pref + ".") for pref in FORBIDDEN_DRIVER_IMPORT_PREFIXES):
                    errors.append(
                        f"[driver-purity] {rel}:{lineno} Plane-1 driver must not import vision/LLM/engine module `{mod}`"
                    )
            for node in ast.walk(tree):
                if isinstance(node, ast.Name) and node.id in ("McpServer", "McpToolSpec", "MCP" + "Server", "MCP" + "ToolSpec"):
                    errors.append(f"[driver-no-mcp] {rel}:{getattr(node, 'lineno', 0)} Plane-1 driver must not reference `{node.id}`")
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and (
                            target.id.endswith("_SYSTEM_PROMPT") or target.id == "SYSTEM_INSTRUCTIONS"
                        ):
                            errors.append(
                                f"[driver-no-prompt] {rel}:{getattr(node, 'lineno', 0)} Plane-1 driver must not define strategy prompt `{target.id}`"
                            )

    # 9: Universal CaP prompt purity & size gate (`src/sira/universal_prompt.py` + `src/sira/agent_engine.py` live prompts)
    prompt_path = SIRA_SRC / "universal_prompt.py"
    if prompt_path.is_file():
        psrc = prompt_path.read_text(encoding="utf-8")
        ptree = ast.parse(psrc, filename=str(prompt_path))
        for node in ast.walk(ptree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and "PROMPT" in target.id:
                        val = _const_str(node.value)
                        if val is not None:
                            n_lines = len(val.splitlines())
                            if n_lines > UNIVERSAL_PROMPT_MAX_LINES or len(val) > UNIVERSAL_PROMPT_MAX_CHARS:
                                errors.append(
                                    f"[prompt-cap] src/sira/universal_prompt.py `{target.id}` is {n_lines} lines / {len(val)} chars "
                                    f"(max {UNIVERSAL_PROMPT_MAX_LINES} lines / {UNIVERSAL_PROMPT_MAX_CHARS} chars)"
                                )
                            low_val = val.lower()
                            for noun in UNIVERSAL_PROMPT_FORBIDDEN_NOUNS:
                                if noun in low_val:
                                    errors.append(
                                        f"[prompt-purity] src/sira/universal_prompt.py `{target.id}` contains coaching token `{noun}`"
                                    )

    engine_path = SIRA_SRC / "agent_engine.py"
    if engine_path.is_file():
        esrc = engine_path.read_text(encoding="utf-8")
        etree = ast.parse(esrc, filename=str(engine_path))
        banned_prompt_phrases = (
            *UNIVERSAL_PROMPT_FORBIDDEN_NOUNS,
            "grasp retention",
            "drop slots",
            "surface/rim",
            "recommended_viewpoint_xyz_m",
            "handle/rim",
            "precision grasp/place",
        )
        for node in ast.walk(etree):
            if isinstance(node, ast.FunctionDef) and node.name in (
                "_build_explore_prompt",
                "_build_compile_prompt",
                "optimize_speed_sync",
            ):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        low_s = sub.value.lower()
                        for phrase in banned_prompt_phrases:
                            if phrase in low_s:
                                errors.append(
                                    f"[prompt-purity] src/sira/agent_engine.py:{getattr(sub, 'lineno', node.lineno)} "
                                    f"`{node.name}` contains manipulation/coaching token `{phrase}`"
                                )

    # 10: Actuation handler purity check in src/sira/canonical_mcp_host.py (when present)
    host_path = SIRA_SRC / "canonical_mcp_host.py"
    if host_path.is_file():
        hsrc = host_path.read_text(encoding="utf-8")
        htree = ast.parse(hsrc, filename=str(host_path))
        for node in ast.walk(htree):
            if isinstance(node, ast.FunctionDef) and node.name.startswith(
                ("_handle_move_", "_handle_set_gripper", "_handle_set_body", "_handle_go_home", "_handle_hold")
            ):
                fn_loc = (getattr(node, "end_lineno", node.lineno) - node.lineno) + 1
                if fn_loc > CANONICAL_ACTUATION_HANDLER_MAX_LOC:
                    errors.append(
                        f"[actuation-loc] src/sira/canonical_mcp_host.py:{node.lineno} `{node.name}` is {fn_loc} LOC "
                        f"(max {CANONICAL_ACTUATION_HANDLER_MAX_LOC} LOC)"
                    )
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name) and sub.id in ACTUATION_FORBIDDEN_VISION_TOKENS:
                        errors.append(
                            f"[actuation-no-rgb] src/sira/canonical_mcp_host.py:{getattr(sub, 'lineno', node.lineno)} "
                            f"`{node.name}` must not access vision/RGB symbol `{sub.id}`"
                        )
                    if isinstance(sub, ast.Attribute) and sub.attr in ACTUATION_FORBIDDEN_VISION_TOKENS:
                        errors.append(
                            f"[actuation-no-rgb] src/sira/canonical_mcp_host.py:{getattr(sub, 'lineno', node.lineno)} "
                            f"`{node.name}` must not access vision/RGB attribute `{sub.attr}`"
                        )
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and sub.value in ACTUATION_FORBIDDEN_VISION_TOKENS:
                        errors.append(
                            f"[actuation-no-rgb] src/sira/canonical_mcp_host.py:{getattr(sub, 'lineno', node.lineno)} "
                            f"`{node.name}` must not reference vision/RGB key `{sub.value}`"
                        )

    # 11: Pure-functional sandbox stdlib purity gate (`src/sira/robo_std.py`: 0 MCP/actuation/I/O)
    robo_path = SIRA_SRC / "robo_std.py"
    if robo_path.is_file():
        rsrc = robo_path.read_text(encoding="utf-8")
        rtree = ast.parse(rsrc, filename=str(robo_path))
        forbidden_robo_imports = {"subprocess", "urllib", "socket", "http", "shutil", "sqlite3"}
        forbidden_robo_syms = {
            "McpClient",
            "McpServer",
            "GovernedMcpProxy",
            "MCP" + "Client",
            "MCP" + "Server",
            "Governed" + "MCPProxy",
            "move_arms",
            "set_gripper",
            "move_base",
            "set_body",
            "go_home",
            "step_actuators",
        }
        for lineno, mod, _ in _iter_imports(rtree):
            top = mod.lstrip(".").split(".")[0] if mod.lstrip(".") else ""
            if top in forbidden_robo_imports or "mcp_protocol" in mod or "sandbox" in mod:
                errors.append(f"[robo-std-purity] src/sira/robo_std.py:{lineno} must stay pure side-effect-free math (forbidden import `{mod}`)")
        for node in ast.walk(rtree):
            if isinstance(node, ast.Name) and node.id in forbidden_robo_syms:
                errors.append(f"[robo-std-purity] src/sira/robo_std.py:{getattr(node, 'lineno', 0)} must not reference `{node.id}`")
            if isinstance(node, ast.Attribute) and node.attr in forbidden_robo_syms:
                errors.append(f"[robo-std-purity] src/sira/robo_std.py:{getattr(node, 'lineno', 0)} must not reference `.{node.attr}`")

    # 12: Six-Primitive & 0-LLM Stage-2 anti-bypass wiring gate
    gov_path = SIRA_SRC / "governed_runtime.py"
    if gov_path.is_file():
        gtree = ast.parse(gov_path.read_text(encoding="utf-8"), filename=str(gov_path))
        forbidden_gov_mods = {"llm", "backends", "model_profiles", "evolution_engine", "universal_prompt"}
        for lineno, mod, _ in _iter_imports(gtree):
            leaf = mod.lstrip(".").split(".")[0]
            if leaf in forbidden_gov_mods:
                errors.append(
                    f"[zero-llm-runtime] src/sira/governed_runtime.py:{lineno} must stay 0-LLM (forbidden import `{mod}`)"
                )
    evo_path = SIRA_SRC / "evolution_engine.py"
    if evo_path.is_file():
        etree = ast.parse(evo_path.read_text(encoding="utf-8"), filename=str(evo_path))
        evo_names = {n.id for n in ast.walk(etree) if isinstance(n, ast.Name)}
        if "UNIVERSAL_CAP_SYSTEM_PROMPT" not in evo_names:
            errors.append(
                "[six-primitive-wiring] src/sira/evolution_engine.py must reference `UNIVERSAL_CAP_SYSTEM_PROMPT`"
            )
    runner_path = REPO_ROOT / "tools" / "run_cap_workspace.py"
    if runner_path.is_file():
        run_tree = ast.parse(runner_path.read_text(encoding="utf-8"), filename=str(runner_path))
        fn_by_name = {n.name: n for n in run_tree.body if isinstance(n, ast.FunctionDef)}
        for req_fn, req_calls, forbidden_calls in (
            ("run_stage1_evolve", ("Objective", "EmbodiedWorld", "evolve_with_primitives"), ("start_closed_loop_async",)),
            ("run_stage2_eval", ("Objective", "EmbodiedWorld", "GovernedRuntime", "TriPathRouter"), ("SiraAgentEngine", "make_live_llm_fn", "execute_episode")),
        ):
            fn_node = fn_by_name.get(req_fn)
            if fn_node is None:
                errors.append(f"[six-primitive-wiring] tools/run_cap_workspace.py missing `{req_fn}`")
                continue
            engine_path = SIRA_SRC / "agent_engine.py"
            if req_fn == "run_stage2_eval" and engine_path.is_file():
                _check_scored_dispatch(fn_node, ast.parse(engine_path.read_text(encoding="utf-8")), errors)
            called = {
                (sub.func.id if isinstance(sub.func, ast.Name) else sub.func.attr)
                for sub in ast.walk(fn_node)
                if isinstance(sub, ast.Call) and isinstance(sub.func, (ast.Name, ast.Attribute))
            }
            for req_c in req_calls:
                if req_c not in called:
                    errors.append(
                        f"[six-primitive-wiring] tools/run_cap_workspace.py `{req_fn}` must call `{req_c}(...)`"
                    )
            for bad_c in forbidden_calls:
                if bad_c in called:
                    errors.append(
                        f"[six-primitive-wiring] tools/run_cap_workspace.py `{req_fn}` must not call `{bad_c}(...)`"
                    )

    # 14: Single promotion entry + Stage-1 trunk convergence (`docs/self-improvement.md` §2)
    _check_single_promotion_entry(errors)
    engine_path = SIRA_SRC / "agent_engine.py"
    if engine_path.is_file():
        etree = ast.parse(engine_path.read_text(encoding="utf-8"), filename=str(engine_path))
        loop_fn = next((n for n in ast.walk(etree) if isinstance(n, ast.FunctionDef) and n.name == "start_closed_loop_async"), None)
        dispatched = loop_fn is not None and any(
            isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == "evolve_with_primitives"
            for c in ast.walk(loop_fn)
        )
        if not dispatched:
            errors.append(
                "[trunk-convergence] src/sira/agent_engine.py `start_closed_loop_async` must dispatch Stage 1 through `evolve_with_primitives`"
            )

    # 13: PascalCase `Mcp` acronym convention (`McpHost` / `McpClient`, never `MCPHost` / `McpClient`)
    for scan_dir in (SIRA_SRC, REPO_ROOT / "tools", REPO_ROOT / "ui" / "python", REPO_ROOT / "benchmarks" / "drivers"):
        if not scan_dir.is_dir():
            continue
        for py_path in sorted(scan_dir.rglob("*.py")):
            if "__pycache__" in py_path.parts:
                continue
            ptree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in ast.walk(ptree):
                if isinstance(node, ast.ClassDef) and "MCP" in node.name:
                    rel_p = py_path.relative_to(REPO_ROOT).as_posix()
                    errors.append(
                        f"[mcp-pascal-case] {rel_p}:{node.lineno} class `{node.name}` must use PascalCase `Mcp` (not `MCP`)"
                    )


def main() -> int:
    errors: list[str] = []
    advisories: list[str] = []

    # 1 & 2: Check all files in src/sira/*.py
    for path in sorted(SIRA_SRC.glob("*.py")):
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        imports = _iter_imports(tree)

        for lineno, mod, names in imports:
            top = mod.lstrip(".").split(".")[0] if mod.lstrip(".") else ""
            if ("benchmarks" in mod or "prior_work_bench" in mod) and path.name not in BENCHMARK_IMPORT_EXEMPT_FILES:
                errors.append(f"[core-bench] {path.name}:{lineno} src/sira module imports benchmark `{mod}`")
            if path.name not in OPTIONAL_SIM_FILES and not mod.startswith("."):
                if top and top not in STDLIB_PLUS_LOCAL:
                    # Allow lazy benchmark imports ONLY inside cli.py
                    if not (path.name == "cli.py" and top == "benchmarks"):
                        errors.append(f"[stdlib] {path.name}:{lineno} imports non-stdlib module `{mod}`")
            if mod in ("sira.ui", ".ui", "sira_ui", "sira_console") or mod.startswith(("sira.ui.", ".ui.", "sira_ui.", "sira_console.")):
                errors.append(f"[ui-isolation] {path.name}:{lineno} core module must not import UI (`{mod}`)")

    # 3: Check ui/python/sira_console/**/*.py
    if SIRA_UI.is_dir():
        for path in sorted(SIRA_UI.rglob("*.py")):
            rel_ui = path.relative_to(SIRA_UI).as_posix()
            src = path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(path))
            for lineno, mod, names in _iter_imports(tree):
                top = mod.lstrip(".").split(".")[0] if mod.lstrip(".") else ""
                if not mod.startswith(".") and top and top not in STDLIB_PLUS_LOCAL:
                    errors.append(f"[ui-stdlib] ui/{rel_ui}:{lineno} imports non-stdlib `{mod}`")
                if any(bad in mod for bad in ("coffee_loop", "evolution_lab", "benchmarks")):
                    errors.append(f"[ui-boundary] ui/{rel_ui}:{lineno} forbidden import `{mod}`")
                if mod.startswith("sira."):
                    for sym in names:
                        if sym.startswith("_"):
                            errors.append(
                                f"[ui-private] ui/{rel_ui}:{lineno} imports private core symbol `{mod}.{sym}`"
                            )

    # 4: Embodiment & domain purity of core protocol / engine / knowledge modules
    for fname in AGNOSTIC_CORE_FILES:
        path = SIRA_SRC / fname
        if not path.is_file():
            errors.append(f"[missing-core] expected core module {fname}")
            continue
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        for lineno, mod, _ in _iter_imports(tree):
            if "benchmarks" in mod or "prior_work_bench" in mod:
                errors.append(f"[core-bench] {fname}:{lineno} core module imports benchmark `{mod}`")
        lower = src.lower()
        for tok in FORBIDDEN_DOMAIN_TOKENS:
            if tok.lower() in lower:
                errors.append(f"[core-purity] {fname} contains hardcoded robot/domain token `{tok}`")

    _check_two_phase_cap_gates(errors, advisories)

    if advisories:
        print(f"SIRA architecture advisories (non-blocking, {len(advisories)}):", file=sys.stderr)
        for adv in advisories:
            print(f"  ~ {adv}", file=sys.stderr)

    if errors:
        print("SIRA architecture boundary check FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"SIRA architecture check OK: stdlib core ({len(list(SIRA_SRC.glob('*.py')))} files), "
        f"UI one-way isolation, zero hardcoded robot/domain tokens in core."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
