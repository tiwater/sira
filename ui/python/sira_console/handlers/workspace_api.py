"""WorkspaceRegistry integration, per-workspace runtime isolation, and Two-Phase CaP EKB governance helpers."""
from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
import json
from pathlib import Path
import re
from typing import Any, Mapping
from urllib.parse import parse_qs, unquote
from uuid import uuid4

from sira.agent_engine import SiraAgentEngine
from sira.hitl import HITLSessionController
from sira.knowledge_base import ExecutableKnowledgeBase
from sira.mcp_protocol import McpInspectorController
from sira.workspace_registry import WorkspaceRegistry, WorkspaceSpec, validate_workspace_id

from ..scenarios import ScenarioLibrary
from .evaluation_api import load_m1_archive_summary
from .ops_api import OnlineEpisodeManager

WORKSPACE_HEADER = "X-Sira-Workspace-Id"
VALID_EVIDENCE_TIERS = frozenset({"fixture", "simulator", "recorded", "physical_robot"})
_POLICY_SEMVER_RE = re.compile(r"^policy/v(\d+)\.(\d+)\.(\d+)$")


class WorkspaceNotFoundError(LookupError):
    """Raised when a requested workspace_id is valid in syntax but not registered."""


@dataclass
class WorkspaceRuntimeSlot:
    """Isolated runtime controllers bound to a single four-zone workspace directory."""

    spec: WorkspaceSpec
    workspace_dir: Path
    scenarios: ScenarioLibrary
    mcp: McpInspectorController
    _m1_archive: dict[str, Any]
    agent: SiraAgentEngine
    hitl: HITLSessionController
    episodes: OnlineEpisodeManager
    _mcp_catalog_id: str | None = None


class WorkspaceAppView:
    """Thread-safe workspace-scoped view over `SiraUIApp` for `/w/<workspaceId>/api/...` requests."""

    _SLOT_ATTRS = frozenset(
        {
            "workspace_dir",
            "scenarios",
            "mcp",
            "_m1_archive",
            "agent",
            "hitl",
            "episodes",
            "_mcp_catalog_id",
        }
    )

    def __init__(self, root_app: Any, slot: WorkspaceRuntimeSlot) -> None:
        object.__setattr__(self, "_root_app", root_app)
        object.__setattr__(self, "_slot", slot)
        object.__setattr__(self, "active_workspace_id", slot.spec.workspace_id)
        object.__setattr__(self, "active_workspace_spec", slot.spec)

    def __getattr__(self, name: str) -> Any:
        slot = object.__getattribute__(self, "_slot")
        if name in self._SLOT_ATTRS:
            return getattr(slot, name)
        root_app = object.__getattribute__(self, "_root_app")
        cls_attr = getattr(type(root_app), name, None)
        if callable(cls_attr) and hasattr(cls_attr, "__get__"):
            return cls_attr.__get__(self, type(self))
        return getattr(root_app, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in self._SLOT_ATTRS:
            setattr(object.__getattribute__(self, "_slot"), name, value)
            root_app = object.__getattribute__(self, "_root_app")
            if getattr(root_app, "_active_slot", None) is object.__getattribute__(self, "_slot"):
                setattr(root_app, name, value)
            return
        object.__setattr__(self, name, value)


def resolve_default_workspaces_root(startup_ws_dir: Path, explicit_root: str | Path | None = None) -> Path:
    """Resolve `WorkspaceRegistry` root while keeping unit-test `tmp_path` workspaces isolated."""
    if explicit_root is not None:
        return Path(explicit_root).resolve()
    ws = startup_ws_dir.resolve()
    if (ws / "workspace.json").is_file():
        return ws.parent.resolve()
    parent_ws = ws.parent / "workspaces"
    if ws.name == "workspace" and (parent_ws.is_dir() or (ws.parent / "pyproject.toml").is_file()):
        return parent_ws.resolve()
    return (ws / "workspaces").resolve()


def _build_runtime_slot(app: Any, spec: WorkspaceSpec, ws_dir: Path) -> WorkspaceRuntimeSlot:
    ws_dir.mkdir(parents=True, exist_ok=True)
    scenarios = ScenarioLibrary(ws_dir)
    mcp = McpInspectorController(
        ws_dir,
        lambda: app.driver,
        app._lock,
        configured_client=(
            app._resolve_active_mcp_client if (app._default_mcp_url or app._default_mcp_stdio) else None
        ),
    )
    m1_archive = load_m1_archive_summary(ws_dir)
    agent = SiraAgentEngine(
        ws_dir,
        app._resolve_active_mcp_client,
        on_wire=mcp.record_external_wire,
    )
    hitl = HITLSessionController(
        ws_dir,
        driver_getter=lambda: app.driver,
        mcp_client_factory=app._resolve_active_mcp_client,
        on_wire=mcp.record_external_wire,
    )
    placeholder = WorkspaceRuntimeSlot(
        spec=spec,
        workspace_dir=ws_dir,
        scenarios=scenarios,
        mcp=mcp,
        _m1_archive=m1_archive,
        agent=agent,
        hitl=hitl,
        episodes=None,  # type: ignore[arg-type]
    )
    placeholder.episodes = OnlineEpisodeManager(WorkspaceAppView(app, placeholder))
    return placeholder


def activate_workspace_slot(app: Any, slot: WorkspaceRuntimeSlot) -> None:
    """Bind `slot` onto `app` as the active console workspace."""
    app._active_slot = slot
    app.active_workspace_id = slot.spec.workspace_id
    app.active_workspace_spec = slot.spec
    app.workspace_dir = slot.workspace_dir
    app.scenarios = slot.scenarios
    app.mcp = slot.mcp
    app._m1_archive = slot._m1_archive
    app.agent = slot.agent
    app.hitl = slot.hitl
    app.episodes = slot.episodes
    app._mcp_catalog_id = slot._mcp_catalog_id


def init_workspace_management(
    app: Any,
    startup_workspace_dir: str | Path,
    *,
    workspaces_root: str | Path | None = None,
) -> None:
    """Initialize `WorkspaceRegistry` and the startup workspace slot on `SiraUIApp`."""
    ws_dir = Path(startup_workspace_dir).resolve()
    ws_dir.mkdir(parents=True, exist_ok=True)
    root_dir = resolve_default_workspaces_root(ws_dir, workspaces_root)
    app.workspace_registry = WorkspaceRegistry(root_dir)
    meta_file = ws_dir / "workspace.json"
    if meta_file.is_file():
        startup_spec = WorkspaceSpec.from_dict(json.loads(meta_file.read_text(encoding="utf-8")))
    else:
        drv_name = str(getattr(app.driver, "driver_name", "unknown") or "unknown")
        ev_tier = str(getattr(app.driver, "evidence_source", "simulator") or "simulator")
        startup_spec = WorkspaceSpec(
            workspace_id="default",
            name="Default Workspace",
            project_group="default",
            sub_board="",
            embodiment_id=drv_name,
            evidence_tier=ev_tier if ev_tier in VALID_EVIDENCE_TIERS else "simulator",
            description="Primary console workspace",
            created_utc="",
        )
    app._startup_workspace = (startup_spec, ws_dir)
    app._workspace_slots: dict[str, WorkspaceRuntimeSlot] = {}
    slot = _build_runtime_slot(app, startup_spec, ws_dir)
    app._workspace_slots[startup_spec.workspace_id] = slot
    activate_workspace_slot(app, slot)


def close_all_workspace_slots(app: Any) -> None:
    slots = dict(getattr(app, "_workspace_slots", {}) or {})
    for slot in slots.values():
        notify_fn = getattr(slot.agent, "_notify_stream", None)
        if callable(notify_fn):
            notify_fn()
        slot.mcp.close()


def is_app_workcell_busy(app: Any) -> bool:
    return bool(app.agent.busy or app.episodes.busy or not app.hitl.can_start_or_reset()[0])


def list_catalog_workspaces(app: Any) -> list[tuple[WorkspaceSpec, Path]]:
    """Return all available `(WorkspaceSpec, workspace_dir)` pairs including startup + registry."""
    reg: WorkspaceRegistry = app.workspace_registry
    reg_specs = reg.list_workspaces()
    reg_ids = {s.workspace_id for s in reg_specs}
    items: list[tuple[WorkspaceSpec, Path]] = []
    startup_spec, startup_dir = app._startup_workspace
    if startup_spec.workspace_id not in reg_ids:
        items.append((startup_spec, startup_dir))
    for spec in reg_specs:
        items.append((spec, reg.workspace_path(spec.workspace_id)))
    return items


def get_or_load_workspace_slot(app: Any, workspace_id: str) -> WorkspaceRuntimeSlot:
    wid = validate_workspace_id(workspace_id)
    with app._lock:
        existing = app._workspace_slots.get(wid)
        catalog = {spec.workspace_id: (spec, path) for spec, path in list_catalog_workspaces(app)}
        if wid not in catalog:
            raise WorkspaceNotFoundError(f"Workspace not found: {wid!r}")
        spec, ws_dir = catalog[wid]
        if existing is not None and existing.workspace_dir == ws_dir:
            existing.spec = spec
            return existing
        slot = _build_runtime_slot(app, spec, ws_dir)
        app._workspace_slots[wid] = slot
        return slot


def build_workspaces_payload(app: Any, *, requested_workspace_id: str | None = None) -> dict[str, Any]:
    catalog = list_catalog_workspaces(app)
    specs = [spec.to_dict() for spec, _ in catalog]
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in specs:
        grouped.setdefault(str(item.get("project_group") or "default"), []).append(item)
    active_spec: WorkspaceSpec = app.active_workspace_spec
    req_id = requested_workspace_id or active_spec.workspace_id
    req_spec = next((item for item in specs if item["workspace_id"] == req_id), active_spec.to_dict())
    return {
        "active_workspace_id": active_spec.workspace_id,
        "active_workspace": active_spec.to_dict(),
        "requested_workspace_id": req_id,
        "requested_workspace": req_spec,
        "workspaces": specs,
        "grouped": grouped,
    }


def create_workspace_entry(app: Any, body: Mapping[str, Any]) -> tuple[dict[str, Any], int]:
    raw_id = str(body.get("workspace_id") or "").strip()
    wid = validate_workspace_id(raw_id)
    evidence_tier = str(body.get("evidence_tier") or "simulator").strip() or "simulator"
    if evidence_tier not in VALID_EVIDENCE_TIERS:
        raise ValueError(
            f"Invalid evidence_tier {evidence_tier!r}: expected one of {sorted(VALID_EVIDENCE_TIERS)}."
        )
    exist_ok = bool(body.get("exist_ok", False))
    startup_spec, _ = app._startup_workspace
    with app._lock:
        reg_existing_ids = {s.workspace_id for s in app.workspace_registry.list_workspaces()}
        if wid == startup_spec.workspace_id and wid not in reg_existing_ids and not exist_ok:
            raise FileExistsError(f"Workspace already exists: {wid!r}")
        already_existed = wid in reg_existing_ids
        spec, ws_dir = app.workspace_registry.create(
            wid,
            name=str(body.get("name") or "").strip() or wid,
            project_group=str(body.get("project_group") or "default").strip() or "default",
            sub_board=str(body.get("sub_board") or "").strip(),
            embodiment_id=str(
                body.get("embodiment_id") or getattr(app.driver, "driver_name", "unknown") or "unknown"
            ).strip(),
            evidence_tier=evidence_tier,
            description=str(body.get("description") or "").strip(),
            exist_ok=exist_ok,
        )
        # Ensure Git-backed ExecutableKnowledgeBase is initialized in the new workspace immediately.
        ExecutableKnowledgeBase(ws_dir)
        slot = get_or_load_workspace_slot(app, spec.workspace_id)
        switched = False
        if bool(body.get("activate", False)) and not is_app_workcell_busy(app):
            activate_workspace_slot(app, slot)
            app.observation_id = uuid4().hex
            switched = True
    if switched:
        app.notify_stream()
    status_code = int(HTTPStatus.OK if already_existed else HTTPStatus.CREATED)
    return (
        {
            "ok": True,
            "status": "exists" if already_existed else "created",
            "switched": switched,
            "workspace": spec.to_dict(),
            **build_workspaces_payload(app, requested_workspace_id=spec.workspace_id),
        },
        status_code,
    )


def switch_workspace_entry(app: Any, body: Mapping[str, Any]) -> tuple[dict[str, Any], int]:
    wid = validate_workspace_id(str(body.get("workspace_id") or "").strip())
    with app._lock:
        slot = get_or_load_workspace_slot(app, wid)
        if wid != app.active_workspace_id and is_app_workcell_busy(app):
            return (
                {
                    "error": "Finish or stop the active operation before switching workspaces.",
                    "status": "busy",
                },
                int(HTTPStatus.CONFLICT),
            )
        if wid != app.active_workspace_id:
            activate_workspace_slot(app, slot)
            app.observation_id = uuid4().hex
            lb_tasks = app._leaderboard_scenarios()
            if lb_tasks and not slot.agent.get_state().get("busy") and not slot.agent.get_state().get("iterations"):
                chosen = lb_tasks[0]
                slot.agent.reset_session(
                    task_instruction=chosen["instruction"],
                    task_id=chosen["task_id"],
                    explore_rounds=int(chosen.get("rounds", 2)),
                )
    app.notify_stream()
    return (
        {
            "ok": True,
            "status": "switched",
            "workspace": slot.spec.to_dict(),
            **build_workspaces_payload(app, requested_workspace_id=wid),
        },
        int(HTTPStatus.OK),
    )


def split_workspace_route_prefix(path: str) -> tuple[str | None, str]:
    """Extract `/w/<workspaceId>` prefix from a console URL path if present."""
    if path in ("/w", "/w/"):
        return "", "/"
    if not path.startswith("/w/"):
        return None, path
    rest = path[3:]
    raw_seg, _, tail = rest.partition("/")
    sub_path = "/" + tail if tail else "/"
    return unquote(raw_seg), sub_path


def extract_requested_workspace_id(
    url_workspace_id: str | None,
    query: str,
    headers: Mapping[str, str] | None = None,
) -> str | None:
    if url_workspace_id is not None:
        return url_workspace_id
    if headers:
        for k, v in headers.items():
            if k.lower() == WORKSPACE_HEADER.lower() and str(v or "").strip():
                return str(v).strip()
    if query:
        qs = parse_qs(query)
        cand = (qs.get("workspace") or qs.get("workspace_id") or [""])[0].strip()
        if cand:
            return cand
    return None


def resolve_scoped_app(app: Any, requested_workspace_id: str | None) -> Any:
    """Return `app` for the active workspace or a `WorkspaceAppView` for another valid workspace."""
    if requested_workspace_id is None:
        return app
    wid = validate_workspace_id(requested_workspace_id)
    if wid == getattr(app, "active_workspace_id", "default"):
        return app
    slot = get_or_load_workspace_slot(app, wid)
    return WorkspaceAppView(app, slot)


def _semver_sort_key(tag: str) -> tuple[int, int, int]:
    m = _POLICY_SEMVER_RE.match(tag.strip())
    if not m:
        return (-1, -1, -1)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def parse_benchmark_log_markdown(markdown_text: str) -> list[dict[str, Any]]:
    """Parse `BENCHMARK_LOG.md` Stage-2 evaluation table rows into structured records."""
    if not markdown_text.strip():
        return []
    entries: list[dict[str, Any]] = []
    for raw_line in markdown_text.splitlines():
        line = raw_line.strip()
        if not (line.startswith("|") and line.endswith("|")):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 8:
            continue
        first_low = cells[0].lower()
        if first_low in ("utc", "") or set(cells[0]) <= {":", "-", " "}:
            continue
        pass_text = cells[5]
        passed_val: int | None = None
        total_val: int | None = None
        if "/" in pass_text:
            lhs, _, rhs = pass_text.partition("/")
            if lhs.strip().isdigit() and rhs.strip().isdigit():
                passed_val = int(lhs.strip())
                total_val = int(rhs.strip())
        rate_text = cells[6]
        rate_pct: float | None = None
        try:
            rate_pct = float(rate_text.rstrip("%").strip())
        except ValueError:
            rate_pct = None
        try:
            online_llm = int(cells[7].strip("` "))
        except ValueError:
            online_llm = 0
        entries.append(
            {
                "recorded_utc": cells[0],
                "policy_version": cells[1].strip("` "),
                "policy_sha": cells[2].strip("` "),
                "contract_sha": cells[3].strip("` "),
                "split_kind": cells[4].strip("` "),
                "pass_text": pass_text,
                "passed": passed_val,
                "total": total_val,
                "rate_text": rate_text,
                "rate_pct": rate_pct,
                "online_llm_calls": online_llm,
                "zero_online_code_gen": online_llm == 0,
                "notes": cells[8] if len(cells) > 8 else "",
            }
        )
    return entries


def parse_facts_calibration_index(raw_json_text: str) -> list[dict[str, Any]]:
    """Parse `.trax_facts_index.json` into sorted per-embodiment runtime calibration summaries."""
    if not raw_json_text.strip():
        return []
    try:
        parsed = json.loads(raw_json_text)
    except ValueError:
        return []
    if not isinstance(parsed, Mapping):
        return []
    rows: list[dict[str, Any]] = []
    for emb_id in sorted(parsed.keys()):
        rec = parsed.get(emb_id)
        if not isinstance(rec, Mapping):
            continue
        step_cal_raw = rec.get("empirical_step_calibration")
        step_cal: dict[str, dict[str, float]] = {}
        if isinstance(step_cal_raw, Mapping):
            for tool_name, stats in sorted(step_cal_raw.items()):
                if isinstance(stats, Mapping):
                    step_cal[str(tool_name)] = {
                        "avg": float(stats.get("avg", 0.0)),
                        "max": float(stats.get("max", 0.0)),
                    }
        grip_rng = rec.get("observed_gripper_width_range_m")
        clean_grip = (
            [float(grip_rng[0]), float(grip_rng[1])]
            if isinstance(grip_rng, (list, tuple)) and len(grip_rng) >= 2
            else None
        )
        obs_list = rec.get("measured_observations")
        rows.append(
            {
                "embodiment_id": str(rec.get("embodiment_id") or emb_id),
                "evidence_source": str(rec.get("evidence_source") or "simulator"),
                "mcp_tools_sha256": str(rec.get("mcp_tools_sha256") or ""),
                "tools_count": int(rec.get("tools_count") or 0),
                "non_idempotent_tools": list(rec.get("non_idempotent_tools") or []),
                "workspace_bounds_m": dict(rec.get("workspace_bounds_m") or {}),
                "preferred_reach_range_m": list(rec["preferred_reach_range_m"])
                if isinstance(rec.get("preferred_reach_range_m"), (list, tuple))
                else None,
                "max_jaw_width_m": float(rec["max_jaw_width_m"])
                if isinstance(rec.get("max_jaw_width_m"), (int, float))
                else None,
                "empirical_step_calibration": step_cal,
                "observed_gripper_width_range_m": clean_grip,
                "zones": dict(rec.get("zones") or {}),
                "measured_observations_count": len(obs_list) if isinstance(obs_list, list) else 0,
            }
        )
    return rows


def build_enriched_kb_snapshot(app: Any) -> dict[str, Any]:
    """Return per-workspace EKB state enriched with SemVer tags, Gate-2 status, calibration & BENCHMARK_LOG."""
    base_snap = dict(app.agent.get_kb_snapshot())
    kb = app.agent.kb
    wid = str(getattr(app, "active_workspace_id", "default") or "default")
    spec_obj = getattr(app, "active_workspace_spec", None)
    spec_dict = spec_obj.to_dict() if hasattr(spec_obj, "to_dict") else {"workspace_id": wid}

    benchmark_log_md = kb.read_text_file("BENCHMARK_LOG.md")
    benchmark_entries = parse_benchmark_log_markdown(benchmark_log_md)
    facts_calibration = parse_facts_calibration_index(kb.read_text_file(".trax_facts_index.json"))

    # Collect monotonic policy/vX.Y.Z SemVer tags across git tags, skills, git refs, and BENCHMARK_LOG.
    semver_set: set[str] = set()
    for t in base_snap.get("tags") or []:
        ts = str(t).strip()
        if _POLICY_SEMVER_RE.match(ts):
            semver_set.add(ts)
    for row in base_snap.get("git_log") or []:
        if not isinstance(row, Mapping):
            continue
        refs = str(row.get("refs") or "")
        for part in refs.split(","):
            cand = part.strip().removeprefix("tag:").strip()
            if _POLICY_SEMVER_RE.match(cand):
                semver_set.add(cand)
    for entry in benchmark_entries:
        pv = str(entry.get("policy_version") or "").strip()
        if _POLICY_SEMVER_RE.match(pv):
            semver_set.add(pv)

    raw_skills = list(base_snap.get("skills") or [])
    for sk in raw_skills:
        if isinstance(sk, Mapping):
            pv = str(sk.get("policy_version") or "").strip()
            if _POLICY_SEMVER_RE.match(pv):
                semver_set.add(pv)

    # Determine currently mounted `skills.invoke(...)` skills on `main`.
    # Match the active contract/embodiment parameters used by `agent.get_kb_snapshot()`.
    agent_st = app.agent.get_state()
    avail_by_path = {
        str(s.get("skill_py_path")): s
        for s in (agent_st.get("available_skills") or [])
        if isinstance(s, Mapping) and s.get("skill_py_path")
    }
    enriched_skills: list[dict[str, Any]] = []
    mounted_names: list[str] = []
    verified_main_count = 0
    blocked_regression_count = 0
    candidate_count = 0
    blocked_skills: list[dict[str, Any]] = []

    for item in raw_skills:
        if not isinstance(item, Mapping):
            continue
        sk = dict(item)
        avail = avail_by_path.get(str(sk.get("skill_py_path") or ""))
        if isinstance(avail, Mapping) and avail.get("status"):
            sk["status"] = avail["status"]
        promo_stage = str(sk.get("promotion_stage") or sk.get("status") or "")
        status = str(sk.get("status") or "")
        reg_sum = sk.get("regression_summary") if isinstance(sk.get("regression_summary"), Mapping) else None
        regressed_tasks = list(reg_sum.get("failed_tasks") or []) if reg_sum is not None else []
        is_mounted = bool(
            status == "active"
            and kb.read_text_file(str(sk.get("skill_py_path") or "")).strip()
        )
        if is_mounted:
            mounted_names.append(str(sk.get("skill_name") or ""))
        if promo_stage == "verified_main":
            verified_main_count += 1
        if promo_stage == "blocked_regression" or status == "blocked_regression":
            blocked_regression_count += 1
            blocked_skills.append(
                {
                    "skill_name": str(sk.get("skill_name") or ""),
                    "embodiment_id": str(sk.get("embodiment_id") or ""),
                    "code_sha256": str(sk.get("code_sha256") or ""),
                    "verified_utc": str(sk.get("verified_utc") or ""),
                    "regression_summary": dict(reg_sum) if reg_sum is not None else None,
                    "regressed_tasks": regressed_tasks,
                }
            )
        elif promo_stage == "candidate" or status == "candidate":
            candidate_count += 1

        sk["mounted_in_sandbox"] = is_mounted
        sk["invoke_syntax"] = f"skills.invoke({str(sk.get('skill_name') or '')!r}, params)" if is_mounted else None
        sk["regressed_tasks"] = regressed_tasks
        enriched_skills.append(sk)

    policy_semver_tags = sorted(semver_set, key=_semver_sort_key, reverse=True)
    next_semver = kb.next_policy_semver_tag()
    # If git holds policy/v* tags older than the top-20 tag slice, infer the latest tag below `next_semver` if empty.
    if not policy_semver_tags and next_semver != "policy/v0.1.0":
        m = _POLICY_SEMVER_RE.match(next_semver)
        if m and int(m.group(3)) > 0:
            inferred = f"policy/v{int(m.group(1))}.{int(m.group(2))}.{int(m.group(3)) - 1}"
            policy_semver_tags = [inferred]

    mounted_sorted = sorted(set(mounted_names))
    base_snap.update(
        {
            "workspace": spec_dict,
            "repo_path": "workspace/knowledge" if wid == "default" else f"workspaces/{wid}/knowledge",
            "skills": enriched_skills,
            "policy_semver_tags": policy_semver_tags,
            "latest_policy_version": policy_semver_tags[0] if policy_semver_tags else None,
            "next_policy_semver": next_semver,
            "mounted_skills": mounted_sorted,
            "gate2_summary": {
                "verified_main_count": verified_main_count,
                "active_mounted_count": len(mounted_sorted),
                "blocked_regression_count": blocked_regression_count,
                "candidate_count": candidate_count,
                "mounted_skills": mounted_sorted,
                "blocked_skills": blocked_skills,
            },
            "facts_calibration": facts_calibration,
            "benchmark_log_md": benchmark_log_md,
            "benchmark_log_entries": benchmark_entries,
        }
    )
    return base_snap
