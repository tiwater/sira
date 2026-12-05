"""Versioned, headless SIRA Engine API (/v1/...) designed for control-plane integration.

Control planes (such as ticos or any custom fleet console) integrate SIRA through
either the in-process ``SiraEngineService`` Python facade or this stdlib HTTP/JSON
server (``craft serve-engine``). Zero UI coupling and zero assumption of any
specific host implementation.
"""
from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from functools import wraps
import time
from typing import Any, Mapping
from urllib.parse import parse_qs, urlparse

from . import __version__
from .autonomy import AutonomyPromotionLedger, StageEvidence
from .coffee_loop import OVEN_REQUIRED_METHODS, default_coffee_teaching_steps
from .config import SceneConfig
from .contracts import digest
from .host_driver import SceneHostDriver, list_host_drivers
from .operations import reconcile_shift_order, qualify_policy, run_continuous_shift, run_nightly_evolution
from .portability import check_policy_portability
from .profiler import aggregate_trial_profiles, attribute_trial, profile_steps
from .regression import RegressionSuite
from .release import ReleaseRegistry
from .repair_screener import RepairHypothesis, RepairScreener
from .sandbox import check_sandbox_ast_compliance
from .skills import SkillExperienceStore
from .teaching import TeachingMaterial, build_task_specification
from .workcell import WorkcellConflict, host_binding, pending_order, require_clear_workcell, workcell_lease


def _exclusive(fn):
    @wraps(fn)
    def guarded(self, *args, **kwargs):
        with workcell_lease(self.workspace_dir):
            require_clear_workcell(self.workspace_dir)
            return fn(self, *args, **kwargs)
    return guarded


class SiraEngineService:
    """Headless core engine facade exposing all SIRA orchestration & governance capabilities."""

    api_version = "v1"

    def __init__(
        self,
        config: SceneConfig,
        driver: SceneHostDriver,
        workspace_dir: str | Path,
    ) -> None:
        self.config = config
        self.driver = driver
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)

    # Open the current durable snapshot for each operation. Other processes may
    # have published or rolled back while this service was idle.
    @property
    def registry(self):
        return ReleaseRegistry(self.workspace_dir / "registry")

    @property
    def regression(self):
        return RegressionSuite(self.workspace_dir / "regression_suite.json")

    @property
    def skills(self):
        return SkillExperienceStore(self.workspace_dir / "skills.json")

    @property
    def autonomy(self):
        return AutonomyPromotionLedger(self.workspace_dir / "autonomy_ledger.json")

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "engine": "tiwater-trax",
            "version": __version__,
            "api_version": self.api_version,
            "pending_order": pending_order(self.workspace_dir),
            "driver": self.driver.driver_name,
            "evidence_source": self.driver.evidence_source,
            "available_drivers": list(list_host_drivers()),
            "active_release": self.registry.active_version_id,
        }

    def capabilities(self, *, check_missing: tuple[str, ...] = OVEN_REQUIRED_METHODS) -> dict[str, Any]:
        cap = self.driver.discover_capabilities(allow_busy=True)
        gap = self.driver.check_missing_capabilities(check_missing) if check_missing else None
        return {
            "driver": self.driver.driver_name,
            "evidence_source": self.driver.evidence_source,
            "capability_check": cap.to_dict(),
            "gap_check": gap,
        }

    def build_teaching_spec(self, body: Mapping[str, Any]) -> dict[str, Any]:
        instruction = str(body.get("instruction", ""))
        raw_mats = body.get("materials") or []
        mats = tuple(
            TeachingMaterial(
                material_id=str(m["material_id"]),
                kind=str(m["kind"]),
                summary=str(m["summary"]),
                source_ref=str(m.get("source_ref", "")),
                contract_id=m.get("contract_id"),
                notes=str(m.get("notes", "")),
            )
            for m in raw_mats
        )
        cap = self.driver.discover_capabilities(allow_busy=True)
        discovered = cap.discovered.allowed_methods if cap.discovered else None
        steps = default_coffee_teaching_steps() if body.get("use_default_steps", True) else ()
        spec = build_task_specification(
            self.config,
            instruction,
            materials=mats,
            steps=steps,
            discovered_methods=discovered,
        )
        return spec.to_dict()

    def releases_status(self) -> dict[str, Any]:
        active = self.registry.active_release
        return {
            "active_version": self.registry.active_version_id,
            "active_release": active.to_dict() if active else None,
            "history": self.registry.history,
            "optimization_queue": self.registry.optimization_queue,
        }

    @_exclusive
    def qualify_release(self, package: Mapping[str, Any]) -> dict[str, Any]:
        """Verify a transferred release on the service's fixture or simulator workcell."""
        suite = package["suite"]
        source = package["policy_source"]
        if digest(suite) != package["skill_id"] or digest(source) != suite["policy_sha256"]:
            raise ValueError("Transferred skill identity mismatch")
        if suite["task_name"] != self.config.task_name:
            raise ValueError("Transferred skill belongs to a different task")
        if suite["criteria_sha256"] != self.config.acceptance.criteria_sha256:
            raise ValueError("Target acceptance criteria differ from the frozen skill criteria")
        local_effects = set(self.config.capabilities.non_idempotent_methods) & set(suite["required_methods"])
        if set(suite["non_idempotent_methods"]) != local_effects:
            raise ValueError("Host action semantics differ from the frozen skill requirements")
        if not check_sandbox_ast_compliance(source)["compliant"]:
            raise ValueError("Transferred policy failed the SDK sandbox preflight")
        budget = self.config.budget
        if self.driver.evidence_source not in ("fixture", "simulator") or self.driver.evidence_source != budget.deployment_scope:
            raise ValueError("Qualification requires a configured fixture or simulator workcell")
        cases = suite["heldout_scenarios"]
        if not budget.allow_sim_reset or not 0 < len(cases) <= budget.max_trials:
            raise ValueError("Qualification exceeds this workcell's reset or trial budget")
        version = str(package["source_version"])
        if not version or Path(version).name != version or version in (".", ".."):
            raise ValueError("Invalid release version")
        if self.registry.active_version_id == version and self.registry.transfer_package(version) == package:
            current = self.registry.active_release
            capability = self.driver.discover_capabilities(allow_busy=False)
            if capability.status != "ready" or not capability.discovered:
                raise ValueError(f"Acceptance host unavailable: {capability.detail}")
            self.registry.verify_fixed_execution(
                source, config_sha256=self.config.config_sha256,
                sdk_contract_sha256=capability.discovered.sdk_contract_sha256,
                evidence_source=self.driver.evidence_source,
                workcell_binding=host_binding(self.driver, self.config, capability.discovered),
            )
            report = json.loads((self.registry.root_dir / current.report_path).read_text(encoding="utf-8"))
        else:
            if any(event.get("version") == version for event in self.registry.history):
                raise ValueError(f"Version {version!r} already exists in this workcell")
            verdict = qualify_policy(
                self.driver, self.config, self.workspace_dir, source, version, cases, suite["required_methods"]
            )
            if verdict.passed:
                self.registry.publish(verdict.artifact, verdict, version=version)
            report = verdict.to_dict()
        return {
            "qualified": report["passed"],
            "skill_id": package["skill_id"],
            "scene_id": self.config.scene_id,
            "acceptance_report": report,
            "active_version": self.registry.active_version_id,
        }

    @_exclusive
    def rollback_release(self, body: Mapping[str, Any]) -> dict[str, Any]:
        rel = self.registry.rollback(
            target_version=body.get("target_version"),
            reason=str(body.get("reason", "control-plane rollback")),
        )
        return {"ok": True, "active_release": rel.to_dict()}

    def applicable_skills(self) -> dict[str, Any]:
        cap = self.driver.discover_capabilities(allow_busy=True)
        if not cap.discovered:
            return {"skills": [], "detail": cap.detail}
        matched = self.skills.query_applicable(
            task_name=self.config.task_name,
            available_methods=cap.discovered.allowed_methods,
            sdk_contract_sha256=cap.discovered.sdk_contract_sha256,
        )
        return {"skills": [s.to_dict() for s in matched]}

    def list_regression_cases(self) -> dict[str, Any]:
        return {"cases": [c.to_dict() for c in self.regression.cases]}

    @_exclusive
    def capture_regression_case(self, body: Mapping[str, Any]) -> dict[str, Any]:
        trial = body.get("trial") or {}
        ctx = body.get("scenario_context")
        notes = str(body.get("notes", ""))
        case = self.regression.capture_failure(trial, scenario_context=ctx, notes=notes)
        return {"captured": case is not None, "case": case.to_dict() if case else None}

    @_exclusive
    def run_regression_gate(self, body: Mapping[str, Any]) -> dict[str, Any]:
        policy_source = str(body.get("policy_source") or "")
        if not policy_source.strip():
            raise ValueError("policy_source is required")
        return self.regression.evaluate_regression_gate(
            self.driver,
            policy_source,
            policy_id=str(body.get("policy_id") or "candidate"),
        )

    @_exclusive
    def screen_repair(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """Run simulation replay-alignment and multi-hypothesis repair screening."""
        case_id = str(body.get("case_id") or "")
        if not case_id:
            raise ValueError("case_id is required")
        matched = [c for c in self.regression.cases if c.case_id == case_id]
        if not matched:
            raise KeyError(f"Unknown regression case_id: {case_id}")
        case = matched[0]

        baseline_source = body.get("baseline_source")
        if not baseline_source:
            baseline_source = self.registry.get_policy_source()
        if not str(baseline_source).strip():
            raise ValueError("baseline_source is required")

        raw_hyps = body.get("hypotheses")
        hypotheses = [RepairHypothesis.from_dict(h) for h in raw_hyps] if raw_hyps is not None else None
        cand_sources = body.get("candidate_sources")
        if cand_sources is None and not bool(body.get("use_live_generator", False)):
            raise ValueError("Provide candidate_sources or explicitly set use_live_generator=True")

        screener = RepairScreener(
            self.workspace_dir,
            self.config,
            self.driver,
            regression_suite=self.regression,
        )
        return screener.screen_repair(
            baseline_source=str(baseline_source),
            case=case,
            screening_id=body.get("screening_id"),
            hypotheses=hypotheses,
            candidate_sources=cand_sources,
            max_candidates=int(body.get("max_candidates", 3)),
            max_model_calls=body.get("max_model_calls"),
            max_trials=body.get("max_trials"),
            allow_non_policy_repair=bool(body.get("allow_non_policy_repair", False)),
            allow_unreproduced=bool(body.get("allow_unreproduced", False)),
        )

    def list_screening_sessions(self) -> dict[str, Any]:
        scr_root = self.workspace_dir / "screening"
        sessions: list[dict[str, Any]] = []
        if scr_root.is_dir():
            for p in sorted(scr_root.glob("*/session.json")):
                try:
                    sessions.append(json.loads(p.read_text(encoding="utf-8")))
                except ValueError:
                    continue
        return {"sessions": sessions}

    @_exclusive
    def run_shift(self, body: Mapping[str, Any]) -> dict[str, Any]:
        frozen = bool(self.registry.active_version_id or body.get("verify_frozen_release"))
        if self.driver.evidence_source == "physical_robot":
            frozen = True
        policy_source = body.get("policy_source") or self.registry.get_policy_source()
        return run_continuous_shift(
            self.driver,
            self.config,
            self.workspace_dir,
            policy_source=str(policy_source),
            orders=body.get("orders"),
            shift_id=body.get("shift_id"),
            release_registry=self.registry,
            regression_suite=self.regression,
            enable_journal_proxy=bool(body.get("enable_journal_proxy", True)),
            verify_frozen_release=frozen,
        )

    @_exclusive
    def run_nightly(self, body: Mapping[str, Any]) -> dict[str, Any]:
        case_id = str(body.get("case_id") or "")
        if not case_id:
            raise ValueError("case_id is required")
        matched = [c for c in self.regression.cases if c.case_id == case_id]
        if not matched:
            raise KeyError(f"Unknown regression case_id: {case_id}")
        baseline_source = body.get("baseline_source") or self.registry.get_policy_source()
        if not str(baseline_source).strip():
            raise ValueError("baseline_source is required")
        cand_sources = body.get("candidate_sources")
        if cand_sources is None and not bool(body.get("use_live_generator", False)):
            raise ValueError("Provide candidate_sources or explicitly set use_live_generator=True")
        heldout = body.get("heldout_scenarios") or [
            {"scenario_id": "h1_default", "preset": "default", "expect_status": "completed"},
            {
                "scenario_id": "h2_slip_timeout",
                "preset": "default",
                "fault_inject_slip_xy_m": [0.032, -0.012],
                "simulate_timeout": True,
                "expect_status": "completed",
            },
        ]
        new_version = str(body.get("new_version") or f"v-nightly-{int(time.time())}")
        raw_hyps = body.get("hypotheses")
        hypotheses = [RepairHypothesis.from_dict(h) for h in raw_hyps] if raw_hyps is not None else None
        return run_nightly_evolution(
            self.driver,
            self.config,
            self.workspace_dir,
            baseline_source=str(baseline_source),
            target_case=matched[0],
            regression_suite=self.regression,
            release_registry=self.registry,
            skill_store=self.skills,
            heldout_scenarios=heldout,
            new_version=new_version,
            hypotheses=hypotheses,
            candidate_sources=cand_sources,
            run_shadow_check=bool(body.get("run_shadow_check", True)),
            max_candidates=int(body.get("max_candidates", 3)),
        )

    def profile_trials(self, body: Mapping[str, Any]) -> dict[str, Any]:
        trials = body.get("trials")
        if trials is None:
            # Default to workspace benchmark results if present
            bm_path = self.workspace_dir / "benchmark" / "benchmark_results.json"
            if bm_path.is_file():
                trials = json.loads(bm_path.read_text(encoding="utf-8")).get("trials") or []
            else:
                trials = []
        threshold = float(body.get("slow_step_threshold_s", 8.0))
        return aggregate_trial_profiles(trials, slow_step_threshold_s=threshold)

    @_exclusive
    def record_autonomy_evidence(self, body: Mapping[str, Any]) -> dict[str, Any]:
        ev = StageEvidence(
            stage=str(body["stage"]),
            policy_sha256=str(body["policy_sha256"]),
            config_sha256=str(body["config_sha256"]),
            sdk_contract_sha256=str(body["sdk_contract_sha256"]),
            report_id=str(body["report_id"]),
            passed=bool(body["passed"]),
            total_trials=int(body["total_trials"]),
            human_interventions=int(body.get("human_interventions", 0)),
            notes=str(body.get("notes", "")),
        )
        return {"recorded": self.autonomy.record_evidence(ev)}

    def check_autonomy_promotion(self, body: Mapping[str, Any]) -> dict[str, Any]:
        return self.autonomy.check_promotion(
            policy_sha256=str(body["policy_sha256"]),
            target_stage=str(body["target_stage"]),
            sdk_contract_sha256=body.get("sdk_contract_sha256"),
            require_recorded_data=bool(body.get("require_recorded_data", False)),
            max_live_intervention_rate=float(body.get("max_live_intervention_rate", 0.1)),
        )

    def check_portability(self, body: Mapping[str, Any]) -> dict[str, Any]:
        source = str(body.get("policy_source") or "")
        if not source.strip():
            raise ValueError("policy_source is required")
        return check_policy_portability(source)

    @_exclusive
    def execute_scenario(self, body: Mapping[str, Any]) -> dict[str, Any]:
        policy_source = body.get("policy_source")
        if not policy_source:
            policy_source = self.registry.get_policy_source()
        scenario = dict(body.get("scenario") or {"preset": "default"})
        cmd_id = str(body.get("command_id") or f"engine-{time.time_ns()}")
        if body.get("reset", True):
            self.driver.reset_scenario(scenario)
        res = self.driver.run_policy_scenario(str(policy_source), command_id=cmd_id, scenario=scenario)
        attr = attribute_trial(res).to_dict()
        steps_prof = profile_steps(
            res.get("step_records") or [{"method": m} for m in (res.get("methods") or ())],
            total_wall_s=res.get("wall_s"),
        )
        captured = None
        if body.get("auto_capture_regression", True):
            case = self.regression.capture_failure(res, scenario_context=scenario)
            if case is not None:
                captured = case.to_dict()
        return {
            "execution": res,
            "attribution": attr,
            "step_profile": steps_prof,
            "regression_captured": captured,
        }


def create_engine_server(
    service: SiraEngineService,
    *,
    host: str = "127.0.0.1",
    port: int = 8870,
) -> ThreadingHTTPServer:
    """Create a headless ThreadingHTTPServer exposing SIRA Engine /v1/... REST API."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: Any, status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            try:
                if path == "/v1/health":
                    self._send_json(service.health())
                elif path == "/v1/capabilities":
                    raw_miss = qs.get("missing", [])
                    check_missing = tuple(m for item in raw_miss for m in item.split(",") if m) if raw_miss else OVEN_REQUIRED_METHODS
                    self._send_json(service.capabilities(check_missing=check_missing))
                elif path == "/v1/releases/package":
                    self._send_json(service.registry.transfer_package(qs.get("version", [None])[0]))
                elif path == "/v1/releases":
                    self._send_json(service.releases_status())
                elif path == "/v1/skills":
                    self._send_json(service.applicable_skills())
                elif path == "/v1/regression/cases":
                    self._send_json(service.list_regression_cases())
                elif path == "/v1/screening":
                    self._send_json(service.list_screening_sessions())
                elif path == "/v1/telemetry/attribution":
                    self._send_json(service.profile_trials({}))
                else:
                    self._send_json({"error": f"Unknown endpoint: {path}"}, HTTPStatus.NOT_FOUND)
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                body = self._read_json()
                if path == "/v1/teaching/spec":
                    self._send_json(service.build_teaching_spec(body))
                elif path == "/v1/releases/qualify":
                    self._send_json(service.qualify_release(body))
                elif path == "/v1/releases/rollback":
                    self._send_json(service.rollback_release(body))
                elif path == "/v1/regression/capture":
                    self._send_json(service.capture_regression_case(body))
                elif path == "/v1/regression/gate":
                    self._send_json(service.run_regression_gate(body))
                elif path == "/v1/repair/screen":
                    self._send_json(service.screen_repair(body))
                elif path == "/v1/shift/reconcile":
                    self._send_json(reconcile_shift_order(service.driver, service.config, service.workspace_dir, body["command_id"]))
                elif path == "/v1/shift/run":
                    self._send_json(service.run_shift(body))
                elif path == "/v1/nightly/evolve":
                    self._send_json(service.run_nightly(body))
                elif path == "/v1/telemetry/profile":
                    self._send_json(service.profile_trials(body))
                elif path == "/v1/autonomy/evidence":
                    self._send_json(service.record_autonomy_evidence(body))
                elif path == "/v1/autonomy/check":
                    self._send_json(service.check_autonomy_promotion(body))
                elif path == "/v1/policy/portability":
                    self._send_json(service.check_portability(body))
                elif path == "/v1/execute":
                    self._send_json(service.execute_scenario(body))
                else:
                    self._send_json({"error": f"Unknown endpoint: {path}"}, HTTPStatus.NOT_FOUND)
            except WorkcellConflict as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.CONFLICT)
            except (KeyError, ValueError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return ThreadingHTTPServer((host, port), Handler)

TraxEngineService = SiraEngineService
