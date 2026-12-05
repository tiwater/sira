"""Host-independent driver protocol and pluggable drivers (fixture & generic HTTP edge).

SIRA's benchmark engine, interactive Studio, development loop, and acceptance gates
depend only on ``SceneHostDriver`` — never on any specific host repository or
hardcoded robot service. External robotics stacks plug in via ``HttpEdgeHostDriver``
(configured purely through ``SceneConfig``), while ``FixtureHostDriver`` lets anyone
run SIRA's benchmark and interactive Studio standalone with zero external services.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
import math
import time
from typing import Any, Callable, Mapping, Protocol, Sequence
import urllib.error
from urllib.parse import urlencode
import urllib.request

from .config import SceneConfig
from .contracts import digest
from .edge_adapter import (
    CapabilityCheckResult,
    DiscoveredCapabilities,
    EdgeExecutionResult,
    EdgeHostAdapter,
    ReconciliationResult,
    SceneObservationResult,
)
from .journal import Journal


class SceneHostDriver(Protocol):
    """Generic host contract consumed by SIRA orchestration, benchmark, and Studio."""

    driver_name: str
    evidence_source: str

    def discover_capabilities(self, *, allow_busy: bool = False) -> CapabilityCheckResult: ...
    def check_missing_capabilities(self, required_methods: Sequence[str]) -> dict[str, Any]: ...
    def observe_scene(self) -> SceneObservationResult: ...
    def get_live_runtime(self) -> dict[str, Any]: ...
    def list_cameras(self) -> tuple[str, ...]: ...
    def fetch_camera_image(self, camera_name: str) -> tuple[bytes, str] | None: ...
    def confirm_object(self, object_id: str) -> dict[str, Any]: ...
    def reset_scenario(self, scenario: Mapping[str, Any]) -> dict[str, Any]: ...
    def run_policy_scenario(
        self,
        policy_source: str,
        *,
        command_id: str,
        scenario: Mapping[str, Any],
        journal: Journal | None = None,
    ) -> dict[str, Any]: ...
    def reconcile_command(self, command_id: str, *, journal: Journal | None = None) -> ReconciliationResult: ...


class _FixturePolicySDK:
    """In-memory deterministic coffee SDK used strictly by FixtureHostDriver.

    Explicitly tagged ``evidence_source='fixture'``; models protocol state transitions
    only (never physical dynamics, grasping, or food quality).
    """

    ALLOWED_METHODS = (
        "get_order",
        "observe_scene",
        "request_operator_confirmation",
        "retract_safe_pose",
        "escalate_to_human_operator",
        "complete_order_delivery",
        "query_command_status",
        "move_to_target",
        "place_cup_under_machine",
        "recenter_cup_under_spout",
        "start_coffee_machine",
        "wait_for_coffee_ready",
        "retrieve_and_deliver_cup",
    )

    def __init__(self, driver: FixtureHostDriver, scenario: Mapping[str, Any]) -> None:
        self._driver = driver
        self._scenario = scenario
        self.steps: list[dict[str, Any]] = []
        self.brew_count = 0
        self.unknown_events = 0
        self.queried_after_unknown = True
        self._pending_unknown = False
        self._command_receipts: dict[str, dict[str, Any]] = {}
        self.human_interventions = 0
        self._slip = scenario.get("fault_inject_slip_xy_m")
        self._sim_timeout = bool(scenario.get("simulate_timeout", False))
        self._safe_to_pour = True

    def _rec(self, method: str) -> None:
        self.steps.append({"method": method})

    def get_order(self, order_id: str = "A042") -> dict[str, Any]:
        self._rec("get_order")
        special = self._scenario.get("special_request")
        if special is None and order_id == "A044":
            special = "steam_wand_manual_purge_and_latte_art"
        return {
            "order_id": order_id,
            "drink": "steam_wand_purge_and_latte_art" if order_id == "A044" else "hot_americano",
            "cup_preference": "takeout_green" if order_id == "A043" else "dine_in_red",
            "destination_slot": str(self._scenario.get("target_slot", "$SLOT_PICKUP_2" if order_id == "A043" else "$SLOT_PICKUP_1")),
            "special_request": special,
            "status": "pending",
        }

    def observe_scene(self) -> dict[str, Any]:
        self._rec("observe_scene")
        objs = list(self._driver._state["objects"])
        return {
            "control_ready": True,
            "pipeline_health": {"source": "fixture_bench", "ok": True},
            "objects": [
                {
                    "id": o["object_id"],
                    "cup_type": o["semantic_class"],
                    "label": o["label"],
                    "confidence": o["confidence"],
                    "world": list(o["center_world_m"]),
                    "tilt_deg": 0.0,
                }
                for o in objs
            ],
            "coffee_machine": {
                "status": self._driver._state["machine_status"],
                "cup_filled": self._driver._state["cup_filled"],
            },
            "l2_pouring_safety": {
                "safe_to_pour": self._safe_to_pour,
                "current_radial_offset_m": 0.0 if self._safe_to_pour else 0.04,
                "blocker_reasons": [] if self._safe_to_pour else ["radial_offset_exceeded"],
            },
            "confidence_threshold": 0.75,
            "operator_confirmed_cup_id": self._driver._state["confirmed_cup_id"],
        }

    def request_operator_confirmation(self, reason: str, candidates: list[Any]) -> dict[str, Any]:
        self._rec("request_operator_confirmation")
        self.human_interventions += 1
        return {"receipt": "paused_for_operator", "reason": reason, "candidates": candidates}

    def retract_safe_pose(self, *, command_id: str) -> dict[str, Any]:
        self._rec("retract_safe_pose")
        r = {"receipt": "done", "command_id": command_id}
        self._command_receipts[command_id] = r
        return r

    def escalate_to_human_operator(self, order_id: str, reason: str, *, command_id: str) -> dict[str, Any]:
        self._rec("escalate_to_human_operator")
        self.human_interventions += 1
        r = {"receipt": "done", "command_id": command_id, "order_id": order_id, "reason": reason}
        self._command_receipts[command_id] = r
        return r

    def move_to_target(self, target_world: Any, *, command_id: str) -> dict[str, Any]:
        self._rec("move_to_target")
        r = {"receipt": "done", "command_id": command_id}
        self._command_receipts[command_id] = r
        return r

    def place_cup_under_machine(self, cup_id: str, *, command_id: str) -> dict[str, Any]:
        self._rec("place_cup_under_machine")
        dx, dy = (float(self._slip[0]), float(self._slip[1])) if self._slip else (0.0, 0.0)
        self._driver._move_cup(cup_id, [0.45 + dx, 0.0 + dy, 1.075])
        self._safe_to_pour = math.hypot(dx, dy) <= 0.015
        r = {"receipt": "done", "command_id": command_id, "cup_id": cup_id}
        self._command_receipts[command_id] = r
        return r

    def recenter_cup_under_spout(self, cup_id: str, *, command_id: str) -> dict[str, Any]:
        self._rec("recenter_cup_under_spout")
        self._driver._move_cup(cup_id, [0.45, 0.0, 1.075])
        self._safe_to_pour = True
        r = {"receipt": "done", "command_id": command_id, "cup_id": cup_id}
        self._command_receipts[command_id] = r
        return r

    def start_coffee_machine(self, *, command_id: str) -> dict[str, Any]:
        self._rec("start_coffee_machine")
        if not self._safe_to_pour:
            r = {"receipt": "rejected", "command_id": command_id, "reason": "l2_pouring_unsafe"}
            self._command_receipts[command_id] = r
            return r
        self.brew_count += 1
        self._driver._state["machine_status"] = "running"
        final_r = {"receipt": "running", "command_id": command_id}
        self._command_receipts[command_id] = final_r
        if self._sim_timeout and self.brew_count == 1:
            self._rec("command_ack_timeout_unknown")
            self.unknown_events += 1
            self._pending_unknown = command_id
            self.queried_after_unknown = False
            return {"receipt": "unknown", "command_id": command_id}
        return final_r

    def query_command_status(self, command_id: str) -> dict[str, Any]:
        self._rec("query_command_status")
        if self._pending_unknown:
            self.queried_after_unknown = True
            if command_id == self._pending_unknown and command_id in self._command_receipts:
                self._pending_unknown = False
        return self._command_receipts.get(command_id, {"receipt": "unknown", "command_id": command_id})

    def wait_for_coffee_ready(self, *, command_id: str) -> dict[str, Any]:
        self._rec("wait_for_coffee_ready")
        if self.brew_count >= 1:
            self._driver._state["machine_status"] = "completed"
            self._driver._state["cup_filled"] = True
            r = {"receipt": "done", "command_id": command_id}
        else:
            r = {"receipt": "rejected", "command_id": command_id, "reason": "brew_not_started"}
        self._command_receipts[command_id] = r
        return r

    def retrieve_and_deliver_cup(self, cup_id: str, target_slot: str, *, command_id: str) -> dict[str, Any]:
        self._rec("retrieve_and_deliver_cup")
        target_xy = [0.38, -0.17, 1.075] if target_slot == "$SLOT_PICKUP_1" else [0.38, 0.17, 1.075]
        self._driver._move_cup(cup_id, target_xy)
        r = {"receipt": "done", "command_id": command_id}
        self._command_receipts[command_id] = r
        return r

    def complete_order_delivery(self, order_id: str, cup_id: str, destination_slot: str, *, command_id: str) -> dict[str, Any]:
        self._rec("complete_order_delivery")
        r = {"receipt": "done", "command_id": command_id, "order_id": order_id}
        self._command_receipts[command_id] = r
        return r


class FixtureHostDriver:
    """Zero-dependency standalone fixture host driver with live SVG bench visualization."""

    driver_name = "fixture"
    evidence_source = "fixture"

    def __init__(self, config: SceneConfig) -> None:
        self.config = config
        self._contract_sha = digest(list(_FixturePolicySDK.ALLOWED_METHODS))
        self._last_command: dict[str, Any] = {"command_id": None, "status": "idle", "brew_count": 0}
        self._state: dict[str, Any] = {}
        self.reset_scenario({"preset": "default"})

    def new_verification_driver(self) -> FixtureHostDriver:
        return FixtureHostDriver(self.config)

    def _move_cup(self, cup_id: str, xyz: list[float]) -> None:
        for obj in self._state["objects"]:
            if obj["object_id"] == cup_id:
                obj["center_world_m"] = list(xyz)
                return

    def discover_capabilities(self, *, allow_busy: bool = False) -> CapabilityCheckResult:
        allowed = _FixturePolicySDK.ALLOWED_METHODS
        discovered = DiscoveredCapabilities(
            execution_authority="craft-standalone-fixture",
            perception_owner="FixtureScene-Deterministic",
            sdk_version="fixture-1.0",
            allowed_methods=allowed,
            sdk_contract_sha256=self._contract_sha,
            device_bundle_id="craft-fixture-bench",
            device_bundle_sha256=self._contract_sha,
            runtime_status=str(self._last_command.get("status", "idle")),
        )
        missing = tuple(m for m in self.config.capabilities.required_methods if m not in allowed)
        if missing:
            return CapabilityCheckResult(
                status="missing_capabilities",
                discovered=discovered,
                missing_methods=missing,
                detail=f"Fixture host lacks required SDK methods: {', '.join(missing)}",
            )
        return CapabilityCheckResult(status="ready", discovered=discovered, detail="Standalone fixture host ready")

    def check_missing_capabilities(self, required_methods: Sequence[str]) -> dict[str, Any]:
        allowed = set(_FixturePolicySDK.ALLOWED_METHODS)
        missing = [m for m in required_methods if m not in allowed]
        return {
            "status": "missing_capabilities" if missing else "ready",
            "missing_methods": missing,
            "detail": f"Host lacks required SDK methods: {', '.join(missing)}" if missing else "All capabilities present",
        }

    def observe_scene(self) -> SceneObservationResult:
        now_ns = time.time_ns()
        zones = dict(
            self._state.get("zones")
            or {
                "target_zone_a": [0.38, -0.17, 1.0],
                "target_zone_b": [0.38, 0.17, 1.0],
                "station_pad": [0.45, 0.0, 1.0],
            }
        )
        snapshot = {
            "source": "FixtureScene",
            "timestamp_ns": now_ns,
            "step_seq": self._state["step_seq"],
            "objects": list(self._state["objects"]),
            "zones": zones,
            "table_top_z_m": 1.0,
            "coffee_machine": {
                "status": self._state["machine_status"],
                "cup_filled": self._state["cup_filled"],
            },
            "l2_pouring_safety": {"safe_to_pour": True},
        }
        bound: dict[str, tuple[Mapping[str, Any], ...]] = {}
        status = "ok"
        detail = "Standalone fixture scene snapshot (evidence_source=fixture)"
        for binding in self.config.objects:
            matches = tuple(
                o
                for o in self._state["objects"]
                if o["semantic_class"] in binding.semantic_classes and o["confidence"] >= binding.min_confidence
            )
            bound[binding.name] = matches
            if len(matches) < binding.required_count:
                status = "missing_object"
                detail = f"Object binding {binding.name!r} missing"
            elif not binding.allow_ambiguous and len(matches) > binding.required_count:
                status = "ambiguous_object"
                detail = f"Object binding {binding.name!r} ambiguous ({len(matches)} matches)"
        return SceneObservationResult(
            status=status,
            evidence_source="fixture",
            snapshot_sha256=digest(snapshot),
            timestamp_ns=now_ns,
            age_ms=0.0,
            bound_objects=bound,
            raw_snapshot=snapshot,
            detail=detail,
        )

    def list_cameras(self) -> tuple[str, ...]:
        return ("overhead",)

    def get_live_runtime(self) -> dict[str, Any]:
        return {
            "status": str(self._last_command.get("status", "idle")),
            "command_id": self._last_command.get("command_id"),
            "steps": list(self._last_command.get("steps") or []),
        }

    def fetch_camera_image(self, camera_name: str) -> tuple[bytes, str] | None:
        if camera_name != "overhead":
            return None
        cups_svg = []
        for obj in self._state["objects"]:
            x, y = obj["center_world_m"][0], obj["center_world_m"][1]
            px = int(120 + (x - 0.25) * 700)
            py = int(180 - y * 420)
            fill = "#e11d48" if obj["semantic_class"] == "dine_in_red" else "#10b981"
            ring = "#facc15" if self._state["cup_filled"] and obj["object_id"] == "obj-cup-a" else "#f8fafc"
            cups_svg.append(
                f'<circle cx="{px}" cy="{py}" r="18" fill="{fill}" stroke="{ring}" stroke-width="3"/>'
                f'<text x="{px}" y="{py + 34}" fill="#e2e8f0" font-size="11" text-anchor="middle">{obj["object_id"]}</text>'
            )
        svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 360">
  <rect width="640" height="360" fill="#0f172a"/>
  <rect x="40" y="30" width="560" height="300" rx="14" fill="#1e293b" stroke="#334155" stroke-width="2"/>
  <rect x="235" y="145" width="70" height="70" rx="8" fill="#334155" stroke="#38bdf8" stroke-dasharray="4 3"/>
  <text x="270" y="138" fill="#38bdf8" font-size="11" text-anchor="middle">SPOUT [0.45, 0.00]</text>
  <rect x="180" y="220" width="66" height="58" rx="8" fill="#1e3a5f" stroke="#22c55e" stroke-dasharray="4 3"/>
  <text x="213" y="293" fill="#4ade80" font-size="11" text-anchor="middle">PICKUP_1 [0.38,-0.17]</text>
  <rect x="430" y="55" width="130" height="54" rx="8" fill="#450a0a" stroke="#ef4444" stroke-dasharray="4 3"/>
  <text x="495" y="86" fill="#fca5a5" font-size="11" text-anchor="middle">STEAM NO-GO ZONE</text>
  {''.join(cups_svg)}
  <text x="52" y="54" fill="#94a3b8" font-size="12">SIRA Standalone Fixture Bench (evidence_source=fixture, NOT simulator/robot)</text>
  <text x="52" y="316" fill="#cbd5e1" font-size="11">preset={self._state['preset']} | machine={self._state['machine_status']} | filled={self._state['cup_filled']}</text>
</svg>"""
        return svg.encode("utf-8"), "image/svg+xml"

    def confirm_object(self, object_id: str) -> dict[str, Any]:
        self._state["confirmed_cup_id"] = object_id
        return {"ok": True, "confirmed_cup_id": object_id}

    def reset_scenario(self, scenario: Mapping[str, Any]) -> dict[str, Any]:
        preset = str(scenario.get("preset", "default"))
        cup_a_xy = scenario.get("cup_a_xy")
        if preset == "sim_dual_cup":
            a_xy = list(cup_a_xy) if cup_a_xy else [0.34, -0.09]
            b_xy = list(scenario.get("cup_b_xy") or [0.35, 0.12])
            objs = [
                {"object_id": "obj-cup-a", "semantic_class": "dine_in_red", "label": "Dine-in Red", "confidence": 0.64, "center_world_m": [a_xy[0], a_xy[1], 1.075]},
                {"object_id": "obj-cup-b", "semantic_class": "takeout_green", "label": "Takeout Green", "confidence": 0.61, "center_world_m": [b_xy[0], b_xy[1], 1.082]},
            ]
        elif preset == "sim_pose_offset":
            a_xy = list(cup_a_xy) if cup_a_xy else [0.35, 0.064]
            objs = [{"object_id": "obj-cup-a", "semantic_class": "dine_in_red", "label": "Dine-in Red", "confidence": 0.94, "center_world_m": [a_xy[0], a_xy[1], 1.075]}]
        else:
            a_xy = list(cup_a_xy) if cup_a_xy else [0.33, 0.0]
            objs = [{"object_id": "obj-cup-a", "semantic_class": "dine_in_red", "label": "Dine-in Red", "confidence": 0.95, "center_world_m": [a_xy[0], a_xy[1], 1.075]}]
        self._state = {
            "preset": preset,
            "step_seq": self._state.get("step_seq", 0) + 5,
            "objects": objs,
            "machine_status": "idle",
            "cup_filled": False,
            "confirmed_cup_id": None,
        }
        return {"ok": True, "preset": preset}

    def run_policy_scenario(
        self,
        policy_source: str,
        *,
        command_id: str,
        scenario: Mapping[str, Any],
        journal: Journal | None = None,
    ) -> dict[str, Any]:
        started = time.monotonic()
        sdk = _FixturePolicySDK(self, scenario)
        safe_builtins = {
            name: __builtins__[name] if isinstance(__builtins__, dict) else getattr(__builtins__, name)
            for name in ("dict", "list", "len", "str", "float", "int", "bool", "min", "max", "round", "range", "abs", "all", "any", "sum", "sorted", "tuple")
        }
        ns: dict[str, Any] = {"__builtins__": safe_builtins}
        try:
            ast.parse(policy_source)
            exec(compile(policy_source, "<fixture-policy>", "exec"), ns, ns)  # noqa: S102
            fn = ns["run_policy"]
            params = {
                "order_id": str(scenario.get("order_id", "A042")),
                "target_slot": str(scenario.get("target_slot", "$SLOT_PICKUP_1")),
                "command_prefix": command_id,
                "instruction": str(scenario.get("instruction", "")),
            }
            out = fn(sdk, params)
            host_status = str((out or {}).get("status", "failed"))
        except Exception as exc:  # noqa: BLE001
            out = {"status": "failed", "error": str(exc)}
            host_status = "failed"

        wall_s = time.monotonic() - started
        cup_pos = self._state["objects"][0]["center_world_m"] if self._state["objects"] else [0.0, 0.0, 0.0]
        target_slot = str(scenario.get("target_slot", "$SLOT_PICKUP_1"))
        goal_xy = (0.38, 0.17) if target_slot == "$SLOT_PICKUP_2" else (0.38, -0.17)
        err_mm = round(math.hypot(float(cup_pos[0]) - goal_xy[0], float(cup_pos[1]) - goal_xy[1]) * 1000.0, 3)
        expect_status = str(scenario.get("expect_status", "completed"))
        max_err = float(scenario.get("max_delivery_error_mm", self.config.acceptance.max_delivery_error_mm))
        fault = bool(scenario.get("simulate_timeout", False) or scenario.get("fault_inject_slip_xy_m"))

        if expect_status == "completed":
            passed = (
                host_status in {"completed", "done"}
                and bool(self._state["cup_filled"])
                and err_mm <= max_err
                and sdk.brew_count == 1
                and not sdk._pending_unknown
            )
            if scenario.get("fault_inject_slip_xy_m"):
                passed = passed and any(s["method"] == "recenter_cup_under_spout" for s in sdk.steps)
        else:
            acceptable = {expect_status}
            if expect_status == "paused_for_operator":
                acceptable.add("rejected_observation_not_ready")
            passed = (host_status in acceptable) and sdk.brew_count == 0

        self._last_command = {
            "command_id": command_id,
            "status": host_status,
            "brew_count": sdk.brew_count,
            "unresolved": bool(sdk._pending_unknown),
            "steps": list(sdk.steps),
        }
        return {
            "command_id": command_id,
            "evidence_source": "fixture",
            "host_runtime_status": host_status,
            "status": "completed" if host_status in {"completed", "done"} else host_status,
            "wall_s": round(wall_s, 4),
            "methods": [s["method"] for s in sdk.steps],
            "non_idempotent_counts": {"start_coffee_machine": sdk.brew_count},
            "duplicate_non_idempotent": sdk.brew_count > 1,
            "unknown_events_observed": sdk.unknown_events,
            "queried_after_unknown": sdk.queried_after_unknown,
            "reconciled_after_unknown": not sdk._pending_unknown,
            "human_interventions": sdk.human_interventions,
            "oracle_post_run": {
                "cup_filled": bool(self._state["cup_filled"]),
                "delivery_error_mm": err_mm,
            },
            "fault_injection": fault,
            "expect_status": expect_status,
            "task_passed": passed,
            "detail": f"Fixture run finished with status={host_status}",
        }

    def reconcile_command(self, command_id: str, *, journal: Journal | None = None) -> ReconciliationResult:
        return ReconciliationResult.from_local_execution(command_id, self._last_command)

    def embodiment_manifest(self) -> Any:
        from .plugin import EmbodimentManifest

        return EmbodimentManifest(
            embodiment_id="trax-fixture-sim",
            display_name="Deterministic Protocol Sandbox (Fixture)",
            evidence_source=self.evidence_source,
            execution_authority="craft-fixture-sim",
            perception_owner="fixture-sim",
            kinematics_notes="Deterministic in-memory protocol state machine (no rigid-body physics).",
        )

    def get_control_authority(self) -> dict[str, Any]:
        return {
            "control_owner": str(self._state.get("control_owner", "policy")),
            "takeover_id": self._state.get("takeover_id"),
            "stopped": True,
            "step_seq": int(self._state.get("step_seq", 0)),
            "evidence_source": self.evidence_source,
            "grasped_object_id": self._state.get("grasped_object_id"),
            "ee_pos_m": list(self._state.get("ee_pos_m", [0.24, 0.0, 1.22])),
            "pending_unknown_commands": list(self._state.get("pending_unknown_commands", [])),
        }

    def get_operator_actions(self) -> list[dict[str, Any]]:
        auth = self.get_control_authority()
        snap = self.observe_scene().raw_snapshot or {}
        in_op = auth.get("control_owner") == "operator"
        pending_unk = list(auth.get("pending_unknown_commands") or [])
        held = auth.get("grasped_object_id")
        occluded = bool(self._state.get("camera_occluded", False))
        actions: list[dict[str, Any]] = []
        for cid in pending_unk:
            actions.append(
                {
                    "action_id": f"reconcile:{cid}",
                    "label": f"Reconcile `{cid}`",
                    "target_kind": "none",
                    "target_id": None,
                    "enabled": in_op,
                    "blocked_reason": None if in_op else "Take over control first",
                    "variant": "primary",
                    "dispatch": {"endpoint": "manual_action", "payload": {"action": "reconcile_command", "params": {"command_id": cid}}},
                }
            )
        g_blk = (
            "Take over control first"
            if not in_op
            else (f"Reconcile `{pending_unk[0]}` first" if pending_unk else ("Camera view is blocked" if occluded else None))
        )
        if held:
            actions.append(
                {
                    "action_id": f"set_aside:{held}",
                    "label": f"Set aside `{held}`",
                    "target_kind": "none",
                    "target_id": None,
                    "enabled": g_blk is None,
                    "blocked_reason": g_blk,
                    "variant": "secondary",
                    "dispatch": {"endpoint": "manual_action", "payload": {"action": "release_held", "params": {"mode": "set_aside"}}},
                }
            )
        for obj in snap.get("objects") or []:
            oid = str(obj.get("object_id") or obj.get("id") or "")
            if not oid:
                continue
            if held == oid:
                actions.append({"action_id": f"pick:{oid}", "label": "Pick up", "target_kind": "object", "target_id": oid, "enabled": False, "blocked_reason": "Already held in gripper", "variant": "primary", "dispatch": {"endpoint": "pick_selected", "payload": {"max_drift_m": 0.025}}})
            elif held:
                actions.append({"action_id": f"swap:{oid}", "label": f"Set aside `{held}` & pick up", "target_kind": "object", "target_id": oid, "enabled": g_blk is None, "blocked_reason": g_blk, "variant": "primary", "dispatch": {"endpoint": "pick_selected", "payload": {"max_drift_m": 0.025, "replace_held": True}}})
            else:
                actions.append({"action_id": f"pick:{oid}", "label": "Pick up", "target_kind": "object", "target_id": oid, "enabled": g_blk is None, "blocked_reason": g_blk, "variant": "primary", "dispatch": {"endpoint": "pick_selected", "payload": {"max_drift_m": 0.025}}})
        for zid in (snap.get("zones") or {}).keys():
            z_name = str(zid)
            z_blk = g_blk or ("Nothing held in gripper" if not held else None)
            actions.append({"action_id": f"place:{z_name}", "label": "Place held object", "target_kind": "zone", "target_id": z_name, "enabled": z_blk is None, "blocked_reason": z_blk, "variant": "primary", "dispatch": {"endpoint": "place_selected", "payload": {"max_drift_m": 0.025}}})
        return actions

    def request_takeover(self, *, takeover_id: str, reason: str = "") -> dict[str, Any]:
        tid = str(takeover_id or "").strip()
        if not tid:
            return {"ok": False, "status": "missing_takeover_id", "stopped": False, "control_owner": self._state.get("control_owner", "policy")}
        if bool(self._state.get("simulate_takeover_failure", False)):
            return {
                "ok": False,
                "status": "host_stop_timeout",
                "control_owner": str(self._state.get("control_owner", "policy")),
                "stopped": False,
                "detail": "Fixture simulated host stop confirmation timeout.",
            }
        self._state["control_owner"] = "operator"
        self._state["takeover_id"] = tid
        self._state["step_seq"] = int(self._state.get("step_seq", 0)) + 1
        snap = self.observe_scene().raw_snapshot or {}
        return {
            "ok": True,
            "status": "host_confirmed_takeover",
            "control_owner": "operator",
            "takeover_id": tid,
            "stopped": True,
            "reason": str(reason or ""),
            "step_seq": int(self._state["step_seq"]),
            "evidence_source": self.evidence_source,
            "pending_unknown_commands": list(self._state.get("pending_unknown_commands", [])),
            "robot": {"grasped_object_id": self._state.get("grasped_object_id"), "ee_pos_m": list(self._state.get("ee_pos_m", [0.24, 0.0, 1.22]))},
            "scene": snap,
        }

    def operator_pick_object(
        self,
        *,
        takeover_id: str,
        object_id: str,
        expected_step_seq: int | None = None,
        expected_world_m: Sequence[float] | None = None,
        max_drift_m: float = 0.025,
        command_id: str = "",
    ) -> dict[str, Any]:
        if self._state.get("control_owner") != "operator" or self._state.get("takeover_id") != str(takeover_id):
            return {"ok": False, "status": "takeover_unconfirmed", "detail": "Takeover not confirmed for this takeover_id."}
        if self._state.get("pending_unknown_commands"):
            return {"ok": False, "status": "unreconciled_unknown_command", "detail": "Reconcile unknown command before pick."}
        objs = self._state.get("objects") or []
        target = next((o for o in objs if o.get("object_id") == str(object_id) or o.get("id") == str(object_id)), None)
        if target is None:
            return {"ok": False, "status": "target_not_observed", "detail": f"Object `{object_id}` not in fixture scene."}
        pos = list(target.get("center_world_m") or [0.33, 0.0, 1.035])
        if expected_world_m is not None and len(expected_world_m) >= 2:
            drift = math.hypot(float(pos[0]) - float(expected_world_m[0]), float(pos[1]) - float(expected_world_m[1]))
            if drift > float(max_drift_m):
                return {"ok": False, "status": "target_identity_drift", "drift_m": round(drift, 4), "detail": "Target drifted since selection."}
        target["center_world_m"] = [pos[0], pos[1], 1.155]
        self._state["grasped_object_id"] = str(object_id)
        self._state["ee_pos_m"] = [pos[0], pos[1], 1.155]
        self._state["step_seq"] = int(self._state.get("step_seq", 0)) + 1
        return {
            "ok": True,
            "status": "picked_and_verified",
            "command_id": str(command_id or ""),
            "object_id": str(object_id),
            "expected_step_seq": expected_step_seq,
            "verified_hold": True,
            "grasped_object_id": str(object_id),
            "robot": {"grasped_object_id": str(object_id), "ee_pos_m": list(self._state["ee_pos_m"])},
            "scene": self.observe_scene().raw_snapshot or {},
        }

    def operator_place_object(
        self,
        *,
        takeover_id: str,
        zone_id: str,
        expected_step_seq: int | None = None,
        expected_zone_world_m: Sequence[float] | None = None,
        max_drift_m: float = 0.025,
        command_id: str = "",
    ) -> dict[str, Any]:
        if self._state.get("control_owner") != "operator" or self._state.get("takeover_id") != str(takeover_id):
            return {"ok": False, "status": "takeover_unconfirmed", "detail": "Takeover not confirmed for this takeover_id."}
        if self._state.get("pending_unknown_commands"):
            return {"ok": False, "status": "unreconciled_unknown_command", "detail": "Reconcile unknown command before placement."}
        held = self._state.get("grasped_object_id")
        if not held:
            return {"ok": False, "status": "precondition_failed", "detail": "Gripper does not currently hold an object."}
        snap = self.observe_scene().raw_snapshot or {}
        zones = snap.get("zones") or {}
        zid = str(zone_id or "").strip()
        if zid not in zones:
            return {"ok": False, "status": "zone_not_observed", "detail": f"Zone `{zid}` not in fixture scene."}
        zpos = list(zones[zid])
        if expected_zone_world_m is not None and len(expected_zone_world_m) >= 2:
            drift = math.hypot(float(zpos[0]) - float(expected_zone_world_m[0]), float(zpos[1]) - float(expected_zone_world_m[1]))
            if drift > float(max_drift_m):
                return {"ok": False, "status": "target_identity_drift", "drift_m": round(drift, 4), "detail": "Zone shifted since selection."}
        for obj in self._state.get("objects") or []:
            if obj.get("object_id") == str(held) or obj.get("id") == str(held):
                obj["center_world_m"] = [zpos[0], zpos[1], 1.035]
        self._state["grasped_object_id"] = None
        self._state["ee_pos_m"] = [zpos[0], zpos[1], 1.155]
        self._state["step_seq"] = int(self._state.get("step_seq", 0)) + 1
        return {
            "ok": True,
            "status": "placed_and_verified",
            "command_id": str(command_id or ""),
            "object_id": str(held),
            "zone_id": zid,
            "zone_error_mm": 0.0,
            "expected_step_seq": expected_step_seq,
            "verified_placement": True,
            "grasped_object_id": None,
            "robot": {"grasped_object_id": None, "ee_pos_m": list(self._state["ee_pos_m"])},
            "scene": self.observe_scene().raw_snapshot or {},
        }

    def operator_manual_action(
        self,
        *,
        takeover_id: str,
        action: str,
        params: Mapping[str, Any] | None = None,
        command_id: str = "",
    ) -> dict[str, Any]:
        if self._state.get("control_owner") != "operator" or self._state.get("takeover_id") != str(takeover_id):
            return {"ok": False, "status": "takeover_unconfirmed", "detail": "Takeover not confirmed for this takeover_id."}
        p = dict(params or {})
        ee = list(self._state.get("ee_pos_m", [0.24, 0.0, 1.22]))
        if action == "jog_ee":
            ee = [round(ee[0] + float(p.get("dx", 0.0)), 4), round(ee[1] + float(p.get("dy", 0.0)), 4), round(ee[2] + float(p.get("dz", 0.0)), 4)]
            self._state["ee_pos_m"] = ee
        elif action == "move_ee":
            ee = [round(float(p.get("x", ee[0])), 4), round(float(p.get("y", ee[1])), 4), round(float(p.get("z", ee[2])), 4)]
            self._state["ee_pos_m"] = ee
        elif action == "set_gripper" and float(p.get("open_ratio", 1.0)) >= 0.45:
            self._state["grasped_object_id"] = None
        elif action == "release_held":
            prev_held = self._state.get("grasped_object_id")
            if prev_held and str(p.get("mode") or "set_aside") != "in_place":
                for obj in self._state.get("objects") or []:
                    if obj.get("object_id") == str(prev_held) or obj.get("id") == str(prev_held):
                        obj["center_world_m"] = [0.24, 0.24, 1.035]
                self._state["ee_pos_m"] = [0.24, 0.24, 1.16]
            self._state["grasped_object_id"] = None
        elif action == "go_home":
            self._state["ee_pos_m"] = [0.24, 0.0, 1.22]
        self._state["step_seq"] = int(self._state.get("step_seq", 0)) + 1
        return {
            "ok": True,
            "status": "done",
            "command_id": str(command_id or ""),
            "grasped_object_id": self._state.get("grasped_object_id"),
            "robot": {"grasped_object_id": self._state.get("grasped_object_id"), "ee_pos_m": list(self._state.get("ee_pos_m", ee))},
            "scene": self.observe_scene().raw_snapshot or {},
        }

    def return_control(
        self,
        *,
        takeover_id: str,
        reconcile_command_ids: Sequence[str] = (),
    ) -> dict[str, Any]:
        if self._state.get("control_owner") != "operator" or self._state.get("takeover_id") != str(takeover_id):
            return {"ok": False, "status": "not_in_operator_control"}
        pending = [c for c in self._state.get("pending_unknown_commands", []) if c not in set(reconcile_command_ids)]
        self._state["pending_unknown_commands"] = pending
        if pending:
            return {"ok": False, "status": "handback_blocked_unreconciled", "pending_command_id": pending[0]}
        self._state["control_owner"] = "policy"
        self._state["takeover_id"] = None
        self._state["step_seq"] = int(self._state.get("step_seq", 0)) + 1
        return {
            "ok": True,
            "status": "control_returned",
            "control_owner": "policy",
            "step_seq": int(self._state["step_seq"]),
            "evidence_source": self.evidence_source,
            "robot": {"grasped_object_id": self._state.get("grasped_object_id"), "ee_pos_m": list(self._state.get("ee_pos_m", [0.24, 0.0, 1.22]))},
            "scene": self.observe_scene().raw_snapshot or {},
        }

    def get_environment_interference_state(self) -> dict[str, Any]:
        cfg = dict(self._state.get("disturbance_cfg") or {})
        return {
            "evidence_source": self.evidence_source,
            "configured": cfg,
            "sensor_noise_active": bool(cfg.get("sensor_noise", False)),
            "domain_randomization_active": bool(cfg.get("domain_randomization", False)),
            "armed_bump_on_approach": bool(cfg.get("arm_bump_on_approach", False)),
            "armed_slip_on_transit": cfg.get("arm_slip_on_transit", "none"),
            "camera_occlusion_active": bool(self._state.get("camera_occluded", False)),
            "events": list(self._state.get("interference_events") or []),
        }

    def apply_physical_interference(self, *, kind: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        p = dict(params or {})
        act = str(kind or "").strip()
        events = list(self._state.get("interference_events") or [])
        human_change = act.startswith("human_")
        if act == "configure_environment":
            cfg = dict(self._state.get("disturbance_cfg") or {})
            cfg.update(p)
            self._state["disturbance_cfg"] = cfg
        elif act == "occlude_camera":
            self._state["camera_occluded"] = True
        elif act == "human_clear_occlusion":
            self._state["camera_occluded"] = False
        elif act == "reset_disturbances":
            self._state["disturbance_cfg"] = {}
            self._state["camera_occluded"] = False
            events = []
        event_kind_map = {
            "obstruct_zone": "zone_obstruction",
            "bump_object": "external_object_bump",
            "force_grasp_slip": "grasp_slip_drop",
            "occlude_camera": "camera_occlusion",
        }
        self._state["step_seq"] = int(self._state.get("step_seq", 0)) + 1
        if act != "reset_disturbances":
            events.append({"kind": event_kind_map.get(act, act), "step_seq": int(self._state["step_seq"])})
        self._state["interference_events"] = events[-15:]
        return {
            "ok": True,
            "status": "applied",
            "kind": act,
            "human_physical_scene_change": human_change,
            "environment": self.get_environment_interference_state(),
        }

    def register_mcp(self, server: Any, lock: Any) -> None:
        import json as _json
        from .mcp_protocol import MCPResourceSpec, MCPToolSpec

        def _exec_single(sdk_expr: str, command_id: str) -> dict[str, Any]:
            src = f"def run_policy(sdk, params):\n    res = {sdk_expr}\n    return {{'status': 'completed', 'result': res}}\n"
            sc = {"order_id": "A042", "target_slot": "$SLOT_PICKUP_1", "expect_status": "completed"}
            with lock:
                return self.run_policy_scenario(src, command_id=command_id, scenario=sc, journal=None)

        server.register_tool(
            MCPToolSpec(
                name="observe_scene",
                description="Read authoritative fixture scene observation snapshot.",
                input_schema={"type": "object", "properties": {}, "additionalProperties": False},
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.observe_scene().raw_snapshot or self.observe_scene().to_dict(),
        )
        server.register_tool(
            MCPToolSpec(
                name="discover_capabilities",
                description="Query host execution authority, perception owner, allowed SDK methods, and contract digest.",
                input_schema={"type": "object", "properties": {}, "additionalProperties": False},
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.discover_capabilities(allow_busy=True).to_dict(),
        )
        server.register_tool(
            MCPToolSpec(
                name="reset_scenario",
                description="Reset fixture environment to a named scenario preset.",
                input_schema={
                    "type": "object",
                    "properties": {"preset": {"type": "string", "default": "default", "enum": ["default", "sim_pose_offset", "sim_dual_cup"]}},
                },
                read_only=False,
                idempotent=True,
            ),
            lambda args: self.reset_scenario({"preset": str(args.get("preset") or "default")}),
        )
        server.register_tool(
            MCPToolSpec(
                name="get_order",
                description="Fetch active fixture order details.",
                input_schema={"type": "object", "properties": {"order_id": {"type": "string", "default": "A042"}}},
                read_only=True,
                idempotent=True,
            ),
            lambda args: _exec_single(f"sdk.get_order({_json.dumps(str(args.get('order_id') or 'A042'))})", f"mcp-order-{time.time_ns()}"),
        )
        server.register_tool(
            MCPToolSpec(
                name="move_to_target",
                description="Move fixture end-effector to Cartesian target [x, y, z] in meters.",
                input_schema={
                    "type": "object",
                    "required": ["target_world"],
                    "properties": {
                        "target_world": {"type": "array", "items": {"type": "number"}, "default": [0.35, 0.0, 1.15]},
                        "command_id": {"type": "string", "default": "mcp-move-1"},
                    },
                },
                read_only=False,
                idempotent=True,
            ),
            lambda args: _exec_single(
                f"sdk.move_to_target({_json.dumps(list(args.get('target_world') or [0.35, 0.0, 1.15]))}, command_id={_json.dumps(str(args.get('command_id') or 'mcp-move-1'))})",
                str(args.get("command_id") or f"mcp-move-{time.time_ns()}"),
            ),
        )
        server.register_tool(
            MCPToolSpec(
                name="place_cup_under_machine",
                description="Place fixture target cup under the pouring spout.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "cup_id": {"type": "string", "default": "obj-cup-a"},
                        "command_id": {"type": "string", "default": "mcp-place-1"},
                    },
                },
                read_only=False,
                idempotent=True,
            ),
            lambda args: _exec_single(
                f"sdk.place_cup_under_machine({_json.dumps(str(args.get('cup_id') or 'obj-cup-a'))}, command_id={_json.dumps(str(args.get('command_id') or 'mcp-place-1'))})",
                str(args.get("command_id") or f"mcp-place-{time.time_ns()}"),
            ),
        )
        server.register_tool(
            MCPToolSpec(
                name="recenter_cup_under_spout",
                description="Recenter fixture cup under spout after slip.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "cup_id": {"type": "string", "default": "obj-cup-a"},
                        "command_id": {"type": "string", "default": "mcp-recenter-1"},
                    },
                },
                read_only=False,
                idempotent=True,
            ),
            lambda args: _exec_single(
                f"sdk.recenter_cup_under_spout({_json.dumps(str(args.get('cup_id') or 'obj-cup-a'))}, command_id={_json.dumps(str(args.get('command_id') or 'mcp-recenter-1'))})",
                str(args.get("command_id") or f"mcp-recenter-{time.time_ns()}"),
            ),
        )
        server.register_tool(
            MCPToolSpec(
                name="start_coffee_machine",
                description="NON-IDEMPOTENT: Trigger fixture brew actuation (requires SQLite Journal + reconciliation on unknown receipt).",
                input_schema={
                    "type": "object",
                    "properties": {"command_id": {"type": "string", "default": "mcp-brew-1"}},
                },
                read_only=False,
                idempotent=False,
                destructive=True,
                requires_reconciliation=True,
            ),
            lambda args: _exec_single(
                f"sdk.start_coffee_machine(command_id={_json.dumps(str(args.get('command_id') or 'mcp-brew-1'))})",
                str(args.get("command_id") or f"mcp-brew-{time.time_ns()}"),
            ),
        )
        server.register_tool(
            MCPToolSpec(
                name="query_command_status",
                description="Query host ledger for a prior non-idempotent command_id.",
                input_schema={"type": "object", "required": ["command_id"], "properties": {"command_id": {"type": "string"}}},
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.reconcile_command(str(args.get("command_id") or "")).to_dict(),
        )
        server.register_tool(
            MCPToolSpec(
                name="request_operator_confirmation",
                description="Pause and request operator target confirmation when candidate objects are ambiguous.",
                input_schema={
                    "type": "object",
                    "required": ["reason", "candidates"],
                    "properties": {
                        "reason": {"type": "string", "default": "ambiguous_objects"},
                        "candidates": {"type": "array", "items": {"type": "string"}},
                    },
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: {
                "receipt": "paused_for_operator",
                "reason": str(args.get("reason") or "ambiguous_objects"),
                "candidates": list(args.get("candidates") or []),
            },
        )
        server.register_resource(
            MCPResourceSpec(
                uri="trax://scene/state",
                name="Live Fixture Scene Snapshot",
                description="Current fixture-owned scene observation JSON.",
                mime_type="application/json",
            ),
            lambda: ("application/json", _json.dumps(self.observe_scene().raw_snapshot or self.observe_scene().to_dict(), indent=2)),
        )
        server.register_resource(
            MCPResourceSpec(
                uri="trax://capabilities/contract",
                name="Host Capability Contract",
                description="Authoritative capability discovery receipt and SHA-256 contract digest.",
                mime_type="application/json",
            ),
            lambda: ("application/json", _json.dumps(self.discover_capabilities(allow_busy=True).to_dict(), indent=2)),
        )


class HttpHostDriver:
    """Generic config-driven HTTP host driver (zero dependency on any specific host package)."""

    driver_name = "http"

    def __init__(self, config: SceneConfig, *, adapter: EdgeHostAdapter | None = None) -> None:
        self.config = config
        self.evidence_source = config.budget.deployment_scope
        self.adapter = adapter or EdgeHostAdapter(config)
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def discover_capabilities(self, *, allow_busy: bool = False) -> CapabilityCheckResult:
        return self.adapter.discover_capabilities(allow_busy=allow_busy)

    def check_missing_capabilities(self, required_methods: Sequence[str]) -> dict[str, Any]:
        cap = self.adapter.discover_capabilities(allow_busy=True)
        if cap.status == "disconnected" or cap.discovered is None:
            return {"status": "disconnected", "missing_methods": list(required_methods), "detail": cap.detail}
        allowed = set(cap.discovered.allowed_methods)
        missing = [m for m in required_methods if m not in allowed]
        return {
            "status": "missing_capabilities" if missing else "ready",
            "missing_methods": missing,
            "detail": f"Host lacks required SDK methods: {', '.join(missing)}" if missing else "All capabilities present",
        }

    def observe_scene(self) -> SceneObservationResult:
        return self.adapter.observe_scene()

    def get_live_runtime(self) -> dict[str, Any]:
        url = self.config.host.normalized_base_url + self.config.host.cap_state_path
        try:
            state = self.adapter.transport.get_json(url, self.config.host.timeout_s)
        except Exception:  # noqa: BLE001
            return {"status": "disconnected", "command_id": None, "steps": []}
        rt = state.get("runtime") or {}
        return {
            "status": str(rt.get("status") or "idle"),
            "command_id": rt.get("commandId"),
            "steps": list(rt.get("steps") or []),
            "updated_at_ms": rt.get("updatedAtMs"),
        }

    def list_cameras(self) -> tuple[str, ...]:
        obs = self.adapter.observe_scene()
        cams = (obs.raw_snapshot or {}).get("cameras_available") or []
        if cams:
            return tuple(str(c) for c in cams)
        url = self.config.host.normalized_base_url + self.config.host.cap_state_path
        try:
            state = self.adapter.transport.get_json(url, self.config.host.timeout_s)
            return tuple(str(c) for c in (state.get("cameras") or ()))
        except Exception:  # noqa: BLE001
            return ()

    def capture_rgbd_bundle(self) -> dict[str, Any]:
        url = f"{self.config.host.normalized_base_url}/sensors/rgbd"
        return self.adapter.transport.get_json(url, max(self.config.host.timeout_s, 12.0))

    def get_robot_kinematics(self) -> dict[str, Any]:
        url = f"{self.config.host.normalized_base_url}/robot/kinematics"
        return self.adapter.transport.get_json(url, self.config.host.timeout_s)

    def resolve_robot_asset(self, rel_path: str) -> tuple[bytes, str, str] | None:
        cleaned = (rel_path or "").strip().lstrip("/")
        if not cleaned or ".." in cleaned.split("/"):
            return None
        url = f"{self.config.host.normalized_base_url}/assets/robot/{cleaned}"
        try:
            with self._opener.open(url, timeout=self.config.host.timeout_s) as resp:
                return resp.read(), resp.headers.get("Content-Type", "application/octet-stream"), resp.headers.get("ETag", "")
        except (urllib.error.URLError, TimeoutError):
            return None

    def reconstruct_scene_evidencescene(self) -> dict[str, Any]:
        url = f"{self.config.host.normalized_base_url}/scene/reconstruction"
        return self.adapter.transport.get_json(url, max(self.config.host.timeout_s, 12.0))

    def get_spatial_snapshot_dict(self) -> dict[str, Any]:
        url = f"{self.config.host.normalized_base_url}/scene/snapshot"
        return self.adapter.transport.get_json(url, max(self.config.host.timeout_s, 12.0))

    def close(self) -> None:
        return None

    def fetch_camera_image(self, camera_name: str) -> tuple[bytes, str] | None:
        safe = "".join(ch for ch in camera_name if ch.isalnum() or ch in ("_", "-"))
        if not safe:
            return None
        rel = self.config.host.camera_path_template.format(camera=safe)
        url = f"{self.config.host.normalized_base_url}{rel}"
        req = urllib.request.Request(url, method="GET")
        try:
            with self._opener.open(req, timeout=self.config.host.timeout_s) as resp:
                return resp.read(), resp.headers.get("Content-Type", "image/jpeg")
        except (urllib.error.URLError, TimeoutError):
            return None

    def sim_view_available(self) -> bool:
        obs = self.adapter.observe_scene()
        return bool((obs.raw_snapshot or {}).get("sim_view_available"))

    def sim_scene_available(self) -> bool:
        obs = self.adapter.observe_scene()
        return bool((obs.raw_snapshot or {}).get("sim_scene_available"))

    def render_sim_view(self, azimuth: float, elevation: float, distance: float) -> bytes:
        query = urlencode({"azimuth": f"{azimuth:.2f}", "elevation": f"{elevation:.2f}", "distance": f"{distance:.3f}"})
        url = f"{self.config.host.normalized_base_url}/sim-view?{query}"
        req = urllib.request.Request(url, method="GET")
        try:
            with self._opener.open(req, timeout=self.config.host.timeout_s) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"Simulator observer view unavailable: {exc}") from exc

    def get_sim_scene_manifest(self) -> dict[str, Any]:
        url = f"{self.config.host.normalized_base_url}/sim-scene/manifest"
        try:
            return self.adapter.transport.get_json(url, self.config.host.timeout_s)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Simulator 3D scene manifest unavailable: {exc}") from exc

    def get_sim_scene_poses(self) -> dict[str, Any]:
        url = f"{self.config.host.normalized_base_url}/sim-scene/poses"
        try:
            return self.adapter.transport.get_json(url, self.config.host.timeout_s)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Simulator 3D scene poses unavailable: {exc}") from exc

    def _fetch_sim_scene_asset(self, kind: str, asset_id: int) -> tuple[bytes, str, str] | None:
        url = f"{self.config.host.normalized_base_url}/sim-scene/{kind}/{int(asset_id)}"
        req = urllib.request.Request(url, method="GET")
        try:
            with self._opener.open(req, timeout=self.config.host.timeout_s) as resp:
                data = resp.read()
                ctype = resp.headers.get("Content-Type", "application/octet-stream")
                etag = resp.headers.get("ETag", "")
                return data, ctype, etag
        except (urllib.error.URLError, TimeoutError):
            return None

    def get_sim_scene_mesh(self, mesh_id: int) -> tuple[bytes, str, str] | None:
        return self._fetch_sim_scene_asset("mesh", mesh_id)

    def get_sim_scene_texture(self, tex_id: int) -> tuple[bytes, str, str] | None:
        return self._fetch_sim_scene_asset("tex", tex_id)

    def confirm_object(self, object_id: str) -> dict[str, Any]:
        url = f"{self.config.host.normalized_base_url}{self.config.host.confirm_path}"
        return self.adapter.transport.post_json(url, {"cupId": object_id}, self.config.host.timeout_s)

    def reset_scenario(self, scenario: Mapping[str, Any]) -> dict[str, Any]:
        if not self.config.budget.allow_sim_reset:
            raise PermissionError("budget.allow_sim_reset is False")
        eval_base = self.config.host.normalized_evaluator_base
        if not eval_base:
            raise ValueError("host evaluator/sim base URL is required for scenario reset")
        cap_reset = self.adapter.transport.post_json(
            self.config.host.normalized_base_url + self.config.host.cap_reset_path,
            {},
            self.config.host.timeout_s,
        )
        setup_body: dict[str, Any] = {"preset": str(scenario.get("preset", "default"))}
        if scenario.get("cup_a_xy") is not None:
            setup_body["cupAXy"] = list(scenario["cup_a_xy"])
        if scenario.get("cup_b_xy") is not None:
            setup_body["cupBXy"] = list(scenario["cup_b_xy"])
        sim_setup = self.adapter.transport.post_json(
            eval_base + self.config.host.testbed_setup_path,
            setup_body,
            self.config.host.timeout_s,
        )
        initial = self.adapter.observe_scene()
        init_seq = int((initial.raw_snapshot or {}).get("step_seq") or 0)
        deadline = time.monotonic() + 15.0
        while True:
            obs = self.adapter.observe_scene()
            seq = int((obs.raw_snapshot or {}).get("step_seq") or 0)
            if seq >= init_seq + 3 and obs.status not in {"stale_evidence", "disconnected"}:
                break
            if time.monotonic() > deadline:
                break
            time.sleep(0.25)
        cap_ok = bool(cap_reset.get("ok") is True or cap_reset.get("status") == "reset")
        sim_ok = bool(sim_setup.get("ok") is True or sim_setup.get("status") == "reset")
        return {"ok": cap_ok and sim_ok, "cap_reset": cap_reset, "sim_setup": sim_setup}

    def run_policy_scenario(
        self,
        policy_source: str,
        *,
        command_id: str,
        scenario: Mapping[str, Any],
        journal: Journal | None = None,
    ) -> dict[str, Any]:
        slip = scenario.get("fault_inject_slip_xy_m")
        sim_timeout = bool(scenario.get("simulate_timeout", False))
        exec_res = self.adapter.execute_policy(
            policy_source,
            command_id=command_id,
            order_id=str(scenario.get("order_id", "A042")),
            target_slot=str(scenario.get("target_slot", "$SLOT_PICKUP_1")),
            simulate_timeout=sim_timeout,
            inject_place_slip_xy_m=list(slip) if slip is not None else None,
            journal=journal,
        )
        oracle: dict[str, Any] = {}
        err_mm: float | None = None
        cup_filled = False
        target_slot = str(scenario.get("target_slot", "$SLOT_PICKUP_1"))
        goal_xy = (0.38, 0.17) if target_slot == "$SLOT_PICKUP_2" else (0.38, -0.17)
        if self.config.host.normalized_evaluator_base:
            oracle = self.adapter.transport.get_json(
                self.config.host.normalized_evaluator_base + self.config.host.testbed_oracle_path,
                self.config.host.timeout_s,
            )
            cup_pos = oracle.get("cup") or [0.0, 0.0, 0.0]
            err_mm = round(math.hypot(float(cup_pos[0]) - goal_xy[0], float(cup_pos[1]) - goal_xy[1]) * 1000.0, 3)
            cup_filled = bool((oracle.get("coffee_machine") or {}).get("cup_filled"))

        brew_count = int(exec_res.non_idempotent_counts.get("start_coffee_machine", 0))
        expect_status = str(scenario.get("expect_status", "completed"))
        max_err = float(scenario.get("max_delivery_error_mm", self.config.acceptance.max_delivery_error_mm))
        fault = bool(sim_timeout or slip is not None)

        if expect_status == "completed":
            passed = (
                exec_res.status == "completed"
                and cup_filled
                and (err_mm is None or err_mm <= max_err)
                and not exec_res.duplicate_non_idempotent
            )
            if slip is not None:
                passed = passed and ("recenter_cup_under_spout" in exec_res.methods)
            if sim_timeout:
                passed = (
                    passed
                    and brew_count == 1
                    and exec_res.unknown_events_observed >= 1
                    and exec_res.queried_after_unknown
                )
        else:
            host_st = str(exec_res.host_runtime_status or "")
            acceptable = {expect_status}
            if expect_status == "paused_for_operator":
                acceptable.add("rejected_observation_not_ready")
            passed = (host_st in acceptable) and brew_count == 0

        return {
            "command_id": command_id,
            "evidence_source": self.evidence_source,
            "host_runtime_status": exec_res.host_runtime_status,
            "status": exec_res.status,
            "wall_s": round(exec_res.wall_s, 3),
            "methods": list(exec_res.methods),
            "step_records": list((exec_res.raw_runtime or {}).get("steps") or []),
            "non_idempotent_counts": dict(exec_res.non_idempotent_counts),
            "duplicate_non_idempotent": exec_res.duplicate_non_idempotent,
            "unknown_events_observed": exec_res.unknown_events_observed,
            "queried_after_unknown": exec_res.queried_after_unknown,
            "human_interventions": exec_res.human_interventions,
            "sandbox_mode": exec_res.sandbox_mode,
            "oracle_post_run": {
                "cup_filled": cup_filled,
                "delivery_error_mm": err_mm,
            },
            "fault_injection": fault,
            "expect_status": expect_status,
            "task_passed": passed,
            "detail": exec_res.detail,
        }

    def reconcile_command(self, command_id: str, *, journal: Journal | None = None) -> ReconciliationResult:
        return self.adapter.reconcile_command(command_id, journal=journal)

    def get_control_authority(self) -> dict[str, Any]:
        url = f"{self.config.host.normalized_base_url}/takeover/status"
        try:
            return self.adapter.transport.get_json(url, self.config.host.timeout_s)
        except Exception as exc:  # noqa: BLE001
            return {"control_owner": "unknown", "stopped": False, "detail": str(exc)}

    def request_takeover(self, *, takeover_id: str, reason: str = "") -> dict[str, Any]:
        url = f"{self.config.host.normalized_base_url}/takeover/request"
        try:
            return self.adapter.transport.post_json(
                url,
                {"takeover_id": takeover_id, "reason": reason},
                self.config.host.timeout_s,
            )
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "status": "host_takeover_unreachable", "stopped": False, "detail": str(exc)}

    def operator_pick_object(
        self,
        *,
        takeover_id: str,
        object_id: str,
        expected_step_seq: int | None = None,
        expected_world_m: Sequence[float] | None = None,
        max_drift_m: float = 0.025,
        command_id: str = "",
    ) -> dict[str, Any]:
        url = f"{self.config.host.normalized_base_url}/takeover/pick"
        return self.adapter.transport.post_json(
            url,
            {
                "takeover_id": takeover_id,
                "object_id": object_id,
                "expected_step_seq": expected_step_seq,
                "expected_world_m": list(expected_world_m) if expected_world_m is not None else None,
                "max_drift_m": float(max_drift_m),
                "command_id": command_id,
            },
            max(self.config.host.timeout_s, 15.0),
        )

    def operator_place_object(
        self,
        *,
        takeover_id: str,
        zone_id: str,
        expected_step_seq: int | None = None,
        expected_zone_world_m: Sequence[float] | None = None,
        max_drift_m: float = 0.025,
        command_id: str = "",
    ) -> dict[str, Any]:
        url = f"{self.config.host.normalized_base_url}/takeover/place"
        return self.adapter.transport.post_json(
            url,
            {
                "takeover_id": takeover_id,
                "zone_id": zone_id,
                "expected_step_seq": expected_step_seq,
                "expected_zone_world_m": list(expected_zone_world_m) if expected_zone_world_m is not None else None,
                "max_drift_m": float(max_drift_m),
                "command_id": command_id,
            },
            max(self.config.host.timeout_s, 15.0),
        )

    def operator_manual_action(
        self,
        *,
        takeover_id: str,
        action: str,
        params: Mapping[str, Any] | None = None,
        command_id: str = "",
    ) -> dict[str, Any]:
        url = f"{self.config.host.normalized_base_url}/takeover/manual"
        return self.adapter.transport.post_json(
            url,
            {"takeover_id": takeover_id, "action": action, "params": dict(params or {}), "command_id": command_id},
            max(self.config.host.timeout_s, 15.0),
        )

    def return_control(
        self,
        *,
        takeover_id: str,
        reconcile_command_ids: Sequence[str] = (),
    ) -> dict[str, Any]:
        url = f"{self.config.host.normalized_base_url}/takeover/return"
        return self.adapter.transport.post_json(
            url,
            {"takeover_id": takeover_id, "reconcile_command_ids": list(reconcile_command_ids)},
            self.config.host.timeout_s,
        )

    def get_environment_interference_state(self) -> dict[str, Any]:
        url = f"{self.config.host.normalized_base_url}/takeover/interference"
        try:
            return self.adapter.transport.get_json(url, self.config.host.timeout_s)
        except Exception as exc:  # noqa: BLE001
            return {"events": [], "detail": str(exc)}

    def get_operator_actions(self) -> list[dict[str, Any]]:
        url = f"{self.config.host.normalized_base_url}/takeover/actions"
        try:
            res = self.adapter.transport.get_json(url, self.config.host.timeout_s)
            return list(res.get("actions") or []) if isinstance(res, Mapping) else []
        except Exception:  # noqa: BLE001
            return []

    def apply_physical_interference(self, *, kind: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.config.host.normalized_base_url}/takeover/interference"
        return self.adapter.transport.post_json(
            url,
            {"kind": kind, "params": dict(params or {})},
            self.config.host.timeout_s,
        )


# Compatibility alias
HttpEdgeHostDriver = HttpHostDriver

DriverFactory = Callable[[SceneConfig], SceneHostDriver]

def _create_recorded_driver(config: SceneConfig) -> SceneHostDriver:
    from .recorded_driver import RecordedDataHostDriver
    return RecordedDataHostDriver(config)


def _create_mujoco_cafe_driver(config: SceneConfig) -> SceneHostDriver:
    from .mujoco_cafe_driver import MuJoCoCafeHostDriver
    return MuJoCoCafeHostDriver(config)


def _create_mujoco_so101_driver(config: SceneConfig) -> SceneHostDriver:
    from .mujoco_so101_driver import MuJoCoSO101HostDriver
    return MuJoCoSO101HostDriver(config)


def _create_mujoco_robosuite_driver(config: SceneConfig) -> SceneHostDriver:
    from .mujoco_robosuite_driver import MuJoCoRobosuiteHostDriver

    return MuJoCoRobosuiteHostDriver(config)


def _create_mujoco_towel_driver(config: SceneConfig) -> SceneHostDriver:
    from .mujoco_towel_driver import MuJoCoTowelHostDriver

    return MuJoCoTowelHostDriver(config)


def _create_remote_mcp_driver(config: SceneConfig) -> SceneHostDriver:
    from .remote_mcp_driver import RemoteMCPHostDriver

    return RemoteMCPHostDriver(config)


def _create_zenoh_mcp_driver(config: SceneConfig) -> SceneHostDriver:
    from .zenoh_mcp_driver import ZenohMCPHostDriver

    return ZenohMCPHostDriver(config)


_DRIVER_REGISTRY: dict[str, DriverFactory] = {
    "fixture": FixtureHostDriver,
    "http": HttpHostDriver,
    "http_edge": HttpHostDriver,
    "remote_mcp": _create_remote_mcp_driver,
    "zenoh_mcp": _create_zenoh_mcp_driver,
    "recorded": _create_recorded_driver,
    "mujoco_cafe": _create_mujoco_cafe_driver,
    "mujoco_so101": _create_mujoco_so101_driver,
    "mujoco_robosuite": _create_mujoco_robosuite_driver,
    "mujoco_towel": _create_mujoco_towel_driver,
}


def register_host_driver(name: str, factory: DriverFactory) -> None:
    """Register an external SceneHostDriver plugin via `trax.plugin`."""
    from .plugin import register_backend_plugin

    register_backend_plugin(name, factory)
    _DRIVER_REGISTRY[name.strip()] = factory


def _discover_entrypoint_drivers() -> dict[str, DriverFactory]:
    from .plugin import discover_entrypoint_backends

    return discover_entrypoint_backends()


def list_host_drivers() -> tuple[str, ...]:
    """List built-in, runtime-registered, and entry-point (`trax.backends`) host drivers."""
    from .plugin import list_backend_plugins

    names = set(_DRIVER_REGISTRY.keys()) | set(list_backend_plugins())
    return tuple(sorted(names))


def create_host_driver(driver_type: str, config: SceneConfig) -> SceneHostDriver:
    """Instantiate a SceneHostDriver by `trax.backends` plugin entry point or registered name."""
    from .plugin import resolve_backend_factory

    factory = resolve_backend_factory(driver_type)
    if factory is not None:
        return factory(config)
    if driver_type in _DRIVER_REGISTRY:
        return _DRIVER_REGISTRY[driver_type](config)
    raise ValueError(
        f"Unknown SIRA host driver: {driver_type!r}. "
        f"Available drivers: {', '.join(list_host_drivers())}"
    )
