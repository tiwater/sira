"""Plane 2 Operations controller: Online Multi-Turn Episodes, Offline Evolution, and HITL."""
from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any, Mapping
from uuid import uuid4

from sira.agent_engine import SiraAgentEngine
from sira.episode_state import EpisodeBlackboard
from sira.online_controller import OnlineEpisodeConfig, TurnObservation
from sira.operations import reconcile_shift_order, run_continuous_shift
from sira.regression import RegressionSuite
from sira.release import ReleaseRegistry

from ..journal_reader import read_optional_json, read_sqlite_journal_file
from .spatial_api import read_mcp_json_resource


class OnlineEpisodeManager:
    """Manages governed live `OnlineEpisodeController` runs and persisted episode bundles for SIRA UI."""

    def __init__(self, app: Any) -> None:
        self.app = app
        self._lock = threading.RLock()
        self._running = False
        self._abort_requested = False
        self._active_episode_id: str | None = None
        self._instruction = ""
        self._model_profile = ""
        self._turn_idx = 0
        self._max_turns = 16
        self._status = "idle"
        self._error: str | None = None
        self._started_at: float | None = None
        self._blackboard = EpisodeBlackboard()
        self._turns: list[dict[str, Any]] = []
        self._latest_spatial: dict[str, Any] = {}
        self._last_summary: dict[str, Any] | None = None

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._running

    def latest_spatial_overlay(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._latest_spatial)

    def abort(self, reason: str = "Operator requested stop") -> dict[str, Any]:
        with self._lock:
            if not self._running:
                return {"ok": False, "status": "idle", "detail": "No online episode is running."}
            self._abort_requested = True
            self._status = "aborting"
            self._error = reason
        self.app.notify_stream()
        return {"ok": True, "status": "abort_requested", "detail": reason}

    def list_episodes(self, limit: int = 20) -> list[dict[str, Any]]:
        ep_root = self.app.workspace_dir / "episodes"
        if not ep_root.is_dir():
            return []
        dirs = sorted(
            (p for p in ep_root.iterdir() if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )[:limit]
        out: list[dict[str, Any]] = []
        for d in dirs:
            summary = read_optional_json(d / "episode_summary.json") or {}
            bb = read_optional_json(d / "blackboard.json") or {}
            out.append(
                {
                    "episode_id": d.name,
                    "instruction": summary.get("instruction") or "",
                    "status": summary.get("status") or ("completed" if summary.get("done") else "recorded"),
                    "done": bool(summary.get("done")),
                    "turns_executed": summary.get("turns_executed") or bb.get("current_turn") or 0,
                    "max_turns": summary.get("max_turns") or 16,
                    "evidence_source": summary.get("evidence_source") or self.app.driver.evidence_source,
                    "recorded_utc": summary.get("recorded_utc"),
                }
            )
        return out

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            elapsed = round(time.monotonic() - self._started_at, 2) if (self._running and self._started_at) else 0.0
            bb_dict = self._blackboard.to_dict()
            readiness = self._blackboard.assess_completion_readiness()
            ep_id = self._active_episode_id
            turns_copy = list(self._turns)
            status = self._status
            running = self._running
            instruction = self._instruction
            max_turns = self._max_turns
            turn_idx = self._turn_idx
            err = self._error
            model_profile = self._model_profile
            last_summary = dict(self._last_summary) if self._last_summary else None

        journal_rows: list[dict[str, Any]] = []
        if ep_id:
            j_path = self.app.workspace_dir / "episodes" / ep_id / "intents.sqlite3"
            journal_rows = read_sqlite_journal_file(j_path, f"episodes/{ep_id}/intents.sqlite3", limit=40)

        return {
            "running": running,
            "status": status,
            "episode_id": ep_id,
            "instruction": instruction,
            "model_profile": model_profile,
            "turn_idx": turn_idx,
            "max_turns": max_turns,
            "elapsed_s": elapsed,
            "error": err,
            "evidence_source": self.app.driver.evidence_source,
            "blackboard": bb_dict,
            "completion_readiness": readiness,
            "turns": turns_copy,
            "journal_entries": journal_rows,
            "last_summary": last_summary,
            "recent_episodes": self.list_episodes(limit=12),
        }

    def start_async(self, body: Mapping[str, Any]) -> dict[str, Any]:
        instruction = str(body.get("instruction") or body.get("task_instruction") or "").strip()
        if not instruction:
            raise ValueError("An episode instruction is required.")
        max_turns = max(1, min(64, int(body.get("max_turns", 12))))
        provider, model, effort, profile_id = self._resolve_model(body)

        with self._lock:
            if self._running or self.app.agent.busy:
                return {"ok": False, "status": "busy", "detail": "An operation is already active on this workcell."}
            ep_id = f"ep_{time.strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:6]}"
            self._running = True
            self._abort_requested = False
            self._active_episode_id = ep_id
            self._instruction = instruction
            self._model_profile = profile_id
            self._turn_idx = 0
            self._max_turns = max_turns
            self._status = "running"
            self._error = None
            self._started_at = time.monotonic()
            self._blackboard = EpisodeBlackboard()
            self._turns = []
            self._latest_spatial = {}

        ep_dir = self.app.workspace_dir / "episodes" / ep_id
        ep_dir.mkdir(parents=True, exist_ok=True)
        cfg = OnlineEpisodeConfig(
            provider=provider,
            model=model,
            reasoning_effort=effort,
            max_turns=max_turns,
            persistent_session=bool(body.get("persistent_session", True)),
            enforce_subgoal_done_gate=bool(body.get("enforce_subgoal_done_gate", True)),
            version_tag="sira-ui-v2",
        )
        t = threading.Thread(
            target=self._run_worker,
            args=(ep_id, ep_dir, instruction, cfg),
            daemon=True,
        )
        t.start()
        self.app.notify_stream()
        return {"ok": True, "status": "started", "episode_id": ep_id, "max_turns": max_turns}

    def _resolve_model(self, body: Mapping[str, Any]) -> tuple[str, str | None, str | None, str]:
        req_profile = str(body.get("model_profile") or "").strip()
        settings = self.app.agent.model_settings(refresh=False)
        target_id = req_profile or str(settings.get("preferred") or "")
        for prov in settings.get("providers") or []:
            if not isinstance(prov, Mapping):
                continue
            p_name = str(prov.get("provider") or "codex_cli")
            for m in prov.get("models") or []:
                if not isinstance(m, Mapping):
                    continue
                m_key = str(m.get("key") or "")
                for prof in m.get("profiles") or []:
                    if isinstance(prof, Mapping) and str(prof.get("id") or "") == target_id:
                        return p_name, m_key or None, str(prof.get("reasoning_effort") or "medium"), target_id
        return (
            str(body.get("provider") or "codex_cli"),
            str(body.get("model") or "").strip() or None,
            str(body.get("reasoning_effort") or "medium"),
            target_id or "default",
        )

    def _run_worker(
        self,
        ep_id: str,
        ep_dir: Path,
        instruction: str,
        cfg: OnlineEpisodeConfig,
    ) -> None:
        try:
            client, _ = self.app._resolve_active_mcp_client()
            bb = self._blackboard

            def _observe_turn(turn_idx: int, board: EpisodeBlackboard, turn_dir: Path) -> TurnObservation:
                with self._lock:
                    self._turn_idx = int(turn_idx)
                    abort_now = self._abort_requested
                if abort_now:
                    return TurnObservation(stop_episode=True, stop_reason="Operator aborted online episode")

                telem = read_mcp_json_resource(self.app, "/scene/state") or {}
                robot_st = telem.get("robot") if isinstance(telem.get("robot"), Mapping) else {}
                scene_st = telem.get("scene") if isinstance(telem.get("scene"), Mapping) else telem
                snap = self.app.fetch_scene_snapshot()
                cursor = snap.get("cursor") if isinstance(snap, Mapping) and isinstance(snap.get("cursor"), Mapping) else None
                if cursor:
                    board.update_scene_cursor(cursor)

                imgs: list[Path] = []
                caps: list[str] = []
                for cam_name in list(self.app.driver.list_cameras())[:4]:
                    cam_data = self.app.fetch_camera_cached(cam_name, ttl_s=0.02)
                    if cam_data is not None:
                        ext = ".png" if "png" in cam_data[1] else (".svg" if "svg" in cam_data[1] else ".jpg")
                        img_p = turn_dir / f"{cam_name}{ext}"
                        img_p.write_bytes(cam_data[0])
                        if ext in (".png", ".jpg"):
                            imgs.append(img_p)
                            caps.append(f"Camera `{cam_name}` ({self.app.driver.evidence_source})")

                with self._lock:
                    if isinstance(snap, Mapping):
                        self._latest_spatial = {
                            "cursor": cursor,
                            "entities_3d": snap.get("entity_states_3d") or {},
                            "relation_edges": snap.get("volumetric_relations") or [],
                            "tracks_4d": snap.get("tracks_4d") or {},
                        }
                self.app.notify_stream()
                return TurnObservation(
                    robot_state=dict(robot_st or {}),
                    images_full=tuple(imgs),
                    captions_full=tuple(caps),
                    images_delta=tuple(imgs),
                    captions_delta=tuple(caps),
                    scene_cursor=cursor,
                    evidencescene_snapshot=snap if isinstance(snap, Mapping) else (scene_st if isinstance(scene_st, Mapping) else None),
                    extra_context={"evidence_source": self.app.driver.evidence_source},
                )

            def _on_after_turn(
                turn_idx: int,
                exec_result: Any,
                exec_error: str | None,
                trace: list[dict[str, Any]],
                proxy: Any,
                board: EpisodeBlackboard,
            ) -> Mapping[str, Any] | None:
                turn_dir = ep_dir / "turns" / f"turn_{int(turn_idx):03d}"
                draft_code = ""
                for cand_file in ("policy.py", "draft.py", "response.txt"):
                    p = turn_dir / cand_file
                    if p.is_file():
                        draft_code = p.read_text(encoding="utf-8", errors="replace")
                        break
                cam_files = [
                    p.name
                    for p in sorted(turn_dir.glob("*"))
                    if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".svg")
                ] if turn_dir.is_dir() else []
                row = {
                    "turn": int(turn_idx),
                    "code": draft_code,
                    "is_draft": True,
                    "hardware_approval": False,
                    "result": exec_result,
                    "error": exec_error,
                    "pending_unknown": bool(getattr(proxy, "pending_unknown", False)) if proxy is not None else False,
                    "perception_blocks": list(getattr(proxy, "perception_blocks", ()) or ()) if proxy is not None else [],
                    "spatial_cursors": list(getattr(proxy, "spatial_cursors", ()) or ()) if proxy is not None else [],
                    "trace": [
                        {
                            "action": str(t.get("action") or ""),
                            "status": str(t.get("status") or ""),
                            "latency_ms": t.get("latency_ms"),
                            "result_preview": str(t.get("result_preview") or "")[:260],
                        }
                        for t in trace[:24]
                    ],
                    "cameras": cam_files,
                }
                (ep_dir / "blackboard.json").write_text(
                    json.dumps(board.to_dict(), indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                with self._lock:
                    self._turns.append(row)
                self.app.notify_stream()
                return None

            summary = SiraAgentEngine.run_online_episode(
                instruction=instruction,
                out_dir=ep_dir,
                observe_turn=_observe_turn,
                client=client,
                config=cfg,
                blackboard=bb,
                on_after_turn=_on_after_turn,
            )
            enriched = {
                **(summary if isinstance(summary, Mapping) else {"result": summary}),
                "episode_id": ep_id,
                "instruction": instruction,
                "max_turns": cfg.max_turns,
                "evidence_source": self.app.driver.evidence_source,
                "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            (ep_dir / "episode_summary.json").write_text(
                json.dumps(enriched, indent=2, ensure_ascii=False, default=str),
                encoding="utf-8",
            )
            (ep_dir / "blackboard.json").write_text(
                json.dumps(bb.to_dict(), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            with self._lock:
                self._running = False
                self._last_summary = enriched
                if self._abort_requested:
                    self._status = "aborted"
                elif enriched.get("done"):
                    self._status = "completed"
                else:
                    self._status = str(enriched.get("status") or "finished")
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._running = False
                self._status = "failed"
                self._error = str(exc)
        finally:
            self.app.notify_stream()


def run_ui_shift_helper(app: Any, body: Mapping[str, Any]) -> dict[str, Any]:
    reg_suite = RegressionSuite(app.workspace_dir / "regression_suite.json")
    with app._lock:
        registry = ReleaseRegistry(app.workspace_dir / "registry")
        pol_id = str(
            body.get("policy_id") or ("active_release" if registry.active_release else "sira_reference")
        )
        if pol_id == "craft_reference" and "sira_reference" in app._policies:
            pol_id = "sira_reference"
        source = registry.get_policy_source() if pol_id == "active_release" else app._policies[pol_id].source
        return run_continuous_shift(
            app.driver,
            app.config,
            app.workspace_dir,
            policy_source=source,
            release_registry=registry,
            verify_frozen_release=bool(
                registry.active_version_id or app.driver.evidence_source == "physical_robot"
            ),
            orders=body.get("orders"),
            shift_id=body.get("shift_id"),
            regression_suite=reg_suite,
            enable_journal_proxy=bool(body.get("enable_journal_proxy", True)),
        )


def reconcile_ui_shift_helper(app: Any, command_id: str) -> dict[str, Any]:
    return reconcile_shift_order(app.driver, app.config, app.workspace_dir, command_id)
