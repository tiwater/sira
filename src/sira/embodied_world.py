"""First-Class Domain Primitive 2: `EmbodiedWorld` (Stateful 4D Spatial & Embodiment Interface).

Pure Python stdlib, strictly embodiment- and domain-agnostic (`AGENTS.md` §1.3, `docs/architecture.md` §0.1).
Unites Plane-1 `RobotDriver`, Plane-2 `EvidenceScene` spatial perception, and Plane-3 `SiraCanonicalMcpHost`
(or an external JSON-RPC 2.0 `McpClient`, e.g., `robot-ros2`) behind ONE revision-pinned, contract-digested interface.
"""
from __future__ import annotations

import base64
from dataclasses import asdict, dataclass, field
import importlib
import importlib.util
from pathlib import Path
from typing import Any, Mapping

from .canonical_mcp_host import SiraCanonicalMcpHost
from .mcp_protocol import (
    HARNESS_ONLY_TOOLS, MCP_CONTRACT_DIGEST_VERSION, McpClient, McpServer,
    canonicalize_mcp_tool_contracts, compute_mcp_tools_sha256, filter_policy_visible_tools, validate_mcp_tool_output,
)
from .robot_driver import RobotDriver
from .sandbox import extract_mcp_payload


def validate_sam3_dependencies(*, strict: bool = False) -> tuple[bool, str | None]:
    """Validate runtime availability of `torch` and `transformers.Sam3Model` without top-level ML imports (`sira-qw9`)."""
    if importlib.util.find_spec("torch") is None:
        msg = "SAM3ConceptSegmenter requires `torch` (not installed in current Python environment)"
        if strict:
            raise RuntimeError(msg)
        return False, msg
    if importlib.util.find_spec("transformers") is None:
        msg = "SAM3ConceptSegmenter requires `transformers>=5.0` (not installed)"
        if strict:
            raise RuntimeError(msg)
        return False, msg
    try:
        tf_mod = importlib.import_module("transformers")
    except Exception as exc:
        msg = f"SAM3ConceptSegmenter failed importing `transformers`: {exc}"
        if strict:
            raise RuntimeError(msg) from exc
        return False, msg
    if not (hasattr(tf_mod, "Sam3Model") and hasattr(tf_mod, "Sam3Processor")):
        msg = "SAM3ConceptSegmenter requires `transformers>=5.0` exposing `Sam3Model` and `Sam3Processor`"
        if strict:
            raise RuntimeError(msg)
        return False, msg
    return True, None


@dataclass(frozen=True)
class WorldContractDigest:
    """Immutable identity & contract digest pinning a skill to its valid physical/spatial envelope."""

    execution_authority: str
    embodiment_id: str
    frame_id: str
    mcp_tools_sha256: str
    urdf_sha256: str
    evidence_source: str
    perception_owner: str
    concept_segmenter_available: bool = False
    mcp_contract_version: int = MCP_CONTRACT_DIGEST_VERSION
    mcp_tool_contracts: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EmbodiedWorld:
    """First-class 4D spatial & embodiment interface uniting Plane 1, Plane 2, and Plane 3."""

    def __init__(
        self,
        *,
        driver: RobotDriver | None = None,
        es_bridge: Any | None = None,
        host: SiraCanonicalMcpHost | None = None,
        server: McpServer | None = None,
        mcp_client: McpClient | None = None,
        include_harness_tools: bool = False,
        mcp_timeout_s: float = 60.0,
    ) -> None:
        if host is None and driver is not None:
            host = SiraCanonicalMcpHost(
                driver,
                es_bridge=es_bridge,
                include_harness_tools=bool(include_harness_tools),
            )
        self.host: SiraCanonicalMcpHost | None = host
        self.driver: RobotDriver | None = driver if driver is not None else (host.driver if host is not None else None)
        self.es_bridge: Any | None = es_bridge if es_bridge is not None else (host.es_bridge if host is not None else None)
        if server is None and self.host is not None:
            server = self.host.build_mcp_server()
        self.server: McpServer | None = server
        if mcp_client is None:
            if self.server is None:
                raise ValueError("EmbodiedWorld requires `driver`, `host`, `server`, or `mcp_client`.")
            mcp_client = McpClient(transport="local", local_server=self.server, timeout_s=float(mcp_timeout_s))
        self.mcp_client: McpClient = mcp_client

        self._server_info: dict[str, Any] = {}
        self._all_tools: list[dict[str, Any]] = []
        self._policy_tools: list[dict[str, Any]] = []
        self._resources: list[dict[str, Any]] = []
        self._contract: WorldContractDigest | None = None
        self._last_instruction: str = ""
        self._episode_generation = 0

    @property
    def episode_generation(self) -> int:
        """Process-local reset generation; a repeated task/seed starts a distinct episode."""
        return self._episode_generation

    @property
    def last_instruction(self) -> str:
        return self._last_instruction

    def discover_contract(self, *, force: bool = False) -> WorldContractDigest:
        """Discover live MCP server capabilities, tools, resources, and compute contract digest."""
        if self._contract is not None and not force:
            return self._contract
        if self.host is not None:
            self.host.sync_embodiment_spec()
        _, init_resp, _ = self.mcp_client.rpc("initialize", {})
        init_res = init_resp.get("result") if isinstance(init_resp.get("result"), Mapping) else {}
        s_info = dict(init_res.get("serverInfo") or {})
        _, tools_resp, _ = self.mcp_client.rpc("tools/list", {})
        tools = list(((tools_resp.get("result") or {}).get("tools")) or ())
        _, res_resp, _ = self.mcp_client.rpc("resources/list", {})
        resources = list(((res_resp.get("result") or {}).get("resources")) or ())

        self._server_info = s_info
        self._all_tools = tools
        self._policy_tools = filter_policy_visible_tools(tools)
        self._resources = resources

        exec_auth = str(s_info.get("execution_authority") or s_info.get("name") or "unknown-embodiment")
        emb_id = str(s_info.get("embodiment_id") or (self.host.spec.embodiment_id if self.host is not None else "") or exec_auth)
        frame_id = str((self.host.spec.frame_id if self.host is not None else "") or getattr(self.es_bridge, "frame_id", "") or "base_link")
        tools_sha = compute_mcp_tools_sha256(tools, exclude_harness_tools=True)
        tool_contracts = canonicalize_mcp_tool_contracts(tools, exclude_harness_tools=True)
        urdf_sha = str(s_info.get("urdf_sha256") or (self.host.urdf_sha256 if self.host is not None else ""))
        ev_src = str(s_info.get("evidence_source") or "simulator")
        perc_owner = str(s_info.get("perception_owner") or ("evidencescene" if self.es_bridge is not None else "proprioception"))
        seg_avail = bool(getattr(self.es_bridge, "concept_segmenter_available", False)) if self.es_bridge is not None else False
        self._contract = WorldContractDigest(
            execution_authority=exec_auth, embodiment_id=emb_id, frame_id=frame_id,
            mcp_tools_sha256=tools_sha, urdf_sha256=urdf_sha, evidence_source=ev_src,
            perception_owner=perc_owner, concept_segmenter_available=seg_avail,
            mcp_contract_version=MCP_CONTRACT_DIGEST_VERSION, mcp_tool_contracts=tool_contracts,
        )
        return self._contract

    def server_info(self) -> dict[str, Any]:
        self.discover_contract()
        return dict(self._server_info)

    def all_tools(self) -> list[dict[str, Any]]:
        self.discover_contract()
        return list(self._all_tools)

    def policy_tools(self) -> list[dict[str, Any]]:
        self.discover_contract()
        return list(self._policy_tools)

    def policy_tool_names(self) -> list[str]:
        return [str(t["name"]) for t in self.policy_tools()]

    def resources(self) -> list[dict[str, Any]]:
        self.discover_contract()
        return list(self._resources)

    def reset_episode(
        self,
        task_id: str,
        seed: int = 0,
        *,
        require_episode_identity: bool = False,
    ) -> dict[str, Any]:
        """Reset episode cleanly across Plane 1, Plane 2, and Plane 3 and return unmodified instruction."""
        strict_req_types = type(task_id) is str and bool(task_id.strip()) and type(seed) is int
        if require_episode_identity and not strict_req_types:
            raise RuntimeError(
                f"Scored episode reset requires strictly typed (str, int) identity, got ({task_id!r}, {seed!r})"
            )
        tid = task_id.strip() if type(task_id) is str and task_id.strip() else str(task_id or "default")
        sd = seed if type(seed) is int else int(seed)
        self._episode_generation += 1  # A partial reset also invalidates the previous terminal state.
        if self.driver is not None:
            prev_spec = self.host.spec if self.host is not None else None
            instr = str(self.driver.reset(tid, seed=sd) or "").strip()
            get_ep_id = getattr(self.driver, "get_episode_identity", None)
            ep_pair = get_ep_id() if callable(get_ep_id) else None
            ack_tid = ep_pair[0] if isinstance(ep_pair, tuple) and len(ep_pair) >= 2 else None
            ack_seed = ep_pair[1] if isinstance(ep_pair, tuple) and len(ep_pair) >= 2 else None
            id_verified = (
                strict_req_types
                and type(ack_tid) is str
                and ack_tid == tid
                and type(ack_seed) is int
                and ack_seed == sd
            )
            if require_episode_identity and not id_verified:
                raise RuntimeError(
                    f"Driver reset did not positively acknowledge backend episode identity {tid}:s{sd} "
                    f"(got {ack_tid!r}:{ack_seed!r})"
                )
            if self.host is not None:
                new_spec = self.host.sync_embodiment_spec()
                self.host.reset_episode_state()
                if self.es_bridge is not None:
                    self.es_bridge.reset(reason=f"episode_reset:{tid}:s{sd}")
                self.host._refresh_sensors_and_scene(ingest_scene=True)
                if new_spec != prev_spec or self._contract is None:
                    self.discover_contract(force=True)
            elif self.es_bridge is not None:
                self.es_bridge.reset(reason=f"episode_reset:{tid}:s{sd}")
                self.discover_contract()
            self._last_instruction = instr
            return {
                "ok": True,
                "task_id": tid,
                "seed": sd,
                "instruction": instr,
                "identity_verified": id_verified,
            }

        tools = self.all_tools()
        reset_spec = next((t for t in tools if str(t.get("name")) == "reset_task"), None)
        if reset_spec is None:
            if require_episode_identity:
                raise RuntimeError("MCP server does not expose `reset_task` required for verified episode identity.")
            obs = self.read_initial_observation()
            instr = str((obs.get("get_robot_state") or {}).get("instruction") or "").strip()
            self._last_instruction = instr
            return {"ok": True, "task_id": tid, "seed": sd, "instruction": instr, "identity_verified": False}

        props = ((reset_spec.get("inputSchema") or {}).get("properties")) or {}
        args: dict[str, Any] = {}
        if "task_id" in props:
            args["task_id"] = tid
        if "seed" in props:
            args["seed"] = sd
        if require_episode_identity and ("task_id" not in args or "seed" not in args):
            raise RuntimeError(f"`reset_task` schema lacks `task_id`/`seed` required for multi-seed identity ({list(props)})")
        _, resp, _ = self.mcp_client.rpc("tools/call", {"name": "reset_task", "arguments": args})
        if "error" in resp:
            raise RuntimeError(f"`reset_task` RPC error: {resp['error']}")
        payload = extract_mcp_payload(resp)
        if not isinstance(payload, Mapping) or payload.get("ok") is False:
            raise RuntimeError(f"`reset_task` rejected reset for {tid}:s{sd}: {payload}")
        rep_tid = payload.get("task_id")
        rep_seed = payload.get("seed")
        rep_iv = payload.get("identity_verified")
        id_verified = (
            strict_req_types
            and rep_iv is not False
            and type(rep_tid) is str
            and rep_tid == tid
            and type(rep_seed) is int
            and rep_seed == sd
        )
        if require_episode_identity and not id_verified:
            raise RuntimeError(
                f"`reset_task` did not positively acknowledge backend episode identity {tid}:s{sd} "
                f"(got {rep_tid!r}:{rep_seed!r}, identity_verified={rep_iv!r})"
            )
        instr = str(payload.get("instruction") or "").strip()
        if not instr:
            obs = self.read_initial_observation()
            instr = str((obs.get("get_robot_state") or {}).get("instruction") or "").strip()
        self._last_instruction = instr
        return {"ok": True, "task_id": tid, "seed": sd, "instruction": instr, "identity_verified": id_verified}

    def read_initial_observation(self) -> dict[str, Any]:
        """Read initial legal sensor & 3D spatial state strictly from read-only zero-req initial-observation tools (`sira-8h5`)."""
        obs: dict[str, Any] = {}
        errors: dict[str, str] = {}
        seen: set[str] = set()
        for t in self.policy_tools():
            name = str(t.get("name") or "").strip()
            if not name or name in seen:
                continue
            ann = t.get("annotations") if isinstance(t.get("annotations"), Mapping) else {}
            in_sch = t.get("inputSchema") if isinstance(t.get("inputSchema"), Mapping) else {}
            req = in_sch.get("required") or ()
            is_init = bool(ann.get("initialObservationHint") or ann.get("traxInitialObservation"))
            if not (is_init and ann.get("readOnlyHint") is True and not req):
                continue
            seen.add(name)
            try:
                _, resp, _ = self.mcp_client.rpc("tools/call", {"name": name, "arguments": {}})
            except Exception as exc:
                errors[name] = f"{type(exc).__name__}: {exc}"
                continue
            if "error" in resp:
                err_obj = resp.get("error")
                errors[name] = str(err_obj.get("message") if isinstance(err_obj, Mapping) else err_obj)
                continue
            payload = extract_mcp_payload(resp)
            out_err = validate_mcp_tool_output(name, t.get("outputSchema") if isinstance(t.get("outputSchema"), Mapping) else None, payload)
            if out_err is not None:
                errors[name] = out_err
                continue
            if name == "get_robot_state" and isinstance(payload, Mapping) and payload.get("instruction"):
                self._last_instruction = str(payload["instruction"]).strip()
            if name == "es_get_scene_summary" and isinstance(payload, Mapping):
                ent_map = payload.get("entity_states_3d") if isinstance(payload.get("entity_states_3d"), Mapping) else {}
                obs[name] = {
                    "status": payload.get("status"), "frame_id": payload.get("frame_id"), "cursor": payload.get("cursor"),
                    "support_plane_z_m": payload.get("support_plane_z_m"), "camera_ids": payload.get("camera_ids"),
                    "concept_segmenter_available": payload.get("concept_segmenter_available"),
                    "entity_count": len(ent_map), "entity_ids_sample": list(ent_map.keys())[:12],
                }
            else:
                obs[name] = payload
        if errors:
            obs["_initial_observation_errors"] = errors
        return obs

    def capture_camera_views(self, out_dir: Path, prefix: str, *, max_views: int = 2) -> list[Path]:
        """Snapshot calibrated RGB camera MCP resources (if exposed) for diagnostic trace archiving."""
        saved: list[Path] = []
        for res in self.resources():
            if len(saved) >= max(1, int(max_views)):
                break
            uri = str(res.get("uri") or "")
            mime = str(res.get("mimeType") or "")
            if not mime.startswith("image/"):
                continue
            _, resp, _ = self.mcp_client.rpc("resources/read", {"uri": uri})
            contents = ((resp.get("result") or {}).get("contents")) or ()
            if not contents or not isinstance(contents[0], Mapping):
                continue
            b64_blob = contents[0].get("blob")
            eff_mime = str(contents[0].get("mimeType") or mime)
            if not isinstance(b64_blob, str) or not b64_blob:
                continue
            try:
                raw = base64.b64decode(b64_blob)
            except Exception:
                continue
            if not raw:
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            ext = ".png" if "png" in eff_mime else ".jpg"
            cam_slug = uri.rsplit("/", 1)[-1].replace(":", "_") or "cam"
            p = out_dir / f"{prefix}_{cam_slug}{ext}"
            p.write_bytes(raw)
            saved.append(p)
        return saved

    def verify_episode(self, task_id: str = "") -> dict[str, Any]:
        """Harness-isolated post-episode outcome verification (never exposed to `policy_tools()`)."""
        if self.driver is not None:
            return dict(self.driver.verify_episode())
        tool_names = {str(t.get("name")) for t in self.all_tools()}
        if "verify_task" in tool_names:
            v_spec = next((t for t in self.all_tools() if str(t.get("name")) == "verify_task"), {})
            props = ((v_spec.get("inputSchema") or {}).get("properties")) or {}
            args = {"task_id": task_id} if ("task_id" in props and task_id) else {}
            _, resp, _ = self.mcp_client.rpc("tools/call", {"name": "verify_task", "arguments": args})
            if "error" in resp:
                return {"passed": False, "infra_failure": True, "detail": f"verify_task RPC error: {resp['error']}"}
            payload = extract_mcp_payload(resp)
            if isinstance(payload, Mapping):
                return dict(payload)
        return {"passed": False, "infra_failure": True, "detail": "No isolated episode verifier available"}

    def close(self) -> None:
        if self.es_bridge is not None and hasattr(self.es_bridge, "close"):
            self.es_bridge.close()
        if self.driver is not None:
            if hasattr(self.driver, "close"):
                self.driver.close()
            elif hasattr(self.driver, "__exit__"):
                self.driver.__exit__(None, None, None)
