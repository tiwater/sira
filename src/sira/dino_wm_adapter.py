"""Optional PyTorch + `facebook/dinov2-small` Keyframe Adapter implementing `LatentWorldModelGatePlugin`.

Designed for `< 2 ms` GPU keyframe encoding & `< 0.5 ms` counterfactual latent screening while
preserving SIRA's strict producer-ownership and provenance invariants (`hardware_approval=False` by default,
`anomaly_labels_used=0` for self-supervised nominal dynamics `T_theta(z_t, a_t)`).
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

from .contracts import digest
from .spatial_contract import ClockTimestamp, SceneCursor
from .world_model_contract import (
    CounterfactualScreeningResult,
    LatentKeyframeState,
    StationROISpec,
    TransitionSurpriseAssessment,
    VALID_EVIDENCE_SOURCES,
    WorldModelCheckpointManifest,
    calibrate_conformal_surprise_threshold,
    validate_keyframe_transition_pair,
)


@dataclass(frozen=True)
class NominalTransitionSample:
    """Single clean nominal keyframe transition `(frames_before, action_name, action_vec, frames_after)`."""

    action_name: str
    action_vec: tuple[float, ...]
    frames_before: Mapping[str, Any]  # camera_id -> HxWx3 uint8 ndarray
    frames_after: Mapping[str, Any]   # camera_id -> HxWx3 uint8 ndarray
    focus_roi_ids: tuple[str, ...] | None = None


@dataclass(frozen=True)
class ActionRiskSample:
    """Optional counterfactual action risk training sample `(frames_at_t, action_vec, risk_label_0_or_1)`."""

    frames_at_t: Mapping[str, Any]
    action_vec: tuple[float, ...]
    risk_label: float
    screening_roi_ids: tuple[str, ...] | None = None


class DinoWorldModelGateAdapter:
    """Production `LatentWorldModelGatePlugin` backed by frozen `dinov2-small` + residual MLP dynamics."""

    _BACKBONE_CACHE: dict[tuple[str, str, str], tuple[Any, Any, Any]] = {}

    def __init__(
        self,
        *,
        roi_specs: Sequence[StationROISpec],
        action_dim: int,
        backbone_id: str = "facebook/dinov2-small",
        evidence_source: str = "simulator",
        frame_provider: Callable[[], Mapping[str, Any]] | None = None,
        hf_cache_dir: Path | None = None,
        device: str | None = None,
        max_cached_keyframes: int = 64,
        safe_risk_threshold: float = 0.35,
    ) -> None:
        if not roi_specs:
            raise ValueError("DinoWorldModelGateAdapter requires at least one StationROISpec")
        if action_dim <= 0:
            raise ValueError("action_dim must be positive")
        if evidence_source not in VALID_EVIDENCE_SOURCES:
            raise ValueError(f"Invalid evidence_source: {evidence_source!r}")

        import numpy as np
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        self._np = np
        self._torch = torch
        self._nn = nn
        self._F = F

        self.roi_specs: tuple[StationROISpec, ...] = tuple(roi_specs)
        self.action_dim = int(action_dim)
        self.backbone_id = str(backbone_id)
        self.evidence_source = str(evidence_source)
        self._frame_provider = frame_provider
        self.max_cached_keyframes = max(4, int(max_cached_keyframes))
        self.safe_risk_threshold = float(safe_risk_threshold)

        env_cache = os.environ.get("SIRA_HF_CACHE")
        cache_path = hf_cache_dir or (
            Path(env_cache) if env_cache else (Path(tempfile.gettempdir()) / "ladder-home" / "hf_cache")
        )
        resolved_dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype_name = "bfloat16" if resolved_dev.startswith("cuda") else "float32"
        cache_key = (self.backbone_id, str(cache_path), f"{resolved_dev}:{dtype_name}")

        if cache_key not in DinoWorldModelGateAdapter._BACKBONE_CACHE:
            from transformers import AutoModel

            dt = torch.bfloat16 if dtype_name == "bfloat16" else torch.float32
            backbone = (
                AutoModel.from_pretrained(
                    self.backbone_id,
                    cache_dir=str(cache_path),
                    local_files_only=cache_path.exists(),
                    dtype=dt,
                )
                .eval()
                .to(resolved_dev)
            )
            DinoWorldModelGateAdapter._BACKBONE_CACHE[cache_key] = (resolved_dev, dt, backbone)

        self.device, self.dtype, self.backbone = DinoWorldModelGateAdapter._BACKBONE_CACHE[cache_key]
        self.embed_dim = int(getattr(self.backbone.config, "hidden_size", 384))

        # Map each ROI to its contiguous chunk slice in `z_t`
        self._roi_chunk_slices: dict[str, tuple[int, int]] = {}
        chunk_cursor = 0
        for spec in self.roi_specs:
            n_q = int(spec.patch_grid_hw[0]) * int(spec.patch_grid_hw[1])
            start_dim = chunk_cursor * self.embed_dim
            end_dim = (chunk_cursor + n_q) * self.embed_dim
            self._roi_chunk_slices[spec.roi_id] = (start_dim, end_dim)
            chunk_cursor += n_q

        self.total_chunks = chunk_cursor
        self.latent_dim = self.total_chunks * self.embed_dim

        self.action_encoder = nn.Sequential(
            nn.Linear(self.action_dim, 128),
            nn.GELU(),
            nn.Linear(128, 256),
        ).to(self.device)
        self.dynamics_net = nn.Sequential(
            nn.Linear(self.latent_dim + 256, 512),
            nn.GELU(),
            nn.Linear(512, 512),
            nn.GELU(),
            nn.Linear(512, self.latent_dim),
        ).to(self.device)
        self.risk_head = nn.Sequential(
            nn.Linear(self.latent_dim + 256, 256),
            nn.GELU(),
            nn.Linear(256, 1),
        ).to(self.device)

        self.calibrated_thresholds: dict[str, float] = {}
        self.risk_head_trained: bool = False
        self._manifest: WorldModelCheckpointManifest | None = None
        self._keyframe_store: OrderedDict[str, tuple[LatentKeyframeState, Any]] = OrderedDict()
        self._kf_counter: int = 0

    def manifest(self) -> WorldModelCheckpointManifest | None:
        return self._manifest

    def encode_frames(self, camera_frames: Mapping[str, Any]) -> tuple[Any, float]:
        """Batch-encode all `StationROISpec` crops across cameras in a single ViT forward pass."""
        torch = self._torch
        F = self._F
        t0 = time.perf_counter()

        crops: list[Any] = []
        for spec in self.roi_specs:
            if spec.camera_id not in camera_frames:
                raise KeyError(f"Missing required camera stream {spec.camera_id!r} for ROI {spec.roi_id!r}")
            arr = self._np.asarray(camera_frames[spec.camera_id], dtype=self._np.uint8)
            if arr.ndim != 3 or arr.shape[2] != 3:
                raise ValueError(f"Camera {spec.camera_id!r} frame must have shape (H, W, 3), got {arr.shape}")
            h, w, _ = arr.shape
            x1, y1, x2, y2 = spec.norm_box_xyxy
            ix1 = max(0, min(w - 2, int(round(x1 * w))))
            ix2 = max(ix1 + 2, min(w, int(round(x2 * w))))
            iy1 = max(0, min(h - 2, int(round(y1 * h))))
            iy2 = max(iy1 + 2, min(h, int(round(y2 * h))))
            patch = torch.from_numpy(arr[iy1:iy2, ix1:ix2]).to(device=self.device, dtype=torch.float32)
            patch = patch.permute(2, 0, 1).unsqueeze(0) / 255.0
            crops.append(F.interpolate(patch, size=(112, 112), mode="bilinear", align_corners=False)[0])

        batch = torch.stack(crops, dim=0)
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        batch_norm = ((batch - mean) / std).to(self.dtype)

        with torch.inference_mode():
            tokens = self.backbone(pixel_values=batch_norm).last_hidden_state[:, 1:, :].float()
        fmaps = tokens.permute(0, 2, 1).reshape(len(self.roi_specs), self.embed_dim, 8, 8)

        chunks: list[Any] = []
        for idx, spec in enumerate(self.roi_specs):
            gh, gw = spec.patch_grid_hw
            pooled = F.adaptive_avg_pool2d(fmaps[idx : idx + 1], (gh, gw)).reshape(self.embed_dim, gh * gw).permute(1, 0)
            chunks.append(F.normalize(pooled, dim=-1).reshape(-1))

        z_vec = torch.cat(chunks, dim=0)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return z_vec, elapsed_ms

    def record_keyframe(
        self,
        *,
        camera_frames: Mapping[str, Any],
        cursor: SceneCursor,
        observation_time: ClockTimestamp,
        evidence_source: str | None = None,
    ) -> LatentKeyframeState:
        """Encode and store a cursor-bound `LatentKeyframeState` in the bounded ring buffer."""
        z_vec, enc_ms = self.encode_frames(camera_frames)
        self._kf_counter += 1
        kf_id = f"kf_{cursor.epoch}_{cursor.revision}_{self._kf_counter}"
        z_bytes = z_vec.detach().cpu().numpy().astype(self._np.float32).tobytes()
        state = LatentKeyframeState(
            keyframe_id=kf_id,
            cursor=cursor,
            observation_time=observation_time,
            evidence_source=str(evidence_source or self.evidence_source),
            roi_ids=tuple(r.roi_id for r in self.roi_specs),
            latent_dim=self.latent_dim,
            latent_sha256=hashlib.sha256(z_bytes).hexdigest(),
            encode_latency_ms=enc_ms,
        )
        self._keyframe_store[kf_id] = (state, z_vec)
        while len(self._keyframe_store) > self.max_cached_keyframes:
            self._keyframe_store.popitem(last=False)
        return state

    def capture_keyframe_from_host(self) -> LatentKeyframeState:
        """Pull live frames + cursor + timestamp from `frame_provider` and record keyframe."""
        if self._frame_provider is None:
            raise RuntimeError("No live frame_provider configured on DinoWorldModelGateAdapter")
        bundle = self._frame_provider()
        cursor = (
            bundle["cursor"]
            if isinstance(bundle["cursor"], SceneCursor)
            else SceneCursor.from_mapping(bundle["cursor"])
        )
        obs_t_raw = bundle["observation_time"]
        obs_time = (
            obs_t_raw
            if isinstance(obs_t_raw, ClockTimestamp)
            else ClockTimestamp(clock_id=str(obs_t_raw["clock_id"]), ns=int(obs_t_raw["ns"]))
        )
        return self.record_keyframe(
            camera_frames=bundle["frames"],
            cursor=cursor,
            observation_time=obs_time,
            evidence_source=str(bundle.get("evidence_source") or self.evidence_source),
        )

    def predict_next_latent(self, z_t: Any, action_vec: Any) -> Any:
        torch = self._torch
        F = self._F
        a_t = (
            action_vec.to(device=self.device, dtype=torch.float32)
            if isinstance(action_vec, torch.Tensor)
            else torch.tensor(action_vec, device=self.device, dtype=torch.float32)
        )
        if z_t.dim() == 1:
            if a_t.numel() != self.action_dim:
                raise ValueError(f"Expected action_dim={self.action_dim}, got {a_t.numel()}")
            with torch.inference_mode():
                a_emb = self.action_encoder(a_t.unsqueeze(0))[0]
                dz = self.dynamics_net(torch.cat([z_t, a_emb], dim=0).unsqueeze(0))[0]
            raw = (z_t + dz).reshape(self.total_chunks, self.embed_dim)
            return F.normalize(raw, dim=-1).reshape(-1)
        a_emb_b = self.action_encoder(a_t)
        dz_b = self.dynamics_net(torch.cat([z_t, a_emb_b], dim=-1))
        raw_b = (z_t + dz_b).reshape(-1, self.total_chunks, self.embed_dim)
        return F.normalize(raw_b, dim=-1).reshape(-1, self.latent_dim)

    def _compute_surprise(
        self,
        z_pred: Any,
        z_obs: Any,
        focus_roi_ids: Sequence[str] | None = None,
    ) -> tuple[float, dict[str, float]]:
        torch = self._torch
        per_roi: dict[str, float] = {}
        target_ids = set(focus_roi_ids) if focus_roi_ids else {r.roi_id for r in self.roi_specs}
        sq_sum = 0.0
        for rid, (s, e) in self._roi_chunk_slices.items():
            d = float(torch.norm(z_obs[s:e] - z_pred[s:e]).item())
            per_roi[rid] = d
            if rid in target_ids:
                sq_sum += d * d
        return (sq_sum**0.5), per_roi

    def assess_transition(
        self,
        *,
        before_keyframe_id: str,
        after_keyframe_id: str,
        action_name: str,
        action_vec: Sequence[float],
        action_idempotent: bool = True,
        focus_roi_ids: Sequence[str] | None = None,
    ) -> TransitionSurpriseAssessment:
        t0 = time.perf_counter()
        if before_keyframe_id not in self._keyframe_store or after_keyframe_id not in self._keyframe_store:
            return TransitionSurpriseAssessment(
                status="unavailable",
                action_name=action_name,
                action_idempotent=action_idempotent,
                surprise_l2=None,
                calibrated_threshold=None,
                evidence_source=self.evidence_source,
                reason="missing_or_evicted_keyframe_id",
            )
        st_before, z_before = self._keyframe_store[before_keyframe_id]
        st_after, z_after = self._keyframe_store[after_keyframe_id]

        valid_pair, err_status, err_reason = validate_keyframe_transition_pair(st_before, st_after)
        if not valid_pair:
            return TransitionSurpriseAssessment(
                status=err_status,
                action_name=action_name,
                action_idempotent=action_idempotent,
                surprise_l2=None,
                calibrated_threshold=None,
                before_cursor=st_before.cursor,
                after_cursor=st_after.cursor,
                evidence_source=st_after.evidence_source,
                reason=err_reason,
            )

        z_pred = self.predict_next_latent(z_before, action_vec)
        surprise_l2, roi_surprises = self._compute_surprise(z_pred, z_after, focus_roi_ids=focus_roi_ids)
        if self.device.startswith("cuda"):
            self._torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t0) * 1000.0

        thresh = self.calibrated_thresholds.get(action_name) or self.calibrated_thresholds.get("*")
        if thresh is None:
            return TransitionSurpriseAssessment(
                status="unknown_uncalibrated",
                action_name=action_name,
                action_idempotent=action_idempotent,
                surprise_l2=surprise_l2,
                calibrated_threshold=None,
                roi_surprises=roi_surprises,
                before_cursor=st_before.cursor,
                after_cursor=st_after.cursor,
                evidence_source=st_after.evidence_source,
                infer_latency_ms=infer_ms,
                reason="uncalibrated_action_threshold",
            )

        status = "surprise_alert" if surprise_l2 > thresh else "nominal"
        return TransitionSurpriseAssessment(
            status=status,
            action_name=action_name,
            action_idempotent=action_idempotent,
            surprise_l2=surprise_l2,
            calibrated_threshold=thresh,
            roi_surprises=roi_surprises,
            before_cursor=st_before.cursor,
            after_cursor=st_after.cursor,
            evidence_source=st_after.evidence_source,
            infer_latency_ms=infer_ms,
            reason="latent_residual_exceeds_conformal_bound" if status == "surprise_alert" else "within_nominal_bound",
        )

    def screen_candidate_actions(
        self,
        *,
        keyframe_id: str,
        action_name: str,
        candidates: Sequence[Mapping[str, Any]],
        action_vecs: Sequence[Sequence[float]],
        tie_break_costs: Sequence[float] | None = None,
    ) -> CounterfactualScreeningResult:
        torch = self._torch
        t0 = time.perf_counter()
        if keyframe_id not in self._keyframe_store:
            return CounterfactualScreeningResult(
                status="unavailable",
                action_name=action_name,
                keyframe_id=keyframe_id,
                recommended_index=None,
                recommended_action=None,
                candidate_risks=(),
                safe_threshold=self.safe_risk_threshold,
                evidence_source=self.evidence_source,
                reason="missing_or_evicted_keyframe_id",
            )
        if not candidates or len(candidates) != len(action_vecs):
            raise ValueError("candidates and action_vecs must be non-empty and have equal length")

        st, z_t = self._keyframe_store[keyframe_id]
        if not self.risk_head_trained:
            return CounterfactualScreeningResult(
                status="unknown_uncalibrated",
                action_name=action_name,
                keyframe_id=keyframe_id,
                recommended_index=None,
                recommended_action=None,
                candidate_risks=(),
                safe_threshold=self.safe_risk_threshold,
                evidence_source=st.evidence_source,
                reason="risk_head_untrained",
            )

        zs = z_t.unsqueeze(0).expand(len(action_vecs), -1)
        acts = torch.tensor(action_vecs, device=self.device, dtype=torch.float32)
        with torch.inference_mode():
            a_emb = self.action_encoder(acts)
            risks = torch.sigmoid(self.risk_head(torch.cat([zs, a_emb], dim=-1)).squeeze(-1)).cpu().tolist()
        if isinstance(risks, float):
            risks = [risks]
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t0) * 1000.0

        costs = list(tie_break_costs) if tie_break_costs is not None else [0.0] * len(candidates)
        best_idx = min(range(len(candidates)), key=lambda i: (float(risks[i]), float(costs[i])))
        all_unsafe = bool(float(risks[best_idx]) > self.safe_risk_threshold)
        return CounterfactualScreeningResult(
            status="ok",
            action_name=action_name,
            keyframe_id=keyframe_id,
            recommended_index=None if all_unsafe else int(best_idx),
            recommended_action=None if all_unsafe else dict(candidates[best_idx]),
            candidate_risks=tuple(float(r) for r in risks),
            safe_threshold=self.safe_risk_threshold,
            all_candidates_unsafe=all_unsafe,
            evidence_source=st.evidence_source,
            infer_latency_ms=infer_ms,
            reason="all_candidates_exceed_safe_risk_threshold" if all_unsafe else "selected_lowest_risk_candidate",
        )

    def fit_nominal_episodes(
        self,
        *,
        train_episodes: Sequence[Sequence[NominalTransitionSample]],
        calib_episodes: Sequence[Sequence[NominalTransitionSample]],
        risk_samples: Sequence[ActionRiskSample] = (),
        model_id: str = "sira_dino_wm_v1",
        training_evidence_source: str = "recorded_data",
        epochs: int = 80,
        lr: float = 1.5e-3,
        safety_margin_scale: float = 1.30,
        notes: str = "",
    ) -> WorldModelCheckpointManifest:
        """Fit `T_theta(z_t, a_t)` strictly from clean nominal episodes (`0` anomaly labels) + conformal calibration."""
        if not train_episodes or not calib_episodes:
            raise ValueError("Both train_episodes and calib_episodes must be non-empty")
        if training_evidence_source not in VALID_EVIDENCE_SOURCES:
            raise ValueError(f"Invalid training_evidence_source: {training_evidence_source!r}")

        torch = self._torch
        F = self._F

        z_in_rows: list[Any] = []
        act_rows: list[list[float]] = []
        z_out_rows: list[Any] = []
        action_names_seen: set[str] = set()

        for ep in train_episodes:
            for sample in ep:
                zb, _ = self.encode_frames(sample.frames_before)
                za, _ = self.encode_frames(sample.frames_after)
                z_in_rows.append(zb)
                act_rows.append([float(x) for x in sample.action_vec])
                z_out_rows.append(za)
                action_names_seen.add(sample.action_name)

        rz_rows: list[Any] = []
        ra_rows: list[list[float]] = []
        ry_rows: list[float] = []
        for rs in risk_samples:
            zr, _ = self.encode_frames(rs.frames_at_t)
            rz_rows.append(zr)
            ra_rows.append([float(x) for x in rs.action_vec])
            ry_rows.append(float(rs.risk_label))

        Z_in = torch.stack(z_in_rows, dim=0).to(self.device)
        A_in = torch.tensor(act_rows, device=self.device, dtype=torch.float32)
        Z_out = torch.stack(z_out_rows, dim=0).to(self.device)

        params = (
            list(self.action_encoder.parameters())
            + list(self.dynamics_net.parameters())
            + (list(self.risk_head.parameters()) if rz_rows else [])
        )
        opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=1e-4)

        self.action_encoder.train()
        self.dynamics_net.train()
        if rz_rows:
            self.risk_head.train()
            RZ = torch.stack(rz_rows, dim=0).to(self.device)
            RA = torch.tensor(ra_rows, device=self.device, dtype=torch.float32)
            RY = torch.tensor(ry_rows, device=self.device, dtype=torch.float32).unsqueeze(-1)

        for _ in range(max(1, int(epochs))):
            opt.zero_grad()
            pred = self.predict_next_latent(Z_in, A_in)
            loss = F.mse_loss(pred, Z_out) * 50.0
            if rz_rows:
                ra_emb = self.action_encoder(RA)
                logits = self.risk_head(torch.cat([RZ, ra_emb], dim=-1))
                loss = loss + F.binary_cross_entropy_with_logits(logits, RY)
            loss.backward()
            opt.step()

        self.action_encoder.eval()
        self.dynamics_net.eval()
        self.risk_head.eval()
        self.risk_head_trained = bool(rz_rows)

        # Conformal calibration on disjoint clean calibration episodes
        residuals_by_action: dict[str, list[float]] = {}
        all_residuals: list[float] = []
        for ep in calib_episodes:
            for sample in ep:
                zb, _ = self.encode_frames(sample.frames_before)
                za, _ = self.encode_frames(sample.frames_after)
                zp = self.predict_next_latent(zb, sample.action_vec)
                surp, _ = self._compute_surprise(zp, za, focus_roi_ids=sample.focus_roi_ids)
                residuals_by_action.setdefault(sample.action_name, []).append(surp)
                all_residuals.append(surp)
                action_names_seen.add(sample.action_name)

        thresholds: dict[str, float] = {
            act: calibrate_conformal_surprise_threshold(vals, safety_margin_scale=safety_margin_scale)
            for act, vals in sorted(residuals_by_action.items())
        }
        thresholds["*"] = calibrate_conformal_surprise_threshold(
            all_residuals, safety_margin_scale=safety_margin_scale
        )
        self.calibrated_thresholds = thresholds
        self.evidence_source = training_evidence_source

        self._manifest = WorldModelCheckpointManifest(
            model_id=model_id,
            backbone_id=self.backbone_id,
            training_evidence_source=training_evidence_source,
            hardware_approval=False,
            roi_specs=self.roi_specs,
            action_names=tuple(sorted(action_names_seen)),
            action_dim=self.action_dim,
            latent_dim=self.latent_dim,
            nominal_train_episodes=len(train_episodes),
            nominal_calib_episodes=len(calib_episodes),
            anomaly_labels_used=0,
            calibrated_thresholds=thresholds,
            weights_sha256=self._compute_weights_sha256(),
            notes=notes,
        )
        return self._manifest

    def _compute_weights_sha256(self) -> str:
        h = hashlib.sha256()
        for mod in (self.action_encoder, self.dynamics_net, self.risk_head):
            for k, v in sorted(mod.state_dict().items()):
                h.update(k.encode("utf-8"))
                h.update(v.detach().cpu().float().numpy().tobytes())
        return h.hexdigest()

    def save_checkpoint(self, checkpoint_dir: Path) -> WorldModelCheckpointManifest:
        """Persist `weights.pt` + `manifest.json` with SHA-256 integrity binding."""
        if self._manifest is None:
            raise RuntimeError("Cannot save uncalibrated DinoWorldModelGateAdapter checkpoint")
        torch = self._torch
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        weights_path = checkpoint_dir / "weights.pt"
        payload = {
            "action_encoder_state_dict": {k: v.detach().cpu() for k, v in self.action_encoder.state_dict().items()},
            "dynamics_state_dict": {k: v.detach().cpu() for k, v in self.dynamics_net.state_dict().items()},
            "risk_state_dict": {k: v.detach().cpu() for k, v in self.risk_head.state_dict().items()},
            "risk_head_trained": self.risk_head_trained,
        }
        torch.save(payload, weights_path)
        file_sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()
        updated = WorldModelCheckpointManifest(
            model_id=self._manifest.model_id,
            backbone_id=self._manifest.backbone_id,
            training_evidence_source=self._manifest.training_evidence_source,
            hardware_approval=self._manifest.hardware_approval,
            roi_specs=self._manifest.roi_specs,
            action_names=self._manifest.action_names,
            action_dim=self._manifest.action_dim,
            latent_dim=self._manifest.latent_dim,
            nominal_train_episodes=self._manifest.nominal_train_episodes,
            nominal_calib_episodes=self._manifest.nominal_calib_episodes,
            anomaly_labels_used=0,
            calibrated_thresholds=self._manifest.calibrated_thresholds,
            weights_sha256=file_sha,
            notes=self._manifest.notes,
        )
        self._manifest = updated
        (checkpoint_dir / "manifest.json").write_text(
            json.dumps(updated.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return updated

    @classmethod
    def load_checkpoint(
        cls,
        checkpoint_dir: Path,
        *,
        frame_provider: Callable[[], Mapping[str, Any]] | None = None,
        hf_cache_dir: Path | None = None,
        device: str | None = None,
    ) -> "DinoWorldModelGateAdapter":
        """Load and SHA-256-verify a saved `DinoWorldModelGateAdapter` checkpoint."""
        import torch

        manifest_raw = json.loads((checkpoint_dir / "manifest.json").read_text(encoding="utf-8"))
        manifest = WorldModelCheckpointManifest.from_mapping(manifest_raw)
        weights_path = checkpoint_dir / "weights.pt"
        actual_sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()
        if actual_sha != manifest.weights_sha256:
            raise ValueError(
                f"Checkpoint weights SHA-256 mismatch: expected {manifest.weights_sha256}, got {actual_sha}"
            )
        if digest([r.to_dict() for r in manifest.roi_specs]) != manifest_raw.get("roi_layout_sha256"):
            raise ValueError("Checkpoint ROI layout digest mismatch")

        adapter = cls(
            roi_specs=manifest.roi_specs,
            action_dim=manifest.action_dim,
            backbone_id=manifest.backbone_id,
            evidence_source=manifest.training_evidence_source,
            frame_provider=frame_provider,
            hf_cache_dir=hf_cache_dir,
            device=device,
        )
        state = torch.load(weights_path, map_location=adapter.device, weights_only=True)
        adapter.action_encoder.load_state_dict(state["action_encoder_state_dict"])
        adapter.dynamics_net.load_state_dict(state["dynamics_state_dict"])
        adapter.risk_head.load_state_dict(state["risk_state_dict"])
        adapter.action_encoder.eval()
        adapter.dynamics_net.eval()
        adapter.risk_head.eval()
        adapter.risk_head_trained = bool(state.get("risk_head_trained", False))
        adapter.calibrated_thresholds = dict(manifest.calibrated_thresholds)
        adapter._manifest = manifest
        return adapter

    def fit_from_recorded_directory(
        self,
        dataset_dir: Path,
        *,
        calib_fraction: float = 0.20,
        model_id: str = "sira_recorded_dino_wm_v1",
        training_evidence_source: str = "recorded_data",
        epochs: int = 80,
    ) -> WorldModelCheckpointManifest:
        """Ingest recorded clean robot episodes (`ep_*/transitions.jsonl` + PNG/NPY frames) and fit `T_theta`."""
        ep_dirs = sorted(p for p in dataset_dir.iterdir() if p.is_dir() and (p / "transitions.jsonl").is_file())
        if len(ep_dirs) < 2:
            raise ValueError(f"Expected >= 2 recorded nominal episode directories in {dataset_dir}, found {len(ep_dirs)}")

        camera_ids = sorted({r.camera_id for r in self.roi_specs})
        episodes: list[list[NominalTransitionSample]] = []
        risk_samples: list[ActionRiskSample] = []

        for ep_dir in ep_dirs:
            ep_samples: list[NominalTransitionSample] = []
            for line in (ep_dir / "transitions.jsonl").read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                b_step = int(row["before_step"])
                a_step = int(row["after_step"])
                fb = {cid: _load_frame_file(ep_dir, b_step, cid, self._np) for cid in camera_ids}
                fa = {cid: _load_frame_file(ep_dir, a_step, cid, self._np) for cid in camera_ids}
                focus = tuple(str(x) for x in row["focus_roi_ids"]) if row.get("focus_roi_ids") else None
                ep_samples.append(
                    NominalTransitionSample(
                        action_name=str(row["action_name"]),
                        action_vec=tuple(float(x) for x in row["action_vec"]),
                        frames_before=fb,
                        frames_after=fa,
                        focus_roi_ids=focus,
                    )
                )
            if ep_samples:
                episodes.append(ep_samples)

            risk_file = ep_dir / "risk_samples.jsonl"
            if risk_file.is_file():
                for line in risk_file.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    step = int(row["step"])
                    ft = {cid: _load_frame_file(ep_dir, step, cid, self._np) for cid in camera_ids}
                    risk_samples.append(
                        ActionRiskSample(
                            frames_at_t=ft,
                            action_vec=tuple(float(x) for x in row["action_vec"]),
                            risk_label=float(row["risk_label"]),
                        )
                    )

        n_cal = max(1, int(round(len(episodes) * max(0.1, min(0.5, float(calib_fraction))))))
        n_train = max(1, len(episodes) - n_cal)
        return self.fit_nominal_episodes(
            train_episodes=episodes[:n_train],
            calib_episodes=episodes[n_train:],
            risk_samples=risk_samples,
            model_id=model_id,
            training_evidence_source=training_evidence_source,
            epochs=epochs,
            notes=f"Trained from {len(episodes)} recorded nominal episodes ({n_train} train / {len(episodes) - n_train} calib)",
        )


def _load_frame_file(ep_dir: Path, step: int, camera_id: str, np_mod: Any) -> Any:
    npy_path = ep_dir / f"step_{step:04d}_{camera_id}.npy"
    if npy_path.is_file():
        return np_mod.load(npy_path)
    for ext in (".png", ".jpg", ".jpeg"):
        img_path = ep_dir / f"step_{step:04d}_{camera_id}{ext}"
        if img_path.is_file():
            from PIL import Image

            with Image.open(img_path) as im:
                return np_mod.asarray(im.convert("RGB"), dtype=np_mod.uint8)
    raise FileNotFoundError(f"Missing frame step_{step:04d}_{camera_id}.[png|jpg|npy] in {ep_dir}")
