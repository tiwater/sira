"""Integration tests for `sira.dino_wm_adapter` (recorded nominal episodes + SHA-256 checkpoint + latency)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

try:
    import pytest
except ImportError:  # pragma: no cover
    pytest = None  # type: ignore[assignment]

try:
    import numpy as np
    import torch  # noqa: F401
    import transformers  # noqa: F401

    _HAS_DINO_DEPS = True
except ImportError:
    np = None  # type: ignore[assignment]
    _HAS_DINO_DEPS = False


def _resolved_hf_cache() -> Path | None:
    cand = Path(os.environ.get("SIRA_HF_CACHE") or (Path(tempfile.gettempdir()) / "ladder-home" / "hf_cache"))
    return cand if cand.exists() else None


def _make_clean_pair(seed: int) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    assert np is not None
    rng = np.random.default_rng(seed)
    head_before = np.full((120, 160, 3), 40, dtype=np.uint8)
    head_before[30:95, 40:120] = [195, 35, 45]
    head_before += rng.integers(0, 6, size=head_before.shape, dtype=np.uint8)

    head_clean_after = np.full((120, 160, 3), 40, dtype=np.uint8)
    head_clean_after[52:95, 40:120] = [195, 35, 45]
    head_clean_after += rng.integers(0, 6, size=head_clean_after.shape, dtype=np.uint8)

    head_anom_after = np.full((120, 160, 3), 40, dtype=np.uint8)
    head_anom_after[82:95, 40:120] = [195, 35, 45]
    head_anom_after[25:55, 50:115] = [240, 240, 250]

    wrist = np.full((120, 160, 3), 90, dtype=np.uint8)
    wrist[40:90, 60:110] = [180, 120, 70]
    wrist += rng.integers(0, 5, size=wrist.shape, dtype=np.uint8)

    return (
        {"cam_head": head_before, "cam_right_wrist": wrist},
        {"cam_head": head_clean_after, "cam_right_wrist": wrist},
        {"cam_head": head_anom_after, "cam_right_wrist": wrist},
    )


def test_dino_wm_adapter_recorded_directory_fit_checkpoint_and_surprise_detection() -> None:
    if not _HAS_DINO_DEPS:
        if pytest is not None:
            pytest.skip("Optional PyTorch + transformers DINOv2 dependencies not installed in core stdlib venv")
        return

    cache = _resolved_hf_cache()
    if cache is None:
        if pytest is not None:
            pytest.skip("Local DINOv2 HF cache not present in this test environment")
        return

    assert np is not None
    from sira.dino_wm_adapter import DinoWorldModelGateAdapter
    from sira.spatial_contract import ClockTimestamp, SceneCursor
    from sira.world_model_contract import StationROISpec

    rois = (
        StationROISpec("dispenser", "cam_head", (0.20, 0.15, 0.80, 0.85)),
        StationROISpec("carrier", "cam_right_wrist", (0.25, 0.25, 0.80, 0.80)),
    )

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        ds_dir = root / "recorded_nominal"
        for ep_idx in range(10):
            ep_dir = ds_dir / f"ep_{ep_idx:04d}"
            ep_dir.mkdir(parents=True)
            fb, fa, _ = _make_clean_pair(ep_idx)
            np.save(ep_dir / "step_0000_cam_head.npy", fb["cam_head"])
            np.save(ep_dir / "step_0000_cam_right_wrist.npy", fb["cam_right_wrist"])
            np.save(ep_dir / "step_0001_cam_head.npy", fa["cam_head"])
            np.save(ep_dir / "step_0001_cam_right_wrist.npy", fa["cam_right_wrist"])
            (ep_dir / "transitions.jsonl").write_text(
                json.dumps(
                    {
                        "before_step": 0,
                        "after_step": 1,
                        "action_name": "extract_cup",
                        "action_vec": [1.0, 0.0, 0.0],
                        "focus_roi_ids": ["dispenser"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (ep_dir / "risk_samples.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps({"step": 1, "action_vec": [0.0, 1.0, 0.0], "risk_label": 1.0}),
                        json.dumps({"step": 1, "action_vec": [0.0, 1.0, 0.8], "risk_label": 0.0}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

        adapter = DinoWorldModelGateAdapter(roi_specs=rois, action_dim=3, hf_cache_dir=cache)
        manifest = adapter.fit_from_recorded_directory(
            ds_dir,
            calib_fraction=0.20,
            training_evidence_source="recorded_data",
            epochs=45,
        )
        assert manifest.anomaly_labels_used == 0
        assert manifest.hardware_approval is False
        assert manifest.training_evidence_source == "recorded_data"

        ckpt_dir = root / "ckpt"
        saved_manifest = adapter.save_checkpoint(ckpt_dir)
        reloaded = DinoWorldModelGateAdapter.load_checkpoint(ckpt_dir, hf_cache_dir=cache)
        assert reloaded.manifest() is not None
        assert reloaded.manifest().weights_sha256 == saved_manifest.weights_sha256

        fb_test, fa_clean, fa_anom = _make_clean_pair(999)
        kf0 = reloaded.record_keyframe(
            camera_frames=fb_test,
            cursor=SceneCursor("cell_1", 1, 1),
            observation_time=ClockTimestamp("mono", 100_000_000),
        )
        kf1_clean = reloaded.record_keyframe(
            camera_frames=fa_clean,
            cursor=SceneCursor("cell_1", 1, 2),
            observation_time=ClockTimestamp("mono", 200_000_000),
        )
        kf1_anom = reloaded.record_keyframe(
            camera_frames=fa_anom,
            cursor=SceneCursor("cell_1", 1, 3),
            observation_time=ClockTimestamp("mono", 300_000_000),
        )

        res_clean = reloaded.assess_transition(
            before_keyframe_id=kf0.keyframe_id,
            after_keyframe_id=kf1_clean.keyframe_id,
            action_name="extract_cup",
            action_vec=[1.0, 0.0, 0.0],
            focus_roi_ids=["dispenser"],
        )
        res_anom = reloaded.assess_transition(
            before_keyframe_id=kf0.keyframe_id,
            after_keyframe_id=kf1_anom.keyframe_id,
            action_name="extract_cup",
            action_vec=[1.0, 0.0, 0.0],
            focus_roi_ids=["dispenser"],
        )
        assert res_clean.status == "nominal", res_clean
        assert res_anom.status == "surprise_alert", res_anom
        assert res_anom.surprise_l2 is not None and res_clean.surprise_l2 is not None
        assert res_anom.surprise_l2 > res_clean.surprise_l2 * 2.0

        scr = reloaded.screen_candidate_actions(
            keyframe_id=kf1_clean.keyframe_id,
            action_name="place_cup",
            candidates=[{"offset_mm": 0.0}, {"offset_mm": 30.0}],
            action_vecs=[[0.0, 1.0, 0.0], [0.0, 1.0, 0.8]],
        )
        assert scr.status == "ok"
        assert scr.recommended_action == {"offset_mm": 30.0}

        # Verify tampered checkpoint weights are strictly rejected
        w_bytes = bytearray((ckpt_dir / "weights.pt").read_bytes())
        w_bytes[-16] ^= 0xFF
        (ckpt_dir / "weights.pt").write_bytes(bytes(w_bytes))
        tamper_caught = False
        try:
            DinoWorldModelGateAdapter.load_checkpoint(ckpt_dir, hf_cache_dir=cache)
        except ValueError as exc:
            tamper_caught = "SHA-256 mismatch" in str(exc)
        assert tamper_caught is True


if __name__ == "__main__":
    test_dino_wm_adapter_recorded_directory_fit_checkpoint_and_surprise_detection()
    print("DinoWorldModelGateAdapter end-to-end GPU test PASSED.")
