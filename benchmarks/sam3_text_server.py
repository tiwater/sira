"""Read-only open-vocabulary SAM3 text-prompted segmentation HTTP server.

Uses strictly the untouched base `sam3.pt` weights (`facebook/sam3`) with no
domain fine-tuned decoder. Receives only raw RGB bytes and text prompts; has
zero access to any simulator state or robot actuation.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


class Sam3TextEngine:
    def __init__(self, checkpoint: Path, device: str = "cuda:0", default_confidence: float = 0.28) -> None:
        self.checkpoint = Path(checkpoint)
        self.device_name = device
        self.default_confidence = float(default_confidence)
        self._lock = threading.Lock()
        self._model = None
        self._processor = None

    def load(self) -> None:
        if self._model is not None:
            return
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"SAM3 base checkpoint not found: {self.checkpoint}")
        import torch
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        device = torch.device(self.device_name if torch.cuda.is_available() else "cpu")
        model = build_sam3_image_model(
            device="cuda" if device.type == "cuda" else "cpu",
            eval_mode=True,
            checkpoint_path=str(self.checkpoint),
            load_from_HF=False,
            enable_segmentation=True,
        ).to(device=device)
        model.eval()
        self._model = model
        self._processor = Sam3Processor(
            model,
            device=str(device),
            confidence_threshold=self.default_confidence,
        )

    def segment(
        self,
        image_bytes: bytes,
        prompts: list[str],
        *,
        confidence: float | None = None,
        max_per_prompt: int = 4,
    ) -> dict[str, Any]:
        import numpy as np
        import torch
        from PIL import Image

        t0 = time.monotonic()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        width, height = image.size
        conf = float(self.default_confidence if confidence is None else confidence)
        clean_prompts = [str(p).strip() for p in prompts if str(p).strip()]

        with self._lock:
            self.load()
            assert self._processor is not None
            self._processor.confidence_threshold = conf
            detections: list[dict[str, Any]] = []
            with torch.inference_mode(), torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=torch.cuda.is_available() and self.device_name.startswith("cuda"),
            ):
                state = self._processor.set_image(image)
                for prompt in clean_prompts:
                    output = self._processor.set_text_prompt(state=state, prompt=prompt)
                    boxes = output.get("boxes")
                    scores = output.get("scores")
                    masks = output.get("masks")
                    if boxes is None or len(boxes) == 0:
                        continue
                    boxes_np = boxes.detach().float().cpu().numpy() if hasattr(boxes, "detach") else np.asarray(boxes)
                    scores_np = (
                        scores.detach().float().cpu().numpy()
                        if (scores is not None and hasattr(scores, "detach"))
                        else (np.asarray(scores) if scores is not None else np.ones((len(boxes_np),)))
                    )
                    order = np.argsort(-scores_np)[: max(1, int(max_per_prompt))]
                    for rank_idx, idx in enumerate(order):
                        score = float(scores_np[idx])
                        if score < conf:
                            continue
                        box = [float(v) for v in boxes_np[idx][:4]]
                        mask_b64 = None
                        area_px = 0
                        if masks is not None:
                            m_raw = masks[idx].detach().float().cpu().numpy() if hasattr(masks[idx], "detach") else np.asarray(masks[idx])
                            m_2d = np.squeeze(m_raw)
                            if m_2d.ndim != 2:
                                m_2d = m_2d.reshape(m_2d.shape[-2], m_2d.shape[-1])
                            binary = (m_2d > 0.5).astype(np.uint8) * 255
                            area_px = int(np.count_nonzero(binary))
                            buf = io.BytesIO()
                            Image.fromarray(binary, mode="L").save(buf, format="PNG")
                            mask_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                        detections.append(
                            {
                                "prompt": prompt,
                                "rank": rank_idx,
                                "score": round(score, 4),
                                "bbox_px": [round(v, 2) for v in box],
                                "area_px": area_px,
                                "mask_png_base64": mask_b64,
                            }
                        )
        return {
            "ok": True,
            "model": "sam3_base",
            "width": width,
            "height": height,
            "confidence": conf,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "detections": detections,
        }


def make_handler(engine: Sam3TextEngine):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if urlparse(self.path).path in {"/", "/health"}:
                self._send(
                    200,
                    {
                        "ok": engine.checkpoint.is_file(),
                        "model": "sam3_base",
                        "device": engine.device_name,
                        "loaded": engine._model is not None,
                    },
                )
                return
            self._send(404, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            if urlparse(self.path).path != "/segment":
                self._send(404, {"ok": False, "error": "not_found"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(length))
                image_bytes = base64.b64decode(req["image_base64"])
                prompts = list(req.get("prompts") or [])
                confidence = req.get("confidence")
                max_per_prompt = int(req.get("max_per_prompt", 4))
                res = engine.segment(
                    image_bytes,
                    prompts,
                    confidence=confidence,
                    max_per_prompt=max_per_prompt,
                )
                self._send(200, res)
            except Exception as exc:  # noqa: BLE001
                self._send(500, {"ok": False, "error": repr(exc)})

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
            sys.stderr.write(f"[sam3] {self.address_string()} - {format % args}\n")

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only base SAM3 text segmentation server.")
    parser.add_argument("--checkpoint", type=Path, default=Path(os.environ.get("SAM3_CHECKPOINT", "sam3.pt")))
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("SAM3_PORT", "8791")))
    parser.add_argument("--device", default=os.environ.get("SAM3_DEVICE", "cuda:0"))
    parser.add_argument("--preload", action="store_true")
    args = parser.parse_args()

    engine = Sam3TextEngine(args.checkpoint, device=args.device)
    if args.preload:
        engine.load()
    server = ThreadingHTTPServer((args.bind, args.port), make_handler(engine))
    print(json.dumps({"listening": f"{args.bind}:{args.port}", "device": args.device, "loaded": engine._model is not None}), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
