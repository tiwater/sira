"""Matched native LIBERO episodes using frozen policy code with a separate image-language grounder."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from benchmarks.libero_rgbd_pilot import run_case
from sira.backends import invoke_backend


class VisionGrounder:
    def __init__(self):
        self.cache = {}
        self.observations = []

    def detect(self, rgb, label, resolution):
        frame = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
        key = (hashlib.sha256(frame.tobytes()).hexdigest(), label)
        if key not in self.cache:
            prompt = (
                "You own only visual grounding for a tabletop simulator. Look at the supplied current image. "
                "Find one unambiguously visible instance of the requested label. For a named compartment or "
                "receptacle use a box around the intended visible support or interior. If several candidates cannot "
                "be distinguished or the object is hidden, return null. Do not guess hidden geometry or send actions. "
                'Answer only JSON as {"box":[left,top,right,bottom]} on a normalized 0..1000 image coordinate grid, '
                'or {"box":null}. The requested label is ' + json.dumps(label)
            )
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "current.png"
                frame.resize((768, 768), Image.Resampling.NEAREST).save(path)
                response = invoke_backend(
                    "codex_cli",
                    prompt,
                    90,
                    model="gpt-6.2-astra",
                    reasoning_effort="low",
                    images=(path,),
                )
            raw = (
                response["raw_output"]
                .strip()
                .removeprefix("```json")
                .removesuffix("```")
                .strip()
            )
            box = json.loads(raw)["box"]
            result = []
            if box is not None:
                a = np.asarray(box, dtype=float)
                if (
                    a.shape != (4,)
                    or not np.isfinite(a).all()
                    or np.min(a) < 0
                    or np.max(a) > 1000
                    or a[0] >= a[2]
                    or a[1] >= a[3]
                ):
                    raise ValueError("Invalid visual grounding coordinates")
                w, h = frame.size
                # One accepted proposal. This value encodes presence, not a calibrated confidence.
                result = [(1.0, (a * np.array([w, h, w, h]) / 1000).tolist())]
            self.cache[key] = result
            self.observations.append(
                {"image_sha256": key[0], "label": label, "response": box}
            )
        return self.cache[key]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policies", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.collection, args.resolution, args.recovery = 2, 256, True
    args.out.mkdir(parents=True, exist_ok=False)
    for task in ("libero_10_0", "libero_10_3", "libero_10_5", "libero_10_7"):
        source = (args.policies / (task + ".py")).read_text()
        for layout in (4, 5):
            grounder = VisionGrounder()
            row = {
                "task": task,
                "layout": layout,
                "collection": 2,
                "grounder": "gpt-6.2-astra/low",
                "policy_sha256": hashlib.sha256(source.encode()).hexdigest(),
                "evidence_source": "simulator",
            }
            try:
                row.update(run_case(args, task, layout, source, grounder))
            except Exception as exc:  # noqa: BLE001 -- preserve the native episode denominator
                row["infrastructure_error"] = repr(exc)
            row["visual_observations"] = grounder.observations
            (args.out / f"{task}-{layout}.json").write_text(
                json.dumps(row, default=str, indent=2) + "\n"
            )
            print(
                task,
                layout,
                row.get("result"),
                row.get("infrastructure_error"),
                flush=True,
            )


if __name__ == "__main__":
    main()
