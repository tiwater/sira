"""Extract visual identity examples from demonstrated pickups in fixed-camera training RGB."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def changed_crop(before, after, pixel):
    """Select the changed connected component at the observed grasp, before the arm arrives."""
    difference = np.max(np.abs(before.astype(float) - after), axis=2)
    changed = (difference > 12).astype(np.uint8)
    _, regions, stats, _ = cv2.connectedComponentsWithStats(changed)
    u, v = np.rint(pixel).astype(int)
    h, w = changed.shape
    if not (1 <= u < w - 1 and 1 <= v < h - 1):
        return None
    candidates = set(np.unique(regions[v - 1 : v + 2, u - 1 : u + 2])) - {0}
    if len(candidates) != 1:
        return None
    left, top, width, height, area = stats[candidates.pop()]
    if area < 6 or width > w // 3 or height > h // 3:
        return None
    return Image.fromarray(before[top : top + height, left : left + width])


def make_sheet(examples):
    width, height = 155, 105
    cols = 5
    output = Image.new(
        "RGB", (cols * width, ((len(examples) + cols - 1) // cols) * height), "white"
    )
    draw = ImageDraw.Draw(output)
    for index, (label, crops) in enumerate(sorted(examples.items())):
        x, y = index % cols * width, index // cols * height
        draw.text((x + 4, y + 2), label, fill="black")
        for j, crop in enumerate(crops):
            scale = min(
                (width / len(crops) - 3) / crop.width, (height - 26) / crop.height
            )
            size = tuple(max(1, round(d * scale)) for d in crop.size)
            output.paste(
                crop.resize(size, Image.Resampling.NEAREST),
                (x + j * width // len(crops), y + 24),
            )
    return output


def main():
    import h5py
    from services.libero_pro.tools import world_to_pixel

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--demos", type=Path, required=True)
    p.add_argument(
        "--calibration",
        type=Path,
        required=True,
        help="Public LIBERO-Object agentview calibration",
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    camera = json.loads(args.calibration.read_text())
    if "calibration" in camera:
        intrinsics, pose = (camera["calibration"][k] for k in ("intrinsics", "pose"))
    else:
        intrinsics = camera["camera_intrinsics"]["agentview"]
        pose = camera["camera_poses"]["agentview"]
    args.out.mkdir(parents=True, exist_ok=False)
    examples, records = {}, []
    for source in sorted(args.demos.glob("*_demo.hdf5")):
        crops = []
        with h5py.File(source) as f:
            data = f["data"]
            instruction = json.loads(data.attrs["problem_info"])["language_instruction"]
            prefix, suffix = "pick up the ", " and place it in the basket"
            if not instruction.startswith(prefix) or not instruction.endswith(suffix):
                raise ValueError(f"Unsupported reference instruction: {instruction}")
            label = instruction[len(prefix) : -len(suffix)]
            for name in sorted(data, key=lambda s: int(s.removeprefix("demo_"))):
                demo = data[name]
                closing = np.flatnonzero(demo["actions"][:, -1] > 0)
                if not closing.size or not demo["rewards"][-1]:
                    continue
                tick = int(closing[0])
                projected = world_to_pixel(demo["obs/ee_pos"][tick], intrinsics, pose)
                if projected is None:
                    continue
                rgb = demo["obs/agentview_rgb"]
                # Recorded robosuite arrays use the OpenGL bottom-up row convention.
                before, after = rgb[0][::-1], rgb[-1][::-1]
                pixel = np.asarray(projected[:2]) * [
                    before.shape[1] / intrinsics["width"],
                    before.shape[0] / intrinsics["height"],
                ]
                crop = changed_crop(before, after, pixel)
                if crop is None:
                    continue
                crops.append(crop)
                records.append(
                    {
                        "label": label,
                        "source": source.name,
                        "demonstration": name,
                        "closure_tick": tick,
                        "crop_sha256": hashlib.sha256(crop.tobytes()).hexdigest(),
                        "size": crop.size,
                    }
                )
                if len(crops) == 3:
                    break
        if not crops:
            raise ValueError(f"No demonstrated visual reference for {label}")
        examples[label] = crops
    if not examples:
        raise ValueError("No reference demonstrations")
    sheet = make_sheet(examples)
    sheet.save(args.out / "references.png")
    (args.out / "references.json").write_text(
        json.dumps(
            {
                "evidence_source": "recorded_training_data",
                "sheet_sha256": hashlib.sha256(
                    (args.out / "references.png").read_bytes()
                ).hexdigest(),
                "calibration": {"intrinsics": intrinsics, "pose": pose},
                "examples": records,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
