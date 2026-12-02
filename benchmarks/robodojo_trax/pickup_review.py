"""Offline review of a fixed-camera sweep recording after a commanded grasp."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2


def review(archive, roi):
    """Find five consecutive post-close frames matching the initial brush patch."""
    x, y, width, height = roi
    with ZipFile(archive) as bundle, TemporaryDirectory() as tmp:
        rows = [json.loads(line) for line in bundle.read("trace.jsonl").splitlines()]
        video, = [name for name in bundle.namelist() if "cam_head_" in name and name.endswith(".mp4")]
        path = Path(tmp) / "head.mp4"
        path.write_bytes(bundle.read(video))
        capture = cv2.VideoCapture(str(path))
        try:
            return review_frames(capture, rows, x, y, width, height)
        finally:
            capture.release()


def review_frames(capture, rows, x, y, width, height):
    template = None
    first_close = None
    first_confirmation = None
    count = 0
    for index, row in enumerate(rows):
        ok, frame = capture.read()
        if not ok or row["step"] != index:
            raise ValueError(f"Video and trajectory disagree at frame {index}")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if index == 0:
            in_frame = 0 <= x < x + width <= gray.shape[1] and 0 <= y < y + height <= gray.shape[0]
            if not in_frame:
                raise ValueError("Brush reference box is outside the initial image")
            template = gray[y:y + height, x:x + width].copy()
            if template.std() < 1:
                raise ValueError("Brush reference has insufficient image contrast")
        if first_close is None and row["targets"] is not None:
            if row["targets"]["left_ee_joint_state"][0] <= 0.30:
                first_close = index
        if first_close is None or first_confirmation is not None:
            continue
        left, top = max(0, x - 16), max(0, y - 16)
        region = gray[top:y + height + 16, left:x + width + 16]
        matches = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
        _, correlation, _, offset = cv2.minMaxLoc(matches)
        count = count + 1 if correlation >= 0.90 else 0
        if count == 5:
            first_confirmation = {
                "step": index,
                "window_start": index - 4,
                "last_correlation": correlation,
                "last_xy": [left + offset[0], top + offset[1]],
            }
    if not rows or capture.read()[0]:
        raise ValueError("Video and trajectory have different lengths")
    return {
        "initial_brush_roi_xywh": [x, y, width, height],
        "first_close_command": first_close,
        "brush_visible_near_pickup_site_after_close": first_confirmation,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--roi", nargs=4, type=int, required=True, metavar=("X", "Y", "W", "H"))
    args = parser.parse_args()
    print(json.dumps(review(args.archive, args.roi), indent=2))
