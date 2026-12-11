"""Check whether a visible container moved toward the demonstrated working region while held."""
import numpy as np


def evaluate(boxes, demonstrated_destinations):
    """Use same-camera XYXY detections at reset, closure, release and after withdrawal."""
    if len(boxes) != 4 or any(box is None for box in boxes) or len(demonstrated_destinations) < 2:
        return dict(decision="inspect", reason="Incomplete observed transport or destination")
    all_boxes = np.asarray([*boxes, *demonstrated_destinations], dtype=float)
    if all_boxes.ndim != 2 or all_boxes.shape[1] != 4:
        raise ValueError("Invalid detector geometry")
    sizes = all_boxes[:, 2:] - all_boxes[:, :2]
    if not np.isfinite(all_boxes).all() or np.any(sizes <= 0):
        raise ValueError("Invalid detector geometry")
    centers = (all_boxes[:, :2] + all_boxes[:, 2:]) / 2
    reset, closed, released, settled = centers[:4]
    goal = np.median(centers[4:], axis=0)
    width = np.median(sizes[4:, 0])
    approach = np.linalg.norm(closed-reset) / width
    carried = np.linalg.norm(released-closed) / width
    remaining = np.linalg.norm(settled-goal) / width
    progress = (np.linalg.norm(closed-goal) - np.linalg.norm(released-goal)) / width
    allowed = carried > approach and progress > 0 and remaining <= .5
    return dict(decision="continue" if allowed else "inspect", approach_widths=float(approach),
                carry_widths=float(carried), progress_widths=float(progress),
                destination_error_widths=float(remaining), target_px=goal.tolist())


def review_episode(observations, ticks, destinations, detector):
    """Review a native simulator observation archive at four specified control ticks."""
    from PIL import Image

    if len(ticks) != 4 or any(a >= b for a, b in zip(ticks, ticks[1:])) or ticks[0] < 0:
        raise ValueError("Expected four strictly increasing observation ticks")
    boxes = []
    for tick in ticks:
        with np.load(observations / f"{tick:06}.npz", allow_pickle=False) as obs:
            rgb = Image.fromarray(obs["cam_high"])
        hits = detector(rgb, ["box"])
        best = max(hits, key=lambda hit: hit["score"], default=None)
        boxes.append(best["box"] if best else None)
    return dict(ticks=list(ticks), boxes=boxes, review=evaluate(boxes, destinations))
