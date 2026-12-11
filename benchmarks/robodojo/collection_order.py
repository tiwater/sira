"""Read-only skill selection from visible destination and object masks."""
import numpy as np

from .projected_enclosure import projected_overlap


def select_collection_step(outline, footprints, expected_count, edge, *, skills_available):
    """Select a subgoal for the supplied object set; the host owns execution."""
    def unknown(reason):
        return dict(step="inspect", reason=reason)

    if outline is None or expected_count < 1 or len(footprints) != expected_count:
        return unknown("Incomplete visible object set or destination")
    occupied = np.zeros_like(outline, dtype=bool)
    outside = []
    for index, footprint in enumerate(footprints):
        footprint = np.asarray(footprint, dtype=bool)
        if footprint.shape != occupied.shape:
            return unknown("Inconsistent mask geometry")
        if np.any(occupied & footprint):
            return unknown("Object footprints overlap")
        occupied |= footprint
        count = projected_overlap(outline, footprint)
        if count is None or 0 < count["enclosed_pixels"] < count["pixels"]:
            return unknown("Empty or partially enclosed footprint")
        if count["enclosed_pixels"] == 0:
            outside.append((index, np.column_stack(np.nonzero(footprint))[:, ::-1]))
    if not outside:
        return dict(step="verify", enclosed=expected_count)
    if edge is None:
        return unknown("Opening could not be registered")
    edge = np.asarray(edge, dtype=float)
    if edge.shape != (2, 2) or not np.isfinite(edge).all():
        return unknown("Invalid opening geometry")
    axis = edge[1]-edge[0]
    length = np.linalg.norm(axis)
    if length < 1:
        return unknown("Degenerate opening")
    tangent = axis/length
    normal = np.array([tangent[1], -tangent[0]])
    ready, far = [], []
    for index, pixels in outside:
        xy = pixels.mean(axis=0)
        delta = xy-edge[0]
        along = delta @ tangent
        distance = delta @ normal
        width = np.ptp(pixels @ normal)+1
        if distance <= 0:
            return unknown("Outside footprint behind the visible opening")
        nearest = edge[0]+np.clip(along, 0, length)*tangent
        record = (float(np.linalg.norm(xy-nearest)), index, xy.tolist())
        if 0 <= along <= length and distance <= width:
            ready.append(record)
        else:
            far.append(record)
    if len(ready) > 1:
        return unknown("Multiple objects occupy the finishing region")
    step = "finish" if ready else "stage"
    if step not in skills_available:
        return unknown("Required skill is unavailable in the current phase")
    _, index, center = min(ready or far)
    return dict(step=step, object_index=index, center_px=center,
                enclosed=expected_count-len(outside))


def confirm_edge(outline, previous, radius=4):
    """Reobserve a nearly stationary edge against a current mask at distributed points."""
    if outline is None:
        return None
    previous = np.asarray(previous, dtype=float)
    if previous.shape != (2, 2) or not np.isfinite(previous).all() or radius < 1:
        return None
    span = previous[1]-previous[0]
    length = np.linalg.norm(span)
    if length < 4*radius:
        return None
    tangent = span/length
    normal = np.array([tangent[1], -tangent[0]])
    shifts, fractions = [], []
    for u in np.linspace(.05, .95, 19):
        line = previous[0]+u*span
        points = np.rint(line+np.arange(-radius, radius+1)[:, None]*normal).astype(int)
        x, y = points.T
        if min(x)<0 or min(y)<0 or max(x)>=outline.shape[1] or max(y)>=outline.shape[0]:
            continue
        samples = outline[y, x].astype(int)
        borders = np.flatnonzero(np.diff(samples) == -1)
        if len(borders)==1 and samples[0] and not samples[-1]:
            shifts.append(float(borders[0]-radius)+.5)
            fractions.append(u)
    if len(fractions)<15 or min(fractions)>.15 or max(fractions)<.85:
        return None
    slope, offset = np.polyfit(fractions, shifts, 1)
    residual = np.abs(np.asarray(shifts) - (slope*np.asarray(fractions)+offset))
    if np.max(residual)>2 or max(abs(offset), abs(slope+offset))>radius:
        return None
    return previous+np.array([offset, slope+offset])[:, None]*normal
