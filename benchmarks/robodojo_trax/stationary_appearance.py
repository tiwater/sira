"""Check visible features at both ends of an object in a fixed simulator camera."""
import cv2
import numpy as np

from .object_registration import boxed_component


def compare(before, current, box):
    if before.shape != current.shape or before.dtype != np.uint8 or current.dtype != np.uint8:
        raise ValueError("Expected matched fixed-camera RGB observations")
    mask, center = boxed_component(before[:, :, ::-1], box, constrain_to_box=True)
    interior = cv2.erode(mask, np.ones((5, 5), np.uint8))
    support = np.argwhere(interior)[:, ::-1]
    if len(support) < 20:
        raise ValueError("Insufficient visible interior")
    values, axes = np.linalg.eigh(np.cov(support.T))
    if values[-1] < 2 * values[0]:
        raise ValueError("No distinct object axis")
    axis = axes[:, -1]
    extent = (support - center) @ axis
    keypoints = cv2.goodFeaturesToTrack(cv2.cvtColor(before, cv2.COLOR_RGB2GRAY), 40,
                                        .008, 3, mask=interior)
    counts = [0, 0]
    h, w = before.shape[:2]
    if keypoints is None:
        return dict(matches_by_end=counts, supported=False)
    for x, y in np.rint(keypoints[:, 0]).astype(int):
        position = (np.array([x, y]) - center) @ axis
        if abs(position) <= .2 * np.ptp(extent):
            continue
        u, v = np.rint(2 * center - [x, y]).astype(int)
        if not (2 <= u < w-2 and 2 <= v < h-2 and interior[v, u]):
            continue
        original = before[y-2:y+3, x-2:x+3].astype(float)
        opposite = before[v-2:v+3, u-2:u+3][::-1, ::-1].astype(float)
        observed = current[y-2:y+3, x-2:x+3].astype(float)
        error = np.abs(observed-original).mean()
        if error < 10 and np.abs(observed-opposite).mean() - error > 10:
            counts[int(position > 0)] += 1
    return dict(matches_by_end=counts, supported=min(counts) >= 3)
