"""Compare the intended pickup site with occupied and cleared training views.

The caller supplies a fixed camera, a demonstrated contact pixel, and two
unobstructed training views before and after pickup. Results describe image
resemblance at that site. They do not verify contact or authorize motion.
"""

import cv2
import numpy as np


class PickupEvidence:
    def __init__(self, before, after, pixel, radius=24):
        if before.shape != after.shape or before.ndim != 3 or before.shape[2] != 3:
            raise ValueError("Expected a pair of RGB views with matching geometry")
        self.shape = before.shape
        x, y = np.rint(pixel).astype(int)
        h, w = before.shape[:2]
        if not (radius <= x < w - radius and radius <= y < h - radius):
            raise ValueError("Training contact falls outside the complete patch")
        self.region = np.s_[y - radius : y + radius + 1, x - radius : x + radius + 1]
        a, b = [self._lab(im) for im in (before, after)]
        distance = np.linalg.norm(a - b, axis=2)
        mask = (distance >= 15).astype(np.uint8)
        _, components = cv2.connectedComponents(mask)
        label = components[radius, radius]
        if label == 0 or np.count_nonzero(components == label) < 20:
            raise ValueError("No distinct changed region at the demonstrated contact")
        self.support = components == label
        self.occupied = a[self.support]
        self.cleared = b[self.support]
        self.contrast = float(np.median(distance[self.support]))

    def _lab(self, rgb):
        if rgb.shape != self.shape or rgb.dtype != np.uint8:
            raise ValueError("Expected uint8 RGB with the reference camera geometry")
        return cv2.cvtColor(rgb[self.region], cv2.COLOR_RGB2LAB).astype(float)

    def compare(self, rgb):
        values = self._lab(rgb)[self.support]
        occupied, cleared = [
            float(np.median(np.linalg.norm(values - ref, axis=1))) / self.contrast
            for ref in (self.occupied, self.cleared)
        ]
        state = "unresolved"
        if min(occupied, cleared) <= 0.5 and abs(occupied - cleared) >= 0.3:
            state = "resembles_occupied" if occupied < cleared else "resembles_cleared"
        return dict(
            state=state,
            occupied_distance=occupied,
            cleared_distance=cleared,
            compared_pixels=int(self.support.sum()),
        )
