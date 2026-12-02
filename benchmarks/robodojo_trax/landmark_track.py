"""Track a reset landmark using object-supported bidirectional optical flow."""

import cv2
import numpy as np


class LandmarkTrack:
    def __init__(self, rgb, foreground, point):
        self.gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        self.corners = cv2.goodFeaturesToTrack(
            self.gray,
            maxCorners=100,
            qualityLevel=0.008,
            minDistance=3,
            mask=foreground.astype(np.uint8),
        )
        if self.corners is None or len(self.corners) < 6:
            raise ValueError("Insufficient object texture at reset")
        self.original = self.corners.copy()
        self.point = np.asarray(point, float)
        self.initial_count = len(self.corners)
        self.alive = True

    def update(self, rgb):
        if not self.alive:
            raise ValueError("Lost track requires a fresh observation and registration")
        # A failed update invalidates the chain, including an exception during flow.
        self.alive = False
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if gray.shape != self.gray.shape:
            raise ValueError("Camera dimensions changed")
        nxt, status, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.corners, None)
        if nxt is None:
            raise ValueError("No forward flow")
        prev, backwards, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, nxt, None)
        if prev is None:
            raise ValueError("No backward flow")
        ok = (
            (status.ravel() == 1)
            & (backwards.ravel() == 1)
            & (np.linalg.norm(self.corners[:, 0, :] - prev[:, 0, :], axis=1) < 1.5)
        )
        needed = max(6, int(np.ceil(0.2 * self.initial_count)))
        if np.count_nonzero(ok) < needed:
            raise ValueError("Insufficient consistent tracks")
        source, current = self.original[ok], nxt[ok]
        mat, mask = cv2.estimateAffinePartial2D(
            source, current, method=cv2.RANSAC, ransacReprojThreshold=2.0
        )
        if mat is None or mask is None:
            raise ValueError("Object transformation is unresolved")
        inliers = mask.ravel().astype(bool)
        if (
            np.count_nonzero(inliers) < needed
            or not 0.85 <= np.linalg.norm(mat[:, 0]) <= 1.15
        ):
            raise ValueError("Insufficient rigid support for the observed object")
        self.corners, self.original = current[inliers], source[inliers]
        result = mat @ np.r_[self.point, 1.0]
        self.gray = gray
        self.alive = True
        return dict(
            pixel=result.tolist(),
            inliers=len(self.corners),
            initial_features=self.initial_count,
        )
