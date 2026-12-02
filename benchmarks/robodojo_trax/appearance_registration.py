"""Locate a demonstrated image point in a new RGB view for recorded-data evaluation.

This perception experiment returns image coordinates. Robot poses, task outcomes
and the evaluation episode's future frames are unavailable to the matcher.
"""
import cv2
import numpy as np


def _features(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[:, :, 0] -= cv2.GaussianBlur(lab[:, :, 0], (0, 0), 4)
    lab[:, :, 1:] -= 128
    return lab


class AppearanceReference:
    def __init__(self, image, point):
        radius = 20
        x, y = np.rint(point).astype(int)
        h, w = image.shape[:2]
        if not (radius <= x < w - radius and radius <= y < h - radius):
            raise ValueError("Demonstrated point requires a complete reference patch")
        patch = _features(image)[y-radius:y+radius+1, x-radius:x+radius+1]
        yy, xx = np.mgrid[-radius:radius+1, -radius:radius+1]
        self.window = (xx**2 + yy**2 <= radius**2).astype(np.float32)
        self.templates = []
        self.radius = radius
        size = 2*radius + 1
        for angle in range(0, 360, 15):
            rotation = cv2.getRotationMatrix2D((radius, radius), angle, 1)
            template = cv2.warpAffine(patch, rotation, (size, size)) * self.window[:, :, None]
            energy = float(np.linalg.norm(template))
            if energy > 1e-6:
                self.templates.append((angle, template, energy))

    def locate(self, image):
        points = self.candidates(image, count=1)
        return points[0] if points else None

    def candidates(self, image, *, count=3):
        """Return distinct local maxima separated by one patch diameter."""
        features = _features(image)
        energy = cv2.matchTemplate(np.sum(features**2, axis=2), self.window, cv2.TM_CCORR)
        norm = np.sqrt(np.maximum(1e-6, energy))
        maxima = np.full(norm.shape, -np.inf, dtype=np.float32)
        orientations = np.zeros(norm.shape, dtype=np.int16)
        for angle, template, reference_norm in self.templates:
            dots = cv2.matchTemplate(features, template, cv2.TM_CCORR)
            scores = dots / (norm * reference_norm)
            # A nearly flat window has too little signal to normalize reliably.
            valid = norm >= 0.1 * reference_norm
            if not valid.any():
                continue
            scores[~valid] = -np.inf
            improved = scores > maxima
            maxima[improved] = scores[improved]
            orientations[improved] = angle
        points = []
        for _ in range(count):
            _, score, _, (x, y) = cv2.minMaxLoc(maxima)
            if not np.isfinite(score):
                break
            points.append(dict(score=score, pixel=[x+self.radius, y+self.radius],
                               angle=int(orientations[y, x])))
            cv2.circle(maxima, (x, y), 2*self.radius, -np.inf, -1)
        return points
