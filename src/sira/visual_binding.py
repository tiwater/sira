"""Owner-side continuity checks for stationary targets in calibrated, fixed RGB-D views."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class _Sample:
    pixel: tuple[int, int]
    rgb: np.ndarray
    depth: np.ndarray


class StationaryTargetBindings:
    """Retain semantic labels only while the current view supports their original samples."""

    def __init__(self, *, radius=4, color_tolerance=2, depth_tolerance_m=0.002):
        if not isinstance(radius, int) or radius < 1:
            raise ValueError("A positive pixel radius is required")
        if not (
            0 <= color_tolerance <= 255
            and np.isfinite(depth_tolerance_m)
            and depth_tolerance_m >= 0
        ):
            raise ValueError("Invalid RGB-D tolerances")
        self.radius = radius
        self.color_tolerance = color_tolerance
        self.depth_tolerance_m = depth_tolerance_m
        self.samples = {}
        self.view = None
        self.last_step = None
        self.issued = frozenset()
        self.invalidated = False

    def _patch(self, rgb, depth, pixel):
        u, v = pixel
        if (
            depth.ndim != 2
            or rgb.dtype != np.uint8
            or not np.issubdtype(depth.dtype, np.floating)
        ):
            return None
        h, w = depth.shape
        r = self.radius
        if rgb.shape != (h, w, 3) or not (r <= u < w - r and r <= v < h - r):
            return None
        area = np.s_[v - r : v + r + 1, u - r : u + r + 1]
        observed = depth[area]
        if not (np.isfinite(observed).all() and (observed > 0).all()):
            return None
        return rgb[area], observed

    def bind(self, view, step, rgb, depth, targets):
        """Atomically bind a fresh owner instance to unique, directly observed image points."""
        if self.invalidated or self.last_step is not None or not targets:
            return False
        samples = {}
        pixels = set()
        for label, pixel in targets:
            if not label or label in samples or pixel in pixels:
                return False
            patch = self._patch(rgb, depth, pixel)
            if patch is None:
                return False
            samples[label] = _Sample(pixel, patch[0].copy(), patch[1].copy())
            pixels.add(pixel)
        self.samples, self.view, self.last_step = samples, view, step
        return True

    def observe(self, view, step, rgb, depth, issued):
        """Return live pixels or an explicit reason to stop. A new scene needs a fresh binding."""
        if self.invalidated:
            return None, "binding_requires_reconciliation"
        if self.last_step is None or view != self.view or step < self.last_step:
            self.invalidated = True
            return None, "view_or_episode_changed"
        progress = frozenset(issued)
        if (
            len(progress) != len(issued)
            or not self.issued <= progress <= self.samples.keys()
            or (progress != self.issued and step == self.last_step)
        ):
            self.invalidated = True
            return None, "unrecognized_progress"
        self.last_step, self.issued = step, progress
        result = {}
        for label, sample in self.samples.items():
            if label in issued:
                continue
            patch = self._patch(rgb, depth, sample.pixel)
            if patch is None:
                self.invalidated = True
                return None, "target_not_observable"
            color_error = np.max(np.abs(patch[0].astype(float) - sample.rgb), axis=-1)
            depth_error = np.abs(patch[1] - sample.depth)
            agrees = (color_error <= self.color_tolerance) & (
                depth_error <= self.depth_tolerance_m
            )
            # Agreement at the point itself and over its neighborhood both matter.
            if not agrees[self.radius, self.radius] or np.mean(agrees) < 0.90:
                self.invalidated = True
                return None, "target_appearance_or_depth_changed"
            result[label] = sample.pixel
        return result, None
