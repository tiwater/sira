"""Screen apparent displacement of visible destination landmarks in simulator RGB."""
from itertools import combinations

import cv2
import numpy as np


class DestinationMotion:
    def __init__(self, centers, release_review, config):
        self.centers = np.array(centers, dtype=int)
        self.release_review = release_review
        if (any(type(config[k]) is not int or config[k] <= 0
                for k in ("radius", "template_radius", "persistence"))
                or any(not 0 < config[k] <= 1 for k in
                       ("minimum_match", "stationary_correlation", "minimum_peak_margin"))
                or any(not np.isfinite(config[k]) or config[k] <= 0 for k in
                       ("agreement_px", "minimum_separation_px", "motion_threshold_px"))):
            raise ValueError("Invalid destination motion profile")
        self.config = config
        self.reference = None
        self.displaced = 0

    def locate(self, image, center):
        cfg = self.config
        x, y = center
        radius, search = cfg["template_radius"], cfg["radius"]
        template = self.reference[y-radius:y+radius+1, x-radius:x+radius+1]
        if template.std() < 1.:
            return None
        pad = radius + search
        x0, y0 = max(0, x-pad), max(0, y-pad)
        window = image[y0:y+pad+1, x0:x+pad+1]
        response = cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED)
        u0, v0 = x-radius-x0, y-radius-y0
        _, peak, _, (u, v) = cv2.minMaxLoc(response)
        zero = response[v0, u0]
        if zero >= cfg["stationary_correlation"] and zero >= peak-.025:
            return np.zeros(2)
        response[max(0, v-6):v+7, max(0, u-6):u+7] = -1
        if peak >= cfg["minimum_match"] and peak-cv2.minMaxLoc(response)[1] >= cfg["minimum_peak_margin"]:
            return np.array([u-u0, v-v0])
        return None

    def review(self, tick, observation):
        im = np.asarray(observation.get("cam_high"))
        if im.ndim != 3 or im.shape[2] != 3 or im.dtype != np.uint8:
            return {"continue": False, "reason": "Missing RGB8 overhead observation"}
        image = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        radius = self.config["template_radius"]
        if self.reference is None:
            if (self.centers.ndim != 2 or self.centers.shape[1] != 2 or len(self.centers) < 2
                    or (self.centers < radius).any() or (self.centers+radius >= image.shape[::-1]).any()):
                return {"continue": False, "reason": "Invalid destination landmarks"}
            self.reference = image
            return {"continue": True, "reference_acquired": True}
        if image.shape != self.reference.shape:
            return {"continue": False, "reason": "Changed overhead camera dimensions"}
        offsets = [self.locate(image, center) for center in self.centers]
        votes = set()
        for i, j in combinations(range(len(offsets)), 2):
            a, b = offsets[i], offsets[j]
            if (a is None or b is None or np.linalg.norm(a-b) > self.config["agreement_px"]
                    or np.linalg.norm(self.centers[i]-self.centers[j]) < self.config["minimum_separation_px"]):
                continue
            moved = np.linalg.norm((a+b)/2) > self.config["motion_threshold_px"]
            votes.add("moved" if moved else "stationary")
        state = votes.pop() if len(votes) == 1 else "unresolved"
        self.displaced = self.displaced+1 if state == "moved" else 0
        admit = (self.displaced < self.config["persistence"]
                 and (tick != self.release_review or state == "stationary"))
        return {"continue": admit, "evidence": state, "consecutive_displaced": self.displaced}
