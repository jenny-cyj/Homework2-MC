"""Reject detections with a large fraction of the warm-grey wolf fur texture."""
import numpy as np


def wolf_like(pov, box):
    """Heuristic calibrated on raw RGB, before any JPEG compression."""
    u, v, w, h = box[:4]
    height, width = pov.shape[:2]
    x0, x1 = np.clip(np.rint([(u-w/2)*width, (u+w/2)*width]).astype(int), 0, width)
    y0, y1 = np.clip(np.rint([(v-h/2)*height, (v+h/2)*height]).astype(int), 0, height)
    patch = pov[y0:y1,x0:x1]
    if not patch.size:
        return False
    r, g, b = patch.reshape(-1,3).astype(np.int16).T
    fur = (g > 55) & (r-g >= 1) & (r-g <= 9) & (abs(b-g) <= 2)
    return bool(fur.mean() >= .12)


class GuardedPrey:
    def __init__(self, detector):
        self.detector = detector
        self.rejected = 0

    def candidates(self, pov, threshold):
        boxes = self.detector.candidates(pov, threshold)
        accepted = [box for box in boxes if not wolf_like(pov, box)]
        self.rejected += len(boxes) - len(accepted)
        return accepted
