"""Diagnostic multi-box review for near-frontal coal faces in 512px RGB.

A caller supplies an independently captured, front-facing coal texture.
Scores are normalized correlations, not probabilities or raw detector scores.
Nothing here tracks identities, promotes hints or controls mining.
"""
from typing import NamedTuple, Tuple

import cv2
import numpy as np

from mc_rl.coal_vision import detect_filtered


class Face(NamedTuple):
    box: Tuple[int, int, int, int]
    correlation: float


def _dark(rgb):
    gray = rgb[:, :, 1]
    neutral = np.ptp(rgb, axis=2) <= 4
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    return (neutral & (gray < .65*background) & (background >= 18)).astype(np.float32)


def _overlap(a, b):
    l, t, r, z = a
    x, y, u, v = b
    inter = max(0, min(r, u)-max(l, x))*max(0, min(z, v)-max(t, y))
    return inter / min((r-l)*(z-t), (u-x)*(v-y))


class VeinReview:
    """Local recheck around a raw detection. Never substitute a weak cue."""
    def __init__(self, reference):
        if reference.shape != (48, 48, 3) or reference.dtype != np.uint8:
            raise ValueError('Expected one front-facing 48x48 uint8 RGB face')
        mask = _dark(reference)
        if not .04 < mask.mean() < .30:
            raise ValueError('Insufficient contrast or excessive dark area')
        self.templates = []
        for side in range(16, 58, 2):
            face = cv2.resize(mask, (side, side), interpolation=cv2.INTER_AREA)
            self.templates.append(cv2.GaussianBlur(face, (3, 3), .75))

    def candidates(self, rgb, *, limit=12, attacking=False):
        if attacking or limit <= 0:
            return []
        primary = detect_filtered(rgb)
        if not primary:
            return []
        l, t, r, b = primary[0][1]
        x0, y0 = max(0, l-128), max(0, t-128)
        crop = rgb[y0:b+128, x0:r+128]
        dots = cv2.GaussianBlur(_dark(crop), (3, 3), .75)
        integral = cv2.integral(dots, sdepth=cv2.CV_64F)
        peaks = []
        for template in self.templates:
            size = template.shape[0]
            score = cv2.matchTemplate(dots, template, cv2.TM_CCOEFF_NORMED)
            # On a flat patch normalized template scores can be unstable.
            mass = (integral[size:, size:] + integral[:-size, :-size]
                    - integral[:-size, size:] - integral[size:, :-size]) / size**2
            score[(mass < .04) | (mass > .30)] = 0
            maxima = cv2.dilate(score, np.ones((7, 7), np.uint8))
            ys, xs = np.where((score == maxima) & (score >= .75))
            for y, x in zip(ys.tolist(), xs.tolist()):
                u, v = x+x0, y+y0
                peaks.append(Face((u, v, u+size, v+size), round(float(score[y, x]), 5)))
        boxes = []
        for face in sorted(peaks, key=lambda f: -f.correlation):
            if all(_overlap(face.box, old.box) < .35 for old in boxes):
                boxes.append(face)
                if len(boxes) == limit:
                    break
        return boxes
