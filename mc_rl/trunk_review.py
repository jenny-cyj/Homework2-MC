"""Opt-in trunk evidence from native 512px RGB, independent of navigation.

The colors refer to the course texture pack. An evidence value describes
pixel coverage, not a YOLO probability. Do not sort the two scores together.
"""
from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class TrunkCue:
    kind: str
    box: Tuple[int, int, int, int]
    coverage: float


def _channels(rgb):
    if rgb.shape != (512, 512, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected uncompressed 512x512 RGB uint8")
    return cv2.split(rgb.astype(np.int16))


def _components(mask, canopy, jungle):
    # Bridge interruptions in the bark. Use original pixels for verification.
    size = 5 if jungle else 3
    closed = cv2.morphologyEx(mask.astype('uint8'), cv2.MORPH_CLOSE,
                              np.ones((size, size), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    for i, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        if jungle:
            if w < 9 or h < 20 or h < 1.15*w or area < 140:
                continue
        elif min(w, h) < 5 or area < 32 or w > 2.25*h:
            continue
        crop = np.s_[y:y+h, x:x+w]
        support = mask[crop] & (labels[crop] == i)
        if jungle:
            # Jungle bark is horizontally striped even on a vertical trunk.
            # Discard a side branch by requiring coverage down each column.
            columns = np.flatnonzero(support.mean(0) >= .28)
            if len(columns) < max(7, .24*w):
                continue
            left, right = int(columns[0]), int(columns[-1])+1
            x, w = x+left, right-left
            support = support[:, left:right]
            if support.mean() < .32 or (support.mean(1) >= .14).mean() < .60:
                continue
        else:
            # A short dark fragment needs an overhanging crown. A brown
            # patch on the ground alone is insufficient.
            above = canopy[max(0, y-min(28, max(8, w))):y, x:x+w]
            if not above.size or above.mean() < .32 or support.mean() < .24:
                continue
            # A few short runs under the needles may connect to the side
            # of the exposed trunk. Prefer a contiguous vertical core.
            if w > h:
                dense = support.sum(0) >= .60*h
                bounds = np.flatnonzero(np.diff(np.r_[False, dense, False]))
                if bounds.size:
                    a, b = max(bounds.reshape(-1, 2), key=lambda pair: pair[1]-pair[0])
                    if b-a >= 4:
                        x, w = x+int(a), int(b-a)
                        support = support[:, a:b]
        yield TrunkCue("jungle" if jungle else "spruce", (x, y, x+w, y+h),
                       round(float(support.mean()), 4))


def trunk_cues(rgb):
    """Separate supplementary proposals, with pixel xyxy coordinates."""
    r, g, b = _channels(rgb)
    crown = (g > r) & (g > b)
    warm = (r >= 8) & (b*100 >= 14*r) & (b*100 <= 38*r)
    spruce = warm & (g*100 >= 45*r) & (g*100 <= 70*r)
    jungle = warm & (r >= 23) & (g*100 > 70*r) & (g*100 <= 91*r) & (b*100 >= 23*r)
    return list(_components(jungle, crown, True)) + list(_components(spruce, crown, False))


def unsupported_canopy(rgb, box):
    """Flag a YOLO box made mostly of foliage/sky with no bark support.

    Only a diagnostic flag. Review birch, unfamiliar textures and night
    scenes separately. This does not mutate the detector or its ranking.
    """
    l, t, r, b = (int(round(v)) for v in box[:4])
    if not (0 <= l < r <= 512 and 0 <= t < b <= 512):
        raise ValueError('Expected a valid pixel rectangle')
    red, green, blue = [a[t:b, l:r] for a in _channels(rgb)]
    bark = (red > green) & (green > blue) & (red >= 8) & (blue*100 < 62*red)
    leaves = (green > red) & (green > blue)
    sky = (blue > red+18) & (blue > green+8)
    black = (red == 0) & (green == 0) & (blue == 0)
    foliage = leaves | (black & (leaves.mean() >= .20))
    return bool(((foliage | sky).mean() >= .82 and bark.mean() < .005)
                or (sky.mean() >= .88 and bark.mean() < .03))
