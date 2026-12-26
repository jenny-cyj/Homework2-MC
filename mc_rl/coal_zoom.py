"""Stateless, optional RGB recheck for weak coal hints. No tracking or actions.

The existing observation (including raw detections) is returned unmodified.
Supplementary scores are detector scores on magnified pixels, not probabilities.
"""
from math import isfinite
from numbers import Real
from typing import NamedTuple, Tuple

import cv2
import numpy as np

from mc_rl.coal_scan import observe_with_far
from mc_rl.coal_vision import _overlay, detect_filtered


class ZoomCandidate(NamedTuple):
    source: str
    point: Tuple[int, int]
    box: Tuple[int, int, int, int]
    score: float
    scale: int


def _point(source, payload):
    if source in ('raw', 'none'):
        return None
    if source in ('far', 'natural'):
        key, count = 'point', 2
    elif source in ('edge', 'small', 'partial'):
        key, count = 'box', 4
    else:
        raise ValueError('Unknown observation source')
    if not isinstance(payload, dict) or key not in payload:
        raise ValueError('Expected a weak hint with ' + key)
    values = payload[key]
    if not isinstance(values, (tuple, list, np.ndarray)) or np.ndim(values) != 1 or len(values) != count:
        raise ValueError('Invalid hint coordinates')
    if not all(isinstance(v, Real) and isfinite(v) for v in values):
        raise ValueError('Expected finite coordinates')
    if key == 'point':
        x, y = values
        if not (0 <= x < 512 and 0 <= y < 512):
            raise ValueError('Hint point outside frame')
    else:
        l, t, r, b = map(float, values)
        if not (0 <= l < r <= 512 and 0 <= t < b <= 512):
            raise ValueError('Invalid hint rectangle')
        x, y = (l+r)/2, (t+b)/2
    return int(x), int(y)


def _central_cracks(rgb, x, y):
    """Veto a local review only: a break overlay is concentrated at the reticle.

    Dark crack pixels in native MineRL RGB are often even in all three
    channels. Allow mixed texture, but require many such pixels and an
    unquantized bright background. This is not an attack-state estimator.
    """
    if max(abs(x-256), abs(y-256)) > 48:
        return False
    patch = rgb[224:288, 224:288]
    green = patch[:, :, 1]
    mid = float(np.median(green))
    even = np.all((patch & 1) == 0, axis=2)
    dark = green < .62 * mid
    count = np.count_nonzero(even & dark)
    return (count >= 128 and 2 * count >= np.count_nonzero(dark)
            and np.mean(~even[green >= mid]) >= .15)


def review_hint(rgb, source, payload):
    """Recheck a SAME-frame observe_with_far result. Return zero or one extra box.

    Pixel xyxy, right/bottom exclusive. No prior pose or identity is required.
    Prefer the least magnification that works. Validate the hint against the
    native crack signature and require fresh texture at the proposed point.
    """
    if not isinstance(rgb, np.ndarray) or rgb.shape != (512, 512, 3) or rgb.dtype != np.uint8:
        raise ValueError('Expected native 512x512 uint8 RGB')
    point = _point(source, payload)
    if point is None:
        return ()
    x, y = point
    if _overlay(rgb, x, y, 32) or _central_cracks(rgb, x, y):
        return ()
    for scale in (2, 3, 4):
        width = 512 // scale
        x0 = max(0, min(512-width, x-width//2))
        y0 = max(0, min(512-width, y-width//2))
        crop = rgb[y0:y0+width, x0:x0+width]
        enlarged = cv2.resize(crop, (width*scale, width*scale), interpolation=cv2.INTER_NEAREST)
        if enlarged.shape[0] < 512:
            pad = 512 - enlarged.shape[0]
            enlarged = cv2.copyMakeBorder(enlarged, 0, pad, 0, pad, cv2.BORDER_REPLICATE)
        for _, (l, t, r, b), score in detect_filtered(enlarged):
            box = (x0+l//scale, y0+t//scale,
                   x0+min(width, (r+scale-1)//scale), y0+min(width, (b+scale-1)//scale))
            if box[0] <= x < box[2] and box[1] <= y < box[3]:
                return (ZoomCandidate(source, point, box, float(score), scale),)
    return ()


def observe_with_zoom(rgb):
    """Return ((source, payload), extras), keeping the original path separate."""
    observation = observe_with_far(rgb)
    return observation, review_hint(rgb, *observation)
