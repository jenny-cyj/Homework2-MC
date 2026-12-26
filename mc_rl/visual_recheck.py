"""Offline checks for a stationary 512x512 MineRL camera with a 130 degree FoV.

Callers supply observations and verify that the viewpoint has not translated.
No controller state, waypoint, action, persistence or detector threshold changes.
"""
from dataclasses import dataclass
import math

import numpy as np


FOCAL = 256 / math.tan(math.radians(65))


def ray(box, yaw, pitch):
    """World direction through the midpoint of a pixel xyxy box."""
    l, t, r, b = box[:4]
    x, y = ((l + r) / 2 - 256) / FOCAL, (256 - (t + b) / 2) / FOCAL
    a, e = math.radians(yaw), math.radians(-pitch)
    ca, sa, ce, se = math.cos(a), math.sin(a), math.cos(e), math.sin(e)
    v = np.array((x*ca - y*sa*se + sa*ce, y*ce + se, -x*sa - y*ca*se + ca*ce))
    return v / np.linalg.norm(v)


def angle_deg(first, second):
    return math.degrees(math.acos(float(np.clip(first @ second, -1, 1))))


@dataclass
class Observation:
    tick: int
    kind: str
    direction: np.ndarray
    color: np.ndarray


def describe(tick, kind, rgb, box, yaw, pitch):
    """Encode a fresh detection. Ignore border pixels to limit background color."""
    if rgb.shape != (512, 512, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected 512x512 RGB uint8")
    l, t, r, b = box[:4]
    if not (0 <= l < r <= 512 and 0 <= t < b <= 512):
        raise ValueError("Invalid pixel box")
    dx, dy = .2 * (r-l), .15 * (b-t)
    patch = rgb[int(t+dy):math.ceil(b-dy), int(l+dx):math.ceil(r-dx)]
    color = np.percentile(patch.reshape(-1, 3), [25, 50, 75], axis=0)
    return Observation(tick, kind, ray(box, yaw, pitch), color)


def hint_error_deg(anchor, point, yaw, pitch, tick, *, stationary, max_gap=60):
    """Angular error of a weak cue for diagnostics only. Never confirms a target."""
    if point is None or not stationary or not 0 < tick - anchor.tick <= max_gap:
        return None
    x, y = point
    if not (0 <= x < 512 and 0 <= y < 512):
        return None
    return angle_deg(anchor.direction, ray((x, y, x, y), yaw, pitch))


def reassociate(anchor, candidates, tick, *, stationary, max_gap=60):
    """Index of a fresh compatible detection, or None if missing or ambiguous.

    The caller owns the anchor. Ticks are Minecraft ticks. Do not pass weak
    cues as detections. Empty frames never return stale predictions.
    """
    if not stationary or not 0 < tick - anchor.tick <= max_gap:
        return None
    matches = []
    for index, item in enumerate(candidates):
        if item.tick != tick or item.kind != anchor.kind:
            continue
        angle = angle_deg(anchor.direction, item.direction)
        color = float(np.mean(np.abs(item.color - anchor.color)))
        if angle <= 9 and color <= 32:
            matches.append((angle / 9 + color / 32, index))
    matches.sort()
    if not matches or (len(matches) > 1 and matches[1][0] - matches[0][0] < .20):
        return None
    return matches[0][1]
