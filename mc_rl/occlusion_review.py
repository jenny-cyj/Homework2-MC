"""Optional visual evidence on uncompressed MineRL RGB. No control or memory.

The caller owns an episode's last raw observation and any pre-attack frame.
Never refresh an anchor from a zoom result. Start over after translation.
"""
from dataclasses import dataclass
import math
from typing import Optional

import cv2
import numpy as np

from mc_rl.coal_scan import observe
from mc_rl.coal_vision import detect_filtered
from mc_rl.visual_recheck import Observation, describe, hint_error_deg, reassociate


def _validate(rgb):
    if rgb.shape != (512, 512, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected 512x512 uint8 RGB")


def _variation(pixels, mask, axis):
    # Do not count a grass or dirt boundary as bark texture.
    pairs = ~np.diff(mask, axis=axis) & np.take(mask, range(mask.shape[axis]-1), axis=axis)
    if not pairs.any():
        return 0.
    return float(np.abs(np.diff(pixels, axis=axis)[pairs]).mean())


def oak_proposals(rgb):
    """Secondary xyxy regions for partial oak. Keep separate from YOLO scores."""
    _validate(rgb)
    r, g, b = cv2.split(rgb.astype(np.int16))
    # Oak bark retains its channel ratios in shadow. Dirt is redder.
    mask = ((r >= 18) & (r <= 155) & (g*100 >= r*75) & (g*100 <= r*84)
            & (b*100 >= r*41) & (b*100 <= r*56))
    clean = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(clean)
    regions = []
    for i, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        if min(w, h) < 12 or area < 220 or w > 2*h or area < .40*w*h:
            continue
        crop = np.s_[y:y+h, x:x+w]
        active = (labels[crop] == i) & mask[crop]
        p = r[crop]
        if active.mean() < .39 or p[active].std() < 8:
            continue
        dx = _variation(p, active, 1)
        dy = _variation(p, active, 0)
        if dx < 3 or dx < 1.25*dy:
            continue
        regions.append((area, (x, y, x+w, y+h)))
    return [box for _, box in sorted(regions, reverse=True)]


@dataclass(frozen=True)
class CoalReview:
    source: str
    detections: tuple
    anchor: Optional[Observation] = None
    error_deg: Optional[float] = None


def likely_overlay(rgb, before, box):
    """Flag new dark marks on a previously plain block while breaking it.

    Use only during uninterrupted attack with the exact same view. A broken
    block can expose a new surface, so this status is temporary uncertainty.
    """
    _validate(rgb)
    _validate(before)
    l, t, r, b = box
    if math.hypot((l+r)/2-256, (t+b)/2-256) > 112:
        return False
    old = before[t:b, l:r]
    new = rgb[t:b, l:r]
    neutral = (np.ptp(old, axis=2) <= 4) & (np.ptp(new, axis=2) <= 4)
    if neutral.mean() < .60:
        return False
    a = old[:, :, 1][neutral]
    z = new[:, :, 1][neutral]
    # If coal flecks were already visible, retain the current detection.
    # Use the same 5% minimum coverage on both sides of the comparison.
    if np.mean(a < .65*np.median(a)) >= .05:
        return False
    return np.mean((z < .70*a) & (z < .65*np.median(z))) >= .05


def _zoom(rgb, point):
    x, y = point
    left, top = np.clip(np.rint([x-128, y-128]).astype(int), 0, 256)
    crop = rgb[top:top+256, left:left+256]
    enlarged = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_NEAREST)
    for kind, (l, t, r, b), score in detect_filtered(enlarged):
        box = (int(left+l//2), int(top+t//2), int(left+(r+1)//2), int(top+(b+1)//2))
        if box[0] <= x < box[2] and box[1] <= y < box[3]:
            return kind, box, score


def review_coal(rgb, tick, yaw, pitch, *, anchor=None, stationary=False,
                attacking=False, before=None):
    """Return independent raw boxes or a fresh, verified short-gap zoom box.

    Pass before only if camera position and orientation match the pre-hit
    frame. Do not keep a pre-hit frame across attacks. Non-raw results are
    separate review signals, never new anchors or mining commands.
    """
    _validate(rgb)
    can_zoom = (not attacking and stationary and anchor is not None
                and anchor.kind == "coal" and 0 < tick-anchor.tick <= 32)
    if can_zoom:
        source, payload = observe(rgb)
    else:
        payload = detect_filtered(rgb)
        source = "raw" if payload else "none"
    if source == "raw":
        box = payload[0][1]
        if attacking and before is not None and likely_overlay(rgb, before, box):
            return CoalReview("attack_change", ())
        obs = describe(tick, "coal", rgb, box, yaw, pitch)
        return CoalReview("raw", tuple(payload), None if attacking else obs)

    # No zoom for a moving camera, absent cue, or damage overlay.
    if source != "natural":
        return CoalReview(source, ())
    point = payload["point"]
    error = hint_error_deg(anchor, point, yaw, pitch, tick, stationary=True, max_gap=32)
    if error is not None and error <= 7:
        fresh = _zoom(rgb, point)
        if fresh:
            obs = describe(tick, "coal", rgb, fresh[1], yaw, pitch)
            if reassociate(anchor, [obs], tick, stationary=True, max_gap=32) == 0:
                return CoalReview("zoom", (fresh,), error_deg=error)
    return CoalReview(source, (), error_deg=error)
