"""Additional wool veto on individual trunk proposals. Does not select actions."""
import numpy as np

from mc_rl.field_review import _intersection, _patch, _validate


def pale_compact(rgb, box):
    """Offline reference for the documented P6 central 76% check."""
    _validate(rgb)
    x, y, w, h = box[:4]
    if min(w, h)*512 < 30 or not .48 <= w/h <= 1.75:
        return False
    patch = _patch(rgb, (x, y, .76*w, .76*h))
    if not patch.size:
        return False
    g = patch[:, :, 1]
    return bool(((g > 110) & (np.ptp(patch, axis=2) <= 3)).mean() > .78 and
                (g < 70).mean() < .06)


def wool_overlap(rgb, trunk, prey_boxes):
    """Veto a narrow or partially shaded wool patch with local animal support.

    All boxes are normalized cx, cy, w, h, score from the SAME image.
    Call after the existing trunk filters. Supply reviewed prey boxes, never
    a previous lock, predicted location or whole-frame animal flag.
    """
    _validate(rgb)
    x, y, w, h = trunk[:4]
    if min(w, h)*512 < 10 or not .22 <= w/h <= 2:
        return False
    if not any(p[4] >= .42 and _intersection(trunk, p) >= .61*w*h
               and p[2]*p[3] <= 5*w*h for p in prey_boxes):
        return False
    patch = _patch(rgb, (x, y, .82*w, .82*h))
    if not patch.size:
        return False
    r, g, b = patch.astype(np.int16).transpose(2, 0, 1)
    wool = (r == g) & (g == b) & (g > 105)
    bark = (r == g) & (g-b >= 2) & (g-b <= 6) & (g > 90)
    return bool(wool.mean() >= .40 and bark.mean() < .05)
