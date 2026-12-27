"""Opt-in single-frame RGB checks for Route 4. No actions, tracks or SAM inputs.

Boxes are normalized (cx, cy, w, h, original YOLO confidence). Pass a DayVision
detector and a VerifiedPrey instance. The second pass is for acquisition only.
"""
from typing import NamedTuple, Tuple

import cv2
import numpy as np

from mc_rl.prey_guard import wolf_like


Box = Tuple[float, float, float, float, float]
# Source, x and y offset, and native side.
VIEWS = (('full', 0, 0, 512), ('center', 128, 128, 256),
         ('detail', 176, 176, 160), ('left', 0, 128, 256), ('right', 256, 128, 256))


class Proposal(NamedTuple):
    source: str
    box: Box
    verification: float
    wolf: bool


class Decision(NamedTuple):
    proposal: Proposal
    reason: str
    keep: bool


def _validate(rgb):
    if not isinstance(rgb, np.ndarray) or rgb.shape != (512, 512, 3) or rgb.dtype != np.uint8:
        raise ValueError('Expected native 512x512 uint8 RGB')


def _edges(box):
    x, y, w, h = box[:4]
    return x-w/2, y-h/2, x+w/2, y+h/2


def _patch(rgb, box):
    l, t, r, b = np.clip(np.rint(np.asarray(_edges(box))*512), 0, 512).astype(int)
    return rgb[t:b, l:r]


def _intersection(a, b):
    l, t, r, u = _edges(a)
    x, y, w, h = _edges(b)
    return max(0., min(r, w)-max(x, l)) * max(0., min(u, h)-max(y, t))


def _duplicate(a, b):
    overlap = _intersection(a, b)
    s, t = a[2]*a[3], b[2]*b[3]
    return overlap >= .45*(s+t-overlap) or overlap >= .78*min(s, t)


def prey_proposals(rgb, detector, verifier, *, extra=True):
    """Expose all crop sources and original scores before review or merging."""
    _validate(rgb)
    out = []
    for name, x, y, side in (VIEWS if extra else VIEWS[:2]):
        image = rgb if side == 512 else cv2.resize(
            rgb[y:y+side, x:x+side], (512, 512), interpolation=cv2.INTER_LINEAR)
        for u, v, w, h, score in detector.candidates(image, .045):
            box = ((x+side*u)/512, (y+side*v)/512, side*w/512, side*h/512, score)
            if min(box[2:4]) < .008:
                continue
            out.append(Proposal(name, box, float(verifier.score(rgb, box)), wolf_like(rgb, box)))
    return tuple(out)


def _texture(patch):
    # Always inspect original RGB. Interpolation destroys palette repetition.
    r, g, b = patch.astype(np.int32).transpose(2, 0, 1)
    gray = (r == g) & (g == b)
    # Brown mushrooms have several flat shades on the cap, all with similar
    # chromaticity. Require the two-tone cap, not just some brown pixels.
    warm = (r >= 63) & (abs(4*g - 3*r) <= 5) & (abs(12*b - 7*r) <= 20)
    modes = np.bincount(r[warm], minlength=256)
    cap = (warm.mean() > .18 and np.count_nonzero(modes >= max(3, r.size*.035)) >= 2
           and gray.mean() < .12)
    # Repeated dark coat colors next to a neutral marking. Dirt and trunks
    # seldom have both features in one compact crop.
    brown = ((r >= 20) & (r <= 84) & (abs(100*g-78*r) <= 160) &
             (abs(100*b-57*r) <= 165))
    hist = np.bincount(r[brown]*256+g[brown], minlength=1)
    repeat = (hist.max() >= max(6, r.size*.055))
    markings = np.bincount(g[gray & (g >= 45) & (g < 184)], minlength=1)
    cow = brown.mean() > .18 and repeat and markings.max() >= max(3, .013*r.size)
    pink = ((r > 60) & (r-g > 24) & (abs(g-b) <= 12)).mean()
    # Giant stems have a warm, slightly yellow cast across the whole
    # surface. With a red cap in view require both stem and saturated red.
    stem = ((r > 65) & (r-g >= 1) & (r-g <= 6) & (g-b >= 4) & (g-b <= 12)).mean()
    red_cap = ((r > 75) & (r > 2.3*g) & (abs(b-g) < 6)).mean()
    cap = cap or stem > .44 or (stem > .03 and red_cap > .15)
    birch = ((r == g) & (g > 90) & (g-b >= 2) & (g-b <= 6)).mean() > .075
    # Avoid suppressing black wool, grass-obscured pigs or bright sheep.
    mid = gray & (g >= 50) & (g <= 109)
    shades = np.bincount(g[mid], minlength=256)
    stone = (mid.mean() >= .15 and np.count_nonzero(shades) >= 12
             and (gray & (g > 119)).mean() < .045 and pink < .025 and not cow)
    snow = (g > 111) & (g-r >= 4) & (g-r <= 22) & (abs(b-g) < 3)
    if snow.mean() > .06 and mid.mean() > .06 and pink < .025 and not cow:
        stone = True
    wool = ((gray & (g > 110)).mean() > .24 and (r > g+7).mean() > .025)
    return cap, cow, pink, birch, stone, wool


def _verdict(rgb, p, baseline):
    name, box, v, wolf = p
    confidence = box[4]
    if wolf:
        return 'wolf'
    if v < .35:
        return 'verifier'
    if baseline:
        return 'accept' if name in ('full', 'center') and confidence > .30 else 'outside'
    cap, cow, pink, birch, stone, wool = _texture(_patch(rgb, box))
    if cap:
        return 'mushroom'
    if stone:
        return 'stone'
    if birch and not cow and pink < .025 and box[2] < .9*box[3]:
        return 'birch'
    if name in ('full', 'center') and confidence > .30:
        return 'accept'
    # On interior crop boundaries require support from a wider view instead.
    _, x, y, side = next(c for c in VIEWS if c[0] == name)
    l, t, r, b = np.asarray(_edges(box))*512
    if ((x and l <= x+1) or (x+side < 512 and r >= x+side-1) or
            (y and t <= y+1) or (y+side < 512 and b >= y+side-1)):
        return 'crop_edge'
    if v >= .53 and cow and min(box[2:4])*512 >= 9:
        return 'coat'
    if confidence > .16 and v >= .47 and (wool or pink > .16):
        return 'animal'
    if confidence > .44 and v >= .54:
        return 'extra'
    return 'weak'


def review_prey(rgb, proposals, *, baseline=False):
    """Preserve surviving original boxes and rank supplemental boxes separately."""
    _validate(rgb)
    decisions = []
    kept = []
    def priority(p):
        original = p.source in ('full', 'center') and p.box[4] > .30
        return (not original, -p.box[4])

    for p in sorted(proposals, key=priority):
        reason = _verdict(rgb, p, baseline)
        accept = reason in ('accept', 'coat', 'animal', 'extra')
        if accept and any(_duplicate(p.box, prev) for prev in kept):
            reason, accept = 'duplicate', False
        if accept:
            kept.append(p.box)
        decisions.append(Decision(p, reason, accept))
    return tuple(decisions)


def field_prey(rgb, detector, verifier, *, extra=True):
    """Independent ranked candidate list. Low raw confidence is never raised."""
    proposals = prey_proposals(rgb, detector, verifier, extra=extra)
    return tuple(d.proposal for d in review_prey(rgb, proposals) if d.keep)
