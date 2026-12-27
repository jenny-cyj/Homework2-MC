"""Optional RGB-only terrain veto and weak animal fragments for Route 4.

Use the original game pixels, before resizing, drawing or JPEG compression.
Primary proposals retain their original YOLO and verifier scores. Fragments
are uncalibrated search regions, never predictions for the controller.
"""
from typing import NamedTuple, Tuple

import cv2
import numpy as np

from mc_rl.field_review import (Proposal, _duplicate, _patch, _texture, _validate,
                                prey_proposals, review_prey)
from mc_rl.prey_guard import wolf_like


class Fragment(NamedTuple):
    pattern: str
    box: Tuple[float, float, float, float]  # normalized cx, cy, width, height
    coat_pixels: int
    detail_pixels: int


class OcclusionResult(NamedTuple):
    primary: Tuple[Proposal, ...]
    terrain: Tuple[Proposal, ...]
    hints: Tuple[Fragment, ...]


def _tan(r, g, b):
    return ((r >= 41) & (r < 175) & (r-g >= 6) & (g-b >= 4)
            & (abs(100*g-83*r) < 450) & (abs(100*b-70*r) < 550))


def _terrain(patch):
    """Look for sky or snow crossing a rock silhouette with no animal cues."""
    r, g, b = cv2.split(patch.astype(np.int16))
    sky = (b >= 185) & (b-r > 38) & (b-g > 22)
    snow = (g > 100) & (g-r >= 4) & (g-r <= 22) & (abs(b-g) < 3)
    neutral = (r == g) & (g == b)
    # Sunlit stone shifts to a brighter, narrow band. Require additional
    # terrain context, plus the absence of visible fur, feet and pink skin.
    band = neutral & (g >= 118) & (g <= 128)
    meadow = (g > r+4) & (g > b+4)
    shelf = (band.mean() > .08 and meadow.mean() > .12
             and (neutral & (g > 148)).mean() < .018
             and _tan(r, g, b).mean() < .014)
    if not shelf and sky.mean() < .012 and snow.mean() < .05:
        return False
    _, cow, pink, _, _, wool = _texture(patch)
    dark = neutral & (g >= 8) & (g < 45)
    if cow or pink >= .025 or dark.mean() > .15:
        return False
    if shelf and dark.mean() < .02:
        return True
    if snow.mean() >= .05:
        # Snow shelves have blue highlights and dirt below. Require a separate
        # neutral body and a warm patch before treating this as white wool.
        body = neutral & (g >= 45) & (g < 234)
        if body.mean() < .25 or _tan(r, g, b).mean() < .025:
            return True
    if wool or (neutral & (g < 45)).mean() > .03:
        return False
    stone = neutral & (g >= 45) & (g < 110)
    return stone.mean() > .36 or (neutral & (g > 109)).mean() < .035


def _components(pattern, coat, detail, r, g):
    # Accept a second color only within three pixels of a coat pixel.
    nearby = cv2.dilate(coat.astype(np.uint8), np.ones((7, 7), np.uint8))
    detail = detail & (nearby != 0)
    joined = cv2.dilate((coat | detail).astype(np.uint8), np.ones((4, 4), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    for index, (x, y, w, h, size) in enumerate(stats.tolist()[1:], 1):
        if size < 67 or w < 8 or h < 6 or max(w, h) > 126 or w > 5*h or h > 4*w:
            continue
        region = np.s_[y:y+h, x:x+w]
        member = labels[region] == index
        a, b = coat[region] & member, detail[region] & member
        n, m = int(a.sum()), int(b.sum())
        tiny_coat = pattern == 'brown_markings' and w*h <= 400 and n >= .22*w*h
        if n < max(14, .095*w*h) or m < (2 if tiny_coat else max(4, .018*w*h)):
            continue
        counts = np.bincount(r[region][a], minlength=256)
        second, first = np.partition(counts, -2)[-2:]
        if second < 2:
            continue
        if pattern == 'brown_markings':
            if first < max(6, .115*n) or second < max(3, .05*n):
                continue
            if np.bincount(g[region][b]).max() < (2 if tiny_coat else max(3, .01*w*h)):
                continue
        else:
            if m < 7 or first < max(4, .048*n):
                continue
            # The tan patch must lie below the wool, even for a narrow slit.
            if np.nonzero(b)[0].mean() <= np.nonzero(a)[0].mean() + .08*h:
                continue
        yield (x, y, x+w, y+h, n, m)


def _join_legs(parts):
    """Combine at most two adjacent, vertically aligned wool/leg fragments."""
    pending = sorted(parts)
    while pending:
        x, y, u, v, n, m = pending.pop(0)
        for i, (l, t, right, bottom, a, b) in enumerate(pending):
            height = max(v, bottom) - min(y, t)
            if (0 < l-u < 1.1*min(v-y, bottom-t)
                    and height < 1.6*max(v-y, bottom-t) and right-x < 5*height):
                pending.pop(i)
                yield x, min(y, t), right, max(v, bottom), n+a, m+b
                break
        else:
            yield x, y, u, v, n, m


def _slits(r, g, b, wool, tan, brown):
    """Look immediately under foliage for slivers too small for dilation."""
    canopy = (g < 79) & (g > r+3) & (g > b+3)
    nearby = tan & (cv2.dilate(wool.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    dark = (r == g) & (g == b) & (g >= 10) & (g <= 40)
    for pattern, mask, coat, detail in (
            ('slit_wool', wool | nearby, wool, nearby),
            ('slit_brown', brown & (r <= 61), brown, dark)):
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        for i, (x, y, w, h, size) in enumerate(stats.tolist()[1:], 1):
            if size < 10 or not (4 <= w <= 46 and 2 <= h <= 29 and h <= 2*w):
                continue
            if y < 4 or canopy[max(0, y-6):y, x:x+w].mean() < .23:
                continue
            region = np.s_[y:y+h, x:x+w]
            member = labels[region] == i
            a = coat[region] & member
            c = detail[region]
            n, m = int(a.sum()), int(c.sum())
            if pattern == 'slit_wool':
                if n < 4 or m < max(5, .11*w*h) or n+m < .35*w*h or h > 12 or w < 1.2*h:
                    continue
                if np.nonzero(c)[0].mean() < np.nonzero(a)[0].mean() - .3:
                    continue
            elif (n < max(26, .43*w*h) or m < .02*w*h
                  or np.count_nonzero(np.bincount(r[region][a]) >= 3) < 3):
                continue
            l, t, u, v = max(x-1, 0), y-1, min(x+w+1, 512), min(y+h+1, 512)
            box = ((l+u)/1024, (t+v)/1024, (u-l)/512, (v-t)/512)
            yield Fragment(pattern, box, n, m)


def _leg_pairs(r, g, b, tan):
    """Two exposed legs can be the only visible parts under a leaf block."""
    skin = tan & (r >= 60)
    groups = cv2.dilate(skin.astype(np.uint8), np.ones((3, 9), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(groups)
    for i, (x, y, w, h, size) in enumerate(stats.tolist()[1:], 1):
        if size < 64 or y < 5 or not (16 <= w <= 82 and 5 <= h <= 23 and w >= 1.7*h):
            continue
        l, u = x+3, x+w-3
        region = np.s_[y:y+h, l:u]
        mask = skin[region] & (labels[region] == i)
        values = r[region][mask]
        if len(values) < max(20, .18*(u-l)*h) or np.ptp(values) < 22:
            continue
        if np.count_nonzero(values >= 118) < 4 or np.count_nonzero(values < 105) < 5:
            continue
        # Require distinct supports in both outer thirds and foliage above.
        side = (u-l)//3
        if min(mask[:, :side].sum(), mask[:, -side:].sum()) < 4:
            continue
        top = np.s_[y-5:y, l:u]
        if ((g[top] < 78) & (g[top] > r[top]+3) & (g[top] > b[top]+3)).mean() < .35:
            continue
        box = ((l+u)/1024, (2*y+h)/1024, (u-l)/512, h/512)
        yield Fragment('paired_legs', box, 0, int(len(values)))


def _fragments(rgb):
    r, g, b = cv2.split(rgb.astype(np.int16))
    gray = (r == g) & (g == b)
    markings = gray & (g >= 43) & (g < 184)
    wool = gray & (g >= 98) & (g < 234)
    tan = _tan(r, g, b)
    brown = ((r >= 18) & (r <= 78) & (abs(100*g-78*r) <= 160)
             & (abs(100*b-57*r) <= 165))
    for pattern, coat, detail in (('brown_markings', brown, markings),
                                  ('wool_legs', wool, tan)):
        parts = _components(pattern, coat, detail, r, g)
        if pattern == 'wool_legs':
            parts = _join_legs(parts)
        for x, y, u, v, n, m in parts:
            box = ((x+u)/1024, (y+v)/1024, (u-x)/512, (v-y)/512)
            if pattern == 'brown_markings' and n < .18*(u-x)*(v-y):
                # Thin brown flecks on a large dirt face repeatedly mimic a cow.
                a, d, e = r[y:v, x:u], g[y:v, x:u], b[y:v, x:u]
                dirt = (a > 29) & (abs(100*d-70*a) < 220) & (abs(100*e-48*a) < 250)
                if dirt.mean() > .35:
                    continue
            if pattern == 'wool_legs' and _terrain(rgb[y:v, x:u]):
                continue
            if not wolf_like(rgb, box):
                yield Fragment(pattern, box, n, m)
    for f in _slits(r, g, b, wool, tan, brown):
        if not wolf_like(rgb, f.box) and not _terrain(_patch(rgb, f.box)):
            yield f
    for f in _leg_pairs(r, g, b, tan):
        if not wolf_like(rgb, f.box) and not _terrain(_patch(rgb, f.box)):
            yield f


def review_occlusion(rgb, proposals, *, fragments=True):
    """Reuse the five-view proposals. Neither a new model nor history is needed."""
    _validate(rgb)
    primary, terrain, hints = [], [], []
    for decision in review_prey(rgb, proposals):
        if decision.keep:
            p = decision.proposal
            (terrain if _terrain(_patch(rgb, p.box)) else primary).append(p)
    if fragments:
        ranked = sorted(_fragments(rgb), key=lambda f: (
            f.pattern.startswith('slit'), -min(f.coat_pixels, 3*f.detail_pixels)))
        for f in ranked:
            box = f.box
            # A clipped primary can be a small fraction of a wider fragment.
            if any(_duplicate(box, p.box) and box[2]*box[3] < 2*p.box[2]*p.box[3]
                   for p in primary) or any(_duplicate(box, h.box) for h in hints):
                continue
            hints.append(f)
            if len(hints) == 2:
                break
    return OcclusionResult(tuple(primary), tuple(terrain), tuple(hints))


def observe_occlusion(rgb, detector, verifier, *, fragments=True):
    """Run one opt-in observation on a native 512x512 RGB frame."""
    return review_occlusion(rgb, prey_proposals(rgb, detector, verifier), fragments=fragments)
