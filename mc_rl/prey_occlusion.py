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
    if sky.mean() < .012 and snow.mean() < .05:
        return False
    neutral = (r == g) & (g == b)
    _, cow, pink, _, _, wool = _texture(patch)
    dark = neutral & (g >= 8) & (g < 45)
    if cow or pink >= .025 or dark.mean() > .15:
        return False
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
            if pattern == 'wool_legs' and _terrain(rgb[y:v, x:u]):
                continue
            if not wolf_like(rgb, box):
                yield Fragment(pattern, box, n, m)


def review_occlusion(rgb, proposals, *, fragments=True):
    """Reuse the five-view proposals. Neither a new model nor history is needed."""
    _validate(rgb)
    primary, terrain, hints = [], [], []
    for decision in review_prey(rgb, proposals):
        if decision.keep:
            p = decision.proposal
            (terrain if _terrain(_patch(rgb, p.box)) else primary).append(p)
    if fragments:
        ranked = sorted(_fragments(rgb), key=lambda f: -min(f.coat_pixels, 3*f.detail_pixels))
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
