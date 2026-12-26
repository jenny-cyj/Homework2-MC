"""Optional single-frame distant coal proposals from native 512px MineRL RGB.

No tracking, action or modification of the original observation. Scores rank
texture evidence within this module only. A local check is still a weak cue.
"""
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple, Tuple

import cv2
import numpy as np

from mc_rl.coal_vision import _candidate, _from_candidate, _overlay
from mc_rl.coal_zoom import _central_cracks


class DistantHint(NamedTuple):
    point: Tuple[int, int]
    score: float


class DistantReview(NamedTuple):
    hint: DistantHint
    box: Tuple[int, int, int, int]
    texture_score: float
    gain: float


def _validate(rgb):
    if not isinstance(rgb, np.ndarray) or rgb.shape != (512, 512, 3) or rgb.dtype != np.uint8:
        raise ValueError('Expected native 512x512 uint8 RGB')


def _sum(mask, side):
    return cv2.boxFilter(mask, cv2.CV_32F, (side, side), normalize=False)


def _maxima(scores, minimum, limit):
    peaks = cv2.dilate(scores, np.ones((9, 9), np.uint8))
    local = (scores >= minimum) & (scores == peaks)
    centers = cv2.connectedComponentsWithStats(local.astype(np.uint8))[3]
    xy = centers[1:].round().astype(int)
    x, y = xy.T
    return xy[np.argsort(-scores[y, x])[:limit]]


def _proposals(rgb):
    """Find compact valleys at multiple contrasts, including faded mip levels."""
    r, g, b = cv2.split(rgb)
    spread = cv2.subtract(cv2.max(cv2.max(r, g), b), cv2.min(cv2.min(r, g), b))
    neutral = (spread <= 4).astype(np.uint8)
    kernel = np.ones((5, 5), np.uint8)
    low = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, kernel)
    high = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, kernel)
    z = g.astype(np.float32)
    mean = cv2.blur(z, (7, 7))
    valid = (_sum(neutral, 9) >= 63) & (mean > 16) & (neutral > 0) & (z > .17 * mean)
    points = []
    for side, contrast, minimum in ((9, .08, 3), (13, .20, 4), (17, .32, 5)):
        mask = valid & (low > mean * contrast) & (z < (1 - .6 * contrast) * mean)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        small = stats[:, cv2.CC_STAT_AREA] <= side - 4
        small[0] = False
        bright = (high > mean * (contrast + .01)).astype(np.uint8)
        score = _sum(small[labels].astype(np.uint8), side) - .30 * _sum(bright, side)
        points.append(_maxima(score, minimum, 90))
        if side == 9:
            # A second ranking keeps faint flecks away from sharp ledge shadows.
            faint = valid & (low > .075 * mean) & (z < .95 * mean) & (z > .70 * mean)
            edge = (low > .27 * mean) | (high > .20 * mean)
            score = _sum(faint.astype(np.uint8), 9) - .6 * _sum(edge.astype(np.uint8), 9)
            points.append(_maxima(score, 4, 35))
    xy = np.vstack(points)
    xy = xy[(xy.min(1) >= 9) & (xy.max(1) < 503)]
    return xy, g, neutral, low, high


def _features(xy, g, neutral, low, high):
    """122 local features. Order matches the exported tree split indices."""
    x, y = xy.T
    columns = []
    for radius in (4, 8):
        offset = np.arange(-radius, radius + 1)
        region = np.s_[y[:, None, None] + offset[:, None], x[:, None, None] + offset]
        pixels = g[region].reshape(len(x), -1)
        mid = np.maximum(1, np.median(pixels, axis=1, keepdims=True).astype(np.float32))
        lo = low[region].reshape(pixels.shape) / mid
        hi = high[region].reshape(pixels.shape) / mid
        norm = pixels / mid
        pos, neg = np.maximum(0, norm - 1), np.maximum(0, 1 - norm)
        columns.extend([neutral[region].reshape(pixels.shape).mean(1), norm.std(1),
                        norm.min(1), norm.max(1)])
        stats = [(a.mean(1), a.std(1), a.max(1)) for a in (lo, hi, neg, pos)]
        for values in stats:
            columns.extend(values)
        for dark, bright in (stats[:2], stats[2:]):
            columns.extend(d / (b + e) for d, b, e in zip(dark, bright, (.01, .01, .02)))
        for threshold in (.08, .18, .34):
            dark = (lo >= threshold) & (neg >= threshold * .55)
            bright = (hi >= threshold) & (pos >= threshold * .55)
            nd, nb = dark.sum(1), bright.sum(1)
            dn, bn = (neg > threshold).sum(1), (pos > threshold).sum(1)
            # Dispersion along each axis and disconnected runs distinguish
            # small flecks from continuous dark lines along a block boundary.
            p = dark.reshape(len(x), 2 * radius + 1, -1)
            i, j = p.sum(1), p.sum(2)
            breaks = sum(np.count_nonzero(np.diff(v > 0, axis=1), axis=1) for v in (i, j))
            starts = p[:, 1:, 1:] & ~p[:, :-1, 1:] & ~p[:, 1:, :-1]
            columns.extend([
                nd, nb, (nd + 1) / (nb + 1), (i > 0).sum(1), (j > 0).sum(1),
                (dark * (pixels & 1)).sum(1) / np.maximum(1, nd), dn, bn,
                (dn + 1) / (bn + 1), (nd + 1) / (dn + 1),
                np.maximum(i.max(1), j.max(1)) / (nd + 1), breaks, starts.sum((1, 2))
            ])
    return np.stack(columns, 1).astype(np.float32)


@lru_cache(maxsize=1)
def _model():
    # Only numeric arrays, never a pickled estimator. No sklearn at inference.
    keys = ('starts', 'bias', 'depth', 'feat', 'threshold', 'values', 'edges')
    with np.load(Path(__file__).with_name('coal_distant.npz'), allow_pickle=False) as arrays:
        return tuple(arrays[k] for k in keys)


def _rank(features):
    starts, bias, depth, feat, threshold, values, edges = _model()
    nodes = starts[None, :]
    idx = np.arange(len(features))[:, None]
    # All tree roots evaluated together. Each leaf points to itself.
    for _ in range(int(depth)):
        right = features[idx, feat[nodes]] > threshold[nodes]
        nodes = edges[nodes, right.astype(np.intp)]
    return 1 / (1 + np.exp(-(values[nodes].sum(axis=1) + bias[0])))


def _select(rgb, xy, scores):
    out = []
    for j in np.argsort(-scores, kind='stable'):
        if scores[j] < .70:
            break
        x, y = map(int, xy[j])
        if any((x-a)**2 + (y-b)**2 < 14**2 for (a, b), _ in out):
            continue
        if _overlay(rgb, x, y, 32) or _central_cracks(rgb, x, y):
            continue
        out.append(DistantHint((x, y), float(scores[j])))
        if len(out) == 2:
            break
    return tuple(out)


def distant_hints(rgb):
    """Return up to two ranked weak points. Independent of any prior box."""
    _validate(rgb)
    xy, *maps = _proposals(rgb)
    if len(xy) == 0:
        return ()
    return _select(rgb, xy, _rank(_features(xy, *maps)))


def _enhance(crop, gain):
    # Boost weak neutral flecks only. Leave strong shadow boundaries alone.
    g = crop[:, :, 1]
    base = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    delta = (base - g).astype(np.float32)
    adjust = np.minimum(delta * (gain - 1), .68 * base.astype(np.float32) - delta)
    mask = (np.ptp(crop, 2) <= 4) & (g >= .6 * base)
    return np.clip(crop - (np.maximum(adjust, 0) * mask)[:, :, None], 0, 255).astype(np.uint8)


def review_distant(rgb, hint):
    """Optional local evidence for a hint from the same frame, or None.

    A 48px native crop is magnified 4x. Return original-frame xyxy with
    exclusive right/bottom. This output must stay separate from raw boxes.
    """
    _validate(rgb)
    x, y = hint.point
    if not (isinstance(x, int) and isinstance(y, int) and 0 <= x < 512 and 0 <= y < 512):
        raise ValueError('Invalid native point')
    if _overlay(rgb, x, y, 32) or _central_cracks(rgb, x, y):
        return None
    left = max(0, min(464, x - 24))
    top = max(0, min(464, y - 24))
    crop = rgb[top:top+48, left:left+48]
    for gain in (1., 3.5):
        patch = crop if gain == 1 else _enhance(crop, gain)
        large = cv2.resize(patch, (192, 192), interpolation=cv2.INTER_NEAREST)
        for _, (l, t, r, b), score in _from_candidate(large, _candidate(large), True):
            box = (left + l//4, top + t//4, left + min(48, (r+3)//4), top + min(48, (b+3)//4))
            if box[0] <= x < box[2] and box[1] <= y < box[3]:
                return DistantReview(hint, box, float(score), gain)
    return None
