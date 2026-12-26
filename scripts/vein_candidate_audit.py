"""Export the actual single winner, diagnostic local peaks and independent face scores."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from mc_rl.coal_vision import _candidate, _accept, _overlay, _extent, detect_filtered
from mc_rl.coal_scan import observe_with_far
from mc_rl.vein_review import VeinReview


def local_peaks(rgb, per_scale=8):
    """Top positive maxima per scale, ignoring centres within a half-window.

    Original detector discards all but the global winner before filtering.
    Nonwinner filter results are counterfactual and do not affect selection.
    """
    peaks = []

    def inspect(side, scores):
        remaining = scores.copy()
        radius = side // 2
        for _ in range(per_scale):
            _, score, _, (x, y) = cv2.minMaxLoc(remaining)
            if score <= 0:
                break
            peaks.append((round(score, 4), x, y, side))
            remaining[max(0, y-radius):y+radius+1, max(0, x-radius):x+radius+1] = 0

    winner = _candidate(rgb, inspect_scale=inspect)
    result = []
    for score, x, y, side in sorted(peaks, key=lambda p: -p[0]):
        selected = (score, x, y, side) == winner
        if score < .8:
            check = "below_threshold"
        elif not _accept(rgb, x, y, side):
            check = "gray_ramp"
        elif _overlay(rgb, x, y, side):
            check = "overlay"
        else:
            check = "pass"
        h = side // 2
        box = (max(0, x-h), max(0, y-h), min(512, x+h), min(512, y+h))
        result.append(dict(center=(x, y), side=side, window=box, score=score,
                           selected=selected, check=check,
                           reason=check if selected else 'not_top1',
                           extent=_extent(rgb, x, y, side) if check == 'pass' else None))
    return result


def plain(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path, help='Independent 48px square frontal coal face')
    parser.add_argument('out', type=Path)
    parser.add_argument('clips', type=Path, nargs='+')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    review = VeinReview(cv2.cvtColor(cv2.imread(str(args.reference)), cv2.COLOR_BGR2RGB))
    with args.out.open('x', encoding='utf8') as out:
        for folder in args.clips:
            data = json.loads((folder/'trace.json').read_text(encoding='utf-8-sig'))
            for s in data['rows']:
                t = s['t']
                rgb = cv2.cvtColor(cv2.imread(str(folder/f'{t}.png')), cv2.COLOR_BGR2RGB)
                peaks = local_peaks(rgb)
                primary = detect_filtered(rgb)
                source, payload = observe_with_far(rgb)
                assert primary == (payload if source == 'raw' else [])
                assert bool(primary) == any(p['selected'] and p['check']=='pass' for p in peaks)
                nav = s.get('nav', {})
                faces = review.candidates(rgb, attacking='attack' in s.get('keys', []))
                row = dict(clip=folder.name, tick=t, pose=[s[k] for k in ('x','y','z','yaw','pitch')],
                           primary=primary, peaks=peaks, source=source, payload=payload,
                           faces=[v._asdict() for v in faces], nav_source=nav.get('source'),
                           nav_box=nav.get('box'), phase=s.get('phase'), risk=nav.get('risk'))
                print(json.dumps(row, default=plain), file=out)


if __name__ == '__main__':
    main()
