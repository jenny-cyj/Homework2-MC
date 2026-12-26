"""Offline paired audit on raw RGB frames. See ROUTE4_B_COAL_DISTANT.md."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from mc_rl.coal_distant import distant_hints, review_distant
from mc_rl.coal_vision import detect_filtered
from mc_rl.coal_zoom import _point, observe_with_zoom


def inside(point, box):
    if point is None or box is None:
        return False
    x, y = point
    l, t, r, b = box
    return l <= x < r and t <= y < b


def center_hit(box, gt):
    l, t, r, b = box
    return inside(((l + r) / 2, (t + b) / 2), gt)


def counts(row, gt):
    raw = any(center_hit(r[1], gt) for r in row['raw'])
    old_point = inside(row['point'], gt)
    old_check = any(center_hit(r[2], gt) for r in row['zoom'])
    points = [inside(h[0], gt) for h in row['hints']]
    checks = [r for r in row['reviews']
              if r and inside(r[0][0], gt) and center_hit(r[1], gt)]
    proposal = any(points)
    old = raw or old_point
    return dict(n=1, raw=raw, oldpoint=old_point, old=old, oldcheck=old_check,
                top1=any(points[:1]), top2=proposal, union=old or proposal,
                extra=proposal and not old, newcheck=bool(checks),
                clean=any(r[3] == 1 for r in checks),
                extra_check=bool(checks) and not (raw or old_check),
                union_check=raw or old_check or bool(checks),
                alerts=bool(points), reviewed=any(row['reviews']), raw_n=bool(row['raw']))


def accumulate(groups, row):
    # Unit = one target at one tick. A background frame has one null target.
    split = row['split']
    for tag, gt in row['gt']:
        if split == 'replay' and gt and tag != 'far':
            continue
        if split == 'pilot' and tag == 'near':
            continue
        metrics = counts(row, gt)
        for name in (tag, 'pos' if gt else 'neg', 'scene_' + row['scene']):
            groups[split + '_' + name].update(metrics)


def run_frame(root, row):
    f = root / 'frames' / row['split'] / row['scene'] / (str(row['tick']) + '.png')
    data = f.read_bytes()
    if sha256(data).hexdigest() != row['sha']:
        raise ValueError('Wrong image: ' + str(f))
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    (src, payload), zoom = observe_with_zoom(rgb)
    raw = payload if src == 'raw' else []
    start = perf_counter()
    hints = distant_hints(rgb)
    proposed = perf_counter()
    checks = [review_distant(rgb, h) for h in hints]
    end = perf_counter()
    if raw != detect_filtered(rgb):
        raise AssertionError('Raw detection changed: ' + str(f))
    return dict(row, src=src, point=_point(src, payload), raw=raw, zoom=zoom,
                hints=hints, reviews=checks, hint_ms=round((proposed - start) * 1000, 3),
                check_ms=round((end - proposed) * 1000, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path, help='Extracted evaluation directory')
    parser.add_argument('out', type=Path, help='New directory for predictions and metrics')
    parser.add_argument('--split', action='append', choices=('new', 'pilot', 'replay', 'supp'))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    groups = defaultdict(Counter)
    seen = set()
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.dataset / 'frames.jsonl').open(encoding='utf-8') as manifest, \
            (args.out / 'results.jsonl').open('w', encoding='utf-8') as out:
        for row in map(json.loads, manifest):
            if args.split and row['split'] not in args.split:
                continue
            if row['sha'] in seen:
                raise ValueError('Duplicate frame: ' + row['sha'])
            seen.add(row['sha'])
            result = run_frame(args.dataset, row)
            print(json.dumps(result, default=float), file=out)
            accumulate(groups, result)
    if not groups:
        raise ValueError('Empty evaluation split')
    with (args.out / 'metrics.csv').open('w', encoding='utf-8', newline='') as out:
        writer = csv.DictWriter(out, ['group'] + list(next(iter(groups.values()))))
        writer.writeheader()
        for key, totals in sorted(groups.items()):
            writer.writerow(dict(group=key, **totals))
            if '_scene_' not in key:
                print(key, dict(totals))


if __name__ == '__main__':
    main()
