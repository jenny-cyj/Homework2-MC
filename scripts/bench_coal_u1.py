"""Compare the single target actually returned by U1 on marked coal regions."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc_rl.coal_vision import detect
from mc_rl.mining import mineral_boxes
from mc_rl.unified_skills import visible_coal


def iou(a, b):
    def area(q):
        return (q[2]-q[0])*(q[3]-q[1])
    common = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    return common / (area(a) + area(b) - common)


def summarize(rows):
    positives = sum(bool(r['box']) for r in rows)
    preds = sorted((r for r in rows if r['pred']), key=lambda r: -r['score'])
    tp = np.cumsum([int(r['iou'] >= .5) for r in preds])
    prec = tp / np.arange(1, len(tp)+1)
    ap = np.mean([max(prec[tp >= positives*t], default=0.) for t in np.linspace(0, 1, 101)])
    hit = sum(r['inside'] for r in rows)
    print('frames/maps/positive/pred/center/negative triggers', len(rows), len(set(r['seed'] for r in rows)),
          positives, len(preds), hit, sum(not r['box'] and bool(r['pred']) for r in rows))
    print('P50 R50 AP50', round(prec[-1] if len(tp) else 0., 3),
          round(tp[-1]/positives if len(tp) else 0., 3), round(ap, 3))
    for lo, hi in [(0,32),(32,96),(96,1024)]:
        part = [r for r in rows if lo <= r['size'] < hi]
        print(lo, hi, 'IoU hits/center/total', sum(r['iou'] >= .5 for r in part),
              sum(r['inside'] for r in part), len(part))
    print('CPU ms P50/P95', np.percentile([r['ms'] for r in rows], [50,95]).round(2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('ready', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    samples = json.loads((ROOT/'annotations/coal_u1.json').read_text())
    frames = []
    for r in samples:
        with np.load(args.ready/r['source']) as z:
            assert int(z['ticks'][r['frame']]) == r['tick']
            frames.append(z['pov'][r['frame']].copy())
    for name, fn in [('u1',mineral_boxes),('candidate',detect)]:
        rows = []
        for a in frames[:5]:
            visible_coal(a, fn)
        for r, a in zip(samples, frames):
            start = time.perf_counter()
            b = visible_coal(a, fn)
            ms = (time.perf_counter()-start)*1000
            gt = r['box']
            pred = None
            if b:
                x,y,w,h,s = b
                pred = [round(z*512) for z in (x-w/2,y-h/2,x+w/2,y+h/2)]
            inside = bool(b and gt and gt[0]<=x*512<=gt[2] and gt[1]<=y*512<=gt[3])
            size = ((gt[2]-gt[0])*(gt[3]-gt[1]))**.5 if gt else -1
            rows.append(dict(**r, pred=pred, score=float(b[-1]) if b else 0, ms=ms,
                             size=size, inside=inside, iou=iou(gt,pred) if gt and pred else 0))
        print(name)
        summarize(rows)
        with (args.output/(name+'.csv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
