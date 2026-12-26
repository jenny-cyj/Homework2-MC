"""Score only the manually reviewed subset of the domain replays."""
import ast
import csv
import sys
from collections import Counter
from pathlib import Path
from scripts.prey_u1_eval import match


def labels():
    reviewed = {}
    with Path(__file__).with_name('prey_review_512.csv').open() as stream:
        for row in csv.DictReader(stream):
            gt = []
            for coords in row['visible_xyxy_512'].split(';'):
                if coords:
                    x,y,X,Y = map(int,coords.split())
                    if not (0<=x<X<=512 and 0<=y<Y<=512):
                        raise ValueError(coords)
                    gt.append((row['species'],(x+X)/1024,(y+Y)/1024,(X-x)/512,(Y-y)/512))
            reviewed[row['frame']] = gt
    return reviewed


def report(source,out):
    reviewed = labels()
    total = Counter()
    seen = set()
    with source.open(encoding='utf-8-sig') as f, out.open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow('frame variant species gt tp fp'.split())
        for row in csv.DictReader(f):
            key = row['frame'],row['variant']
            if key[0] not in reviewed or not row['group'].startswith('domain_expansion'):
                continue
            if key in seen:
                raise ValueError(key)
            seen.add(key)
            gt = reviewed[key[0]]
            boxes = ast.literal_eval(row['boxes'])
            tp = len(gt)-len(match(boxes,gt))
            species = gt[0][0] if gt else 'none'
            writer.writerow([*key,species,len(gt),tp,len(boxes)-tp])
            total[key[1],species,'gt'] += len(gt)
            total[key[1],species,'tp'] += tp
            total[key[1],'fp'] += len(boxes)-tp
    if seen != {(p,k) for p in reviewed for k in ('recall','stone','backup')}:
        raise ValueError('Incomplete review replay')
    for variant in ('recall','stone','backup'):
        print(variant, {key[1:]:v for key,v in total.items() if key[0]==variant})


if __name__ == '__main__':
    report(*map(Path,sys.argv[1:]))
