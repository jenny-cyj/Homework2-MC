"""Paired replay summary for palette proposals, without YOLO."""
import ast
import csv
from collections import Counter
from pathlib import Path
import sys
from scripts.prey_u1_eval import match


def load(path):
    data = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            key = row['file'],int(row['frame'])
            if key in data:
                raise ValueError('Duplicate frame')
            data[key] = ast.literal_eval(row['boxes'])
    return data


def compare(old,new,out):
    a,b = load(old),load(new)
    if a.keys()!=b.keys():
        raise ValueError('Frame sets differ')
    counts = Counter()
    for key in a:
        seed = key[0].split('_')[-2]
        counts[seed,'frames'] += 1
        counts[seed,'before'] += len(a[key])
        counts[seed,'after'] += len(b[key])
    with out.open('w',newline='') as stream:
        write=csv.writer(stream).writerow
        write(['seed','frames','proposals_before','proposals_after'])
        for seed in sorted({s for s,k in counts}):
            write([seed,counts[seed,'frames'],counts[seed,'before'],counts[seed,'after']])
    print(len(a),sum(map(len,a.values())),sum(map(len,b.values())))
    totals = Counter()
    with Path(__file__).with_name('pig_distant_review.csv').open() as f:
        for row in csv.DictReader(f):
            key = row['file'],int(row['frame'])
            gt = []
            for box in row['visible_xyxy_512'].split(';'):
                x,y,X,Y=map(int,box.split())
                gt.append(('pig',(x+X)/1024,(y+Y)/1024,(X-x)/512,(Y-y)/512))
            for name,boxes in [('before',a[key]),('after',b[key])]:
                totals[name]+=len(gt)-len(match(boxes,gt))
            totals['targets']+=len(gt)
    print(totals)


if __name__=='__main__':
    compare(*map(Path,sys.argv[1:]))
