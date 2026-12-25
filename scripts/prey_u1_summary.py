"""Aggregate frame exports without pooling development, training and holdout data."""
import ast
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path
from math import sqrt

import numpy as np
from scripts.prey_u1_eval import frames, match


def ratio(n,d):
    return round(n/d,4) if d else ''


def summarize(root, output, inputs):
    truth = {(g,p.name):gt for g,p,gt in frames(root)}
    groups = defaultdict(dict)
    for file in inputs:
        with file.open(encoding='utf-8-sig') as stream:
            for row in csv.DictReader(stream):
                key = row['group'],row['frame']
                data = groups[row['model'],row['stage']]
                if key in data or key not in truth:
                    raise ValueError(key)
                data[key] = row
    with output.open('w',encoding='utf-8-sig',newline='') as stream:
        write = csv.writer(stream).writerow
        write('model stage group frames targets tp fp precision recall P50_ms P95_ms chicken cow sheep small medium large'.split())
        for (model,stage),data in groups.items():
            if data.keys() != truth.keys():
                raise ValueError(f'Incomplete export for {model} {stage}')
            for g in sorted({k[0] for k in truth}):
                gt_count, hits = Counter(), Counter()
                times = []
                fp = 0
                for key,row in data.items():
                    if key[0] != g:
                        continue
                    times.append(float(row['ms']))
                    gt = truth[key]
                    boxes = ast.literal_eval(row['boxes'])
                    missed = match(boxes,gt)
                    fp += len(boxes)-len(gt)+len(missed)
                    for i,(species,x,y,w,h) in enumerate(gt):
                        size = sqrt(w*h)*512
                        bucket = 'small' if size < 32 else 'medium' if size < 96 else 'large'
                        for label in ('all',species,bucket):
                            gt_count[label] += 1
                            hits[label] += int(i not in missed)
                tp = hits['all']
                total = gt_count['all']
                target_only = g == 'sheep1650'
                write([model,stage,g,len(times),total,tp,'' if target_only else fp,
                       '' if target_only else ratio(tp,tp+fp),ratio(tp,total),
                       *np.round(np.percentile(times,[50,95]),2),
                       *(f'{hits[k]} of {gt_count[k]}' if gt_count[k] else ''
                         for k in ('chicken','cow','sheep','small','medium','large'))])


if __name__ == '__main__':
    summarize(Path(sys.argv[1]),Path(sys.argv[2]),list(map(Path,sys.argv[3:])))
