"""Replay the U1 guard and verifier on identical detector outputs."""
import ast
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from mc_rl.hunter import choose_prey
from mc_rl.prey_guard import wolf_like
from mc_rl.prey_verify import VerifiedPrey
from scripts.prey_cache import read
from scripts.prey_u1_eval import frames, match


def run(root,cache,preds,weights,out):
    detector = VerifiedPrey(None,weights)
    with preds.open(encoding='utf-8-sig') as f:
        raw = {(r['group'],r['frame']):ast.literal_eval(r['boxes']) for r in csv.DictReader(f)
               if r['model']=='prey' and r['stage']=='eligible'}
    data = list(frames(root))
    for line in cache.read_text().splitlines():
        name,truth,boxes = json.loads(line)
        pigs = [('pig',*b[1:]) for b in truth if b[0]==2]
        if pigs:
            data.append(('pig_train',root/'runs/route4/p0/taxonomy_experiment/data_taxonomy/images/train'/name,pigs))
            raw['pig_train',name] = [b for b in boxes if b[4]>.30 and choose_prey([b],0,None)]
    totals = defaultdict(lambda:np.zeros(5,int))
    times = []
    with out.open('w',newline='',encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow('group frame stage targets tp fp scores missed'.split())
        for group,path,gt in data:
            rgb = read(path)
            guarded = [b for b in raw[group,path.name] if not wolf_like(rgb,b)]
            start = time.perf_counter()
            scores = [detector.score(rgb,b) for b in guarded]
            if guarded and group != 'pig_train':
                times.append((time.perf_counter()-start)*1000)
            for stage,boxes in [('guard',guarded),('verify',[b for b,s in zip(guarded,scores) if s>=detector.cutoff])]:
                missed = match(boxes,gt)
                tp = len(gt)-len(missed)
                fp = None if group in ('pig_train','sheep1650') else len(boxes)-tp
                totals[group,stage] += [1,len(gt),tp,fp or 0,len(boxes)]
                writer.writerow([group,path.name,stage,len(gt),tp,fp,scores,[gt[i][0] for i in sorted(missed)]])
    for k,v in totals.items():
        print(k,v)
    print('Nonempty verifier ms',np.percentile(times,[50,95]))


if __name__ == '__main__':
    run(*map(Path,sys.argv[1:]))
