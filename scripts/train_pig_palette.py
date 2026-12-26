"""Fit the small pig colour table on original train seeds only."""
import csv
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
from mc_rl.prey_pig import chroma,pig_boxes
from scripts.prey_cache import read
from scripts.prey_u1_eval import match


def fit(root,out):
    base = root/'runs/route4/p0'
    crops = defaultdict(lambda:np.zeros(2048,dtype=int))
    by_frame = defaultdict(list)
    with (base/'mushroom_experiment/train_taxonomy.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row['species']=='pig':
                seed = int(row['seed'])
                if seed not in {1547,1566,1654,1914,6108,6111,6232,6234}:
                    raise ValueError('Unreviewed training seed')
                by_frame[seed,row['annotation_id']].append(('pig',*[float(row[k]) for k in ('cx','cy','width','height')]))
    images = {}
    for (seed,name),gt in by_frame.items():
        im = read(base/f'taxonomy_experiment/data_taxonomy/images/train/{name}.png')
        images[seed,name] = im
        for _,u,v,w,h in gt:
            x,y,X,Y = np.clip(np.rint(np.array([u-w/4,v-h/4,u+w/4,v+h/4])*512).astype(int),0,512)
            pix = im[y:Y,x:X].reshape(-1,3)
            r,g,b = pix.astype(int).T
            keep = (r>=55)&(r-g>=23)&(g*2>=r)&(g*5<4*r)&(abs(g-b)<=12)
            crops[seed] += np.bincount(chroma(pix[keep]),minlength=2048)
    def palette(exclude):
        return (sum(h>=3 for k,h in crops.items() if k!=exclude)>=3).astype(np.uint8)
    for seed in sorted(crops):
        table = palette(seed)
        hits = track_hits = total = 0
        for key,gt in by_frame.items():
            if key[0]!=seed:
                continue
            small = [b for b in gt if max(b[3:])*512<=60]
            total += len(small)
            hits += len(small)-len(match(pig_boxes(images[key],table),small))
            track_hits += len(small)-len(match(pig_boxes(images[key],table,tracking=True),small))
        print(seed,hits,track_hits,total)
    np.save(out,palette(None),allow_pickle=False)


if __name__ == '__main__':
    fit(*map(Path,sys.argv[1:]))
