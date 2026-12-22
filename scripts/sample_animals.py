"""Select teacher views around attack attempts, respecting the original map split."""
import json
from collections import defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc_rl.macros import MACRO_INDEX

OUT = ROOT/'runs/route4/hunt'
SOURCE = ROOT/'runs/teacher_v2/ready'


def sample(split):
    groups = defaultdict(list)
    for f in json.loads((SOURCE/'manifest.json').read_text())['files']:
        if f['split'] != split:
            continue
        name = f['file']
        with np.load(SOURCE/name) as d:
            groups[name.split('_')[0]].extend((name, j, int(t), int(a))
                for j, (a, t) in enumerate(zip(d['labels'], d['ticks'])))
    selections = []
    for seq in groups.values():
        hits = [i for i, row in enumerate(seq) if row[-1] == MACRO_INDEX['attack']]
        if not hits:
            continue
        ix = sorted({i+j for i in hits for j in [-5, -2, 0, 1] if i+j >= 0 and i+j < len(seq)
                     and abs(seq[i][2]-seq[i+j][2]) < 100})
        cap = 16 if split == 'train' else 8
        selections.append([seq[ix[k]][:2] for k in np.linspace(0,len(ix)-1,min(cap,len(ix))).round().astype(int)])
    n = 300 if split == 'train' else 60
    idx = [row for group in selections for row in group]
    if len(idx) > n:
        idx = [idx[i] for i in np.linspace(0,len(idx)-1,n).round().astype(int)]
    print(split, len(idx), flush=True)
    out = OUT/split
    out.mkdir(parents=True,exist_ok=True)
    (out/'index.json').write_text(json.dumps(idx))
    sheets = [np.zeros((6*160,10*144,3),np.uint8) for _ in range((len(idx)+59)//60)]
    for name in sorted({x[0] for x in idx}):
        with np.load(SOURCE/name) as d:
            frames = d['pov']
        for i,(src,t) in enumerate(idx):
            if name != src:
                continue
            im = frames[t,:,:,::-1]
            assert cv2.imwrite(str(out/f'{i}.png'), im)
            tile = sheets[i//60]
            y,x = i%60//10*160,i%10*144
            tile[y:y+144,x:x+144] = cv2.resize(im,(144,144),interpolation=cv2.INTER_AREA)
            cv2.putText(tile,str(i),(x+1,y+156),0,.4,(255,255,255))
    for i,tile in enumerate(sheets):
        cv2.imwrite(str(OUT/f'{split}{60*i}.jpg'),tile)


if __name__ == '__main__':
    sample('train')
    sample('val')
