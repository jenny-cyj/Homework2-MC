"""Extract RGB training views from early-game teacher sequences."""
from pathlib import Path
import json,sys
import numpy as np
import cv2
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[1]))
from mc_rl.macros import MACRO_INDEX as A
from mc_rl.features import VECTOR_NAMES
P=D.parent/'teacher_v2/ready'
m=json.loads((P/'manifest.json').read_text())
rng=np.random.default_rng(2351)
for split in ('train','val'):
    pool=[]
    for f in m['files']:
        if f['split']!=split or not f['file'].endswith('_0000.npz'): continue
        if f['file'].split('_')[1] in ('shelter',):continue
        with np.load(P/f['file']) as a:
            valid=np.where(a['vec'][:,len(VECTOR_NAMES)+2]<.46)[0]
            hit=np.intersect1d(np.where(a['labels']==A['chop'])[0],valid)
            picks=set()
            if len(hit):
                picks.update((int(hit[0]), int(rng.choice(hit))))
                if hit[0]>0: picks.add(int(hit[0])-1)
            if len(valid): picks.add(int(rng.choice(valid)))
            pool.extend([(f['file'],t) for t in sorted(picks)])
    rng.shuffle(pool)
    idx=pool[:(240 if split=='train' else 60)]
    print(split,len(idx),flush=True)
    (D/(split+'_index.json')).write_text(json.dumps(idx))
    imgs=np.zeros((len(idx),256,256,3),np.uint8)
    for path in sorted(set(i[0] for i in idx)):
        with np.load(P/path) as a: data=a['pov']
        for j,(p,k) in enumerate(idx):
            if path==p:imgs[j]=cv2.resize(data[k],(256,256),interpolation=cv2.INTER_AREA)
    np.save(D/(split+'.npy'),imgs)
    for start in range(0,len(idx),60):
        sheet=np.zeros((6*156,10*144,3),np.uint8)
        for i,x in enumerate(imgs[start:start+60]):
            y,z=i//10*156,i%10*144
            sheet[y:y+144,z:z+144]=cv2.resize(x,(144,144))
            cv2.putText(sheet,str(i+start),(z+2,y+154),0,.35,(255,255,255))
        cv2.imwrite(str(D/f'{split}{start}.jpg'),sheet[:,:,::-1])
