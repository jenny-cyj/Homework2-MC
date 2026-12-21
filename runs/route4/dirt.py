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
examples=[]
for f in m['files']:
    if f['split']=='train':
        with np.load(P/f['file']) as a:
            idx=np.where((a['labels']==A['dig_down']) & (a['vec'][:,8]>.78))[0]
            if len(idx):examples.extend([(f['file'],int(j)) for j in rng.choice(idx,size=min(3,len(idx)),replace=False)])
print(len(examples),flush=True)
examples=examples[:60]
vals=[]
for p in sorted(set(e[0] for e in examples)):
    with np.load(P/p) as a: images=a['pov']
    for name,k in examples:
        if p==name: vals.append(cv2.resize(images[k],(256,256),interpolation=cv2.INTER_AREA))
np.save(D/'soil.npy',np.stack(vals))
sheet=np.zeros((600,1000,3),np.uint8)
for i,x in enumerate(vals):
    row,col=i//10*100,i%10*100
    sheet[row:row+100,col:col+100]=cv2.resize(x,(100,100))
cv2.imwrite(str(D/'soil.jpg'),sheet[:,:,::-1])
