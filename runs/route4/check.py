from pathlib import Path
import sys,torch,json,numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[1]))
from mc_rl.woodland import Woodland
torch.set_num_threads(1)
x=np.load(D/'val.npy')
mask=np.zeros((len(x),144,144),bool)
for s in (D/'validation.txt').read_text().splitlines():
    a=list(map(int,s.split()))
    for x1,y1,x2,y2 in np.array(a[1:]).reshape(-1,4):
        mask[a[0],max(y1-4,0):y2+5,max(x1-4,0):x2+5]=True
for fn in ('initial','soil','trunk'):
    if not (D/(fn+'.pt')).exists(): continue
    model=Woodland(D/(fn+'.pt'))
    rows=[]
    for i,img in enumerate(x):
        target=model.detect(img)
        pos=bool(mask[i].any())
        if not target: verdict='miss' if pos else 'negative'
        else:
            u,v=target[:2]
            verdict='hit' if mask[i,int(v*144),int(u*144)] else ('wrong' if pos else 'false')
        rows.append(dict(i=i,target=target,result=verdict))
    from collections import Counter
    print(fn,Counter(r['result'] for r in rows),flush=True)
    (D/f'{fn}_check.json').write_text(json.dumps(rows,indent=2))
