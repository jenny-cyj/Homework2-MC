from pathlib import Path
import sys,csv,json,time,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.coal_positive_eval import read
from mc_rl.coal_far import far_hint
def run(root,data):
    rows=[]
    def add(tag,path,img):
        start=time.perf_counter()
        xy=(far_hint(img) or {}).get('point')
        rows.append(dict(tag=tag,name=str(path),point=xy,ms=round(1000*(time.perf_counter()-start),3)))
    for pattern in ['crack_live/gravel','crack_live/stone','crack_near/gravel','crack_near/stone','generalize/controlled/gravel','generalize/holdout/bare','coal_hard*/stone','generalize/tools_*','positive_*/stone','natural_round/jump/7342195']:
        for p in sorted(root.glob(pattern+'/*.png')):
            add(pattern,p.relative_to(root),read(p))
    labels=json.loads((Path(__file__).resolve().parents[1]/'annotations/coal_u1.json').read_text())
    labels.append(dict(source='107_shelter_6228_0000.npz',frame=12,tick=256,box=None))
    for r in labels:
        with np.load(data/r['source']) as z:
            add('historical' if r['box'] else 'neg',r['source']+'@'+str(r['tick']),z['pov'][r['frame']])
    with (root/'far_rock/negative.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for tag in sorted(set(r['tag'] for r in rows)):
        sub=[r for r in rows if r['tag']==tag]
        print(tag,len(sub),sum(bool(r['point']) for r in sub))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
