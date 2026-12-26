import sys,time,json,csv
from pathlib import Path
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.coal_quarry_eval import project,basis,center,observe
from mc_rl.coal_far import far_hint

def score(d,output):
    rows=[]
    for seed,boxes in json.loads((d/'labels.json').read_text()).items():
        poses=[json.loads(r) for r in (d/seed/'poses.jsonl').read_text().splitlines()]
        assert len(poses)==36 and len({(r['x'],r['y'],r['z']) for r in poses})==1
        for r in poses:
            rgb=cv2.cvtColor(cv2.imread(str(d/seed/r['name'])),cv2.COLOR_BGR2RGB)
            if not rows:
                for _ in range(4):observe(rgb);far_hint(rgb)
            start=time.perf_counter()
            result=observe(rgb)
            old=center(result)
            mid=time.perf_counter()
            hint=far_hint(rgb) if old is None else None
            end=time.perf_counter()
            pt=old or (hint or {}).get('point')
            cam=basis(r['yaw'],r['pitch'])
            visible=[]
            hit=[]
            for i,(yaw,l,t,u,b) in enumerate(boxes):
                face=basis(yaw,-35)
                x,y=project((l+u)/2,(t+b)/2,face,cam)
                if 0<=x<512 and 0<=y<512:visible.append(i)
                if pt:
                    x,y=project(*pt,cam,face)
                    if l<=x<u and t<=y<b:hit.append(i)
            good=int(bool(set(hit)&set(visible)))
            rows.append(dict(seed=seed,frame=r['name'],visible=visible,hit=hit,source='far' if hint else result[0],point=pt,
                before=good if old else 0,after=good,off=int(bool(pt) and not hit),
                base_ms=round(1000*(mid-start),3),total_ms=round(1000*(end-start),3)))
        sub=[a for a in rows if a['seed']==seed]
        print(seed,len(boxes),sum(bool(a['visible']) for a in sub),[sum(a[k] for a in sub) for k in ('before','after','off')],
              [len({i for a in sub if a[k] for i in set(a['hit'])&set(a['visible'])}) for k in ('before','after')],flush=True)
    for k in ('base_ms','total_ms'):print(k,np.percentile([r[k] for r in rows],[50,95]))
    with output.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':score(Path(sys.argv[1]),Path(sys.argv[2]))
