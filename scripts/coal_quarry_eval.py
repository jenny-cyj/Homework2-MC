"""Fixed pose only. Reproject manual face labels; vision receives RGB alone."""
import sys,json,csv,time,math
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mc_rl.coal_scan import observe,edge_hint
from mc_rl.coal_vision import detect_filtered
from mc_rl.coal_natural import natural_hint
from mc_rl.coal_small import small_hint
cv2.setNumThreads(1)
F=256/math.tan(math.radians(65))

def basis(yaw,pitch):
    a,b=np.radians([yaw,-pitch])
    c,s=np.cos(a),np.sin(a)
    u,v=np.cos(b),np.sin(b)
    return np.array([[c,0,-s],[-s*v,u,-c*v],[s*u,v,c*u]])

def project(x,y,src,dst):
    a,b,z=dst@src.T@np.array([x-256,256-y,F])
    if z<=0:return -1,-1
    return 256+F*a/z,256-F*b/z

def reference(rgb):
    raw=detect_filtered(rgb)
    if raw:return 'raw',raw
    for name,fn in [('edge',edge_hint),('small',small_hint),('partial',lambda a:small_hint(a,partial=True)),('natural',natural_hint)]:
        data=fn(rgb)
        if data:return name,data
    return 'none',None

def center(result):
    name,data=result
    if not data:return None
    if name=='natural':return data['point']
    l,t,r,b=data[0][1] if name=='raw' else data['box']
    return ((l+r)/2,(t+b)/2)

def score(d):
    regions=json.loads((d/'labels.json').read_text())
    rows=[]
    for seed,boxes in regions.items():
        poses=[json.loads(r) for r in (d/seed/'poses.jsonl').read_text().splitlines()]
        assert len(poses)==36 and len({(r['x'],r['y'],r['z']) for r in poses})==1
        for r in poses:
            rgb=cv2.cvtColor(cv2.imread(str(d/seed/r['name'])),cv2.COLOR_BGR2RGB)
            if not rows:
                for _ in range(3):observe(rgb);reference(rgb)
            ms={}
            results={}
            for fn in ([observe,reference] if len(rows)%2 else [reference,observe]):
                start=time.perf_counter()
                results[fn.__name__]=fn(rgb)
                ms[fn.__name__]=round((time.perf_counter()-start)*1000,3)
            assert results['reference']==results['observe']
            result=results['observe']
            pt=center(result)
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
            rows.append(dict(seed=seed,frame=r['name'],visible=visible,hit=hit,source=result[0],point=pt,
                before=good if result[0]!='natural' else 0,after=good,**ms))
        sub=[a for a in rows if a['seed']==seed]
        print(seed,sum(bool(a['visible']) for a in sub),sum(a['before'] for a in sub),sum(a['after'] for a in sub),sum(bool(a['point']) and not a['hit'] for a in sub),flush=True)
    for k in ms:print(k,np.percentile([r[k] for r in rows],[50,95]))
    with (d/'views.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':score(Path(sys.argv[1]))
