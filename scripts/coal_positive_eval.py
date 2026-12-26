from pathlib import Path
import sys,cv2,json,csv,numpy as np,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mc_rl.coal_small import small_hint
from mc_rl.coal_vision import detect_filtered
from scripts.coal_edge_audit import hint
cv2.setNumThreads(1)
def read(p):
    return cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB)

def truth(a,b,single):
    change=(cv2.absdiff(a,b).max(axis=2)>10).astype('uint8')
    change[:215 if single else 165]=0
    change[295:]=0
    out=[]
    for l,t,w,h,n in cv2.connectedComponentsWithStats(cv2.dilate(change,np.ones((9,9),np.uint8)))[2][1:]:
        if n>=120:
            out.append([int(l+4 if l else l),int(t+4),int(l+w-4 if l+w<512 else 512),int(t+h-4)])
    return out

def match(box,regions):
    if not box:return 0
    l,t,r,b=box
    return int(any(x<=(l+r)/2<u and y<=(t+b)/2<v for x,y,u,v in regions))

def test(d):
    assert (d/'coal_ore/views.jsonl').read_text()==(d/'stone/views.jsonl').read_text()
    rows=[]
    for p in sorted((d/'coal_ore').glob('*.png')):
        a,b=read(p),read(d/'stone'/p.name)
        gt=truth(a,b,d.name=='positive_holdout')
        if d.name=='positive_holdout':assert len(gt)==1,(p,gt)
        det=detect_filtered(a)
        raw=det[0][1] if det else None
        edge=(hint(a) or {}).get('box')
        small=(small_hint(a) or {}).get('box')
        old=raw or edge
        new=old or small
        rows.append(dict(file=p.name,gt=gt,raw=raw,edge=edge,small=small,base=match(raw,gt),
                         prior=match(old,gt),combined=match(new,gt),wrong=int(bool(new) and not match(new,gt)),
                         stone=int(bool(detect_filtered(b) or hint(b) or small_hint(b)))))
    with (d/'evaluation.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for dist in sorted({r['file'].split('_')[0] for r in rows}):
        part=[r for r in rows if r['file'].startswith(dist+'_')]
        print(dist,len(part),[sum(r[k] for r in part) for k in ['base','prior','combined','wrong','stone']],sum(not r['gt'] for r in part))
if __name__=='__main__':test(Path(sys.argv[1]))
