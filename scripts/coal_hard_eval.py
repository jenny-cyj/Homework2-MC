"""Offline evaluation only. Pair geometry and manual boxes never reach detectors."""
import csv,sys,math
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.coal_positive_eval import read,match,detect_filtered,hint,small_hint

def evaluate(img,boxes):
    main=detect_filtered(img)
    raw=main[0][1] if main else None
    edge=(hint(img) or {}).get('box')
    small=(small_hint(img) or {}).get('box')
    chosen=raw or edge or small
    extra=(small_hint(img,partial=True) or {}).get("box")
    alt=chosen or extra
    return dict(updated=match(alt,boxes),extra=extra,raw=raw,edge=edge,small=small,base=match(raw,boxes),prior=match(raw or edge,boxes),
                combined=match(chosen,boxes),outside=int(bool(chosen) and not match(chosen,boxes)))

def report(d,rows):
    with (d/'hard.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for scene in sorted(set(r['scene'] for r in rows)):
        rr=[r for r in rows if r['scene']==scene]
        print(d.name,scene,len(rr),[sum(r[k] for r in rr) for k in ('base','prior','combined','updated','outside','stone')],min(r['pixels'] for r in rr),max(r['pixels'] for r in rr))

def paired(d):
    assert (d/'coal_ore/views.jsonl').read_text()==(d/'stone/views.jsonl').read_text()
    rows=[]
    for p in sorted((d/'coal_ore').glob('*.png')):
        scene,angle=p.stem.split('_')
        a,b=read(p),read(d/'stone'/p.name)
        mask=(a[:,:,1]<.75*b[:,:,1])&(np.ptp(a,axis=2)<=4)&(np.ptp(b,axis=2)<=4)
        # Limit ground truth to assigned face; adjacent walls can enter the view.
        delta={'cliff':-6.91,'shade':-7.86,'leaf':0}[scene] if d.name=='coal_hard2' else 0
        x0=round(256+120*math.tan(math.radians(delta-int(angle))))
        y,x=np.where(mask[215:295,max(0,x0-48):x0+48])
        x+=max(0,x0-48)
        y+=215
        boxes=[[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]] if len(x) else []
        rows.append(dict(file=p.name,scene=scene,pixels=len(x),boxes=boxes,**evaluate(a,boxes),
                         stone=int(bool(detect_filtered(b) or hint(b) or small_hint(b) or small_hint(b,partial=True)))))
    report(d,rows)

def natural(d):
    import json
    rows=[]
    for name,boxes in json.loads((d/'boxes.json').read_text()).items():
        img=read(d/name)
        rows.append(dict(file=name,scene=name.split('_')[0] if '_' in name else ('6105' if int(name[:-4])<40 else '1650'),
                         pixels=0,boxes=boxes,**evaluate(img,boxes),stone=0))
    report(d,rows)

if __name__=='__main__':
    for arg in sys.argv[1:]:
        d=Path(arg)
        (natural if d.name=='natural' else paired)(d)
