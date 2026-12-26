from pathlib import Path
import sys,cv2,numpy as np,json,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mc_rl.coal_small import small_hint
from mc_rl.coal_vision import detect_filtered
from scripts.coal_edge_audit import hint
from scripts.coal_positive_eval import read
def audit(root,data,partial=False):
    timings=[]
    results={}
    def check(name,rgb,key):
        t=time.perf_counter()
        box=small_hint(rgb,partial=partial)
        timings.append(1000*(time.perf_counter()-t))
        r=results.setdefault(name,dict(n=0,hits=[],extra=[]))
        r['n']+=1
        if box:
            r['hits'].append(key)
            if not (detect_filtered(rgb) or hint(rgb)):r['extra'].append(key)
    for group in ['crack_live/gravel','crack_live/stone','crack_near/gravel','crack_near/stone','generalize/controlled/gravel','generalize/holdout/bare','generalize/tools_*']:
        for p in sorted(root.glob(group+'/*.png')):
            check(group,read(p),p.relative_to(root).as_posix())
    labels=json.loads((Path(__file__).resolve().parents[1]/'annotations/coal_u1.json').read_text())
    labels.append(dict(source='107_shelter_6228_0000.npz',frame=12,tick=256,box=None))
    for row in labels:
        with np.load(data/row['source']) as a:
            check('positive' if row['box'] else 'negative',a['pov'][row['frame']],row['source']+'@'+str(row['tick']))
    for k,r in results.items():print(k,r['n'],len(r['hits']),len(r['extra']))
    results['ms']=np.percentile(timings[6:],[50,95]).tolist()
    print(results['ms'])
    (root/('coal_hard/audit.json' if partial else 'positive_pairs/audit.json')).write_text(json.dumps(results,indent=2))
if __name__=='__main__':audit(Path(sys.argv[1]),Path(sys.argv[2]),'--partial' in sys.argv)
