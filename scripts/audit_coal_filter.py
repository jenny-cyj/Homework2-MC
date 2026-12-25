import sys,csv
from pathlib import Path
import numpy as np
import cv2
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mc_rl.coal_vision import detect,detect_filtered
from mc_rl.features import VECTOR_NAMES,VECTOR_INVENTORY_ITEMS
from mc_rl.macros import MACROS


def audit(ready,out):
    out.mkdir(exist_ok=True,parents=True)
    cv2.setNumThreads(1)
    col=len(VECTOR_NAMES)+2+VECTOR_INVENTORY_ITEMS.index('coal')
    rows=[]
    for f in sorted(ready.glob('*.npz')):
        if '_torch_' not in f.name and f.stem.split('_')[0] not in ('107','109','106','081'):
            continue
        with np.load(f) as z:
            for i,(a,tick,vec,label) in enumerate(zip(z['pov'],z['ticks'],z['vec'],z['labels'])):
                b=detect(a)
                new=detect_filtered(a) if b else []
                rows.append(dict(episode=f.stem.rsplit('_',1)[0],file=f.name,frame=i,tick=int(tick),
                                 action=MACROS[int(label)],coal=int(vec[col]>0),old=int(bool(b)),
                                 new=int(bool(new)),box=b[0][1] if b else ''))
    with (out/'audit.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for tag in sorted(set(r['episode'] for r in rows)):
        part=[r for r in rows if r['episode']==tag]
        print(tag,len(part),sum(r['old'] for r in part),sum(r['new'] for r in part),
              next((r['tick'] for r in part if r['coal']),'-'))
    subset=[r for r in rows if r['old'] and not r['new']]
    for i,r in enumerate(subset):
        if i%30==0:sheet=Image.new('RGB',(960,800))
        with np.load(ready/r['file']) as z:
            im=Image.fromarray(z['pov'][r['frame']])
        ImageDraw.Draw(im).rectangle(r['box'],outline='red',width=3)
        tile=im.resize((160,160))
        ImageDraw.Draw(tile).text((2,2),r['episode'][:3]+' '+str(r['tick']),fill='yellow')
        sheet.paste(tile,(i%6*160,i%30//6*160))
        if i%30==29 or i==len(subset)-1:sheet.save(out/('removed%d.jpg'%(i//30)),quality=94)


if __name__=='__main__':
    audit(Path(sys.argv[1]),Path(sys.argv[2]))
