import sys, csv, ast, collections
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mc_rl.features import VECTOR_NAMES,VECTOR_INVENTORY_ITEMS,VECTOR_HAND_ITEMS
root=Path(sys.argv[1])
o=Path(sys.argv[2])
k=len(VECTOR_NAMES)+2;h=k+len(VECTOR_INVENTORY_ITEMS)
rows=[];cache=None
for r in csv.DictReader(open(o/'audit.csv')):
 if '_torch_' not in r['episode']:continue
 if r['file']!=cache:
  cache=r['file'];z=np.load(root/cache);vs=z['vec'];ef=z['effects']
 i=int(r['frame']);v=vs[i]
 a={item:round(np.expm1(v[k+VECTOR_INVENTORY_ITEMS.index(item)]*3)) for item in ('coal','cobblestone','wooden_pickaxe','torch','dirt')}
 b=ast.literal_eval(r['box']) if r['box'] else None
 rows.append(dict(**{key:r[key] for key in ('episode','tick','action','new')},hand=VECTOR_HAND_ITEMS[np.argmax(v[h:h+len(VECTOR_HAND_ITEMS)])],pitch=round(v[8]*90),center=int(bool(b and b[0]<=256<b[2] and b[1]<=256<b[3])),effect=int(ef[i]),**a))
with open(o/'inventory.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

from itertools import groupby
summary=[]
for tag,rs in groupby(rows,key=lambda r:r['episode']):
    part=list(rs)
    swings=[r for r in part if r['new']=='1' and r['action']=='chop']
    first=next((int(r['tick']) for r in part if r['coal']),None)
    streak=0
    last=None
    flags=[]
    for r in part:
        tick=int(r['tick'])
        if r['action'] not in ('look_down','look_up','look_level','chop'):
            streak=0
        if r['action']!='chop':
            continue
        if r['effect'] or r['new']!='1' or r['hand']!='wooden_pickaxe' or r['coal']:
            streak=0
            continue
        if last is None or tick-int(last['tick'])>96 or abs(last['pitch']-r['pitch'])>5:
            streak=0
        streak+=1
        if streak==3:
            flags.append(tick)
        last=r
    summary.append(dict(episode=tag,seed=tag.split('_')[-1],first_coal=first,
        detected_swings=len(swings),equipped=sum(r['hand']=='wooden_pickaxe' for r in swings),
        centered=sum(r['center'] for r in swings),item_gain=sum(r['effect'] for r in swings),
        repeat_ticks=' '.join(map(str,flags))))
with (o/'diagnosis.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=summary[0])
    w.writeheader()
    w.writerows(summary)
