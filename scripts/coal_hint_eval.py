import sys,json,csv,cv2,numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from scripts.coal_edge_audit import hint
from mc_rl.coal_vision import detect_filtered
samples=json.loads((root/'annotations/coal_u1.json').read_text())
samples.append(dict(source='107_shelter_6228_0000.npz',frame=12,seed=6228,tick=256,box=None))
cv2.setNumThreads(1)
with open(sys.argv[2],'w',newline='') as f:
 w=csv.writer(f)
 w.writerow(['seed','tick','truth','det','iou','hint'])
 for r in samples:
  with np.load(Path(sys.argv[1])/r['source']) as z:
   assert int(z['ticks'][r['frame']])==r['tick']
   rgb=z['pov'][r['frame']]
  d=detect_filtered(rgb)
  h=hint(rgb)
  a=r['box']
  b=d[0][1] if d else None
  iou=0
  if a and b:
   area=lambda p:(p[2]-p[0])*(p[3]-p[1])
   inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
   iou=inter/(area(a)+area(b)-inter)
  w.writerow([r['seed'],r['tick'],a,b,round(iou,4),h])
  if a or b or h:print(r['seed'],a,b,round(iou,4),h)
