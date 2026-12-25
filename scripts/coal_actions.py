"""Single-decision diagnostic. Standardized inventory and pose, no simulated outcomes."""
from pathlib import Path
import csv
import sys
import json
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mc_rl.coal_vision import detect, detect_filtered
from mc_rl.unified_skills import SurfaceMine


def probe(pov, fn):
    s = dict(ticks=0,coal=0,torch=0,wooden_pickaxe=1,hand='wooden_pickaxe',
             x=0,y=65,z=0,yaw=0,pitch=0)
    skill = SurfaceMine(fn)
    skill.start(s)
    return skill.step(pov,s).phase


if __name__ == '__main__':
    samples = json.loads((ROOT/'annotations/coal_u1.json').read_text())
    samples.append(dict(source='107_shelter_6228_0000.npz',frame=12,seed=6228,tick=256,box=None))
    with Path(sys.argv[2]).open('w',newline='') as out:
        w=csv.writer(out)
        w.writerow(['seed','tick','coal_region','base','filtered'])
        for r in samples:
            with np.load(Path(sys.argv[1])/r['source']) as z:
                assert int(z['ticks'][r['frame']])==r['tick']
                pov=z['pov'][r['frame']]
            w.writerow([r['seed'],r['tick'],int(bool(r['box'])),probe(pov,detect),probe(pov,detect_filtered)])
