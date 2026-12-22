"""Identity-labelled synthetic tests, independent of downstream combat and YOLO."""
from pathlib import Path
import sys
from collections import Counter

import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.track_probe import Boxes, sequence, MODES
from scripts.report_aim import write_csv
from mc_rl.hunter import choose_prey
from mc_rl.prey_track import MotionPrey
from mc_rl.focus import FocusPrey


def trial(mode,seed,flat):
    detector=Boxes()
    trackers=dict(H4=MotionPrey(detector),H5=FocusPrey(detector))
    image=np.full((128,128,3),105,np.uint8)
    previous={}
    for s,items in sequence(mode,seed,flat):
        detector.visible=[b for _,b in items]
        for name,tr in trackers.items():
            tr.state=s
            tr.strike=-100
            tr.bearing=tr.last[1] if tr.last else None
            candidates=tr.candidates(image,.16)
            target=choose_prey(candidates,s['yaw'],tr.bearing)
            key=next((i for i,b in items if target and list(target[:5])==b),None)
            visible=any(i==0 for i,b in items)
            switched=key is not None and name in previous and previous[name]!=key
            if key is not None:
                previous[name]=key
            yield dict(version=name,flat=flat,mode=mode,seed=seed,t=s['ticks'],choice=key,
                       visible=visible,switch=switched)


if __name__=='__main__':
    out=[]
    for flat in [False,True]:
        for mode in MODES:
            frames=[a for seed in range(300,500) for a in trial(mode,seed,flat)]
            for name in ('H4','H5'):
                arm=[r for r in frames if r['version']==name]
                vis=Counter(a['choice'] for a in arm if a['visible'])
                out.append(dict(flat=flat,mode=mode,version=name,correct=vis[0],
                                wrong=vis[1],abstained=vis[None],
                                distractor=sum(a['choice']==1 and not a['visible'] for a in arm),
                                switches=sum(a['switch'] for a in arm)))
    write_csv('h5_identity_holdout',out)
