"""Fixed camera/box sequences with known target identities. No game or rewards."""
import csv
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mc_rl.hunter import choose_prey
from mc_rl.prey_track import MotionPrey

OUT = ROOT/'runs/route4/aim'
MODES = ('cross','reverse','miss','solo')


class Boxes:
    def candidates(self, pov, threshold):
        return self.visible


def sequence(mode,seed,flat=False):
    """Two same-looking animals. A shaky camera pans through the ±180° wrap."""
    rng = np.random.default_rng(seed)
    speed = rng.uniform(.42,1.25)*(-1 if seed%2 else 1)
    split = rng.uniform(10,14)
    for i in range(25):
        dt = (i-split)*2
        x = speed * dt
        other = -x
        if mode=='reverse' and dt>0:
            x,other = other,x
        yaw = 178+6*math.sin(i/4)
        candidates = []
        # Identity labels are retained by the scorer only. The order is shuffled.
        for j,az in enumerate((x,other)):
            if j==1 and (mode=='solo' or i<4):
                continue
            if j==0 and mode=='miss' and i==int(split):
                continue
            u = .5+math.tan(math.radians(178+az-yaw))/1.4
            if not .02<u<.98:
                continue
            v = .5+(0 if flat else .025*j)+rng.normal(0,.008)
            w = .14+rng.normal(0,.012)
            conf = rng.uniform(.36,.98)
            if j==0 and abs(dt)<3 and seed%3==0:
                conf = .22
            candidates.append((j,[u+rng.normal(0,.006),v,w,.12,conf]))
        rng.shuffle(candidates)
        yield dict(ticks=2*i,pitch=0.,yaw=(yaw+180)%360-180),candidates


def compare(mode,seed,flat=False):
    detector = Boxes()
    tracker = MotionPrey(detector)
    pov = np.full((128,128,3),105,np.uint8)
    heading = dict(H2M=None,H3=None)
    results = []
    for state,items in sequence(mode,seed,flat):
        boxes = detector.visible = [b for _,b in items]
        tracker.state,tracker.bearing = state,heading['H3']
        filtered = tracker.candidates(pov,.16)
        for version,choices in [('H2M',boxes),('H3',filtered)]:
            chosen = choose_prey(choices,state['yaw'],heading[version])
            if chosen:
                heading[version] = chosen[-1]
            visible = any(j==0 for j,_ in items)
            identity = next((j for j,b in items if chosen and b==list(chosen[:5])),None)
            results.append(dict(mode=mode,seed=seed,tick=state['ticks'],version=version,
                                visible=visible,choice=identity))
    return results


def run(label,seeds,flat=False):
    print(label)
    data = [r for mode in MODES for seed in seeds for r in compare(mode,seed,flat)]
    with (OUT/(label+'.csv')).open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=data[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)
    for mode in MODES:
        for v in ('H2M','H3'):
            rows = [r for r in data if r['version']==v and r['mode']==mode]
            vis = [r for r in rows if r['visible']]
            print(mode,v,'selected intended',sum(r['choice']==0 for r in vis),'/',len(vis),
                  'other',sum(r['choice']==1 for r in vis),
                  'empty',sum(r['choice'] is None for r in vis),
                  'distractor when missing',sum(r['choice']==1 and not r['visible'] for r in rows))


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    run('track_probe',range(40))
    run('track_check',range(100,200))
    run('track_flat',range(100,200),flat=True)
