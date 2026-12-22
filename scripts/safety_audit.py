"""Replay checks on historic cases, with exact tick alignment and no interpolation."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc_rl.day_safety import GroundView, MOVES
from mc_rl.forager import water_ahead
from mc_rl.woodland_v4 import angle

BASE = ROOT/'runs/route4/p0'
OUT = BASE/'safety'


def reversals(states):
    """Bank turn, steering right back to the previous heading, then another veto."""
    return sum(a['phase'] == 'bank' and b['phase'] == 'steer' and c['phase']=='bank'
               and abs(angle(b['yaw']-pre['yaw'])) < 3
               for pre,a,b,c in zip(states,states[1:],states[2:],states[3:]))


def frames(folder, tag):
    with np.load(folder/'replays'/(tag+'.npz')) as z:
        t = json.loads(str(z['meta']))['trace']
        f = z['frames']
    assert len(t)==len(f)
    return {int(row['ticks']):im for row,im in zip(t,f)}


def audit(version, seed):
    folder = BASE/('control_day_'+version)
    tag = 'survive_day_'+str(seed)
    states = json.loads((folder/(tag+'.states')).read_text())
    shots = frames(folder, tag)
    r = dict(version=version,seed=seed, reversals=reversals(states),
             bank=0,bank_frames=0,central_water=0,forward_frames=0,lava_ticks=[],ledge_ticks=[])
    for s,a in zip(states,states[1:]):
        tick = int(s['ticks'])
        bank = a['phase']=='bank'
        r['bank'] += bank
        if tick not in shots:
            continue
        im = shots[tick]
        view = GroundView(im)
        if bank:
            r['bank_frames'] += 1
            r['central_water'] += int(view.water_path())
        if a['stage'] == 'hunt' and a['macro'] in MOVES:
            r['forward_frames'] += 1
            reason = view.danger(im,s)
            if reason in ('lava','ledge'):
                r[reason+'_ticks'].append(tick)
        if a['macro']=='dig_down' and 'dig' not in r:
            r.update(dig=tick,y=round(s['y'],2),old_water=bool(water_ahead(im)),
                     new_wet=bool(view.wet_site(s['y'])))
    return r


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    rows = [audit('guard',seed) for seed in range(193501,193513)]
    rows += [audit('terrain',193603),audit('dry',193603)]
    with (OUT/'historical.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
