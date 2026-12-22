"""How would each controller respond to the exact same previous attack opportunities?"""
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mc_rl.fast_aim import FastAim
from mc_rl.local_chase import PursuitDay

SOURCE = ROOT/'runs/route4/chase_v2'
OUT = ROOT/'runs/route4/aim'


def first_move(state,box,version):
    # Isolate the aim gate. No cooldown, previous strikes or movement history.
    agent = (PursuitDay(None,None) if version=='H0' else
             FastAim(None,None,fine=version=='H2'))
    agent.reset()
    agent.tracking = 1
    return agent.choose_pursuit(state,box)


def opportunities(path):
    rows = json.loads(path.read_text())
    meta = json.loads(path.with_suffix('.json').read_text())
    with np.load(path.parent/'replays'/(path.stem+'.npz'),allow_pickle=False) as replay:
        samples = {int(s['ticks']) for s in json.loads(str(replay['meta']))['trace']}
    strikes = 0
    for prev,row in zip(rows,rows[1:]):
        if row['phase']!='strike':
            continue
        strikes += 1
        t = int(prev['ticks'])
        assert row['ticks']==t+16 and t in samples
        box = row['target']
        x,y,w,h = box[:4]
        actions = {v:first_move(prev,box,v) for v in ('H0','H1','H2')}
        assert actions['H0']==actions['H1']=='attack'
        yield dict(source=meta['model'],seed=meta['seed'],tick=t,
                   x=x,y=y,width=w,height=h,error_px=round(512*math.hypot(x-.5,y-.5),2),
                   center_inside=abs(x-.5)<=w/2 and abs(y-.5)<=h/2,**actions)
    assert strikes==meta['strikes']


def main():
    rows = [r for seed in (193702,193703) for version in ('rule','mlp','gru')
            for r in opportunities(SOURCE/version/f'prefix_{seed}.states')]
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'archive.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for version in ('H0','H1','H2'):
        fired = [r for r in rows if r[version]=='attack']
        print(version,len(fired),'of',len(rows),'immediate swings,',
              sum(not r['center_inside'] for r in fired),'outside box, median px',
              round(float(np.median([r['error_px'] for r in fired])),2) if fired else None)


if __name__=='__main__':
    main()
