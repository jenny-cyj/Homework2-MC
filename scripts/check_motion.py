"""Replay logged H2 decisions on identical inputs. No counterfactual game outcome."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mc_rl.fast_aim import FastAim

OUT = ROOT/'runs/route4/aim'


def replay(rows):
    """Use the logged pre-decision states. Only evaluate the visible-target policy."""
    baseline = FastAim(None,None,fine=True)
    moving = FastAim(None,None,fine=True,moving=True)
    for i,r in enumerate(rows):
        if i:
            assert rows[i-1]['tick']+2==r['tick']
        assert r['stage']=='hunt' and r['target'] and r['phase'] in ('track','close_in','strike','cooldown')
        result = dict(tick=r['tick'],observed=r['phase'])
        for agent,key in ((baseline,'H2'),(moving,'H2M')):
            s = dict(r,ticks=r['tick'])
            agent.aim_camera = agent.proposed_move = None
            agent.tracking += 1
            macro = agent.choose_pursuit(s,r['target'])
            if agent.phase!='close_in':
                agent.motion_start,agent.motion_ticks = None,0
            # Subject did not move in response to hypothetical forward commands.
            # Do not infer blocking or hazard outcomes for the alternative path.
            agent.chase_pos = None
            if key=='H2':
                assert agent.phase==r['phase'] and macro==r['macro'],r['tick']
            camera = agent.aim_camera if agent.aim_camera is not None else [0.,0.]
            assert np.allclose(camera,r['camera']),r['tick']
            result[key] = agent.phase
            result[key+'_macro'] = macro
        yield result


def check_sheep():
    """Run association on the real frames selected by H2M in the 8207 sheep encounter."""
    import torch
    from mc_rl.day_vision import DayVision
    from mc_rl.prey_guard import GuardedPrey
    from mc_rl.prey_track import MotionPrey
    torch.set_num_threads(1)
    rows = json.loads((OUT/'H2M/prefix_8207.states').read_text())
    selected = {r['tick']:r for r in rows if 1098<=r['tick']<=1205 and r['target']}
    tracker = MotionPrey(GuardedPrey(DayVision(ROOT/'weights/prey.torchscript')))
    tracker.bearing = None
    results = []
    with np.load(OUT/'H2M/replays/prefix_8207.npz',allow_pickle=False) as data:
        trace = json.loads(str(data['meta']))['trace']
        for entry,pov in zip(trace,data['frames']):
            t = entry['ticks']
            if t not in selected:
                continue
            r = selected[t]
            tracker.state = dict(r,ticks=t)
            boxes = tracker.candidates(pov,.16)
            recorded = r['target'][:5]
            assert any(np.allclose(b,recorded,atol=1e-5) for b in tracker.event['boxes'])
            if tracker.last is not None:
                tracker.bearing = tracker.last[1]
            choice = 'none' if not boxes else ('same' if np.allclose(boxes[0],recorded,atol=1e-5)
                                               else 'different')
            results.append(dict(tick=t,boxes=len(tracker.event['boxes']),choice=choice,
                                strike=r['strike'],recorded=recorded,tracked=boxes))
    assert len(results)==len(selected)==42
    with (OUT/'sheep_check.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=results[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)
    for k in ('same','different','none'):
        print(k,sum(r['choice']==k for r in results))
    print('multiple boxes',sum(r['boxes']>1 for r in results))
    print('strikes',[(r['tick'],r['choice']) for r in results if r['strike']])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sheep',action='store_true',help='check H3 on recorded H2M frames from 8207')
    if parser.parse_args().sheep:
        return check_sheep()
    records = json.loads((OUT/'H2/prefix_193702.states').read_text())
    window = [r for r in records if 1288<=r['tick']<1528]
    if len(window)!=120:
        raise ValueError('Requires the archived H2 193702 episode')
    out = list(replay(window))
    with (OUT/'motion_replay.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=out[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(out)
    for version in ('H2','H2M'):
        for a,b in ((1288,1528),(1350,1404)):
            part = [r for r in out if a<=r['tick']<b]
            print(version,a,b,len(part),'decisions',
                  {phase:sum(r[version]==phase for r in part)
                   for phase in ('track','close_in','strike','cooldown')})


if __name__=='__main__':
    main()
