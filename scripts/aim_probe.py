"""Controlled camera-only probe, perfect boxes and scripted motion, no Minecraft score."""
import csv
import itertools
import math
from pathlib import Path
import sys
from unittest.mock import Mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mc_rl.fast_aim import FastAim
from mc_rl.local_chase import PursuitDay
from mc_rl.mock_env import MockSurviveEnv
from survive_day.eval import AgentEnvView

OUT = ROOT/'runs/route4/aim'
PROFILES = ('still','drift','reverse')
VERSIONS = ('H0','H1','H2')


def path(mode, t):
    if mode=='still':
        return 0.,0.
    if mode=='drift':
        return .65*t,.12*t
    return 1.1*(t if t<=16 else 32-t),3*math.sin(t/5)


def trial(version,profile,x0,y0):
    """Freeze translation, update yaw/pitch as commanded, play 40 scripted ticks."""
    base = MockSurviveEnv(action_repeat=1,privileged=False)
    view = AgentEnvView(base)
    obs = base.reset()
    obs['inventory'].update(wooden_sword=1, wooden_pickaxe=1)
    obs['equipped_items']['mainhand']['type'] = 'wooden_sword'
    obs['pov'] = np.full((512,512,3),(50,110,62),np.uint8)
    prey = Mock()
    agent = (PursuitDay(Mock(),prey) if version=='H0' else
             FastAim(Mock(),prey,fine=version=='H2'))
    yaw,pitch = 0.,0.
    errors,swings = [],[]
    held = False
    for tick in range(40):
        x,y = path(profile,tick)
        dx,dy = x0+x-yaw,y0+y-pitch
        # Fixed 70 degree pinhole view. No scene geometry or entity ID is passed.
        u,v = (.5 + math.tan(math.radians(a))/(2*math.tan(math.radians(35)))
               for a in (dx,dy))
        prey.candidates.return_value = [[u,v,.22,.20,.9]] if 0<u<1 and 0<v<1 else []
        obs['location_stats'].update(yaw=yaw,pitch=pitch)
        cmd = agent(obs,view)
        errors.append(math.hypot(dx,dy))
        if cmd['attack'] and not held:
            swings.append((tick,errors[-1]))
        held = bool(cmd['attack'])
        yaw += float(cmd['camera'][1])
        pitch += float(cmd['camera'][0])
    base.close()
    return dict(version=version,profile=profile,x0=x0,y0=y0,
                mean_error_deg=float(np.mean(errors)),first_tick=swings[0][0] if swings else None,
                first_error_deg=swings[0][1] if swings else None,
                within_5deg=bool(swings and swings[0][1]<=5))


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    rows = [trial(*params) for params in itertools.product(
        VERSIONS,PROFILES,(-24,-14,-7,7,14,24),(-12,-5,5,12))]
    with (OUT/'probe.csv').open('w',newline='') as out:
        writer = csv.DictWriter(out,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for mode in PROFILES:
        for version in VERSIONS:
            group = [r for r in rows if r['profile']==mode and r['version']==version]
            fired = [r for r in group if r['first_tick'] is not None]
            print(mode,version,'mean error',round(np.mean([r['mean_error_deg'] for r in group]),2),
                  'swung',len(fired),'within 5',sum(r['within_5deg'] for r in group),
                  'first tick',np.median([r['first_tick'] for r in fired]) if fired else None)


if __name__=='__main__':
    main()
