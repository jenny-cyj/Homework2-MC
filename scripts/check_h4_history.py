"""Replay H3 public observations up to the first different action.

Also check four later failures with counters reconstructed from the trace.
The archive cannot predict what happens after a different turn.
"""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mc_rl.day_vision import DayVision
from mc_rl.interaction import FeedbackAim
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.prey_guard import GuardedPrey
from mc_rl.prey_track import TrackedAim
from scripts.report_aim import OUT, write_csv
from survive_day.eval import AgentEnvView

# The first two windows start 6 visible ticks before a 240-tick pursuit timeout.
# For the pig clips, the old pickup budget only matters if it is still positive.
CASES = ((6204,334),(6121,296),(193804,298),(6108,392))


def restore(obs,folder,r):
    with Image.open(folder/f"{r['t']}.png") as image:
        obs['pov']=np.array(image)
    obs['location_stats'].update(yaw=r['yaw'],pitch=r['pitch'],xpos=r['x'],
                                 ypos=r['y'],zpos=r['z'])
    obs['life_stats'].update(life=r['life'],air=r['air'])
    obs['inventory'].update(wooden_sword=1,wooden_pickaxe=1)
    obs['equipped_items']['mainhand']['type']=r['hand']


def first_difference(folder,data,detector):
    # Use the mock only to supply the action space and unused observation keys.
    # Never simulate physics or advance a recorded trajectory past a divergence.
    base=MockSurviveEnv(action_repeat=1,privileged=False)
    try:
        view=AgentEnvView(base)
        obs=base.reset()
        old,new=TrackedAim(None,detector),FeedbackAim(None,detector)
        for i,r in enumerate(data['rows']):
            restore(obs,folder,r)
            commands=[]
            for agent in (old,new):
                assert agent.mem.ticks==r['t']
                seq=[agent(obs,view)]
                while agent.queue:
                    seq.append(agent(obs,view))
                commands.append(seq)
            a,b=commands
            assert (old.phase,old.pending,len(a))==(r['phase'],r['macro'],r['planned'])
            assert bool(a[0]['forward'])==r['forward']
            assert np.allclose(a[0]['camera'],r['camera'])
            if len(a)!=len(b) or any(not np.array_equal(u[k],v[k])
                                     for u,v in zip(a,b) for k in u):
                return dict(seed=data['seed'],same_decisions=i,tick=r['t'],h3=old.phase,
                            h4=new.phase,h3_macro=old.pending,h4_macro=new.pending,
                            h3_ticks=len(a),h4_ticks=len(b))
        return dict(seed=data['seed'],same_decisions=len(data['rows']),tick=None,h3=None,
                    h4=None,h3_macro=None,h4_macro=None,h3_ticks=None,h4_ticks=None)
    finally:
        base.close()


def probe(seed,tick,detector):
    folder=OUT/'handoff'/str(seed)
    data=json.loads((folder/'result.json').read_text())
    frames=[r for r in data['rows'] if tick-6<=r['t']<=tick]
    assert [r['t'] for r in frames]==[tick-6,tick-4,tick-2,tick]
    assert all(r['target'] for r in frames[:-1])
    old=frames[-1]
    base=MockSurviveEnv(action_repeat=1,privileged=False)
    try:
        view=AgentEnvView(base)
        obs=base.reset()
        agents=[TrackedAim(None,detector),FeedbackAim(None,detector)]
        last=max(t for t in data['attacks'] if t<tick-6)
        for a in agents:
            a._env=view
            a.mem.ticks=tick-6
            a.mem.spawn=tuple(data['rows'][0][k] for k in ('x','y','z'))
            a.tracking=(240-6)/8 if old['phase']=='disengage' else 0
            a.pickup=3 if old['phase']=='collect' else 0
            a.last_attack=last
        agents[1].engagement_strike=last
        events=[]
        for r in frames:
            restore(obs,folder,r)
            for a in agents:
                assert a.mem.ticks==r['t']
                a(obs,view)
                for _ in range(len(a.queue)):
                    a(obs,view)
            h3,h4=agents
            assert (h3.phase,h3.pending)==(r['phase'],r['macro']),(seed,r['t'],h3.phase,r['phase'])
            if r['t']!=tick:
                assert (h3.phase,h3.pending)==(h4.phase,h4.pending)
            events.extend(h4.feedback)
        return dict(seed=seed,tick=tick,h3=h3.phase,h3_action=h3.pending,
                    h4=h4.phase,h4_action=h4.pending,events='|'.join(events))
    finally:
        base.close()


if __name__=='__main__':
    torch.set_num_threads(1)
    detector=GuardedPrey(DayVision(ROOT/'weights/prey.torchscript'))
    checks=[probe(seed,t,detector) for seed,t in CASES]
    write_csv('h4_history',checks)
    print(*checks,sep='\n')
    prefix=[]
    for seed in json.loads((OUT/'handoff'/'plan.json').read_text())['seeds']:
        folder=OUT/'handoff'/str(seed)
        data=json.loads((folder/'result.json').read_text())
        if data['contact']:
            prefix.append(first_difference(folder,data,detector))
            print(prefix[-1],flush=True)
    write_csv('h4_prefix',prefix)
