"""Entry smoke checks on public mock observations and independent recorded frames."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mc_rl.day_vision import DayVision
from mc_rl.features import snapshot, EpisodeMemory
from mc_rl.local_chase import network, LocalChaseDay, PursuitDay
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.prey_guard import GuardedPrey
from scripts import check_day_entry
from scripts.safety_report import OUT


def check():
    torch.set_num_threads(1)
    net = network()
    net.load_state_dict(torch.load(OUT/'chase/offline_probe.pt', weights_only=True,map_location='cpu'))
    for cls in (PursuitDay,LocalChaseDay):
        args = [net] if cls is LocalChaseDay else []
        agent = cls(DayVision(ROOT/'weights/trunk.torchscript'),
                    GuardedPrey(DayVision(ROOT/'weights/prey.torchscript')),*args)
        check_day_entry.agent = agent
        for repeat in (1,8):
            check_day_entry.check(repeat)
        print('PASS',cls.__name__)
    with np.load(OUT/'safety/replays/prefix_193702.npz') as z:
        trace = json.loads(str(z['meta']))['trace']
        frames = {r['ticks']:a for r,a in zip(trace,z['frames'])}
    states = json.loads((OUT/'safety/prefix_193702.states').read_text())
    env = MockSurviveEnv(privileged=False)
    try:
        obs = env.reset()
        mem = EpisodeMemory()
        mem.observe(snapshot(obs))
        base = snapshot(obs,mem)
        calls = []
        net.register_forward_hook(lambda m,x,y:calls.append(y.argmax().item()))
        for pre,post in zip(states,states[1:]):
            if post['macro']!='attack':
                continue
            agent.reset()
            agent.hunting=True
            state = dict(base,**pre)
            macro = agent.choose({'pov':frames[pre['ticks']]},state)
            print(pre['ticks'],macro,agent.phase)
        assert calls and len(calls)==sum(s['macro']=='attack' for s in states)
        print('Prediction indices on isolated attack frames',calls)
    finally:
        env.close()


if __name__=='__main__':
    check()
