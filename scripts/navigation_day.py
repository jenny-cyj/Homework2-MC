"""Development-only, empty inventory, standard 512 RGB, one action per game tick."""
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time

from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mc_rl.display import ensure_display
from mc_rl.features import EpisodeMemory, snapshot
from mc_rl.navigation_agent import build
from mc_rl.tasks import TaskTracker, get_task
from survive_day.constants import EVAL_SEEDS
from survive_day.eval import AgentEnvView
from survive_day.survive_specs import make_env

OUT = ROOT/'runs/route4/nav'
FIELDS = ('x','y','z','pitch','yaw','life','food','air','hand','log','wooden_pickaxe',
          'wooden_sword','crafting_table','meat','sky')
VERSIONS = ('guard','N1','N1+B')
DAY = [('N1+B',295101),('guard',295101),('N1+B',8207)]


def freeze(dest, plan, scripts):
    dest.mkdir(parents=True, exist_ok=True)
    paths = [*ROOT.glob('mc_rl/*.py'), *ROOT.glob('survive_day/*.py'),
             ROOT/'weights/prey.torchscript',ROOT/'weights/trunk.torchscript',
             Path(__file__).resolve(), *(ROOT/'scripts'/p for p in scripts)]
    files = {str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in paths}
    record = dict(plan, files=files, repeat=1, resolution=512)
    path = dest/'plan.json'
    if not path.exists():
        with path.open('x') as f:
            json.dump(dict(record,git=subprocess.check_output(['git','rev-parse','HEAD'],
                      cwd=ROOT,text=True).strip()), f, indent=2)
    saved = json.loads(path.read_text())
    if any(saved[k]!=v for k,v in record.items()):
        raise RuntimeError('Code or settings differ, choose a new run name')


def decision(agent,s,t):
    goal = getattr(agent,'goal',None)
    stride = getattr(agent,'stride',None)
    return dict(t=t, stage=agent.stage, phase=agent.phase, macro=agent.pending,
                planned=len(agent.queue)+1, hazard=getattr(agent,'hazard',None),
                goal=asdict(goal) if goal else None, stride=asdict(stride) if stride else None,
                nav=getattr(agent,'nav_log',{}), probe=getattr(agent,'probe_log',{}),
                events=getattr(agent,'feedback',[]),lock=getattr(agent,'lock',None),
                **{k:s[k] for k in FIELDS})


def run(version,seed,folder):
    folder.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    ensure_display()
    agent = build(version)
    env = make_env(seed, action_repeat=1, resolution=(512,512), strip_reward=True)
    start = time.monotonic()
    try:
        view = AgentEnvView(env)
        obs = env.reset()
        mem = EpisodeMemory()
        mem.observe(snapshot(obs))
        s = snapshot(obs,mem)
        assert not any(s[k] for k in ('log','wooden_sword','wooden_pickaxe','meat'))
        spawn = [s[k] for k in ('x','y','z')]
        print(version,seed,spawn,flush=True)
        tracker = TaskTracker(get_task('survive_day'))
        tracker.start(s,mem)
        counts, phases = Counter(), Counter()
        stage = last_phase = None
        next_sample = checkpoint = 0
        t = 0
        with (folder/'decisions.jsonl').open('x',buffering=1) as log:
            while True:
                deciding = not agent.queue
                cmd = agent(obs,view)
                if deciding:
                    assert agent.prev_state['ticks']==t
                    row = decision(agent,s,t)
                    phases[agent.phase] += 1
                    counts[agent.stage] += 1
                    if (agent.stage!=stage or t>=next_sample or agent.pending=='attack' or
                            (agent.phase!=last_phase and agent.phase in
                             ('chop','seek_drop','swim_out','bank','route_scan','landing','inspect','avoid_lava'))):
                        Image.fromarray(obs['pov']).save(folder/f'{t}.png',compress_level=1)
                        row['frame']=True
                        next_sample=t+(800 if agent.stage=='inside' else 48)
                    if agent.stage!=stage or t>=checkpoint:
                        print(t,agent.stage,agent.phase,s['life'],s['food'],s['log'],s['meat'],tracker.score,
                              agent.risk_reason,flush=True)
                        checkpoint=t+800
                    stage,last_phase=agent.stage,agent.phase
                    log.write(json.dumps(row,default=lambda a:a.item())+'\n')
                obs,_,done,info = env.step(cmd)
                t+=1
                assert t==info['survival_steps']
                if not agent.queue or done:
                    elapsed=t-mem.ticks
                    mem.ticks=t
                    mem.decisions+=1
                    after=snapshot(obs,mem)
                    mem.finish_macro(agent.pending,s,after)
                    if agent.pending=='seal_above' and any(after[k]<s[k] for k in ('dirt','cobblestone')):
                        mem.sealed+=1
                    if agent.pending=='place_table' and after['crafting_table']<s['crafting_table']:
                        mem.place_table(s)
                    mem.observe(after)
                    s=snapshot(obs,mem)
                    tracker.update(s,agent.pending,elapsed,final=done)
                if done:
                    break
        Image.fromarray(obs['pov']).save(folder/f'{t}.png')
        result=dict(tracker.summary(),seed=seed,version=version,spawn=spawn,ticks=t,
                    alive=bool(info['alive']),completed=bool(info['survived_day']),
                    life=s['life'],food=s['food'],min_hp=tracker.min_life,stage=stage,
                    reason=agent.risk_reason,stage_counts=counts,phases=phases,
                    seconds=round(time.monotonic()-start,1))
        (folder/'result.json').write_text(json.dumps(result,indent=2,default=lambda a:a.item()))
        print('finished',result,flush=True)
    finally:
        env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('index',type=int,choices=range(len(DAY)))
    p.add_argument('--run',default='day_v1')
    args=p.parse_args()
    dest=OUT/args.run
    freeze(dest,dict(episodes=[list(x) for x in DAY],mode='survive_day'),[])
    version,seed=DAY[args.index]
    assert seed not in EVAL_SEEDS
    folder=dest/f'{version}_{seed}'
    if not (folder/'result.json').exists():
        run(version,seed,folder)
