"""Short, paired field checks of daytime navigation. Never scores full days."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc_rl.day_guard import GuardedDayController
from mc_rl.day_vision import DayVision
from mc_rl.display import ensure_display
from mc_rl.macros import MACRO_INDEX
from mc_rl.prey_guard import GuardedPrey
from mc_rl.render import save_replay, render_replay
from mc_rl.task_env import TaskEnv
from mc_rl.wood_runs import sources
from runs.route4.play import factory, day_state
from survive_day import EVAL_SEEDS
from survive_day.survive_specs import require_java8

OUT = ROOT / 'runs/route4/p0/safety'
LIMIT = 3600


def run(version, seed):
    manifest = json.loads((ROOT/'runs/teacher_v2/ready/manifest.json').read_text())
    if seed in set(EVAL_SEEDS).union(*manifest['raw_seeds'].values()):
        raise ValueError('Reserved seed')
    folder = OUT/version
    folder.mkdir(exist_ok=True, parents=True)
    tag = f'prefix_{seed}'
    dest = folder/(tag+'.json')
    if dest.exists():
        raise FileExistsError(dest)
    require_java8()
    ensure_display()
    torch.set_num_threads(1)
    cls = GuardedDayController
    files = [f for f in sources('control_day_guard') if f.suffix == '.py']
    if version != 'guard':
        from mc_rl.day_safety import SafetyDay
        cls = SafetyDay
        files.append(ROOT/'mc_rl/day_safety.py')
    if version == 'memory':
        from mc_rl.bank_memory import MemoryDay
        cls = MemoryDay
        files.append(ROOT/'mc_rl/bank_memory.py')
    weights = [ROOT/'weights'/f'{n}.torchscript' for n in ('trunk', 'prey')]
    hashes = {str(f.relative_to(ROOT)):sha256(f.read_bytes()).hexdigest()
              for f in files+weights+[ROOT/'mc_rl/day_vision.py',Path(__file__).resolve()]}
    agent = cls(DayVision(weights[0]), GuardedPrey(DayVision(weights[1])))
    env = TaskEnv(factory, action_repeat=8, record=True, record_every=4, pov_size=512)
    states = []
    try:
        obs = env.reset('survive_day',seed)
        print('start',version,seed,env.mem.spawn,flush=True)
        done = False
        inside = 0
        while not done and env.mem.ticks < LIMIT and inside < 20:
            s = env.state
            macro = agent.choose(obs,s)
            index = MACRO_INDEX[macro]
            assert obs['mask'][index]
            key = agent.phase in ('bank','strike','site','relocate') or getattr(agent,'hazard',None)
            if key and env.trace[-1]['ticks'] != env.mem.ticks:
                env.frames.append(obs['pov'].copy())
                env.trace.append(dict(states[-1],reward=0))
            obs,_,done,info = env.step(index)
            state = day_state(env,agent.stage,agent.phase,macro,info['newly'])
            state.update(hazard=getattr(agent,'hazard',None),target=agent.target,
                         risk=agent.risk_reason, retired=agent.retired)
            states.append(state)
            inside = inside+1 if agent.stage=='inside' else 0
            if key or info['newly'] or len(states)%50==0:
                print(env.mem.ticks,agent.stage,agent.phase,macro,state['hazard'],
                      'hp',state['life'],'y',round(state['y'],2),'air',state['air'],'meat',state['meat'],flush=True)
        row = env.episode_summary(not bool(env.state['alive']))
        row.update(prefix_only=True,limit=LIMIT,model=version,start=list(env.mem.spawn),
                   files=hashes,seed=seed)
        (folder/(tag+'.states')).write_text(json.dumps(states))
        print('finished prefix',seed,row['survival_steps'],row['collected'],flush=True)
    finally:
        env.close()
    path=save_replay(str(folder),tag,dict(frames=np.stack(env.frames),trace=env.trace,episode=row,seed=seed))
    render_replay(path)
    dest.write_text(json.dumps(row,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('version',choices=['guard','safety','memory'])
    parser.add_argument('seed',type=int)
    args=parser.parse_args()
    run(args.version,args.seed)
