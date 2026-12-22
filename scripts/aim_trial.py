"""Development-only pursuit runs through the repeat-one public agent interface."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc_rl.day_vision import DayVision
from mc_rl.display import ensure_display
from mc_rl.features import snapshot
from mc_rl.local_chase import PursuitDay
from mc_rl.prey_guard import GuardedPrey
from mc_rl.render import save_replay
from mc_rl.task_env import RECORD_KEYS
from mc_rl.wood_runs import sources
from scripts.collect_pursuit import SEEDS
from survive_day import EVAL_SEEDS, make_env
from survive_day.eval import AgentEnvView
from survive_day.survive_specs import require_java8

OUT = ROOT/'runs/route4/aim'
LIMIT = 3600
VERSIONS = ('H0','H1','H2','H2M','H3')


def build(version):
    files = [f for f in sources('control_day_guard') if f.suffix == '.py']
    files += [ROOT/'mc_rl'/f'{n}.py' for n in ('agents','macros','features','day_vision',
              'day_safety','bank_memory','local_chase','chase_features')]
    weights = [ROOT/'weights'/f'{n}.torchscript' for n in ('trunk','prey')]
    args = DayVision(weights[0]),GuardedPrey(DayVision(weights[1]))
    if version == 'H0':
        agent = PursuitDay(*args)
    else:
        from mc_rl.fast_aim import FastAim
        files.append(ROOT/'mc_rl/fast_aim.py')
        if version=='H3':
            from mc_rl.prey_track import TrackedAim
            files.append(ROOT/'mc_rl/prey_track.py')
            agent = TrackedAim(*args)
        else:
            agent = FastAim(*args, fine=version in ('H2','H2M'),moving=version=='H2M')
    hashes = {str(f.relative_to(ROOT)):sha256(f.read_bytes()).hexdigest()
              for f in files+weights+[Path(__file__).resolve()]}
    return agent,hashes


def run(version,seed):
    manifest = json.loads((ROOT/'runs/teacher_v2/ready/manifest.json').read_text())
    if seed in set(EVAL_SEEDS).union(SEEDS,*manifest['raw_seeds'].values()):
        raise ValueError('Reserved seed')
    folder = OUT/version
    folder.mkdir(parents=True,exist_ok=True)
    tag = f'prefix_{seed}'
    dest = folder/(tag+'.json')
    if dest.exists():
        raise FileExistsError(dest)
    require_java8()
    ensure_display()
    torch.set_num_threads(1)
    agent,hashes = build(version)
    env = make_env(seed,action_repeat=1,strip_reward=True,resolution=(512,512))
    view = AgentEnvView(env)
    frames,trace,decisions = [],[],[]
    tick,held,done = 0,False,False
    min_hp,min_air,hunt_hp = 20,300,None
    after = set()

    def record():
        if trace and trace[-1]['ticks']==tick:
            return
        frames.append(obs['pov'].copy())
        item = {k:s[k] for k in RECORD_KEYS if k!='ticks'}
        item.update(ticks=tick,air=s['air'],macro=agent.pending or 'reset',
                    phase=agent.phase,stage=agent.stage,newly=[],reward=0,score=0)
        trace.append(item)

    try:
        obs = env.reset()
        started = time.monotonic()
        s = snapshot(obs)
        print('start',version,seed,[s[k] for k in ('x','y','z')],flush=True)
        record()
        while not done and tick < LIMIT and not s['meat'] and not agent.retired:
            choosing = not agent.queue
            begin = time.perf_counter()
            action = agent(obs,view)
            ms = (time.perf_counter()-begin)*1000
            strike = bool(action['attack']) and not held and agent.stage=='hunt'
            held = bool(action['attack'])
            if choosing:
                assert agent.prev_state['ticks']==tick
                d = dict(tick=tick,stage=agent.stage,phase=agent.phase,macro=agent.pending,
                         target=agent.target if agent.stage=='hunt' else None,
                         forward=bool(action['forward']),proposal=getattr(agent,'proposed_move',None),
                         association=getattr(agent,'association',None),
                         hazard=getattr(agent,'hazard',None),strike=strike,ms=round(ms,3),
                         planned=len(agent.queue)+1, camera=np.asarray(action['camera']).tolist(),
                         **{k:s[k] for k in ('x','y','z','pitch','yaw','life','air','meat','hand')})
                decisions.append(d)
            if not choosing:
                assert np.allclose(action['camera'],d['camera']) or agent.stage!='hunt'
            if strike:
                assert choosing and agent.phase=='strike'
                after.update([tick+4,tick+8,tick+16])
            if (tick%32==0 or strike or tick in after or
                    (choosing and (d['hazard'] or d['target'] or d['association']))):
                record()
            if tick%200==0 or strike or (choosing and d['hazard']):
                print(tick,agent.stage,agent.phase,agent.pending,'hp',s['life'],'meat',s['meat'],
                      'decisions',len(decisions),flush=True)
            obs,_,done,info = env.step(action)
            tick += 1
            assert info['survival_steps']==tick
            s = snapshot(obs,agent.mem)
            min_hp,min_air = min(min_hp,s['life']),min(min_air,s['air'])
            if agent.stage=='hunt':
                hunt_hp = s['life'] if hunt_hp is None else min(s['life'],hunt_hp)
            if s['meat'] or s['life']<d['life'] and tick%8==0:
                record()
        record()
        row = dict(task='hunt',success=bool(s['meat']),model=version,seed=seed,files=hashes,limit=LIMIT,
                   action_repeat=1,prefix_only=True,start=agent.mem.spawn,survival_steps=tick,
                   collected={'meat':int(s['meat'])},life=s['life'],food=s['food'],min_hp=min_hp,
                   min_air=min_air,hunt_hp=hunt_hp,retired=agent.retired,risk=agent.risk_reason,
                   died=not bool(s['alive']) or not info.get('alive',True),done=bool(done),
                   sword=s['wooden_sword'],pick=s['wooden_pickaxe'],decisions=len(decisions),
                   strikes=sum(r['strike'] for r in decisions),seconds=round(time.monotonic()-started,2))
        (folder/(tag+'.states')).write_text(json.dumps(decisions))
        print('finished',tick,row['collected'],row['strikes'],row['risk'],flush=True)
    finally:
        env.close()
    save_replay(str(folder),tag,dict(frames=np.stack(frames),trace=trace,episode=row,seed=seed))
    dest.write_text(json.dumps(row,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('version',choices=VERSIONS)
    parser.add_argument('seed',type=int)
    args = parser.parse_args()
    run(args.version,args.seed)
