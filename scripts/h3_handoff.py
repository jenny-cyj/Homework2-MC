"""Development drill: natural spawns, armed FieldExpert approach, unmodified H3 finish."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc_rl.display import ensure_display
from mc_rl.expert import target_angles, wrap
from mc_rl.features import snapshot
from mc_rl.field_expert import FieldExpert
from mc_rl.macros import MACROS, MACRO_INDEX, expand
from mc_rl.privileged import ANIMALS, _build_handlers, set_world_seed
from mc_rl.task_env import TaskEnv
from scripts.aim_trial import build, OUT
from survive_day import EVAL_SEEDS
from survive_day.eval import AgentEnvView
from survive_day.survive_specs import SurviveDayEnvSpec, handlers, require_java8
from survive_day.wrappers import SurviveDayWrapper

SEEDS = [1745,193804,6105,1566,1041,6204,6202,6321,1650,6121,6103,6108]
SEARCH, LIMIT = 1200, 600
DEST = OUT/'handoff'
PUBLIC = ('pov','inventory','equipped_items','life_stats','location_stats')


def public(obs):
    return {k:obs[k] for k in PUBLIC}


def make_world(seed):
    extra = _build_handlers()

    class DrillSpec(SurviveDayEnvSpec):
        def create_agent_start(self):
            return [handlers.SimpleInventoryAgentStart([
                dict(type='wooden_sword',quantity=1),dict(type='wooden_pickaxe',quantity=1)])]

        def create_observables(self):
            return super().create_observables()+[cls() for cls in extra]

    spec = DrillSpec(seed,resolution=(512,512))
    env = SurviveDayWrapper(spec.make(),action_repeat=8,strip_reward=True)
    env.set_seed = lambda new: set_world_seed(env,new)
    return env


class Approach(TaskEnv):
    def observation(self,raw):
        self.raw = raw
        return public(raw)


def candidates(s,priv):
    options = []
    for e in priv['entities']:
        if e['name'] not in ANIMALS or abs(e['dy'])>1.8:
            continue
        y,p,d = target_angles(e['dx'],e['dy']+.6,e['dz'])
        options.append(dict(kind=e['name'],distance=d,dy=e['dy'],
                            yaw_error=wrap(y-s['yaw']),pitch_error=p-s['pitch']))
    return sorted(options,key=lambda a:a['distance'])


def ready(s,options):
    if s['hand']!='wooden_sword' or s['meat'] or s['life']<=10 or s['air']<292:
        return None
    return next((a for a in options if 2<=a['distance']<=6 and
                 abs(a['yaw_error'])<=22 and abs(a['pitch_error'])<=22),None)


def guide(env):
    s = env.state
    a = MACROS[env.expert_action()]
    # A close animal may be below the teacher's view. Never swing, even to clear leaves.
    if a=='attack':
        a = 'back'
    if a=='chop':
        a = 'forward_jump'
    assert all(not cmd.get('attack') for cmd in expand(a,s,8))
    return a


def save_frame(folder,t,obs):
    Image.fromarray(obs['pov']).save(folder/f'{t}.png',compress_level=1)


def student(world,raw,agent,folder):
    world.action_repeat = 1
    view = AgentEnvView(world)
    rows = []
    obs = public(raw)
    initial = snapshot(obs)
    assert initial['meat']==0 and initial['hand']=='wooden_sword' and initial['wooden_pickaxe']
    offset = world.steps
    low = initial['life']
    held = False
    attacks = []
    for t in range(LIMIT):
        deciding = t==0 or not agent.queue
        action = agent(obs,view)  # new view resets agent memory including queued commands
        strike = bool(action['attack']) and not held
        held = bool(action['attack'])
        if strike:
            assert deciding
            attacks.append(t)
        if deciding:
            assert agent.prev_state['ticks']==t
            save_frame(folder,t,obs)
            s = snapshot(obs)
            row = dict(t=t,stage=agent.stage,phase=agent.phase,macro=agent.pending,
                       target=agent.target if agent.stage=='hunt' else None,
                       hazard=agent.hazard,strike=strike,planned=len(agent.queue)+1,
                       forward=bool(action['forward']),camera=action['camera'].tolist(),
                       **{k:s[k] for k in ('x','y','z','pitch','yaw','life','hand','meat','air')})
            rows.append(row)
            if strike or t%200==0:
                print(folder.name,'H3',t,agent.phase,'life',s['life'],flush=True)
        raw,_,done,info = world.step(action)
        obs = public(raw)
        assert info['survival_steps']==offset+t+1
        s = snapshot(obs)
        low = min(low,s['life'])
        if s['meat'] or done or agent.retired or t+1==LIMIT:
            break
    save_frame(folder,t+1,obs)
    reason = ('meat' if s['meat'] else 'death' if not info['alive'] else
              'done' if done else agent.risk_reason or ('retired' if agent.retired else 'limit'))
    return dict(rows=rows,attacks=attacks,stop=reason,elapsed=t+1,meat=s['meat'],
                min_hp=low,final_hp=s['life'],initial_hp=initial['life'])


def run(env,agent,seed):
    folder = DEST/str(seed)
    folder.mkdir(exist_ok=True)
    start = time.monotonic()
    if env.base is not None:
        env.base.action_repeat = 8
    env.expert = FieldExpert(seed=seed)
    obs = env.reset('hunt',seed)
    print(seed,'spawn',env.state['x'],env.state['z'],env.state['hand'],flush=True)
    assert env.state['wooden_sword'] and env.state['wooden_pickaxe']
    history = []
    done = False
    while True:
        s = env.state
        options = candidates(s,env.priv)
        contact = ready(s,options)
        if done or s['meat'] or contact or s['ticks']>=SEARCH:
            break
        macro = guide(env)
        if s['ticks']%200==0:
            print(seed,'teacher',s['ticks'],macro,options[:1],flush=True)
        if s['ticks']%80==0:
            save_frame(folder,'guide_'+str(s['ticks']),obs)
        history.append(dict(t=s['ticks'],macro=macro,nearest=options[:1],
                            **{k:s[k] for k in ('x','y','z','life','hand','meat')}))
        obs,_,done,_ = env.step(MACRO_INDEX[macro])
    row = dict(seed=seed,teacher=history,search=s['ticks'],contact=None,
               setup_seconds=round(time.monotonic()-start,2))
    if done or s['meat'] or not contact:
        row['stop'] = 'preexisting_meat' if s['meat'] else 'setup_done' if done else 'no_contact'
        save_frame(folder,'no_contact',obs)
    else:
        print(seed,'handoff',s['ticks'],contact,flush=True)
        row['contact'] = contact
        row.update(student(env.base,env.raw,agent,folder))
    row['seconds'] = round(time.monotonic()-start,2)
    tmp = folder/'result.tmp'
    tmp.write_text(json.dumps(row))
    tmp.replace(folder/'result.json')
    print(seed,'finished',row['stop'],row.get('attacks'),row.get('meat'),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seeds',type=int,choices=SEEDS,nargs='+')
    args=parser.parse_args()
    assert not set(SEEDS).intersection(EVAL_SEEDS)
    torch.set_num_threads(1)
    require_java8()
    ensure_display()
    agent,files=build('H3')
    assert files==json.loads((OUT/'holdout/plan.json').read_text())['files']
    plan=dict(seeds=SEEDS,search=SEARCH,limit=LIMIT,files=files,
              script=sha256(Path(__file__).read_bytes()).hexdigest())
    DEST.mkdir(exist_ok=True,parents=True)
    plan_file=DEST/'plan.json'
    if not plan_file.exists():
        plan_file.write_text(json.dumps(plan,indent=2))
    assert plan==json.loads(plan_file.read_text())
    env=Approach(make_world,action_repeat=8,pov_size=512)
    try:
        for seed in args.seeds:
            if not (DEST/str(seed)/'result.json').exists():
                run(env,agent,seed)
    finally:
        env.close()


if __name__=='__main__':
    main()
