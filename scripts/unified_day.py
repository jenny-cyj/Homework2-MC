"""One fresh Minecraft client per development episode. No teacher or extra observations."""
import argparse
from collections import Counter, deque
import json
from pathlib import Path
import time

from PIL import Image
import torch

from mc_rl.display import ensure_display
from mc_rl.features import EpisodeMemory, snapshot
from mc_rl.navigation_agent import build
from mc_rl.tasks import TaskTracker, classify_death, get_task, sealed
from survive_day.constants import EVAL_SEEDS, INVENTORY_ITEMS
from survive_day.eval import AgentEnvView
from survive_day.scoring import completed_day
from survive_day.survive_specs import make_env


ITEMS = ('log', 'planks', 'stick', 'crafting_table', 'wooden_sword', 'wooden_pickaxe',
         'meat', 'cobblestone', 'coal', 'torch')
FIELDS = ('x', 'y', 'z', 'yaw', 'pitch', 'life', 'food', 'air', 'hand', 'sky', 'sealed') + ITEMS


def write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, default=float))
    tmp.replace(path)


def run(version, seed, out, device):
    if seed in EVAL_SEEDS:
        raise ValueError('Reserved seed')
    torch.set_num_threads(1)
    ensure_display()
    agent = build(version, device=device)
    start = time.monotonic()
    env = make_env(seed, action_repeat=1, resolution=(512,512), strip_reward=True)
    try:
        obs = env.reset()
        view = AgentEnvView(env)
        memory = EpisodeMemory()
        memory.observe(snapshot(obs))
        state = snapshot(obs, memory)
        if any(state[k] for k in INVENTORY_ITEMS) or obs['pov'].shape != (512,512,3):
            raise ValueError('Expected an empty inventory and 512 RGB')
        spawn = list(memory.spawn)
        tracker = TaskTracker(get_task('survive_day'))
        tracker.start(state, memory)
        first, stages, interventions = {}, Counter(), Counter()
        history = deque([state], maxlen=6)
        previous = None
        t = next_frame = 0
        print('spawn', seed, version, spawn, flush=True)
        with (out/'decisions.jsonl').open('x',buffering=1) as log:
            while True:
                decisions = agent.mem.decisions
                cmd = agent(obs,view)
                if agent.mem.decisions != decisions:
                    if agent.mem.ticks - len(agent.queue) != t+1:
                        raise RuntimeError('Agent clock mismatch')
                    if version.endswith('-no-mine') and agent.stage == 'mine':
                        raise RuntimeError('Mining ablation violated')
                    nav = getattr(agent,'nav_log',{})
                    p = getattr(agent,'proposal',None)
                    event = nav.get('event')
                    if agent.stage in ('surface','rescue') or agent.phase in ('bank','swim'):
                        interventions[agent.phase] += 1
                    elif event in ('yield','divert') or agent.phase == 'check_ground':
                        interventions[event or 'check_ground'] += 1
                    row = dict(t=t,stage=agent.stage,phase=agent.phase,macro=agent.pending,
                               proposed=p.action if p else None,nav=nav,target=agent.target,
                               planned=len(agent.queue)+1,**{k:state[k] for k in FIELDS})
                    if t >= next_frame or previous != agent.stage:
                        Image.fromarray(obs['pov']).save(out/f'{t}.jpg',quality=90)
                        row['frame'] = True
                        next_frame = t+(800 if agent.phase=='inside' else 80)
                    previous = agent.stage
                    log.write(json.dumps(row,default=float)+'\n')
                stages[agent.stage] += 1
                obs, _, done, info = env.step(cmd)
                t += 1
                if t != info['survival_steps']:
                    raise RuntimeError('Game clock mismatch')
                # The policy prepays queued actions. Use the actual game clock for scoring.
                memory.ticks = t
                memory.sealed = agent.mem.sealed
                state = snapshot(obs,memory)
                tracker.update(state,agent.pending,1,final=done)
                for key in ITEMS:
                    if state[key]:
                        first.setdefault(key,t)
                if state['wooden_sword'] and state['wooden_pickaxe']:
                    first.setdefault('tools',t)
                if sealed(tracker):
                    first.setdefault('sealed',t)
                for key in ('ate','torch_placed','table_placed'):
                    if tracker.events.get(key):
                        first.setdefault(key,t)
                if t%8 == 0 or done:
                    history.append(state)
                if t==1 or t%80==0 or done:
                    live = dict(version=version,seed=seed,spawn=spawn,ticks=t,stage=agent.stage,
                                phase=agent.phase,life=state['life'],min_hp=tracker.min_life,
                                food=state['food'],first=first,stage_ticks=stages,
                                safety_decisions=interventions,seconds=round(time.monotonic()-start,1))
                    write(out/'progress.json',live)
                    if t%800==0 or done:
                        print(t,agent.stage,agent.phase,state['life'],first,flush=True)
                if done:
                    break
        live.update(tracker.summary(),survival_steps=t,alive=bool(info['alive']),
                    survived_day=bool(info['survived_day']),
                    reason=getattr(agent,'retreat_reason',None) or agent.risk_reason,
                    death_estimate=None if info['alive'] else classify_death(list(history)),
                    transitions=list(getattr(agent,'events',[])))
        live['completed'] = completed_day(live)
        Image.fromarray(obs['pov']).save(out/f'{t}.jpg',quality=90)
        write(out/'result.json',live)
    finally:
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('version',choices=['guard','U1-no-mine','U1','U2-no-mine','U2'])
    parser.add_argument('seed',type=int)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    args = parser.parse_args()
    run(args.version,args.seed,args.folder,args.device)
