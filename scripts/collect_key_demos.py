"""Collect real, verified skill episodes without long idle tails or duplicated frames."""
import argparse
import copy
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from mc_rl.expert import Expert
from mc_rl.features import MEAT_ITEMS
from mc_rl.macros import MACROS
from mc_rl.render import save_replay, render_replay
from mc_rl.task_env import TaskEnv, make_base_factory
from mc_rl.tasks import get_task
from survive_day.constants import EVAL_SEEDS

ENV = None
ARGS = None


class SkillExpert(Expert):
    def act(self, state, priv, mem, tracker):
        # The tools task normally ends immediately after crafting the pickaxe.
        # Record the real equip action as a short continuation of that episode.
        if self.task.name == 'tools' and tracker.complete:
            return 'equip_pickaxe' if state['hand'] != 'wooden_pickaxe' else 'noop'
        return super().act(state, priv, mem, tracker)


def goal_reached(env, meals):
    if env.state['alive'] < 0.5:
        return False
    if env.task.name == 'eat':
        return env.tracker.events.get('ate', 0) >= meals
    if env.task.name == 'tools':
        return env.tracker.complete and env.state['hand'] == 'wooden_pickaxe'
    if env.task.name == 'torch':
        # A reachable coal vein can yield coal without yielding cobblestone.
        # The focused goal is actual torch crafting and placement, not waiting
        # indefinitely for a separate optional-to-this-collection stone sample.
        return all(key in env.tracker.done for key in ('torch', 'light'))
    return env.tracker.complete


def effect_of(name, before, after, events_before, env):
    recipes = {'craft_planks':'planks', 'craft_stick':'stick', 'craft_table':'crafting_table',
               'craft_pickaxe':'wooden_pickaxe', 'craft_sword':'wooden_sword', 'craft_torch':'torch'}
    if name in recipes:
        key = recipes[name]
        return after[key] > before[key]
    equipment = {'equip_sword':'wooden_sword', 'equip_pickaxe':'wooden_pickaxe'}
    if name in equipment:
        return after['hand'] == equipment[name]
    if name == 'equip_meat':
        return after['hand'] in MEAT_ITEMS
    event = {'eat':'ate', 'place_table':'table_placed', 'place_torch':'torch_placed'}.get(name)
    if event:
        return env.tracker.events.get(event, 0) > events_before.get(event, 0)
    if name == 'dig_down':
        return after['y'] < before['y'] - 0.5
    if name == 'seal_above':
        return after['sealed'] > before['sealed'] and after['sky'] < 0.5
    if name == 'chop':
        return any(after[k] > before[k] for k in ('log', 'cobblestone', 'coal'))
    return False


def atomic_npz(path, data):
    temporary = str(path) + '.tmp'
    with open(temporary, 'wb') as handle:
        np.savez_compressed(handle, **data)
    os.replace(temporary, path)


def init_worker(args):
    global ENV, ARGS
    ARGS = args
    os.environ.setdefault('LP_NUM_THREADS', '2')
    size = getattr(args, 'pov_size', 64)
    factory = make_base_factory(args.env, privileged=True, action_repeat=8, resolution=(size, size))
    ENV = TaskEnv(factory,
                  expert=SkillExpert(), action_repeat=8, pov_size=size, record=True, record_every=1)
    from multiprocessing.util import Finalize
    Finalize(None, ENV.close, exitpriority=10)


def run_job(job):
    job_id, name, seed = job
    run = Path(ARGS.run)
    split = 'validation' if seed % 20 == 1 else 'train'
    tag = f'{job_id:03d}_{name}_{seed}'
    path = run/'episodes'/f'{tag}.npz'
    result_path = path.with_suffix('.json')
    # A saved complete episode can be resumed without generating duplicate samples.
    if result_path.exists() and path.exists():
        saved = json.loads(result_path.read_text())
        if saved.get('pov_size', 64) != getattr(ARGS, 'pov_size', 64):
            raise ValueError('Existing episode uses a different resolution. Choose a separate run directory.')
        return saved
    task = copy.copy(get_task(name))
    task.stop_on_success = False  # Collection-only: support repeated meals and tool equip.
    if getattr(ARGS, 'horizon', None) is not None:
        task.horizon = ARGS.horizon
    ENV.expert.rng = np.random.default_rng(9000 + job_id)
    obs = ENV.reset(task, seed)
    data = {k:[] for k in ('vec','pov','mask','labels','groups','episode_ids','ticks','effects')}
    started = time.time()
    successful = False
    reason = 'decision_limit'
    error = None

    def dump():
        if data['labels']:
            atomic_npz(path, {k:np.stack(v) for k,v in data.items()})

    try:
        for step in range(ARGS.max_steps):
            label = ENV.expert_action()
            before = ENV.state.copy()
            events_before = dict(ENV.tracker.events)
            # Samples are appended only after the corresponding game step returned.
            next_obs, _, done, info = ENV.step(label)
            for key in ('vec','pov','mask'):
                data[key].append(obs[key].copy())
            data['labels'].append(label)
            data['groups'].append(seed)
            data['episode_ids'].append(job_id)
            data['ticks'].append(int(before['ticks']))
            data['effects'].append(effect_of(MACROS[label], before, ENV.state, events_before, ENV))
            obs = next_obs
            if goal_reached(ENV, ARGS.meals):
                successful, reason = True, 'skill_goal'
                break
            if done:
                reason = 'environment_or_task_end'
                break
            if (step + 1) % 50 == 0:
                dump()
                progress = {'job':job_id, 'task':name, 'seed':seed, 'decisions':step+1,
                            'ticks':ENV.mem.ticks, 'hand':ENV.state['hand'],
                            'inventory':{k:ENV.state[k] for k in ('log','planks','stick','wooden_sword','wooden_pickaxe','meat','coal','torch')},
                            'events':dict(ENV.tracker.events), 'last_macro':MACROS[label]}
                (run/'progress'/f'{tag}.json').write_text(json.dumps(progress))
    except Exception as exc:
        error = repr(exc)
        reason = 'error'
    finally:
        dump()
    reward, _ = ENV.tracker.update(ENV.state, 'noop', 0, ENV.priv, final=True)
    ENV.episode_return += reward
    result = ENV.episode_summary(ENV.state['alive'] < 0.5)
    result.update(job=job_id, pov_size=getattr(ARGS, 'pov_size', 64), split=split, goal_met=successful, collection_stop=reason,
                  collection_horizon=task.horizon,
                  error=error, samples=len(data['labels']), wall_seconds=round(time.time()-started,1),
                  data=str(path.relative_to(run)),
                  action_counts={MACROS[i]:int(n) for i,n in enumerate(np.bincount(data['labels'],minlength=len(MACROS))) if n},
                  effective_actions={MACROS[i]:int(n) for i,n in enumerate(np.bincount(
                      np.asarray(data['labels'],dtype=int)[np.asarray(data['effects'],dtype=bool)],minlength=len(MACROS))) if n})
    replay = save_replay(str(run), tag, {'frames':np.stack(ENV.frames), 'trace':ENV.trace,
                                      'episode':result, 'seed':seed})
    render_replay(replay)
    result_path.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    return result


def default_jobs():
    plan=[]
    def add(task, seeds):
        start = len(plan)
        plan.extend((start+i,task,s) for i,s in enumerate(seeds))
    # Start the long or missing skill chains first, then short verified episodes.
    add('eat', [1654,1041,1745,1921,1932,1547])
    add('torch', [1932,1041,1654,1421,1745])
    add('shelter', [1308,1041,1654,1421,1356,1921,1145,2021]*2)
    add('tools', [1654,1041,1932,1421,1650,1921,1745,1145,1356])
    add('craft', [1145,1041,1356,1921,1654])
    add('wood', [1356,1041,1654,1921,1145])
    # Interleave long and short skills so missing recipes do not wait for
    # every hunting episode to finish before collecting any shelter/tool data.
    groups = {task:[j for j in plan if j[1]==task]
              for task in ('eat','torch','shelter','tools','craft','wood')}
    ordered=[]
    while any(groups.values()):
        for task,queue in groups.items():
            if queue:
                _,_,seed=queue.pop(0)
                ordered.append((len(ordered),task,seed))
    return ordered


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True)
    p.add_argument('--env', choices=['minerl','mock'],default='minerl')
    p.add_argument('--pov-size', type=int, default=64)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--max-steps',type=int,default=650)
    p.add_argument('--horizon',type=int,default=None,
                   help='Collection-only tick limit; task tables and evaluation remain unchanged')
    p.add_argument('--meals',type=int,default=1)
    p.add_argument('--tasks',default='eat,torch,shelter,tools,craft,wood')
    p.add_argument('--plan',help='JSON array of [task, seed] pairs; overrides default plan')
    args=p.parse_args()
    if not 48 <= args.pov_size <= 512:
        p.error('pov-size must be between 48 and 512')
    config_path = Path(args.run)/'collection_config.json'
    if config_path.exists() and json.loads(config_path.read_text()).get('pov_size', 64) != args.pov_size:
        p.error('Existing collection uses a different resolution. Choose a separate run directory.')
    if min(args.workers,args.max_steps,args.meals)<1:
        p.error('workers, max-steps and meals must be positive')
    if args.horizon is not None and not 1 <= args.horizon <= 24000:
        p.error('--horizon must be between 1 and 24000')
    jobs=default_jobs() if not args.plan else [(i,t,int(s)) for i,(t,s) in enumerate(json.loads(Path(args.plan).read_text()))]
    jobs=[job for job in jobs if job[1] in args.tasks.split(',')]
    if not jobs or any(s in set(EVAL_SEEDS)|{3001,3002} for _,_,s in jobs):
        p.error('Use nonempty collection seeds disjoint from official and real validation seeds')
    run=Path(args.run)
    for name in ('episodes','progress'): (run/name).mkdir(parents=True,exist_ok=True)
    if args.env=='minerl':
        from survive_day.survive_specs import require_java8
        from mc_rl.display import ensure_display
        require_java8();ensure_display()
    config={**vars(args),'jobs':jobs,'expert_sha256':hashlib.sha256((ROOT/'mc_rl/expert.py').read_bytes()).hexdigest()}
    (run/'collection_config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2))
    (run/'expert_snapshot.py').write_bytes((ROOT/'mc_rl/expert.py').read_bytes())
    summaries=[]
    with open(run/'log.txt','a',buffering=1) as log:
        def report(msg):
            print(msg,flush=True);log.write(msg+'\n')
        report(f'Start {len(jobs)} skill episodes, {args.workers} workers; env={args.env}')
        with mp.get_context('spawn').Pool(args.workers,initializer=init_worker,initargs=(args,)) as pool:
            for result in pool.imap_unordered(run_job,jobs,chunksize=1):
                summaries.append(result)
                (run/'summary.json').write_text(json.dumps(summaries,ensure_ascii=False,indent=2))
                report(f"{len(summaries)}/{len(jobs)} {result['task']} seed={result['seed']} goal={result['goal_met']} score={result['score']} samples={result['samples']} effects={result['effective_actions']}")
            pool.close()
            pool.join()
        for summary in summaries:
            if summary['error']:
                report(f"Error in job {summary['job']}: {summary['error']}")


if __name__=='__main__':
    main()
