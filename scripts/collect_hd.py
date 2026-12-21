"""Collect 512px demonstrations, writing bounded chunks without duplicate replay frames."""
import argparse
import copy
from collections import Counter, defaultdict
import hashlib
import json
import multiprocessing as mp
from multiprocessing.util import Finalize
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.collect_key_demos import SkillExpert, effect_of, atomic_npz, goal_reached
from mc_rl.task_env import TaskEnv, make_base_factory
from mc_rl.tasks import get_task
from mc_rl.macros import MACROS
from survive_day.constants import EVAL_SEEDS

SIZE = 512
CHUNK = 64


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(path)


class NativeEnv(TaskEnv):
    def observation(self, raw):
        frame = raw['pov']
        if frame.shape != (SIZE, SIZE, 3) or frame.dtype != np.uint8:
            raise ValueError(f"Unexpected native frame {frame.shape}, {frame.dtype}")
        return super().observation(raw)


def init(field=False):
    global env
    factory = make_base_factory('minerl', privileged=True, action_repeat=8, resolution=(SIZE, SIZE))
    if field:
        from mc_rl.field_expert import FieldExpert
        teacher = FieldExpert()
    else:
        teacher = SkillExpert()
    env = NativeEnv(factory, expert=teacher, action_repeat=8, pov_size=SIZE, record=False)
    Finalize(None, env.close, exitpriority=10)


def play(job):
    root, index, name, seed, budget = job
    tag = f'{index:03d}_{name}_{seed}'
    folder = root / 'raw' / tag
    folder.mkdir(parents=True, exist_ok=True)
    result = folder / 'episode.json'
    if result.exists():
        row = json.loads(result.read_text())
        if all((folder/f).is_file() for f in row['chunks']):
            return row
    progress = root/'progress'/f'{tag}.json'
    task = copy.copy(get_task(name))
    if name == 'tools':
        task.stop_on_success = False
    env.expert.rng = np.random.default_rng(21000 + index)
    obs = env.reset(task, seed)
    start = time.monotonic()
    data = defaultdict(list)
    counts, effects = Counter(), Counter()
    sprint = []
    targeted = 0
    chunks = []
    reason = 'budget'
    goal = False

    def flush():
        if data:
            file = f'{len(chunks):04d}.npz'
            atomic_npz(folder/file, {k:np.stack(v) for k,v in data.items()})
            chunks.append(file)
            data.clear()

    for step in range(1, budget + 1):
        action = env.expert_action()
        macro = MACROS[action]
        ray = (env.priv or {}).get("ray") or {}
        if macro == "attack" and ray.get("hit") == "entity":
            targeted += 1
        before, events = env.state.copy(), dict(env.tracker.events)
        for key in ('vec','mask','pov'):
            data[key].append(obs[key].copy())
        obs, _, done, info = env.step(action)
        if macro == 'sprint_jump':
            distance = float(np.hypot(env.state["x"]-before["x"], env.state["z"]-before["z"]))
            sprint.append((distance, before["saturation"], env.state["saturation"], env.state["food"]))
        effect = effect_of(macro, before, env.state, events, env)
        for k,v in dict(labels=action, groups=seed, episode_ids=index,
                        ticks=int(before['ticks']), effects=bool(effect)).items():
            data[k].append(v)
        counts[macro] += 1
        if effect:
            effects[macro] += 1
        if step % CHUNK == 0:
            flush()
        if step % 32 == 0 or step == 1:
            write_json(progress, dict(task=name, seed=seed, steps=step, ticks=env.mem.ticks,
                                      macro=macro, got=dict(env.tracker.collected)))
        goal = goal_reached(env, 1)
        if done or (goal and name not in ('nightfall','survive_day','shelter')):
            reason = 'done' if done else 'goal'
            break
    flush()
    row = info.get('episode') or env.episode_summary(env.state['alive'] < .5)
    row.update(tag=tag, samples=step, budget=budget, stop=reason, goal=goal,
               split='val' if seed % 20 == 1 else 'train', chunks=chunks,
               actions=counts, effects=effects, seconds=round(time.monotonic()-start, 1))
    if sprint:
        row['sprint'] = dict(n=len(sprint),mean_distance=float(np.mean([s[0] for s in sprint])),
                             moved=sum(s[0] >= 1 for s in sprint),min_food=min(s[3] for s in sprint),
                             first_sat=sprint[0][1],min_sat=min(s[2] for s in sprint))
    row['attacks_at_entity'] = targeted
    write_json(result, row)
    if progress.exists():
        progress.unlink()
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--field', action='store_true', help='Use the updated teacher and full task horizons')
    args = p.parse_args()
    root = args.run.resolve()
    plan = json.loads(args.plan.read_text())
    forbidden = set(EVAL_SEEDS) | {3001,3002,7202,7203,7204,7302,7303,7304}
    if not plan or any(s in forbidden or b < 1 for t,s,b in plan):
        raise ValueError('Invalid budget or reserved seed')
    for job in plan:
        task = get_task(job[0])
        if args.field:
            job[2] = (task.horizon + 7) // 8 + 1
    (root/'progress').mkdir(exist_ok=True, parents=True)
    cfg = dict(size=SIZE, chunk=CHUNK, plan=plan, hashes={
        f: hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in
        ['scripts/collect_hd.py','scripts/collect_key_demos.py','mc_rl/expert.py','mc_rl/features.py']})
    if args.field:
        cfg['hashes']['mc_rl/field_expert.py'] = hashlib.sha256((ROOT/'mc_rl/field_expert.py').read_bytes()).hexdigest()
    path = root/'config.json'
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise ValueError('Plan or collector changed. Use a new output directory.')
    write_json(path, cfg)
    from survive_day.survive_specs import require_java8
    from mc_rl.display import ensure_display
    require_java8()
    ensure_display()
    jobs = [(root,i,*r) for i,r in enumerate(plan)]
    results = []
    with mp.get_context('spawn').Pool(args.workers, initializer=init, initargs=(args.field,)) as pool:
        for row in pool.imap_unordered(play, jobs):
            results.append(row)
            write_json(root/'summary.json', sorted(results, key=lambda r:r['tag']))
            print(len(results),len(plan),row['tag'],row['samples'],row['score'],row['success'],
                  row['stop'],row['collected'],flush=True)
        pool.close()
        pool.join()


if __name__ == '__main__':
    main()
