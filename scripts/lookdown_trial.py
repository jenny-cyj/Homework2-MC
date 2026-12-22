"""Short V0/V1 development runs, with every decision's *input* frame and outcome."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from PIL import Image
import torch

from mc_rl.day_guard import GuardedDayController
from mc_rl.day_vision import DayVision
from mc_rl.display import ensure_display
from mc_rl.forager import water_ahead
from mc_rl.macros import MACRO_INDEX
from mc_rl.prey_guard import GuardedPrey
from mc_rl.task_env import TaskEnv
from mc_rl.wood_runs import sources
from runs.route4.play import factory
from survive_day import EVAL_SEEDS
from survive_day.survive_specs import require_java8

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'runs/route4/b_review/lookdown'
LIMIT = 1440
HUNT_LIMIT = 480
SEEDS = (193506, 193502)


def play(env, controller, path, seed, hunt_only=False):
    obs = env.reset('survive_day', seed)
    print(path, 'spawn', env.mem.spawn, flush=True)
    limit = HUNT_LIMIT if hunt_only else LIMIT
    if hunt_only:
        # Exercise both navigation policies from spawn, without inventing tools.
        controller.hunting = True
    keys = 'ticks x y z pitch yaw life air food log meat wooden_sword wooden_pickaxe'.split()
    rows = []
    done = False
    with (path/'steps.csv').open('w', newline='') as log:
        while not done and env.mem.ticks < limit:
            state = env.state
            action = controller.choose(obs, state)
            if not obs['mask'][MACRO_INDEX[action]]:
                raise ValueError(action)
            t = env.mem.ticks
            row = {key:state[key] for key in keys}
            shore = getattr(controller, 'shore_log', {})
            if (not shore and controller.phase == 'bank' and controller.stage == 'hunt'
                    and water_ahead(obs['pov'])):
                shore = dict(source='level', suggested=action, held=False, turn=action)
            row.update(action=action,phase=controller.phase,stage=controller.stage,
                       shore=json.dumps(shore),
                       risk=controller.risk_reason,probe=getattr(controller,'probe_log',{}))
            if controller.stage=='hunt' or row['probe']:
                Image.fromarray(obs['pov']).save(path/f'{t}.png',compress_level=1)
            obs,_,done,_ = env.step(MACRO_INDEX[action])
            row.update(end=env.mem.ticks, end_y=env.state['y'], end_hp=env.state['life'],
                       end_x=env.state['x'], end_z=env.state['z'], end_air=env.state['air'])
            if not rows:
                writer = csv.DictWriter(log,fieldnames=row.keys())
                writer.writeheader()
            if shore or row['probe'] or len(rows)%40==0 or state['life']>env.state['life']:
                print(t,row['stage'],row['phase'],action,row['probe'],shore,row['end_hp'],flush=True)
            row['probe'] = json.dumps(row['probe'])
            writer.writerow(row)
            log.flush()
            rows.append(row)
            if controller.stage in ('site','shelter','inside'):
                break
    summary = dict(seed=seed,spawn=list(env.mem.spawn),end=env.mem.ticks,decisions=len(rows),
                   min_hp=min(r['end_hp'] for r in rows),end_stage=controller.stage,
                   stopped=controller.risk_reason,meat=env.state['meat'],repeat=8,
                   hunt_only=hunt_only, done=done)
    (path/'result.json').write_text(json.dumps(summary,indent=2))
    print('finished',summary,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('version', choices=['v0','v1','both','shore','pair','coast'],
                        help='pair toggles look-down, coast toggles water steering on 193506')
    parser.add_argument('--hunt-only', action='store_true',
                        help='Start directly in hunt mode with the real empty inventory')
    parser.add_argument('--run',default='pilot',type=str)
    args=parser.parse_args()
    coast = args.version == 'coast'
    seeds = (193506,) if coast else SEEDS
    if coast:
        args.hunt_only = True
    if not args.run.isidentifier():
        parser.error('Use a new run name without path separators')
    manifest=json.loads((ROOT/'runs/teacher_v2/ready/manifest.json').read_text())
    if set(seeds) & set(EVAL_SEEDS).union(*manifest['raw_seeds'].values()):
        raise ValueError('Reserved seed')
    require_java8()
    ensure_display()
    torch.set_num_threads(1)
    files=[f for f in sources('control_day_guard') if f.suffix=='.py']
    weights=[ROOT/'weights'/f'{name}.torchscript' for name in ('trunk','prey')]
    files.extend(weights+[ROOT/'mc_rl/day_vision.py', ROOT/'mc_rl/macros.py',Path(__file__).resolve()])
    controllers = {'v0': GuardedDayController}
    if args.version != 'v0':
        from mc_rl.day_lookdown import LookDownDay, ShoreDay
        controllers['v1'] = LookDownDay
        controllers['shore'] = ShoreDay
        files.extend([ROOT/'mc_rl/day_lookdown.py', ROOT/'mc_rl/day_safety.py'])
    versions = {'both': ['v1', 'v0'], 'pair': ['v1', 'shore'],
                'coast': ['shore', 'v0']}.get(args.version, [args.version])
    hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    commit = subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip()
    for version in versions:
        path = OUT/args.run/version
        path.mkdir(parents=True, exist_ok=False)
        plan = dict(seeds=seeds, limit=HUNT_LIMIT if args.hunt_only else LIMIT,
                    files=hashes, version=version, hunt_only=args.hunt_only, commit=commit,
                    args=sys.argv[1:], python=sys.version, torch=str(torch.__version__),
                    repeat=8, resolution=512)
        (path/'plan.json').write_text(json.dumps(plan, indent=2))
        for f in files:
            if f.suffix == '.py':
                shutil.copyfile(f, path/f.name)
    trunk=DayVision(weights[0])
    prey=DayVision(weights[1])
    env=TaskEnv(factory,action_repeat=8,pov_size=512)
    try:
        for version in versions:
            for seed in seeds:
                folder = OUT/args.run/version/str(seed)
                folder.mkdir()
                controller = controllers[version](trunk, GuardedPrey(prey))
                if coast:
                    # Both start facing the beach. Retain all normal movement vetoes.
                    controller.scan_left = 0
                    controller.avoid = 24
                play(env, controller, folder, seed, args.hunt_only)
    finally:
        env.close()


if __name__=='__main__':
    main()
