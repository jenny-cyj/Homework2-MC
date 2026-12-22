"""Matched pre/post check of pitched pursuit vetoes on known development maps."""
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
from mc_rl.day_lookdown import LookDownDay, ShoreDay
from mc_rl.day_safety import GroundView
from mc_rl.day_vision import DayVision
from mc_rl.forager import water_ahead
from mc_rl.prey_guard import GuardedPrey
from mc_rl.macros import MACRO_INDEX
from mc_rl.task_env import TaskEnv
from mc_rl.display import ensure_display
from mc_rl.wood_runs import sources
from runs.route4.play import factory
from survive_day import EVAL_SEEDS
from survive_day.survive_specs import require_java8


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'runs/route4/b_review/lookdown'
OLD = OUT/'shore1/shore/day_lookdown.py'
OLD_HASH = '7d1ca13e7ce0462e62dff600b79bc1a12ab15de3ceb3735746b96c4c0d6f8f0a'
TRIALS = [('hunt', 193506), ('hunt', 193604), ('hunt', 193504), ('beach', 193506)]
CHALLENGE = [('pickup', 193506, 'before'), ('pickup', 193506, 'after'),
             *[(scenario, seed, 'guard') for scenario, seed in TRIALS[1:]]]
LIMIT = 640
NAV_TRIALS = [('wade', 193506), ('hunt', 193604), ('pickup', 193506),
              ('beach', 193506), ('hunt', 193504)]
NAV_LIMIT = 352


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference():
    if checksum(OLD) != OLD_HASH:
        raise ValueError('The pre-patch snapshot does not match the archived plan')
    from runs.route4.b_review.lookdown.shore1.shore.day_lookdown import ShoreDay as Previous
    return Previous


def initialize(policy, trunk, animals, scenario):
    agent = policy(trunk, GuardedPrey(animals))
    agent.hunting = True
    if scenario == 'beach':
        # Approach the coast before looking for prey. Never force a forward move.
        agent.scan_left = 0
        agent.avoid = 16
    return agent


def approach(s):
    """Fixed setup on this development beach only. No water detector or target selection."""
    if s['z'] < -26:
        return 'forward_jump'
    if s['z'] < -20.5:
        return 'forward'
    if s['pitch'] < 29:
        return 'look_down'
    return None


def wade(s):
    """Controlled shallow-water start on the development beach. Stop at a
    fixed height, distance or time bound, without changing the game state.
    """
    if s['y'] < 62.65 or s['z'] > -10 or s['air'] < 300 or s['ticks'] >= 240:
        return None
    return 'forward_jump' if s['z'] < -26 else 'forward'


def play(env, agents, active, folder, scenario, seed):
    folder.mkdir()
    obs = env.reset('survive_day', seed)
    spawn = list(env.mem.spawn)
    print(folder, 'spawn', spawn, flush=True)
    agent = agents[active]
    other, = [controller for key, controller in agents.items() if key != active]
    navigation = active in ('v1','v2')
    limit = NAV_LIMIT if navigation else LIMIT
    done, first, count = False, None, 0
    prepare = {'pickup':approach, 'wade':wade}.get(scenario)
    start = None if prepare else 0
    with (folder/'steps.csv').open('w', newline='') as stream:
        while not done and env.mem.ticks < limit:
            s, t, pov = env.state, env.mem.ticks, obs['pov']
            setup = prepare(s) if start is None else None
            if start is None and not setup:
                start = t
                if navigation:
                    limit = max(limit, t+224)
                # Mimic the memory immediately after a centered strike. Real
                # detections may override pickup. Do not inject observations.
                if scenario == 'pickup':
                    for controller in agents.values():
                        controller.bearing = s['yaw']
                        controller.pickup = 3
                        controller.strikes = 1
                print('handoff', t, s['x'], s['y'], s['z'], s['pitch'], flush=True)
            action = setup or agent.choose(obs, s)
            alt, alt_phase = '', ''
            if not setup and first is None:
                alt = other.choose(obs, s)
                alt_phase = other.phase
                if alt != action:
                    first = t
                    print('first difference', t, action, alt, agent.phase, alt_phase, flush=True)
            if not obs['mask'][MACRO_INDEX[action]]:
                raise ValueError(action)
            view = GroundView(pov)
            row = {k:s[k] for k in 'ticks x y z pitch yaw life air food meat sky light'.split()}
            shore = getattr(agent, 'shore_log', {})
            row.update(action=action, phase='setup' if setup else agent.phase,
                       stage='setup' if setup else agent.stage,
                       other=alt, other_phase=alt_phase, risk=agent.risk_reason,
                       target=json.dumps(None if setup else agent.target), shore=json.dumps(shore),
                       water=int(water_ahead(pov)), path_water=int(view.water_path()),
                       water_turns=agent.water_turns, probe='{}')
            if navigation:
                row.update(probe=json.dumps(getattr(agent,'probe_log', {})),
                           nav=json.dumps(getattr(agent,'nav_log', {})))
            Image.fromarray(pov).save(folder/f'{t}.png', compress_level=1)
            obs, _, done, _ = env.step(MACRO_INDEX[action])
            row.update(end=env.mem.ticks, end_hp=env.state['life'], end_air=env.state['air'],
                       end_x=env.state['x'], end_y=env.state['y'], end_z=env.state['z'],
                       end_meat=env.state['meat'])
            if count == 0:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            count += 1
            if navigation and agent.phase in ('swim_out','route_end','route_walk','landing'):
                print(t, row['phase'], action, row['nav'], flush=True)
            if shore or row['end_air'] < 292 or count % 32 == 0:
                print(t, row['phase'], action, shore, row['end_air'], flush=True)
            if agent.stage in ('site', 'shelter', 'inside'):
                break
            if not navigation and scenario == 'pickup' and start is not None and env.mem.ticks >= start+112:
                break
    result = dict(active=active, seed=seed, scenario=scenario, spawn=spawn, first=first,
                  handoff=start,
                  decisions=count, end=env.mem.ticks, end_stage=agent.stage, done=done,
                  meat=env.state['meat'], stopped=agent.risk_reason)
    (folder/'result.json').write_text(json.dumps(result, indent=2))
    print('finished', result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('active', choices=['before','after','challenge','v1','v2'])
    parser.add_argument('--run', required=True)
    parser.add_argument('--only', nargs='+', choices=[f'{m}_{s}' for m,s in NAV_TRIALS],
                        help='Subset of the navigation maps (v1 or v2 only)')
    args = parser.parse_args()
    navigation = args.active in ('v1','v2')
    if args.only and not navigation:
        parser.error('--only requires v1 or v2')
    if not args.run.isidentifier():
        parser.error('Invalid run name')
    manifest = json.loads((ROOT/'runs/teacher_v2/ready/manifest.json').read_text())
    reserved = set(EVAL_SEEDS).union(*manifest['raw_seeds'].values(), {193802,193803,193804})
    challenge = args.active == 'challenge'
    jobs = CHALLENGE if challenge else [(s, seed, args.active) for s, seed in TRIALS]
    if navigation:
        jobs = [(m, seed, args.active) for m, seed in NAV_TRIALS
                if not args.only or f'{m}_{seed}' in args.only]
    if any(seed in reserved for _, seed, _ in jobs):
        raise ValueError('Reserved seed')
    if navigation:
        from mc_rl.day_navigation import NavigationDay
        policies = {'v1':LookDownDay, 'v2':NavigationDay}
    else:
        policies = {'before':reference(), 'after':ShoreDay, 'guard':GuardedDayController}
    weights = [ROOT/'weights'/f'{name}.torchscript' for name in ('trunk','prey')]
    files = [p for p in sources('control_day_guard') if p.suffix == '.py']
    files += [ROOT/'mc_rl'/p for p in ['day_lookdown.py','day_safety.py','day_vision.py','macros.py']]
    files += [ROOT/'mc_rl/day_navigation.py' if navigation else OLD, Path(__file__).resolve()]
    hashes = {str(p.relative_to(ROOT)):checksum(p) for p in files+weights}
    plan = dict(trials=jobs if challenge else [[m,n] for m,n,_ in jobs],
                limit=NAV_LIMIT if navigation else LIMIT, repeat=8, resolution=512, files=hashes,
                commit=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
                active=args.active, args=sys.argv[1:], python=sys.version, torch=str(torch.__version__))
    root = OUT/args.run/args.active
    root.mkdir(parents=True, exist_ok=False)
    (root/'plan.json').write_text(json.dumps(plan, indent=2))
    (root/'source').mkdir()
    for p in files:
        shutil.copyfile(p, root/'source'/('before.py' if p == OLD else p.name))
    require_java8()
    ensure_display()
    torch.set_num_threads(1)
    trunk, animals = map(DayVision, weights)
    env = TaskEnv(factory, action_repeat=8, pov_size=512)
    try:
        for scenario, seed, active in jobs:
            group = ('guard','before') if active == 'guard' else ('before','after')
            if navigation:
                group = ('v1','v2')
            agents = {name:initialize(policies[name], trunk, animals, scenario) for name in group}
            arm = root/active if challenge else root
            arm.mkdir(exist_ok=True)
            play(env, agents, active, arm/f'{scenario}_{seed}', scenario, seed)
    finally:
        env.close()


if __name__ == '__main__':
    main()
