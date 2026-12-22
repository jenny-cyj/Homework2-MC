"""H5.1 on 20 new development worlds. Reuse the frozen H5 handover and budget."""
import argparse
from datetime import datetime
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import h5_handoff as h5
from mc_rl.side_path import SidePathAim

drill = h5.drill
SEEDS = list(range(294001, 294021))
DEST = drill.OUT/'handoff_h51_new'


def freeze():
    manifest = json.loads((ROOT/'runs/teacher_v2/ready/manifest.json').read_text())
    used = set(drill.EVAL_SEEDS).union(drill.SEEDS, *manifest['raw_seeds'].values())
    if used.intersection(SEEDS):
        raise ValueError('Seed overlaps an earlier set')
    old = json.loads((h5.DEST/'plan.json').read_text())
    files = old['files'].copy()
    for name in ['mc_rl/side_path.py', 'mc_rl/field_expert.py', 'mc_rl/task_env.py',
                 'mc_rl/privileged.py', 'mc_rl/expert.py', 'scripts/h51_handoff.py',
                 'scripts/run_h51_handoff.sh', 'runs/bc_plus/env.sh',
                 'survive_day/survive_specs.py', 'survive_day/wrappers.py']:
        files[name] = h5.digest(ROOT/name)
    for name, expected in files.items():
        if h5.digest(ROOT/name) != expected:
            raise RuntimeError('H5 baseline changed: '+name)
    plan = dict(version='H5.1', seeds=SEEDS, files=files, search=drill.SEARCH,
                base_limit=h5.BASE_LIMIT, increment=h5.EXTRA, limit=h5.MAX_LIMIT,
                primary='meat by adaptive stop among handovers', secondary='meat by 600 and all attempts',
                attempts='first complete attempt per world including no handover; retry infrastructure failures only',
                command='bash scripts/run_h51_handoff.sh', python=sys.version)
    DEST.mkdir(exist_ok=True, parents=True)
    path = DEST/'plan.json'
    if not path.exists():
        for name in files:
            if name.endswith('.torchscript'):
                continue
            copy = DEST/'snapshot'/name
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT/name, copy)
        info = dict(created=datetime.now().astimezone().isoformat(),
                    git=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip())
        with path.open('x') as f:
            json.dump(dict(plan, **info), f, indent=2)
    saved = json.loads(path.read_text())
    if any(saved[k] != v for k,v in plan.items()):
        raise RuntimeError('H5.1 plan changed')


def run():
    drill.torch.set_num_threads(1)
    drill.require_java8()
    drill.ensure_display()
    agent = SidePathAim(h5.DayVision(ROOT/'weights/trunk.torchscript'),
                        h5.GuardedPrey(h5.DayVision(ROOT/'weights/prey.torchscript')))
    env = drill.Approach(drill.make_world, action_repeat=8, pov_size=512)
    original = drill.DEST, drill.student
    try:
        drill.DEST, drill.student = DEST, h5.student
        for seed in SEEDS:
            with (DEST/f'{seed}.lock').open('a') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                folder = DEST/str(seed)
                if (folder/'result.json').exists():
                    continue
                if folder.exists():
                    folder.rename(DEST/f'incomplete_{seed}_{datetime.now():%Y%m%d_%H%M%S}')
                print(datetime.now(), 'H5.1 start', seed, flush=True)
                agent.reset()
                drill.run(env, agent, seed)
    finally:
        drill.DEST, drill.student = original
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    freeze()
    if not args.freeze:
        run()
