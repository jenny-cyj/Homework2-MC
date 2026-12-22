"""Freeze H3 once, run one prefix per unseen development map, resume setup failures."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'runs/route4/aim'
DIR = OUT/'holdout'
SEEDS = list(range(193901,193911))


def freeze():
    sys.path.insert(0,str(ROOT))
    from scripts.aim_trial import EVAL_SEEDS, SEEDS as extra, build, LIMIT
    manifest = json.loads((ROOT/'runs/teacher_v2/ready/manifest.json').read_text())
    assert not set(SEEDS).intersection(set(EVAL_SEEDS).union(extra,*manifest['raw_seeds'].values()))
    _,files = build('H3')
    assert files==json.loads((OUT/'H3/prefix_193702.json').read_text())['files']
    assert not any((OUT/f'H3/prefix_{s}.json').exists() for s in SEEDS)
    for f in [*files,'scripts/h3_holdout.py','runs/bc_plus/env.sh']:
        if f.endswith('.torchscript'):
            continue
        dest = DIR/'snapshot'/f
        dest.parent.mkdir(exist_ok=True,parents=True)
        shutil.copy2(ROOT/f,dest)
    plan = dict(seeds=SEEDS,model='H3',limit=LIMIT,action_repeat=1,pov=512,
                primary='inventory meat >= 1',end=['meat','retired','done','limit'],
                valid_per_seed=1,attempts='retry launch errors only, preserve valid failures',
                background_filter=False,created=datetime.now().astimezone().isoformat(),
                git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                python=sys.version,files=files,command='python scripts/aim_trial.py H3 SEED')
    with (DIR/'plan.json').open('x') as f:
        json.dump(plan,f,indent=2)


def run(seed):
    dest = OUT/f'H3/prefix_{seed}.json'
    if dest.exists():
        return True
    for n in range(1,4):
        path = DIR/f'{seed}.{n}.log'
        if path.exists():
            if '\nstart ' in path.read_text():
                return False
            continue
        for name,digest in plan['files'].items():
            assert sha256((ROOT/name).read_bytes()).hexdigest()==digest
        print(datetime.now(),seed,'launch',n,flush=True)
        with path.open('x') as log:
            result = subprocess.run([sys.executable,'-u','scripts/aim_trial.py','H3',str(seed)],
                                    stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
        if not result.returncode and dest.exists():
            data=json.loads(dest.read_text())
            assert data['files']==plan['files']
            print(datetime.now(),seed,'finished',data['survival_steps'],data['collected'],flush=True)
            return True
        if '\nstart ' in path.read_text():
            break
        time.sleep(8)
    print(seed,'needs inspection',flush=True)
    return False


if __name__=='__main__':
    os.chdir(ROOT)
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='-1')
    if not (DIR/'plan.json').exists():
        freeze()
    plan=json.loads((DIR/'plan.json').read_text())
    assert plan['seeds']==SEEDS
    with ThreadPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(run,SEEDS))
    sys.exit(0 if all(results) else 1)
