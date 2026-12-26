"""Run matched arms on development seeds. Resume from saved results."""
import argparse
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from survive_day.constants import EVAL_SEEDS

ROOT = Path(__file__).resolve().parents[1]
ARMS = {'A':'guard', 'B':'U1-no-mine', 'C':'U1'}
SEEDS = list(range(327411,327416))
DYNAMIC_ARMS = {'C':'U1', 'U':'U2'}
DYNAMIC_SEEDS = list(range(327416,327421))


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2))
    tmp.replace(path)


def prepare(dest, device, arms=ARMS, seeds=SEEDS):
    src = dest/'source'
    if set(seeds) & set(EVAL_SEEDS):
        raise ValueError('Reserved seeds')
    if not (dest/'plan.json').exists():
        files = [*ROOT.glob('mc_rl/*.py'), *ROOT.glob('survive_day/*.py'),
                 ROOT/'scripts/start_malmo_client.py',ROOT/'scripts/unified_day.py',
                 Path(__file__).resolve(),ROOT/'weights/trunk.torchscript',ROOT/'weights/prey.torchscript']
        hashes = {}
        for f in files:
            key = str(f.relative_to(ROOT))
            target = src/key
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copy2(f,target)
            hashes[key] = sha256(target.read_bytes()).hexdigest()
        save(dest/'plan.json',dict(arms=arms,seeds=seeds,device=device,files=hashes,
                                   repeat=1,resolution=512,task='survive_day',teacher=False))
    plan = json.loads((dest/'plan.json').read_text())
    if plan['device']!=device or plan['arms']!=arms or plan['seeds']!=seeds:
        raise ValueError('Plan changed')
    for key,value in plan['files'].items():
        if sha256((src/key).read_bytes()).hexdigest()!=value:
            raise ValueError('Snapshot changed: '+key)
    return src


def terminate(p):
    if p.poll() is None:
        os.killpg(p.pid,signal.SIGTERM)
        try:
            p.wait(20)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL)
            p.wait()


def batch(dest,device,dynamic=False):
    arms, seeds = (DYNAMIC_ARMS, DYNAMIC_SEEDS) if dynamic else (ARMS, SEEDS)
    src = prepare(dest,device,arms,seeds)
    env = dict(os.environ,PYTHONPATH=str(src),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1',DISPLAY='',LP_NUM_THREADS='2')
    running = {}
    jobs = [(a,s) for s in seeds for a in arms]
    attempts = dict.fromkeys(jobs,0)
    next_launch = 0
    try:
        while True:
            pending = []
            for a,s in jobs:
                job = a,s
                folder = dest/f'{a}_{s}'
                folder.mkdir(exist_ok=True)
                if job in running:
                    proc, trial, started = running[job]
                    heartbeat = trial/'progress.json'
                    last = heartbeat.stat().st_mtime if heartbeat.exists() else started
                    if proc.poll() is None and time.time()-last < 420:
                        continue
                    terminate(proc)
                    del running[job]
                    print('exit',job,proc.returncode,flush=True)
                    if (trial/'result.json').exists():
                        save(folder/'result.json',json.loads((trial/'result.json').read_text()))
                    elif attempts[job] >= 2:
                        (folder/'failed').write_text(trial.name)
                if not (folder/'result.json').exists() and attempts[job] < 2:
                    pending.append(job)
            if not running and not pending:
                break
            if len(running)<3 and pending and time.time() >= next_launch:
                a,s = pending[0]
                folder = dest/f'{a}_{s}'
                (folder/'failed').unlink(missing_ok=True)
                trial = folder/f'try{len(list(folder.glob("try*")))+1}'
                trial.mkdir()
                cmd = [sys.executable,'-u','scripts/start_malmo_client.py','scripts/unified_day.py',
                       arms[a],str(s),str(trial),'--device',device]
                with (trial/'client.log').open('w') as log:
                    proc = subprocess.Popen(cmd,cwd=src,env=env,stdout=log,stderr=subprocess.STDOUT,
                                            start_new_session=True)
                attempts[a,s] += 1
                running[a,s] = proc,trial,time.time()
                print('started',a,s,proc.pid,trial,flush=True)
                next_launch = time.time()+10
            save(dest/'running.json',dict(updated=time.time(),jobs=[
                dict(arm=a,seed=s,pid=p.pid,attempt=d.name,started=t)
                for (a,s),(p,d,t) in running.items()]))
            time.sleep(4)
    finally:
        for proc,_,_ in running.values():
            terminate(proc)
        save(dest/'running.json',dict(updated=time.time(),jobs=[]))
    if any(not (dest/f'{a}_{s}/result.json').exists() for a,s in jobs):
        raise SystemExit('Incomplete batch. Check failed client logs.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dest',type=Path)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--dynamic',action='store_true',help='Compare U1 and U2 on a separate seed set')
    args=parser.parse_args()
    args.dest.mkdir(parents=True,exist_ok=True)
    with (args.dest/'batch.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        batch(args.dest.resolve(),args.device,args.dynamic)
