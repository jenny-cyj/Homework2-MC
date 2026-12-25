"""Run or resume the three CLI baselines and four detector combinations on MineRL."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.report_vision_ablation import BASELINES, baseline, report
from scripts.vision_ablation import DETECTORS, EVAL_SEEDS


def snapshot(folder):
    """Keep a private copy of the controller and weights during the long run."""
    frozen = folder / 'frozen'
    if frozen.exists():
        if not (folder / 'revision.txt').exists():
            raise ValueError('Incomplete snapshot. Use a new directory.')
        return frozen
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True)
    (folder / 'revision.txt').write_text(revision)
    tmp = folder / 'snapshot.tmp'
    tmp.mkdir()
    for name in ('mc_rl', 'survive_day', 'baselines', 'scripts'):
        shutil.copytree(ROOT / name, tmp / name, ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(ROOT / 'submission.py', tmp)
    (tmp / 'weights').mkdir()
    for name in DETECTORS:
        shutil.copy2(ROOT / 'weights' / (name + '.torchscript'), tmp / 'weights')
    tmp.rename(frozen)
    return frozen


def run(folder, workers, delay=False):
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / 'run.lock').open('a')
    with lock, ThreadPoolExecutor(max_workers=workers) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = snapshot(folder)
        env = dict(os.environ, PYTHONPATH=str(frozen), OMP_NUM_THREADS='1',
                   OPENBLAS_NUM_THREADS='1', LP_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='-1')
        env.setdefault('JAVA_TOOL_OPTIONS', '-XX:ActiveProcessorCount=3 -XX:+UseSerialGC '
                       '-XX:MinHeapFreeRatio=15 -XX:MaxHeapFreeRatio=30')

        def call(logname, *args):
            if delay and args[0].endswith('.py'):
                args = (str(ROOT / 'scripts' / 'start_malmo_client.py'), *args)
            with (folder / (logname + '.log')).open('a') as log:
                return subprocess.run([sys.executable, '-u', *args], cwd=frozen, env=env,
                                      stdout=log, stderr=subprocess.STDOUT).returncode

        if call('snapshot', '-c', 'from pathlib import Path; from scripts.vision_ablation '
                'import freeze; freeze(Path(".."))'):
            raise RuntimeError('Check snapshot.log before resuming.')

        def cli(name):
            for attempt in range(3):
                done, _ = baseline(folder, name)
                seeds = [str(s) for s in EVAL_SEEDS if s not in done]
                if not seeds:
                    return
                filename = name if not done else f'{name}_resume_{time.time_ns()}'
                rc = call(name, 'scripts/mcrl.py', 'eval', '--agent', name, '--action-repeat',
                          '1', '--workers', '1', '--seeds', ','.join(seeds), '--run',
                          '../' + name, '--out', '../' + filename + '.json')
                if rc == 0:
                    return
                time.sleep(15)

        def vision(index):
            failures = 0
            while failures < 3:
                rc = call(f'vision{index}', 'scripts/vision_ablation.py', '--out', '..')
                if rc == 42:  # No unclaimed episodes.
                    return
                failures = 0 if rc == 0 else failures + 1
                if failures:
                    time.sleep(10)

        jobs = [pool.submit(cli, name) for name in BASELINES]
        jobs.extend(pool.submit(vision, i + 1) for i in range(workers))
        for job in jobs:
            job.result()
    report(folder, verify=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--delay-connect', action='store_true')
    args = parser.parse_args()
    run(args.folder.resolve(), args.workers, args.delay_connect)
