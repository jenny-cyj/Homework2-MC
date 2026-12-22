"""One additional day on the paired map to isolate the contribution of B's V2."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.navigation_day import DAY, OUT, EVAL_SEEDS, freeze, run


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default='ablation_v1')
    dest = OUT/parser.parse_args().run
    seed = DAY[0][1]
    assert seed not in EVAL_SEEDS and ('guard',seed) in DAY and ('N1+B',seed) in DAY
    freeze(dest,dict(episodes=[['N1',seed]],mode='survive_day'),['navigation_ablation.py'])
    folder = dest/f'N1_{seed}'
    if not (folder/'result.json').exists():
        run('N1',seed,folder)
