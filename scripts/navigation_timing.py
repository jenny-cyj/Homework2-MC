"""Run the movement-duration correction on the regression map that exposed the issue."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.navigation_day import DAY, OUT, EVAL_SEEDS, freeze, run


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default='timing_v1')
    dest = OUT/parser.parse_args().run
    seed = 8207
    assert seed not in EVAL_SEEDS and ('N1+B',seed) in DAY
    freeze(dest,dict(episodes=[['N1.1+B',seed]],mode='survive_day'),['navigation_timing.py'])
    folder = dest/f'N1.1+B_{seed}'
    if not (folder/'result.json').exists():
        run('N1.1+B',seed,folder)
