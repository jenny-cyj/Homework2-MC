"""Short independent field-teacher trials. Privileged state stays in the teacher."""
import argparse
from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import collect_hd
from mc_rl.display import ensure_display
from survive_day.constants import EVAL_SEEDS
from survive_day.survive_specs import require_java8

OUT = ROOT/'runs/route4/chase_v2/demos'
SEEDS = (193802,193803,193804)
BUDGET = 224


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed',type=int,choices=SEEDS)
    seed=parser.parse_args().seed
    m=json.loads((ROOT/'runs/teacher_v2/ready/manifest.json').read_text())
    assert seed not in set(EVAL_SEEDS).union(*m['raw_seeds'].values()) and seed%20!=1
    (OUT/'progress').mkdir(parents=True,exist_ok=True)
    require_java8()
    ensure_display()
    collect_hd.init(field=True)
    try:
        row=collect_hd.play((OUT,160+SEEDS.index(seed),'hunt',seed,BUDGET))
        print(seed,row['samples'],row['actions'],row['collected'],row['stop'])
    finally:
        collect_hd.env.close()


if __name__=='__main__':
    main()
