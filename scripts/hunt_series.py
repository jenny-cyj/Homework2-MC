"""Balanced repetitions of the existing 3-block, 400-tick animal encounters."""
import argparse
from itertools import permutations
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

ARMS=('N1','N1+B','N1.1+B')
SPECIES=('chicken','sheep','pig','cow')
ORDERS=tuple(permutations(ARMS))
RUN='hunt_series_v1'


def schedule():
    cases=[]
    for i,order in enumerate(ORDERS):
        for j,animal in enumerate(SPECIES):
            for idx,version in enumerate(order):
                cases.append(dict(round=i+1,lane=animal,version=version,position=idx+1,
                                  worker=(j-i)%len(SPECIES)))
    return cases


def key(case):
    return "{lane}_{round}_{version}".format(**case)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('worker',type=int,choices=range(len(SPECIES)))
    p.add_argument('--run',default=RUN)
    args=p.parse_args()
    from scripts.navigation_course import (NavCourse,trial,SEED,LIMITS,PREY,OUT,freeze,
        require_java8,ensure_display,torch,SurviveDayWrapper)
    dest=OUT/args.run
    cases=schedule()
    freeze(dest,dict(cases=cases,limits={k:LIMITS[k] for k in SPECIES},items=PREY,seed=SEED),
           ['hunt_series.py','navigation_course.py','h5_course.py','h3_handoff.py'])
    todo=[c for c in cases if c['worker']==args.worker and
          not (dest/key(c)/'result.json').exists()]
    if not todo:
        return
    torch.set_num_threads(1)
    require_java8()
    ensure_display()
    env=SurviveDayWrapper(NavCourse(SEED,resolution=(512,512)).make(),action_repeat=1,strip_reward=True)
    try:
        for case in todo:
            print('case',case,flush=True)
            trial(env,case['lane'],case['version'],dest/key(case))
    finally:
        env.close()


if __name__=='__main__':
    main()
