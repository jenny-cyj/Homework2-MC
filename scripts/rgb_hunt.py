"""Repeat the 24 N2 animal encounters with RGBNavigation, using the same CPU detectors."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.graded_course import schedule as graded_schedule
from scripts.graded_recheck import START
from scripts.hunt_series import key, SPECIES
from scripts.report_navigation import read

RUN = 'rgb_hunt_v1'
ARM = 'N2-RGB'


def schedule(version=ARM):
    return [dict(c, version=version) for c in graded_schedule() if c['lane'] in SPECIES]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('worker',type=int,choices=range(4))
    parser.add_argument('--version',choices=(ARM,'T1','T2','T3','T4'),default=ARM)
    parser.add_argument('--run')
    args = parser.parse_args()
    os.environ['MC_YOLO_DEVICE'] = 'cpu'
    from scripts.navigation_course import (NavCourse,trial,SEED,LIMITS,PREY,OUT,freeze,
        require_java8,ensure_display,torch,SurviveDayWrapper)
    dest = OUT/(args.run or (RUN if args.version==ARM else args.version.lower()+'_hunt_v1'))
    cases = schedule(args.version)
    tracking = {}
    if args.version in ('T3','T4'):
        from mc_rl.visual_tracking import metadata
        tracking = metadata(args.version)
    freeze(dest,dict(cases=cases,limits={k:LIMITS[k] for k in SPECIES},items=PREY,seed=SEED,
                     device='cpu',start=START,**tracking),
           ['rgb_hunt.py','graded_course.py','graded_recheck.py','hunt_series.py',
            'navigation_course.py','h5_course.py','h3_handoff.py'])
    todo = [c for c in cases if c['worker']==args.worker and not (dest/key(c)/'result.json').exists()]
    if not todo:
        return
    torch.set_num_threads(1)
    if tracking:
        import cv2
        cv2.setNumThreads(1)
    require_java8()
    ensure_display()
    env = SurviveDayWrapper(NavCourse(SEED,resolution=(512,512)).make(),action_repeat=1,strip_reward=True)
    try:
        for case in todo:
            folder = dest/key(case)
            for i in range(3):
                print('case',case,flush=True)
                trial(env,case['lane'],case['version'],folder)
                if read(folder/'result.json')['start']==START:
                    break
                # Preserve all nonstandard resets independently of the outcome.
                excluded = dest/'displaced'
                excluded.mkdir(exist_ok=True)
                folder.rename(excluded/(folder.name+'_'+str(i)))
            else:
                raise RuntimeError('Repeated pre-policy displacement')
    finally:
        env.close()


if __name__=='__main__':
    main()
