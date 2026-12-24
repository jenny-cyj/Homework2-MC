"""Single MineRL client. Reuse graph buffers but reset episode memory each trial."""
import argparse
import json
from pathlib import Path
import sys
import time
import cv2

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.navigation_course import (NavCourse,trial,SEED,LIMITS,PREY,OUT,freeze,
    require_java8,ensure_display,torch,SurviveDayWrapper,build)
from scripts.hunt_series import key
from scripts.graded_recheck import START
from mc_rl.visual_tracking import metadata
from scripts.benchmark_t4 import clips, run_clip, MockSurviveEnv, AgentEnvView


def schedule():
    cases=[]
    for n in (1,2):
        for version in (('T4C','T4C1') if n==1 else ('T4C1','T4C')):
            for lane in ('cow','pig','sheep','chicken'):
                cases.append(dict(lane=lane,version=version,round=n))
    return cases


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',default='graph_live_v1')
    p.add_argument('--pilot',action='store_true',help='Stop after the first four T4C games.')
    args=p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    require_java8()
    ensure_display()
    dest=OUT/args.run
    cases=schedule()
    freeze(dest,dict(cases=cases,limits={k:LIMITS[k] for k in PREY},items=PREY,seed=SEED,
           device='cuda',start=START,**metadata('T4')),
           ['live_graph_hunt.py','navigation_course.py','benchmark_t4.py','h5_course.py','h3_handoff.py'])
    todo=[c for c in (cases[:4] if args.pilot else cases) if not (dest/key(c)/'result.json').exists()]
    if not todo:
        return
    start=time.perf_counter()
    agent=build('T4C')
    # Check graph outputs before admitting any game, including on restarts.
    mock=MockSurviveEnv(action_repeat=1,privileged=False)
    try:
        ref=clips(2,24)['cow']
        if not all(r['match'] for r in run_clip(agent,AgentEnvView(mock),ref,{})):
            raise RuntimeError('Failed T4 recorded-action check')
    finally:
        mock.close()
    print('graph ready, including replay check',time.perf_counter()-start,flush=True)
    env=SurviveDayWrapper(NavCourse(SEED,resolution=(512,512)).make(),action_repeat=1,strip_reward=True)
    try:
        for case in todo:
            agent.single=case['version']=='T4C1'
            folder=dest/key(case)
            for i in range(3):
                print('case',case,flush=True)
                try:
                    trial(env,case['lane'],case['version'],folder,controller=agent)
                except RuntimeError as err:
                    if 'sky-only observation at reset' not in str(err):
                        raise
                    print('pre-policy reset',err,flush=True)
                    continue
                d=json.loads((folder/'result.json').read_text())
                if d['start']==START:
                    print('seconds',round(d['wall'],2),'ticks/s',round(d['elapsed']/d['wall'],2),flush=True)
                    break
                (dest/'displaced').mkdir(exist_ok=True)
                folder.rename(dest/'displaced'/(folder.name+'_'+str(time.time_ns())))
            else:
                raise RuntimeError('Repeated nonstandard starts')
    finally:
        env.close()


if __name__=='__main__':
    main()
