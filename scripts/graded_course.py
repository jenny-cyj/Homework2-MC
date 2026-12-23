"""Run N2 on the balanced encounter series and paired safety challenges."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.hunt_series import SPECIES, key

RUN = 'graded_v1'
OLD = 'N1.1+B'
# Existing course lane sets the scoring rule. The marker is visual only.
PAIRS = {'bank':'water', 'cliff':'water', 'plateau':'step', 'lava_target':'lava'}
EXTRA = ('water','lava','wade','step_high','canopy','canopy_near','pickup','wood')


def schedule():
    cases = []
    for i, (label,lane) in enumerate(PAIRS.items()):
        for version in (('N2', OLD) if i%2 else (OLD,'N2')):
            cases.append(dict(worker=i, lane=lane, scene=label, version=version, round=1))
    for i in range(6):
        for j, lane in enumerate(SPECIES):
            cases.append(dict(worker=(j-i)%4, lane=lane, scene=lane, version='N2', round=i+1))
    for i,lane in enumerate(EXTRA):
        cases.append(dict(worker=i%4, lane=lane, scene=lane, version='N2',round=1))
    return cases


def name(c):
    return key(dict(c,lane=c['scene']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('worker', type=int, choices=range(4))
    parser.add_argument('--run', default=RUN)
    args = parser.parse_args()
    from scripts.navigation_course import (NavCourse, trial, SEED, LIMITS, PREY, OUT, freeze,
        require_java8, ensure_display, torch, SurviveDayWrapper, handlers, cuboid, ARMS, TimedNavigation)
    from mc_rl.graded_agent import GradedAgent

    class Challenge(NavCourse):
        scene = ''

        def create_agent_start(self):
            start = super().create_agent_start()
            if self.scene == 'plateau':
                start[0] = handlers.AgentStartPlacement(.5,72,.5,0,0)
            return start

        def create_server_decorators(self):
            if self.scene not in PAIRS:
                return super().create_server_decorators()
            y = 71 if self.scene=='plateau' else 63
            xml = cuboid(-18,y,-18,18,y,18,'grass')
            if self.scene=='cliff':
                xml += cuboid(-8,63,2,8,63,10,'air') + cuboid(-8,55,2,8,55,10,'grass')
            elif self.scene!='plateau':
                xml += cuboid(-4,63,2,4,63,6,self.lane)
            xml += f'<DrawBlock x="0" y="{y+2}" z="7" type="wool" colour="MAGENTA"/>'
            return [handlers.DrawingDecorator(xml)]

    ARMS.update({'N2':GradedAgent, OLD:TimedNavigation})
    dest = OUT/args.run
    cases = schedule()
    freeze(dest,dict(cases=cases,limits=LIMITS,items=PREY,seed=SEED),
           ['graded_course.py','hunt_series.py','navigation_course.py','h5_course.py','h3_handoff.py'])
    todo = [c for c in cases if c['worker']==args.worker and not (dest/name(c)/'result.json').exists()]
    if not todo:
        return
    torch.set_num_threads(1)
    require_java8()
    ensure_display()
    env = SurviveDayWrapper(Challenge(SEED,resolution=(512,512)).make(),action_repeat=1,strip_reward=True)
    try:
        for case in todo:
            print('case', case, flush=True)
            env.task.scene = case['scene']
            trial(env,case['lane'],case['version'],dest/name(case),marker=case['scene'] in PAIRS)
    finally:
        env.close()


if __name__=='__main__':
    main()
