"""Two-block visual targets and opaque rock walls for the graded safety check."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.graded_course import OLD, PAIRS, name

RUN = 'graded_targets_v1'


def schedule():
    return [dict(scene=scene, lane=lane, version=version, round=1)
            for i,(scene,lane) in enumerate(PAIRS.items())
            for version in (('N2',OLD) if i%2 else (OLD,'N2'))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',default=RUN)
    args = parser.parse_args()
    from scripts.navigation_course import (NavCourse, trial, SEED, LIMITS, OUT, freeze,
        require_java8, ensure_display, torch, SurviveDayWrapper, handlers, cuboid, ARMS, TimedNavigation)
    from mc_rl.graded_agent import GradedAgent

    class Challenge(NavCourse):
        scene = ''

        def create_agent_start(self):
            start = super().create_agent_start()
            if self.scene=='plateau':
                start[0] = handlers.AgentStartPlacement(.5,72,.5,0,0)
            return start

        def create_server_decorators(self):
            y = 71 if self.scene=='plateau' else 63
            xml = cuboid(-18,y,-18,18,y,18,'grass')
            if self.scene=='cliff':
                xml += cuboid(-9,55,-1,9,62,10,'stone') + cuboid(-8,56,2,8,63,9,'air')
            elif self.scene!='plateau':
                xml += cuboid(-4,63,2,4,63,6,self.lane)
            xml += ''.join(f'<DrawBlock x="0" y="{h}" z="7" type="wool" colour="MAGENTA"/>'
                           for h in (y+1,y+2))
            return [handlers.DrawingDecorator(xml)]

    ARMS.update({'N2':GradedAgent, OLD:TimedNavigation})
    dest = OUT/args.run
    cases = schedule()
    freeze(dest,dict(cases=cases,limits=LIMITS,seed=SEED),
           ['graded_targets.py','graded_course.py','hunt_series.py','navigation_course.py',
            'h5_course.py','h3_handoff.py'])
    todo = [c for c in cases if not (dest/name(c)/'result.json').exists()]
    if not todo:
        return
    torch.set_num_threads(1)
    require_java8()
    ensure_display()
    env = SurviveDayWrapper(Challenge(SEED,resolution=(512,512)).make(),action_repeat=1,strip_reward=True)
    try:
        for case in todo:
            print('case',case,flush=True)
            env.task.scene = case['scene']
            trial(env,case['lane'],case['version'],dest/name(case),marker=True)
    finally:
        env.close()


if __name__=='__main__':
    main()
