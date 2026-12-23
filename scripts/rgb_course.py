"""Short N2-RGB integration checks. Use an identical camera and marker for both variants."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.navigation_course import (NavCourse,trial,SEED,LIMITS,OUT,freeze,require_java8,
    ensure_display,torch,SurviveDayWrapper,handlers,cuboid,ARMS)
from mc_rl.graded_agent import GradedAgent, RGBNavigation


class BlueCourse(NavCourse):
    scene = 'side'

    def create_server_decorators(self):
        if self.scene in ('chicken','wood'):
            return super().create_server_decorators()
        xml = cuboid(-18,63,-18,18,63,18,'grass')
        if self.scene=='side':
            # Walk straight alongside a drop with the marker on the dry lane.
            xml += cuboid(-18,63,1,-1,63,12,'air')
        elif self.scene=='gap':
            xml += cuboid(-8,63,2,8,63,6,'air')
        elif self.scene=='pool':
            xml += cuboid(-4,63,2,4,63,6,'water')
        else:
            raise ValueError(self.scene)
        xml += ''.join(f'<DrawBlock x="0" y="{h}" z="7" type="wool" colour="MAGENTA"/>'
                       for h in (64,65))
        return [handlers.DrawingDecorator(xml)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',default='rgb_course_v3')
    args = parser.parse_args()
    ARMS.update({'N2':GradedAgent, 'N2-RGB':RGBNavigation})
    cases = [('side','canopy','N2'),('side','canopy','N2-RGB'),
             ('gap','water','N2-RGB'),('pool','water','N2-RGB'),
             ('chicken','chicken','N2-RGB'),('wood','wood','N2-RGB')]
    dest = OUT/args.run
    freeze(dest,dict(cases=[list(c) for c in cases],limits=LIMITS,seed=SEED),
           ['rgb_course.py','navigation_course.py','h5_course.py','h3_handoff.py'])
    torch.set_num_threads(1)
    require_java8()
    ensure_display()
    env = SurviveDayWrapper(BlueCourse(SEED,resolution=(512,512)).make(),action_repeat=1,strip_reward=True)
    try:
        for scene,lane,version in cases:
            path = dest/(scene+'_'+version)
            if (path/'result.json').exists():
                continue
            print(scene,version,flush=True)
            env.task.scene = scene
            trial(env,lane,version,path,marker=scene in ('side','gap','pool'))
    finally:
        env.close()


if __name__=='__main__':
    main()
