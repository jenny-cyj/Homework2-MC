"""Paired N2-RGB marker tests and T4C live hunts. python -m scripts.depth_course"""
import argparse
import json
from time import time_ns

import cv2
import numpy as np

from scripts.navigation_course import (NavCourse, trial, SEED, LIMITS, OUT, freeze, require_java8,
    ensure_display, torch, SurviveDayWrapper, handlers, cuboid, build, Marker)
from scripts.graded_recheck import START
from mc_rl.depth_gate import load_depth
from mc_rl.graded_agent import RGBNavigation
from mc_rl.visual_tracking import metadata


class TerrainCourse(NavCourse):
    scene = 'step'

    def create_agent_start(self):
        start = super().create_agent_start()
        if self.scene in ('plateau','ridge'):
            start[0] = handlers.AgentStartPlacement(.5,72,.5,0,0)
        return start

    def create_server_decorators(self):
        if self.scene in ('step','canopy','hunt'):
            return super().create_server_decorators()
        y = 71 if self.scene in ('plateau','ridge') else 63
        xml = cuboid(-18,y,-18,18,y,18,'grass')
        if self.scene in ('pool','lava'):
            xml += cuboid(-4,y,2,4,y,6,self.lane)
        elif self.scene == 'side':
            xml += cuboid(-18,y,1,-1,y,12,'air')
        elif self.scene in ('ridge','cliff','gap'):
            xml += cuboid(-8,y,3,8,y,6,'air')
            if self.scene != 'gap':
                xml += cuboid(-8,y-8,3,8,y-8,6,'grass')
        elif self.scene != 'plateau':
            raise ValueError(self.scene)
        for h in (y+1,y+2):
            xml += f'<DrawBlock x="0" y="{h}" z="7" type="wool" colour="MAGENTA"/>'
        return [handlers.DrawingDecorator(xml)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default='depth_course_v2')
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    require_java8()
    ensure_display()
    dest = OUT/args.run
    lanes = dict(cliff='water',ridge='water',gap='water',plateau='step',side='canopy',
                 pool='water',lava='lava',step='step',canopy='canopy')
    pairs = list(lanes.items()) + [('hunt',a) for a in ('cow','pig','sheep','chicken')]
    cases = [(scene,lane,('T4C' if scene=='hunt' else 'N2-RGB')+suffix)
             for i,(scene,lane) in enumerate(pairs)
             for suffix in (('','+D') if i%2==0 else ('+D',''))]
    freeze(dest,dict(cases=[list(c) for c in cases],limits=LIMITS,seed=SEED,**metadata('T4')),
           ['depth_course.py','navigation_course.py','h5_course.py','h3_handoff.py',
            'depth_infer.py','depth_compare.py'])
    gate = load_depth()
    for _ in range(5):
        gate.infer(np.zeros((512,512,3),dtype=np.uint8),0.)
    marker = RGBNavigation(None,Marker())
    hunt = None
    env = SurviveDayWrapper(TerrainCourse(SEED,resolution=(512,512)).make(),action_repeat=1,strip_reward=True)
    try:
        for scene,lane,version in cases:
            path = dest/((lane if scene=='hunt' else scene)+'_'+version)
            if (path/'result.json').exists():
                continue
            env.task.scene = scene
            if scene=='hunt' and hunt is None:
                hunt = build('T4C')
            agent = hunt if scene=='hunt' else marker
            agent.depth_gate = gate if version.endswith('+D') else None
            for attempt in range(3):
                print('case',scene,lane,version,flush=True)
                try:
                    trial(env,lane,version,path,marker=scene!='hunt',controller=agent)
                except RuntimeError as e:
                    if 'at reset' not in str(e):
                        raise
                    print('pre-policy reset',e,flush=True)
                    continue
                expected = list(START)
                if scene in ('ridge','plateau'):
                    expected[1] = 72.
                if json.loads((path/'result.json').read_text())['start']==expected:
                    break
                path.rename(dest/('displaced_'+str(time_ns())))
            else:
                raise RuntimeError('Repeated nonstandard starts')
    finally:
        env.close()


if __name__=='__main__':
    main()
