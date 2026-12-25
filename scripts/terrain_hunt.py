"""Controlled terrain hunts with a real cow, identical starts and three depth modes."""
import argparse
from contextlib import nullcontext
import json
from time import time_ns
from unittest.mock import patch

import cv2
import numpy as np

from mc_rl.depth_gate import load_depth, suspect
from mc_rl.visual_tracking import metadata
from scripts.navigation_course import (NavCourse, trial, SEED, LIMITS, OUT, freeze, require_java8,
    ensure_display, torch, SurviveDayWrapper, handlers, cuboid, build, snapshot)

RUN = 'terrain_hunt_v1'
MODES = ('T4C', 'D12', 'D30')
# Start close enough for recognition, beyond melee reach. Positive pitch looks down.
SCENES = dict(ledge=15, river=15, grove=0, terrace=0, uphill=0)


def cases():
    return [(i % 2, scene, MODES[(i+j) % 3])
            for i,scene in enumerate(SCENES) for j in range(3)]


def tilt30(level, reason, pose):
    tag = suspect(level, reason, pose)
    return None if tag == 'down' and pose.pitch < 30 else tag


def layout(scene):
    z, x, y = 5.5, .5, 64
    xml = cuboid(-26,63,-26,26,63,26,'grass')
    if scene == 'ledge':
        # A dry line along the left lip of an eight-block drop.
        xml += cuboid(2,63,1,20,63,20,'air') + cuboid(2,55,1,20,55,20,'grass')
        x = 1.4
    elif scene == 'river':
        xml += cuboid(-4,61,2,4,62,4,'stone') + cuboid(-3,63,2,3,63,4,'water')
        z = 6.5
    elif scene == 'grove':
        # Staggered trunks, partly occluding the animal from the start.
        for a,b in [(-1,2),(1,3),(-2,5),(2,6),(0,8),(-4,3),(4,4),(-3,8),(4,9)]:
            xml += cuboid(a-1,68,b-1,a+1,69,b+1,'leaves')
            xml += cuboid(a,64,b,a,68,b,'log')
        x = 1.65
    elif scene == 'terrace':
        xml += cuboid(-6,64,4,6,65,12,'grass')
        # One-block access at either flank. No straight jump up the two-block face.
        for a,b in [(-6,-2),(2,6)]:
            xml += cuboid(a,64,3,b,64,3,'grass')
        y = 66
    elif scene == 'uphill':
        xml += cuboid(-9,64,2,9,64,14,'grass') + cuboid(-9,65,4,9,65,14,'grass')
        y = 66
    else:
        raise ValueError(scene)
    return xml + f'<DrawEntity x="{x}" y="{y}" z="{z}" type="Cow" yaw="90"/>'


class TerrainHunt(NavCourse):
    scene = 'ledge'

    def create_agent_start(self):
        start = super().create_agent_start()
        start[0] = handlers.AgentStartPlacement(.5,64,.5,0,SCENES[self.scene])
        return start

    def create_server_decorators(self):
        return [handlers.DrawingDecorator(layout(self.scene))]


class TickLog:
    """Evaluator-side trace of actual motion between two decision frames."""
    def __init__(self, env):
        self.env, self.task = env, env.task
        self.action_space, self.action_repeat = env.action_space, env.action_repeat
        self.reset = env.reset
        self.steps = []

    def step(self, cmd):
        obs, reward, done, info = self.env.step(cmd)
        s = snapshot(obs)
        self.steps.append({k:float(s[k]) for k in ('x','y','z','pitch','yaw','life','air','beef')})
        return obs,reward,done,info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('worker',type=int,choices=[0,1])
    parser.add_argument('--run',default=RUN)
    args = parser.parse_args()
    dest = OUT/args.run
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    require_java8()
    ensure_display(force_new=True)
    freeze(dest,dict(cases=[list(c) for c in cases()],seed=SEED,limit=LIMITS['cow'],
                     pitch=SCENES,layouts={s:layout(s) for s in SCENES},**metadata('T4')),
           ['terrain_hunt.py','navigation_course.py','h5_course.py','h3_handoff.py',
            'depth_infer.py','depth_compare.py'])
    todo = [(scene,mode) for w,scene,mode in cases() if w==args.worker and
            not (dest/f'{scene}_{mode}'/'result.json').exists()]
    if not todo:
        return
    agent = build('T4C')
    gate = load_depth()
    for _ in range(5):
        gate.infer(np.zeros((512,512,3),dtype=np.uint8),0.)
    env = SurviveDayWrapper(TerrainHunt(SEED,resolution=(512,512)).make(),
                            action_repeat=1,strip_reward=True)
    try:
        for scene,mode in todo:
            dest_case = dest/f'{scene}_{mode}'
            env.task.scene = scene
            agent.depth_gate = None if mode=='T4C' else gate
            for i in range(3):
                temp = dest/f'pending_{scene}_{mode}_{time_ns()}'
                log = TickLog(env)
                print('case',scene,mode,i,flush=True)
                try:
                    with patch('mc_rl.depth_gate.suspect',tilt30) if mode=='D30' else nullcontext():
                        trial(log,'cow',mode,temp,controller=agent)
                except RuntimeError as e:
                    if 'sky-only observation at reset' not in str(e):
                        raise
                    print('reset',e,flush=True)
                    continue
                record = json.loads((temp/'result.json').read_text())
                (temp/'steps.json').write_text(json.dumps(log.steps[record['warmup']:]))
                if record['start']==[.5,64,.5,0,SCENES[scene],'wooden_sword']:
                    temp.rename(dest_case)
                    print('complete',scene,mode,record['passed'],record['elapsed'],flush=True)
                    break
                print('displaced',record['start'],flush=True)
            else:
                raise RuntimeError(f'Failed to initialize {scene}')
    finally:
        env.close()


if __name__=='__main__':
    main()
