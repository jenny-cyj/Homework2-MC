"""Controlled MineRL pig encounters. Scene geometry is never passed to the policy."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from scripts.navigation_course import (NavCourse,SEED,AgentEnvView,SurviveDayWrapper,
                                       handlers,cuboid,ensure_display,require_java8,snapshot)
from mc_rl.unified import build_unified

SCENES = {'near':[(.5,3.5)], 'far':[(.5,15.5)],
          'herd':[(.5,11.5),(1.1,14.5),(-1.1,13.5)]}


# Additional fixtures are opt-in to preserve the original three-lane benchmark.
DEFAULT_LANES = list(SCENES)
SCENES.update(snow_far=[(.5,21.5)], grove=[(-.5,17.5),(1.5,19.5),(.5,20.5)],
              night=[(.5,16.5)])


class PigCourse(NavCourse):
    lane = 'near'

    def create_server_initial_conditions(self):
        conditions = super().create_server_initial_conditions()
        if self.lane == 'night':
            conditions[0] = handlers.TimeInitialCondition(allow_passage_of_time=False,start_time=18000)
        return conditions

    def create_server_decorators(self):
        xml = cuboid(-32,63,-32,32,63,32,'grass')
        if self.lane == 'snow_far':
            xml = cuboid(-32,63,-32,32,63,32,'snow')
        if self.lane == 'grove':
            for x in (-4,4):
                for z in (10,15,20,25):
                    xml += cuboid(x-3,69,z-3,x+3,70,z+3,'leaves')
                    xml += cuboid(x,64,z,x,69,z,'log')
        for x,z in SCENES[self.lane]:
            xml += f'<DrawEntity x="{x}" y="64" z="{z}" type="Pig" yaw="90"/>'
        return [handlers.DrawingDecorator(xml)]


def trial(env,agent,lane,out,limit):
    env.task.lane = lane
    obs = env.reset()
    for _ in range(24):
        obs,_,done,_ = env.step(env.action_space.no_op())
        if done:
            raise RuntimeError('Mission ended during warmup')
    view = AgentEnvView(env)
    agent.reset()
    agent._env = view
    rows = []
    pork = 0
    for tick in range(limit):
        prior = agent.mem.decisions
        cmd = agent(obs,view)
        if prior != agent.mem.decisions:
            state = agent.prev_state
            row = dict(tick=tick,stage=agent.stage,phase=agent.phase,action=agent.pending,
                       target=agent.target,association=getattr(agent,'association',None),
                       feedback=list(getattr(agent,'feedback',[])),attack=int(cmd.get('attack',0)),
                       pose=[state[k] for k in ('x','z','yaw','pitch')])
            if not rows or len(rows)%6==0 or rows[-1]['stage']!=agent.stage:
                Image.fromarray(obs['pov']).save(out/f'{lane}_{tick}.png')
            rows.append(row)
        obs,_,done,_ = env.step(cmd)
        pork = int(obs['inventory'].get('porkchop',0))
        if pork or done:
            break
    result = dict(scene=lane,ticks=tick+1,pork=pork,success=pork>0,
                  hunt_start=next((r['tick'] for r in rows if r['stage']=='hunt'),None))
    print('RESULT',result,flush=True)
    (out/f'{lane}.json').write_text(json.dumps(dict(result,decisions=rows),default=float,indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('weights',type=Path)
    parser.add_argument('params',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--limit',type=int,default=400)
    parser.add_argument('--lanes',nargs='+',choices=SCENES,default=DEFAULT_LANES)
    parser.add_argument('--palette',type=Path)
    parser.add_argument('--seed',type=int,default=SEED)
    parser.add_argument('--controlled-hunt',action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    require_java8()
    ensure_display()
    agent = build_unified(args.weights,mining=False,controlled_hunt=args.controlled_hunt,
                          prey_verifier=args.params/'prey_verify.npz',
                          prey_recall=True,prey_surface=True,pig_palette=args.palette or args.params/'pig_palette.npy')
    env = SurviveDayWrapper(PigCourse(args.seed,resolution=(512,512)).make(),action_repeat=1,strip_reward=True)
    try:
        for lane in args.lanes:
            trial(env,agent,lane,args.out,args.limit)
    finally:
        env.close()


if __name__=='__main__':
    main()
