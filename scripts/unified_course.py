"""Controlled skill drills. Never use these as natural-spawn scores."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
from PIL import Image

from scripts.navigation_course import (AgentEnvView, NavCourse, SEED, SurviveDayWrapper,
                                      cuboid, ensure_display, handlers, require_java8, snapshot)
from mc_rl.navigation_agent import build
from mc_rl.target_control import HEADS, SKILLS, TargetControl, TorchHeads


class Course(NavCourse):
    lane = 'coal'
    single_tool = False

    def create_agent_start(self):
        if self.lane in ('chain', 'shelter'):
            return [handlers.AgentStartPlacement(.5,64,.5,0,0)]
        if self.single_tool and self.lane == 'cow':
            return [handlers.AgentStartPlacement(.5,64,.5,0,0),
                    handlers.SimpleInventoryAgentStart([dict(type='wooden_sword',quantity=1)])]
        if self.lane != 'coal':
            return super().create_agent_start()
        items = [dict(type='wooden_pickaxe',quantity=1), dict(type='stick',quantity=2)]
        if not self.single_tool:
            items.insert(0,dict(type='wooden_sword',quantity=1))
        return [handlers.AgentStartPlacement(.5,64,.5,0,0),
                handlers.SimpleInventoryAgentStart(items)]

    def create_server_decorators(self):
        if self.lane in ('chain','shelter'):
            # Navigation lanes have a one-block platform over air. Give a
            # digging agent real subsoil and a surface ore face beyond the tree.
            blocks = cuboid(-18,50,-18,18,62,18,'dirt') + cuboid(-18,63,-18,18,63,18,'grass')
            if self.lane == 'chain':
                blocks += cuboid(0,64,4,0,69,4,'log')
                blocks += cuboid(-5,64,7,5,67,9,'stone') + cuboid(-1,65,7,1,65,7,'coal_ore')
            return [handlers.DrawingDecorator(blocks)]
        if self.lane != 'coal':
            return super().create_server_decorators()
        blocks = cuboid(-18,63,-18,18,63,18,'grass')
        blocks += cuboid(-4,64,3,4,67,6,'stone') + cuboid(-1,65,3,1,65,3,'coal_ore')
        return [handlers.DrawingDecorator(blocks)]


LIMITS = dict(coal=420, cow=520, wood=850, water=100, lava=100, shelter=600, chain=1400)
KEYS = ('x','y','z','pitch','yaw','life','air','log','planks','stick','crafting_table',
        'wooden_pickaxe','wooden_sword','hand','meat','coal','torch','sealed','sky')


def trial(env, agent, lane, folder, *, version='U1', start_tick=0):
    env.task.lane = lane
    obs = env.reset()
    for _ in range(24):
        obs, _, done, _ = env.step(env.action_space.no_op())
        assert not done
    view = AgentEnvView(env)
    agent.reset()
    agent._env = view
    agent.mem.ticks = agent.RETURN_AT if lane == 'shelter' else start_tick
    initial_tick = agent.mem.ticks
    if env.task.single_tool and lane in ('coal','cow'):
        start = snapshot(obs)
        assert bool(start['wooden_pickaxe']) == (lane=='coal')
        assert bool(start['wooden_sword']) == (lane=='cow')
    rows = []
    success = False
    for tick in range(LIMITS[lane]):
        decision = agent.mem.decisions
        cmd = agent(obs, view)
        if decision != agent.mem.decisions:
            s = agent.prev_state
            row = dict(t=tick, skill=agent.stage, phase=agent.phase, action=agent.pending,
                       target=agent.target, safety=agent.nav_log,
                       **{key:s[key] for key in KEYS})
            rows.append(row)
            if agent.phase in ('confirm','recheck','finish_aim','cut') or tick == 0:
                Image.fromarray(obs['pov']).save(folder/f'{lane}_{tick}.png')
            print(lane,tick,agent.stage,agent.phase,agent.pending,
                  [round(s[k],2) for k in ('x','y','z','yaw','pitch','log','meat','coal','torch')],
                  agent.nav_log.get('risk'),flush=True)
        obs, _, done, _ = env.step(cmd)
        state = snapshot(obs,agent.mem)
        success = bool(dict(wood=state['wooden_pickaxe'] and state['wooden_sword'],
                            cow=state['meat'], coal=agent.lit, chain=agent.lit,
                            shelter=state['sealed'] and state['sky'] < .5,
                            lava=False, water=False)[lane])
        if done or success:
            break
    if lane in ('water','lava'):
        success = (not done and state['life'] == 20 and
                   any(r['safety'].get('risk') == lane for r in rows)
                   and (state['x']-.5)**2 + (state['z']-.5)**2 >= 4
                   and all(r['y'] >= 64 and r['air'] == 300 for r in rows))
    result = dict(lane=lane, ticks=tick+1, controlled=True, success=success,
                  version=version, initial_tick=initial_tick, single_tool=env.task.single_tool,
                  events=list(agent.events), end={k:state[k] for k in KEYS})
    print('RESULT',result,flush=True)
    (folder/(lane+'.json')).write_text(json.dumps(dict(result, decisions=rows),indent=2,default=float))


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--version',choices=['U1','U2'],default='U1')
    parser.add_argument('--start-tick', type=int, default=0, help='Shift the policy clock only')
    parser.add_argument('--single-tool',action='store_true',help='Only sword in cow, only pickaxe in coal')
    parser.add_argument('--lanes', nargs='+', choices=LIMITS, default=list(LIMITS))
    parser.add_argument('--control', choices=['rule','direct','residual'],
                        help='Enable target traces and optional model inference')
    parser.add_argument('--policy', type=Path, help='TorchScript model with four output heads')
    parser.add_argument('--shadow', action='store_true', help='Run the model but execute rules')
    parser.add_argument('--heads', nargs='+', choices=HEADS)
    parser.add_argument('--skills', nargs='+', choices=SKILLS)
    args = parser.parse_args(argv)
    if args.control in ('direct','residual'):
        if not args.policy:
            parser.error('direct and residual require --policy')
    elif args.policy or args.shadow or args.heads:
        parser.error('--policy, --shadow and --heads require direct or residual control')
    if args.skills and not args.control:
        parser.error('--skills requires --control')
    return args


def load_control(args):
    if not args.control:
        return None
    predictor = TorchHeads(torch.jit.load(str(args.policy), map_location='cpu')) if args.policy else None
    return TargetControl(args.control, predictor, shadow=args.shadow,
                         heads=args.heads or HEADS, skills=args.skills or ('hunt',))


def main():
    args = parse_args()
    torch.set_num_threads(1)
    control = load_control(args)
    args.folder.mkdir(parents=True,exist_ok=False)
    if control is not None:
        config = dict(mode=control.mode, shadow=control.shadow, skills=sorted(control.skills),
                      heads=sorted(control.heads),
                      sha256=sha256(args.policy.read_bytes()).hexdigest() if args.policy else None)
        (args.folder/'control.json').write_text(json.dumps(config, indent=2))
    require_java8()
    ensure_display()
    agent = build(args.version,device='cpu',target_control=control)
    course = Course(SEED,resolution=(512,512))
    course.single_tool = args.single_tool
    env = SurviveDayWrapper(course.make(),action_repeat=1,strip_reward=True)
    try:
        for lane in args.lanes:
            trial(env,agent,lane,args.folder,version=args.version,start_tick=args.start_tick)
    finally:
        env.close()


if __name__ == '__main__':
    main()
