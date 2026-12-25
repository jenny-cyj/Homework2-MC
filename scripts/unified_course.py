"""Controlled P0 integration drills. Never use these as natural-spawn scores."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from scripts.navigation_course import (AgentEnvView, NavCourse, SEED, SurviveDayWrapper,
                                      cuboid, ensure_display, handlers, require_java8, snapshot)
from mc_rl.unified import build_unified


class Course(NavCourse):
    lane = 'coal'

    def create_agent_start(self):
        if self.lane in ('chain', 'shelter'):
            return [handlers.AgentStartPlacement(.5,64,.5,0,0)]
        if self.lane != 'coal':
            return super().create_agent_start()
        return [handlers.AgentStartPlacement(.5,64,.5,0,0),
                handlers.SimpleInventoryAgentStart([
                    dict(type='wooden_sword',quantity=1), dict(type='wooden_pickaxe',quantity=1),
                    dict(type='stick',quantity=2)])]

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


def trial(env, agent, lane, folder):
    env.task.lane = lane
    obs = env.reset()
    for _ in range(24):
        obs, _, done, _ = env.step(env.action_space.no_op())
        assert not done
    view = AgentEnvView(env)
    agent.reset()
    agent._env = view
    if lane == 'shelter':
        agent.mem.ticks = agent.RETURN_AT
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
                  events=list(agent.events), end={k:state[k] for k in KEYS})
    print('RESULT',result,flush=True)
    (folder/(lane+'.json')).write_text(json.dumps(dict(result, decisions=rows),indent=2,default=float))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--lanes', nargs='+', choices=LIMITS, default=list(LIMITS))
    args = parser.parse_args()
    args.folder.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    require_java8()
    ensure_display()
    agent = build_unified()
    env = SurviveDayWrapper(Course(SEED,resolution=(512,512)).make(),action_repeat=1,strip_reward=True)
    try:
        for lane in args.lanes:
            trial(env,agent,lane,args.folder)
    finally:
        env.close()


if __name__ == '__main__':
    main()
