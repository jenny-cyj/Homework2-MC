"""Repeatable development runs. Use --controller U2 on a U2 integration branch."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch

from mc_rl.navigation_agent import build
from mc_rl.terrain_c import attach, WEIGHTS, VARIANTS
from scripts.navigation_course import (AgentEnvView, SurviveDayWrapper, cuboid, ensure_display,
                                       handlers, require_java8, snapshot)
from scripts.start_malmo_client import delay_connection
from survive_day.constants import EVAL_SEEDS
from survive_day.survive_specs import SurviveDayEnvSpec

NATURAL = {
    'drop': (42195362, (-220.5, 65., 222.5, 90., 20.)),
    'slope': (68043519, (198.5, 70., -189.5, 180., 15.)),
    'plateau': (43593875, (.5, 90., .5, 90., 6.)),
    'heat': (64927031, (269.5, 63., 15.5, 216., 16.)),
    'bank': (53759204, (-237.5, 63., 216.5, 210., 12.)),
}
NATURAL['second'] = NATURAL['drop']
CONTROLLED = ('down', 'plain', 'cliff', 'shade', 'wallwater')
SCENES = {**NATURAL, **{name: (90410, (.5, 64, .5, 0, 0)) for name in CONTROLLED}}


class TrialWorld(SurviveDayEnvSpec):
    lane = 'drop'
    spawning = True

    def create_server_initial_conditions(self):
        return [handlers.TimeInitialCondition(allow_passage_of_time=False, start_time=3000),
                handlers.WeatherInitialCondition('clear'), handlers.SpawningInitialCondition(self.spawning)]

    def create_agent_start(self):
        start = [handlers.AgentStartPlacement(*SCENES[self.lane][1])]
        if self.lane in CONTROLLED:
            start.append(handlers.SimpleInventoryAgentStart([
                dict(type='wooden_sword', quantity=1), dict(type='wooden_pickaxe', quantity=1)]))
        return start

    def create_server_world_generators(self):
        if self.lane in CONTROLLED:
            return [handlers.FlatWorldGenerator(generatorString='1;7,2x3,2;1')]
        return super().create_server_world_generators()

    def create_server_decorators(self):
        if self.lane in NATURAL:
            return []

        def pad(r, y):
            return cuboid(-r, 56, -r, r, y-1, r, 'dirt') + cuboid(-r, y, -r, r, y, r, 'grass')

        blocks = pad(22, 63)
        if self.lane == 'down':
            steps = list(enumerate((1, 5, 9, 13, 17, 22)))
            blocks = ''.join(pad(r, 63-i) for i, r in reversed(steps))
        elif self.lane == 'cliff':
            blocks = pad(22, 57) + pad(1, 63)
        elif self.lane == 'shade':
            blocks += cuboid(-3, 63, 3, 3, 63, 6, 'lava') + cuboid(-1, 64, 2, 0, 65, 2, 'stone')
        elif self.lane == 'wallwater':
            # Catch the flow below foot level so the warmup cannot move the
            # player away from the specified start before the first decision.
            blocks += cuboid(-10, 60, 2, 10, 63, 4, 'air')
            blocks += cuboid(-1, 64, 3, 1, 67, 3, 'water')
        return [handlers.DrawingDecorator(blocks)]


def state(obs):
    s = snapshot(obs)
    return {k: s[k] for k in ('x', 'y', 'z', 'yaw', 'pitch', 'life', 'air',
                              'log', 'coal', 'wooden_pickaxe', 'hand')}


def encode(obj):
    return json.dumps(obj, allow_nan=False, default=lambda x: x.tolist())


def run_one(env, lane, arm, controller, out):
    seed, start = SCENES[lane]
    if seed in EVAL_SEEDS or 327411 <= seed <= 327415:
        raise ValueError('Development worlds only')
    out.mkdir(parents=True, exist_ok=False)
    env.task.world_seed = str(seed)
    env.task.lane = lane
    obs = env.reset()
    for _ in range(32):
        obs, _, done, _ = env.step(env.action_space.no_op())
        if done:
            raise RuntimeError('Unexpected end during warmup')
    initial = state(obs)
    if (initial['life'] != 20 or initial['air'] != 300 or np.std(obs['pov']) < 1
            or abs((initial['yaw']-start[3]+180) % 360-180) > .1
            or abs(initial['pitch']-start[4]) > .1
            or any(abs(initial[k]-v) > .1 for k, v in zip(('x', 'y', 'z'), start))):
        Image.fromarray(obs['pov']).save(out/'invalid.png')
        raise RuntimeError(f'Check spawn {initial}')
    name = controller.lower() if arm == 'base' else arm
    limit = 100 if lane in CONTROLLED else 150 if lane == 'second' else 240
    activate = 107 if lane == 'second' else 0
    config = dict(seed=seed, controller=controller, arm=name, lane=lane, warmup=32, ticks=limit,
                  activate=activate, start=start, task='terrain', time=3000, spawning=env.task.spawning,
                  threads=torch.get_num_threads(), frame_interval=2 if env.task.spawning else 1)
    (out/'config.json').write_text(encode(config))
    (out/'spawn.json').write_text(encode(initial))

    agent = build(controller, weights=WEIGHTS, device='cpu')
    original = agent.sensor
    if arm != 'base':
        attach(agent, arm)
    enhanced, gate = agent.sensor, agent.depth_gate
    if activate:
        agent.depth_gate = None
    view = AgentEnvView(env)
    agent.reset()
    agent._env = view
    rows = []
    with (out/'terrain.jsonl').open('x') as fp:
        def record(pov, s, pose, previous, water, distance):
            if pose.t >= activate:
                agent.depth_gate = gate
                sensor = enhanced
            else:
                sensor = original
            before = perf_counter()
            terrain = sensor(pov, s, pose, previous, water, distance)
            ms = 1000*(perf_counter()-before)
            frame = f'sensor_{int(pose.t)}.png'
            Image.fromarray(pov).save(out/frame)
            print(encode(dict(t=pose.t, terrain=asdict(terrain), frame=frame, sensor_ms=ms)),
                  file=fp, flush=True)
            return terrain

        agent.sensor = record
        for t in range(limit):
            if t % config['frame_interval'] == 0:
                Image.fromarray(obs['pov']).save(out/f'{t}.png', compress_level=1)
            before = agent.mem.decisions
            cmd = agent(obs, view)
            nav = dict(agent.nav_log, decision=agent.mem.decisions != before, pending=agent.pending)
            keys = [k for k in 'forward back left right jump attack use sprint sneak'.split() if cmd.get(k)]
            rows.append(dict(state(obs), t=t, keys=keys, camera=list(map(float, cmd['camera'])),
                             nav=nav, phase=agent.phase))
            obs, _, done, _ = env.step(cmd)
            if done:
                break
    end = state(obs)
    Image.fromarray(obs['pov']).save(out/f'{len(rows)}.png')
    summary = dict(config, ticks=len(rows), min_hp=min(r['life'] for r in rows+[end]))
    (out/'trace.json').write_text(encode(dict(rows=rows, end=end, summary=summary)))
    (out/'result.json').write_text(encode(summary))
    print(lane, name, summary['ticks'], summary['min_hp'], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--controller', choices=['U1', 'U2'], default='U1')
    p.add_argument('--arms', nargs='+', choices=['base', *VARIANTS], default=['S2'])
    p.add_argument('--scenes', nargs='+', choices=tuple(SCENES), default=['drop', 'second', 'down'])
    p.add_argument('--match-b-natural', action='store_true',
                   help='Reproduce the five B development starts with spawning off and two CPU threads')
    args = p.parse_args()
    if args.match_b_natural and (args.controller != 'U2' or any(
            scene not in NATURAL or scene == 'second' for scene in args.scenes)):
        p.error('--match-b-natural requires U2 and the original natural starts')
    args.out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(2 if args.match_b_natural else 3)
    cv2.setNumThreads(1)
    require_java8()
    ensure_display(force_new=True)
    delay_connection()
    world = TrialWorld(SCENES[args.scenes[0]][0], resolution=(512, 512))
    world.spawning = not args.match_b_natural
    world.lane = args.scenes[0]
    env = SurviveDayWrapper(world.make(), action_repeat=1, strip_reward=True)
    try:
        for scene in args.scenes:
            for arm in args.arms:
                name = args.controller.lower() if arm == 'base' else arm
                print('START', scene, name, flush=True)
                run_one(env, scene, arm, args.controller, args.out/scene/name)
    finally:
        env.close()


if __name__ == '__main__':
    main()
