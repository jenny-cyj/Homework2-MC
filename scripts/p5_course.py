"""Natural seed or controlled fixture. Only the evaluator knows the start and layout."""
import json
import importlib
import sys
import time
import traceback
from pathlib import Path

import cv2
import torch
from PIL import Image

from mc_rl.features import snapshot
from mc_rl.display import ensure_display
from scripts.navigation_course import cuboid
from scripts.start_malmo_client import delay_connection
from survive_day.constants import EVAL_SEEDS
from survive_day.survive_specs import SurviveDayEnvSpec, SeededWorldGenerator, handlers, require_java8
from survive_day.wrappers import SurviveDayWrapper


class World(SurviveDayEnvSpec):
    spec = dict(seed=76190521)

    def create_server_world_generators(self):
        if self.spec.get('flat'):
            return [handlers.FlatWorldGenerator(generatorString="1;7,62x3,2;1")]
        return [SeededWorldGenerator(self.spec['seed'], force_reset=True)]

    def create_agent_start(self):
        a = [handlers.AgentStartPlacement(*self.spec['start'])] if 'start' in self.spec else []
        if self.spec.get('item') == 'coal':
            a.append(handlers.SimpleInventoryAgentStart([dict(type='wooden_pickaxe',quantity=1)]))
        return a

    def create_server_initial_conditions(self):
        return [handlers.TimeInitialCondition(allow_passage_of_time=False,start_time=3000),
                handlers.WeatherInitialCondition('clear'),handlers.SpawningInitialCondition(False)]

    def create_server_decorators(self):
        xml = ''.join(cuboid(*b) for b in self.spec.get('blocks',[]))
        return [handlers.DrawingDecorator(xml)] if xml else []


def scout(world, root, name):
    out = root/'scouts'/name
    out.mkdir()
    obs = world.reset()
    for _ in range(40):
        obs, _, done, _ = world.step(world.action_space.no_op())
        if done:
            raise RuntimeError('invalid spawn')
    rows = []
    for yaw in range(0,360,45):
        s = snapshot(obs)
        act = world.action_space.no_op()
        act['camera'] = [-s['pitch'], (yaw-s['yaw']+180)%360-180]
        for _ in range(5):
            obs,_,done,_ = world.step(act)
            if done:
                raise RuntimeError('ended during scout')
            act = world.action_space.no_op()
        Image.fromarray(obs['pov']).save(out/f'{yaw}.png',compress_level=1)
        s = snapshot(obs)
        rows.append([s[k] for k in ['x','y','z','yaw','pitch','life','air']])
    (out/'poses.json').write_text(json.dumps(rows))
    return rows[0]


def worker(root,idx):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    require_java8()
    ensure_display(force_new=True)
    delay_connection()
    env = SurviveDayWrapper(World(76190521,resolution=(512,512)).make(),action_repeat=1,strip_reward=True)
    try:
        last=time.monotonic()
        while not (root/'stop').exists() and time.monotonic()-last<2400:
            active=root/f'worker{idx}.job'
            jobs=sorted((root/'queue').glob('*.json'))
            if not jobs:
                time.sleep(.5)
                continue
            job=jobs[0]
            try:
                job.rename(active)
            except FileNotFoundError:
                continue
            try:
                cfg=json.loads(active.read_text())
                print('START',job.stem,cfg,flush=True)
                env.task.spec=cfg['spec']
                if cfg['spec']['seed'] in EVAL_SEEDS:
                    raise ValueError('Reserved seed')
                if cfg['arm']=='scout':
                    res=scout(env,root,cfg['name'])
                else:
                    mod=importlib.import_module('scripts.p5_trial')
                    res=importlib.reload(mod).run(env,root,**cfg)
                print('FINISH',job.stem,res,flush=True)
                active.unlink()
            except Exception:
                traceback.print_exc()
                active.rename(root/'log'/(job.stem+'.failed'))
            last=time.monotonic()
    finally:
        env.close()


if __name__=='__main__':
    worker(Path(sys.argv[1]),sys.argv[2])
