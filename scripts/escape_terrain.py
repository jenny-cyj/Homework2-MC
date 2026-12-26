"""Natural terrain scouts and three-arm comparisons, independent of the escape policies."""
import argparse
import gc
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from scripts import b_natural_probe as probe
from scripts.b_probe_view import main as render
from survive_day.survive_specs import handlers


class Natural(probe.SurviveDayEnvSpec):
    pose = (.5, 65., .5, 0., 0.)

    def create_agent_start(self):
        return [handlers.AgentStartPlacement(*self.pose)]

    def create_server_initial_conditions(self):
        return [handlers.TimeInitialCondition(allow_passage_of_time=False, start_time=3000),
                handlers.WeatherInitialCondition('clear'), handlers.SpawningInitialCondition(False)]


def reset(env, seed, pose):
    if seed in probe.EVAL_SEEDS or 327411 <= seed <= 327415:
        raise ValueError("reserved world")
    env.task.world_seed = str(seed)
    env.task.pose = pose
    obs = env.reset()
    for _ in range(32):
        obs, _, done, _ = env.step(env.action_space.no_op())
        if done:
            raise RuntimeError("invalid initial position")
    return obs


def check_scene(env, obs, dest):
    views = []
    Image.fromarray(obs['pov']).save(dest/'initial.png')
    for yaw in (0, 90, 180, 270):
        for pitch in (0, 34):
            a = env.action_space.no_op()
            state = probe.state(obs)
            a['camera'] = [pitch-state['pitch'], (yaw-state['yaw']+180)%360-180]
            obs, _, _, _ = env.step(a)
            obs, _, _, _ = env.step(env.action_space.no_op())
            Image.fromarray(obs['pov']).save(dest/f'{yaw}_{pitch}.png')
            views.append(probe.state(obs))
    (dest/'views.json').write_text(json.dumps(views))


def run(root, layouts, survey):
    root.mkdir(exist_ok=False, parents=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    probe.require_java8()
    probe.ensure_display(force_new=True)
    probe.delay_connection()
    spec = Natural(next(iter(layouts.values()))[0], resolution=(512,512))
    env = probe.SurviveDayWrapper(spec.make(), action_repeat=1, strip_reward=True)
    try:
        for name, (seed, pose) in layouts.items():
            if not name.isidentifier():
                raise ValueError(name)
            records = []
            for arm in (['check'] if survey else ['u2','S3_DA','DA476']):
                print('START', name, seed, pose, arm, flush=True)
                dest = root/name/arm
                dest.mkdir(parents=True)
                args = argparse.Namespace(task='terrain', arm=arm, seed=seed, start=pose, out=dest, ticks=240)
                (dest/'config.json').write_text(json.dumps(vars(args), default=str))
                obs = reset(env, seed, pose)
                s = probe.state(obs)
                (dest/'spawn.json').write_text(json.dumps(s))
                if survey:
                    check_scene(env, obs, dest)
                    print('SCOUT', name, s, flush=True)
                    continue
                if s['air']!=300 or s['life']!=20 or np.std(obs['pov'])<1:
                    Image.fromarray(obs['pov']).save(dest/'invalid.png')
                    print('INVALID', name, s, flush=True)
                    break
                frame = obs['pov'].astype(float)
                if not records:
                    ref = frame
                    first = s
                probe.trial(env, obs, args)
                render(dest)
                item = json.loads((dest/'result.json').read_text())
                item.update(same_start=first==s, first_mae=float(abs(frame-ref).mean()))
                records.append(item)
                (root/name/'comparison.json').write_text(json.dumps(records,indent=2))
                print('FINISH', name, arm, item['same_start'], item['first_mae'], flush=True)
                gc.collect()
    finally:
        env.close()


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('plan', type=Path)
    p.add_argument('--scout', action='store_true')
    a=p.parse_args()
    run(a.out, json.loads(a.plan.read_text()), a.scout)
