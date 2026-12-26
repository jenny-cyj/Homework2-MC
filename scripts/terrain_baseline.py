"""Compare U2 terrain sensors on isolated images or controlled MineRL trials."""
import argparse
from dataclasses import asdict
from functools import partial
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from mc_rl.day_navigation import Step, WaterState
from mc_rl.features import snapshot
from mc_rl.graded_agent import RGBNavigation, grade
from mc_rl.terrain_observation import Terrain, observe

ROOT = Path(__file__).resolve().parents[1]


def sensor_for(name):
    if name == 'u2':
        return RGBNavigation.sensor
    if name == 'lava-rgb':
        return partial(observe, rgb=True, lava_rgb=True)
    module, sep, entry = name.partition(':')
    if not sep or not module or not entry:
        raise ValueError('Expected u2, lava-rgb or module:function')
    sensor = getattr(import_module(module), entry)
    if not callable(sensor):
        raise TypeError('Sensor must be callable')
    return partial(sensor, rgb=True)


def measure(sensor, pov, s, pose, previous, water_state, distance):
    start = perf_counter()
    terrain = sensor(pov, s, pose, previous, water_state, distance)
    elapsed = (perf_counter() - start) * 1000
    if not isinstance(terrain, Terrain):
        raise TypeError('Expected an instance of mc_rl.terrain_observation.Terrain')
    level, risk = grade(terrain, pose)
    evidence = dict(t=pose.t, distance=distance, level=level, risk=risk,
                    terrain=asdict(terrain), sensor_ms=round(elapsed, 3))
    return terrain, evidence


def still(sensor, path):
    with Image.open(path) as image:
        if image.size != (512, 512):
            raise ValueError(f'Expected 512x512 without resizing: {path.name}')
        pov = np.asarray(image.convert('RGB'))
    # Isolated images have no pose history. Never carry water state to another file.
    s = dict(snapshot({}), ticks=0, y=64., pitch=0., yaw=0., air=300.)
    _, row = measure(sensor, pov, s, Step.here(s), None, WaterState(), 1.8)
    return dict(row, file=path.name, sha256=sha256(path.read_bytes()).hexdigest())


def course(folder, sensor, lanes, weights):
    import torch
    from mc_rl.navigation_agent import build
    from scripts.navigation_course import SEED, SurviveDayWrapper, ensure_display, require_java8
    from scripts.start_malmo_client import delay_connection
    from scripts.unified_course import Course, trial

    torch.set_num_threads(1)
    require_java8()
    ensure_display()
    delay_connection()
    agent = build('U2', weights=weights, device='cpu')
    env = SurviveDayWrapper(Course(SEED, resolution=(512, 512)).make(),
                            action_repeat=1, strip_reward=True)
    try:
        for lane in lanes:
            with (folder / f'{lane}_terrain.jsonl').open('x') as log:
                def record(pov, s, pose, previous, water_state, distance):
                    terrain, row = measure(sensor, pov, s, pose, previous, water_state, distance)
                    name = f'{lane}_sensor_{int(pose.t)}.png'
                    Image.fromarray(pov).save(folder / name)
                    print(json.dumps(dict(row, frame=name), default=float), file=log, flush=True)
                    return terrain

                agent.sensor = record
                trial(env, agent, lane, folder, version='U2')
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--sensor', default='u2', help='u2, lava-rgb or module:function')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--images', type=Path, nargs='+')
    group.add_argument('--course', nargs='+', choices=['water', 'lava', 'wood', 'coal'])
    parser.add_argument('--weights', type=Path, default=ROOT / 'weights')
    args = parser.parse_args()
    sensor = sensor_for(args.sensor)
    config = dict(sensor=args.sensor, lanes=args.course, shape=[512, 512], rgb=True)
    if args.course:
        if len(set(args.course)) != len(args.course):
            parser.error('Duplicate lanes')
        config['weights'] = {name: sha256((args.weights / name).read_bytes()).hexdigest()
                             for name in ('trunk.torchscript', 'prey.torchscript')}
    args.folder.mkdir(parents=True, exist_ok=False)
    (args.folder / 'config.json').write_text(json.dumps(config, indent=2))
    if args.course:
        return course(args.folder, sensor, args.course, args.weights)
    paths = args.images or sorted((ROOT / 'figures/u1').glob('*.*'))
    with (args.folder / 'images.jsonl').open('x') as log:
        for path in paths:
            row = still(sensor, path)
            print(json.dumps(row, default=float), file=log)
            print(row['file'], row['level'], row['risk'], row['sensor_ms'])


if __name__ == '__main__':
    main()
