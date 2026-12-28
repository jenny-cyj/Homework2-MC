"""Replay S2 judgments on a fixed U2 trajectory without changing its commands."""
import argparse
from math import hypot
from pathlib import Path
import json

import numpy as np
from PIL import Image

from mc_rl.day_navigation import Step
from mc_rl.terrain_stride import DirectionGate
from scripts.terrain_s2_report import MOVES, write_csv


def outcome(timeline, t):
    """An observable proxy for a successful traverse, never a per-pixel label."""
    segment = timeline[t:t+33]
    hurt = [t+i+1 for i, (a, b) in enumerate(zip(segment, segment[1:])) if b['life'] < a['life']]
    wet = any(p['air'] < 300 or p.get('nav', {}).get('mode') == 'water' for p in segment)
    a, b = segment[0], segment[min(8, len(segment)-1)]
    net = hypot(a['x']-b['x'], a['z']-b['z'])
    near_fall = a['y']-min(p['y'] for p in segment[:9])
    label = 'unscored'
    if hurt:
        label = 'damage_ahead'
    elif len(segment) == 33 and net >= .75 and not wet and near_fall <= 1.5:
        label = 'traversed'
    return dict(outcome=label, net_8=round(net, 4), drop_8=round(near_fall, 4),
                window=len(segment)-1, water=wet, damage=' '.join(map(str, hurt)))


def replay(directory, sensor):
    trace = json.loads((directory/'trace.json').read_text())
    rows = trace['rows']
    timeline = rows + [trace['end']]
    if trace['summary']['arm'] != 'u2' or len(rows) != 240:
        raise ValueError('Expected a complete U2 trajectory')
    gate = DirectionGate(sensor)
    for tick, step in enumerate(rows):
        nav = step['nav']
        if not nav['decision'] or nav.get('proposed') not in MOVES:
            continue
        action = nav['pending']
        if action not in MOVES or nav['level'] in ('block', 'emergency'):
            continue
        side = next((key for key in ('left', 'right') if key in step['keys']), None)
        p = Step(tick, *(step[k] for k in ('x', 'y', 'z', 'yaw', 'pitch')))
        with Image.open(directory/f'sensor_{tick}.png') as im:
            frame = np.array(im)
        # U2 actions stay fixed even after a refusal. Never synthesize a
        # downward recheck that did not occur on the recorded trajectory.
        decision = gate.check(frame, p, action, nav['level'], nav.get('risk'), side=side)
        e = decision.get('observation', {}).get('stride', {})
        result = dict(scene=directory.parent.name, t=tick, action=action, side=side,
                      status=decision['status'], verdict=decision['verdict'],
                      trigger=decision['trigger'], da224=e.get('da224_raw'), da476=e.get('da476_raw'),
                      near=e.get('near_raw'), left=e.get('left_raw'), right=e.get('right_raw'),
                      landing=e.get('landing_raw'), step_up=e.get('step_up_blocks'),
                      hazards=','.join(e.get('hazards', [])), reasons=','.join(e.get('reasons', [])),
                      **outcome(timeline, tick))
        yield result, decision


def main():
    import cv2
    import torch
    from mc_rl.terrain_c import load_direction_sensor
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('episodes', type=Path, nargs='+', help='Scene directories containing u2/')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    sensor = load_direction_sensor()
    records = []
    with (args.out/'evidence.jsonl').open('x', encoding='utf8') as log:
        for scene in args.episodes:
            for row, evidence in replay(scene/'u2', sensor):
                records.append(row)
                print(row['scene'], row['t'], row['verdict'], row['outcome'], row['hazards'], flush=True)
                print(json.dumps(dict(row=row, evidence=evidence), allow_nan=False), file=log, flush=True)
    write_csv(args.out/'fixed.csv', records)


if __name__ == '__main__':
    main()
