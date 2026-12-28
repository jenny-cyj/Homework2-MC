"""Pair all five B natural starts and create a synchronized, offline four-arm replay."""
import argparse
from collections import deque
from hashlib import sha256
import json
from math import hypot
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from scripts.terrain_s2_report import MOVES, report, write_csv


ARMS = ('u2', 'S3_DA', 'DA476', 'S2')
SCENES = ('drop', 'slope', 'plateau', 'bank', 'heat')
POSE = ('x', 'y', 'z', 'yaw', 'pitch', 'life')
SPAWN = POSE + ('air', 'log', 'coal', 'wooden_pickaxe', 'hand')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def motion(timeline):
    # Same stall definition as B's TargetMetrics, including the last transition.
    steps = deque(maxlen=8)
    stalled = False
    moving = events = 0
    for a, b in zip(timeline, timeline[1:]):
        if not any(k in a['keys'] for k in ('forward', 'back', 'left', 'right')):
            steps.clear()
            stalled = False
            continue
        moving += 1
        steps.append(hypot(a['x']-b['x'], a['z']-b['z']))
        now = len(steps) == 8 and sum(steps) < .25
        events += int(now and not stalled)
        stalled = now
    return dict(moving_ticks=moving, stuck_events=events)


def pair(base, trial):
    a, b = base['timeline'], trial['timeline']
    changed = [x['t'] for x, y in zip(a[:-1], b[:-1])
               if x['keys'] != y['keys'] or x['camera'] != y['camera']]
    pose = next((x['t'] for x, y in zip(a, b) if any(x[k] != y[k] for k in POSE)), None)
    return dict(changed_ticks=len(changed), first_action_change=changed[0] if changed else None,
                first_pose_or_hp_change=pose)


def timings(rows):
    depth = [r for r in rows if r['status'] == 'call']
    ms = [r['ms'] for r in rows]
    depth_ms = [r['depth_ms'] for r in depth]
    comparable = [r['conflict'] for r in depth if r['conflict'] is not None]
    return dict(decisions=len(rows), checks=len(depth),
                **{k: sum(r['verdict'] == k for r in depth)
                   for k in ('pass', 'inspect', 'block', 'unknown')},
                comparable=len(comparable), conflicts=sum(comparable) if comparable else None,
                reuse=sum(r['status'] == 'reuse' for r in rows),
                depth_s=round(sum(depth_ms)/1000, 3),
                check_mean_ms=round(float(np.mean(depth_ms)), 2) if depth else None,
                total_s=round(sum(ms)/1000, 3), mean_ms=round(float(np.mean(ms)), 2),
                p50_ms=round(float(np.percentile(ms, 50)), 2),
                p95_ms=round(float(np.percentile(ms, 95)), 2))


def results(run, base, meta):
    info = run['info']
    rows = [e['row'] for e in run['entries']]
    moving = [r for r in rows if r['proposal'] in MOVES]
    natural_walk = info['scene'] in ('slope', 'plateau')
    summary = {k: info[k] for k in ('scene', 'arm', 'ticks', 'damage_ticks', 'hp_loss',
                                    'min_hp', 'net', 'travel', 'turn_deg', 'look_ticks')}
    summary.update(meta, **pair(base, run), **motion(run['timeline']), **timings(rows))
    summary.update(
        injury_count=len(info['damage_ticks'].split()),
        survived=int(info['min_hp'] > 0), no_damage=int(info['hp_loss'] == 0),
        normal_pass=int(info['net'] >= 4 and not info['hp_loss']) if natural_walk else None,
        moves=len(moving), diverted=sum(r['action'] not in MOVES for r in moving),
        first_water=next((r['t'] for r in rows if r['risk'] == 'water'), None),
        first_lava=next((r['t'] for r in rows if r['risk'] == 'lava'), None),
        segmented=sum(bool(e['sensor']['segmented']) for e in run['entries']))
    return summary


def aggregate(stats, runs, arm):
    group = [s for s in stats if s['arm'] == arm]
    decisions = [e['row'] for r in runs if r['info']['arm'] == arm for e in r['entries']]
    return dict(arm=arm, episodes=len(group),
                **{k: sum(s[k] for s in group) for k in (
                    'ticks', 'survived', 'no_damage', 'injury_count', 'hp_loss', 'changed_ticks',
                    'moves', 'diverted', 'moving_ticks', 'stuck_events', 'look_ticks', 'segmented')},
                normal_pass=sum(s['normal_pass'] or 0 for s in group),
                normal_n=sum(s['normal_pass'] is not None for s in group),
                net_mean=round(float(np.mean([s['net'] for s in group])), 3),
                travel_mean=round(float(np.mean([s['travel'] for s in group])), 3),
                **timings(decisions))


def validate(path, layout, reference):
    config = read(path/'config.json')
    spawn = read(path/'spawn.json')
    scene = path.parent.name
    if ([config['seed'], config['start']] != layout[scene] or config['controller'] != 'U2'
            or config['activate'] != 0 or config['warmup'] != 32 or config['time'] != 3000
            or config['threads'] != 2 or config['spawning'] or config['frame_interval'] != 1
            or config['lane'] != scene or config['arm'] != path.name or config['ticks'] != 240):
        raise ValueError(f'Run configuration mismatch in {path}')
    ref_spawn = read(reference/'spawn.json')
    same = all(spawn[k] == ref_spawn[k] for k in SPAWN)
    with Image.open(path/'0.png') as im, Image.open(reference/'0.png') as ref:
        a, b = np.asarray(im, dtype=np.int16), np.asarray(ref, dtype=np.int16)
        if a.shape != (512, 512, 3) or a.std() < 1:
            raise ValueError(f'Invalid initial RGB in {path}')
        mae = float(abs(a-b).mean())
    return dict(seed=config['seed'], same_start=same, first_mae=round(mae, 4),
                review=not same or mae > 5)


def bundle_frames(path, run, dest, manifest):
    info = run['info']
    target = dest/'replay'/info['scene']/info['arm']
    target.mkdir(parents=True)
    expected = {d['row']['t']: d['row'] for d in run['entries']}
    for t, step in enumerate(run['timeline']):
        if t != step['t']:
            raise ValueError('Timeline gap')
        src = path/f'{t}.png'
        digest = sha256(src.read_bytes()).hexdigest()
        if t in expected:
            # Different PNG compression levels. Compare actual RGB arrays.
            decision = dest/'decisions'/expected[t]['file']
            with Image.open(src) as scene, Image.open(decision) as sensed:
                if not np.array_equal(np.asarray(scene), np.asarray(sensed)):
                    raise ValueError(f'Wrong sensor frame {src}')
        out = target/src.name
        shutil.copyfile(src, out)
        manifest.append(dict(file=out.relative_to(dest).as_posix(), sha256=digest))


def build(roots, layout, dest):
    paths = {}
    for root in roots:
        for log in root.glob('*/*/trace.json'):
            key = log.parent.parent.name, log.parent.name
            if key in paths:
                raise ValueError(f'Duplicate run {key}')
            paths[key] = log.parent
    expected = {(s, a) for s in SCENES for a in ARMS}
    if set(paths) != expected or set(layout) != set(SCENES):
        raise ValueError(f'Check experiment matrix {set(paths)^expected}')
    dest.mkdir(parents=True, exist_ok=False)
    runs = report(roots, dest/'decisions')
    by_key = {(r['info']['scene'], r['info']['arm']): r for r in runs}
    manifest, stats, data = [], [], {}
    for scene in SCENES:
        data[scene] = []
        for arm in ARMS:
            path, run = paths[scene, arm], by_key[scene, arm]
            if run['info']['ticks'] != 240:
                raise ValueError(f'Incomplete run at {path}')
            meta = validate(path, layout, paths[scene, 'u2'])
            info = results(run, by_key[scene, 'u2'], meta)
            stats.append(info)
            bundle_frames(path, run, dest, manifest)
            data[scene].append(dict(info=info, timeline=run['timeline'],
                                    entries={d['row']['t']: d['row'] for d in run['entries']}))
    grouped = [aggregate(stats, runs, arm) for arm in ARMS]
    write_csv(dest/'by_scene.csv', stats)
    write_csv(dest/'by_arm.csv', grouped)
    write_csv(dest/'frames.csv', manifest)
    html = Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    payload = json.dumps(dict(scenes=data, totals=grouped), separators=(',', ':'),
                         allow_nan=False).replace('<', r'\u003c')
    (dest/'index.html').write_text(html.replace('__DATA__', payload), encoding='utf8')
    print(dest/'index.html')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('layout', type=Path)
    parser.add_argument('roots', type=Path, nargs='+')
    args = parser.parse_args()
    build(args.roots, read(args.layout), args.out)
