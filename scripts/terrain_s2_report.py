"""Bundle standalone decision replays from S2 trial or B natural-probe logs."""
import argparse
import csv
from hashlib import sha256
import json
from math import hypot
from pathlib import Path
import shutil

import numpy as np

MOVES = ('forward', 'forward_jump', 'sprint_jump')


def write_csv(path, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def decisions(path, dest):
    trace = json.loads(path.read_text())
    measurements = list(map(json.loads, (path.parent/'terrain.jsonl').read_text().splitlines()))
    sensors = {int(d['t']): d for d in measurements}
    if len(sensors) != len(measurements):
        raise ValueError(f'Repeated measurement in {path}')
    arm, scene = path.parent.name, path.parent.parent.name
    rows, timeline = [], []
    for step in trace['rows']:
        nav = step['nav']
        t = step['t']
        timeline.append({k: step[k] for k in ('t', 'life', 'x', 'y', 'z', 'yaw', 'pitch', 'keys', 'camera')})
        if not nav['decision']:
            continue
        sensor = sensors.pop(t)
        frame = path.parent/sensor['frame']
        rel = Path('frames')/scene/arm/f'{t}.png'
        (dest/rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(frame, dest/rel)
        depth = nav.get('depth', {})
        obs = depth.get('observation', {})
        e = obs.get('stride', {})
        row = dict(scene=scene, arm=arm, t=t, file=rel.as_posix(),
                   sha256=sha256(frame.read_bytes()).hexdigest(),
                   **{k: step[k] for k in ('x', 'y', 'z', 'yaw', 'pitch', 'life')},
                   proposal=nav.get('proposed'), action=nav.get('pending'),
                   risk=nav.get('risk'), level=nav.get('level'), event=nav.get('event'),
                   status=depth.get('status'), trigger=depth.get('trigger'),
                   verdict=depth.get('verdict'), height=depth.get('height'),
                   da224=e.get('da224_raw'), da476=e.get('da476_raw'), conflict=e.get('conflict'),
                   near=e.get('near_raw'), left=e.get('left_raw'), right=e.get('right_raw'),
                   landing=e.get('landing_raw'), coverage=e.get('coverage'),
                   hazards=','.join(e.get('hazards', [])), reasons=','.join(e.get('reasons', [])),
                   depth_ms=depth.get('ms'), ms=round(sensor['sensor_ms']+depth.get('ms', 0.), 3))
        rows.append(dict(row=row, observation=obs, depth={k: v for k, v in depth.items()
                                                         if k != 'observation'}, sensor=sensor['terrain']))
    if sensors or len(timeline) != trace['summary']['ticks']:
        raise ValueError(f'Inconsistent decision count in {path}')
    end = trace['end']
    timeline.append(dict(t=len(timeline), **{k: end[k] for k in ('life', 'x', 'y', 'z', 'yaw', 'pitch')}))
    return rows, timeline, end


def summarize(records, timeline, end):
    scene, arm = (records[0]['row'][k] for k in ('scene', 'arm'))
    start = 107 if scene == 'second' else 0
    active = [d['row'] for d in records if d['row']['t'] >= start]
    if not active or active[0]['t'] != start:
        raise ValueError(f'Missing activation frame {scene}/{arm}')
    hp = np.array([r['life'] for r in timeline[start:]])
    hurt = np.maximum(0., -np.diff(hp))
    p50, p95 = np.percentile([d['ms'] for d in active], [50, 95])
    moving = [r for r in active if r['proposal'] in MOVES]
    net = hypot(end['x']-active[0]['x'], end['z']-active[0]['z'])
    travel = sum(hypot(b['x']-a['x'], b['z']-a['z'])
                 for a, b in zip(timeline[start:], timeline[start+1:]))
    unknown = sum(r['verdict'] == 'unknown' for r in active)
    scored = sum(r['verdict'] is not None for r in active)
    look_ticks = sum(nxt['t']-r['t'] for r, nxt in zip(active, active[1:]+[timeline[-1]])
                     if r['verdict'] == 'inspect' and r['action'] == 'look_down')
    safe = scene in ('plain', 'down')
    return dict(scene=scene, arm=arm, start=start, ticks=len(hp)-1, decisions=len(active),
                first_proposal=next((r['t'] for r in moving), None),
                damage_ticks=' '.join(str(start+i+1) for i in np.flatnonzero(hurt)),
                hp_loss=float(hurt.sum()), min_hp=float(hp.min()), net=round(net, 3),
                travel=round(travel, 3),
                turn_deg=round(sum(abs(r['camera'][1]) for r in timeline[start:-1]), 2),
                min_y=round(min(r['y'] for r in timeline[start:]), 3),
                checks=sum(r['status']=='call' for r in active),
                inspect=sum(r['verdict']=='inspect' for r in active),
                look_ticks=look_ticks, unknown=unknown,
                unknown_fraction=round(unknown/scored, 4) if scored else None,
                block=sum(r['verdict']=='block' for r in active),
                safe_requests=len(moving) if safe else None,
                safe_stops=sum(r['action'] not in MOVES and r['verdict']!='inspect'
                               for r in moving) if safe else None,
                completed=int(net >= 4 and not hurt.any()) if safe else None,
                depth_s=round(sum(d['depth_ms'] or 0. for d in active)/1000, 2),
                mean_ms=round(float(np.mean([d['ms'] for d in active])), 2),
                p50_ms=round(p50, 2), p95_ms=round(p95, 2))


def compare(runs):
    references = {r['info']['scene']: r for r in runs if r['info']['arm'] in ('u1', 'u2')}
    for run in runs:
        info = run['info']
        scene = info['scene']
        ref = references.get('drop' if scene in ('second', 'repeat') else scene)
        if not ref or ref is run:
            continue
        paired = list(zip(ref['timeline'][:-1], run['timeline'][:-1]))

        def first_change(fields):
            return next((a['t'] for a, b in paired if any(a[k] != b[k] for k in fields)), None)

        yield dict(scene=scene, base=ref['info']['arm'], arm=info['arm'], matched_ticks=len(paired),
                   first_action_change=first_change(('keys', 'camera')),
                   first_pose_or_hp_change=first_change(('x', 'y', 'z', 'yaw', 'pitch', 'life')))


def report(roots, dest):
    dest.mkdir(exist_ok=False, parents=True)
    summary, runs = [], []
    seen = set()
    for root in roots:
        for path in sorted(root.glob('*/*/trace.json')):
            entries, timeline, end = decisions(path, dest)
            info = summarize(entries, timeline, end)
            key = info['scene'], info['arm']
            if key in seen:
                raise ValueError(f'Duplicate {key}')
            seen.add(key)
            summary.append(info)
            runs.append(dict(info=info, entries=entries, timeline=timeline))
    if not runs:
        raise ValueError('No completed trials')
    write_csv(dest/'summary.csv', summary)
    write_csv(dest/'decisions.csv', [d['row'] for run in runs for d in run['entries']])
    pairs = list(compare(runs))
    if pairs:
        write_csv(dest/'pairs.csv', pairs)
    with (dest/'evidence.jsonl').open('x', encoding='utf8') as file:
        for run in runs:
            for d in run['entries']:
                print(json.dumps(d, allow_nan=False), file=file)
    html = Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    payload = json.dumps(runs, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    (dest/'index.html').write_text(html.replace('__RUNS__', payload), encoding='utf8')
    print(dest/'index.html')
    return runs


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('roots', type=Path, nargs='+')
    args = parser.parse_args()
    report(args.roots, args.out)
