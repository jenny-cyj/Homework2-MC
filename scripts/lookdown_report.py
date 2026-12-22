"""Summarize complete V0/V1 sessions separately from single-frame trigger audits."""
import argparse
import csv
from html import escape
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from mc_rl.day_lookdown import probe_reason
from mc_rl.woodland_v4 import angle


BASE = Path(__file__).resolve().parents[1]/'runs/route4/b_review'
MOVES = ('forward', 'forward_jump')
LABELS = dict(height='位置较高', texture='近处纹理密集', edge='疑似坡沿',
              clear='没有新增拦截', unstable='位置或角度变化过大', water='疑似水面',
              lava='疑似岩浆', drop='疑似落差', priority='应急或任务切换',
              truncated='到达时限', forward_jump='向前跳', forward='前进',
              turn_right_big='向右转', turn_left_big='向左转', look_down='继续低头',
              look_level='抬头')


def label(key):
    return escape(LABELS.get(key, key))


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def save(path, rows, fields=None):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def audit(history):
    """Same-frame query only. No simulated downward images or cooldown state."""
    rows = []
    for case in read(history/'cases.csv'):
        group = case['sample']
        if group == 'interval' and case['ordinary'] == '1':
            group = 'ordinary'
        if group not in ('ordinary', 'fall', 'high'):
            continue
        state = {k: float(case[k]) for k in ('y', 'pitch')}
        with Image.open(history/'rgb'/case['file']) as image:
            reason = probe_reason(np.asarray(image), state)
        if case['action'] not in MOVES:
            check = 'other_action'
        elif case['guard'] != 'pass':
            check = 'guard_veto'
        else:
            check = 'request' if reason else 'skip'
        rows.append(dict(group=group, seed=case['seed'], tick=case['tick'], file=case['file'],
                         action=case['action'], guard=case['guard'], reason=reason or '',
                         check=check, **state))
    return rows


def read_steps(folder):
    result = json.loads((folder/'result.json').read_text())
    rows = read(folder/'steps.csv')
    expected = 0
    for row in rows:
        for key in ('ticks', 'end', 'pitch', 'life', 'end_hp', 'x', 'y', 'z',
                    'end_x', 'end_y', 'end_z', 'air', 'end_air'):
            row[key] = float(row[key])
        if row['ticks'] != expected or row['end'] <= expected:
            raise ValueError(f'Discontinuous steps at {folder} {expected}')
        row['probe'] = json.loads(row['probe'])
        if 'shore' in row:
            row['shore'] = json.loads(row['shore'])
        if row['stage'] == 'hunt' or row['probe']:
            with Image.open(folder/f'{expected}.png') as image:
                image.verify()
        expected = int(row['end'])
    if len(rows) != result['decisions'] or expected != result['end']:
        raise ValueError(f'Incomplete log at {folder}')
    return rows, result


def scans(rows):
    """Group observations by start, retaining aborts and end-of-run truncation."""
    start = None
    for i, row in enumerate(rows):
        event = row['probe'].get('event')
        if event == 'start':
            if start is not None:
                raise ValueError('Overlapping probes')
            start = i
        if event in ('turn', 'resume', 'abort'):
            if start is None:
                raise ValueError('Missing start')
            yield start, i, event
            start = None
    if start is not None:
        yield start, len(rows)-1, 'truncated'


def displacement(first, last):
    return math.hypot(last['end_x']-first['x'], last['end_z']-first['z'])


def rebound(a, b, c):
    return (a['phase'] == c['phase'] == 'bank'
            and {a['action'], b['action']} == {'turn_left_big', 'turn_right_big'}
            and abs(angle(float(a['yaw'])-float(c['yaw']))) <= 3)


def shore_events(hunt):
    """Record actual progress, keeping short and incomplete follow-up windows."""
    for i, row in enumerate(hunt):
        if not row.get('shore'):
            continue
        t = row['ticks']
        after = [r for r in hunt[i:] if r['end'] <= t+80]
        away = next((int(r['end']-t) for r in after if displacement(row, r) >= 2), '')
        yield dict(tick=int(t), **row['shore'], follow_ticks=int(after[-1]['end']-t) if after else 0,
                   away_ticks=away, loss=sum(max(0, r['life']-r['end_hp']) for r in after),
                   rebound=int(rebound(*hunt[i:i+3])) if i+2 < len(hunt) else '')


def inspect(rows, start, stop, event):
    initial, final = rows[start], rows[stop]
    seq = rows[start:stop+1]
    shots = [r for r in seq if r['probe'].get('event') == 'sample']
    full = (len(shots) == 3 and event in ('resume', 'turn') and abs(final['pitch']) <= 2
            and all(abs(r['pitch']-p) <= 3 for r, p in zip(shots, (15, 30, 45))))
    end = final['end'] if event == 'truncated' else final['ticks']
    after = []
    if event in ('resume', 'turn'):
        for r in rows[stop:]:
            if r['stage'] != 'hunt' or r['end'] > end + 80:
                break
            after.append(r)
    away = next((r['end']-end for r in after if displacement(final, r) >= 2), '')
    return dict(tick=int(initial['ticks']), proposed=initial['probe']['proposed'],
                trigger=initial['probe']['reason'], samples=len(shots), complete=int(full),
                pitches=' / '.join(f"{r['pitch']:.1f}" for r in seq),
                details=' / '.join(f"{r['probe']['detail']:.3f}" for r in shots),
                verdict=final['probe'].get('reason') or ('clear' if event == 'resume' else ''),
                outcome=event, next_action=final['action'] if event != 'truncated' else '',
                camera_ticks=int(end-initial['ticks']),
                drift=round(math.hypot(final['x']-initial['x'], final['z']-initial['z']), 2),
                follow_ticks=int(after[-1]['end']-end) if after else 0, away_ticks=away,
                hp_loss=sum(max(0, r['life']-r['end_hp']) for r in after))


def summarize(folder, version, seed, base=None):
    rows, result = read_steps(folder)
    hunt = [r for r in rows if r['stage'] == 'hunt']
    events, cards = [], []
    for start, stop, event in scans(rows):
        item = dict(version=version, seed=seed, **inspect(rows, start, stop, event))
        events.append(item)
        pictures = []
        for r in rows[start:stop+1]:
            tick = int(r['ticks'])
            file = f'{base or version}/{seed}/{tick}.png'
            pictures.append(f'<a href="{file}"><img loading="lazy" src="{file}" alt="{tick}">'
                            f'{tick} 刻 · {r["pitch"]:.1f}°</a>')
        cards.append(f'<section><strong>{version} · {seed} · 第 {item["tick"]} 刻</strong>　'
                     f'{label(item["trigger"])} → {label(item["verdict"] or event)}'
                     f' → {label(item["next_action"])}　镜头用时 {item["camera_ticks"]} 刻'
                     f'<div>{"".join(pictures)}</div></section>')
    duration = int(sum(r['end']-r['ticks'] for r in hunt))
    cost = sum(item['camera_ticks'] for item in events)
    rebounds = sum(rebound(a, b, c) for a, b, c in zip(hunt, hunt[1:], hunt[2:]))
    shores = [dict(version=version, seed=seed, **event) for event in shore_events(hunt)]
    for event in shores:
        t = event['tick']
        outcome = (f"{event['away_ticks']} 刻后离开 2 格" if event['away_ticks'] != '' else
                   f"后续 {event['follow_ticks']} 刻未离开 2 格")
        pictures = []
        for r in (v for v in hunt if t <= v['ticks'] <= t+24):
            tick = int(r['ticks'])
            file = f'{base or version}/{seed}/{tick}.png'
            pictures.append(f'<a href="{file}"><img loading="lazy" src="{file}" alt="{tick}">'
                            f'{tick} 刻 · {label(r["action"])}</a>')
        cards.append(f'<section><strong>{version} · {seed} · 第 {t} 刻</strong>　'
                     f'遇水{label(event["turn"])}　{outcome}<div>{"".join(pictures)}</div></section>')
    heights = {r['ticks']: r['y'] for r in hunt}
    drops = [heights[r['end']-16]-r['end_y'] for r in hunt if r['end']-16 in heights]
    summary = dict(version=version, seed=seed, spawn=str(result['spawn']), end=result['end'],
                   hunt_ticks=duration, probes=len(events), full=sum(r['complete'] for r in events),
                   turns=sum(r['outcome']=='turn' for r in events), camera_ticks=cost,
                   camera_pct=round(cost*100/duration, 1) if duration else '',
                   strides=sum(r['action'] in MOVES for r in hunt), rebounds=rebounds,
                   max_range=round(max((displacement(hunt[0], r) for r in hunt), default=0), 2),
                   max_drop_16=round(max([0]+drops), 2) if drops else '',
                   hp_loss=sum(max(0, r['life']-r['end_hp']) for r in hunt),
                   min_air=min((r['end_air'] for r in hunt), default=''),
                   meat=result['meat'], stop=result['stopped'] or result['end_stage'])
    if 'shore' in rows[0]:
        summary.update(water_turns=len(shores), left=sum(r['turn']=='turn_left_big' for r in shores),
                       away=sum(r['away_ticks'] != '' for r in shores))
    return summary, events, cards, shores


def report(path, extra=None):
    paired = (path/'shore/plan.json').exists()
    coast = paired and (path/'v0/plan.json').exists()
    runs = {'v0': 'v0', 'v1': 'v1'}
    if paired:
        runs = {'原版': 'v0', '新转向': 'shore'} if coast else {'水岸对照': 'shore', 'V1': 'v1'}
    if extra:
        runs['v1 修正'] = f'../{extra}/v1'
    plans = [json.loads((path/v/'plan.json').read_text()) for v in runs.values()]
    for key in ('seeds', 'limit', 'hunt_only', 'repeat', 'resolution', 'commit'):
        if any(plan[key] != plans[0][key] for plan in plans[1:]):
            raise ValueError(f'Incompatible plans: {key}')
    for name, digest in plans[0]['files'].items():
        if name == 'mc_rl/day_lookdown.py' and not paired:
            continue
        if any(plan['files'].get(name) != digest for plan in plans[1:]):
            raise ValueError(f'Changed file: {name}')
    summary, probes, cards, shores = [], [], [], []
    for seed in plans[0]['seeds']:
        for version, subdir in runs.items():
            item, events, images, turns = summarize(path/subdir/str(seed), version, seed, subdir)
            summary.append(item)
            probes.extend(events)
            cards.extend(images)
            shores.extend(turns)
    save(path/'scores.csv', summary)
    save(path/'probes.csv', probes, None if probes else ['version', 'seed', 'tick'])
    if paired:
        save(path/'shores.csv', shores, None if shores else ['version', 'seed', 'tick'])
    cols = dict(seed='地图', version='版本', hunt_ticks='狩猎刻数', probes='复看',
                full='完整', turns='复看后避让', camera_pct='观察占比 %', strides='前进次数',
                max_range='最远离开 / 格', max_drop_16='最大下降 / 格',
                rebounds='折返', hp_loss='损血', meat='肉')
    title = '直接狩猎' if plans[0]['hunt_only'] else '从采木开始'
    intro = 'V0 是原版。V1 先低头，再决定是否前进。'
    if paired:
        cols.update(water_turns='遇水转向', left='其中左转', away='80 刻内离开 2 格')
        intro = ('<a href="shores.csv">水岸明细</a>　两组共用新水岸规则，仅 V1 低头。'
                 '按转向动作统计，连续动作可能来自同一处。')
    if coast:
        title = '水岸转向专项'
        intro = ('<a href="shores.csv">水岸明细</a>　两组均不低头，开局暂缓追猎。'
                 '按转向动作统计，连续动作可能来自同一处。')
        cols = {k: v for k, v in cols.items() if k not in ('probes','full','turns','camera_pct')}
    html = ['''<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>V1 低头复看</title><style>
body{font:16px/1.65 system-ui;background:#f3f6f3;color:#18332e;max-width:1120px;margin:auto;padding:2vw}
section,article{padding:18px;background:white;margin:18px 0;border-radius:12px;overflow:auto}
table{border-collapse:collapse;width:100%;white-space:nowrap}td,th{padding:8px;text-align:right}
th{background:#e1efe8}tr{border-bottom:1px solid #ddd}a{color:#02654e}
div{display:flex;gap:8px}div a{flex:1;min-width:140px;text-align:center}
img{display:block;width:100%;margin:8px 0}</style>''',
            f'<h1>路线四 · {title}</h1>',
            '<a href="scores.csv">逐局数据</a>',
            '' if coast else '　<a href="probes.csv">每次复看</a>',
            '<p>已知开发图，出生点可能不同。观察占比只算复看的镜头动作。最远离开按狩猎起点计算。最大下降按相隔 16 刻的高度差统计，包含跳跃。</p>',
            f'<p>{intro}折返指避险后马上反向转回原方向，再次触发避险。</p>',
            '<article><table><tr>'+''.join(f'<th>{c}</th>' for c in cols.values())+'</tr>']
    for r in summary:
        html.append('<tr>'+''.join(f'<td>{escape(str(r[k]))}</td>' for k in cols)+'</tr>')
    html += ['</table></article><h2>按时刻查看实机原图</h2>',
             '<p>点击放大。图下标明根据该帧执行的动作或观察角度。</p>',
             *cards, '</html>']
    (path/'index.html').write_text(''.join(html), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default='hunt2')
    parser.add_argument('--extra', help='Name of a separate V1 run with jump compensation')
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    if not args.run.isidentifier() or (args.extra and not args.extra.isidentifier()):
        parser.error('Invalid run name')
    root = BASE/'lookdown'
    root.mkdir(exist_ok=True)
    paired = (root/args.run/'shore/plan.json').exists()
    if (args.audit_only or not paired) and (BASE/'terrain_b18/cases.csv').exists():
        save(root/'triggers.csv', audit(BASE/'terrain_b18'))
    if not args.audit_only:
        report(root/args.run, args.extra)


if __name__ == '__main__':
    main()
