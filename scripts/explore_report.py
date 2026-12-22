"""Validate explore replays against the task logs and build the local results page."""
import argparse
import csv
from collections import Counter
import json
from pathlib import Path
from statistics import median
import math

import numpy as np


OUT = Path(__file__).resolve().parents[1] / 'runs' / 'route4' / 'p0' / 'control_v2'
GROUPS = {
    '独立复测图': range(7702, 7708),
    '开发图': range(7502, 7508),
    '回归图': (7402, 7403),
    '避险版复测图': range(7602, 7608),
}


def read_episode(folder, group, seed):
    tag = f'explore_{seed}'
    result = json.loads((folder / f'{tag}.json').read_text())
    phases = Counter(step[2] for step in json.loads((folder / f'{tag}.trace').read_text()))
    with np.load(folder / 'replays' / f'{tag}.npz') as data:
        meta = json.loads(data['meta'].item())
    trace = meta['trace']
    assert result == meta['episode'] and result['seed'] == seed
    assert result['task'] == 'explore' and result['model'] == 'control_v2'
    assert len(trace) == 1 + result['decisions'] == 1 + sum(phases.values())
    x, _, z = result['start']
    points = [(t['x'] - x, t['z'] - z) for t in trace]
    distances = [math.hypot(dx, dz) for dx, dz in points]
    assert math.isclose(max(distances), result['max_dist'], abs_tol=1e-5)
    ticks = {}
    for radius in (8, 16, 32):
        key = f'dist{radius}'
        ticks[key] = next((int(t['ticks']) for t, d in zip(trace, distances) if d >= radius), None)
        assert ticks[key] == result['milestones'].get(key)
    assert result['success'] == (ticks['dist32'] is not None and ticks['dist32'] <= 1600)
    replay = f'replays/{tag}.html'
    assert (folder / replay).is_file()
    row = dict(group=group, seed=seed, success=result['success'], score=result['score'],
               **ticks, max_dist=round(max(distances), 2), life=result['life'],
               min_life=min(t['life'] for t in trace), detours=phases['detour'], ledge_turns=phases['ledge'],
               escape_turns=phases['escape'],
               swim_steps=phases['swim'], spawn_x=x, spawn_y=result['start'][1], spawn_z=z,
               replay=replay, sha256=result['sha256'])
    return row, points


def card(row, points):
    path = ' '.join(f'{x:.2f},{z:.2f}' for x, z in points)
    x, z = points[-1]
    times = ' / '.join(str(row[k] or '—') for k in ('dist8', 'dist16', 'dist32'))
    return f"""<article><h3>地图 {row['seed']} · {row['score']:g} 分</h3>
    <svg viewBox="-38 -38 76 76" role="img" aria-label="相对出生点的水平路线">
      <circle r="32" stroke="#9babae" fill="#f4f8f8" stroke-width=".4"/>
      <polyline points="{path}" stroke="#15715e" stroke-width="1" fill="none"/>
      <circle r="1.5" fill="#233343"/><circle cx="{x}" cy="{z}" r="1.5" fill="#d46216"/>
    </svg>
    <b>{times} 刻</b><p>最远 {row['max_dist']} 格<br>生命最低 {row['min_life']:g} · 局末 {row['life']:g}<br>
    绕行 {row['detours']} 次 · 避险转向 {row['ledge_turns']} 次<br>脱困转向 {row['escape_turns']} 拍 · 缺氧上浮 {row['swim_steps']} 拍</p>
    <a href="{row['replay']}">播放本局 ↗</a></article>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=OUT)
    parser.add_argument('--groups', nargs='+', choices=list(GROUPS), default=['独立复测图', '开发图', '回归图'])
    args = parser.parse_args()
    folder = args.folder
    html = ['''<!doctype html><html lang="zh"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>路线四 · 探索实测</title><style>
    body{max-width:980px;margin:auto;padding:24px;background:#f2f5f6;color:#233343;font:16px/1.6 system-ui}
    section{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px}
    article{background:white;border-radius:12px;padding:20px}svg{display:block;width:170px;margin:auto}
    h3{margin:0}a{color:#136653}</style><h1>探索 32 格 · 实机验证</h1>
    <p>路线四 control_v2 · 512 × 512 · 动作重复 8 · 每局上限 1,600 刻</p>
    <p>黑点为出生点，橙点为终点，圆圈半径 32 格。时间依次为首次到达 8、16、32 格的游戏刻。</p>''']
    versions = {'first_attempt': '首版', 'ledge_guard': '高处避险版', 'control_v2': '脱困版'}
    html[0] = html[0].replace('control_v2', versions.get(folder.name, '探索测试'))
    rows = []
    for group in args.groups:
        games = [read_episode(folder, group, s) for s in GROUPS[group]]
        times = [r['dist32'] for r, _ in games if r['success']]
        mid = median(times) if times else '—'
        html.append(f'<h2>{group} · 成功 {len(times)}/{len(games)} · 成功局中位用时 {mid} 刻</h2><section>')
        for row, points in games:
            rows.append(row)
            html.append(card(row, points))
        html.append('</section>')
    assert len({r['sha256'] for r in rows}) == 1
    (folder / 'index.html').write_text(''.join(html) + '</html>', encoding='utf-8')
    with (folder / 'explore.csv').open('w', newline='', encoding='utf-8-sig') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
