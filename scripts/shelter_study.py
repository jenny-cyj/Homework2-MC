"""Audit V6 shelter scoring and uninterrupted occupancy after placement."""
from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc_rl.render import encode_frame
from mc_rl.tasks import get_task
from mc_rl.wood_runs import DATA, checksum

MODEL = 'control_v6'
RUN = DATA / 'p0' / MODEL
OUT = DATA / 'p0/shelter_study'
GROUPS = {'开发图': (8205, 8206, 8207, 8208), '回归图': (7402, 7403)}
SPEC = get_task('shelter')


def occupancy(trace):
    """Reconstruct task ticks and time consecutive covered observations separately."""
    anchor = start = first400 = None
    depth = total = longest = 0
    placed = []
    milestones = {}
    for prev, frame in zip(trace, trace[1:]):
        tick = int(frame['ticks'])
        assert tick > prev['ticks']
        if anchor is None and frame['macro'] == 'dig_down':
            anchor = prev
        inside = False
        if anchor is not None:
            radius = math.hypot(frame['x']-anchor['x'], frame['z']-anchor['z'])
            if radius <= 1.5:
                drop = anchor['y']-frame['y']
                depth = max(depth, drop)
                inside = drop >= 1
        assert math.isclose(depth, frame['depth'])
        for n in (1, 2, 3):
            if depth >= n:
                milestones.setdefault(f'dig{n}', tick)
        if frame['placements'] > prev['placements']:
            assert frame['macro'] == 'seal_above'
            placed.append(tick)
        assert len(placed) == frame['placements']
        if inside and depth >= 2 and placed and frame['sky'] < .5:
            milestones.setdefault('sealed', tick)
            # The framework includes the whole macro which first ended sealed.
            total += tick - prev['ticks']
            if total >= 400:
                milestones.setdefault('stay', tick)
            if start is None:
                start = tick
            longest = max(longest, tick-start)
            if first400 is None and tick-start >= 400:
                first400 = tick
        else:
            start = None
        assert total == frame['sealed_ticks']
    return milestones, dict(depth=depth, placements=len(placed), first400=first400,
                            longest=longest, inside_end=start is not None)


def audit(seed, group):
    tag = f'shelter_{seed}'
    game = json.loads((RUN/f'{tag}.json').read_text())
    actions = json.loads((RUN/f'{tag}.trace').read_text())
    path = RUN/'replays'/tag
    assert path.with_suffix('.html').stat().st_size > 0, tag
    assert (game['model'],game['sha256'],game['task'],game['seed']) == (
        MODEL,checksum(MODEL),'shelter',seed), tag
    with np.load(path.with_suffix('.npz'), allow_pickle=False) as d:
        meta = json.loads(str(d['meta']))
        frames = d['frames']
    trace = meta['trace']
    assert meta['episode'] == game and meta['seed'] == seed, tag
    assert len(trace) == len(frames) == len(actions)+1 == game['decisions']+1, tag
    assert trace[0]['macro'] == 'reset' and trace[0]['ticks'] == 0, tag
    assert not any(trace[0][k] for k in ('placements','dirt','cobblestone','wooden_pickaxe')), tag
    assert all(row[0]==trace[i]['ticks'] and row[1]==trace[i+1]['macro']
               for i,row in enumerate(actions)), tag
    assert Counter(a[1] for a in actions) == game['macro_hist'], tag
    ms, extra = occupancy(trace)
    assert ms == game['milestones'], (tag, ms, game['milestones'])
    assert game['score'] == sum(m.points for m in SPEC.milestones if m.key in ms), tag
    assert game['success'] == ('sealed' in ms), tag
    assert game['survival_steps'] == trace[-1]['ticks'], tag
    assert game['died'] or game['survival_steps'] >= SPEC.horizon, tag
    assert math.isclose(extra['depth'],game['shaft_depth']), tag
    count = game['macro_hist']
    row = dict(group=group,seed=seed,score=int(game['score']),success=game['success'],
               **{m.key:ms.get(m.key) for m in SPEC.milestones}, **extra,
               digs=count.get('dig_down',0),attempts=count.get('seal_above',0),
               dirt=int(game['collected'].get('dirt',0)),dirt_end=trace[-1]['dirt'],
               min_life=min(f['life'] for f in trace),life=game['life'],end=game['survival_steps'],
               death=game['death_cause'],late=','.join(k for k,t in ms.items() if t>SPEC.horizon),
               replay=f'../{MODEL}/replays/{tag}.html',start=game['start'],sha256=game['sha256'])
    points = {0:'出生点',len(trace)-1:'局末'}
    digs = [i for i,f in enumerate(trace) if f['macro']=='dig_down']
    if digs:
        points[digs[-1]] = '最后一次下挖'
    attempts = [i for i,f in enumerate(trace) if f['macro']=='seal_above']
    if attempts:
        points[attempts[0]] = '首次尝试封顶'
    if 'sealed' in ms:
        points[next(i for i,f in enumerate(trace) if f['ticks']==ms['sealed'])] = '首次封顶'
    cards = []
    for i, label in sorted(points.items()):
        f = trace[i]
        cards.append(f"""<figure><img loading="lazy" alt="{label}" src="{encode_frame(frames[i])}">
        <figcaption>{label} · {f['ticks']:g} 刻<br>高度 {f['y']:g} · 泥土 {f['dirt']:g} 块<br>
        已确认放置 {f['placements']} 次<br>
        {'可见天空' if f['sky']>=.5 else '不见天空'} · 生命 {f['life']:g}</figcaption></figure>""")
    return row, ''.join(cards)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    page = ['''<!doctype html><html lang="zh"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>路线四 · 挖坑封顶</title>
    <style>body{max-width:1080px;margin:32px auto;padding:0 16px;font:16px/1.65 system-ui;
    background:#f4f6f4;color:#162d24}table{width:100%;white-space:nowrap;border-collapse:collapse}
    th,td{text-align:right;padding:8px;border-bottom:1px solid #d5e1dd}section{overflow:auto}
    a{color:#006447;font-weight:600}article{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(220px,1fr))}
    figure{margin:0;background:white}img{width:100%;display:block}figcaption{padding:8px}</style>
    <h1>路线四 V6 · 挖坑封顶</h1><p>点击地图编号查看回放。任务限时 2,400 刻，封顶即达标。
    挖到 3 格、封顶并累计停留 400 刻得满分。<a href="episodes.csv">下载逐局数据</a></p>
    <p>框架按动作结束时的状态累计整段时长。连续停留另从首次观测到封顶开始计时，
    中途离开或见到天空就重新计时。表格时间单位为游戏刻。</p>''']
    rows, results = [], {}
    for group, seeds in GROUPS.items():
        games, cards = zip(*(audit(s,group) for s in seeds))
        rows.extend(games)
        times = [r['sealed'] for r in games if r['success']]
        stats = dict(n=len(seeds), success=len(times),full=sum(r['score']==100 for r in games),
                     mean=mean(r['score'] for r in games), median=median(times) if times else None,
                     continuous=sum(r['longest']>=400 for r in games),
                     inside_end=sum(r['inside_end'] for r in games),
                     unhurt=sum(r['min_life']>=20 for r in games))
        results[group] = stats
        print(group,stats)
        page.append(f"""<h2>{group} · 平均 {stats['mean']:g} 分</h2>
        <p>共 {stats['n']} 局，封顶 {stats['success']} 局，满分 {stats['full']} 局，
        连续待满 400 刻 {stats['continuous']} 局，全程无伤 {stats['unhurt']} 局。</p>
        <section><table><thead><tr><th>地图</th><th>得分</th><th>最深格数</th><th>封顶时刻</th>
        <th>停留计分时刻</th><th>连续满 400 时刻</th><th>最长连续停留</th><th>最低生命</th>
        <th>局末仍在坑内封顶</th></tr></thead><tbody>""")
        for r in games:
            print({k:v for k,v in r.items() if k!='sha256'})
            page.append(f'<tr><td><a href="{r["replay"]}">{r["seed"]} ↗</a></td>')
            for k in ('score','depth','sealed','stay','first400','longest','min_life'):
                page.append(f'<td>{r[k]:g}</td>' if r[k] is not None else '<td>—</td>')
            page.append(f'<td>{"是" if r["inside_end"] else "否"}</td></tr>')
        page.append('</tbody></table></section>')
        for r, gallery in zip(games,cards):
            page.append(f'<h3>地图 {r["seed"]} · {r["score"]} 分</h3><article>{gallery}</article>')
    (OUT/'index.html').write_text(''.join(page)+'</html>',encoding='utf-8')
    (OUT/'summary.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
    with (OUT/'episodes.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
