"""Verify V6 craft/tools episodes and link their full replays under p0/chain_v6."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc_rl.tasks import get_task
from mc_rl.wood_runs import DATA, checksum

MODEL = 'control_v6'
RUN = DATA / 'p0' / MODEL
OUT = DATA / 'p0' / 'chain_v6'
SEEDS = range(8202, 8214)
TASKS = ('craft', 'tools')
STEPS = {'log1': '1 原木', 'log3': '3 原木', 'planks': '木板', 'stick': '木棍', 'table': '制台',
         'placed': '放台', 'sword': '木剑', 'pickaxe': '木镐', 'wield': '持剑'}


def stages(task):
    return [m.key for m in get_task('craft').milestones] if task == 'craft' else list(STEPS)[1:]


def audit(name, seed, expected):
    tag = f'{name}_{seed}'
    game = json.loads((RUN/f'{tag}.json').read_text())
    actions = json.loads((RUN/f'{tag}.trace').read_text())
    replay = RUN/'replays'/tag
    with np.load(replay.with_suffix('.npz'), allow_pickle=False) as data:
        meta = json.loads(str(data['meta']))
    assert meta['episode'] == game and meta['seed'] == seed, tag
    assert (game['model'], game['sha256'], game['task'], game['seed']) == (MODEL, expected, name, seed), tag
    assert replay.with_suffix('.html').stat().st_size > 0, tag
    assert len(actions) == game['decisions'], tag
    assert Counter(a[1] for a in actions) == game['macro_hist'], tag
    frames = meta['trace']
    assert frames[0]['macro'] == 'reset' and frames[0]['ticks'] == 0, tag
    assert frames[0]['hand'] == 'air' and not any(frames[0][k] for k in (
        'log', 'planks', 'stick', 'crafting_table', 'wooden_sword', 'wooden_pickaxe',
        'dirt', 'meat', 'coal', 'torch')), tag
    by_time = {f['ticks']: f for f in frames}
    ends = [a[0] for a in actions[1:]] + [game['survival_steps']]
    for (_, macro, phase, _), tick in zip(actions, ends):
        if phase == 'craft':
            assert by_time[tick]['macro'] == macro, (tag, tick, macro)
    spec = get_task(name)
    ms = game['milestones']
    scored = {m.key: m for m in spec.milestones}
    observed = {k: int(f['ticks']) for f in frames for k in f['newly'] if k in scored}
    assert ms == observed and game['died'] == bool(game['death_cause']), tag
    assert game['score'] == sum(scored[k].points for k in ms), tag
    assert game['success'] == (spec.success_key in ms), tag
    assert game['full_chain'] == (set(ms) == set(scored)), tag
    for key, tick in ms.items():
        assert 0 < tick <= game['survival_steps'], tag
        assert all(ms[p] <= tick for p in scored[key].requires), (tag, key)
    # In tools, planks and sticks are intermediate inventory gains, not scoring milestones.
    times = {k: ms.get(k) for k in STEPS}
    for k, n in [('planks', 4), ('stick', 1)]:
        first = next((int(f['ticks']) for f in frames if f[k] >= n), None)
        if name == 'craft':
            assert ms.get(k) == first, (tag, k)
        times[k] = first
    for key, item, n in [('log1','log',1), ('log3','log',3), ('table','crafting_table',1),
                         ('sword','wooden_sword',1), ('pickaxe','wooden_pickaxe',1)]:
        if times[key]:
            assert by_time[times[key]][item] >= n, (tag, key)
    if times['placed']:
        f = by_time[times['placed']]
        assert f['macro'] == 'place_table' and game['events']['table_placed'] > 0, tag
    if times['wield']:
        assert by_time[times['wield']]['hand'] == 'wooden_sword', tag
    missing = next((STEPS[k] for k in stages(name) if not times[k]), '')
    finish = ms.get(spec.success_key)
    delay = finish - ms['log3'] if finish and 'log3' in ms else None
    complete = max(ms.values()) if game['full_chain'] else None
    return dict(task=name, seed=seed, score=int(game['score']), success=game['success'],
                full=game['full_chain'], missing=missing, **times, after_log3=delay,
                full_after_log3=complete - ms['log3'] if complete else None,
                logs=int(game['collected'].get('log', 0)), death=game['death_cause'],
                late=','.join(k for k,v in ms.items() if v > spec.horizon),
                ticks=game['survival_steps'], decisions=game['decisions'], life=game['life'],
                x=game['start'][0], y=game['start'][1], z=game['start'][2],
                place_attempts=game['macro_hist'].get('place_table', 0),
                idle=sum(a[2] == 'idle' for a in actions),
                replay=f'../{MODEL}/replays/{tag}.html', sha256=expected)


def summarize(name, rows):
    def med(k):
        vals = [r[k] for r in rows if r[k] is not None]
        return median(vals) if vals else None

    total = len(rows)
    post = [r for r in rows if r['log3'] is not None]
    return dict(n=total, score=round(mean(r['score'] for r in rows), 2),
                success=sum(r['success'] for r in rows), full=sum(r['full'] for r in rows),
                reached={k: sum(r[k] is not None for r in rows) for k in stages(name)},
                success_after_log3=sum(r['success'] for r in post),
                full_after_log3=sum(r['full'] for r in post),
                median_full_after_log3=med('full_after_log3'),
                median_success=med(get_task(name).success_key), median_after_log3=med('after_log3'),
                late={r['seed']:r['late'] for r in rows if r['late']},
                deaths=sum(bool(r['death']) for r in rows),
                retry=[r['seed'] for r in rows if r['place_attempts'] > 1])


def section(name, rows, summary):
    task = get_task(name)
    keys = stages(name)
    s = summary
    hit = s['reached']['log3']
    goal = STEPS[task.success_key]
    timing = (f"达标局{goal}中位时间为 {s['median_success']:g} 刻。" if s['success'] else '')
    if s['median_after_log3'] is not None:
        timing += f"从凑齐原木到{goal}的中位间隔为 {s['median_after_log3']:g} 刻。"
    if name == 'tools' and s['full']:
        timing += f"满分局从凑齐原木到完成全部步骤的中位间隔为 {s['median_full_after_log3']:g} 刻。"
    label = '放下工作台' if name == 'craft' else '做出木镐'
    html = [f"""<section><h2>{task.title} · {s['score']:g} 分</h2>
    <p>限时 {task.horizon:,} 刻，{label}即达标。达标 <b>{s['success']}/{s['n']}</b>，满分 <b>{s['full']}/{s['n']}</b>。
    {hit} 局采够原木，其中 {s['success_after_log3']} 局达标。{timing}</p>
    <div><table><thead><tr><th>地图 / 回放</th><th>分数</th><th>采木数</th>"""]
    html.extend(f'<th>{STEPS[k]}<br><small>{s["reached"][k]}/{s["n"]}</small></th>' for k in keys)
    html.append('<th>首次缺项</th><th>结束时刻</th></tr></thead><tbody>')
    for row in rows:
        outcome = 'ok' if row['full'] else 'miss'
        html.append(f'<tr><td><a href="{row["replay"]}">{row["seed"]} ↗</a></td>'
                    f'<td class="{outcome}">{row["score"]}</td><td>{row["logs"]}</td>')
        html.extend(f'<td>{row[k] or "—"}</td>' for k in keys)
        end = '死亡' if row['death'] else ('' if row['full'] else '超时')
        html.append(f'<td>{row["missing"] or "完成"}</td><td>{row["ticks"]} {end}</td></tr>')
    html.append('</tbody></table></div>')
    if s['late']:
        html.append(f"<p>跨过时限结算的里程碑有 {s['late']}。</p>")
    if s['retry']:
        html.append('<p>多次尝试放台的地图有 ' + '、'.join(map(str, s['retry'])) + '。</p>')
    return ''.join(html) + '</section>'


def main():
    expected = checksum(MODEL)
    rows, results = [], {}
    page = ['''<!doctype html><html lang="zh"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>路线四 · 基础合成与木制工具</title><style>
    body{font:16px/1.7 system-ui;color:#193328;background:#f6f8f6;max-width:1080px;margin:36px auto;padding:0 16px}
    section{margin:36px 0}section div{overflow:auto}table{width:100%;border-collapse:collapse;background:white}
    th,td{padding:7px 10px;border-bottom:1px solid #dae4df;text-align:right;white-space:nowrap}
    th:first-child,td:first-child{text-align:left}small{font-weight:400;color:#557164}
    a,.ok{color:#00624b;font-weight:650}.miss{color:#a23d18;font-weight:bold}
    h1,h2{line-height:1.25}h2{margin-bottom:0}</style>
    <h1>路线四 V6 · 从采木到合成</h1>
    <p>12 张地图，每项各自从空背包开局。相同地图的出生位置可能不同。点击地图编号播放回放。
    各步骤显示首次完成的游戏刻，横线表示未完成。工具任务的木板和木棍时间来自背包记录，不额外计分。
    工具满分还需做出并手持木剑。</p>
    <p><a href="episodes.csv">逐局 CSV</a>　<a href="../wood_study/">采木对照</a></p>''']
    for task in TASKS:
        games = [audit(task, seed, expected) for seed in SEEDS]
        results[task] = summarize(task, games)
        print(task, results[task])
        rows.extend(games)
        page.append(section(task, games, results[task]))
    page.append('<small>MineRL · 512 × 512 · 动作重复 8 · README 6.5 单项任务分</small></html>')
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT/'index.html').write_text(''.join(page), encoding='utf-8')
    (OUT/'summary.json').write_text(json.dumps(results, ensure_ascii=False, indent=2))
    with (OUT/'episodes.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
