"""Audit Route 4 wood runs, then link the original replays without copying them."""
import csv
import sys
import json
from collections import Counter
from pathlib import Path
from statistics import median, mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc_rl.wood_runs import DATA, checksum
OUT = DATA / 'p0/wood_study'
DEV = range(7502, 7508)
CHECK = range(8102, 8114)
PLAN = [
    ('开发图', 'control_v3', 'CNN + V3', DEV),
    ('开发图', 'control_yolo', 'YOLO + V3', DEV),
    ('开发图', 'control_v4', 'YOLO + V4', DEV),
    ('开发图', 'control_v5', 'YOLO + V5', DEV),
    ('开发图', 'control_v6', 'YOLO + V6', DEV),
    ('第一批新图', 'control_v5', 'YOLO + V5', CHECK),
    ('首批失败图复测', 'control_v6', 'YOLO + V6', (8105, 8110, 8113)),
    ('第二批新图', 'control_v6', 'YOLO + V6', range(8202, 8214)),
]


def read(group, model, seed, checksum):
    folder = DATA / 'p0' / model
    base = f'wood_{seed}'
    r = json.loads((folder / f'{base}.json').read_text())
    trace = json.loads((folder / f'{base}.trace').read_text())
    assert r['sha256'] == checksum
    assert (r['task'], r['seed'], r['model']) == ('wood', seed, model)
    assert len(trace) == r['decisions']
    assert Counter(e[1] for e in trace) == r['macro_hist']
    assert (folder / 'replays' / f'{base}.html').is_file()
    logs = int(r['collected']['log'])
    score = sum(points for n, points in ((1,40), (3,35), (5,25)) if logs >= n)
    assert r['success'] == (logs >= 3) and r['full_chain'] == (logs >= 5)
    assert r['score'] == score
    ms = r['milestones']
    for n in (1,3,5):
        assert (f'log{n}' in ms) == (logs >= n)
    assert sorted(ms.values()) == [ms[k] for k in ('log1','log3','log5') if k in ms]
    assert all(0 < t <= r['survival_steps'] for t in ms.values())
    return dict(group=group, model=model, seed=seed, logs=logs, score=score,
                log1=ms.get('log1'), log3=ms.get('log3'), log5=ms.get('log5'),
                chops=r['macro_hist'].get('chop', 0), ticks=r['survival_steps'],
                life=r['life'], died=r['died'], decisions=r['decisions'], seconds=r['seconds'],
                x=r['start'][0], y=r['start'][1], z=r['start'][2],
                replay=f'../{model}/replays/{base}.html', sha256=r['sha256'])


def summarize(rows):
    times = [r['log3'] for r in rows if r['log3']]
    return dict(n=len(rows), success=len(times), full=sum(bool(r['log5']) for r in rows),
                score=round(mean(r['score'] for r in rows), 2),
                median3=median(times) if times else None,
                late=[r['seed'] for r in rows if any((r[k] or 0)>2400 for k in ('log1','log3','log5'))],
                deaths=sum(r['died'] for r in rows))


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    html = ['''<!doctype html><html lang="zh"><meta charset="utf-8"><title>采木实测 · 路线四</title>
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <style>body{font:16px/1.65 system-ui;background:#f5f6f3;color:#19342a;margin:36px auto;padding:0 20px;max-width:960px}
    section{overflow:auto}table{border-collapse:collapse;background:white;width:100%}
    td,th{border-bottom:1px solid #dae2db;padding:10px;text-align:right;white-space:nowrap}
    th:first-child,td:first-child{text-align:left}a{color:#086a52;font-weight:600}
    small{color:#465452}h2{margin:2em 0 .55em}h1{margin-bottom:.2em}</style>
    <h1>采木实测 · 路线四</h1>
    <p>按 README 6.5，拿到 1、3、5 块原木分别累计 40、75、100 分。3 块达标，5 块满分。
    三级里程碑用游戏刻计时，第三块中位时间仅统计达标局。点击地图编号播放该局。</p>
    <small>真实游戏，512 × 512，动作重复 8。开发图用于改进，两批新图各自验收，失败图复测单列。同一种子可能有不同出生点。
    任务上限 2,400 刻，按原框架结算最后一个宏动作。</small>
    <p><a href="wood.csv">逐局 CSV</a></p>''']
    rows, summary = [], []
    # Show the frozen candidate's independent check before older runs.
    for group, model, label, seeds in [PLAN[-1], *PLAN[:-1]]:
        expected = checksum(model)
        games = [read(group, model, s, expected) for s in seeds]
        rows.extend(games)
        a = summarize(games)
        summary.append(dict(group=group,model=model,**a))
        print(group, label, a)
        html.append(f"""<h2>{group} · {label}　{a['score']:g} 分</h2>
        <p>达标 {a['success']}/{a['n']}　满分 {a['full']}/{a['n']}　第三块中位 {a['median3'] or '—'} 刻　死亡 {a['deaths']} 局</p>
        <section><table><tr><th>地图 / 回放</th><th>原木</th><th>得分</th><th>第 1 / 3 / 5 块</th>
        <th>挥砍宏动作</th><th>剩余生命</th><th>出生坐标</th></tr>""")
        for r in games:
            times = ' / '.join(str(r[k] or '—') for k in ('log1','log3','log5'))
            html.append(f"""<tr><td><a href="{r['replay']}">{r['seed']} ↗</a></td>
            <td>{r['logs']}</td><td>{r['score']}</td><td>{times}</td><td>{r['chops']}</td>
            <td>{r['life']:g}</td><td>{r['x']}, {r['y']}, {r['z']}</td></tr>""")
        html.append('</table></section>')
        if a['late']:
            html.append(f"<p>里程碑超过 2,400 刻的地图有 {a['late']}。</p>")
    (OUT/'index.html').write_text(''.join(html) + '</html>', encoding='utf-8')
    (OUT/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    with (OUT/'wood.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
