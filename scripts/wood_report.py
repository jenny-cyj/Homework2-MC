"""Compare a fixed set of native MineRL wood runs. Bundle the HTML replays for sharing."""
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'runs' / 'route4'
OUT = DATA / 'p0' / 'wood_comparison'
GROUPS = {'开发图': range(7502, 7508), '回归图': (7402, 7403)}
MODELS = {'prototype': DATA / 'prototype', 'control_v3': DATA / 'p0' / 'control_v3'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_game(group, seed, model):
    folder = MODELS[model]
    tag = f'wood_{seed}'
    result = json.loads((folder / f'{tag}.json').read_text())
    trace = json.loads((folder / f'{tag}.trace').read_text())
    phases = Counter(step[2] for step in trace)
    expected = [DATA / 'trunk.pt', ROOT / 'mc_rl' / 'woodland.py']
    if model == 'control_v3':
        expected.extend(ROOT / 'mc_rl' / f'woodland_{v}.py' for v in ('v2', 'v3'))
    assert result['sha256'] == ':'.join(map(digest, expected))
    assert (result['task'], result['seed'], result['model']) == ('wood', seed, model)
    assert len(trace) == result['decisions']
    assert Counter(step[1] for step in trace) == result['macro_hist']
    logs = int(result['collected'].get('log', 0))
    ms = result['milestones']
    assert result['success'] == (logs >= 3) == ('log3' in ms)
    assert result['full_chain'] == (logs >= 5) == ('log5' in ms)
    # A chop can straddle the horizon. Keep the raw task result and report
    # its actual timestamp instead of clipping it to the nominal time limit.
    assert all(ms[k] <= result['survival_steps'] for k in ('log1', 'log3', 'log5') if k in ms)
    replay = f'{model}_{tag}.html'
    shutil.copyfile(folder / 'replays' / f'{tag}.html', OUT / replay)
    x, y, z = result['start']
    return dict(group=group, seed=seed, variant=model, spawn_x=x, spawn_y=y, spawn_z=z,
                success=result['success'], full_chain=result['full_chain'], logs=logs,
                log1_tick=ms.get('log1'), log3_tick=ms.get('log3'), log5_tick=ms.get('log5'),
                score=result['score'], ticks=result['survival_steps'], life=result['life'],
                death_cause=result['death_cause'], chop_count=result['macro_hist'].get('chop', 0),
                search_moves=phases['explore'], recoveries=phases['recover'],
                max_dist=round(result['max_dist'], 2), replay=replay, sha256=result['sha256'])


def stats(rows):
    times = [r['log3_tick'] for r in rows if r['success']]
    return (f"达标 {len(times)}/{len(rows)} · 采满 {sum(r['full_chain'] for r in rows)}/{len(rows)}"
            f" · 第三根中位用时 {median(times) if times else '—'} 刻")


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    html = ['''<!doctype html><html lang="zh"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>路线四 · 采木对照</title>
    <style>body{font:16px/1.65 system-ui;color:#193248;background:#f6f8fb;margin:32px auto;padding:0 20px;max-width:960px}
    table{border-collapse:collapse;width:100%;background:white}td,th{border:1px solid #dbe4eb;padding:12px;text-align:left}
    a{color:#076453;font-weight:bold}small{color:#546577}h2{margin-top:2em}</style>
    <h1>采木实测 · 原版与导航版</h1>
    <p>点击每局的原木数量播放回放。2,400 刻内拿到 3 根即达标，5 根为满分。中位用时仅统计拿到第三根的局。
    同图出生点可能不同，坐标见逐局记录。两版使用同一树干 CNN，差异包含移动和采木控制。</p>
    <a href="wood.csv">下载逐局记录</a>''']
    rows = []
    for group, seeds in GROUPS.items():
        html.append(f'<h2>{group}</h2>')
        groups = {}
        for model, label in zip(MODELS, ('原版', '导航版')):
            games = [read_game(group, seed, model) for seed in seeds]
            groups[model] = games
            rows.extend(games)
            print(group, label, stats(games))
            html.append(f'<p>{label}　{stats(games)}</p>')
        html.append('<table><tr><th>地图</th><th>原版</th><th>导航版</th></tr>')
        for pair in zip(*groups.values()):
            html.append(f"<tr><th>{pair[0]['seed']}</th>")
            for r in pair:
                times = ' / '.join(str(r[f'log{k}_tick'] or '—') for k in (1, 3, 5))
                status = '成功' if r['success'] else (r['death_cause'] or '超时')
                html.append(f"""<td><a href="{r['replay']}">{r['logs']} 根 · {status} ↗</a>
                <br>第 1 / 3 / 5 根　{times} 刻<br><small>挥砍 {r['chop_count']} 次 ·
                出生点 ({r['spawn_x']}, {r['spawn_y']}, {r['spawn_z']})</small></td>""")
            html.append('</tr>')
        html.append('</table>')
    html.append('<h2>导航版 · 后续合成检查</h2>')
    for seed in GROUPS['回归图']:
        tag = f'craft_{seed}'
        folder = MODELS['control_v3']
        path = folder / f'{tag}.json'
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        assert result['sha256'] == rows[-1]['sha256']
        replay = f'control_v3_{tag}.html'
        shutil.copyfile(folder / 'replays' / f'{tag}.html', OUT / replay)
        ms = result['milestones']
        html.append(f'<p><a href="{replay}">{seed} · {result["score"]:g} 分 ↗</a>　'
                    f'第三根 {ms.get("log3", "—")} 刻 · 放下工作台 {ms.get("placed", "—")} 刻</p>')
    (OUT / 'index.html').write_text(''.join(html) + '</html>', encoding='utf-8')
    with (OUT / 'wood.csv').open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
