"""Cross-check complete decision logs against sparse RGB replays for Route 4."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc_rl.features import EpisodeMemory
from mc_rl.render import encode_frame
from mc_rl.tasks import get_task
from mc_rl.wood_runs import DATA, checksum
from scripts.shelter_study import occupancy

MODEL = 'control_day'
GUARD = 'control_day_guard'
OUT = DATA / 'p0/day_study'
JOBS = [(task, seed, MODEL) for task in ('nightfall', 'survive_day') for seed in (8205,8207)]
JOBS.append(('survive_day', 8207, GUARD))


def risk_tick(states):
    """Replay the new guard on observed states, stopping at first divergence."""
    mem = EpisodeMemory()
    height = None
    dark = 0
    for s in states[:-1]:
        mem.observe(s)
        if s['stage'] in ('site','shelter','inside'):
            break
        if height is None:
            if s['stage'] != 'hunt':
                continue
            height = s['y']
        below = s['y'] <= height - 8
        dark = dark + 1 if below and s['sky'] < .5 and s['light'] <= 4 else 0
        if mem.damage_recent >= 3 or dark >= 5:
            return int(s['ticks']), 'damage' if mem.damage_recent >= 3 else 'dark_descent'
    return None, None


def audit(task, seed, model=MODEL):
    run = DATA / 'p0' / model
    tag = f'{task}_{seed}'
    game, actions, states = [json.loads((run/f'{tag}.{suffix}').read_text())
                             for suffix in ('json', 'trace', 'states')]
    assert (game['model'],game['sha256'],game['task'],game['seed']) == (
        model, checksum(model), task, seed), tag
    assert len(actions) == len(states)-1 == game['decisions']
    assert Counter(s['macro'] for s in states[1:]) == game['macro_hist']
    assert states[-1]['ticks'] == game['survival_steps']
    assert states[-1]['life'] == game['life'] and states[-1]['food'] == game['food']
    spec = get_task(task)
    earned, achievements = {}, {}
    meals = 0
    items = ('log','crafting_table','wooden_sword','wooden_pickaxe','meat')
    collected = Counter()
    for prev, cur, action in zip(states, states[1:], actions):
        assert action[:3] == [prev['ticks'], cur['macro'], cur['phase']]
        for k in items:
            collected[k] += max(0, cur[k] - prev[k])
        if cur['macro'] == 'eat':
            assert prev['food'] < 20 and prev['meat'] > 0
            meals += int(cur['food'] > prev['food'] or cur['meat'] < prev['meat'])
        if cur['stage'] == 'hunt':
            assert prev['ticks'] < 8000
        for key in cur['newly']:
            if key.startswith('★'):
                assert key[1:] not in achievements
                achievements[key[1:]] = int(cur['ticks'])
                continue
            assert key not in earned
            earned[key] = int(cur['ticks'])
        assert cur['score'] == sum(m.points for m in spec.milestones if m.key in earned)
    assert achievements == game['achievements']
    assert earned == game['milestones'] and states[-1]['score'] == game['score']
    assert (spec.success_key in earned) == game['success']
    assert meals == game['events'].get('ate',0)
    assert all(collected[k] == game['collected'].get(k,0) for k in items)
    shelter, stay = occupancy(states)
    seal = shelter.get('sealed')
    assert earned.get('shelter') == (seal if seal is not None and seal <= 12600 else None)
    first = lambda field, value: next((int(s['ticks']) for s in states if s[field] == value), None)
    guard_tick, risk = risk_tick(states)
    if model == GUARD:
        assert risk == game['risk_reason']
    row = dict(model=model, guard_tick=guard_tick, risk=risk, task=task, seed=seed, score=game['score'], success=game['success'],
               ticks=game['survival_steps'], life=game['life'], min_life=min(s['life'] for s in states),
               food=game['food'], **{k:int(collected[k]) for k in items},
               attacks=game['macro_hist'].get('attack',0), meals=meals, hunt=first('stage','hunt'),
               site=first('stage','site'), dig=first('macro','dig_down'), seal=seal,
               depth=stay['depth'], longest=stay['longest'], inside_end=stay['inside_end'],
               cause=game['death_cause'])
    path = run/'replays'/tag
    assert path.with_suffix('.html').stat().st_size > 0
    with np.load(path.with_suffix('.npz'), allow_pickle=False) as data:
        meta = json.loads(str(data['meta']))
        frames = data['frames']
    assert meta['episode'] == game and meta['seed'] == seed
    trace = meta['trace']
    assert frames.shape == (len(trace), 512, 512, 3)
    by_tick = {s['ticks']:s for s in states}
    for f in trace:
        state = by_tick[f['ticks']]
        assert all(state[k] == f[k] for k in ('macro','score','life','food','newly','x','y','z'))
    assert set(earned.values()).issubset({f['ticks'] for f in trace})
    return row, trace, frames


def card(row, trace, frames):
    task, seed = row['task'], row['seed']
    title = '日落' if task == 'nightfall' else '全天'
    title += '复测' if row['model'] == GUARD else '首测'
    status = '达标' if row['success'] else '未达标'
    labels = [('出生',0), ('工作台',next((i for i,f in enumerate(trace) if 'table' in f['newly']),None))]
    for macro, label in [('equip_sword','持剑'), ('attack','首次攻击'), ('eat','尝试进食'), ('dig_down','首次下挖')]:
        labels.append((label, next((i for i,f in enumerate(trace) if f['macro'] == macro), None)))
    if row['seal'] is not None:
        labels.append(('封顶', next((i for i,f in enumerate(trace) if f['ticks']==row['seal']),None)))
    gallery = ''.join(f'<figure><img alt="{label}" src="{encode_frame(frames[i])}">'
                      f'<figcaption>{label} · 第 {int(trace[i]["ticks"]):,} 刻</figcaption></figure>'
                      for label,i in labels if i is not None)
    tools = '剑、镐' if row['wooden_sword'] and row['wooden_pickaxe'] else (
        '剑' if row['wooden_sword'] else '镐' if row['wooden_pickaxe'] else '无')
    metrics = [('存活刻数', f"{row['ticks']:,}"), ('生命 / 饥饿',f"{row['life']:g} / {row['food']:g}"),
               ('原木 / 工作台', f"{row['log']} / {row['crafting_table']}"), ('木制工具',tools),
               ('获肉 / 进食',f"{row['meat']} 块 / {row['meals']} 次"),
               ('封顶时刻',row['seal'] or '未确认'), ('最长连续遮蔽',f"{row['longest']:,} 刻"),
               ('终局仍在坑内','是' if row['inside_end'] else '否')]
    blocks = ''.join(f'<div><dt>{k}</dt><dd>{v}</dd></div>' for k,v in metrics)
    return f"""<section><header><h2>{title} · {seed}　{row['score']:g} 分　{status}</h2>
    <a href="../{row['model']}/replays/{task}_{seed}.html">播放本局 ↗</a></header>
    <dl>{blocks}</dl><div class="strip">{gallery}</div></section>"""


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cards, rows = [], []
    for task,seed,model in JOBS:
        row,trace,frames = audit(task,seed,model)
        print(row)
        rows.append(row)
        cards.append(card(row,trace,frames))
        del frames
    with (OUT/'episodes.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT/'index.html').write_text("""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>路线四 · 一天生存实测</title>
<style>
body{background:#f4f4ee;color:#173531;font:16px/1.6 system-ui,sans-serif;margin:4vw auto;padding:0 4vw;max-width:1140px}
h1,h2,figure,dd{margin:0} h1{font-size:clamp(25px,4vw,40px)}h2{font-size:21px}
section{background:white;border-radius:14px;margin:24px 0;padding:2vw}
header{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px}
a{color:#096954;font-weight:650}header a{background:#145f50;color:white;padding:6px 16px;text-decoration:none;border-radius:7px}
dl,.strip{display:grid;grid-template-columns:repeat(auto-fit,minmax(126px,1fr));gap:12px}
dt,figcaption{color:#52665e;font-size:13px}dd{font-weight:650;font-variant-numeric:tabular-nums}
img{width:100%;border-radius:6px;display:block;margin-bottom:6px}p{max-width:76ch}
</style><body><h1>路线四 · 一天生存实测</h1>
<p>首测两张开发地图，每张各跑日落和全天一次。最后一局是加上提前避险逻辑后对失败地图的单独复测，首测结果全部保留。分数取自各任务的里程碑表。日落看能否活到第 16,000 刻，全天看能否活到第 23,800 刻。两项都要在第 12,600 刻前封顶才有庇护分。</p>
<p>回放按事件和时段抽帧，封顶后加快跳过等待。下表使用每次决策结束时的记录。获肉按背包增量统计，满饥饿时保留食物。点击绿色按钮查看回放。 <a href="episodes.csv">下载逐局 CSV</a></p>
""" + ''.join(cards) + '</body></html>', encoding='utf-8')


if __name__ == '__main__':
    main()
