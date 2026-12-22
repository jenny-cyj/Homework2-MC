"""Audit the transition from hunting to eating against raw MineRL replay state."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc_rl.features import MEAT_ITEMS
from mc_rl.render import encode_frame
from mc_rl.tasks import get_task
from mc_rl.wood_runs import DATA, checksum

MODEL = 'control_eat'
RUN = DATA/'p0'/MODEL
OUT = DATA/'p0/eat_study'
SEEDS = (8205, 8206, 8207, 8208)
SPEC = get_task('eat')


def audit(seed):
    tag = f'eat_{seed}'
    game = json.loads((RUN/f'{tag}.json').read_text())
    actions = json.loads((RUN/f'{tag}.trace').read_text())
    replay = RUN/'replays'/tag
    assert replay.with_suffix('.html').stat().st_size, tag
    assert (game['model'],game['seed'],game['task'],game['sha256']) == (MODEL,seed,'eat',checksum(MODEL)), tag
    with np.load(replay.with_suffix('.npz'),allow_pickle=False) as d:
        meta = json.loads(str(d['meta']))
    assert meta['episode'] == game and meta['seed'] == seed, tag
    trace = meta['trace']
    assert len(trace) == game['decisions']+1 == len(actions)+1, tag
    assert trace[0]['macro']=='reset' and not any(trace[0][k] for k in (
        'log','planks','stick','crafting_table','wooden_sword','wooden_pickaxe','meat')), tag
    assert all(t==trace[i]['ticks'] and a==trace[i+1]['macro']
               for i,(t,a,_,_) in enumerate(actions)), tag
    assert Counter(a[1] for a in actions) == game['macro_hist'], tag
    assert trace[-1]['ticks']==game['survival_steps'] and trace[-1]['food']==game['food'], tag
    ms = game['milestones']
    milestones = {m.key:m for m in SPEC.milestones}
    assert ms == {k:r['ticks'] for r in trace for k in r['newly'] if k in milestones}, tag
    assert game['score'] == sum(milestones[k].points for k in ms), tag
    assert game['success'] == ('ate' in ms), tag
    assert ('fed' in ms) == (game['success'] and game['food']>=18), tag

    def first(test):
        return next((i for i,row in enumerate(trace) if test(row)),None)

    def tick(i):
        return int(trace[i]['ticks']) if i is not None else None

    sword = first(lambda r: r['hand']=='wooden_sword')
    meat = first(lambda r: r['meat']>=1)
    hold = first(lambda r: r['hand'] in MEAT_ITEMS)
    ate = first(lambda r: r['ticks']==ms.get('ate'))
    assert tick(meat)==ms.get('meat1') and tick(hold)==ms.get('hold'), tag
    gained = sum(max(0,b['meat']-a['meat']) for a,b in zip(trace,trace[1:]))
    assert gained == game['collected'].get('meat',0), tag
    if ate is not None:
        before, after = trace[ate-1], trace[ate]
        assert meat <= hold < ate and after['macro']=='eat', tag
        assert before['hand'] in MEAT_ITEMS and before['food'] < 20, tag
        assert before['meat']>after['meat'] or before['food']<after['food'], tag
    hist = game['macro_hist']
    points = {'获得肉': meat, '主手拿肉': hold, '进食前': ate-1 if ate else None, '进食后': ate}
    if meat is None:
        attempts = [i for i,a in enumerate(actions) if a[1]=='attack']
        points = {f'第 {j+1} 次挥击前':attempts[j] for j in
                  np.linspace(0,len(attempts)-1,min(3,len(attempts))).round().astype(int)}
        if not attempts:
            points = {'开局':0, '中途':len(trace)//2}
        points['结束'] = len(trace)-1
    elif not ate:
        points['结束'] = len(trace)-1
    row = dict(seed=seed,score=int(game['score']),success=game['success'],sword=tick(sword),
               attacks=hist.get('attack',0),gained=int(gained),meat1=tick(meat),hold=tick(hold),
               item=trace[hold]['hand'] if hold else None,food_at_pickup=trace[meat]['food'] if meat else None,
               sprints=hist.get('sprint_jump',0),attempts=hist.get('eat',0),ate=tick(ate),
               meat_before=before['meat'] if ate else None,meat_after=after['meat'] if ate else None,
               food_before=before['food'] if ate else None,food_end=game['food'],life=game['life'],
               end=game['survival_steps'],death=game['death_cause'],start=game['start'],
               late=','.join(k for k,v in ms.items() if v>SPEC.horizon),
               replay=f'../{MODEL}/replays/{tag}.html',sha256=game['sha256'])
    cards = []
    with np.load(replay.with_suffix('.npz'),allow_pickle=False) as d:
        images = d['frames']
        assert len(images)==len(trace)
        for label,i in points.items():
            if i is None:
                continue
            r = trace[i]
            cards.append(f"""<figure><img loading="lazy" src="{encode_frame(images[i])}" alt="{label}">
            <figcaption>{label} · {tick(i)} 刻<br>肉 {r['meat']:g} 块 · 饥饿 {r['food']:g}
            <br>主手 {r['hand']}</figcaption></figure>""")
    return row, ''.join(cards)


def main():
    rows, cards = zip(*(audit(seed) for seed in SEEDS))
    OUT.mkdir(exist_ok=True, parents=True)
    counts = {k:sum(r[k] is not None for r in rows) for k in ('sword','meat1','hold','ate')}
    counts.update(n=len(rows), full=sum(r['score']==100 for r in rows),mean=mean(r['score'] for r in rows))
    print(counts)
    page = ['''<!doctype html><html lang="zh"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>路线四 · 进食</title>
    <style>body{max-width:1100px;margin:30px auto;padding:0 16px;font:16px/1.65 system-ui;
    background:#f4f6f4;color:#162d24}table{width:100%;white-space:nowrap;border-collapse:collapse}
    th,td{text-align:right;padding:8px;border-bottom:1px solid #d5e1dd}section{overflow:auto}
    a{color:#006447;font-weight:600}article{display:grid;gap:12px;grid-template-columns:repeat(auto-fill,minmax(225px,1fr))}
    figure{margin:0;background:white}img{width:100%;display:block}figcaption{padding:8px}</style>
    <h1>路线四 · 从狩猎到进食</h1>''',
    f'''<p>共 {counts["n"]} 局，拿到肉 {counts["meat1"]} 局，主手拿肉 {counts["hold"]} 局，
    吃下肉 {counts["ate"]} 局，满分 {counts["full"]} 局。平均得分 {counts["mean"]:g}。</p>''',
    '''<p>每局空背包重新开局，限时 7,200 刻。获得肉 30 分，拿在手里 15 分，吃下去 35 分，
    吃完时饥饿值至少 18 再得 20 分。点击地图编号看回放。<a href="episodes.csv">逐局数据</a> ·
    <a href="../hunt_study/">上轮狩猎</a></p><section><table><thead><tr><th>地图</th><th>分数</th>
    <th>持剑时刻</th><th>挥击次数</th><th>拿肉时刻</th><th>手持时刻</th><th>冲刺次数</th>
    <th>吃下时刻</th><th>局末饥饿值</th><th>局末生命</th></tr></thead><tbody>''']
    for row in rows:
        print({k:v for k,v in row.items() if k!='sha256'})
        page.append(f'<tr><td><a href="{row["replay"]}">{row["seed"]} ↗</a></td>')
        for k in ('score','sword','attacks','meat1','hold','sprints','ate','food_end','life'):
            page.append(f'<td>{row[k]:g}</td>' if row[k] is not None else '<td>—</td>')
        page.append('</tr>')
    page.append('</tbody></table></section>')
    for row,group in zip(rows,cards):
        page.append(f'<h2>地图 {row["seed"]} · {row["score"]} 分</h2><article>{group}</article>')
    (OUT/'index.html').write_text(''.join(page)+'</html>',encoding='utf-8')
    (OUT/'summary.json').write_text(json.dumps(counts,indent=2))
    with (OUT/'episodes.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
