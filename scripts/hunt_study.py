"""Check native MineRL games and display the RGB observations used before attacks."""
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mc_rl.render import encode_frame
from mc_rl.wood_runs import DATA, checksum
from mc_rl.tasks import get_task

MODEL = 'control_hunt'
RUN = DATA/'p0'/MODEL
OUT = DATA/'p0/hunt_study'
SEEDS = range(8205,8209)
TRACK = ('track','strike','close_in')


def card(frame, label, box=None):
    overlay = ''
    if box:
        u,v,w,h,score,_ = box
        overlay = (f'<span style="left:{100*(u-w/2)}%;top:{100*(v-h/2)}%;'
                   f'width:{100*w}%;height:{100*h}%"></span>')
        label += f' · {score:.2f}'
    return (f'<figure><div><img loading="lazy" src="{encode_frame(frame)}">{overlay}</div>'
            f'<figcaption>{label}</figcaption></figure>')


def read_game(seed, model=MODEL):
    name = f'hunt_{seed}'
    directory = DATA/'p0'/model
    game = json.loads((directory/f'{name}.json').read_text())
    actions = json.loads((directory/f'{name}.trace').read_text())
    replay = directory/'replays'/name
    assert replay.with_suffix('.html').stat().st_size
    assert (game['task'],game['seed'],game['model'],game['sha256']) == ('hunt',seed,model,checksum(model))
    assert len(actions) == game['decisions']
    assert Counter(row[1] for row in actions) == game['macro_hist']
    with np.load(replay.with_suffix('.npz'),allow_pickle=False) as d:
        meta = json.loads(str(d['meta']))
        frames = d['frames']
    obs = meta['trace']
    assert len(actions)+1 == len(obs) == len(frames)
    assert meta['episode'] == game and meta['seed'] == seed
    assert obs[0]['macro'] == 'reset' and not any(obs[0][k] for k in
        ('log','planks','stick','crafting_table','meat','wooden_sword','wooden_pickaxe'))
    assert all(row[0] == obs[i]['ticks'] and row[1] == obs[i+1]['macro']
               for i,row in enumerate(actions))
    gained = [i for i in range(1,len(obs)) if obs[i]['meat'] > obs[i-1]['meat']]
    meat = int(sum(obs[i]['meat']-obs[i-1]['meat'] for i in gained))
    assert meat == game['collected'].get('meat',0) == obs[-1]['meat']
    spec = get_task('hunt')
    ms = game['milestones']
    assert ms == {k:f['ticks'] for f in obs for k in f['newly'] if k in ms}
    assert game['score'] == sum(m.points for m in spec.milestones if m.key in ms)
    assert game['success'] == ('meat1' in ms) == (meat >= 1)
    assert ('meat3' in ms) == (meat >= 3)
    assert ('healthy' in ms) == (meat >= 1 and game['life'] >= 14)
    assert game['survival_steps'] == obs[-1]['ticks']
    picks = [i for i,(_,_,phase,box) in enumerate(actions) if phase in TRACK and box]
    swings = [i for i,(_,a,_,_) in enumerate(actions) if a == 'attack']
    armed = next((int(f['ticks']) for f in obs if f['hand']=='wooden_sword'),None)
    row = dict(seed=seed,score=int(game['score']),success=game['success'],meat=meat,
               sword=armed,first_target=actions[picks[0]][0] if picks else None,
               target_frames=len(picks),attacks=len(swings),meat1=ms.get('meat1'),
               meat3=ms.get('meat3'),life=game['life'],death=game['death_cause'],
               ticks=game['survival_steps'],late=','.join(k for k,t in ms.items() if t>spec.horizon),
               replay=f'../{model}/replays/{name}.html',start=game['start'],sha256=game['sha256'],
               model=model,rejected=game.get('rejected_boxes'))
    cards = []
    for i in sorted(set(picks[:1]+swings+gained)):
        if i in gained:
            cards.append(card(frames[i],f"{int(obs[i]['ticks'])} 刻 · 背包 {int(obs[i]['meat'])} 块肉"))
        if i in swings or i in picks[:1]:
            action = '挥击前' if i in swings else '首次锁定'
            cards.append(card(frames[i],f'{actions[i][0]} 刻 · {action}',actions[i][3]))
    return row, ''.join(cards)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows, groups = zip(*(read_game(s) for s in SEEDS))
    counts = dict(games=len(rows), successes=sum(r['success'] for r in rows),
                  full=sum(r['score']==100 for r in rows), mean=mean(r['score'] for r in rows))
    print(counts)
    html = ['''<!doctype html><html lang="zh"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>路线四 · 狩猎</title>
    <style>body{max-width:1080px;margin:32px auto;padding:0 16px;font:16px/1.65 system-ui;
    background:#f4f6f4;color:#162d24}table{width:100%;white-space:nowrap;border-collapse:collapse}
    th,td{text-align:right;padding:8px;border-bottom:1px solid #d5e1dd}section{overflow:auto}
    a{color:#006447;font-weight:600}article{display:grid;gap:12px;grid-template-columns:repeat(auto-fill,minmax(222px,1fr))}
    figure{margin:0;background:white}figure div{position:relative}img{width:100%;display:block}
    figcaption{padding:7px}span{box-sizing:border-box;position:absolute;border:2px solid #ffda35}</style>
    <h1>路线四 · 狩猎实测</h1>''',
    f"""<p>达标 {counts['successes']}/{len(rows)}，满分 {counts['full']}/{len(rows)}，
    平均 {counts['mean']:g} 分。点击地图编号打开完整回放。</p>""",
    '''<p>每局独立开局，限时 6,000 刻。这四张开发图上轮都完成过木制工具。
    肉入包才计分。获得第一块肉 50 分，第三块再得 25 分，有肉且局末生命值至少 14 再得 25 分。
    <a href="episodes.csv">下载逐局数据</a></p><section><table><thead><tr><th>地图</th><th>分数</th>
    <th>持剑时刻</th><th>首次锁定</th><th>挥击次数</th><th>首块肉时刻</th>
    <th>肉总数</th><th>生命值</th><th>结束时刻</th></tr></thead><tbody>''']
    for r in rows:
        print({k:v for k,v in r.items() if k!='sha256'})
        html.append(f'<tr><td><a href="{r["replay"]}">{r["seed"]} ↗</a></td>')
        for k in ('score','sword','first_target','attacks','meat1','meat','life','ticks'):
            html.append(f'<td>{r[k] if r[k] is not None else "—"}</td>')
        html.append('</tr>')
    html.append('''</tbody></table></section><h2>检查目标和拾取</h2>
    <p>黄框是当时选中的目标，数字是检测置信度。锁定可能误报，挥击也可能落空。
    拾取帧单独显示背包的肉数量。</p>''')
    for r, group in zip(rows, groups):
        html.append(f'<h3>地图 {r["seed"]}</h3><article>{group or "未锁定目标"}</article>')
    if (DATA/'p0/control_hunt_guard/hunt_8205.json').exists():
        guard, group = read_game(8205, 'control_hunt_guard')
        print('guard', {k:v for k,v in guard.items() if k!='sha256'})
        html.append(f'''<h2>另测 · 误击狼群后的改动</h2>
        <p><a href="{guard["replay"]}">8205 复测回放 ↗</a>　得分 {guard["score"]}，
        挥击 {guard["attacks"]} 次，拿到 {guard["meat"]} 块肉，局末生命值 {guard["life"]:g}。
        毛色规则过滤了 {guard["rejected"]} 个候选框，可能包含同一只动物的多次检测。
        本图用于调试，复测单列，不替换原成绩。</p><article>{group or "未锁定目标"}</article>''')
        (OUT/'guard.json').write_text(json.dumps(guard,indent=2))
    html.append('</html>')
    (OUT/'index.html').write_text(''.join(html),encoding='utf-8')
    (OUT/'summary.json').write_text(json.dumps(counts,indent=2))
    with (OUT/'episodes.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
