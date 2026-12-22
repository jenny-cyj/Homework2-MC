"""Audit the frozen Route 4 development set. Use --review for partial diagnostics."""
import argparse
import csv
from collections import Counter
from hashlib import sha256
from html import escape
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc_rl.tasks import DEATH_CAUSE_TEXT, get_task
from mc_rl.wood_runs import DATA, checksum
from scripts.day_study import audit, GUARD
from survive_day.constants import DAY_COMPLETION_STEPS, EVAL_SEEDS
from survive_day.scoring import completed_day

OUT = DATA / 'p0/day_generalization'
RUN = DATA / 'p0' / GUARD
SEEDS = tuple(range(193501, 193513))
RISK = {'dark_descent':'暗处下行', 'damage':'近期受伤', 'bank':'水面或断坡',
        'meat':'已有足量肉', 'time':'时间到', 'low':'低血量或饥饿', None:'—'}


def stop_reason(states, risk):
    # From recorded decision boundaries, not inferred world geometry.
    if risk:
        return risk
    for prev, cur in zip(states, states[1:]):
        if cur['stage'] != 'site':
            continue
        if prev['phase'] == 'bank':
            return 'bank'
        if prev['ticks'] >= 8000:
            return 'time'
        if min(prev['life'],prev['food']) <= 10:
            return 'low'
        if prev['meat'] >= 2:
            return 'meat'
        break
    return None


def check_plan():
    plan = json.loads((OUT/'plan.json').read_text())
    assert tuple(plan['seeds']) == SEEDS and not set(SEEDS).intersection(EVAL_SEEDS)
    assert (plan['task'], plan['version'], plan['resolution'], plan['repeat']) == (
        'survive_day', GUARD, 512, 8)
    assert plan['sha256'] == checksum(GUARD)
    for file, expected in plan['files'].items():
        assert sha256((ROOT/file).read_bytes()).hexdigest() == expected, file


def first_gain(states, item, needed=1):
    total = 0
    for before, after in zip(states, states[1:]):
        total += max(0, after[item] - before[item])
        if total >= needed:
            return int(after['ticks'])
    return None


def details(seed, model=GUARD):
    run = DATA / "p0" / model
    tag = f'survive_day_{seed}'
    game = json.loads((run/f'{tag}.json').read_text())
    states = json.loads((run/f'{tag}.states').read_text())
    row, trace, frames = audit('survive_day', seed, model)
    start = states[0]
    assert game['start'] == [start[k] for k in ('x','y','z')]
    assert game['died'] == (states[-1]['alive'] < .5)
    distances = [math.hypot(s['x']-start['x'], s['z']-start['z']) for s in states]
    assert math.isclose(game['max_dist'], max(distances))
    placed = sum(s['macro']=='place_table' and s['crafting_table'] < p['crafting_table']
                 for p,s in zip(states,states[1:]))
    assert placed == game['events'].get('table_placed',0)
    food_window = any(s['meat'] >= 1 and s['food'] < 20 for s in states[:-1])
    ms = game['milestones']
    assert first_gain(states,'log') == ms.get('log1')
    assert first_gain(states,'crafting_table') == ms.get('table')
    row.update(completed=completed_day(dict(game,alive=not game['died'])),
               died=game['died'], spawn_x=start['x'], spawn_y=start['y'], spawn_z=start['z'],
               max_distance=round(max(distances),2),
               dist32_tick=next((int(s['ticks']) for s,d in zip(states,distances) if d>=32),None),
               log1_tick=ms.get('log1'), log3_tick=first_gain(states,'log',3),
               table_tick=ms.get('table'), table_placed=placed>0,
               wielded=any(s['hand']=='wooden_sword' for s in states),
               tools=bool(row['wooden_sword'] and row['wooden_pickaxe']),
               meat_tick=first_gain(states,'meat'), food_window=food_window,
               meal_attempts=game['macro_hist'].get('eat',0),
               timely_seal='shelter' in ms, fed='fed' in ms,
               stop_reason=game.get('stop_reason',stop_reason(states,row['risk'])),
               dig_attempts=game['macro_hist'].get('dig_down',0),
               seal_attempts=game['macro_hist'].get('seal_above',0),
               min_air=min(s['air'] for s in states), min_food=min(s['food'] for s in states),
               decisions=game['decisions'], seconds=game['seconds'])
    for key, tick in [('t6000',6000), ('t12000',12000), ('t18000',18000), ('t24000',DAY_COMPLETION_STEPS)]:
        reached = next((int(s['ticks']) for s in states if s['ticks']>=tick and s['alive']),None)
        assert ms.get(key) == reached, (seed,key,reached,ms.get(key))
    assert row['fed'] == (not row['died'] and row['food'] >= 10 and 't12000' in ms)
    assert row['completed'] == (row['ticks'] >= DAY_COMPLETION_STEPS and not row['died'])
    return row, trace, frames


def metrics(rows):
    return dict(games=len(rows), completed=sum(r['completed'] for r in rows),
                median_ticks=median(r['ticks'] for r in rows),
                mean_score=mean(r['score'] for r in rows),
                perfect=sum(r['score']==100 for r in rows),
                stop_reasons=dict(Counter(r['stop_reason'] or 'unknown' for r in rows)),
                deaths=dict(Counter(r['cause'] for r in rows if r['died'])),
                skills={k:sum(bool(r[k]) for r in rows) for k in (
                    'dist32_tick','log1_tick','log3_tick','table_tick','table_placed',
                    'wooden_sword','wooden_pickaxe','tools','wielded','attacks','meat',
                    'food_window','meals','timely_seal','inside_end','fed','risk')},
                early_wood=sum(bool(r['log3_tick'] and r['log3_tick']<=get_task('wood').horizon)
                               for r in rows))


def review_sheet(seed, trace, frames):
    """Show representative actual RGB observations for manual terrain review."""
    from PIL import Image, ImageDraw
    before = next((i for i,f in enumerate(trace) if f['macro']=='dig_down'),len(trace))
    ids = [round(j*(before-1)/7) for j in range(8)]
    sheet = Image.new('RGB', (4*204,2*226),'white')
    pen = ImageDraw.Draw(sheet)
    for j,i in enumerate(ids):
        x, y = j%4*204, j//4*226
        sheet.paste(Image.fromarray(frames[i]).resize((204,204)),(x,y))
        pen.text((x+3,y+205), f"{seed}  {int(trace[i]['ticks'])}  {trace[i]['macro']}",fill='black')
    sheet.save(OUT/f'{seed}.jpg',quality=90)


def page(rows, stats):
    skills=stats['skills']
    total=len(rows)
    cards = [('活过一天', f"{stats['completed']} / {total}"),
             ('存活中位数', f"{stats['median_ticks']:,} 刻"),
             ('里程碑均分', f"{stats['mean_score']:.2f}"),
             ('满分', f"{stats['perfect']} / {total}")]
    summary=''.join(f'<div>{label}<strong>{v}</strong></div>' for label,v in cards)
    progress = ''.join(f'<div>{label}<b>{skills[k]} / {total}</b><progress max="{total}" value="{skills[k]}"></progress></div>'
                       for k,label in [('dist32_tick','距出生点 32 格'),('log3_tick','采到 3 根原木'),
                         ('table_placed','放下工作台'),('tools','做齐剑和镐'),('meat','获得肉'),
                         ('meals','成功进食'),('timely_seal','按时封顶'),('inside_end','结束仍在坑内')])
    body = []
    for r in rows:
        seed = r['seed']
        status = '完赛' if r['completed'] else DEATH_CAUSE_TEXT.get(r['cause'],'提前结束')
        style = 'ok' if r['completed'] else 'fail'
        link=f'../{GUARD}/replays/survive_day_{seed}.html'
        table = '已放置' if r['table_placed'] else '只合成' if r['crafting_table'] else '—'
        tools = '剑、镐' if r['tools'] else '剑' if r['wooden_sword'] else '镐' if r['wooden_pickaxe'] else '—'
        body.append(f"""<tr class="{style}" data-score="{r['score']}">
        <td><a href="{link}">{seed} ↗</a></td><td><a href="{seed}.jpg">{escape(r['terrain'])}</a></td>
        <td>{status}</td><td>{r['ticks']:,}</td><td>{r['score']:g}</td><td>{r['log']}</td><td>{table}</td>
        <td>{tools}</td><td>{r['meat']} / {r['meals']}</td><td>{RISK[r['stop_reason']]}</td>
        <td>{r['seal'] or '—'}</td><td>{r['life']:g} / {r['food']:g}</td></tr>""")
    return f"""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>路线四 · 新地图全天测试</title>
<style>
body{{background:#f3f5ef;color:#193e37;margin:3vh auto;padding:0 3vw;max-width:1390px;font:15px/1.65 system-ui,sans-serif}}
h1{{margin-bottom:0;font-size:clamp(24px,4vw,34px)}}h2{{font-size:19px;margin:0 0 10px}}
section{{background:white;padding:18px;margin:16px auto;border-radius:16px;overflow:auto}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(156px,1fr));gap:14px}}
strong{{display:block;font-size:24px}}progress{{display:block;width:100%;accent-color:#11765d}}
b{{float:right}}th,td{{padding:9px 8px;white-space:nowrap;border-bottom:1px solid #e3e8e5}}
th,p{{color:#57706a}}table{{border-collapse:collapse;width:100%;text-align:left;font-variant-numeric:tabular-nums}}
a{{color:#0b6958}}.fail{{background:#fff0e3;color:#893c0b}}select{{font:inherit;margin-left:10px}}
</style><body><h1>路线四 · 12 张新地图的全天测试</h1>
<p>开发版 control_day_guard　·　512 × 512 标准画面　·　动作重复 8　·　每图一次　·　<a href="episodes.csv">逐局 CSV</a>　<a href="plan.md">原始计划</a></p>
<section class="grid">{summary}</section>
<section><h2>各项行为出现的局数</h2><div class="grid">{progress}</div>
<p>按整局统计。{stats['early_wood']} 局在 2,400 刻内采到 3 根木头。有肉且饥饿值低于 20 的局数为 {skills['food_window']}。满饥饿时会保留食物。</p></section>
<section><h2>逐局记录<select aria-label="筛选局次" id="filter"><option value="all">全部</option><option value="fail">未完赛</option><option value="loss">有失分</option><option value="ok">已完赛</option></select></h2>
<p>点地图编号播放回放，点地形查看出生和途中画面。封顶列为游戏刻数。收手原因根据选址前的动作与状态判断，水面或断坡指画面触发的避让信号。</p>
<table><thead><tr><th>地图</th><th>可见地形</th><th>结果</th><th>存活</th><th>得分</th><th>木头</th><th>工作台</th><th>工具</th><th>肉 / 吃</th><th>收手原因</th><th>封顶</th><th>生命 / 饥饿</th></tr></thead>
<tbody>{''.join(body)}</tbody></table></section>
<p>完赛须在结束时存活且达到 {DAY_COMPLETION_STEPS:,} 刻。得分来自全天任务里程碑。地形依据回放人工标注，死因由框架推断。这批开发图与正式十种子分开统计。</p>
<script>document.getElementById('filter').onchange=function(){{
for(const row of document.querySelectorAll('tbody tr')) row.hidden=this.value==='loss'?Number(row.dataset.score)===100:this.value!=='all'&&!row.classList.contains(this.value);
}}</script></body></html>"""


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', action='store_true',help='Audit available games and prepare terrain sheets only')
    args=parser.parse_args()
    check_plan()
    terrain=OUT/'terrain.json'
    names=json.loads(terrain.read_text()) if terrain.exists() else {}
    rows=[]
    for seed in SEEDS:
        if args.review and not (RUN/f'survive_day_{seed}.json').exists():
            continue
        r,trace,frames=details(seed)
        review_sheet(seed,trace,frames)
        del frames
        r['terrain']=names.get(str(seed),'未标注')
        rows.append(r)
        print(seed, r['ticks'], r['score'], r['log'], r['meat'], r['seal'],r['cause'],r['risk'])
    if args.review:
        return
    assert set(names)==set(map(str,SEEDS))
    stats=metrics(rows)
    print(stats)
    with (OUT/'episodes.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (OUT/'summary.json').write_text(json.dumps(stats,indent=2))
    (OUT/'index.tmp').write_text(page(rows,stats))
    (OUT/'index.tmp').replace(OUT/'index.html')


if __name__=='__main__':
    main()
