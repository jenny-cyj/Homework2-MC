"""Paired route-four terrain and hunting rule trials. Keep old and new maps separate."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean, median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mc_rl.wood_runs import DATA, checksum
from scripts.day_generalization import details, GUARD

OUT = DATA/'p0/terrain_study'
ALT = 'control_day_terrain'
GRACE = 'control_day_grace'
DRY = 'control_day_dry'
VERSIONS = {GUARD:'原版', ALT:'新版', GRACE:'采木延时', DRY:'离岸版'}
REASONS = {'bank':'避让', 'damage':'受伤', 'dark_descent':'暗处', 'time':'时间到',
           'low':'低血量', 'emergency':'紧急', 'meat':'肉已足够', None:'—'}


def read_game(seed, model, group):
    run = DATA/'p0'/model
    tag = f'survive_day_{seed}'
    game = json.loads((run/f'{tag}.json').read_text())
    states = json.loads((run/f'{tag}.states').read_text())
    r,_,frames = details(seed,model)
    del frames
    phase = Counter(s['phase'] for s in states)
    assert r['model'] == model and r['seed']==seed
    if model != GUARD:
        assert game['risk_reason']==r['risk']
    r.update(group=group,wood_limit=game.get('wood_limit',4000),edge_checks=game.get('edge_checks',0), bypass=phase['bypass'], inland=phase['inland'],
             rescues=game.get('rescues',0), clear_leaves=phase['clear_leaves'],
             shelter_depth=round(r['depth'],2), relocations=phase['relocate'])
    return r


def summary(rows):
    return dict(n=len(rows), completed=sum(r['completed'] for r in rows),
                median_ticks=median(r['ticks'] for r in rows), mean_score=mean(r['score'] for r in rows),
                **{k:sum(bool(r[k]) for r in rows) for k in
                   ('log3_tick','tools','attacks','meat','meals','timely_seal','inside_end','died')})


def section(title, rows):
    lines = []
    for r in rows:
        name=r['model']
        seed=r['seed']
        seal=r['seal'] if r['timely_seal'] else '—'
        result='完赛' if r['completed'] else '死亡' if r['died'] else '提前结束'
        lines.append(f"""<tr class="{name}"><td><a href="../{name}/replays/survive_day_{seed}.html">{seed} {VERSIONS[name]} ↗</a></td>
        <td>{result}</td><td>{r['ticks']:,}</td><td>{r['score']:g}</td><td>{r['log']}</td><td>{'齐全' if r['tools'] else '未齐'}</td>
        <td>{r['attacks']} / {r['meat']}</td><td>{REASONS[r['stop_reason']]}</td><td>{r['relocations']}</td><td>{seal}</td></tr>""")
    return f"""<section><h2>{title}</h2><table><thead><tr><th>回放</th><th>结果</th><th>存活刻数</th><th>分数</th><th>原木</th>
    <th>剑和镐</th><th>攻击 / 获肉</th><th>收手原因</th><th>换位</th><th>按时封顶</th></tr></thead><tbody>{''.join(lines)}</tbody></table></section>"""


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--partial',action='store_true')
    partial=parser.parse_args().partial
    plan=json.loads((OUT/'plan.json').read_text())
    assert not set(plan['new']).intersection(plan['regression'])
    for v in (GUARD,ALT):
        assert checksum(v)==plan['checksums'][v]
    rows, summaries, sections = [],{}, []
    for group,title in [('regression','回归图 · 三张旧失分图和一张成功图'),('new','新图 · 两版各跑一次')]:
        group_rows=[]
        for seed in plan[group]:
            for version in (GUARD,ALT):
                if partial and not (DATA/f'p0/{version}/survive_day_{seed}.json').exists():
                    continue
                r=read_game(seed,version,group)
                print(seed, VERSIONS[version], *(r[k] for k in
                      ['ticks','score','log','meat','stop_reason','seal','bypass','relocations','rescues','clear_leaves']))
                group_rows.append(r)
        if not partial:
            summaries[group]={v:summary([r for r in group_rows if r['model']==v]) for v in (GUARD,ALT)}
            sections.append(section(title,group_rows))
        rows.extend(group_rows)
    extra=[]
    for version,seed in [(GRACE,193602),(DRY,193603),(DRY,193604)]:
        if partial and not (DATA/f'p0/{version}/survive_day_{seed}.json').exists():
            continue
        r=read_game(seed,version,'followup')
        extra.append(r)
        print(seed,VERSIONS[version],r['ticks'],r['score'],r['wood_limit'],r['edge_checks'],r['meat'],r['seal'])
    if partial:
        return
    sections.append(section('补充试验 · 单独列出，不替换上面任何结果',extra))
    rows.extend(extra)
    with (OUT/'episodes.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(summaries)
    (OUT/'summary.json').write_text(json.dumps(summaries, indent=2))
    (OUT/'index.html').write_text("""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>路线四 · 地形与狩猎规则对照</title>
<style>body{max-width:1140px;margin:4vh auto;padding:0 3vw;font:16px/1.65 system-ui,sans-serif;background:#f4f5ee;color:#173f36}
section{border-radius:16px;padding:18px;background:white;overflow:auto;margin:20px 0}h2{margin:0 0 16px;font-size:20px}
table{border-collapse:collapse;width:100%;text-align:left;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{padding:10px 8px}.control_day_terrain{background:#e5f4eb;border-bottom:2px solid white}a{color:#07664c}
p,th{color:#415e57}</style><body><h1>路线四 · 地形与狩猎规则对照</h1>
<p>绿色行是新版。点击编号回放。两版视觉权重相同，使用 512 × 512 标准画面，动作重复 8。
回归图沿用历史原版成绩，新图同时测试两版。相同种子的出生点和动物位置可能不同。<a href="episodes.csv">逐局 CSV</a></p>
""" + ''.join(sections) + """<p>存活至少 23,800 刻且结束时仍存活算完赛。按时封顶列显示第一次获得庇护分的时刻。
换位统计选址时执行重新定位动作的次数，两版的动作时长不同。补充版的采木时限和岸边检查触发次数见 CSV。获肉为背包累计增加的肉块数。</p></body></html>""")


if __name__=='__main__':
    main()
