"""Summarize all paired development prefixes. No extrapolation to full days."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.safety_audit import OUT
from mc_rl.bank_memory import same_approach

SEEDS = range(193701,193705)


def row_for(version, seed):
    folder = OUT/version
    tag = f'prefix_{seed}'
    row = json.loads((folder/(tag+'.json')).read_text())
    seq = json.loads((folder/(tag+'.states')).read_text())
    assert row['prefix_only'] and row['seed']==seed and row['model']==version
    assert len(seq)==row['decisions'] and seq[-1]['ticks']==row['survival_steps']
    assert row['limit']==3600
    assert row['died'] or row['survival_steps']>=3600 or all(
        s['stage']=='inside' for s in seq[-20:])
    for path, expected in row['files'].items():
        source=ROOT/path
        if path=='scripts/safety_trial.py' and expected=='786d93c3c59f492969d7018d2e1c3f8eed32914ae62ab04337d9ae2089b954cb':
            # The main trial preceded the addition of the independent memory variant.
            source=OUT/'safety_trial_original.py'
        assert hashlib.sha256(source.read_bytes()).hexdigest()==expected, path
    with np.load(folder/'replays'/(tag+'.npz')) as z:
        replay=json.loads(str(z['meta']))
        assert replay['episode']==row
        times={t['ticks'] for t in replay['trace']}
    hunt=[s for s in seq if s['stage']=='hunt']
    checks=[i for i,s in enumerate(seq) if s['phase']=='bank' or s['hazard']]
    for i in checks:
        assert (seq[i-1]['ticks'] if i else 0) in times
    # Reject -> steer back -> reject. Includes vetoes from both controllers.
    ids={i for i in checks if seq[i]['stage']=='hunt'}
    approaches=[seq[i-1] for i in sorted(ids) if i>0]
    repeated=sum(any(same_approach(p,s) for p in approaches[:i])
                 for i,s in enumerate(approaches))
    loops=sum(i+2 in ids and seq[i+1]['phase']=='steer'
              and abs((seq[i+1]['yaw']-seq[i-1]['yaw']+180)%360-180)<3
              for i in ids if i>0)
    result=dict(seed=seed,version=version,spawn=','.join(map(str,row['start'])),
                ticks=row['survival_steps'],death=row['died'],
                min_hp=min(s['life'] for s in seq),min_air=min(s['air'] for s in seq),
                sword_pick=any(s['wooden_pickaxe'] and s['wooden_sword'] for s in seq),
                hunt_steps=len(hunt),track_steps=sum(s['target'] is not None for s in hunt),
                attacks=sum(s['macro']=='attack' for s in hunt),
                meat=int(row['collected'].get('meat',0)),
                reversals=loops,repeated=repeated,checks=len(ids),
                wet_sites=sum(s['hazard']=='wet_site' for s in seq),
                lava=sum(s['hazard']=='lava' for s in seq),
                ledge=sum(s['hazard']=='ledge' for s in seq),
                shelter=row['milestones'].get('shelter',''),
                stop=next((s['risk'] or s['phase'] for s in seq if s['retired']),''),
                replay=f'{version}/replays/{tag}.html')
    assert (OUT/result['replay']).is_file()
    return result


def report():
    rows=[row_for(v,seed) for seed in SEEDS for v in ('guard','safety')]
    with (OUT/'paired.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    extra=OUT/'memory/prefix_193701.json'
    if extra.exists():
        followup=row_for('memory',193701)
        (OUT/'followup.json').write_text(json.dumps(followup,indent=2))
    html = """<!doctype html><html lang="zh"><meta charset="utf-8"><title>避险与狩猎前段对照</title>
<style>body{font:16px system-ui;background:#f4f6f1;color:#213731;margin:5vw}table{border-collapse:collapse;background:white}
td,th{padding:12px;border-bottom:1px solid #cedbd4;text-align:right}th{background:#163e36;color:white}
tr:nth-child(even){background:#e1f0e8}a{color:#12584c}p{max-width:78ch;line-height:1.7}</style>
<h1>避险与狩猎 · 四图对照</h1>
<p>开发实机，512 × 512，动作重复 8。到 3,600 刻、连续进入庇护状态 20 次决策或环境结束即停止。单局页沿用课程全天模板，其中“未成功”不能当成死亡或全天失败。点击版本看回放。</p>
<table><tr><th>地图</th><th>版本</th><th>结束刻</th><th>最低生命</th><th>剑镐</th><th>狩猎决策</th>
<th>反向循环</th><th>重复方向</th><th>攻击</th><th>获肉</th><th>首次庇护刻</th></tr>"""
    for r in rows:
        print(r)
        html += f"""<tr><td>{r['seed']}</td><td><a href="{r['replay']}">{r['version']}</a></td>
<td>{r['ticks']}</td><td>{r['min_hp']}</td><td>{'有' if r['sword_pick'] else '无'}</td>
<td>{r['hunt_steps']}</td><td>{r['reversals']}</td><td>{r['repeated']}</td><td>{r['attacks']}</td><td>{r['meat']}</td>
<td>{r['shelter'] or '—'}</td></tr>"""
    html += """</table><p>反向循环指避险转向后又被探索逻辑转回原朝向，接着再次避险。
同图出生点可能不同。短窗口内尚未封顶的局不能直接判为庇护失败。</p>
<a href="paired.csv">逐局结果</a> · <a href="historical.csv">历史问题复核</a></html>"""
    if extra.exists():
        html=html.replace('</html>', f'''<h2>单独补测</h2>
<p><a href="{followup['replay']}">193701 方向记忆版</a> 的狩猎决策有 {followup['hunt_steps']} 次，
重复方向 {followup['repeated']} 次，获肉 {followup['meat']} 块。补测不替换主试验。</p></html>''')
    html=html.replace('同图出生点可能不同','重复方向统计过去 160 刻在附近 1.5 格内，再次朝向相差不到 20° 的方向触发避险。同图出生点可能不同')
    (OUT/'index.html').write_text(html)


if __name__=='__main__':
    report()
