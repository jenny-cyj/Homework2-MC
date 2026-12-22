"""Audit short MineRL runs and build the local replay index."""
import csv
from hashlib import sha256
import html
import json

import numpy as np
from PIL import Image
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]/'runs/route4/chase_v2'
SEEDS = (193702,193703)
VERSIONS = ('rule','mlp','gru')


def summarize(version, seed, fit):
    folder = OUT/version
    base = folder/f'prefix_{seed}'
    meta = json.loads(base.with_suffix('.json').read_text())
    states = json.loads(base.with_suffix('.states').read_text())
    assert meta['model']==version and meta['seed']==seed and meta['prefix_only']
    assert len(states)==meta['decisions'] and states[-1]['ticks']==meta['survival_steps']
    assert sum(s['phase']=='bc_track' for s in states)==meta['changed']
    if version!='rule':
        name = version+'.pt'
        assert meta['files']['runs/route4/chase_v2/'+name]==fit[version]['sha256']
        assert sha256((OUT/name).read_bytes()).hexdigest()==fit[version]['sha256']
    replay = f'{version}/replays/{base.name}.html'
    assert (OUT/replay).is_file()
    hunts = [s for s in states if s['stage']=='hunt']
    meat = int(meta['collected'].get('meat',0))
    stop = ('拿到肉' if meat else '死亡' if meta['died'] else
            states[-1]['risk'] or ('退出狩猎' if states[-1]['retired'] else '时间到'))
    return dict(seed=seed,version=version,spawn=','.join(map(str,meta['start'])),
                ticks=meta['survival_steps'],hunt=len(hunts),
                targets=sum(s['target'] is not None for s in hunts),
                proposals=meta['proposals'],changed=meta['changed'],strikes=meta['strikes'],
                pickup=sum(s['phase']=='collect' for s in hunts),meat=meat,
                hp=meta['min_life'],hunt_hp=min((s['life'] for s in hunts),default=None),
                air=min(s['air'] for s in states),
                veto=sum(bool(s['hazard']) for s in hunts),stop=stop,replay=replay)


def strike_gallery(row):
    if not row['strikes']:
        return ''
    archive = (OUT/row['replay']).with_suffix('.npz')
    states = json.loads((archive.parents[1]/(archive.stem+'.states')).read_text())
    strikes = [int(states[i-1]['ticks']) for i,s in enumerate(states) if i and s['phase']=='strike']
    with np.load(archive,allow_pickle=False) as saved:
        trace = json.loads(str(saved['meta']))['trace']
        frames = saved['frames']
    indices = {int(s['ticks']):i for i,s in enumerate(trace)}
    pieces = [f'<details><summary>{row["seed"]} · {row["version"].upper()} · {len(strikes)} 次挥击</summary>']
    for t in strikes:
        if t not in indices:
            continue
        i = indices[t]
        pieces.append('<div style="display:flex;flex-wrap:wrap">')
        for j in range(i,min(i+2,len(trace))):
            tick = int(trace[j]['ticks'])
            path = archive.with_name(f'{archive.stem}_{tick}.png')
            Image.fromarray(frames[j]).save(path)
            label = '出手前' if i==j else '下一张记录'
            pieces.append(f'<figure style="margin:8px"><img loading="lazy" width="320" '
                          f'src="{path.relative_to(OUT)}"><figcaption>{label} · {tick} 刻</figcaption></figure>')
        if i+1 == len(trace):
            final = states[-1]
            pieces.append(f'<p>最后一张画面之后，游戏记录到第 {int(final["ticks"])} 刻。'
                          f'最终背包里有 {int(final["meat"])} 块肉。'
                          f'<a href="{row["version"]}/{archive.stem}.json">查看结算记录</a></p>')
        pieces.append('</div>')
    return ''.join(pieces)+'</details>'


def main():
    fit = json.loads((OUT/'fit.json').read_text())
    rows = [summarize(v,s,fit) for s in SEEDS for v in VERSIONS]
    with (OUT/'paired.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    page = ["""<!doctype html><html lang="zh"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>狩猎对照回放</title><style>
    body{font:16px/1.6 system-ui;color:#183534;background:#f5f7f4;margin:5vw}
    table{border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}
    td,th{white-space:nowrap;padding:10px;border-bottom:1px solid #ddd}
    th{background:#204b45;color:white}a{color:#065c92}h1{font-size:26px}
    </style><h1>狩猎对照回放</h1>
    <p>点击版本播放。每局最多观察 3600 刻，拿到肉、死亡或退出狩猎就停止。
    回放页沿用全天任务模板，页面上的全天成功标记不适用于本次短测。
    画面按间隔保存，最后一张画面可能早于结算。表中肉量以游戏结算记录为准。</p>
    <div style="overflow:auto"><table><tr>"""]
    cols = dict(seed='地图',version='版本',ticks='刻数',hunt='狩猎步数',targets='有目标',
                changed='模型改动',strikes='挥剑',pickup='拾取尝试',meat='肉',
                hp='全程最低血量',hunt_hp='狩猎最低血量',air='最低氧气',veto='避险',stop='结束原因')
    page.extend(f'<th>{h}</th>' for h in cols.values())
    page.append('</tr>')
    for row in rows:
        print(row)
        page.append('<tr>')
        for k in cols:
            value = html.escape(str(row[k]))
            if k=='version':
                value = f'<a href="{row["replay"]}">{value.upper()}</a>'
            page.append(f'<td>{value}</td>')
        page.append('</tr>')
    page.append('</table></div><p>RULE 为规则版。MLP 使用当前帧，GRU 最多看 6 次连续决策。'
                '模型改动只计实际执行的不同动作。挥剑和拾取尝试均不代表成功。</p>'
                '<a href="paired.csv">下载含出生点的明细</a><h2>挥击前后</h2>'
                '<p>每组从出手前开始，若有下一张记录则并排显示。记录间隔可能不同。画面中心为准星位置。</p>')
    page.extend(strike_gallery(row) for row in rows)
    page.append('</html>')
    (OUT/'index.html').write_text(''.join(page),encoding='utf-8')


if __name__ == '__main__':
    main()
