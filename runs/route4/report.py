"""Build the side-by-side results from completed episodes only."""
from pathlib import Path
import json,hashlib,statistics,os
from collections import Counter
D=Path(__file__).resolve().parent
root=D.parents[1]
B=D.parent/'bc_512/teacher_v2_trial'
def read(p):
    return json.loads(p.read_text())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
expected={'bc':sha(B/'bc.pt'),'prototype':sha(D/'trunk.pt')+':'+sha(root/'mc_rl/woodland.py')}
assert sha(D/'initial.pt')==sha(D/'trunk.pt')
assert expected['bc']==read(B/'verified.json')['model_sha256']
site=D/'replays'
site.mkdir(exist_ok=True)
tasks={'wood':'采木','craft':'制作','tools':'工具','shelter':'庇护','survive_day':'生存一天'}
rows=[]
detail=[]
html=[]
for task,title in tasks.items():
    for seed in [7402,7403]:
        tag=f'{task}_{seed}'
        links=[]
        for name in ('bc','prototype'):
            folder=B/'games/trained' if name=='bc' and task in ('wood','craft') else D/name
            r=read(folder/(tag+'.json'))
            assert r['task']==task and r['seed']==seed and r['sha256']==expected[name]
            if task=='survive_day':
                assert r['success']==(not r['died'] and r['survival_steps']>=23800)
            src=folder/'replays'/(tag+'.html')
            dest=site/(name+'_'+src.name)
            assert src.stat().st_size>10000
            if not dest.exists(): os.link(src,dest)
            assert os.path.samefile(src,dest)
            label='BC' if name=='bc' else '路线四'
            score='成功' if r['success'] else '未达标'
            log=round(r['collected'].get('log',0))
            link=f'<a href="{dest.name}">{score} · {r["score"]:g} 分</a>'
            links.append(f'<td>{link}<br><small>{r["survival_steps"]:,} 刻 · {log} 根原木</small></td>')
            detail.append(f"| {title} | {seed} | {label} | [{score}](replays/{dest.name}) | {r['score']:g} | {log} | {r['survival_steps']} | {r['milestones'].get('shelter','—')} | {r['life']:g} | {r['start']} |")
            rows.append(r)
        html.append(f'<tr><td>{title}<br><small>{seed}</small></td>'+''.join(links)+'</tr>')
summary=[]
for task,title in tasks.items():
    results=[]
    for key in ['trained','prototype']:
        sub=[r for r in rows if r['task']==task and (r['model']=='prototype')==(key=='prototype')]
        assert len(sub)==2
        results.append(f"{sum(r['success'] for r in sub)}/2")
        if task=='wood': results.append(str(statistics.mean(round(r['collected'].get('log',0))for r in sub)))
        elif task=='survive_day': results.append(str(statistics.median(r['survival_steps'] for r in sub)))
        else: results.append('—')
    summary.append('| '+title+' | '+' | '.join(results)+' |')
assert len(rows)==20
(D/'results.json').write_text(json.dumps(rows,indent=2))
report="""# 路线四原型和 512 BC 的开发地图实验

[打开全部回放](replays/index.html) · [逐局数据](results.json) · [路线四控制器](../../mc_rl/woodland.py) · [树干网络](../../mc_rl/trunk.py)

在 7402 和 7403 上各跑一次。统计列在采木行表示每局平均获得原木数，在生存一天行表示中位存活刻数。每项样本只有两局，不能推断总体成功率。

| 任务 | BC 达标 | BC 统计 | 路线四达标 | 路线四统计 |
|---|---:|---:|---:|---:|
"""+'\n'.join(summary)+"""

## 怎么比较

- 对照为 512 BC 第四轮，未经过 DAPG。复用同一个权重在这两张地图已有的四局采木、制作数据，其余重新运行。游戏中按分布采样。原型用树干检测和规则控制，没有调用 BC 或老师。
- MineRL 原生 512 画面，重复 8 刻，标准观测，不用特权传感器。测试时指定技能任务，生存局从头到尾由策略自行安排。每种子出生点可能不同，地图已用于开发。这里用 TaskEnv 做诊断，未跑正式 10 种子 evaluate。生存一天须至少 23,800 刻并且仍存活。
- 采木需获得 3 根原木，制作需放下工作台，工具以木镐里程碑为准，庇护以封顶为准。任务显示分数与最终作业评分不同。生存任务的封顶刻数只统计日落前成功的情况。
- 路线四在拿到三根原木后按配方顺序制作木板、木棍、工作台、木剑、木镐，再尝试下挖封顶。封好后以蹲守为主。尚无狩猎、进食、火把控制逻辑。实战未单独关闭检测器，不能将两种方案的差异全部归因于视觉模块。

## 树干识别

从示范训练地图抽取 240 张早期画面，人工框选明显的树干与原木切面，训练小型全卷积网络 900 个批次。网络输入由 512 缩小至 256，只看 RGB。根据热力图连通区域的位置、大小和置信度选择目标。另一版增加了泥土负样本，开发验证定位命中数下降，未用于实战。

验证的 60 张画面用于比较检测器，来自单独的示范验证地图。有标注的 37 张中，29 张定位落在标注框或其外扩 4 个标注像素内，1 张选错，7 张漏检。23 张无标注画面中，9 张输出了目标。标注是近似框，可能漏标远处小树。[检测明细](initial_check.json)

## 逐局回放

| 任务 | 地图 | 方案 | 结果 | 任务分 | 原木 | 游戏刻 | 日落前封顶刻 | 末尾生命 | 出生点 |
|---|---|---|---|---:|---:|---:|---:|---:|---|
"""+'\n'.join(detail)+"""

## 复核

在项目根目录运行 `python runs/route4/check.py` 复核视觉结果，运行 `python runs/route4/report.py` 复核权重、局数、回放及汇总。`bash runs/route4/compare.sh` 只补未完成的任务。中断时没有完整记录的局次未计入。重新训练视觉模型可运行 `python runs/route4/train.py`，输出独立文件，不覆盖已测试权重。
"""
(D/'README.md').write_text(report)
(site/'index.html').write_text("""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>路线四实战对照</title>
<style>body{font:16px/1.6 system-ui,sans-serif;max-width:790px;margin:3em auto;padding:0 12px;color:#173139;background:#f3f6f5}table{background:white;width:100%;border-collapse:collapse;text-align:left}td,th{padding:12px;border-bottom:1px solid #dae4e2}th{background:#173139;color:white}small{color:#53716f}a{color:#10645d;text-underline-offset:4px;font-weight:bold}tr:nth-child(4n),tr:nth-child(4n+1){background:#ebf2ef}@media(max-width:600px){body{font-size:14px}td,th{padding:6px}}</style>
<h1>路线四实战对照</h1><p>点分数打开对应回放。两张开发地图，每个任务各一局，出生点可能不同。得分为单局任务分。生存局的目标是至少存活 23,800 刻。</p>
<table><thead><tr><th>任务与地图</th><th>512 BC</th><th>路线四原型</th></tr></thead><tbody>"""+''.join(html)+'</tbody></table></html>')
print('\n'.join(summary))
with (D/'README.md').open('a') as f:
    print('\n## 生存局的活动记录\n',file=f)
    print('| 模型 | 地图 | 木剑 | 木镐 | 蹲守动作数 | 总决策数 | 蹲守动作占比 |',file=f)
    print('|---|---|---|---|---|---|---|',file=f)
    for r in rows:
        if r['task']!='survive_day':continue
        n=r['macro_hist'].get('sneak',0)
        items=r['collected']
        print(f"| {r['model']} | {r['seed']} | {items.get('wooden_sword',0):g} | {items.get('wooden_pickaxe',0):g} | {n} | {r['decisions']} | {n/r['decisions']:.1%} |",file=f)
    print('\n蹲守占比按宏动作次数计算，不同宏动作持续时间不同。',file=f)
