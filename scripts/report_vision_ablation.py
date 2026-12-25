"""Validate and summarize seven frozen real-environment evaluations, including interrupted runs."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import html
import json
from pathlib import Path
import os
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.vision_ablation import ARMS, DETECTORS, EVAL_SEEDS, save
from survive_day.scoring import completed_day, summarize

BASELINES=('noop','random_macro','daytime')
LABELS={'noop':'空操作','random_macro':'随机宏动作','daytime':'白天脚本',
        'A':'A 双网络','B':'B 仅猎物','C':'C 仅树干','D':'D 关闭两网络'}
SKILLS=('log','table','tools','hunt','attack','meat','ate','inside')


def read(path):
    return json.loads(path.read_text())


def check(ok,context):
    if not ok:
        raise ValueError(context)


def baseline(folder,name):
    output=folder/(name+'.json')
    complete=read(output) if output.exists() else None
    episodes={}
    active={}
    if complete:
        check(complete['agent']==name and complete['action_repeat']==1 and
              complete['env_kind']=='minerl' and complete['pov_size']==64 and
              [e['seed'] for e in complete['episodes']]==list(EVAL_SEEDS),output)
        episodes={e['seed']:e for e in complete['episodes']}
    for seed in EVAL_SEEDS:
        p=folder/name/'progress'/f'{name}_seed{seed}.json'
        if not p.is_file():
            continue
        r=read(p)
        check(r['env_kind']=='minerl' and r['seed']==seed,p)
        if 'complete_result' in r:
            e=r['complete_result']
            check(e['seed']==seed and e.get('completed_day')==completed_day(e),p)
            if seed in episodes:
                check(episodes[seed]==e,p)
            episodes[seed]=e
        elif seed not in episodes:
            active[seed]=r['survival_steps']
    if len(episodes)==len(EVAL_SEEDS):
        stats=summarize([episodes[s] for s in EVAL_SEEDS])
        if complete:
            check(all(complete[k]==v for k,v in stats.items()),output)
        else:
            stats.update(agent=name,checkpoint=None,action_repeat=1,env_kind='minerl',pov_size=64,
                         evaluation_protocol='official_seeds',water_guard=False,
                         death_causes=dict(Counter(e['death_cause'] for e in episodes.values() if e['death_cause'])))
            save(folder/(name+'_recovered.json'),stats)
    return episodes,active


def vision(folder,arm,verify):
    episodes,meta,active={},{},{}
    for seed in EVAL_SEEDS:
        dest=folder/arm/str(seed)
        p=dest/'result.json'
        if not p.exists():
            progress=sorted(dest.glob('try_*/progress.json'))
            if progress:
                active[seed]=read(progress[-1])['t']
            continue
        d=read(p)
        check(d['arm']==arm and d['seed']==seed and d['report']['pov_size']==[512,512],p)
        report=d['report']
        e,=report['episodes']
        check(e['seed']==seed and all(report[k]==v for k,v in summarize([e]).items()),p)
        for k,enabled in zip(DETECTORS,ARMS[arm]):
            counts=d['calls'][k]
            check(counts['inferences']==(counts['requests'] if enabled else 0),(p,k))
        check(d['first'].get('meat') is None or d['max_meat']>=1,p)
        if verify:
            from PIL import Image
            trace=dest/d['attempt']
            with (trace/'decisions.jsonl').open() as f:
                rows=list(map(json.loads,f))
            check(rows[0]['t']==0 and rows[-1]['t']<e['survival_steps'] and
                  all(x['t']<y['t'] for x,y in zip(rows,rows[1:])) and
                  Counter(r['stage'] for r in rows)==d['decisions'],p)
            for r in rows:
                if r['frame']:
                    with Image.open(trace/f"{r['t']}.png") as im:
                        check(im.size==(512,512),p)
                        im.verify()
        episodes[seed]=e
        meta[seed]=d
    if len(episodes)==len(EVAL_SEEDS):
        stats=summarize([episodes[s] for s in EVAL_SEEDS])
        stats['pov_size']=[512,512]
        save(folder/f'{arm}.json',stats)
        if arm in ('A','D'):
            save(folder/('policy.json' if arm=='A' else 'ablation.json'),stats)
    return episodes,meta,active


def table(path,rows):
    if not rows:
        return
    tmp=path.with_suffix(f'.{os.getpid()}.tmp')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def report(folder, partial=False, verify=False):
    plan=read(folder/'plan.json')
    check(plan['seeds']==list(EVAL_SEEDS) and plan['arms']=={k:list(v) for k,v in ARMS.items()}
          and plan['action_repeat']==1 and plan['resolution']==512,'unexpected protocol')
    if verify:
        for name,digest in plan['files'].items():
            check(sha256((folder/'frozen'/name).read_bytes()).hexdigest()==digest,name)
    summaries,records,grid=[],[],[]
    for arm in (*BASELINES,*ARMS):
        if arm in ARMS:
            episodes,meta,active=vision(folder,arm,verify)
        else:
            episodes,active=baseline(folder,arm)
            meta={}
        if not partial:
            check(len(episodes)==len(EVAL_SEEDS),(arm,len(episodes)))
        totals=summarize(list(episodes.values())) if episodes else {}
        row=dict(arm=arm,n=len(episodes),median=totals.get('median_survival_steps'),
                 completed=totals.get('completed_day_count',0),survived=totals.get('survived_day_count',0))
        for k in SKILLS:
            row[k]=sum(k in m['first'] for m in meta.values()) if arm in ARMS else None
        for k in DETECTORS:
            row[k+'_calls']=sum(m['calls'][k]['inferences'] for m in meta.values()) if arm in ARMS else None
        summaries.append(row)
        cells=[]
        for seed in EVAL_SEEDS:
            if seed not in episodes:
                cells.append(f'运行 {active[seed]}' if seed in active else '—')
                continue
            e=episodes[seed]
            passed=completed_day(e)
            check(0<e['survival_steps']<=24000,(arm,seed))
            cells.append(('✓ ' if passed else '× ')+str(e['survival_steps']))
            m=meta.get(seed,{})
            record=dict(arm=arm,seed=seed,steps=e['survival_steps'],completed=passed,
                        life=e['life'],food=e['food'],spawn=m.get('spawn',e.get('start_position')),
                        max_meat=m.get('max_meat'),risk=m.get('reason'),death=e.get('death_cause'))
            for k in SKILLS:
                record[k+'_tick']=m.get('first',{}).get(k)
            for k in DETECTORS:
                record[k+'_calls']=m.get('calls',{}).get(k,{}).get('inferences')
            records.append(record)
        grid.append([LABELS[arm],*cells])
    table(folder/'summary.csv',summaries)
    table(folder/'episodes.csv',records)
    render(folder,grid,summaries,len(records))
    if verify and not partial:
        export_results(folder, summaries, records)
    print(len(records),'of 70 complete')
    return summaries


def export_results(folder, summaries, records):
    """Export complete, checked reports only. Keep CLI recovery files for auditing."""
    for log in folder.glob('*.log'):
        if 'Failed to take a step' in log.read_text(errors='replace'):
            raise ValueError(f'MineRL interrupted an active episode. Review {log}')
    out = folder / 'results'
    out.mkdir(exist_ok=True)
    recovered = []
    for name in BASELINES:
        src = folder / (name + '.json')
        if not src.exists():
            src = folder / (name + '_recovered.json')
            recovered.append(name)
        shutil.copyfile(src, out / (name + '.json'))
    for name in ('A.json','B.json','C.json','D.json','policy.json','ablation.json',
                 'summary.csv','episodes.csv','index.html','plan.json'):
        shutil.copyfile(folder / name, out / name)
    lines = [
        '# 当前 YOLO 与 guard 全天生存评测',
        '',
        '七组各 10 局，动作重复为 1。全天要求存活至少 23,800 刻且结束时仍活着。'
        '三条基线使用原版 CLI 的 64×64 画面，四组消融使用 512×512 画面。'
        '按固定种子逐局调用官方评测后汇总，出生位置可能不同。',
        '',
        '| 策略 | 中位存活刻 | 全天局数 | 有原木 | 双工具 | 狩猎攻击 | 有肉 | 进食 | 进入庇护阶段 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for row in summaries:
        values = [LABELS[row['arm']]] + [row[k] for k in
                  ('median','completed','log','tools','attack','meat','ate','inside')]
        lines.append('| ' + ' | '.join(str(v) if v is not None else '—' for v in values) + ' |')
    groups = {r['arm']: r for r in summaries}
    lines.extend(['', '## 学习组件对比', ''])
    for a,b,desc in [('A','D','两个模型一起开启'),('A','B','保留猎物模型，开启树干模型'),
                     ('A','C','保留树干模型，开启猎物模型'),('B','D','单开猎物模型'),
                     ('C','D','单开树干模型')]:
        x,y = groups[a],groups[b]
        lines.append(f"- {desc}（{a} 减 {b}），中位存活刻数 {x['median']-y['median']:+g}，"
                     f"全天局数 {x['completed']-y['completed']:+d}，双工具局数 {x['tools']-y['tools']:+d}，"
                     f"获肉局数 {x['meat']-y['meat']:+d}。")
    lines.extend(['', '## 各种子存活刻数', '',
                  '| 策略 | ' + ' | '.join(map(str,EVAL_SEEDS)) + ' |',
                  '|---|' + '---:|' * len(EVAL_SEEDS)])
    for arm in groups:
        values = [str(r['steps']) for r in records if r['arm']==arm]
        lines.append('| ' + LABELS[arm] + ' | ' + ' | '.join(values) + ' |')
    lines.extend(['', '关闭树干模型仍保留原有树皮颜色规则。关闭猎物模型返回空框，没有增加人工猎物规则。'
                  '技能按决策时的背包和控制器记录计局，攻击表示发出动作，庇护阶段按 inside 状态统计。'
                  '基线未采集同口径技能。接近时间上限时，几十刻的差距不宜解读为稳定增益。',
                  '', 'policy.json 对应 A，ablation.json 对应 D。原始调用计数和模型校验值详见 summary.csv 和 plan.json。'])
    if recovered:
        lines.extend(['', '以下基线因启动中断补跑了缺失种子，结果按 CLI 逐局记录合并，保留所有正常死亡局。'
                      + '、'.join(recovered)])
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n')


def render(folder,grid,summaries,n):
    def display(header,rows):
        def cells(values,tag):
            return ''.join(f'<{tag}>{html.escape(str(v)) if v is not None else "—"}</{tag}>' for v in values)
        return '<table><tr>'+cells(header,'th')+'</tr>'+''.join('<tr>'+cells(r,'td')+'</tr>' for r in rows)+'</table>'
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>路线四 · 生存评测</title><style>body{max-width:1180px;margin:3em auto;padding:0 20px;font:16px/1.7 system-ui;color:#143449;background:#f3f7f7}
table{width:100%;background:white;border-collapse:collapse;font-size:14px}th,td{padding:10px 8px;text-align:right;border-bottom:1px solid #d4e3e7;white-space:nowrap}
th{color:white;background:#14594e}td:first-child,th:first-child{text-align:left}a{color:#006652}tr:hover{background:#e0efeb}</style>'''
    if n<70:
        page+='<meta http-equiv="refresh" content="90">'
    page+=f'<h1>路线四 · 生存评测　{n} / 70 局</h1>'
    if n<70:
        page+='<p>当前仅汇总已结束的局，种子构成不同，暂不排名。页面每 90 秒刷新。</p>'
    page+='<p>七组均为固定十图，动作重复 1。A～D 同用 guard，关掉网络时保留已有树皮颜色规则。表中技能为至少触发一次的局数，空白项没有采集。</p>'
    page+=display(['策略','结束局数','中位存活刻','全天','有原木','工作台','双工具','开始狩猎','攻击','有肉','吃过','进入庇护所'],
                  [[LABELS[r['arm']],r['n'],r['median'],r['completed'],*[r[k] for k in SKILLS]] for r in summaries])
    page+='<h2>每局存活刻数</h2>'+display(['策略',*EVAL_SEEDS],grid)
    page+='<p>✓ 表示达到 23800 刻且存活。不同版本在同种子上可能出生位置不同。技能取自决策时观察，进入庇护所按控制器状态统计。</p>'
    page+='<a href="summary.csv">汇总 CSV</a>　<a href="episodes.csv">种子明细 CSV</a></html>'
    tmp=folder/f'index.{os.getpid()}.tmp'
    tmp.write_text(page)
    tmp.replace(folder/'index.html')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--partial',action='store_true')
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    report(args.folder,args.partial,args.verify)
