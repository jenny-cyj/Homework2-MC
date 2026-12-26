"""Produce paired, stratified counts directly from audited replay records."""
from collections import defaultdict
import argparse
import csv
from pathlib import Path
from statistics import mean

from scripts.escape_report import write_csv


def summary(view, batch):
    data=list(csv.DictReader((view/'episodes.csv').open(encoding='utf-8-sig')))
    groups=defaultdict(lambda:defaultdict(dict))
    for r in data:
        if r['batch']==batch:
            groups[r['group'],r['kind']][r['case']][r['arm']]=r
    fields=['cost','stalls','invalid_ratio','turn','reverse','safety','takeover_ticks']
    rows=[]
    missing=[]
    for (group,kind),all_cases in sorted(groups.items()):
        for arms in (['u2','rule','ppo'],['rule_forced','ppo_forced']):
            for strict in [False,True]:
                cases=[]
                for name,case in all_cases.items():
                    if not all(k in case for k in arms):
                        if not strict and (len(arms)==3 or any(k in case for k in arms)):
                            missing.append(name)
                        continue
                    if strict and any(case[k]['review']=='True' for k in arms):
                        continue
                    cases.append(case)
                if not cases:
                    continue
                for arm in arms:
                    v=[c[arm] for c in cases]
                    count=len(v)
                    row=dict(batch=batch,group=group,kind=kind,strict=int(strict),arm=arm,n=count,
                       survived=sum(r['alive']=='True'for r in v),
                       stable=sum(bool(r['stable'])for r in v),full=sum(float(r['min_hp'])==20 for r in v),
                       min_hp=min(float(r['min_hp'])for r in v),triggers=sum(bool(r['trigger'])for r in v),
                       unrecovered_without_trigger=sum(r['missed']=='True'for r in v),
                       **{'mean_'+f:round(mean(float(r[f]) for r in v),4) for f in fields})
                    for ref in arms:
                        if arm==ref:
                            continue
                        dif=[int(bool(c[arm]['stable']))-int(bool(c[ref]['stable'])) for c in cases]
                        row['wins_vs_'+ref]=dif.count(1)
                        row['losses_vs_'+ref]=dif.count(-1)
                        row['ties_vs_'+ref]=dif.count(0)
                    rows.append(row)
    write_csv(view/(batch+'_comparison.csv'),rows)
    lines=['# '+batch+' · 同起点实机对照','',
      '所有策略跑齐才进入本表。严格组另排除启动状态字段有差异或首帧平均绝对差超过 5 的整组。耗时包含失败的完整预算。强制接管单列。负例中的“稳定”只表示走出了判分区域，不计作正例。','',
      '|分组|类别|核验|臂|存活|稳定|含超时耗时|停滞|无效移动|转角|反向|最低生命|接管|',
      '|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        label='严格' if r['strict'] else '全部'
        lines.append('|{group}|{kind}|{label}|{arm}|{survived}/{n}|{stable}/{n}|{mean_cost:.1f}|{mean_stalls:.2f}|{mean_invalid_ratio:.1%}|{mean_turn:.1f}|{mean_reverse:.2f}|{min_hp:g}|{triggers}|'.format(label=label,**r))
    if missing:
        lines+=['','待补齐的场景为 '+', '.join(missing)]
    (view/(batch+'_comparison.md')).write_text('\n'.join(lines)+'\n')
    print(batch,'tables',len(rows),'unpaired',len(missing))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('view',type=Path)
    p.add_argument('batch')
    a=p.parse_args()
    summary(a.view,a.batch)
