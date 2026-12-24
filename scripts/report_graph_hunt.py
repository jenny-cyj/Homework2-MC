"""Audit live T4C intervals and report control and environment latency separately."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.hunt_series import SPECIES,key
from scripts.report_hunt_series import metrics, summarize, write_csv
from scripts.report_navigation import BASE,check_plan,check,read,timeline
from scripts.report_graded import annotate

ARMS=('T4C','T4C1')
VISIBLE=('close_in','strike','track','cooldown')


def performance(items):
    ticks=sum(d['elapsed'] for d in items)
    seconds=sum(d['wall'] for d in items)
    active=sum(sum(a+b for a,b in d['profile']) for d in items)/1000
    decisions=[(r,d['profile'][r['t']][0]) for d in items for r in d['rows']]
    near=[ms for r,ms in decisions if r['target'] and r['phase'] in VISIBLE and max(r['target'][2:4])>=.14]
    timings=[ms for _,ms in decisions]
    def percentile(x,p):
        return round(float(np.percentile(x,p)),2) if x else None
    return dict(decisions=len(decisions),ticks=ticks,wall_s=round(seconds,2),ticks_s=round(ticks/seconds,2),
                decisions_s=round(len(decisions)/seconds,2),control_env_ticks_s=round(ticks/active,2),
                control_p50=percentile(timings,50),control_p95=percentile(timings,95),
                step_p50=percentile([b for d in items for a,b in d['profile']],50),
                near=len(near),near_p50=percentile(near,50),near_p95=percentile(near,95),
                near_le50=sum(ms<=50 for ms in near),near_le100=sum(ms<=100 for ms in near),
                one_tick=sum(r['planned']==1 for r,_ in decisions),
                expiries=sum('search_expired' in r['events'] for r,_ in decisions))


def report(dest,partial=False):
    plan=check_plan(dest)
    expected={f'{lane}_{n}_{arm}' for arm in ARMS for n in (1,2) for lane in SPECIES}
    check(len(plan['cases'])==len(expected) and {key(c) for c in plan['cases']}==expected,plan['cases'])
    check(plan['device']=='cuda' and plan['limits']==dict.fromkeys(SPECIES,400),dest)
    entries,rows={},[]
    grouped=defaultdict(list)
    for c in plan['cases']:
        label=key(c)
        path=dest/label
        if partial and not (path/'result.json').is_file():
            continue
        d=read(path/'result.json')
        check(len(d['profile'])==d['elapsed'] and d['wall']>0,label)
        stats,marks=metrics(c,d)
        stats.update(performance([d]))
        frames=timeline(path,d['rows'],d['elapsed'],True,not partial)
        for r,f in zip(d['rows'],frames):
            visible=r['target'] and r['phase'] in VISIBLE
            single=c['version']=='T4C1' and visible and max(r['target'][2:4])>=.14
            check((r['planned']==1)==bool(single),(label,r['t']))
            if visible:
                check(r['planned']==(1 if single else 2),(label,r))
            if single:
                marks.setdefault('近距离每刻决策',r['t'])
            if r['phase']=='disengage':
                marks.setdefault('主动结束追击',r['t'])
            f['contrast']=f"动作 {r['planned']} 刻 ｜ 决策 {d['profile'][r['t']][0]:.1f} ms"
        entry=dict(stats,markers=marks,frames=frames,directory=label)
        annotate(entry,d['rows'])
        entries[label]=entry
        rows.append(stats)
        for lane in ('all',c['lane']):
            grouped[c['version'],lane].append(d)
    if not rows:
        return
    groups=summarize(rows,ARMS)
    for g in groups:
        g.update(performance(grouped[g['version'],g['lane']]))
        if g['lane']=='all':
            print(g)
    write_csv(dest/'trials.csv',rows)
    write_csv(dest/'summary.csv',groups)
    page=Path(__file__).with_name('navigation_view.html').read_text()
    data=dict(day=[],arms=ARMS,lanes=SPECIES,rounds=2,trials=entries,groups=groups)
    (dest/'index.html').write_text(page.replace('/*DATA*/',json.dumps(data,separators=(',',':')).replace('<',r'\u003c')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',default='graph_live_v1')
    p.add_argument('--partial',action='store_true')
    args=p.parse_args()
    report(BASE/args.run,args.partial)
