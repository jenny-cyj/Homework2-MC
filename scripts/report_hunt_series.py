"""Audit each encounter, export one row per trial, and build sampled replay tables."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.hunt_series import ARMS, SPECIES, RUN, ORDERS, key, schedule
from scripts.report_navigation import BASE, check, check_plan, read, timeline

ITEMS={'chicken':'chicken','sheep':'mutton','pig':'porkchop','cow':'beef'}


def metrics(case, result):
    rows=result['rows']
    elapsed=result['elapsed']
    check(result['version']==case['version'] and result['lane']==case['lane'],case)
    check(result['start']==[.5,64.,.5,0.,0.,'wooden_sword'],case)
    check(10<=result['warmup']<=50 and 0<elapsed<=400,case)
    check(result['item']==ITEMS[case['lane']] and result['quantity']==result['meat']
          and result['passed']==(result['quantity']>0) and all(r['meat']==0 for r in rows),case)
    attacks=[r['t'] for r in rows if r['macro']=='attack']
    visible=[r['t'] for r in rows if r['target']]
    released=[r['t'] for r in rows if 'released' in r['events']]
    expired=[r['t'] for r in rows if 'search_expired' in r['events']]
    route=[r for r in rows if r['phase']=='route_scan']
    cuts=[r['t'] for r in route if 'released' in r['events']]
    move_ticks=None
    if cuts:
        end=cuts[0]
        move_ticks=sum(max(0,min(end,r['t']+r['planned'])-max(end-80,r['t']))
                       for r in rows if r['macro'] in ('forward','forward_jump'))
    checks=sum(min(r['planned'],elapsed-r['t']) for r in rows
               if r['phase'].startswith('route_') or r['phase'] in ('inspect','landing'))
    markers={}
    for label,events in [('首次发现目标',visible),('首次攻击',attacks),('首次释放目标',released),
                         ('搜索超时',expired),('首次找路',[r['t'] for r in route]),('找路时释放目标',cuts)]:
        if events:
            markers[label]=events[0]
    if result['passed']:
        markers['肉入包']=elapsed
    stats=dict(case,passed=result['passed'],elapsed=elapsed,
               capped=elapsed if result['passed'] else 400,meat=result['quantity'],
               first_target=visible[0] if visible else None,attack_orders=len(attacks),
               first_attack=attacks[0] if attacks else None,releases=len(released),
               route_scan=bool(route),route_release=bool(cuts),search_expired=bool(expired),
               first_interruption=cuts[0] if cuts else None,prior_move_ticks=move_ticks,
               check_ticks=checks,
               min_hp=result['min_life'],warmup=result['warmup'],last_phase=result['phase'])
    return stats,markers


def summarize(rows, arms=ARMS):
    groups=[]
    for lane in ('all',*SPECIES):
        for arm in arms:
            items=[r for r in rows if r['version']==arm and lane in ('all',r['lane'])]
            n=len(items)
            if not n:
                continue
            wins=[r for r in items if r['passed']]
            groups.append(dict(lane=lane,version=arm,n=n,wins=len(wins),
                success_pct=round(100*len(wins)/n,1),
                success_median=median([r['elapsed'] for r in wins]) if wins else None,
                capped_mean=round(sum(r['capped'] for r in items)/n,1),
                attacked=sum(r['attack_orders']>0 for r in items),
                scans=sum(r['route_scan'] for r in items),
                interruptions=sum(r['route_release'] for r in items),
                search_expired=sum(r['search_expired'] for r in items),
                lost_after_scan=sum(r['route_release'] and not r['passed'] for r in items),
                check_ticks=sum(r['check_ticks'] for r in items)))
    return groups


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def report(folder, partial=False, verify=False):
    plan=check_plan(folder)
    check(plan['cases']==schedule() and plan['items']==ITEMS and
          plan['limits']==dict.fromkeys(SPECIES,400),folder)
    entries={}
    rows=[]
    for case in plan['cases']:
        name=key(case)
        dest=folder/name
        if partial and not (dest/'result.json').is_file():
            continue
        data=read(dest/'result.json')
        stats,markers=metrics(case,data)
        with Image.open(dest/'0.png') as im:
            r,g,b=np.asarray(im,dtype=np.int16)[360:].transpose(2,0,1)
            check(((g>r+10)&(g>b+10)).mean()>.5,dest)
        frames=timeline(dest,data['rows'],data['elapsed'],True,verify)
        entries[name]=dict(stats,markers=markers,frames=frames,directory=name)
        rows.append(stats)
    groups=summarize(rows)
    write_csv(folder/'trials.csv',rows)
    write_csv(folder/'summary.csv',groups)
    payload=dict(day=[],arms=ARMS,lanes=SPECIES,rounds=len(ORDERS),trials=entries,groups=groups)
    page=Path(__file__).with_name('navigation_view.html').read_text()
    encoded=json.dumps(payload,separators=(',',':')).replace('<',r'\u003c')
    tmp=folder/'index.tmp'
    tmp.write_text(page.replace('/*DATA*/',encoded))
    tmp.replace(folder/'index.html')
    print(len(rows),'trials',sum(len(x['frames']) for x in entries.values()),'frames')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',default=RUN)
    p.add_argument('--partial',action='store_true')
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    report(BASE/args.run,args.partial,args.verify)
