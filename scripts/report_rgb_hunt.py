"""Verify live results, isolate terrain releases, and link paired one-decision replays."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.graded_recheck import START
from scripts.hunt_series import SPECIES, key
from scripts.report_graded import annotate
from scripts.report_hunt_series import metrics, summarize, write_csv
from scripts.report_navigation import BASE, check, check_plan, read, timeline
from scripts.rgb_hunt import ARM, RUN, schedule

ARMS = (ARM,'N2')
WET = ('water','swim')


def effects(d):
    rows = d['rows']
    def stops(r):
        return r['nav'].get('event') in ('yield','divert') and r['nav'].get('proposed')
    def release(r):
        return bool(r['hazard']) and 'released' in r['events']
    return dict(min_y=d['min_y'],below_platform=d['min_y']<63.95,
                water_frames=sum(r['nav'].get('risk') in WET for r in rows),
                ledge_frames=sum(r['nav'].get('risk')=='ledge' for r in rows),
                side_frames=sum(r['nav'].get('risk')=='side_edge' for r in rows),
                blocked_moves=sum(bool(stops(r)) for r in rows),
                hold_ticks=sum(min(r['planned'],d['elapsed']-r['t']) for r in rows
                               if r['phase']=='yield_path'),
                water_release=any(release(r) and r['hazard'] in WET for r in rows),
                ledge_release=any(release(r) and r['hazard']=='ledge' for r in rows),
                hazard_release=any(release(r) for r in rows))


def paired_rows(dest,arm,partial):
    path = dest/('replay_'+arm+'.csv')
    if partial and not path.exists():
        return {}
    with path.open() as f:
        rows = list(csv.DictReader(f))
    pairs = {(r['trial'],int(r['t'])):r for r in rows}
    check(rows and len(rows)==len(pairs),path)
    return pairs


def report(dest,partial=False,verify=False):
    baseline = BASE/'graded_v1'
    current,old = check_plan(dest),check_plan(baseline)
    check(current['cases']==schedule() and current['device']=='cpu' and current['start']==START,dest)
    check(current['seed']==old['seed'] and current['items']==old['items'],dest)
    exact = check_plan(baseline/'exact')
    for k in ('weights/prey.torchscript','weights/trunk.torchscript','scripts/navigation_course.py'):
        check(current['files'][k]==old['files'][k]==exact['files'][k],k)
    entries, rows = {}, []
    for arm in ARMS:
        pairs = paired_rows(dest,arm,partial)
        for case in schedule():
            trial = dict(case,version=arm)
            lane = trial['lane']
            check(current['limits'][lane]==old['limits'][lane]==400,lane)
            label = key(trial)
            folder = (dest if arm==ARM else baseline)/label
            if partial and not (folder/'result.json').exists():
                continue
            d = read(folder/'result.json')
            if arm=='N2' and d['start']!=START:
                folder = baseline/'exact'/label
                d = read(folder/'result.json')
            stats,marks = metrics(trial,d)
            stats.update(effects(d),source=folder.parent.name)
            frames = timeline(folder,d['rows'],d['elapsed'],True,verify)
            entry = dict(stats,markers=marks,frames=frames,directory=os.path.relpath(folder,dest))
            annotate(entry,d['rows'])
            for frame,r in zip(frames,d['rows']):
                if r['hazard'] and 'released' in r['events']:
                    marks.setdefault('避险时释放目标',r['t'])
                if r['y']<63.95:
                    marks.setdefault('低于平台高度',r['t'])
                risk = r['nav'].get('risk')
                if risk=='ledge' and r['nav'].get('proposed'):
                    marks.setdefault('断崖前拦截移动',r['t'])
                if risk:
                    frame['reason'] = risk
                if not partial or pairs:
                    pair = pairs.pop((label,r['t']))
                    check(pair['action']==r['macro'] and pair['risk']==(risk or ''),(label,r['t']))
                    if pair['released']!=pair['alt_released']:
                        marks.setdefault('同帧锁定结果不同',r['t'])
                    if pair['alt_risk']!=pair['risk'] or pair['alt_action']!=pair['action']:
                        alt = 'N2' if arm==ARM else ARM
                        frame['contrast'] = f"同帧换用 {alt} 会判为 {pair['alt_risk'] or 'clear'}，执行 {pair['alt_action']}"
                    if pair['alt_action']!=pair['action']:
                        marks.setdefault('同帧动作不同',r['t'])
            if stats['below_platform'] and stats['min_hp']<=0:
                marks['摔落后生命归零'] = d['elapsed']
            entries[label] = entry
            rows.append(stats)
        check(not pairs,arm)
    groups = summarize(rows,ARMS)
    for g in groups:
        selected = [r for r in rows if r['version']==g['version'] and g['lane'] in ('all',r['lane'])]
        for field in ('water_frames','ledge_frames','side_frames','blocked_moves','hold_ticks',
                      'water_release','ledge_release','hazard_release','below_platform'):
            g[field] = sum(r[field] for r in selected)
        g['failed_after_expiry'] = sum(not r['passed'] and r['search_expired'] for r in selected)
        g['damaged'] = sum(r['min_hp']<20 for r in selected)
    write_csv(dest/'summary.csv',groups)
    write_csv(dest/'trials.csv',rows)
    data = dict(day=[],arms=ARMS,lanes=SPECIES,rounds=6,trials=entries,groups=groups,rgbHunt=True)
    page = Path(__file__).with_name('navigation_view.html').read_text()
    (dest/'index.html').write_text(page.replace('/*DATA*/',json.dumps(data,separators=(',',':')).replace('<',r'\u003c')))
    print(len(rows),'episodes',sum(len(d['frames']) for d in entries.values()),'frames')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',default=RUN)
    parser.add_argument('--partial',action='store_true')
    parser.add_argument('--verify',action='store_true')
    args = parser.parse_args()
    report(BASE/args.run,args.partial,args.verify)
