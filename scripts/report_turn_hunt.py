"""Compare opt-in pursuit controllers against N2-RGB from frozen live traces."""
import argparse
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
from scripts.report_rgb_hunt import effects
from scripts.rgb_hunt import ARM, RUN, schedule

TRACK = ('track','close_in','recover_target')


def tracking(rows,frames,marks):
    # Use actual changes in yaw between decision frames. Exclude ordinary
    # scans, long turns and the terminal image, which has no measured pose.
    previous = None
    edge_events = expiries = rejected = close_rejected = fast = 0
    moving_brakes = lost_brakes = 0
    peak = 0.
    for i,(r,f) in enumerate(zip(rows,frames)):
        if 'search_expired' in r['events']:
            expiries += 1
            if previous is not None:
                last = rows[previous]
                x = last['target'][0]
                if abs(x-.5)>=.30:
                    edge_events += 1
                    marks.setdefault('边缘丢失前',last['t'])
                if 'reject_other' in rows[previous+1]['events']:
                    rejected += 1
                    close_rejected += int(max(last['target'][2:4]) >= .14)
                    marks.setdefault('丢失时拒绝候选',rows[previous+1]['t'])
            previous = None
        if r['target'] and r['lock'] is not None:
            previous = i
        if r['y']<63.95:
            marks.setdefault('跌出平台',r['t'])
        if 'brake' in r['events']:
            marks.setdefault('近距离减速',r['t'])
            check(r['planned']==2 and r['macro']=='noop' and r['phase'] in ('track','recover_target'),r)
            if r['phase']=='track':
                moving_brakes += 1
            else:
                lost_brakes += 1
        if i+1==len(rows) or r['phase'] not in TRACK or r['planned']!=2:
            continue
        change = (rows[i+1]['yaw']-r['yaw']+180)%360-180
        speed = abs(change)/2
        peak = max(peak,speed)
        if speed>1.89:
            fast += 1
            marks.setdefault('加速转向',r['t'])
        label = f"水平转速 {change/2:+.2f}°/刻"
        if r['target']:
            label += f"  目标横坐标 {r['target'][0]:.0%}"
        for event, name in [('brake','松开前进'),('reject_other','拒绝候选'),('relocked','重新锁定')]:
            if event in r['events']:
                label += '  '+name
        f['contrast'] = label
    return dict(expiries=expiries,edge_expiries=edge_events,rejected_at_loss=rejected,
                close_rejected=close_rejected,visible_brakes=moving_brakes,lost_brakes=lost_brakes,
                peak_yaw=round(peak,3),fast_turns=fast,
                brakes=moving_brakes+lost_brakes)


def report(versions,partial=False,verify=False):
    check(versions in (['T1'],['T2'],['T1','T2'],['T1','T3'],['T1','T3','T4']),versions)
    dest = BASE/(versions[-1].lower()+'_hunt_v1')
    entries,rows = {},[]
    baseline = check_plan(BASE/RUN)
    arms = [ARM,*versions]
    for arm in arms:
        folder = BASE/(RUN if arm==ARM else arm.lower()+'_hunt_v1')
        plan = baseline if arm==ARM else check_plan(folder)
        check(plan['cases']==schedule(arm) and plan['start']==START and plan['device']=='cpu',folder)
        check(plan['limits']==dict.fromkeys(SPECIES,400),folder)
        for k in ('items','seed'):
            check(plan[k]==baseline[k],k)
        for k in ('weights/prey.torchscript','weights/trunk.torchscript','scripts/navigation_course.py'):
            check(plan['files'][k]==baseline['files'][k],k)
        for case in plan['cases']:
            label = key(case)
            path = folder/label
            if partial and not (path/'result.json').exists():
                continue
            d = read(path/'result.json')
            stats,marks = metrics(case,d)
            frames = timeline(path,d['rows'],d['elapsed'],True,verify)
            stats.update(effects(d),**tracking(d['rows'],frames,marks))
            entry = dict(stats,markers=marks,frames=frames,directory=os.path.relpath(path,dest))
            annotate(entry,d['rows'])
            entries[label] = entry
            rows.append(stats)
    groups = summarize(rows,arms)
    for g in groups:
        part = [r for r in rows if r['version']==g['version'] and g['lane'] in ('all',r['lane'])]
        for k in ('expiries','edge_expiries','rejected_at_loss','fast_turns','brakes',
                  'close_rejected','visible_brakes','lost_brakes','hazard_release','below_platform'):
            g[k] = sum(r[k] for r in part)
        g['max_yaw'] = max(r['peak_yaw'] for r in part)
        g['damage_trials'] = sum(r['min_hp']<20 for r in part)
    write_csv(dest/'trials.csv',rows)
    write_csv(dest/'summary.csv',groups)
    page = Path(__file__).with_name('navigation_view.html').read_text()
    data = dict(day=[],arms=arms,lanes=SPECIES,rounds=6,trials=entries,groups=groups,turnHunt=True)
    (dest/'index.html').write_text(page.replace('/*DATA*/',json.dumps(data,separators=(',',':')).replace('<',r'\u003c')))
    print(len(rows),'trials',sum(len(e['frames']) for e in entries.values()),'frames')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--versions',nargs='+',default=['T1'])
    parser.add_argument('--partial',action='store_true')
    parser.add_argument('--verify',action='store_true')
    args = parser.parse_args()
    report(args.versions,args.partial,args.verify)
