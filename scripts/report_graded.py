"""Verify N2 results and build local hunting and safety replays."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import graded_course as course, graded_targets as targets, hunt_series as history
from scripts.graded_recheck import START
from scripts.report_hunt_series import metrics, summarize, write_csv
from scripts.report_navigation import BASE, check, check_plan, course_result, read, timeline


def page(dest,filename,**payload):
    template = Path(__file__).with_name('navigation_view.html').read_text()
    data = json.dumps(dict(graded=True,day=[],**payload),separators=(',',':')).replace('<',r'\u003c')
    (dest/filename).write_text(template.replace('/*DATA*/',data))


def annotate(entry, rows):
    for frame,row in zip(entry['frames'],rows):
        event = row['nav'].get('level')
        if event and event!='clear':
            frame['level'] = event
        if 'hold_lock' in row['events']:
            entry['markers'].setdefault('避险时保留锁定',row['t'])
        if row['nav'].get('event')=='divert':
            entry['markers'].setdefault('危险方向转向',row['t'])


def report(dest, challenge, partial=False, verify=False):
    current = check_plan(dest)
    original = BASE/history.RUN
    timing = BASE/'course_timing'
    old = check_plan(original)
    legacy = check_plan(timing)
    check(current['cases']==course.schedule() and old['cases']==history.schedule(),dest)
    check(current['items']==old['items'] and current['seed']==old['seed']==legacy['seed'],dest)
    for weight in ('weights/prey.torchscript','weights/trunk.torchscript'):
        check(current['files'][weight]==old['files'][weight]==legacy['files'][weight],weight)
    rows, entries = [], {}
    if (dest/'exact'/'plan.json').exists():
        exact = check_plan(dest/'exact')
        check(exact['source']==dest.name and exact['start']==START,dest)
        for k,v in exact['files'].items():
            if k!='scripts/graded_recheck.py':
                check(current['files'][k]==v,k)
    arms = ('N2',course.OLD,'N1+B','N1')
    for folder,plan in ((dest,current),(original,old)):
        for case in plan['cases']:
            lane = case['lane']
            if lane not in history.SPECIES:
                continue
            check(plan['limits'][lane]==400,lane)
            key = history.key(case)
            path = folder/key
            if partial and not (path/'result.json').exists():
                continue
            d = read(path/'result.json')
            if folder==dest and d['start']!=START:
                print('Excluded pre-policy displacement',key,d['start'],'meat',d['meat'])
                path = dest/'exact'/key
                if partial and not (path/'result.json').exists():
                    continue
                check((dest/'exact'/'plan.json').is_file(),path)
                d = read(path/'result.json')
            case = {k:case[k] for k in ('lane','version','round','worker')}
            stats, marks = metrics(case,d)
            stats['yield_ticks'] = sum(min(r['planned'],d['elapsed']-r['t']) for r in d['rows']
                                       if r['phase']=='yield_path')
            stats['source'] = str(path.parent.relative_to(BASE))
            stats['min_y'] = d['min_y']
            stats['hazard_release'] = any(r['hazard'] and 'released' in r['events'] for r in d['rows'])
            entry = dict(stats,markers=marks,directory=os.path.relpath(path,dest),
                         frames=timeline(path,d['rows'],d['elapsed'],True,verify))
            annotate(entry,d['rows'])
            entries[key] = entry
            rows.append(stats)
    groups = summarize(rows,arms)
    for group in groups:
        trials = [r for r in rows if group['lane'] in ('all',r['lane'])
                  and group['version']==r['version']]
        group.update(hazard_release=sum(r['hazard_release'] for r in trials),
                     yield_trials=sum(r['yield_ticks']>0 for r in trials),
                     yield_ticks=sum(r['yield_ticks'] for r in trials),
                     failed_after_expiry=sum(r['search_expired'] and not r['passed']
                                             for r in trials))
    write_csv(dest/'trials.csv',rows)
    write_csv(dest/'summary.csv',groups)
    page(dest,'index.html',arms=arms,lanes=history.SPECIES,rounds=6,trials=entries,groups=groups)

    safety, scenes = [], {}
    def add(folder,scene,lane,arm,limit):
        if partial and not (folder/'result.json').exists():
            return
        entry = course_result(folder,arm,lane,limit,safety,verify)
        rows = read(folder/'result.json')['rows']
        entry.update(lane=scene,directory=os.path.relpath(folder,dest))
        annotate(entry,rows)
        safety[-1].update(lane=scene,source=folder.parent.name,
                          locked=any(r['lock'] is not None for r in rows),
                          kept=sum('hold_lock' in r['events'] for r in rows),
                          first_action=rows[0]['macro'])
        scenes[scene+'_'+arm] = entry

    if (challenge/'plan.json').exists() or not partial:
        paired = check_plan(challenge)
        check(paired['cases']==targets.schedule(),challenge)
        for k,v in current['files'].items():
            check(paired['files'][k]==v,k)
        for c in paired['cases']:
            add(challenge/course.name(c),c['scene'],c['lane'],c['version'],paired['limits'][c['lane']])
    for c in current['cases']:
        if c['lane'] in history.SPECIES:
            continue
        scene = c['scene']
        if scene in course.PAIRS:
            scene += '_small'
        add(dest/course.name(c),scene,c['lane'],c['version'],current['limits'][c['lane']])
    for lane in course.EXTRA:
        add(timing/(lane+'_'+course.OLD),lane,lane,course.OLD,legacy['lanes'][lane])
    write_csv(dest/'safety.csv',safety)
    lanes = [*course.PAIRS,*course.EXTRA,*(s+'_small' for s in course.PAIRS)]
    page(dest,'safety.html',arms=arms[:2],lanes=lanes,trials=scenes)
    print(len(rows),'encounters,',len(scenes),'terrain runs')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',default=course.RUN)
    parser.add_argument('--targets',default=targets.RUN)
    parser.add_argument('--partial',action='store_true')
    parser.add_argument('--verify',action='store_true')
    args = parser.parse_args()
    report(BASE/args.run,BASE/args.targets,args.partial,args.verify)
