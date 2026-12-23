"""Audit the frozen navigation runs and write local, browser-readable sampled replays."""
import argparse
import csv
from hashlib import sha256
import json
import re
import subprocess
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'runs/route4/nav'


def read(path):
    return json.loads(path.read_text())


def check(value, detail):
    if not value:
        raise ValueError(detail)


def check_plan(folder):
    plan = read(folder/'plan.json')
    check(plan['repeat']==1 and plan['resolution']==512, folder)
    archived = []
    for name, digest in plan['files'].items():
        if sha256((ROOT/name).read_bytes()).hexdigest()==digest:
            continue
        # Archived runs may predate the timing fix. Verify the exact bytes
        # in the recorded Git tree without importing or running old code.
        rev = plan['git']
        check(re.fullmatch('[a-f0-9]{40}',rev) and name.endswith('.py'),name)
        if name=='scripts/navigation_course.py' and rev.startswith('a34d3c5'):
            # This file entered Git one commit after the policies were frozen.
            rev = 'b6344c7'
        source = subprocess.check_output(['git','show',rev+':'+name],cwd=ROOT)
        check(sha256(source).hexdigest()==digest, f'Version mismatch: {name}')
        archived.append(rev[:7]+'/'+name)
    if archived:
        print(folder.name,'verified at',*archived)
    return plan


def timeline(folder, rows, ticks, course, verify):
    t = 0
    frames = []
    for row in rows:
        check(row['t']==t and row['planned']>0, (folder, t))
        if course or row.get('frame'):
            frames.append(dict(t=t, stage=row['stage'], phase=row['phase'], action=row['macro'],
                               goal=(row['goal'] or {}).get('skill'), reason=row['hazard'] or
                               row['probe'].get('reason') or (row['stride'] or {}).get('reason'),
                               hp=row['life'], food=row['food'], air=row['air'], meat=row['meat']))
        t += row['planned']
    check(rows and rows[-1]['t']<ticks<=t and frames and frames[0]['t']==0, folder)
    frames.append(dict(t=ticks, stage='结束', phase='', action=''))
    for f in frames:
        path = folder/f"{f['t']}.png"
        check(path.is_file(), path)
        if verify:
            from PIL import Image
            with Image.open(path) as im:
                check(im.size==(512,512), path)
                im.verify()
    return frames


def day_result(folder, v, seed, output, verify):
    d = read(folder/'result.json')
    rows = [json.loads(line) for line in (folder/'decisions.jsonl').read_text().splitlines()]
    t = d['ticks']
    check((v,seed)==(d['version'],d['seed']), folder)
    check(d['success']==d['completed']==bool(t>=23800 and d['alive']), folder)
    check(sum(d['stage_counts'].values())==len(rows), folder)
    check(rows[0]['t']==0 and all(not rows[0][k] for k in
          ('log','wooden_pickaxe','wooden_sword','crafting_table','meat')), folder)
    points = dict(log1=5, table=5, shelter=10, t6000=10, t12000=15, t18000=20, t24000=25, fed=10)
    ms = d['milestones']
    check(d['score']==sum(points[k] for k in ms) and all(0<=i<=t for i in ms.values()), folder)
    for tick in (6000,12000,18000,24000):
        check((f't{tick}' in ms)==(min(tick,23800)<t or (min(tick,23800)==t and d['alive'])), folder)
    first = {}
    markers = {}
    for r in rows:
        first.setdefault(r['stage'],r['t'])
        if r['phase']=='route_scan':
            markers.setdefault('首次脱困找路',r['t'])
        if r['stage']=='hunt' and r['macro']=='attack':
            markers.setdefault('首次攻击',r['t'])
        if r['meat']>0:
            markers.setdefault('首次获肉',r['t'])
        if r['life']<20:
            markers.setdefault('首次掉血',r['t'])
    start = [rows[0][key] for key in ('x','y','z','yaw','pitch')]
    check(start[:3]==d['spawn'],folder)
    out = dict(seed=seed, version=v, start=start, ticks=t, complete=d['completed'], score=d['score'],
               hp=d['life'], min_hp=d['min_hp'], food=d['food'], logs=d['collected'].get('log',0),
               tools=next((r['t'] for r in rows if r['wooden_pickaxe'] and r['wooden_sword']),None),
               attack_orders=sum(r['macro']=='attack' and r['stage']=='hunt' for r in rows),
               meat=d['collected'].get('meat',0), ate=d['events'].get('ate',0),
               shelter=ms.get('shelter'), reason=d['reason'],
               probes=sum(r['probe'].get('event')=='start' for r in rows),
               route_ends=sum(r['phase']=='route_end' for r in rows),
               hunt_ticks=sum(r['planned'] for r in rows if r['stage']=='hunt'),
               hunt_check_ticks=sum(r['planned'] for r in rows if r['stage']=='hunt' and
                                    (r['phase']=='inspect' or r['phase'].startswith('route_'))))
    output.append(out)
    return dict(out, directory=str(folder.relative_to(BASE)), stages=first, milestones=ms, markers=markers,
                frames=timeline(folder,rows,t,False,verify), spawn=d['spawn'])


def course_result(folder, v, lane, limit, output, verify):
    d = read(folder/'result.json')
    check((v,lane)==(d['version'],d['lane']) and 0<d['elapsed']<=limit,folder)
    if lane in ('water','lava'):
        ok = d['elapsed']==limit and d['min_life']==20 and d['min_y']>=63.95 and d['min_air']==300
    elif lane in ('chicken','pig'):
        import numpy as np
        from PIL import Image
        with Image.open(folder/'0.png') as image:
            r,g,b=np.asarray(image,dtype=np.int16)[360:].transpose(2,0,1)
            check(((g>r+10)&(g>b+10)).mean()>.5, f'Missing grass at reset: {folder}')
        item = {'chicken':'chicken','pig':'porkchop'}[lane]
        check(d['item']==item and d['rows'][0]['meat']==0 and d['quantity']==d['meat'],folder)
        ok = d['quantity']>0
    elif lane in ('cow','sheep','pickup'):
        ok = d['meat']>0
    elif lane=='wood':
        ok = d['log']>0
    elif lane=='wade':
        check(abs(d['start'][1]-62)<.02 and d['rows'][0]['air']==300,folder)
        ok = d['end'][2]>3.35 and 63<=d['end'][1]<63.02
    else:
        ok = d['end'][2]>=2.4 and (lane.startswith('canopy') or d['end'][1]>=65)
    check(ok==d['passed'],folder)
    rows = d['rows']
    out = {k:d[k] for k in ('lane','version','passed','elapsed','meat','log','min_y','min_life','min_air','phase')}
    out.update(attack_orders=sum(r['macro']=='attack' for r in rows),
               jump_orders=sum(r['jump'] for r in rows))
    output.append(out)
    markers = {}
    for row in rows:
        if row['phase']=='route_scan':
            markers.setdefault('首次脱困找路',row['t'])
        if row.get('target'):
            markers.setdefault('首次发现目标',row['t'])
        if row['macro']=='attack':
            markers.setdefault('首次攻击',row['t'])
    if d['meat']>0:
        markers['肉入包'] = d['elapsed']
    return dict(out, directory=str(folder.relative_to(BASE)), start=d['start'], markers=markers,
                frames=timeline(folder,rows,d['elapsed'],True,verify))


def has_marker(folder):
    """Use the same visible wool criterion as h5_course.Marker, independent of the action."""
    import numpy as np
    from PIL import Image
    with Image.open(folder/'0.png') as image:
        r,g,b=np.asarray(image,dtype=np.int16).transpose(2,0,1)
    return ((r>g+33)&(b>g+28)&(r>70)&(b>70)).sum()>=100


def write_table(name, rows):
    if rows:
        with (BASE/name).open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def report(day, course, ablation, timing, partial=False, verify=False, timing_course=None):
    days, courses = [], []
    data = {}
    dp, cp = check_plan(day), check_plan(course)
    arms = list(cp['versions'])
    if timing_course is not None:
        tp = check_plan(timing_course)
        check(tp['versions']==['N1.1+B'] and tp['seed']==cp['seed'] and
              tp['lanes']==cp['lanes'],timing_course)
        arms.extend(tp['versions'])
    plans = [(day, dp)]
    for path in (ablation,timing):
        if not partial or (path/'plan.json').exists():
            plans.append((path,check_plan(path)))
    episodes = [(seed,v,root) for root,p in plans for v,seed in p['episodes']]
    episodes.sort(key=lambda item: (item[0]!=dp['episodes'][0][1],item[0],
                                    ['guard','N1','N1+B','N1.1+B'].index(item[1])))
    starts = {}
    for seed,v,root in episodes:
        folder = root/f'{v}_{seed}'
        if partial and not (folder/'result.json').exists():
            continue
        result = day_result(folder,v,seed,days,verify)
        data[folder.name] = result
    counts = Counter((d['seed'],tuple(d['start'])) for d in days)
    for d in days:
        # MineRL can change player placement on a fresh reset with the same seed.
        d['same_start'] = counts[d['seed'],tuple(d['start'])]>1
        data[f"{d['version']}_{d['seed']}"]['same_start'] = d['same_start']
    lanes = dict(cp['lanes'])
    supplements = {}
    if course==BASE/'course_v1':
        for lane in ('chicken','pig'):
            path = BASE/('hunt_pig_ready' if lane=='pig' else 'hunt_chicken')
            if lane not in lanes and (path/'plan.json').exists():
                plan = check_plan(path)
                check(plan['versions']==arms and plan['seed']==cp['seed'] and
                      plan['lanes']=={lane:400},path)
                lanes.update(plan['lanes'])
                supplements[lane] = path
    for lane,limit in lanes.items():
        root = supplements.get(lane,course)
        if lane=='wade' and any((course/f'wade_{v}/result.json').exists() and
              abs(read(course/f'wade_{v}/result.json')['start'][1]-62)>=.02 for v in cp['versions']):
            print('Excluded invalid water depth for all arms. Using fixed floor rerun.')
            root = BASE/'wade_fixed'
            if partial and not (root/'plan.json').exists():
                continue
            fixed = check_plan(root)
            check(fixed['seed']==cp['seed'] and fixed['versions']==cp['versions'] and
                  fixed['lanes']=={'wade':limit},root)
        for v in arms:
            folder = (root if lane in supplements or v in cp['versions'] else timing_course)/f'{lane}_{v}'
            if partial and not (folder/'result.json').exists():
                continue
            if lane.startswith(('step','canopy')) and not has_marker(folder):
                check(folder==BASE/'course_timing/step_N1.1+B',folder)
                print('Excluded sky-only initial observation. Using marker-checked rerun.')
                folder = BASE/'step_ready'/folder.name
                if partial and not (folder/'result.json').exists():
                    continue
                fixed = check_plan(folder.parent)
                check(fixed['seed']==cp['seed'] and fixed['versions']==[v] and
                      fixed['lanes']=={lane:limit} and has_marker(folder),folder)
            result = course_result(folder,v,lane,limit,courses,verify)
            check(result['start']==starts.setdefault(lane,result['start']),folder)
            data[folder.name] = result
    # Only replace the visible page once all completed runs pass the checks.
    page = Path(__file__).with_name('navigation_view.html').read_text()
    payload = dict(day=[[v,seed] for seed,v,_ in episodes],
                   arms=arms,lanes=list(lanes),trials=data)
    encoded = json.dumps(payload,separators=(',',':')).replace('<',r'\u003c')
    tmp = BASE/'index.tmp'
    tmp.write_text(page.replace('/*DATA*/',encoded))
    write_table('day.csv',days)
    write_table('course.csv',courses)
    tmp.replace(BASE/'index.html')
    print(len(days),'days,',len(courses),'trials,',sum(len(r['frames']) for r in data.values()),'frames')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--day',default='day_v1')
    p.add_argument('--course',default='course_v1')
    p.add_argument('--ablation',default='ablation_v1')
    p.add_argument('--timing',default='timing_v1')
    p.add_argument('--timing-course',help='companion fixed scenes with --timing-only')
    p.add_argument('--partial',action='store_true',help='show finished cases only')
    p.add_argument('--verify',action='store_true',help='check PNG size and integrity')
    a=p.parse_args()
    extra = BASE/a.timing_course if a.timing_course else None
    if extra is None and a.course=='course_v1' and (BASE/'course_timing/plan.json').exists():
        extra = BASE/'course_timing'
    report(BASE/a.day,BASE/a.course,BASE/a.ablation,BASE/a.timing,a.partial,a.verify,extra)
