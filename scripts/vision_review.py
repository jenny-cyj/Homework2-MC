"""Offline replay review. Run from repository root with python -m scripts.vision_review."""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

P = Path('runs/route4/p0')
OUT = P.parent / 'b_review/vision_b18'


def read(path):
    with path.open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def write(name, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def episodes():
    for row in read(P/'day_generalization/episodes.csv'):
        yield 'day_guard', int(row['seed']), int(row['hunt']), int(row['site'])
    yield 'day_terrain', 193503, 512, 512
    for v in ('day_terrain', 'day_dry'):
        yield v, 193603, 2000, 5100
    for v in ('hunt', 'eat', 'hunt_guard'):
        for path in sorted((P/('control_'+v)).glob('*_820[5-8].trace')):
            yield v, int(path.stem[-4:]), 0, 7200


def extract():
    rows = []
    for v, seed, start, end in episodes():
        base = P/('control_'+v)
        path = next(base.glob('*_'+str(seed)+'.trace'))
        actions = {a[0]: a[1:] for a in json.loads(path.read_text())}
        with np.load(base/'replays'/(path.stem+'.npz')) as data:
            states = json.loads(str(data['meta']))['trace']
            frames = data['frames']
        assert len(states) == len(frames)
        for i, (s, frame) in enumerate(zip(states, frames)):
            t = int(s['ticks'])
            action, phase, target = actions.get(t, ('', '', None))
            if seed < 10000:
                if not (target or phase in ('strike','collect','reacquire','pursue','close_in','track')
                        or t % 240 == 0):
                    continue
                task = 'prey'
            elif t < start:
                if seed not in (193503, 193509):
                    continue
                task = 'trunk'
            elif t <= end + 240:
                task = 'prey' if t < end else 'site'
            else:
                continue
            file = f'{v}_{seed}_{t}.png'
            Image.fromarray(frame).save(OUT/'rgb'/file, compress_level=1)
            rows.append(dict(version=v,seed=seed,tick=t,frame=i,file=file,task=task,
                             **{k:s[k] for k in 'x y z yaw pitch life log meat'.split()},
                             action=action,phase=phase,trace_target=json.dumps(target)))
        del frames
    write('frames.csv', rows)


def init_worker():
    global detectors, guarded
    from mc_rl.day_vision import DayVision
    from mc_rl.prey_guard import GuardedPrey
    detectors = {k:DayVision('weights/'+k+'.torchscript') for k in ('prey','trunk')}
    class Recorded:
        def candidates(self, pov, threshold):
            self.raw = detectors['prey'].candidates(pov, threshold)
            return self.raw
    guarded = GuardedPrey(Recorded())


def infer():
    from multiprocessing import Pool
    rows = read(OUT/'frames.csv')
    with Pool(5, initializer=init_worker) as pool:
        write('detections.csv', pool.map(detect, rows, chunksize=8))


def detect(r):
    k = r['task']
    img = Image.open(OUT/'rgb'/r['file'])
    pov = np.asarray(img)
    if k == 'prey':
        kept = guarded.candidates(pov, .16)
        boxes = guarded.detector.raw
    else:
        boxes = kept = detectors[k].candidates(pov, .10) if k == 'trunk' else []
    r.update(offline_raw=json.dumps(boxes),offline_kept=json.dumps(kept),
             raw=len(boxes),kept=len(kept))
    draw = ImageDraw.Draw(img)
    for box in boxes:
        x,y,w,h,c = box
        x0,y0 = (x-w/2)*512,(y-h/2)*512
        color = 'lime' if box in kept else 'red'
        draw.rectangle((x0,y0,x0+w*512,y0+h*512), outline=color,width=2)
        draw.text((x0,max(12,y0-12)),f'{c:.2f}',fill=color,stroke_width=1,stroke_fill='black')
    draw.line((250,256,262,256),'cyan')
    draw.line((256,250,256,262),'cyan')
    draw.text((4,2),f"offline {r['file']} {k} {r['action']}",fill='white',stroke_width=1,stroke_fill='black')
    img.save(OUT/'boxes'/r['file'],compress_level=1)
    return r


HAZARDS = ('water', 'lava', 'drop', 'cave')


def score(pairs):
    counts = dict(tp=0, fp=0, fn=0, tn=0, unknown=0)
    for truth, alarm in pairs:
        if truth == '?':
            counts['unknown'] += 1
        else:
            counts[('tn', 'fp', 'fn', 'tp')[2*int(truth)+int(alarm)]] += 1
    tp, fp, fn, tn, _ = counts.values()

    def rate(num, den):
        return round(num/den, 4) if den else 'NA'
    return dict(**counts, accuracy=rate(tp+tn, tp+fp+fn+tn), fpr=rate(fp, fp+tn),
                fnr=rate(fn, tp+fn), precision=rate(tp, tp+fp), recall=rate(tp, tp+fn))


def rules(pov, y, pitch, stage):
    from mc_rl.day_safety import GroundView
    from mc_rl.forager import water_ahead
    from mc_rl.woodland_v2 import exposed_drop

    view = GroundView(pov)
    water = water_ahead(pov)
    drop = exposed_drop(pov)
    if stage == 'move':
        if abs(pitch) > 12:
            raise ValueError('Not level')
        danger = view.danger(pov, dict(y=y, pitch=pitch))
        return dict(guard=(water, False, not water and y >= 76 and drop, False),
                    safety=(danger=='water', danger=='lava', danger=='ledge', False),
                    texture=(None, None, drop, None))
    if stage != 'dig' or pitch < 55:
        raise ValueError('Not a downward view')
    return dict(guard=(water, False, False, False),
                mask=(view.wet_site(y), view.lava(), False, False))


def key(row):
    return row['version'], row['seed'], row['tick']


def terrain(index):
    events = []
    for label in read(Path('annotations/route4_terrain.csv')):
        r = index[key(label)]
        stage = label['stage']
        pov = np.asarray(Image.open(OUT/'rgb'/r['file']))
        for rule, flags in rules(pov, float(r['y']), float(r['pitch']), stage).items():
            for i, alarm in enumerate(flags):
                if alarm is None:
                    continue
                fields = {k:r[k] for k in ('frame','file','x','y','z','yaw','pitch','action','phase')}
                events.append(dict(**label, **fields, rule=rule, hazard=HAZARDS[i],
                                   visible=label['visible_water_lava_drop_cave'][i],
                                   truth=label['risk_water_lava_drop_cave'][i], alarm=int(alarm)))
    write('encounters.csv', events)
    stats = []
    groups = {'first':['first'], 'extra':['extra'], 'review':['first','extra'],
              'site':['site'], 'rare':['rare'], 'probe':['probe']}
    for name, samples in groups.items():
        subset = [e for e in events if e['sample'] in samples]
        for stage, rule, hazard in sorted({(e['stage'],e['rule'],e['hazard']) for e in subset}):
            cases = [e for e in subset if (e['stage'],e['rule'],e['hazard'])==(stage,rule,hazard)]
            stats.append(dict(group=name,stage=stage,rule=rule,hazard=hazard,
                              maps=len({e['seed'] for e in cases}), n=len(cases),
                              **score((e['truth'],e['alarm']) for e in cases)))
    # Attribute an event only if its original path is recoverable. Earlier
    # ledge turns on 193502 precede a fall in a different direction.
    event_rows = []
    timing = read(Path('annotations/route4_timing.csv'))
    status = {(*key(t), t['hazard']):t for t in timing}
    for hazard in HAZARDS:
        cases = [e for e in events if e['rule']=='guard' and e['hazard']==hazard
                 and e['sample'] in ('first','extra')]
        covered = set()
        for e in cases:
            result = dict(e)
            info = status.get((*key(e), hazard), {})
            if hazard == 'drop' and info.get('timing')=='unknown':
                result.update(truth='?', alarm=1, notes=info['notes'])
                covered.add(e['seed'])
            event_rows.append(result)
        if hazard == 'drop':
            for row in read(OUT/'ledges.csv'):
                if row['seed'] in covered:
                    continue
                covered.add(row['seed'])
                event_rows.append(dict(row,version='day_guard',stage='move',hazard=hazard,
                                       alarm=1,notes='同图连续绕行一次计入未知，详见 ledges.csv'))
        pairs = [(e['truth'],e['alarm']) for e in event_rows if e['hazard']==hazard]
        stats.append(dict(group='event',stage='move',rule='guard',hazard=hazard,
                          maps=len({e['seed'] for e in cases}),n=len(pairs),**score(pairs)))
    write('metrics.csv', stats)
    write('events.csv', [{k:e[k] for k in ('version','seed','tick','hazard','truth','alarm','notes')}
                         for e in event_rows])
    positives = [e for e in events if e['rule']=='guard' and e['truth']=='1']
    assert len(positives) == len(status)
    write('timing.csv', [dict(status[(*key(e), e['hazard'])],stage=e['stage'],
                              file=e['file'],sample=e['sample'],guard_alarm=e['alarm'])
                         for e in positives])


def summarize(index):
    from collections import Counter
    from mc_rl.forager import water_ahead

    labels = read(Path('annotations/route4_visual_cases.csv'))
    write('cases.csv', [dict(index[key(l)],kind=l['kind'],review=l['review']) for l in labels])
    studies = {name:read(P/name/'episodes.csv') for name in
               ('day_generalization','terrain_study','hunt_study','eat_study')}
    summaries, banks, actions, ledges = [], [], [], []
    for v, seed, start, end in episodes():
        folder = P/('control_'+v)
        path = next(folder.glob('*_'+str(seed)+'.trace'))
        trace = json.loads(path.read_text())
        game = json.loads(path.with_suffix('.json').read_text())
        states = {}
        if path.with_suffix('.states').exists():
            states = {int(s['ticks']):s for s in json.loads(path.with_suffix('.states').read_text())}
        study = ('day_generalization' if v=='day_guard' else 'terrain_study' if v.startswith('day')
                 else 'eat_study' if v=='eat' else 'hunt_study')
        row = next((a for a in studies[study] if int(a['seed'])==seed and
                    a.get('model', 'control_'+v)=='control_'+v), {})
        local = {int(t):r for (ver,s,t),r in index.items() if (ver,s)==(v,str(seed))}
        bank = [t for t,m,p,b in trace if p=='bank']
        for j,(t,m,p,b) in enumerate(trace):
            frame = local.get(t, {})
            if p in ('bank','ledge') or m in ('attack','chop','dig_down') or p in ('settle','track','pursue','collect'):
                actions.append(dict(version=v,seed=seed,tick=t,action=m,phase=p,trace_target=json.dumps(b),
                                    file=frame.get('file',''),offline_kept=frame.get('offline_kept','')))
            if p=='ledge' and v=='day_guard' and start<=t<end:
                s = states[t]
                ledges.append(dict(seed=seed,tick=t,file=frame.get('file',''),action=m,
                                   x=s['x'],y=s['y'],z=s['z'],yaw=s['yaw'],
                                   next_action=trace[j+1][1],truth='?',
                                   note='前方树叶遮挡落差' if frame else '缺决策原帧'))
            if p=='bank' and v=='day_guard':
                s = states[t]
                nxt = trace[j+1]
                resume = next((x[0] for x in trace[j+1:] if x[0]<end and
                               x[1] in ('forward','forward_jump') and x[2]!='relocate'), '')
                banks.append(dict(next_tick=nxt[0],next_action=nxt[1],
                                  reverse=int(nxt[1]=='turn_left_big'),resume_move=resume,
                                  hp_delta=states[nxt[0]]['life']-s['life'],seed=seed,tick=t,y=s['y'],pitch=s['pitch'],action=m,
                                  file=frame.get('file',''),cause='water' if s['y']<76 else 'unknown',
                                  water_recomputed=int(water_ahead(np.asarray(Image.open(
                                      OUT/'rgb'/frame['file'])))) if frame else 'NA'))
        dig = next((t for t,m,p,b in trace if m=='dig_down'),None)
        pos = [states[dig][k] for k in 'xyz'] if dig in states else []
        fields = {k:row.get(k,'') for k in ('spawn_x','spawn_y','spawn_z','log3_tick','tools',
                  'stop_reason','meat_tick','food_window','meals','seal','ticks','completed','cause')}
        if seed < 10000:
            fields.update(zip(('spawn_x','spawn_y','spawn_z'),game['start']))
            fields.update(ticks=game['survival_steps'],cause=game.get('death_cause'),
                          meat_tick=game['milestones'].get('meat1',''),meals=row.get('ate',''))
        for task in sorted({r['task'] for r in local.values()} - {'site'}):
            frames = [r for r in local.values() if r['task']==task]
            counts = Counter(l['kind'] for l in labels if int(l['seed'])==seed and l['version']==v
                             and local[int(l['tick'])]['task']==task)
            summaries.append(dict(version=v,seed=seed,task=task,frames=len(frames),
                                    raw=sum(int(r['raw']) for r in frames),
                                    kept=sum(int(r['kept']) for r in frames),
                                    reviewed_fp=counts['fp'],reviewed_miss=counts['miss'],
                                    bank_ticks=json.dumps(bank), attacks=sum(m=='attack' for _,m,*_ in trace),
                                    meat=row.get('meat',row.get('gained',game['collected'].get('meat',0))),dig_xyz=json.dumps(pos),**fields))
    write('maps.csv', summaries)
    write('banks.csv', banks)
    write('ledges.csv', ledges)
    write('actions.csv', actions)


def gallery():
    from html import escape
    page = ["""<!doctype html><meta charset="utf-8"><title>路线四视觉复查</title>
    <style>body{background:#15212a;color:#eee;font:16px/1.5 sans-serif;margin:3%}
    section{display:grid;gap:16px;grid-template-columns:repeat(auto-fit,minmax(305px,1fr))}
    article{background:#223440;padding:12px}img{width:100%}a{color:#8ce5dc}</style>
    <h1>路线四 · B 组视觉复查</h1>点击画面查看原始 RGB。绿框保留，红框被毛色规则过滤，青色十字为画面中心。均为离线重算。
    <p><a href="maps.csv">逐图</a>　<a href="cases.csv">逐帧</a>　<a href="metrics.csv">地形指标</a>　<a href="timing.csv">预警时机</a></p>"""]
    for title, rows, folder in [('目标与动作',read(OUT/'cases.csv'),'boxes'),
                                ('路径风险',read(Path('annotations/route4_terrain.csv')),'rgb')]:
        page.append(f'<h2>{title}</h2><section>')
        for r in rows:
            v,s,t = key(r)
            name = f'{v}_{s}_{t}.png'
            note = escape(r.get('review') or r['notes'])
            action = r.get('action') or r.get('stage')
            page.append(f'<article><a href="rgb/{name}"><img loading="lazy" src="{folder}/{name}"></a>'
                        f'<br>{v} · {s} · {t} · {action}<br>{note}</article>')
        page.append('</section>')
    (OUT/'index.html').write_text(''.join(page),encoding='utf-8')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--tables-only', action='store_true')
    if not parser.parse_args().tables_only:
        for folder in ('rgb','boxes'):
            (OUT/folder).mkdir(exist_ok=True,parents=True)
        extract()
        infer()
    data = read(OUT/'detections.csv')
    index = {key(r):r for r in data}
    assert len(index)==len(data)
    summarize(index)
    terrain(index)
    gallery()
