"""Offline path audit on known route-four maps. Run python -m scripts.terrain_diagnosis."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

BASE = Path('runs/route4/p0')
OUT = BASE.parent / 'b_review/terrain_b18'
LABELS = Path('annotations/route4_paths.csv')
MOVES = ('forward', 'forward_jump')
VETO = ('bank', 'bypass', 'ledge')
CLASSES = ('water', 'lava', 'drop', 'cave', 'obstacle', 'ordinary')


def save(name, rows):
    with (OUT/name).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with path.open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def distance(a, b):
    return math.hypot(a['x']-b['x'], a['z']-b['z'])


def timeline(version, seed):
    folder = BASE/('control_day_'+version)
    tag = f'survive_day_{seed}'
    return json.loads((folder/(tag+'.states')).read_text()), folder/'replays'/(tag+'.npz')


def select(states, available):
    """First available level move in each 400-tick interval, >=6 blocks from earlier sites."""
    bins, points, result = set(), [], {}
    start = next((s['ticks'] for s,a in zip(states, states[1:]) if a['stage']=='hunt'), None)
    if start is None:
        return {}
    for s,a in zip(states,states[1:]):
        t = int(s['ticks'])
        if t not in available or a['stage']!='hunt' or abs(s['pitch'])>12:
            continue
        if a['macro'] not in MOVES and a['phase'] not in VETO:
            continue
        bucket = int((t-start)//400)
        if bucket not in bins and all(distance(s,p)>=6 for p in points):
            result[t]='interval'
            bins.add(bucket)
            points.append(s)
    return result


def extract():
    (OUT/'rgb').mkdir(parents=True,exist_ok=True)
    rows = []
    for version in ('guard','terrain','dry','grace'):
        for path in sorted((BASE/('control_day_'+version)).glob('survive_day_193[56]??.states')):
            seed = int(path.stem[-6:])
            states, replay = timeline(version, seed)
            with np.load(replay) as z:
                shots = json.loads(str(z['meta']))['trace']
                photos = z['frames']
            assert len(shots)==len(photos)
            available = {int(r['ticks']):j for j,r in enumerate(shots)}
            sampling = select(states, available)
            first_dig = next((s['ticks'] for s,a in zip(states, states[1:]) if a['macro']=='dig_down'), math.inf)
            for i,(s,a) in enumerate(zip(states, states[1:])):
                t = int(s['ticks'])
                if t not in available or t>first_dig:
                    continue
                j = available[t]
                assert all(abs(s[k]-shots[j][k])<.001 for k in ('x','y','z','pitch','yaw'))
                file = f'{version}_{seed}_{t}.png'
                Image.fromarray(photos[j]).save(OUT/'rgb'/file,compress_level=1)
                rows.append(dict(file=file,version=version,seed=seed,tick=t,frame=j,index=i,
                                 sample=sampling.get(t,''),stage=a['stage'],phase=a['phase'],
                                 action=a['macro'],**{k:s[k] for k in 'x y z pitch yaw sky light life air'.split()},
                                 moved=round(distance(s,a),2),dy=round(a['y']-s['y'],2)))
            del photos
            print(version,seed,len(sampling),flush=True)
    save('frames.csv',rows)


def falls():
    """Hard examples on densely recorded skill maps, selected only by height change."""
    rows = []
    for path in sorted(BASE.glob('control_*/replays/*_820[5-8].npz')):
        version = path.parent.parent.name[8:]
        if version not in ('eat','hunt','hunt_guard'):
            continue
        with np.load(path) as z:
            shots = json.loads(str(z['meta']))['trace']
            photos = z['frames']
        last = -200
        for i,s in enumerate(shots[:-2]):
            end = shots[i+2]
            t = int(s['ticks'])
            if t-last<120 or end['ticks']-t!=16 or s['y']-end['y']<4:
                continue
            last = t
            for j in range(max(i-3,0),min(i+4,len(shots)-1)):
                r = shots[j]
                file = f"{version}_{path.stem[-4:]}_{int(r['ticks'])}.png"
                Image.fromarray(photos[j]).save(OUT/'rgb'/file,compress_level=1)
                rows.append(dict(file=file,version=version,seed=path.stem[-4:],event=t,
                                 tick=int(r['ticks']),action=shots[j+1]['macro'],frame=j,
                                 **{k:r[k] for k in 'x y z yaw pitch sky light life'.split()}))
        del photos
    save('falls.csv',rows)


def high_ground():
    """Matched control candidates. Stable 24-tick movement above Y=76, not an alarm filter."""
    rows = []
    for path in sorted(BASE.glob('control_*/replays/*_820[5-8].npz')):
        version = path.parent.parent.name[8:]
        if version not in ('eat','hunt','hunt_guard'):
            continue
        with np.load(path) as z:
            shots = json.loads(str(z['meta']))['trace']
            indices = []
            for i,s in enumerate(shots[:-3]):
                seq = shots[i+1:i+4]
                if (abs(s['pitch'])>10 or s['y']<76 or seq[-1]['ticks']-s['ticks'] != 24
                        or not all(a['macro'] in MOVES for a in seq)
                        or max(abs(s['y']-a['y']) for a in seq)>2 or distance(s,seq[-1])<2
                        or any(distance(shots[j],s)<8 for j in indices)):
                    continue
                indices.append(i)
            if not indices:
                continue
            photos = z['frames']
        for j in indices:
            r = shots[j]
            file = f"{version}_{path.stem[-4:]}_{int(r['ticks'])}.png"
            Image.fromarray(photos[j]).save(OUT/'rgb'/file,compress_level=1)
            rows.append(dict(file=file,version=version,seed=path.stem[-4:],
                             tick=int(r['ticks']),action=shots[j+1]['macro'],frame=j,
                             **{k:r[k] for k in 'x y z yaw pitch sky light life'.split()}))
        del photos
    save('high.csv', rows)


def predictions(row):
    """Probe the two sets of visual checks, without executing either controller."""
    from mc_rl.day_safety import GroundView
    from mc_rl.forager import water_ahead
    from mc_rl.woodland_v2 import exposed_drop
    with Image.open(OUT/'rgb'/row['file']) as image:
        pov = np.asarray(image)
    y, pitch = float(row['y']), float(row['pitch'])
    view = GroundView(pov)
    water = water_ahead(pov)
    texture = exposed_drop(pov)
    if row.get('action') == 'dig_down':
        return dict(guard='water' if water else 'pass',
                    candidate='water' if view.wet_site(y) else 'pass', turn='', texture='')
    guard = 'pass'
    if abs(pitch)<=12:
        if water:
            guard='water'
        elif y>=76 and texture:
            guard='drop'
    danger = view.danger(pov,dict(y=y,pitch=pitch))
    return dict(guard=guard,candidate='drop' if danger=='ledge' else danger or 'pass',
                turn='L' if view.turn()=='turn_left_big' else 'R',texture=int(texture))


def path_label(label):
    flags = [label[c] for c in CLASSES[:-1]]
    return '0' if '1' in flags else '?' if '?' in flags else '1'


def heading(a,b):
    return abs((a['yaw']-b['yaw']+180)%360-180)


def rebound(s,a,b,c):
    return (a['phase']=='bank' and b['phase']=='steer' and c['phase']=='bank'
            and heading(s,b)<3)


def controls(states, i):
    s = states[i]
    after = states[i+1:i+4]
    window = []
    for x in states[i+1:]:
        if x['ticks']>s['ticks']+160 or x['stage']!='hunt':
            break
        window.append(x)
    def delay(condition):
        return next((int(x['ticks']-s['ticks']) for x in window if condition(x)), '')
    return dict(reverse=int(len(after)==3 and rebound(s,*after)),
                undo=int(len(after)>=2 and after[0]['macro']=='turn_right_big'
                         and after[1]['macro']=='turn_left_big'),
                move_delay=delay(lambda x:x['macro'] in MOVES),
                away_delay=delay(lambda x:distance(x,s)>=2),
                detour_delay=delay(lambda x:x['phase']=='detour'),
                hp_loss=round(s['life']-min(x['life'] for x in [s]+window),2))


def audit_actions(frames):
    from itertools import groupby
    summaries, signals, evidence = [], [], {}
    for (v,seed),rows in groupby(frames,lambda r:(r['version'],r['seed'])):
        states,_=timeline(v,seed)
        by_tick={int(r['tick']): r for r in rows}
        counts = dict(bank=0,bypass=0,ledge=0,detour=0,exact_bank=0,undo=0,reverse=0)
        for i,(s,a) in enumerate(zip(states,states[1:])):
            if a['stage']!='hunt':
                continue
            entry = by_tick.get(int(s['ticks']))
            phase = a['phase']
            if not entry and phase not in (*VETO,'detour'):
                continue
            result = controls(states,i)
            if entry:
                evidence[entry['file']]=result
            if phase not in (*VETO,'detour'):
                continue
            counts[phase]+=1
            if phase=='bank':
                counts['exact_bank']+=int(bool(entry))
                counts['undo']+=result['undo']
                counts['reverse']+=result['reverse']
            signals.append(dict(version=v,seed=seed,tick=int(s['ticks']),phase=phase,action=a['macro'],
                                file=entry['file'] if entry else '',x=s['x'],y=s['y'],z=s['z'],
                                yaw=s['yaw'],pitch=s['pitch'],**result))
        summaries.append(dict(version=v,seed=seed,**counts))
    save('signals.csv', signals)
    save('control.csv', summaries)
    return evidence


def metrics(cases):
    from scripts.vision_review import score
    results=[]
    for group in ('interval','guard12','guard4','other','stress','dig','dig_extra','fall','high'):
        subset=[r for r in cases if r['sample']==group]
        if group in ('guard12','guard4','other'):
            subset=[r for r in cases if r['sample']=='interval' and r['stratum']==group]
        kinds = ('water',) if group.startswith('dig') else ('drop',) if group in ('fall','high') else CLASSES
        for hazard in kinds:
            for method in ('guard','candidate','texture'):
                if method=='texture' and hazard!='drop':
                    continue
                def flag(r):
                    if method=='texture':
                        return r[method]
                    return int(r[method]==('pass' if hazard=='ordinary' else hazard))
                results.append(dict(group=group,rule=method,hazard=hazard,n=len(subset),
                                    maps=len({r['seed'] for r in subset}),
                                    **score((r[hazard],flag(r)) for r in subset)))
    save('metrics.csv',results)


def approach(seq, ref):
    # Other yaw angles and later turns cannot demonstrate timely forward detection.
    return [r for r in seq if int(r['tick']) <= int(ref['tick'])
            and r['action'] in (*MOVES, 'sprint_jump')
            and abs((float(r['yaw'])-float(ref['yaw'])+180)%360-180)<3]


def audit_falls(falls,labels):
    """The central tick starts a 16-tick decline. Earlier warnings and late hits are separate."""
    from itertools import groupby
    timelines, events = [], []
    for _,group in groupby(falls,lambda r:(r['version'],r['seed'],r['event'])):
        seq = [dict(r,**predictions(r)) for r in group]
        timelines.extend(seq)
        ref, = [r for r in seq if r['file'] in labels and labels[r['file']]['sample']=='fall']
        start = int(ref['event'])
        event = dict(file=ref['file'],t=int(ref['tick']),window_start=start,
                     end=start+16,loss=float(seq[0]['life'])-min(float(r['life']) for r in seq))
        prior = approach(seq, ref)
        assert ref in prior
        for method in ('guard','candidate','texture'):
            event[method+'_in_approach']=int(any(
                r[method]==('drop' if method!='texture' else 1) for r in prior))
            event[method+'_any_stop']=int(any(r[method]!='pass' for r in prior)) if method!='texture' else ''
            hits = [int(r['tick']) for r in seq if r[method]==('drop' if method!='texture' else 1)]
            event[method+'_first']=min(hits,default='')
            event[method+'_timing']=('approach' if event[method+'_in_approach'] else
                'other_view_or_later' if hits else 'none')
        events.append(event)
    save('fall_windows.csv',timelines)
    save('fall_events.csv',events)


def cave_checks():
    """Synthetic state sequences exercise the actual retirement branch, never score as RGB."""
    from unittest.mock import Mock
    from mc_rl.day_guard import GuardedDayController
    from mc_rl.mock_env import MockSurviveEnv
    from mc_rl.features import EpisodeMemory, snapshot
    env = MockSurviveEnv(privileged=False)
    try:
        obs = env.reset()
        memory = EpisodeMemory()
        memory.observe(snapshot(obs))
        base = snapshot(obs, memory)
    finally:
        env.close()
    results = []
    detector = Mock()
    detector.candidates.return_value = [[.5,.5,.3,.3,.95]]
    for scene,delta,lights in [('shade',0,[0]*6),('shallow',-7,[0]*6),
                               ('bright_drop',-9,[12]*6),('dark_drop',-8,[4]*6),
                               ('interrupted',-9,[0,0,0,0,8,0,0,0,0,0])]:
        agent = GuardedDayController(detector,detector)
        agent.hunting = True
        for i,light in enumerate([15]+lights):
            s = dict(base, ticks=i*8, y=76+(delta if i else 0), sky=int(i==0), light=light)
            action = agent.choose({'pov':np.zeros((512,512,3),np.uint8)},s)
            results.append(dict(synthetic_case=scene,decision=i,y=s['y'],sky=s['sky'],light=light,
                                dark_steps=agent.dark_steps,action=action,reason=agent.risk_reason))
            if agent.retired:
                break
    return results


def summarize_maps(cases):
    from collections import defaultdict
    from scripts.vision_review import score
    groups = defaultdict(list)
    for r in cases:
        groups[(r['sample'],r['version'],r['seed'])].append(r)
    summary=[]
    for (sample,version,seed),rows in sorted(groups.items()):
        for hazard in CLASSES:
            if (sample in ('fall','high') and hazard!='drop' or
                    sample.startswith('dig') and hazard!='water' or sample=='context'):
                continue
            for method in ('guard','candidate'):
                label = 'pass' if hazard=='ordinary' else hazard
                pairs = [(r[hazard],r[method]==label) for r in rows]
                summary.append(dict(sample=sample,version=version,seed=seed,hazard=hazard,
                                    rule=method,n=len(rows),**score(pairs)))
    save('map_metrics.csv',summary)


def tables():
    frames = read(OUT/'frames.csv')
    falls = read(OUT/'falls.csv')
    high = read(OUT/'high.csv')
    data = {r['file']:r for r in frames+falls+high}
    labels = read(LABELS)
    keyed = {r['file']:r for r in labels}
    assert len(labels)==len(keyed)
    assert {r['file'] for r in frames if r['sample']}=={
        r['file'] for r in labels if r['sample']=='interval'}
    controls_by_file = audit_actions(frames)
    cases=[]
    for label in labels:
        src=data[label['file']]
        fields = {k:src.get(k,'') for k in ('version','seed','tick','frame','stage','phase','action',
                                            'x','y','z','yaw','pitch','sky','light','life','moved')}
        group = ('guard12' if int(src['seed'])<193600 else 'guard4') if src['version']=='guard' else 'other'
        extra = controls_by_file.get(src['file'],{})
        actual = {k:extra.get(k,'') for k in ('reverse','undo','move_delay','away_delay','detour_delay','hp_loss')}
        cases.append(dict(**label,ordinary=path_label(label),stratum=group,
                          **fields,**predictions(src),**actual))
    save('cases.csv',cases)
    metrics(cases)
    summarize_maps(cases)
    save('cave_synthetic.csv',cave_checks())
    audit_falls(falls,keyed)
    directions = []
    for r in cases:
        if r['phase'] not in ('bank','bypass') or r['sample']=='context':
            continue
        expected={'L':'R','R':'L'}.get(r['water_side'],'?')
        directions.append(dict(file=r['file'],risk=r['water'],water_side=r['water_side'],
                               less_water=expected,actual=r['action'],candidate_turn=r['turn'],
                               reverse=r['reverse'],away_delay=r['away_delay'],hp_loss=r['hp_loss'],
                               note=r['evidence']))
    save('directions.csv',directions)
    # First motion result is a diagnostic, not an independent RGB prediction.
    motion = [r for r in cases if r['sample']=='interval' and r['action'] in MOVES
              and (r['obstacle']=='1' or r['ordinary']=='1')]
    save('motion.csv', [dict(file=r['file'],obstacle=r['obstacle'],moved=r['moved'],
                            stalled=int(float(r['moved'])<.30),detour_delay=r['detour_delay'],
                            away_delay=r['away_delay'],note=r['evidence']) for r in motion])


def gallery():
    from html import escape
    page = ['''<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>路线四 · 地形复核</title>
<style>
body{background:#f4f6f0;color:#183429;max-width:1260px;margin:auto;padding:3%;font:16px/1.65 sans-serif}
section{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,275px),1fr));gap:18px}
article{padding:14px;background:white;border:1px solid #d8dfcf;border-radius:10px}
img{width:100%;border-radius:5px}a{color:#006353}small{color:#526653}nav{display:flex;flex-wrap:wrap;gap:16px}
</style><h1>路线四 · 地形复核</h1>
<p>点击图片查看原始画面。下方两种报警是对同一张图的离线判断。实际动作另列。放行只表示规则没有拦截。</p>
<nav><a href="metrics.csv">分类指标</a><a href="directions.csv">岸边方向</a>
<a href="fall_events.csv">跌落时机</a><a href="cases.csv">标注明细</a></nav>''']
    groups = {'fall':'快速下落','high':'高处稳定行走','stress':'定向复查','interval':'固定间隔抽样',
              'dig':'首次下挖','dig_extra':'下挖补充','context':'补充视角，不计独立样本'}
    output = {'water':'水面','lava':'岩浆','drop':'断坡','pass':'放行','blind':'视角盲区'}
    rows = read(OUT/'cases.csv')
    page.append('<nav>'+''.join(f'<a href="#{g}">{title}</a>' for g,title in groups.items())+'</nav>')
    for group,title in groups.items():
        page.append(f'<h2 id="{group}">{title}</h2><section>')
        for r in rows:
            if r['sample']!=group:
                continue
            f=escape(r['file'])
            page.append(f'''<article><a href="rgb/{f}"><img loading="lazy" width="300" height="300"
style="height:auto" src="rgb/{f}" alt="{escape(r['evidence'])}"></a>
<small>{r['version']} · {r['seed']} · 第 {r['tick']} 刻</small>
<br><b>{escape(r['evidence'])}</b><br>默认 {output[r['guard']]} ｜ 候选 {output[r['candidate']]}
<br>实际动作 {escape(r['action'])}</article>''')
        page.append('</section>')
    (OUT/'index.html').write_text(''.join(page)+'</html>',encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--tables-only',action='store_true',help='Reuse extracted lossless frames')
    if not parser.parse_args().tables_only:
        extract()
        falls()
        high_ground()
    tables()
    gallery()
