"""Paired offline checks of NavigationDay and two optional depth indicators."""
import argparse
import csv
import json
from pathlib import Path
import shutil
from time import perf_counter
from unittest.mock import patch
import warnings

import numpy as np
from PIL import Image

from mc_rl.day_navigation import NavigationDay, TURNS
from mc_rl.hunter import Hunter
from scripts.depth_infer import ROOT, BASE, SAMPLES, MODELS, digest, read, inputs
from scripts.terrain_diagnosis import approach


EYE, FOV = 1.62, 70
DROP, WALL = 3., 1.5
MOVES = ('forward', 'forward_jump', 'sprint_jump')
ARMS = ('v2',) + MODELS


def geometry(z, pitch, fov=FOV):
    """Assume axial depth in blocks. Invisible regions abstain, never imply a cliff."""
    if z.shape != (512,512) or not np.isfinite(z).all():
        raise ValueError('Bad depth map')
    p = np.deg2rad(pitch)
    q = ((np.arange(512)+.5)/256-1)*np.tan(np.deg2rad(fov/2))
    down = np.sin(p) + q*np.cos(p)
    front = np.cos(p) - q*np.sin(p)
    # Where would this ray hit a level floor? Restrict to the approaching path.
    floor = (down > 0) & (EYE*front >= 1.25*down) & (EYE*front <= 4*down)
    torso = (np.rad2deg(p+np.arctan(q)) >= -10) & (np.rad2deg(p+np.arctan(q)) <= 12)

    def score(rows, scale, percentile):
        crop = z[rows,215:297]
        valid = crop > 0
        if len(crop) < 8 or valid.mean() < .5:
            return None
        return float(np.percentile((crop*scale[rows,None])[valid],percentile))
    height = score(floor, down, 75)
    return (None if height is None else height-EYE), score(torso,front,50)


def v2(rgb, row):
    """Re-run the real hunting checks on one proposed stride, without memory."""
    proposal = row['action'] if row['action'] in MOVES else 'forward_jump'
    s = {key:float(row[key]) for key in ('x','y','z','yaw','pitch','sky','light','life')}
    s.update(ticks=int(row['tick']), air=300, food=20, meat=0, stuck=0, sealed=0,
             damage_recent=0, wooden_pickaxe=0, wooden_sword=0)
    agent = NavigationDay(None,None)
    agent.hunting = True

    def propose(self, pov, state):
        self.phase = 'explore'
        return proposal

    with patch.object(Hunter,'decide',propose), warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter('always')
        t = perf_counter()
        action = agent.choose({'pov':rgb},s)
        elapsed = (perf_counter()-t)*1000
    if agent.stage != 'hunt':
        raise ValueError('Not a normal hunting state: '+row['file'])
    if action in TURNS:
        reason = 'water' if agent.shore_log else 'lava' if agent.phase=='avoid_lava' else 'drop'
    elif action in ('look_down','look_level'):
        reason = agent.probe_log.get('reason',agent.phase)
    elif action == proposal:
        reason = 'pass'
    else:
        raise ValueError(action)
    return dict(proposal=proposal, v2_action=action, reason=reason,
                v2_warning=' | '.join(str(n.message) for n in notices),
                v2_ms=round(elapsed,3), probe=int(action.startswith('look_')))


def flags(r, model, drop=DROP, wall=WALL):
    """Depth adds a signal only. It cannot cancel the V2 water or lava checks."""
    d = r.get(model+'_depth')
    w = r.get(model+'_distance')
    ledge = r['reason']=='drop' or (d is not None and d >= drop)
    barrier = w is not None and w < wall
    alert = ledge or r['reason'] in ('water','lava')
    return dict(drop=int(ledge), wall=int(barrier), alert=int(alert),
                pause=int(alert or bool(r['probe'])), any_risk=int(alert or barrier))


def early(seq, ref, start):
    return [r for r in approach(seq,ref) if int(r['tick']) < start]


def safe_slope(row):
    return (row['sample']=='interval' and row['ordinary']=='1'
            and any(word in row['evidence'] for word in ('阶','坡')))


def save(path, rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect(root):
    meta = json.loads((root/'plan.json').read_text())
    names = inputs()
    if set(names)!=set(meta['images']):
        raise ValueError('Frame list changed')
    for name, expected in meta['source'].items():
        if digest(ROOT/name)!=expected:
            raise ValueError('Source changed: '+name)
    samples = read(SAMPLES/'cases.csv')
    windows = read(SAMPLES/'fall_windows.csv')
    raw = {r['file']:r for r in windows+samples}
    logs = {}
    for model in MODELS:
        timings = read(root/model/'timing.csv')
        if [r['file'] for r in timings]!=names:
            raise ValueError('Missing, duplicate or out-of-order outputs: '+model)
        logs[model] = {r['file']:r for r in timings}
    rows = {}
    for name in names:
        src = raw[name]
        keys = ('file','sample','version','seed','tick','action','yaw','pitch','x','y','z','sky','light','life',
                'water','lava','drop','obstacle','ordinary','evidence')
        row = {k:src.get(k,'') for k in keys}
        row['sample'] = row['sample'] or 'context_fall'
        row['safe_slope'] = int(safe_slope(row))
        image = SAMPLES/'rgb'/name
        if digest(image)!=meta['images'][name]:
            raise ValueError('Input changed: '+name)
        with Image.open(image) as im:
            rgb = np.array(im.convert('RGB'))
        if not rows:
            for _ in range(2):
                v2(rgb,row)
        if row['sample'] in ('interval','high','fall','context_fall'):
            row.update(v2(rgb,row))
        else:
            row.update(proposal='',v2_action='',reason='',v2_warning='',v2_ms=None,probe=None)
        for model in MODELS:
            log = logs[model][name]
            file = root/model/(Path(name).stem+'.npy')
            if digest(file)!=log['sha256']:
                raise ValueError('Prediction changed: '+name)
            z = np.load(file,allow_pickle=False)
            t = perf_counter()
            d, w = geometry(z,float(row['pitch']))
            row[model+'_post_ms'] = round(1000*(perf_counter()-t),3)
            row[model+'_ms'] = float(log['ms'])
            row[model+'_depth'], row[model+'_distance'] = d,w
            row[model+'_invalid'] = float((z<=0).mean())
        for model in ARMS:
            row.update({model+'_'+k:(v if row['reason'] else None)
                        for k,v in flags(row,model).items()})
        rows[name] = row
    return rows,windows


def events(rows,windows):
    """Match event windows by run, map and time. Only count aligned earlier strides."""
    result, groups = [], []
    for event in read(SAMPLES/'fall_events.csv'):
        ref = rows[event['file']]
        start = int(event['window_start'])
        seq = [rows[w['file']] for w in windows if w['version']==ref['version']
               and w['seed']==ref['seed'] and int(w['event'])==start]
        pre = early(seq,ref,start)
        if ref not in seq or not pre or ref['sample']!='fall':
            raise ValueError('Bad event: '+ref['file'])
        groups.append(pre)
        out = dict(file=ref['file'],seed=ref['seed'],tick=ref['tick'],start=start,
                   loss=float(event['loss']),before=' '.join(r['tick'] for r in pre),
                   note=ref['evidence'])
        for r in seq:
            if r.get('event'):
                raise ValueError('Overlapping windows')
            r['event'],r['early'] = ref['file'],int(r in pre)
        for arm in ARMS:
            for signal in ('drop','alert','pause','any_risk'):
                key = arm+'_'+signal
                out[key] = min((int(r['tick']) for r in pre if r[key]),default=None)
        result.append(out)
    for r in rows.values():
        r.setdefault('event','')
        r.setdefault('early',None)
    return result,groups


def confusion(rows, label, decision):
    known = [r for r in rows if r[label] in ('0','1')]
    tp, fp, fn, tn = [sum(int(r[label])==y and bool(decision(r))==b for r in known)
                      for y,b in ((1,1),(0,1),(1,0),(0,0))]
    def ratio(a,b):
        return round(a/b,5) if b else None
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,unknown=len(rows)-len(known),
                accuracy=ratio(tp+tn,len(known)),precision=ratio(tp,tp+fp),
                recall=ratio(tp,tp+fn),fpr=ratio(fp,fp+tn),fnr=ratio(fn,tp+fn))


def summaries(rows,groups):
    fixed = [r for r in rows if r['sample']=='interval']
    safe = [r for r in fixed if r['ordinary']=='1']
    slopes = [r for r in safe if r['safe_slope']]
    high = [r for r in rows if r['sample']=='high']
    ref = [r for r in rows if r['sample']=='fall']
    out, scores, sweep = [],[],[]
    for m in ARMS:
        for key, label in [('drop','drop'),('wall','obstacle')]:
            scores.append(dict(model=m,task=label,**confusion(fixed,label,lambda r:r[m+'_'+key])))
        for key in ('drop','alert','pause','any_risk'):
            def count(seq):
                return sum(r[m+'_'+key] for r in seq)
            out.append(dict(model=m,signal=key,early=sum(count(g)>0 for g in groups),
                            reference=count(ref),high=count(high),ordinary=count(safe),slope=count(slopes)))
        if m=='v2':
            continue
        for cutoff in (2.,3.,4.):
            def cliff(r):
                return flags(r,m,drop=cutoff)['drop']
            sweep.append(dict(model=m,task='drop',cutoff=cutoff,
                              early=sum(any(cliff(r) for r in g) for g in groups),
                              high=sum(map(cliff,high)),safe=sum(map(cliff,safe)),
                              slope=sum(map(cliff,slopes)),**confusion(fixed,'drop',cliff)))
        for cutoff in (1.,1.5,2.):
            def blocked(r):
                return flags(r,m,wall=cutoff)['wall']
            sweep.append(dict(model=m,task='obstacle',cutoff=cutoff,early=None,high=None,
                              safe=sum(map(blocked,safe)),slope=sum(map(blocked,slopes)),
                              **confusion(fixed,'obstacle',blocked)))
    return out,scores,sweep


def per_map(rows,falls):
    result = []
    for seed in sorted({r['seed'] for r in rows if r['sample'] in ('interval','high','fall')}):
        fixed = [r for r in rows if r['seed']==seed and r['sample']=='interval']
        high = [r for r in rows if r['seed']==seed and r['sample']=='high']
        local = [e for e in falls if e['seed']==seed]
        for m in ARMS:
            d = confusion(fixed,'drop',lambda r:r[m+'_drop'])
            w = confusion(fixed,'obstacle',lambda r:r[m+'_wall'])
            result.append(dict(seed=seed,model=m,interval=len(fixed),drop_neg=d['fp']+d['tn'],
                               drop_fp=d['fp'],wall_tp=w['tp'],wall_fp=w['fp'],wall_fn=w['fn'],
                               wall_tn=w['tn'],high=len(high),high_fp=sum(r[m+'_drop'] for r in high),
                               events=len(local),early=sum(e[m+'_drop'] is not None for e in local),
                               pause=sum(e[m+'_pause'] is not None for e in local)))
    return result


def latency(rows):
    times = []
    for m in ARMS:
        seq = [r for r in rows if r['v2_ms'] is not None]
        for kind in (['v2'] if m=='v2' else ['net','post','sum']):
            if kind=='sum':
                samples = [r['v2_ms']+r[m+'_ms']+r[m+'_post_ms'] for r in seq]
            else:
                key = m+('_post_ms' if kind=='post' else '_ms')
                samples = [r[key] for r in seq]
            times.append(dict(model=m,part=kind,n=len(samples),
                              mean_ms=round(float(np.mean(samples)),3),
                              p50_ms=round(float(np.median(samples)),3),
                              p95_ms=round(float(np.percentile(samples,95)),3)))
    return times


def height_check(rows,groups):
    """Exploratory alternative: use depth only to review height-only pauses."""
    result = []
    for model in ARMS:
        def pause(r):
            if model!='v2' and r['reason']=='height' and r[model+'_depth'] is not None:
                return r[model+'_drop']
            return r['v2_pause']
        def count(test):
            return sum(pause(r) for r in rows if test(r))
        lost = [g[0]['event'] for g in groups if any(r['v2_pause'] for r in g) and not any(map(pause,g))]
        result.append(dict(model=model,early=sum(any(map(pause,g)) for g in groups),
                           high=count(lambda r:r['sample']=='high'),
                           safe=count(lambda r:r['sample']=='interval' and r['ordinary']=='1'),
                           slope=count(lambda r:r['safe_slope']),lost=' '.join(lost)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True)
    args = parser.parse_args()
    if not args.run.isidentifier():
        parser.error('Invalid run name')
    root = BASE/args.run
    rows,windows = collect(root)
    falls,groups = events(rows,windows)
    rows = list(rows.values())
    out,scores,sweep = summaries(rows,groups)
    save(root/'frames.csv',rows)
    save(root/'events.csv',falls)
    save(root/'summary.csv',out)
    save(root/'metrics.csv',scores)
    save(root/'sensitivity.csv',sweep)
    save(root/'maps.csv',per_map(rows,falls))
    save(root/'latency.csv',latency(rows))
    save(root/'height_check.csv',height_check(rows,groups))
    source = [Path(__file__).resolve(),ROOT/'scripts/terrain_diagnosis.py']
    source += sorted((ROOT/'mc_rl').glob('*.py'))
    meta = dict(drop=DROP,wall=WALL,eye=EYE,fov=FOV,
                source={str(p.relative_to(ROOT)):digest(p) for p in source},
                outputs={p.name:digest(p) for p in root.glob('*.csv')})
    (root/'analysis.json').write_text(json.dumps(meta,indent=2))
    shutil.copyfile(__file__,root/'depth_compare.py')
    snapshot = root/'sources'
    for p in source:
        target = snapshot/p.relative_to(ROOT)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,target)
    print('frames',len(rows),'events',len(falls),'early frames',sum(map(len,groups)))
    for r in out:
        print(*r.values())


if __name__=='__main__':
    main()
