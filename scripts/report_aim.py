"""Validate the paired repeat-one field runs, then render the drill-down viewer."""
import argparse
import csv
from hashlib import sha256
from itertools import groupby
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'runs/route4/aim'
ACTIVE = ('track','close_in','strike','cooldown')
PLAN = dict(known_dev_seeds=[193702,193703],versions=['H0','H1','H2'],attempts_per_cell=1,
            limit=3600,action_repeat=1,pov=512,end=['meat','retired','done','limit'],
            primary='meat',fallback='retry setup failures, keep every valid episode',training=False)
MOTION = dict(PLAN,known_dev_seeds=[193702,193703,8207],versions=['H2','H2M','H3'],
              reuse=['H2/193702','H2/193703'],
              secondary=['joint_ticks','track_ticks','approach_ticks','strike_px','hunt_hp','min_air'])


def median(values):
    return round(float(np.median(values)),2) if values else None


def turn(a,b):
    return [b['pitch']-a['pitch'],(b['yaw']-a['yaw']+180)%360-180]


def pursuing(r):
    return r['stage']=='hunt' and bool(r['target']) and r['phase'] in ACTIVE


def joint(r):
    return (pursuing(r) and r['phase']=='close_in' and bool(r.get('forward'))
            and any(r['camera']))


def windows(rows,end):
    """Uninterrupted visible pursuit, without assuming individual identity."""
    for active,entries in groupby(enumerate(rows),lambda pair:pursuing(pair[1])):
        if not active:
            continue
        segment = list(entries)
        start = segment[0][1]['tick']
        nxt = segment[-1][0]+1
        after = rows[nxt] if nxt<len(rows) else None
        finish = after['tick'] if after else end
        phases = {p:0 for p in ACTIVE}
        longest = current = moving = 0
        for _,r in segment:
            length = min(r['planned'],end-r['tick'])
            phases[r['phase']] += length
            if joint(r):
                moving += length
            current = current+length if r['phase']=='track' else 0
            longest = max(longest,current)
        assert sum(phases.values())==finish-start
        yield dict(start=start,stop=finish,duration=finish-start,decisions=len(segment),
                   track_ticks=phases['track'],approach_ticks=phases['close_in'],
                   attack_ticks=phases['strike'],cooldown_ticks=phases['cooldown'],
                   longest_turn_ticks=longest,strikes=sum(r['strike'] for _,r in segment),
                   joint_ticks=moving,exit_phase=after['phase'] if after else 'end')


def aiming(rows, end):
    """Compare camera commands against the following public pose, including yaw wrap."""
    errors, turns = [],[]
    flips = 0
    for a,b in zip(rows,rows[1:]):
        if not pursuing(a):
            continue
        if not any(a['camera']):
            continue
        delta = turn(a,b)
        expected = np.array(a['camera'])*a['planned']
        errors.append(max(abs(expected-delta)))
        turns.append(max(map(abs,delta))/a['planned'])
        if pursuing(b):
            flips += int(any(x*y<0 for x,y in zip(a['camera'],b['camera'])))
    active = [r for r in rows if pursuing(r)]
    duration = sum(min(end-r['tick'],r['planned']) for r in active)
    return dict(locked_ticks=duration,turns=len(turns),immediate_reversals=flips,
                peak_axis_deg_tick=round(max(turns),4) if turns else None,
                max_pose_error_deg=round(max(errors),4) if errors else None,
                ms_per_100_locked_ticks=round(100*sum(r['ms'] for r in active)/duration,2)
                if duration else None)


def near_window(rows, end, meat, horizon=600):
    """Retrospective first near box, including safety overrides and false alarms."""
    first = next((r['tick'] for r in rows if r['stage']=='hunt' and r['target']
                  and (max(r['target'][2:4]) >= .20
                       or (r['pitch'] >= 14 and max(r['target'][2:4]) >= .125))), None)
    if first is None:
        return dict(first_near=None, near_ticks=None, near_strikes=None,
                    delay_to_strike=None, near_meat=None)
    stop = min(end, first+horizon)
    hits = [r['tick'] for r in rows if first <= r['tick'] < stop and r['strike']]
    # The live prefix stops immediately on first meat. A short negative is censored.
    outcome = int(bool(meat) and end <= first+horizon) if meat or stop-first == horizon else None
    return dict(first_near=first, near_ticks=stop-first, near_strikes=len(hits),
                delay_to_strike=hits[0]-first if hits else None, near_meat=outcome)


def check(version,seed,plan):
    base = OUT/version/f'prefix_{seed}'
    meta = json.loads(base.with_suffix('.json').read_text())
    rows = json.loads(base.with_suffix('.states').read_text())
    assert meta['model']==version and meta['seed']==seed
    if 'files' in plan:
        assert meta['files']==plan['files']
        assert meta['success']==bool(meta['collected']['meat'])
    for name,digest in meta['files'].items():
        source = ROOT/name
        if sha256(source.read_bytes()).hexdigest()!=digest:
            # H0–H2 were recorded before the new CLI and movement option.
            assert version in PLAN['versions'] and seed in PLAN['known_dev_seeds']
            assert name in ('scripts/aim_trial.py','mc_rl/fast_aim.py')
            assert sha256((OUT/'snapshot'/name).read_bytes()).hexdigest()==digest,name
    assert meta['action_repeat']==plan['action_repeat']==1 and meta['prefix_only']
    assert meta['limit']==plan['limit'] and meta['decisions']==len(rows)
    end = meta['survival_steps']
    meat = meta['collected']['meat']
    assert end<=meta['limit'] and (end==meta['limit'] or meta['retired'] or meta['done'] or meat)
    assert rows[0]['tick']==0 and rows[-1]['tick'] < end <= rows[-1]['tick']+rows[-1]['planned']
    assert all(a['tick']+a['planned']==b['tick'] for a,b in zip(rows,rows[1:]))
    hunt = [r for r in rows if r['stage']=='hunt']
    visible = [r for r in hunt if r['target']]
    locked = [r for r in visible if pursuing(r)]
    strikes = [r for r in hunt if r['strike']]
    ticks = [r['tick'] for r in strikes]
    assert meta['strikes']==len(ticks) and all(b-a>=16 for a,b in zip(ticks,ticks[1:]))
    for r in locked:
        expected = (16 if r['strike'] else 8) if version=='H0' else 2
        assert r['planned']==expected
        assert max(map(abs,r['camera']))<=1.87501
    # A missing box after a strike can mean a kill. Report transitions, not identities.
    missing = sum(a['stage']=='hunt' and a['target'] is not None and
                  b['stage']=='hunt' and b['phase'] in ('pursue','reacquire','collect')
                  for a,b in zip(rows,rows[1:]))
    pixels = [512*math.hypot(r['target'][0]-.5,r['target'][1]-.5) for r in strikes]
    costs = [r['ms'] for r in locked]
    reason = ('获肉' if meat else '死亡' if meta['died'] else meta['risk'] or
              ('退出狩猎' if meta['retired'] else '到时' if end==meta['limit'] else '环境终止'))
    if reason == '退出狩猎' and not hunt:
        reason = '低血量转庇护' if rows[-1]['life']<=10 else '狩猎前退出'
    report = dict(seed=seed,version=version,spawn=','.join(map(str,meta['start'])),
                  ticks=end,first_hunt=hunt[0]['tick'] if hunt else None,
                  first_target=locked[0]['tick'] if locked else None,
                  visible_decisions=len(locked),interval=median([r['planned'] for r in locked]),
                  lost_signals=missing,strikes=len(strikes),first_strike=ticks[0] if ticks else None,
                  strike_px=median(pixels),meat=meat,hunt_hp=meta['hunt_hp'],min_hp=meta['min_hp'],
                  min_air=meta['min_air'],stop=reason,median_ms=median(costs),
                  p95_ms=round(float(np.percentile(costs,95)),2) if costs else None,
                  seconds=meta['seconds'],decisions=len(rows),hunt_decisions=len(hunt),
                  first_box=visible[0]['tick'] if visible else None,box_decisions=len(visible),
                  hazard_decisions=sum(bool(r['hazard']) for r in hunt),
                  collect_decisions=sum(r['phase']=='collect' for r in hunt),
                  **aiming(rows,end))
    with np.load(base.parent/'replays'/(base.name+'.npz'),allow_pickle=False) as ar:
        details = json.loads(str(ar['meta']))
        trace,frames = details['trace'],ar['frames']
    assert details['episode']==meta and len(trace)==len(frames)
    assert frames.shape[1:]==(plan['pov'],plan['pov'],3)
    assert all(a['ticks']<b['ticks'] for a,b in zip(trace,trace[1:]))
    assert trace[-1]['ticks']==end and trace[-1]['meat']==meat
    assert set(ticks).issubset(r['ticks'] for r in trace)
    if version in ('H2M','H3'):
        recorded = {r['ticks'] for r in trace}
        for r in hunt:
            if r['target'] or r['association']:
                assert r['tick'] in recorded
            if r['proposal'] and r['phase']!='close_in':
                assert not r['forward']
            if joint(r):
                assert r['proposal']==r['macro'] and not r['hazard']
            if r['strike']:
                assert r['target'] and not r['forward']
    by_tick = {r['tick']:r for r in rows}
    rotations = {a['tick']:[round(v,2) for v in turn(a,b)] for a,b in zip(rows,rows[1:])}
    assets = OUT/'frames'/f'{version}_{seed}'
    assets.mkdir(parents=True,exist_ok=True)
    data = []
    for frame,entry in zip(frames,trace):
        t = entry['ticks']
        path = assets/f'{t}.png'
        if not path.exists() or path.stat().st_mtime<base.with_suffix('.json').stat().st_mtime:
            Image.fromarray(frame).save(path,compress_level=1)
        d = by_tick.get(t,{})
        data.append(dict(t=t,img=str(path.relative_to(OUT)),hp=entry['life'],meat=entry['meat'],
                         macro=d.get('macro',entry['macro']),phase=d.get('phase',entry['phase']),
                         box=d.get('target'),strike=d.get('strike',False),
                         interval=d.get('planned'),rotation=rotations.get(t),
                         joint=bool(d and joint(d)),association=d.get('association')))
    segments = [dict(seed=seed,version=version,**w) for w in windows(rows,end)]
    assert sum(w['duration'] for w in segments)==report['locked_ticks']
    assert sum(w['strikes'] for w in segments)==len(strikes)
    if 'seeds' in plan:
        report.update(near_window(rows,end,meat))
        report.update(holdout=True,sword=int(meta['sword']),pick=int(meta['pick']),
                      died=meta['died'],final_hp=meta['life'])
    if 'H2M' in plan['versions'] or 'seeds' in plan:
        for k in ('joint_ticks','track_ticks','approach_ticks'):
            report[k] = sum(w[k] for w in segments)
        report['longest_turn_ticks'] = max((w['longest_turn_ticks'] for w in segments),default=0)
        report['safety_vetoes'] = sum(bool(r.get('proposal')) and bool(r['hazard']) for r in hunt)
        events = [r['association'] for r in hunt if r.get('association')]
        report['selection_changes'] = sum(e['changed'] for e in events) if version=='H3' else None
        report['weak_matches'] = sum(e['method']=='weak' for e in events) if version=='H3' else None
    return report,dict(summary=report,frames=data),segments


def write_csv(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        if rows:
            writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


def add_sheep_overlay(clips):
    # Supplement the real H2M frames only if the offline comparison matches this run.
    path = OUT/'sheep_check.csv'
    clip = next((c for c in clips if c['summary']['seed']==8207
                 and c['summary']['version']=='H2M'),None)
    if clip is None or not path.exists():
        return
    with path.open() as f:
        comparisons = list(csv.DictReader(f))
    frames = {r['t']:r for r in clip['frames']}
    for row in comparisons:
        frame = frames.get(int(row['tick']))
        if not frame or not frame['box'] or frame['box'][:5]!=json.loads(row['recorded']):
            return
    for row in comparisons:
        if row['choice']=='different':
            frames[int(row['tick'])]['offline'] = json.loads(row['tracked'])[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial',action='store_true',help='preview completed episodes only')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--motion',action='store_true',help='compare H2, H2M and H3')
    group.add_argument('--holdout',action='store_true',help='verify the ten frozen H3 runs')
    args = parser.parse_args()
    plan = MOTION if args.motion else PLAN
    plan_file = OUT/('motion_plan.json' if args.motion else 'plan.json')
    if plan_file.exists():
        assert plan==json.loads(plan_file.read_text())
    if args.holdout:
        plan = json.loads((OUT/'holdout/plan.json').read_text())
        assert plan['seeds']==list(range(193901,193911)) and plan['model']=='H3'
        assert plan['limit']==3600 and plan['pov']==512 and not plan['background_filter']
        plan.update(known_dev_seeds=plan['seeds'],versions=['H3'])
    result,clips,segments = [],[],[]
    for s in plan['known_dev_seeds']:
        for v in plan['versions']:
            if args.partial and not (OUT/v/f'prefix_{s}.json').is_file():
                continue
            row,clip,runs = check(v,s,plan)
            result.append(row)
            clips.append(clip)
            segments.extend(runs)
    if not result:
        raise ValueError('No completed runs')
    name = 'preview' if args.partial else 'paired'
    if args.motion:
        name = 'motion_preview' if args.partial else 'motion'
        add_sheep_overlay(clips)
    if args.holdout:
        name = 'holdout_preview' if args.partial else 'holdout'
        print('Episodes with meat',sum(r['meat']>0 for r in result),'of',len(result))
    write_csv(name,result)
    write_csv(name+'_windows',segments)
    page = Path(__file__).with_name('aim_view.html').read_text()
    page = page.replace('__CLIPS__',json.dumps(clips,ensure_ascii=False)).replace('__CSV__',name+'.csv')
    page = page.replace('__WINDOWS__',name+'_windows.csv')
    page_name = name if args.partial or args.motion or args.holdout else 'index'
    (OUT/(page_name+'.html')).write_text(page,encoding='utf-8')
    print('Verified',len(result),'episodes and',sum(r['strikes'] for r in result),'strikes')


if __name__=='__main__':
    main()
