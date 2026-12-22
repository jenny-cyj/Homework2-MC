"""Check H4 and the archived H3 control on the same map list, including failed setups."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.report_handoff import BASE, OUT, replay, summarize, write_csv

H4 = OUT/'handoff_h4_fixed'
SIGNALS = ('red_flash','drop_hint','possible_kill','edge_search','relocked','extend','search_expired')


def load_arm(folder,seed,plan):
    version='H4' if folder==H4 else 'H3'
    p=folder/str(seed)
    source=p/'result.json'
    if version=='H3':
        assert sha256(source.read_bytes()).hexdigest()==plan['baseline'][str(seed)]
    data=json.loads(source.read_text())
    assert seed==data['seed']
    summary=summarize(data,plan)
    summary['version']=version
    summary['timeout']=data['stop']=='limit'
    clip=replay(data,summary,folder.name)
    events={}
    if version=='H4':
        events={r['t']:r['events'] for r in json.loads((p/'feedback.json').read_text())}
    rows=data.get('rows',[])
    assert events.keys() <= {r['t'] for r in rows}
    counter=Counter()
    for row,frame in zip(rows,clip['frames']):
        flags=events.get(row['t'],[])
        frame['events']=flags
        counter.update(flags)
        if row['phase'] in ('recover_target','seek_drop'):
            assert version=='H4' and not row['target'] and not row['strike']
            assert not row['hazard'] and row['planned']==2
            assert max(map(abs,row['camera']))<=1.87501
        if row['hazard']:
            assert not row['forward']
        if row['strike']:
            assert row['target'] and row['hand']=='wooden_sword' and row['phase']=='strike'
    for k in SIGNALS:
        summary[k]=counter[k] if version=='H4' and rows else None
    for k in ('disengage','collect','recover_target','seek_drop'):
        summary[k+'_ticks']=sum(min(r['planned'],data['elapsed']-r['t']) for r in rows
                                 if r['phase']==k) if rows else None
    if data['contact']:
        summary['first_image']=sha256((p/'0.png').read_bytes()).hexdigest()
    else:
        summary['first_image']=None
    return data,clip


def compare(a,b):
    both=bool(a['contact'] and b['contact'])
    same=both and a['contact']['kind']==b['contact']['kind']
    h3,h4=a.get('meat'),b.get('meat')
    delta=None
    if both:
        first,second=a['rows'][0],b['rows'][0]
        delta=round(math.sqrt(sum((first[k]-second[k])**2 for k in 'xyz')),2)
    return dict(seed=a['seed'],both=both,same_animal_class=same,position_delta=delta,
                h3_meat=h3,h4_meat=h4,win_delta=int(bool(h4))-int(bool(h3)) if both else None)


def aggregate(results,pairs):
    """Keep setup coverage separate from success conditional on an actual handover."""
    for scope in ('all','both','same_animal_class','identical_image'):
        seeds={p['seed'] for p in pairs if scope=='all' or p[scope]}
        for version in ('H3','H4'):
            arm=[s for s in results if s['seed'] in seeds and s['version']==version]
            live=[s for s in arm if s['handoff']]
            swings=[s for s in live if s['strikes']]
            wins=sum(bool(s['meat']) for s in live)
            yield dict(scope=scope,version=version,attempts=len(arm),handovers=len(live),
                       swung=len(swings),pickups=wins,meat=sum(s['meat'] for s in live),
                       success_per_attempt=wins/len(arm) if arm else None,
                       success_per_handover=wins/len(live) if live else None,
                       strikes=sum(s['strikes'] for s in live),
                       median_first_strike=median(s['first_strike'] for s in swings) if swings else None,
                       hurt=sum(s['min_hp']<s['start_hp'] for s in live),
                       timeouts=sum(s['timeout'] for s in live))


def audit_pilot():
    """Keep the initial cooldown failure visible and out of the validated results."""
    pilot=OUT/'handoff_h4'
    plan=json.loads((pilot/'plan.json').read_text())
    for name,digest in plan['files'].items():
        path=pilot/'snapshot'/name
        assert sha256((path if path.exists() else ROOT/name).read_bytes()).hexdigest()==digest,name
    rows=[]
    for seed in plan['seeds']:
        data=json.loads((pilot/str(seed)/'result.json').read_text())
        presses=[r for r in data.get('rows',[]) if r['strike']]
        short=[b['t'] for a,b in zip(presses,presses[1:]) if b['t']-a['t']<16]
        resumed=[r['t'] for r in presses if r['phase']!='strike']
        rows.append(dict(seed=seed,handed_over=bool(data['contact']),stop=data['stop'],
                         meat=data.get('meat'),presses=data.get('attacks'),
                         short_intervals=short,resumed=resumed))
        if short or resumed:
            print(rows[-1])
    write_csv('h4_pilot_audit',rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--partial',action='store_true')
    mode.add_argument('--audit-pilot',action='store_true')
    args=parser.parse_args()
    if args.audit_pilot:
        return audit_pilot()
    plan=json.loads((H4/'plan.json').read_text())
    control=json.loads((BASE/'plan.json').read_text())
    for k in ('seeds','search','limit'):
        assert plan[k]==control[k]
    assert all(plan['files'][k]==v for k,v in control['files'].items())
    for name,digest in plan['files'].items():
        assert sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    clips,comparisons,events=[],[],[]
    for seed in plan['seeds']:
        if args.partial and not (H4/str(seed)/'feedback.json').exists():
            continue
        a,old=load_arm(BASE,seed,plan)
        b,new=load_arm(H4,seed,plan)
        pair=compare(a,b)
        pair['identical_image']=pair['both'] and old['summary']['first_image']==new['summary']['first_image']
        comparisons.append(pair)
        clips.extend([old,new])
        for clip in (old,new):
            for f in clip['frames'][:-1]:
                events.append(dict(seed=seed,version=clip['summary']['version'],tick=f['t'],
                                   phase=f['phase'],macro=f['macro'],strike=f['strike'],
                                   events='|'.join(f['events']),target=f['box']))
    if not clips:
        parser.error('No finished H4 runs')
    name='compare_fixed_preview' if args.partial else 'compare_h4'
    results=[clip['summary'] for clip in clips]
    write_csv(name,results)
    write_csv(name+'_pairs',comparisons)
    write_csv(name+'_decisions',events)
    write_csv(name+'_summary',list(aggregate(results,comparisons)))
    page=Path(__file__).with_name('aim_view.html').read_text()
    page=page.replace('__CLIPS__',json.dumps(clips,ensure_ascii=False))
    page=page.replace('__CSV__',name+'.csv').replace('__WINDOWS__',name+'_decisions.csv')
    page=page.replace('</header>',f'<a href="{name}_pairs.csv" download>地图配对 CSV ↓</a></header>')
    (OUT/(name+'.html')).write_text(page,encoding='utf-8')
    for v in ['H3','H4']:
        arm=[s for s in results if s['version']==v]
        print(v,len(arm),'attempts',sum(s['handoff'] for s in arm),'handovers',
              sum(bool(s['strikes']) for s in arm),'swung',sum(bool(s['meat']) for s in arm),
              'pickups',sum(s['meat'] or 0 for s in arm),'meat')
    for k in ('both','same_animal_class','identical_image'):
        group=[c for c in comparisons if c[k]]
        print(k,len(group),Counter(r['win_delta'] for r in group))


if __name__=='__main__':
    main()
