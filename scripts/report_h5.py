"""Check adaptive stops and compare live H5 with archived H4 without crediting extra time."""
import argparse
import json
from pathlib import Path
import sys
from collections import Counter
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.h5_handoff import BASE, DEST, BASE_LIMIT, MAX_LIMIT, EXTRA, GRANT, digest, extension
from scripts.report_h4 import compare, load_arm, SIGNALS
from scripts.report_handoff import OUT, write_csv, replay, summarize

MORE=('acquire','released','reject_other','ambiguous','climb_try','flank')
REASONS=dict(cap='达到上限',unsafe='安全退出',stalled='追击无进展',lost='丢失目标')


def validate(data):
    if not data['contact']:
        return
    rows=data['rows']
    deadline=BASE_LIMIT
    for i,c in enumerate(data['checkpoints']):
        assert c['t']==deadline<=data['elapsed']
        assert c['reason']==extension([r for r in rows if r['t']<deadline],deadline,c)
        assert c['granted']==(c['reason'] in GRANT)
        if c['granted']:
            deadline+=EXTRA
            assert data['elapsed']>c['t']
        else:
            assert data['elapsed']==deadline and data['stop']=='budget'
            assert i==len(data['checkpoints'])-1
    if data['stop']=='budget':
        assert data['checkpoints'] and not data['checkpoints'][-1]['granted']
    assert data['elapsed']<=deadline<=MAX_LIMIT
    assert data['meat600']==(data['meat'] if data['elapsed']<=BASE_LIMIT else 0)
    for row in rows:
        if row['strike']:
            assert row['phase']=='strike' and row['target'] and row['lock']
            assert row['hand']=='wooden_sword'
        if row['side']:
            assert row['phase']=='close_in' and row['forward'] and 'flank' in row['events']
        if row['hazard']:
            assert not row['side'] and not row['forward']
        if row['phase'] in ('recover_target','seek_drop'):
            assert not row['target'] and not row['strike'] and row['planned']==2


def new_clip(data,plan,folder=DEST):
    validate(data)
    s=summarize(data,plan)
    s['version']=plan.get('version','H5')
    s['timeout']=data['stop']=='budget'
    if s['timeout']:
        s['stop']=REASONS[data['checkpoints'][-1]['reason']]
    clip=replay(data,s,folder.name)
    rows=data.get('rows',[])
    counts=Counter()
    for r,f in zip(rows,clip['frames']):
        counts.update(r['events'])
        f.update(events=r['events'],lock=r['lock'],side=r['side'],jump=r['jump'])
    for k in (*SIGNALS,*MORE):
        s[k]=counts[k] if rows else None
    for k in ('disengage','collect','recover_target','seek_drop'):
        s[k+'_ticks']=sum(min(r['planned'],data['elapsed']-r['t']) for r in rows
                          if r['phase']==k) if rows else None
    s['first_image']=digest(folder/str(data['seed'])/'0.png') if rows else None
    return clip


def totals(results,pairs):
    for scope in ('all','both','same_animal_class'):
        seeds={p['seed'] for p in pairs if scope=='all' or p[scope]}
        for version,adaptive in (('H4',False),('H5',False),('H5',True)):
            group=[s for s in results if s['seed'] in seeds and s['version']==version]
            live=[s for s in group if s['handoff']]
            meat=[s['meat' if adaptive else 'meat600'] for s in live]
            strikes=[s['strikes' if adaptive else 'strikes600'] for s in live]
            first=[s['first_strike'] for s,n in zip(live,strikes) if n]
            yield dict(scope=scope,version=version,budget='adaptive' if adaptive else 600,
                       attempts=len(group),handovers=len(live),swung=len(first),strikes=sum(strikes),
                       first_median=median(first) if first else None,pickups=sum(m>0 for m in meat),
                       meat=sum(meat),ticks=sum(s['ticks'] if adaptive else min(s['ticks'],600) for s in live))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    plan=json.loads((DEST/'plan.json').read_text())
    oldplan=json.loads((BASE/'plan.json').read_text())
    for k in ('seeds','search'):
        assert plan[k]==oldplan[k]
    assert oldplan['limit']==plan['base_limit']==BASE_LIMIT
    for name,h in plan['files'].items():
        assert digest(ROOT/name)==h,name
    clips,pairs,decisions=[],[],[]
    for seed in plan['seeds']:
        source=DEST/str(seed)/'result.json'
        if args.partial and not source.exists():
            continue
        assert digest(BASE/str(seed)/'result.json')==plan['baseline'][str(seed)]
        a,old=load_arm(BASE,seed,oldplan)
        b=json.loads(source.read_text())
        assert b['seed']==seed
        new=new_clip(b,plan)
        for k in MORE:
            old['summary'][k]=None
        p=compare(a,b)
        p['h4_meat']=p.pop('h3_meat')
        p['h5_final']=b.get('meat')
        p['h5_600']=b.get('meat600')
        p['win_delta_final']=p.pop('win_delta')
        p['win_delta600']=int(bool(p['h5_600']))-int(bool(p['h4_meat'])) if p['both'] else None
        p['identical_image']=p['both'] and old['summary']['first_image']==new['summary']['first_image']
        pairs.append(p)
        for data,clip in ((a,old),(b,new)):
            s=clip['summary']
            s['meat600']=data.get('meat600',data.get('meat'))
            s['strikes600']=sum(t<BASE_LIMIT for t in data['attacks']) if s['handoff'] else None
            s['extra_ticks']=max(0,data['elapsed']-BASE_LIMIT) if s['handoff'] else None
            s['checks']=data.get('checkpoints',[])
            for f in clip['frames'][:-1]:
                decisions.append(dict(seed=seed,version=s['version'],tick=f['t'],phase=f['phase'],
                                      macro=f['macro'],strike=f['strike'],lock=f.get('lock'),
                                      events='|'.join(f['events']),side=f.get('side'),target=f['box']))
        clips.extend((old,new))
    if not clips:
        parser.error('No complete H5 data yet')
    results=[clip['summary'] for clip in clips]
    totals_rows=list(totals(results,pairs))
    name='h5_preview' if args.partial else 'compare_h5'
    write_csv(name,results)
    write_csv(name+'_pairs',pairs)
    write_csv(name+'_summary',totals_rows)
    write_csv(name+'_decisions',decisions)
    page=Path(__file__).with_name('aim_view.html').read_text()
    page=page.replace('__CLIPS__',json.dumps(clips,ensure_ascii=False))
    page=page.replace('__CSV__',name+'.csv').replace('__WINDOWS__',name+'_decisions.csv')
    page=page.replace('</header>',f'<a href="{name}_pairs.csv" download>地图配对 CSV ↓</a></header>')
    (OUT/(name+'.html')).write_text(page,encoding='utf-8')
    for r in totals_rows:
        print(*r.values())
    print('Deadline checks',[(s['seed'],c['t'],c['reason']) for s in results for c in s['checks']])


if __name__=='__main__':
    main()
