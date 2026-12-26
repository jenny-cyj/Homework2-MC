"""Package independent traces as a portable, server-optional synchronized viewer."""
import argparse
import csv
import hashlib
import json
import os
from math import atan2, degrees
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
from scripts.escape_reuse import reused


def write_csv(file,rows):
    if not rows:
        return
    with file.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def failure(r):
    if not r['alive']:
        return '死亡'
    if r['kind']=='negative':
        if r['task']=='E4':
            return '中止检查'
        if r['task']=='E5':
            return '误接管' if r['trigger'] is not None else '对照无接管'
        if r['lane']=='flat':
            return '误接管' if r['trigger'] is not None else '未接管'
        return '无出口'
    if r['task']=='E5' and not r.get('event_observed'):
        return '未遇袭离开' if r['stable'] is not None else '未遇袭超时'
    if r['stable'] is not None:
        return '稳定'
    if r['arm']!='u2' and r['trigger'] is None:
        return '未触发'
    if r['blocked']>r.get('repeated_block',0):
        return '安全拦截待查'
    if r['relapses']:
        return '二次跌落'
    if r['stalls']:
        return '受阻'
    return '超时'


def events(rows,res):
    result=[]
    for k,n in [('trigger','触发'),('first_view','可见出口'),('breach','挖开'),('recovered','恢复'),('first_exit','离开'),('release','交回'),('stable','稳定')]:
        if res.get(k)!=None:
            result.append([res[k],n])
    for i,r in enumerate(rows):
        if r.get('stalled') and (not i or not rows[i-1].get('stalled')):
            result.append([i,'停滞'])
        if r.get('nav',{}).get('veto') and (not i or not rows[i-1].get('nav',{}).get('veto')):
            result.append([i,'避撞' if r['nav'].get('repeated_block') else '拦截'])
        if r['nav'].get('near_water_veto') and (not i or not rows[i-1]['nav'].get('near_water_veto')):
            result.append([i,'近水延后接管'])
        if r['nav'].get('bank_drop') is not None:
            result.append([i,'岸边落差'])
        if r['nav'].get('dropped_place'):
            result.append([i,'试验丢弃首个放置请求'])
        if r.get('place','none')!='none':
            result.append([i,'放置'])
        if r['nav'].get('placement_ok') is not None:
            result.append([i,'确认放置' if r['nav']['placement_ok'] else '放置失败'])
        if i and r['life']<rows[i-1]['life']:
            result.append([i,'掉血'])
    return sorted(result)


def movement_reversals(rows):
    last=None
    count=0
    for r in rows:
        f=int('forward' in r['keys'])-int('back' in r['keys'])
        side=int('right' in r['keys'])-int('left' in r['keys'])
        if not (f or side):
            continue
        heading=r['yaw']+degrees(atan2(side,f))
        if last is not None and abs((heading-last+180)%360-180)>=135:
            count+=1
        last=heading
    return count


def collect(root,runs):
    groups=defaultdict(list)
    for run in runs:
        for file in sorted((run/'episodes').glob('*/*/result.json')):
            r=json.loads(file.read_text())
            key='/'.join([run.name,r['group'],r['lane'],str(r['variant'])])
            r['batch']=run.name
            r['case']=key
            j=json.loads(file.with_name('spec.json').read_text())
            expected=j.get('pose') or [.5,64,.5,j['yaw'],0]
            r['requested_pose']=expected
            r['spawn_shift']=round(float(np.linalg.norm(np.array([r['start'][k]for k in ('x','y','z')])-expected[:3])),3)
            r['source']=file.resolve().parents[3].name
            r['reused']=reused(file.parent)
            r['safety']=r['blocked']-r.get('repeated_block',0)
            r['path']=os.path.relpath(file.parent,root)
            r['cause']=failure(r)
            frames=[json.loads(line)for line in (file.parent/'trace.jsonl').read_text().splitlines()]
            assert len(frames)==r['ticks']
            r['macro_reverse']=r['reverse']
            r['reverse']=movement_reversals(frames)
            r['handoff']=next((q['nav']['handoff']for q in frames if q['nav'].get('handoff')),None)
            r['trigger_reason']=next((q['nav']['reason']for q in frames if q['nav'].get('reason')),None)
            r['heading_at_spawn']=frames[0]['yaw']
            r['path_id']=hashlib.sha256((file.parent/'trace.jsonl').read_bytes()).hexdigest()
            r['late_success']=bool(r['stable'] and (r['release'] is not None and r['release']<r['first_exit']))
            r['missed']=r['trigger'] is None and r['arm']!='u2' and r['stable'] is None and r['kind']!='negative'
            frames.append(dict(r['end'],t=r['ticks'],keys=[],camera=[0,0],nav={'phase':'end'}))
            for t in range(0,r['ticks'],2):
                assert (file.parent/f'{t}.jpg').is_file()
            assert (file.parent/f"{r['ticks']}.jpg").is_file()
            r['events']=events(frames,r)
            groups[key].append((r,frames))
    for k,entries in list(groups.items()):
        if '/initial/' in k:
            entries.extend([(dict(res,case=k,group='initial',reused=True),rows)
                           for res,rows in groups.get(k.replace('/initial/','/dev/'),[]) if res['arm'] in ('u2','rule')])
        if '/stride/' in k or '/recheck/' in k:
            ref=k.replace('_hold/stride/','_dev/dev/').replace('_hold/recheck/','_dev/dev/')
            entries.extend([(dict(res,case=k,batch=k.split('/')[0],group=k.split('/')[1],reused=True),rows)
                           for res,rows in groups.get(ref,[]) if res['arm']=='u2'])
        if '/penalty/' in k or '/penalty_valid/' in k:
            others=groups.get(k.replace('/penalty/','/dev/').replace('/penalty_valid/','/valid/'),[])
            entries.extend([(dict(res,case=k,group=k.split('/')[1],reused=True),rows)
                           for res,rows in others if res['arm'] in ('u2','rule')])
    return groups


def package(root,runs,train):
    root.mkdir(exist_ok=True,parents=True)
    groups=collect(root,runs)
    rows=[]
    pairs=[]
    curves={}
    for key,entries in groups.items():
        entries.sort(key=lambda e:['u2','rule','ppo','rule_forced','ppo_forced'].index(e[0]['arm']))
        ref=entries[0][0]
        ref_img=np.array(Image.open(root/ref['path']/'start.png'),float)
        arms={}
        for r,frames in entries:
            img=np.array(Image.open(root/r['path']/'start.png'),float)
            r['first_mae']=round(float(np.abs(img-ref_img).mean()),3)
            r['same_start']=r['start']==ref['start']
            r['review']=r['first_mae']>5 or not r['same_start'] or r['spawn_shift']>=.12
            rows.append(r)
            arms[r['arm']]=r
        for comp in ('u2','rule','rule_forced'):
            arm='ppo_forced' if comp.endswith('_forced') else 'ppo'
            if comp not in arms or arm not in arms:
                continue
            a,b=arms[comp],arms[arm]
            pairs.append(dict(case=key,seed=b['seed'],kind=b['kind'],reference=comp,arm=arm,
                comparable=not (a['review'] or b['review']),ref=a['outcome'],new=b['outcome'],
                diff_success=int(b['stable'] is not None)-int(a['stable'] is not None),
                **{'diff_'+k:b[k]-a[k] for k in ('cost','stalls','invalid_ratio','min_hp','turn','reverse','blocked')}))
    stats=[]
    for batch,task,g,kind,arm in sorted({(r['batch'],r['task'],r['group'],r['kind'],r['arm']) for r in rows}):
        v=[r for r in rows if (r['batch'],r['task'],r['group'],r['kind'],r['arm'])==(batch,task,g,kind,arm)]
        stats.append(dict(batch=batch,task=task,group=g,kind=kind,arm=arm,n=len(v),alive=sum(r['alive'] for r in v),
            stable=sum(r['stable']!=None for r in v),min_hp=min(r['min_hp']for r in v),
            reused=sum(r['reused'] for r in v),missed=sum(r['missed'] for r in v),
            late_success=sum(r['late_success'] for r in v),triggered=sum(r['trigger']!=None for r in v),flagged=sum(r['review']for r in v),
            **{'mean_'+k:round(mean(r[k]for r in v),4)for k in ('cost','stalls','turn','invalid_ratio','reverse','blocked','safety','takeover_ticks')}))
    for parent in train:
        for p in sorted(parent.glob('*/train.jsonl')):
            curves[parent.name+'/'+p.parent.name]=[json.loads(x) for x in p.read_text().splitlines()]
    write_csv(root/'episodes.csv',rows)
    write_csv(root/'unique.csv',[r for r in rows if not r['reused']])
    by_lane=[]
    for d in stats:
        subset=[r for r in rows if all(r[k]==d[k] for k in ('batch','group','kind','arm'))]
        for lane in sorted({r['lane'] for r in subset}):
            v=[r for r in subset if r['lane']==lane]
            by_lane.append(dict(batch=d['batch'],group=d['group'],arm=d['arm'],lane=lane,
                count=len(v),survival=mean(r['alive']for r in v),stable=sum(r['stable']!=None for r in v),
                trigger=sum(r['trigger']!=None for r in v),min_hp=min(r['min_hp']for r in v),
                **{'mean_'+k:round(mean(r[k]for r in v),3) for k in ('cost','stalls','invalid_ratio','turn','reverse','safety')}))
    write_csv(root/'lanes.csv',by_lane)
    write_csv(root/'pairs.csv',pairs)
    write_csv(root/'summary.csv',stats)
    data=dict(groups=groups,stats=stats,curves=curves,
              weights=sorted(set(os.path.relpath(p,root)for d in train for p in d.glob('*/best.torchscript'))))
    raw=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    template=Path(__file__).with_name('escape_view.html').read_text()
    (root/'index.html').write_text(template.replace('/*DATA*/',raw))
    print(len(groups),'layouts',len(rows),'episodes',len(pairs),'pairs')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('runs',type=Path,nargs='+')
    p.add_argument('--train',type=Path,nargs='*',default=[])
    a=p.parse_args()
    package(a.out,a.runs,a.train)
